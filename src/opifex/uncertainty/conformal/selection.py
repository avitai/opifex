"""Conformal FDR-controlled selection and selection-conditional JOMI bounds.

Provides:

* :func:`conformal_fdr_selection` — ``O((n + m) log n)`` conformal p-values and exact
  rational Benjamini-Hochberg step-up discovery masks (Bates et al., *Ann. Stat.* 2023;
  Jin & Candès, *Biometrika* 2023), backed by
  :func:`calibrax.statistics.discrete_bh_count_thresholds`.
* :func:`jomi_post_selection_lower_bound` — selection-conditional JOMI lower bounds for
  a static reference-cohort mask (Jin & Ren, *J. R. Stat. Soc. B* 2025,
  DOI ``10.1093/jrsssb/qkaf016``), backed by
  :func:`opifex.uncertainty.conformal.scores.ipcw_conformal_quantile`.
* :func:`jomi_fdr_deferred_lower_bound` — exact four-world counterfactual JOMI lower
  bounds for candidates deferred by ``"joint_iid"`` conformal FDR selection
  (Jin & Ren, *J. R. Stat. Soc. B* 2025, Theorem 2).
"""

from __future__ import annotations

import dataclasses as dc
import math
from fractions import Fraction
from typing import Literal, TYPE_CHECKING

import jax
import jax.numpy as jnp
from calibrax.statistics import (
    benjamini_hochberg_adjust,
    decimal_fraction,
    discrete_bh_count_thresholds,
)
from flax import struct

from opifex.uncertainty.conformal.scores import ipcw_conformal_quantile


if TYPE_CHECKING:
    from jax.typing import ArrayLike


NullProportionRegime = Literal["marginal_null", "joint_iid"]


@struct.dataclass(slots=True, kw_only=True)
class ConformalSelectionResult:
    """Result of conformal FDR-controlled candidate selection.

    Attributes:
        p_values: Conformal p-values matching ``test_scores`` shape (``NaN`` if inputs
            contain ``NaN`` or zero calibration nulls exist under ``"marginal_null"``).
        q_values: Benjamini-Hochberg step-up FDR-adjusted q-values matching ``test_scores``.
        selected_mask: Boolean discovery mask matching ``test_scores``.
        fdr_level: Static nominal false discovery rate target in ``(0, 1)``.
        outcome_threshold: Optional threshold ``c`` separating null (``<= c``) from target.
        null_proportion_regime: Normalization regime (``"marginal_null"`` or ``"joint_iid"``).
    """

    p_values: jax.Array
    q_values: jax.Array
    selected_mask: jax.Array
    fdr_level: float = struct.field(pytree_node=False)
    outcome_threshold: float | None = struct.field(pytree_node=False, default=None)
    null_proportion_regime: NullProportionRegime = struct.field(
        pytree_node=False, default="marginal_null"
    )


@dc.dataclass(frozen=True, slots=True, kw_only=True)
class _FourWorldContext:
    """Shared pre-sorted arrays and rational BH parameters for 4-world JOMI."""

    cal_scores: jax.Array
    cal_residuals: jax.Array
    cal_is_null: jax.Array
    mu_grid: jax.Array
    c_null_grid: jax.Array
    c_test_grid: jax.Array
    m_test: int
    q_num: int
    q_den: int
    outcome_threshold: float
    alpha: float


def _as_1d_float(values: ArrayLike, *, name: str) -> jax.Array:
    """Convert an array-like input to a non-empty 1-D floating JAX array."""
    arr = jnp.asarray(values)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1-D array; got shape {arr.shape}.")
    dtype = jnp.result_type(arr.dtype, jnp.float32)
    return arr.astype(dtype)


def _validate_finite_float(value: float, *, name: str) -> float:
    """Validate a finite real float parameter."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real float; got bool.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return out


def _sorted_null_ge_counts(
    cal_scores: jax.Array,
    cal_null_mask: jax.Array,
    query_scores: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Count calibration nulls with ``cal_score >= query_score`` in ``O((n + m) log n)``."""
    order = jnp.argsort(cal_scores, stable=True)
    cal_sorted = cal_scores[order]
    null_sorted = cal_null_mask[order].astype(jnp.int32)
    suffix_null = jnp.concatenate(
        [jnp.cumsum(null_sorted[::-1])[::-1], jnp.zeros(1, dtype=jnp.int32)]
    )
    pos = jnp.searchsorted(cal_sorted, query_scores, side="left")
    return suffix_null[pos], suffix_null[0]


def _conformal_null_counts(
    cal_sorted: jax.Array,
    order: jax.Array,
    test_flat: jax.Array,
    null_mask: jax.Array | None,
    *,
    regime: NullProportionRegime,
) -> tuple[jax.Array, int | jax.Array, jax.Array]:
    """Compute ``(ge_count, denominator, has_nulls)`` for conformal p-values."""
    pos = jnp.searchsorted(cal_sorted, test_flat, side="left")
    full_denom = 1 + cal_sorted.size
    if null_mask is None:
        return cal_sorted.size - pos, full_denom, jnp.array(True)

    null_sorted = null_mask[order].astype(jnp.int32)
    suffix_null = jnp.concatenate(
        [jnp.cumsum(null_sorted[::-1])[::-1], jnp.zeros(1, dtype=jnp.int32)]
    )
    ge_count = suffix_null[pos]
    if regime == "joint_iid":
        return ge_count, full_denom, jnp.array(True)

    n_cal_null = suffix_null[0]
    return ge_count, 1 + n_cal_null, n_cal_null > 0


def _resolve_null_specification(
    *,
    cal_size: int,
    score_dtype: jnp.dtype,
    cal_null_mask: ArrayLike | None,
    cal_outcomes: ArrayLike | None,
    outcome_threshold: float | None,
) -> tuple[jax.Array | None, float | None, jax.Array]:
    """Validate and resolve optional calibration null mask or outcome-threshold rule."""
    if cal_null_mask is not None and (cal_outcomes is not None or outcome_threshold is not None):
        raise ValueError(
            "Pass either cal_null_mask or (cal_outcomes, outcome_threshold), not both."
        )
    if (cal_outcomes is None) != (outcome_threshold is None):
        raise ValueError("cal_outcomes and outcome_threshold must be provided together.")
    if cal_null_mask is not None:
        null_mask = jnp.asarray(cal_null_mask).ravel().astype(bool)
        if null_mask.size != cal_size:
            raise ValueError(
                f"Shape mismatch: cal_scores has {cal_size} elements, "
                f"cal_null_mask has {null_mask.size}"
            )
        return null_mask, None, jnp.array(False)
    if cal_outcomes is not None and outcome_threshold is not None:
        thresh = _validate_finite_float(outcome_threshold, name="outcome_threshold")
        outcomes = jnp.asarray(cal_outcomes).astype(score_dtype).ravel()
        if outcomes.size != cal_size:
            raise ValueError(
                f"Shape mismatch: cal_scores has {cal_size} elements, "
                f"cal_outcomes has {outcomes.size}"
            )
        return (
            outcomes <= jnp.asarray(thresh, dtype=score_dtype),
            thresh,
            jnp.any(jnp.isnan(outcomes)),
        )
    return None, None, jnp.array(False)


def _masked_conformal_upper_quantile(
    *,
    scores: jax.Array,
    mask: jax.Array,
    alpha: float,
    cal_weights: jax.Array | None = None,
    test_weight: ArrayLike = 1.0,
) -> jax.Array:
    """Masked weighted/unweighted conformal quantile via ``ipcw_conformal_quantile``."""
    dtype = scores.dtype
    base_weights = (
        jnp.asarray(cal_weights, dtype=dtype) if cal_weights is not None else jnp.ones_like(scores)
    )
    sanitized_scores = jnp.where(mask, scores, jnp.zeros_like(scores))
    masked_weights = jnp.where(mask, base_weights, jnp.zeros_like(scores))
    return ipcw_conformal_quantile(
        scores=sanitized_scores,
        calibration_weights=masked_weights,
        test_weight=jnp.asarray(test_weight, dtype=dtype),
        alpha=alpha,
    )


def conformal_fdr_selection(
    cal_scores: ArrayLike,
    test_scores: ArrayLike,
    *,
    q: ArrayLike = 0.1,
    cal_null_mask: ArrayLike | None = None,
    cal_outcomes: ArrayLike | None = None,
    outcome_threshold: float | None = None,
    null_proportion_regime: NullProportionRegime = "marginal_null",
) -> ConformalSelectionResult:
    """Selective-conformal test-set discovery with exact finite-sample FDR control.

    Computes conformal p-values via ``O((n + m) log n)`` binary search and applies exact
    rational Benjamini-Hochberg step-up selection at static level ``q`` (Bates et al.,
    *Ann. Stat.* 2023; Jin & Candès, *Biometrika* 2023). Larger scores indicate stronger
    evidence against the null hypothesis.

    ``q`` is validated via :func:`calibrax.statistics.decimal_fraction` and
    :func:`calibrax.statistics.discrete_bh_count_thresholds` so ``0.3``, ``np.float32(0.3)``,
    and ``jnp.asarray(0.3)`` yield identical step-up boundaries without binary-float drift.
    When wrapping with ``jax.jit``, mark ``static_argnames=("q", "null_proportion_regime")``.

    Args:
        cal_scores: Calibration scores of shape ``(n_cal,)``.
        test_scores: Candidate test scores of arbitrary shape.
        q: Static target false discovery rate level in ``(0, 1)`` (defaults to ``0.1``).
        cal_null_mask: Optional boolean mask of shape ``(n_cal,)`` marking calibration
            null observations. Mutually exclusive with ``cal_outcomes`` /
            ``outcome_threshold``; when all are omitted, every calibration score is null.
        cal_outcomes: Optional observed calibration outcomes paired with
            ``outcome_threshold`` to define nulls as ``cal_outcomes <= outcome_threshold``.
        outcome_threshold: Optional finite threshold paired with ``cal_outcomes``.
        null_proportion_regime: Conformal p-value normalization regime:
            ``"marginal_null"`` (default, ``1 + n_cal_null``, Bates et al. 2023) or
            ``"joint_iid"`` (``1 + n_cal``, Jin & Candès 2023).

    Returns:
        :class:`ConformalSelectionResult` PyTree carrying ``p_values``, ``q_values``,
        ``selected_mask``, ``fdr_level``, ``outcome_threshold``, and
        ``null_proportion_regime``.

    Raises:
        ValueError: If ``q`` lies outside ``(0, 1)``, ``null_proportion_regime`` is
            invalid, or calibration null/outcome inputs conflict or mismatch in length.
    """
    q_frac = decimal_fraction(q, name="q")
    if not (Fraction(0, 1) < q_frac < Fraction(1, 1)):
        raise ValueError(f"q must be in (0, 1), got {q}")
    if null_proportion_regime not in ("marginal_null", "joint_iid"):
        raise ValueError(
            "null_proportion_regime must be 'marginal_null' or 'joint_iid', "
            f"got {null_proportion_regime!r}"
        )

    cal_raw = jnp.asarray(cal_scores)
    test_raw = jnp.asarray(test_scores)
    score_dtype = jnp.result_type(cal_raw.dtype, test_raw.dtype, jnp.float32)
    if cal_outcomes is not None:
        score_dtype = jnp.result_type(score_dtype, jnp.asarray(cal_outcomes).dtype)
    cal = cal_raw.astype(score_dtype).ravel()
    test = test_raw.astype(score_dtype)
    test_flat = test.ravel()

    null_mask, thresh, outcome_nan = _resolve_null_specification(
        cal_size=cal.size,
        score_dtype=score_dtype,
        cal_null_mask=cal_null_mask,
        cal_outcomes=cal_outcomes,
        outcome_threshold=outcome_threshold,
    )
    fdr_float = float(q_frac)

    if cal.size == 0 or test_flat.size == 0:
        empty_f = jnp.full(test.shape, jnp.nan, dtype=score_dtype)
        return ConformalSelectionResult(
            p_values=empty_f,
            q_values=empty_f,
            selected_mask=jnp.zeros(test.shape, dtype=bool),
            fdr_level=fdr_float,
            outcome_threshold=thresh,
            null_proportion_regime=null_proportion_regime,
        )

    order = jnp.argsort(cal, stable=True)
    cal_sorted = cal[order]
    ge_count, denom, has_nulls = _conformal_null_counts(
        cal_sorted,
        order,
        test_flat,
        null_mask,
        regime=null_proportion_regime,
    )

    one_plus_c = 1 + ge_count
    sorted_opc = jnp.sort(one_plus_c)
    thresholds = discrete_bh_count_thresholds(
        test_flat.size,
        denom,
        q=q,
        max_denominator=1 + cal_sorted.size,
    )
    max_opc = jnp.max(jnp.where(sorted_opc <= thresholds, sorted_opc, 0))
    has_nan = jnp.any(jnp.isnan(test_flat)) | jnp.any(jnp.isnan(cal)) | outcome_nan
    valid = has_nulls & (~has_nan)
    selected_mask = (valid & (one_plus_c <= max_opc)).reshape(test.shape)

    denom_arr = jnp.asarray(denom, dtype=score_dtype)
    safe_denom = jnp.where(has_nulls, denom_arr, jnp.asarray(1.0, dtype=score_dtype))
    raw_p = one_plus_c.astype(score_dtype) / safe_denom
    p_flat = jnp.where(valid, raw_p, jnp.asarray(jnp.nan, dtype=score_dtype))
    q_flat = benjamini_hochberg_adjust(p_flat)

    return ConformalSelectionResult(
        p_values=p_flat.reshape(test.shape),
        q_values=q_flat.reshape(test.shape),
        selected_mask=selected_mask,
        fdr_level=fdr_float,
        outcome_threshold=thresh,
        null_proportion_regime=null_proportion_regime,
    )


def jomi_post_selection_lower_bound(
    *,
    cal_predictions: ArrayLike,
    cal_targets: ArrayLike,
    cal_selected_mask: ArrayLike,
    test_predictions: ArrayLike,
    alpha: float,
    cal_weights: ArrayLike | None = None,
    test_weight: ArrayLike = 1.0,
) -> jax.Array:
    """Selection-conditional JOMI lower bound for a fixed reference-cohort mask.

    Delegates exact order-statistic and IPCW quantile computation directly to
    :func:`opifex.uncertainty.conformal.scores.ipcw_conformal_quantile`, returning
    ``-inf`` when the reference cohort is underfilled and ``NaN`` if any selected
    calibration residual is ``NaN`` (ignoring unselected ``NaN`` entries).

    Args:
        cal_predictions: 1-D calibration point predictions.
        cal_targets: 1-D calibration observed outcomes.
        cal_selected_mask: 1-D boolean mask identifying the JOMI reference cohort.
        test_predictions: 1-D test point predictions.
        alpha: Static miscoverage level in ``(0, 1)``.
        cal_weights: Optional 1-D non-negative calibration weights (e.g., IPCW).
        test_weight: Non-negative scalar test weight (default ``1.0``).

    Returns:
        1-D array of selection-conditional lower bounds ``test_predictions - q_R``,
        ``-inf`` when underfilled, or ``NaN`` on selected-cohort ``NaN`` inputs.

    Raises:
        ValueError: If inputs are non-1-D, mismatched in length, or ``alpha`` is invalid.
    """
    c_pred = _as_1d_float(cal_predictions, name="cal_predictions")
    c_targ = _as_1d_float(cal_targets, name="cal_targets")
    t_pred = _as_1d_float(test_predictions, name="test_predictions")
    sel_mask = jnp.asarray(cal_selected_mask, dtype=bool)
    if sel_mask.ndim != 1 or sel_mask.shape != c_pred.shape or c_targ.shape != c_pred.shape:
        raise ValueError(
            "cal_predictions, cal_targets, and cal_selected_mask must share the same 1-D "
            f"shape; got {c_pred.shape}, {c_targ.shape}, {sel_mask.shape}."
        )
    weights_arr: jax.Array | None = None
    if cal_weights is not None:
        weights_arr = _as_1d_float(cal_weights, name="cal_weights")
        if weights_arr.shape != c_pred.shape:
            raise ValueError(
                f"cal_weights shape {weights_arr.shape} must match cal_predictions {c_pred.shape}."
            )

    dtype = jnp.result_type(c_pred.dtype, c_targ.dtype, t_pred.dtype, jnp.float32)
    residuals = c_pred.astype(dtype) - c_targ.astype(dtype)
    q_val = _masked_conformal_upper_quantile(
        scores=residuals,
        mask=sel_mask,
        alpha=alpha,
        cal_weights=weights_arr.astype(dtype) if weights_arr is not None else None,
        test_weight=test_weight,
    )
    return t_pred.astype(dtype) - q_val


def _four_world_deferred_lcb_single(
    test_score: jax.Array,
    test_pred: jax.Array,
    ctx: _FourWorldContext,
) -> jax.Array:
    """Compute exact 4-world counterfactual JOMI deferred LCB for one test unit."""
    dtype = ctx.cal_scores.dtype
    int_dtype = ctx.c_test_grid.dtype
    n_cal = ctx.cal_scores.shape[0]
    ind_j = (test_score >= ctx.mu_grid).astype(int_dtype)
    one = jnp.asarray(1, dtype=int_dtype)
    denom_grid = jnp.maximum(one, one + ctx.c_test_grid - ind_j)
    rhs = (
        denom_grid
        * jnp.asarray(n_cal + 1, dtype=int_dtype)
        * jnp.asarray(ctx.q_num, dtype=int_dtype)
    )
    lhs_scale = jnp.asarray(ctx.m_test, dtype=int_dtype) * jnp.asarray(ctx.q_den, dtype=int_dtype)

    def _min_feasible_tau(a_prime: int, b_hyp: int) -> jax.Array:
        numerator = (
            jnp.asarray(a_prime, dtype=int_dtype)
            + ctx.c_null_grid
            + jnp.asarray(b_hyp, dtype=int_dtype) * ind_j
        )
        feasible = numerator * lhs_scale <= rhs
        return jnp.min(jnp.where(feasible, ctx.mu_grid, jnp.asarray(jnp.inf, dtype=dtype)))

    tau_00 = _min_feasible_tau(0, 0)
    tau_10 = _min_feasible_tau(1, 0)
    tau_01 = _min_feasible_tau(0, 1)
    tau_11 = _min_feasible_tau(1, 1)

    ref_1 = jnp.where(ctx.cal_is_null, ctx.cal_scores < tau_00, ctx.cal_scores < tau_10)
    ref_0 = jnp.where(ctx.cal_is_null, ctx.cal_scores < tau_01, ctx.cal_scores < tau_11)

    q_1 = _masked_conformal_upper_quantile(scores=ctx.cal_residuals, mask=ref_1, alpha=ctx.alpha)
    q_0 = _masked_conformal_upper_quantile(scores=ctx.cal_residuals, mask=ref_0, alpha=ctx.alpha)
    l_1 = test_pred - q_1
    l_0 = test_pred - q_0

    thresh_arr = jnp.asarray(ctx.outcome_threshold, dtype=dtype)
    combined = jnp.where(l_0 <= thresh_arr, l_0, jnp.maximum(thresh_arr, l_1))
    return jnp.where(jnp.isnan(l_0) | jnp.isnan(l_1), jnp.asarray(jnp.nan, dtype=dtype), combined)


def jomi_fdr_deferred_lower_bound(
    *,
    cal_scores: ArrayLike,
    cal_predictions: ArrayLike,
    cal_outcomes: ArrayLike,
    test_scores: ArrayLike,
    test_predictions: ArrayLike,
    outcome_threshold: float,
    fdr_level: float,
    alpha: float,
) -> jax.Array:
    """Exact four-world counterfactual JOMI lower bounds for FDR-deferred candidates.

    Implements Jin & Ren (*J. R. Stat. Soc. B* 2025, DOI ``10.1093/jrsssb/qkaf016``,
    Theorem 2) swap-invariance under ``"joint_iid"`` conformal FDR selection at level
    ``fdr_level``. Sorts the combined ``(n + m)`` score grid once and evaluates exact
    integer Benjamini-Hochberg inequalities vectorized with ``jax.vmap``.

    Args:
        cal_scores: 1-D calibration selection scores (higher favors ``Y > c``).
        cal_predictions: 1-D calibration point predictions.
        cal_outcomes: 1-D calibration observed outcomes.
        test_scores: 1-D test selection scores.
        test_predictions: 1-D test point predictions.
        outcome_threshold: Selection threshold ``c`` separating null (``<= c``) from target.
        fdr_level: Static FDR level ``q`` in ``(0, 1)`` used by the selection rule.
        alpha: Static miscoverage level in ``(0, 1)`` for the deferred lower bounds.

    Returns:
        1-D array of selection-conditional lower bounds for each test unit (valid
        conditional on non-selection ``j not in S``), ``-inf`` when underfilled, or
        ``NaN`` if inputs contain ``NaN``.

    Raises:
        ValueError: If shapes mismatch or ``fdr_level`` / ``alpha`` lie outside ``(0, 1)``.
    """
    thresh = _validate_finite_float(outcome_threshold, name="outcome_threshold")
    q_frac = decimal_fraction(fdr_level, name="fdr_level")
    if not (Fraction(0, 1) < q_frac < Fraction(1, 1)):
        raise ValueError(f"fdr_level must lie strictly in (0, 1); got {fdr_level!r}.")

    c_s = _as_1d_float(cal_scores, name="cal_scores")
    c_p = _as_1d_float(cal_predictions, name="cal_predictions")
    c_y = _as_1d_float(cal_outcomes, name="cal_outcomes")
    t_s = _as_1d_float(test_scores, name="test_scores")
    t_p = _as_1d_float(test_predictions, name="test_predictions")
    if not (c_s.shape == c_p.shape == c_y.shape):
        raise ValueError(
            "cal_scores, cal_predictions, and cal_outcomes must share the same 1-D shape; "
            f"got {c_s.shape}, {c_p.shape}, {c_y.shape}."
        )
    if t_s.shape != t_p.shape:
        raise ValueError(
            f"test_scores and test_predictions must match in shape; got {t_s.shape} vs {t_p.shape}."
        )

    dtype = jnp.result_type(c_s.dtype, c_p.dtype, c_y.dtype, t_s.dtype, t_p.dtype, jnp.float32)
    c_s = c_s.astype(dtype)
    c_p = c_p.astype(dtype)
    c_y = c_y.astype(dtype)
    t_s = t_s.astype(dtype)
    t_p = t_p.astype(dtype)

    has_nan = (
        jnp.any(jnp.isnan(c_s))
        | jnp.any(jnp.isnan(c_p))
        | jnp.any(jnp.isnan(c_y))
        | jnp.any(jnp.isnan(t_s))
        | jnp.any(jnp.isnan(t_p))
    )
    cal_is_null = c_y <= jnp.asarray(thresh, dtype=dtype)
    cal_residuals = c_p - c_y

    mu_grid = jnp.sort(jnp.concatenate([c_s, t_s], axis=0))
    c_null_grid, _ = _sorted_null_ge_counts(c_s, cal_is_null, mu_grid)
    test_sorted = jnp.sort(t_s)
    m_test = t_s.shape[0]
    int_dtype = jnp.int64 if dtype == jnp.float64 else jnp.int32
    c_test_grid = jnp.asarray(m_test, dtype=int_dtype) - jnp.searchsorted(
        test_sorted, mu_grid, side="left"
    ).astype(int_dtype)

    ctx = _FourWorldContext(
        cal_scores=c_s,
        cal_residuals=cal_residuals,
        cal_is_null=cal_is_null,
        mu_grid=mu_grid,
        c_null_grid=c_null_grid.astype(int_dtype),
        c_test_grid=c_test_grid,
        m_test=m_test,
        q_num=q_frac.numerator,
        q_den=q_frac.denominator,
        outcome_threshold=thresh,
        alpha=alpha,
    )
    lcbs = jax.vmap(lambda ts, tp: _four_world_deferred_lcb_single(ts, tp, ctx))(t_s, t_p)
    return jnp.where(has_nan, jnp.asarray(jnp.nan, dtype=dtype), lcbs)


__all__ = [
    "ConformalSelectionResult",
    "NullProportionRegime",
    "conformal_fdr_selection",
    "jomi_fdr_deferred_lower_bound",
    "jomi_post_selection_lower_bound",
]
