"""Conformal score functions and finite-sample quantile correction.

Score functions and the rank-based quantile rule are the bedrock of split
conformal prediction:

* :func:`absolute_residual_score` — split-conformal score for a point
  predictor ``|y - ŷ|`` (Lei et al. 2018, JASA).
* :func:`cqr_score` — CQR score ``max(lo - y, y - hi)`` (Romano, Patterson,
  Candes 2019, arXiv:1905.03222).
* :func:`conformal_quantile` — finite-sample-corrected
  ``ceil((n + 1)(1 - alpha))``-th smallest order statistic, ``+inf`` when that
  rank exceeds ``n`` (:func:`minimum_calibration_size` gives the smallest ``n``
  that attains ``1 - alpha``).

Functions are pure ``jax.Array → jax.Array`` so they jit / vmap cleanly.
"""

from __future__ import annotations

import functools
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
from calibrax.statistics import (
    conformal_quantile_rank,
    decimal_fraction,
    minimum_conformal_calibration_size,
)
from substrax.math import working_float_dtype
from substrax.solver import nan_when_false


def absolute_residual_score(*, predictions: jax.Array, targets: jax.Array) -> jax.Array:
    """Split-conformal score ``|y - ŷ|`` per Lei et al. 2018."""
    return jnp.abs(targets - predictions)


def cqr_score(*, lower: jax.Array, upper: jax.Array, targets: jax.Array) -> jax.Array:
    """CQR score ``max(lo - y, y - hi)`` per Romano, Patterson, Candes 2019."""
    return jnp.maximum(lower - targets, targets - upper)


def minimum_calibration_size(*, alpha: float) -> int:
    """Smallest calibration size whose ``(1 - alpha)`` conformal quantile exists.

    The finite-sample rank is ``ceil((n + 1)(1 - alpha)) / n``. It is a rank of
    ``n`` scores only while ``ceil((n + 1)(1 - alpha)) <= n``, which first holds
    at ``n = ceil(1 / alpha) - 1``. Below it no threshold attains ``1 - alpha``
    and :func:`conformal_quantile` returns ``+inf``.

    Args:
        alpha: Static miscoverage level in ``(0, 1)`` (validated via
            :func:`calibrax.statistics.minimum_conformal_calibration_size`, raising
            ``ValueError`` outside ``(0, 1)`` and ``TypeError`` if traced or ``bfloat16``).

    Returns:
        The smallest usable calibration size, e.g. 9 at ``alpha=0.1``.
    """
    return minimum_conformal_calibration_size(alpha)


def conformal_quantile(*, scores: jax.Array, alpha: float) -> jax.Array:
    """Finite-sample-corrected ``(1 - alpha)`` order statistic of ``scores``.

    Selects the exact ``k = ceil((n + 1)(1 - alpha))``-th smallest element of
    ``scores`` (the discrete order-statistic quantile rule of Vovk, Gammerman &
    Shafer 2005; Lei et al. 2018, *JASA* 113(523), 1094-1111; Angelopoulos &
    Bates 2023, *Found. Trends Mach. Learn.* 16(4), 494-591), guaranteeing
    marginal coverage at least ``1 - alpha`` for exchangeable samples.

    When ``ceil((n + 1)(1 - alpha)) > n`` the required rank exceeds ``n``: no
    threshold drawn from ``scores`` attains ``1 - alpha``, and the conformal
    quantile is ``+inf`` (Vovk, Gammerman & Shafer 2005; Lei et al. 2018, §2.1).
    Returning the largest score instead would cap marginal coverage at
    ``n / (n + 1) < 1 - alpha`` with nothing to distinguish it from a valid
    threshold. Use :func:`minimum_calibration_size` to check ``n`` up front.

    ``n`` and ``alpha`` are static, so the branch is resolved at trace time and
    this stays jit- and vmap-compatible.

    Args:
        scores: 1-D array of nonconformity scores.
        alpha: Static miscoverage level in ``(0, 1)`` (validated via
            :func:`calibrax.statistics.conformal_quantile_rank`, raising ``TypeError``
            when traced or ``bfloat16``).

    Returns:
        Scalar ``ceil((n + 1)(1 - alpha))``-th order statistic, ``+inf`` when
        ``scores`` has fewer than :func:`minimum_calibration_size` elements, or
        ``NaN`` if ``scores`` contains ``NaN``.

    Raises:
        ValueError: When ``alpha`` lies outside ``(0, 1)`` or ``scores`` is not a
            non-empty 1-D array.
    """
    if scores.ndim != 1 or scores.shape[0] < 1:
        raise ValueError(f"scores must be a non-empty 1-D array; got shape {scores.shape}.")
    n = scores.shape[0]
    needed_rank = conformal_quantile_rank(n, alpha)
    dtype = working_float_dtype(scores)
    scores_f = jnp.asarray(scores, dtype=dtype)
    has_nan = jnp.any(jnp.isnan(scores_f))
    if needed_rank > n:
        return nan_when_false(~has_nan, jnp.asarray(jnp.inf, dtype=dtype))
    return nan_when_false(~has_nan, jnp.sort(scores_f)[needed_rank - 1])


def signed_lower_residual_score(
    *,
    predictions: jax.Array,
    targets: jax.Array,
    cutoff: float | jax.Array | None = None,
    scales: jax.Array | None = None,
    truncate_predictions: bool = False,
    scale_floor: float = 1e-6,
) -> jax.Array:
    """One-sided signed nonconformity score for lower conformal bounds.

    Computes ``(f_trunc - y_trunc) / sigma_+`` so positive scores penalize outcomes falling
    below the predictor (Candès, Lei & Ren 2023, JRSS-B 85(1):24-45).

    Args:
        predictions: Point or conditional lower-quantile predictions.
        targets: Observed outcomes (truncated at ``cutoff`` when ``cutoff`` is supplied).
        cutoff: Optional censoring cutoff ``c_0`` applied via ``min(targets, cutoff)``.
        scales: Optional positive local uncertainty scales ``sigma(X)``.
        truncate_predictions: When ``True``, replaces ``predictions`` by
            ``min(predictions, cutoff)`` for quantile-equivariant CQR scoring.
        scale_floor: Strictly positive lower clamp applied to ``scales``.

    Returns:
        1-D or batched array of signed nonconformity scores.

    Raises:
        ValueError: When ``scale_floor <= 0`` or concrete ``scales`` contain non-positive values.
    """
    if scale_floor <= 0.0:
        raise ValueError(f"scale_floor must be strictly positive; got {scale_floor!r}.")
    dtype = working_float_dtype(predictions, targets)
    preds = jnp.asarray(predictions, dtype=dtype)
    targs = jnp.asarray(targets, dtype=dtype)

    if cutoff is not None:
        c0 = jnp.asarray(cutoff, dtype=dtype)
        safe_targs = jnp.where(jnp.isfinite(targs), targs, c0)
        y_eff = jnp.where(jnp.isneginf(targs), targs, jnp.minimum(safe_targs, c0))
        f_eff = (
            jnp.where(jnp.isfinite(preds), jnp.minimum(preds, c0), c0)
            if truncate_predictions
            else preds
        )
    else:
        y_eff = targs
        f_eff = preds

    residual = f_eff - y_eff
    if scales is None:
        return residual

    scale_arr = jnp.asarray(scales, dtype=dtype)
    try:
        all_pos = bool(jnp.all(scale_arr > 0))
    except jax.errors.TracerBoolConversionError:
        all_pos = True
    if not all_pos:
        raise ValueError("scales must be strictly positive.")
    return residual / jnp.maximum(scale_arr, jnp.asarray(scale_floor, dtype=dtype))


def effective_sample_size(weights: jax.Array) -> jax.Array:
    """Kish's effective sample size ``(sum w_i)^2 / sum w_i^2`` with underflow-safe scaling.

    Defined for finite, non-negative weights. Rescales weights by the largest finite
    magnitude ``stop_gradient(max(|w_finite|))`` before squaring so tiny normal positive
    weights (down to ``finfo(dtype).tiny``, e.g. ``1e-35`` in ``float32``) never underflow
    ``w^2`` to ``0`` and large finite weights (up to ``finfo(dtype).max``) never overflow,
    while remaining exact on uniform weights, returning ``0.0`` for empty or all-zero
    weights, and returning ``NaN`` when any weight is ``±inf`` or ``NaN``.

    Args:
        weights: Finite, non-negative calibration weights.

    Returns:
        Scalar ``jax.Array`` in ``[0, n]`` (``0.0`` when weights are empty or all zero;
        ``NaN`` when any weight is non-finite).
    """
    w = weights if isinstance(weights, jax.Array) else jnp.asarray(weights)
    dtype = working_float_dtype(w.dtype)
    w_f = w if w.dtype == dtype else w.astype(dtype)
    zero = jnp.zeros((), dtype=dtype)
    if w_f.size == 0:
        return zero
    one = jnp.ones((), dtype=dtype)
    finite_abs = jnp.where(jnp.isfinite(w_f), jnp.abs(w_f), zero)
    max_abs = jnp.max(finite_abs)
    safe_scale = jax.lax.stop_gradient(jnp.where(max_abs > zero, max_abs, one))
    scaled = w_f / safe_scale
    sum_w = jnp.sum(scaled)
    sum_sq = jnp.sum(scaled * scaled)
    has_mass = ~(sum_sq <= zero)
    return jnp.where(has_mass, (sum_w * sum_w) / jnp.where(has_mass, sum_sq, one), zero)


def _require_valid_weights(calibration_weights: jax.Array, w_test_arr: jax.Array) -> None:
    """Reject concrete negative weights and ``+inf`` calibration weights."""
    try:
        has_negative = bool(jnp.any(calibration_weights < 0)) or bool(w_test_arr < 0)
        has_posinf_cal = bool(jnp.any(jnp.isposinf(calibration_weights)))
    except jax.errors.TracerBoolConversionError:
        has_negative = False
        has_posinf_cal = False
    if has_negative:
        raise ValueError("calibration_weights and test_weight must be non-negative.")
    if has_posinf_cal:
        raise ValueError("calibration_weights must be finite; +inf is only valid for test_weight.")


@functools.lru_cache(maxsize=16)
def _active_rank_table(n: int, alpha_type: type, alpha_bits: bytes) -> np.ndarray:
    """Cache 1-based exact conformal ranks ``[1, r(1), ..., r(n)]`` in ``int32``."""
    alpha_obj = np.frombuffer(alpha_bits, dtype=np.float64)[0]
    alpha_val = float(alpha_obj) if alpha_type is float else np.dtype(alpha_type).type(alpha_obj)
    ranks = [1] + [min(conformal_quantile_rank(m, alpha_val), m + 1) for m in range(1, n + 1)]
    return np.asarray(ranks, dtype=np.int32)


def _lookup_active_rank_table(n: int, alpha: float) -> jax.Array:
    """Return ``(n + 1,)`` ``int32`` exact ranks after static ``alpha`` validation."""
    alpha_type = type(alpha) if isinstance(alpha, np.floating) else float
    alpha_bits = np.float64(alpha).tobytes()
    return jnp.asarray(_active_rank_table(n, alpha_type, alpha_bits), dtype=jnp.int32)


def _split_significand(x: jax.Array, half_bits: int) -> tuple[jax.Array, jax.Array]:
    """Split finite non-negative ``x`` into exact ``x_hi + x_lo`` without mul-sub contraction.

    Extracts the top ``half_bits`` significand bits via ``frexp``/``floor``/``ldexp`` rather
    than Veltkamp's ``sigma * x - x`` multiply-subtract, so compiler FMA contraction on CPU or
    GPU cannot alter the split (Higham 2002, §4.4).
    """
    mant, exp = jnp.frexp(x)
    mant_hi = jnp.ldexp(jnp.floor(jnp.ldexp(mant, half_bits)), -half_bits)
    x_hi = jnp.ldexp(mant_hi, exp)
    return x_hi, x - x_hi


def _two_prod_exact(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact floating-point product ``p + err = a * b`` via contraction-safe splitting.

    When non-negative ``a`` fits in ``2 * ((nmant + 1) // 2)`` significand bits (``< 2^24`` in
    ``float32``, ``< 2^52`` in ``float64``) and ``b`` is a normal non-negative float of the
    same dtype, each split component has at most ``half_bits`` (or ``half_bits + 1`` for
    ``b_lo`` in ``float64``) bits, so all four partial products and error sums are exact with
    or without FMA contraction (Higham 2002, §4.4).
    """
    half_bits = (jnp.finfo(a.dtype).nmant + 1) // 2
    p = a * b
    a_hi, a_lo = _split_significand(a, half_bits)
    b_hi, b_lo = _split_significand(b, half_bits)
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def _exact_rational_cdf_ge(
    prefix: jax.Array,
    total: jax.Array,
    *,
    alpha: float,
) -> jax.Array:
    """Test ``prefix / total >= 1 - alpha`` using exact ``decimal_fraction(alpha)`` arithmetic.

    Evaluates ``den * prefix >= num * total`` for ``num / den = 1 - decimal_fraction(alpha)``
    without rounding ``1 - alpha`` or ``prefix / total`` whenever ``num`` and ``den`` fit in
    ``2 * ((nmant + 1) // 2)`` significand bits; falls back to ``(prefix / total) >= q_float``
    only when ``alpha``'s decimal fraction exceeds that bit budget.
    """
    dtype = prefix.dtype
    prefix_sg = jax.lax.stop_gradient(prefix)
    total_sg = jax.lax.stop_gradient(total)
    pos_prefix = prefix_sg > 0.0
    exact_q = Fraction(1) - decimal_fraction(alpha)
    half_bits = (jnp.finfo(dtype).nmant + 1) // 2
    max_exact_int = 1 << (2 * half_bits)
    if max(exact_q.numerator, exact_q.denominator) < max_exact_int:
        num_f = jnp.asarray(exact_q.numerator, dtype=dtype)
        den_f = jnp.asarray(exact_q.denominator, dtype=dtype)
        p1, e1 = _two_prod_exact(den_f, prefix_sg)
        p2, e2 = _two_prod_exact(num_f, total_sg)
        return pos_prefix & ((p1 > p2) | ((p1 == p2) & (e1 >= e2)))

    safe_total = jnp.where(total_sg > 0.0, total_sg, jnp.ones_like(total_sg))
    q_float = jnp.asarray(float(exact_q), dtype=dtype)
    return pos_prefix & ((prefix_sg / jnp.broadcast_to(safe_total, prefix_sg.shape)) >= q_float)


def _validate_ipcw_quantile_inputs(
    *,
    scores: jax.Array,
    calibration_weights: jax.Array,
    test_weight: jax.Array | float,
    alpha: float,
) -> None:
    """Validate shapes, static ``alpha`` bounds, and concrete weight validity."""
    if scores.ndim != 1 or calibration_weights.ndim != 1:
        raise ValueError(
            "scores and calibration_weights must be non-empty 1-D arrays of matching shape; "
            f"got {scores.shape} and {calibration_weights.shape}."
        )
    if scores.shape != calibration_weights.shape or scores.shape[0] < 1:
        raise ValueError(
            "scores and calibration_weights must be non-empty 1-D arrays of matching shape; "
            f"got {scores.shape} and {calibration_weights.shape}."
        )
    _ = conformal_quantile_rank(scores.shape[0], alpha)
    w_test_arr = jnp.asarray(test_weight)
    if w_test_arr.ndim != 0:
        raise ValueError(f"test_weight must be a scalar (0-D); got shape {w_test_arr.shape}.")
    _require_valid_weights(calibration_weights, w_test_arr)


def ipcw_conformal_quantile(
    *,
    scores: jax.Array,
    calibration_weights: jax.Array,
    test_weight: jax.Array | float,
    alpha: float,
) -> jax.Array:
    """Weighted ``(1 - alpha)`` conformal quantile with test mass at ``+inf``.

    Implements Eqs. (7)-(8) and (10) of Tibshirani, Foygel Barber, Candès & Ramdas (2019,
    NeurIPS, arXiv:1904.06019) over ``n`` finite-weight calibration atoms plus the test
    atom ``w_{n+1}(x)`` placed at ``+inf``. Calibration weights must be finite and
    non-negative; ``test_weight == +inf`` assigns unit mass ``p_inf(x) = 1`` at ``+inf``
    and returns ``+inf`` (Lei & Candès 2021, Algorithm 1, Step 4). Excluded calibration
    entries (``calibration_weights == 0``) are mapped to ``+inf`` before sorting so
    zero-weight points can never be selected as a finite quantile, and ``+inf`` is
    returned whenever ``sum_i p_i(x) < 1 - alpha``.

    Finite weights are rescaled by an exact power of two (``frexp``/``ldexp``) to avoid
    ``float32`` ``cumsum`` overflow without altering significand bits. Whenever all strictly
    positive effective weights (including ``test_weight``) are equal, selects the exact
    ``conformal_quantile_rank(n_active, alpha)`` order statistic. For general weights, the
    threshold comparison against ``1 - decimal_fraction(alpha)`` is exact whenever the
    rescaled cumulative weight sums are exact in the working dtype and the rational
    numerator and denominator of ``1 - alpha`` fit in ``2 * ((nmant + 1) // 2)`` significand
    bits (``< 2^24`` in ``float32``, ``< 2^52`` in ``float64``); when ``alpha``'s decimal
    fraction exceeds that bit budget, it falls back to ``(prefix / total) >= float(1 - alpha)``
    (noting that ``float32`` division is not guaranteed IEEE-754 correctly rounded on all XLA
    backends). For a cumulative-weight tie that falls under ``cumsum`` or fallback-division
    rounding, the selected score may shift to an adjacent atom.

    Args:
        scores: 1-D array of calibration nonconformity scores of shape ``(n,)``.
        calibration_weights: 1-D array of finite non-negative weights of shape ``(n,)``
            (validated via ``_validate_ipcw_quantile_inputs``, raising ``ValueError``
            when shapes mismatch or concrete entries are negative or ``+inf``).
        test_weight: Non-negative scalar test-point weight ``w_{n+1}(x)`` (finite or ``+inf``).
        alpha: Static miscoverage level in ``(0, 1)`` (raising ``ValueError`` outside
            ``(0, 1)`` and ``TypeError`` if ``bfloat16`` or traced).

    Returns:
        Scalar ``jax.Array`` weighted conformal threshold (finite, ``+inf``, or ``NaN``).
    """
    _validate_ipcw_quantile_inputs(
        scores=scores,
        calibration_weights=calibration_weights,
        test_weight=test_weight,
        alpha=alpha,
    )
    n_total = scores.shape[0]
    rank_table = _lookup_active_rank_table(n_total, alpha)
    dtype = working_float_dtype(scores, calibration_weights, test_weight)
    scores_f = jnp.asarray(scores, dtype=dtype)
    weights_f = jnp.asarray(calibration_weights, dtype=dtype)
    w_test = jnp.asarray(test_weight, dtype=dtype)

    has_invalid = (
        jnp.any(jnp.isnan(scores_f))
        | jnp.any(jnp.isnan(weights_f))
        | jnp.isnan(w_test)
        | jnp.any(weights_f < 0.0)
        | (w_test < 0.0)
        | jnp.any(jnp.isposinf(weights_f))
    )
    aug_weights = jnp.concatenate([weights_f, w_test[None]], axis=0)
    clean_weights = jnp.where(has_invalid, jnp.zeros_like(aug_weights), aug_weights)
    has_posinf_test = jnp.isposinf(clean_weights[-1])
    finite_weights = jnp.where(
        has_posinf_test, jnp.isposinf(clean_weights).astype(dtype), clean_weights
    )
    active_scores = jnp.where(
        finite_weights[:-1] > 0.0, scores_f, jnp.asarray(jnp.inf, dtype=dtype)
    )
    aug_scores = jnp.concatenate([active_scores, jnp.asarray([jnp.inf], dtype=dtype)], axis=0)

    w_max = jnp.max(finite_weights)
    pos_mask = finite_weights > 0.0
    n_active = jnp.sum(pos_mask[:-1].astype(jnp.int32))
    all_pos_equal = (
        (w_max > 0.0)
        & (finite_weights[-1] > 0.0)
        & jnp.all(jnp.where(pos_mask, finite_weights == w_max, True))
    )
    finite_w_sg = jax.lax.stop_gradient(finite_weights)
    safe_max = jnp.where(w_max > 0.0, jax.lax.stop_gradient(w_max), jnp.ones_like(w_max))
    _, max_exp = jnp.frexp(safe_max)
    scaled_weights = jnp.ldexp(finite_w_sg, -max_exp)

    order = jnp.argsort(aug_scores, stable=True)
    sorted_scores = aug_scores[order]
    sorted_weights = scaled_weights[order]
    prefix = jnp.cumsum(sorted_weights)
    total = prefix[-1]

    reached = _exact_rational_cdf_ge(prefix, total, alpha=alpha)
    idx = jnp.where(jnp.any(reached), jnp.argmax(reached), sorted_scores.shape[0] - 1)
    idx = jnp.where(all_pos_equal, rank_table[n_active] - jnp.int32(1), idx)
    quantile = jnp.where(total > 0.0, sorted_scores[idx], jnp.asarray(jnp.inf, dtype=dtype))
    return nan_when_false(~has_invalid, quantile)
