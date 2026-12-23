"""Time-series conformal: EnbPI, ACI, Conformal PID Control, and DtACI.

References (canonical):
* Xu, Xie 2021 — "Conformal Prediction Interval for Dynamic Time-Series"
  (EnbPI, arXiv:2010.09107). Sliding residual window updated online
  without retraining; coverage is an approximate marginal guarantee.
* Gibbs, Candès 2021 — "Adaptive Conformal Inference Under Distribution
  Shift" (arXiv:2106.00170). Online ``alpha`` update via a stochastic
  recursion that achieves long-run marginal coverage regardless of
  exchangeability.
* Angelopoulos, Candès, Tibshirani 2023 — "Conformal PID Control for Time
  Series Prediction" (NeurIPS 2023, arXiv:2307.16895). Quantile tracking +
  Neumaier/Dekker compensated error integration + scorecaster.
* Gibbs, Candès 2024 — "Conformal Inference for Online Prediction with
  Arbitrary Distribution Shifts" (DtACI, JMLR 25(162):1-36). Online
  exponential-weights aggregation with fixed-share mixing over candidate
  step sizes.
* Neumaier 1974 — "Rundungsfehleranalyse einiger Verfahren zur Summation
  endlicher Summen" (ZAMM 54(1):39-51).

State containers follow Pattern B (``flax.struct.dataclass(slots=True,
kw_only=True)``); the update kernels are pure pytree-in / pytree-out
transformations and trace cleanly under ``jax.jit``.
"""

from __future__ import annotations

import dataclasses as dc
import math
from fractions import Fraction
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from calibrax.statistics import decimal_fraction
from flax import struct
from substrax.solver import nan_when_false

from opifex.uncertainty.types import (
    MetadataItems,
    PredictionInterval,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from jax.typing import DTypeLike


# ---------------------------------------------------------------------------
# EnbPI: sliding residual window
# ---------------------------------------------------------------------------


@struct.dataclass(slots=True, kw_only=True)
class EnbPIState:
    """Fitted state for an EnbPI predictor.

    ``residual_window`` is a fixed-size 1-D rolling buffer; ``enbpi_update``
    returns a fresh state with the oldest element dropped and the new
    residual appended.
    """

    residual_window: jax.Array
    alpha: float = struct.field(pytree_node=False)


def enbpi_update(*, state: EnbPIState, new_residual: jax.Array) -> EnbPIState:
    """Slide the residual window: drop the oldest entry, append ``new_residual``."""
    new_window = jnp.concatenate([state.residual_window[1:], new_residual[None]])
    return dc.replace(state, residual_window=new_window)


def enbpi_predict(*, state: EnbPIState, predictions: jax.Array) -> PredictionInterval:
    """Compute an EnbPI prediction interval ``predictions ± quantile(|residuals|, 1 - alpha)``.

    Matches Xu & Xie 2021 (EnbPI, arXiv:2010.09107, Algorithm 1): the
    empirical ``(1 - alpha)``-quantile of the sliding window of ``T``
    absolute residuals ``|ε̂_t|`` using conservative ``'higher'`` order
    selection.
    """
    residuals = jnp.abs(state.residual_window)
    n_residuals = residuals.shape[0]
    if n_residuals < 1:
        raise ValueError("EnbPI residual_window must be non-empty.")
    # Compute the exact 'higher' order-statistic index on host in exact rationals so
    # integer windows work and float32/float64 never drift on 1 - alpha.
    rank = math.ceil((Fraction(1) - decimal_fraction(state.alpha)) * (n_residuals - 1))
    idx = min(max(rank, 0), n_residuals - 1)
    sorted_residuals = jnp.sort(residuals)
    if jnp.issubdtype(residuals.dtype, jnp.floating):
        raw_threshold = jnp.where(
            jnp.isnan(sorted_residuals[-1]),
            sorted_residuals[-1],
            sorted_residuals[idx],
        )
    else:
        raw_threshold = sorted_residuals[idx]
    threshold = raw_threshold.astype(predictions.dtype)
    metadata: MetadataItems = (
        ("method", "enbpi"),
        ("alpha", float(state.alpha)),
        ("window_size", int(state.residual_window.shape[0])),
        ("assumption_status", "approximate_marginal"),
    )
    return PredictionInterval(
        lower=predictions - threshold,
        upper=predictions + threshold,
        coverage=1.0 - state.alpha,
        method="enbpi",
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Adaptive Conformal Inference (ACI)
# ---------------------------------------------------------------------------


@struct.dataclass(slots=True, kw_only=True)
class AdaptiveConformalState:
    r"""Running state for Gibbs-Candes Adaptive Conformal Inference.

    ``current_alpha`` is the live miscoverage level driving the prediction
    interval width; it drifts up when observations land outside the
    interval and down when they land inside, following the recursion
    ``alpha_{t+1} = alpha_t + lr * (target_alpha - 1_{y_t \notin C_t})``.
    """

    current_alpha: jax.Array
    target_alpha: float = struct.field(pytree_node=False)
    learning_rate: float = struct.field(pytree_node=False)


def aci_update(
    *, state: AdaptiveConformalState, was_covered: jax.Array | bool
) -> AdaptiveConformalState:
    """One ACI update step (Gibbs & Candès 2021, arXiv:2106.00170).

    Canonical recursion::

        alpha_{t+1} = alpha_t + lr * (target_alpha - 1{y_t not in C_t})

    where the indicator is 1 when *uncovered*.

    Args:
        state: Current ACI state.
        was_covered: ``True`` when the latest observation fell inside the
            interval; ``False`` otherwise. Accepts either a Python ``bool``
            or a 0-d boolean ``jax.Array`` (for jit-compatibility).

    Returns:
        Fresh :class:`AdaptiveConformalState` with the updated
        ``current_alpha``.

    """
    dtype = state.current_alpha.dtype
    covered_int = jnp.asarray(was_covered, dtype=dtype)
    uncovered_indicator = jnp.ones((), dtype=dtype) - covered_int
    lr = jnp.asarray(state.learning_rate, dtype=dtype)
    target = jnp.asarray(state.target_alpha, dtype=dtype)
    update_step = lr * (target - uncovered_indicator)
    return dc.replace(state, current_alpha=state.current_alpha + update_step)


def aci_metadata(*, state: AdaptiveConformalState) -> MetadataItems:
    """Return ACI metadata for downstream consumers.

    Records the canonical assumption status (``long_run_marginal``) — ACI
    does NOT claim finite-sample coverage; the guarantee is asymptotic.
    """
    return (
        ("method", "adaptive_conformal_inference"),
        ("target_alpha", float(state.target_alpha)),
        ("learning_rate", float(state.learning_rate)),
        ("current_alpha", float(state.current_alpha)),
        ("assumption_status", "long_run_marginal"),
    )


# ---------------------------------------------------------------------------
# Conformal PID Control (Angelopoulos, Candès & Tibshirani 2023)
# ---------------------------------------------------------------------------


def _neumaier_scalar(
    total: jax.Array,
    comp: jax.Array,
    increment: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Neumaier (1974) compensated scalar addition in working floating dtype."""
    next_total = total + increment
    next_comp = comp + jnp.where(
        jnp.abs(total) >= jnp.abs(increment),
        (total - next_total) + increment,
        (increment - next_total) + total,
    )
    return next_total, next_comp


def _dekker_split_alpha(target_alpha: float, dtype: jnp.dtype) -> tuple[float, float]:
    """Split ``target_alpha = alpha_hi + alpha_lo`` in host float64 for zero float32 drift."""
    np_dtype = np.dtype(dtype)
    hi = float(np.asarray(target_alpha, dtype=np_dtype))
    lo = float(np.asarray(target_alpha - hi, dtype=np_dtype))
    return hi, lo


@struct.dataclass(slots=True, kw_only=True)
class ConformalPIDState:
    r"""Running state for Conformal PID Control (Angelopoulos, Candès & Tibshirani 2023).

    Uses Neumaier compensated accumulation ``(err_sum, err_comp)`` paired with a
    compile-time Dekker split ``target_alpha = alpha_hi + alpha_lo`` so long-horizon
    ``float32`` error integration does not suffer binary-quantization or summation drift.

    Attributes:
        quantile: Current conformal threshold iterate :math:`q_t`.
        last_threshold: Most recently issued combined P + I + D threshold
            :math:`q_t^{\text{PID}} = q_t + I_t + r_t` used for closed-loop error feedback.
        err_sum: High-order part of the compensated cumulative miscoverage error.
        err_comp: Neumaier low-order compensation term for ``err_sum``.
        step: Integer step counter :math:`t \ge 0` (used for optional power-law decay).
        target_alpha: Target miscoverage rate :math:`\alpha \in (0, 1)`.
        alpha_hi: Nearest working-dtype representation of ``target_alpha``.
        alpha_lo: Working-dtype rounding residual ``target_alpha - alpha_hi``.
        learning_rate: Proportional quantile-tracking gain :math:`\eta \ge 0`.
        integral_scale: Saturation scale :math:`K_I \ge 0` for the integral term.
        saturation_const: Tangent saturation factor :math:`c_{\text{sat}} \ge 0`
            (``0.0`` selects a linear integrator ``integral_scale * err_int``).
        decay_power: Optional learning-rate decay exponent :math:`p \in [0, 1]`
            (:math:`\eta_t = \eta / (t + 1)^p`, subsuming Decay-OGD).
    """

    quantile: jax.Array
    last_threshold: jax.Array
    err_sum: jax.Array
    err_comp: jax.Array
    step: jax.Array
    target_alpha: float = struct.field(pytree_node=False)
    alpha_hi: float = struct.field(pytree_node=False)
    alpha_lo: float = struct.field(pytree_node=False)
    learning_rate: float = struct.field(pytree_node=False)
    integral_scale: float = struct.field(pytree_node=False)
    saturation_const: float = struct.field(pytree_node=False)
    decay_power: float = struct.field(pytree_node=False)


def conformal_pid_init(
    *,
    init_quantile: jax.Array | float,
    target_alpha: float,
    learning_rate: float = 0.05,
    integral_scale: float = 0.0,
    saturation_const: float = 0.0,
    decay_power: float = 0.0,
    init_scorecast: jax.Array | float = 0.0,
    dtype: DTypeLike | None = None,
) -> ConformalPIDState:
    r"""Initialize a :class:`ConformalPIDState` with Dekker-split ``target_alpha``.

    Args:
        init_quantile: Initial conformal threshold :math:`q_0`.
        target_alpha: Target miscoverage level in ``(0, 1)``.
        learning_rate: Proportional step size :math:`\eta \ge 0`.
        integral_scale: Integral feedback gain :math:`K_I \ge 0`.
        saturation_const: Tangent saturation constant :math:`c_{\text{sat}} \ge 0`
            (``0.0`` uses linear integral feedback).
        decay_power: Power-law learning-rate decay exponent in ``[0, 1]``.
        init_scorecast: Initial forecast term :math:`r_0` included in ``last_threshold``.
        dtype: Optional floating dtype (inferred from ``init_quantile`` if ``None``).

    Returns:
        Initialized :class:`ConformalPIDState`.

    Raises:
        ValueError: If ``target_alpha`` is not in ``(0, 1)`` or gains/decay are invalid.
    """
    if not (0.0 < target_alpha < 1.0):
        raise ValueError(f"target_alpha must be in (0, 1); got {target_alpha}.")
    if learning_rate < 0.0 or integral_scale < 0.0 or saturation_const < 0.0:
        raise ValueError("learning_rate, integral_scale, and saturation_const must be >= 0.")
    if not (0.0 <= decay_power <= 1.0):
        raise ValueError(f"decay_power must be in [0, 1]; got {decay_power}.")

    q0 = jnp.asarray(init_quantile) if dtype is None else jnp.asarray(init_quantile, dtype=dtype)
    if not jnp.issubdtype(q0.dtype, jnp.floating):
        q0 = q0.astype(jax.dtypes.canonicalize_dtype(jnp.float_))
    alpha_hi, alpha_lo = _dekker_split_alpha(target_alpha, q0.dtype)
    zero = jnp.zeros_like(q0)
    return ConformalPIDState(
        quantile=q0,
        last_threshold=q0 + jnp.asarray(init_scorecast, dtype=q0.dtype),
        err_sum=zero,
        err_comp=zero,
        step=jnp.zeros((), dtype=jnp.int32),
        target_alpha=float(target_alpha),
        alpha_hi=alpha_hi,
        alpha_lo=alpha_lo,
        learning_rate=float(learning_rate),
        integral_scale=float(integral_scale),
        saturation_const=float(saturation_const),
        decay_power=float(decay_power),
    )


def conformal_pid_update(
    *,
    state: ConformalPIDState,
    score: jax.Array,
    scorecast: jax.Array | float = 0.0,
) -> tuple[ConformalPIDState, jax.Array]:
    """Perform one closed-loop Conformal PID update and return ``(next_state, next_threshold)``.

    Args:
        state: Current :class:`ConformalPIDState`.
        score: Observed nonconformity score :math:`s_t`. Non-finite scores propagate ``NaN``
            rather than silently registering as covered.
        scorecast: Optional forecast adjustment :math:`r_{t+1}` (D-term, default ``0.0``).

    Returns:
        Tuple ``(next_state, next_threshold)`` where ``next_threshold`` is the
        combined P + I + D threshold :math:`q_{t+1} + I_{t+1} + r_{t+1}`.
    """
    dtype = state.quantile.dtype
    score_arr = jnp.asarray(score, dtype=dtype)
    scorecast_arr = jnp.asarray(scorecast, dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)

    # Closed-loop miscoverage indicator against the full issued P + I + D threshold;
    # propagate non-finite scores without constructing an eager NaN literal.
    raw_err = jnp.where(score_arr > state.last_threshold, one, zero)
    err_t = nan_when_false(jnp.isfinite(score_arr), raw_err)
    a_hi = jnp.asarray(state.alpha_hi, dtype=dtype)
    a_lo = jnp.asarray(state.alpha_lo, dtype=dtype)

    # Compensated update for (err_t - target_alpha): add exact err_t, -alpha_hi, and
    # -alpha_lo separately so float32 subtraction (1.0 - alpha_hi) never loses low bits.
    err_sum_0, err_comp_0 = _neumaier_scalar(state.err_sum, state.err_comp, err_t)
    err_sum_1, err_comp_1 = _neumaier_scalar(err_sum_0, err_comp_0, -a_hi)
    err_sum_next, err_comp_next = _neumaier_scalar(err_sum_1, err_comp_1, -a_lo)
    err_total = err_sum_next + err_comp_next

    step_next = state.step + jnp.int32(1)
    lr_base = jnp.asarray(state.learning_rate, dtype=dtype)
    if state.decay_power > 0.0:
        lr_eff = lr_base / jnp.power(
            step_next.astype(dtype), jnp.asarray(state.decay_power, dtype=dtype)
        )
    else:
        lr_eff = lr_base

    # Quantile tracker (P-term).
    q_next = state.quantile + lr_eff * ((err_t - a_hi) - a_lo)

    # Integral term (I-term): linear or saturating tangent (Angelopoulos et al. 2023 §3.2).
    ki = jnp.asarray(state.integral_scale, dtype=dtype)
    if state.saturation_const > 0.0:
        c_sat = jnp.asarray(state.saturation_const, dtype=dtype)
        half_pi_safe = jnp.asarray(0.499 * math.pi, dtype=dtype)
        arg = jnp.clip(c_sat * err_total, -half_pi_safe, half_pi_safe)
        i_term = ki * jnp.tan(arg)
    else:
        i_term = ki * err_total

    next_threshold = q_next + i_term + scorecast_arr
    next_state = dc.replace(
        state,
        quantile=q_next,
        last_threshold=next_threshold,
        err_sum=err_sum_next,
        err_comp=err_comp_next,
        step=step_next,
    )
    return next_state, next_threshold


def conformal_pid_predict(
    *,
    state: ConformalPIDState,
    predictions: jax.Array,
    scorecast: jax.Array | float = 0.0,
) -> PredictionInterval:
    """Build a symmetric Conformal PID prediction interval around ``predictions``.

    Args:
        state: Current :class:`ConformalPIDState`.
        predictions: Point predictions array.
        scorecast: Optional scorecast forecast term :math:`r_t` (default ``0.0``).

    Returns:
        :class:`~opifex.uncertainty.types.PredictionInterval` with width determined
        by the current P + I + D threshold.
    """
    dtype = predictions.dtype
    err_total = (state.err_sum + state.err_comp).astype(dtype)
    ki = jnp.asarray(state.integral_scale, dtype=dtype)
    if state.saturation_const > 0.0:
        c_sat = jnp.asarray(state.saturation_const, dtype=dtype)
        half_pi_safe = jnp.asarray(0.499 * math.pi, dtype=dtype)
        i_term = ki * jnp.tan(jnp.clip(c_sat * err_total, -half_pi_safe, half_pi_safe))
    else:
        i_term = ki * err_total
    threshold = state.quantile.astype(dtype) + i_term + jnp.asarray(scorecast, dtype=dtype)
    metadata: MetadataItems = (
        ("method", "conformal_pid"),
        ("target_alpha", float(state.target_alpha)),
        ("learning_rate", float(state.learning_rate)),
        ("integral_scale", float(state.integral_scale)),
        ("assumption_status", "long_run_marginal"),
    )
    return PredictionInterval(
        lower=predictions - threshold,
        upper=predictions + threshold,
        coverage=1.0 - state.target_alpha,
        method="conformal_pid",
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Dynamically-Tuned Adaptive Conformal Inference (DtACI, Gibbs & Candès 2024)
# ---------------------------------------------------------------------------


@struct.dataclass(slots=True, kw_only=True)
class DtACIState:
    r"""Running state for Dynamically-Tuned ACI (Gibbs & Candès 2024, Algorithm 1).

    Maintains ``K`` candidate ACI experts with distinct step sizes ``gammas`` aggregated
    in log-weight space via pinball-loss exponential weights and fixed-share mixing.

    Attributes:
        expert_alphas: Per-expert miscoverage levels :math:`\alpha_t^{(k)}`, shape ``(K,)``.
        expert_comps: Neumaier compensation terms for ``expert_alphas``, shape ``(K,)``.
        log_weights: Log-probabilities of the ``K`` experts, shape ``(K,)``.
        current_alpha: Aggregated miscoverage level :math:`\sum_k p_t^{(k)} \alpha_t^{(k)}`.
        gammas: Candidate step-size grid :math:`\Gamma = (\gamma_1, \dots, \gamma_K)`.
        target_alpha: Target miscoverage rate :math:`\alpha \in (0, 1)`.
        alpha_hi: Nearest working-dtype representation of ``target_alpha``.
        alpha_lo: Working-dtype rounding residual ``target_alpha - alpha_hi``.
        eta: Exponential-weights learning rate :math:`\eta > 0`.
        sigma: Fixed-share mixing probability :math:`\sigma \in [0, 1)`.
    """

    expert_alphas: jax.Array
    expert_comps: jax.Array
    log_weights: jax.Array
    current_alpha: jax.Array
    gammas: tuple[float, ...] = struct.field(pytree_node=False)
    target_alpha: float = struct.field(pytree_node=False)
    alpha_hi: float = struct.field(pytree_node=False)
    alpha_lo: float = struct.field(pytree_node=False)
    eta: float = struct.field(pytree_node=False)
    sigma: float = struct.field(pytree_node=False)


def dtaci_init(
    *,
    target_alpha: float,
    gammas: Sequence[float] = (0.001, 0.005, 0.01, 0.05, 0.1),
    eta: float = 1.0,
    sigma: float = 0.01,
    init_alpha: float | None = None,
    dtype: DTypeLike = jnp.float32,
) -> DtACIState:
    """Initialize a :class:`DtACIState` over candidate step-size grid ``gammas``.

    Args:
        target_alpha: Target miscoverage level in ``(0, 1)``.
        gammas: Non-empty sequence of non-negative candidate step sizes.
        eta: Exponential-weights meta-learning rate (must be ``> 0``).
        sigma: Fixed-share mixing parameter in ``[0, 1)``.
        init_alpha: Optional initial expert ``alpha`` (defaults to ``target_alpha``).
        dtype: Floating-point dtype for array state leaves.

    Returns:
        Initialized :class:`DtACIState`.

    Raises:
        ValueError: If parameters are outside their valid ranges.
    """
    gamma_tuple = tuple(float(g) for g in gammas)
    if not gamma_tuple or any(g < 0.0 for g in gamma_tuple):
        raise ValueError("gammas must be a non-empty sequence of non-negative floats.")
    if not (0.0 < target_alpha < 1.0):
        raise ValueError(f"target_alpha must be in (0, 1); got {target_alpha}.")
    if eta <= 0.0 or not (0.0 <= sigma < 1.0):
        raise ValueError(f"eta must be > 0 and sigma in [0, 1); got eta={eta}, sigma={sigma}.")

    arr_dtype = jnp.dtype(dtype)
    k = len(gamma_tuple)
    a0 = target_alpha if init_alpha is None else float(init_alpha)
    alpha_hi, alpha_lo = _dekker_split_alpha(target_alpha, arr_dtype)
    expert_alphas = jnp.full((k,), a0, dtype=arr_dtype)
    log_weights = jnp.full((k,), -math.log(k), dtype=arr_dtype)
    return DtACIState(
        expert_alphas=expert_alphas,
        expert_comps=jnp.zeros((k,), dtype=arr_dtype),
        log_weights=log_weights,
        current_alpha=jnp.asarray(a0, dtype=arr_dtype),
        gammas=gamma_tuple,
        target_alpha=float(target_alpha),
        alpha_hi=alpha_hi,
        alpha_lo=alpha_lo,
        eta=float(eta),
        sigma=float(sigma),
    )


def dtaci_update(
    *,
    state: DtACIState,
    beta_t: jax.Array | float,
) -> DtACIState:
    r"""One DtACI meta-aggregation and expert update step (Gibbs & Candès 2024, Alg. 1).

    Given the realized conformal threshold level :math:`\beta_t \in [0, 1]` (the smallest
    level :math:`\alpha` at which :math:`y_t` is miscovered, so expert :math:`k` miscovers
    iff :math:`\alpha_t^{(k)} > \beta_t`), evaluates the pinball loss

    .. math::

        \ell_\alpha(\beta_t, \alpha_t^{(k)}) = \alpha (\beta_t - \alpha_t^{(k)})
        - \min(0, \beta_t - \alpha_t^{(k)}),

    updates expert weights in log space with fixed-share mixing ``sigma``, and advances
    each expert's :math:`\alpha^{(k)}` using Neumaier-compensated updates.

    Args:
        state: Current :class:`DtACIState`.
        beta_t: Realized conformal threshold level :math:`\beta_t \in [0, 1]`
            (0-d scalar array or float).

    Returns:
        Updated :class:`DtACIState` with new ``expert_alphas``, ``log_weights``,
        and aggregated ``current_alpha``.
    """
    dtype = state.expert_alphas.dtype
    beta = jnp.asarray(beta_t, dtype=dtype)
    alpha = jnp.asarray(state.target_alpha, dtype=dtype)
    a_hi = jnp.asarray(state.alpha_hi, dtype=dtype)
    a_lo = jnp.asarray(state.alpha_lo, dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    gammas = jnp.asarray(state.gammas, dtype=dtype)
    k = len(state.gammas)

    # Pinball loss per expert (Gibbs & Candès 2024 §2.2) using full compensated alpha.
    eff_alphas = state.expert_alphas + state.expert_comps
    diff = beta - eff_alphas
    losses = alpha * diff - jnp.minimum(zero, diff)

    # Log-space exponential weights + fixed-share mixing (Herbster & Warmuth 1998).
    eta = jnp.asarray(state.eta, dtype=dtype)
    unnorm_log_w = state.log_weights - eta * losses
    post_log_w = unnorm_log_w - jax.nn.logsumexp(unnorm_log_w)
    if state.sigma > 0.0:
        log_keep = jnp.asarray(math.log1p(-state.sigma), dtype=dtype)
        log_share = jnp.asarray(math.log(state.sigma / k), dtype=dtype)
        next_log_w = jnp.logaddexp(post_log_w + log_keep, log_share)
        next_log_w = next_log_w - jax.nn.logsumexp(next_log_w)
    else:
        next_log_w = post_log_w

    # Per-expert ACI updates with Neumaier + Dekker split (avoiding 1.0 - a_hi rounding).
    err_k = jnp.where(eff_alphas > beta, one, zero)
    a0, c0 = _neumaier_scalar(state.expert_alphas, state.expert_comps, -gammas * err_k)
    a1, c1 = _neumaier_scalar(a0, c0, gammas * a_hi)
    raw_alphas, raw_comps = _neumaier_scalar(a1, c1, gammas * a_lo)
    eff_next = raw_alphas + raw_comps
    below = eff_next <= zero
    above = eff_next >= one
    next_alphas = jnp.where(below, zero, jnp.where(above, one, raw_alphas))
    next_comps = jnp.where(below | above, zero, raw_comps)

    probs = jnp.exp(next_log_w)
    next_agg_alpha = jnp.sum(probs * (next_alphas + next_comps))
    return dc.replace(
        state,
        expert_alphas=next_alphas,
        expert_comps=next_comps,
        log_weights=next_log_w,
        current_alpha=jnp.clip(next_agg_alpha, zero, one),
    )
