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
  tangent-saturating error integrator + scorecaster.
* Gibbs, Candès 2024 — "Conformal Inference for Online Prediction with
  Arbitrary Distribution Shifts" (DtACI, JMLR 25(162):1-36). Online
  exponential-weights aggregation with fixed-share mixing over candidate
  step sizes.

State containers follow Pattern B (``flax.struct.dataclass(slots=True,
kw_only=True)``); the update kernels are pure pytree-in / pytree-out
transformations and trace cleanly under ``jax.jit``.
"""

import dataclasses as dc
import math
from collections.abc import Sequence
from fractions import Fraction

import jax
import jax.numpy as jnp
import optax
from calibrax.statistics import decimal_fraction
from flax import struct
from jax.typing import DTypeLike
from substrax.math import working_float_dtype

from opifex.uncertainty.types import (
    MetadataItems,
    PredictionInterval,
)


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


def _saturating_tan(x: jax.Array) -> jax.Array:
    """Published ``mytan``: ``tan(x)`` on ``(-pi/2, pi/2)``, ``±inf`` outside, preserving NaN."""
    dtype = x.dtype
    half_pi = jnp.asarray(0.5 * math.pi, dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    in_range = jnp.abs(x) < half_pi
    safe_x = jnp.where(in_range, x, zero)
    inf_val = jnp.where(
        x >= half_pi,
        jnp.asarray(math.inf, dtype=dtype),
        jnp.asarray(-math.inf, dtype=dtype),
    )
    sat = jnp.where(in_range, jnp.tan(safe_x), inf_val)
    return jnp.where(jnp.isnan(x), x, sat)


def _saturation_fn_log(
    err_total: jax.Array,
    step: jax.Array,
    *,
    integral_scale: float,
    saturation_const: float,
    dtype: jnp.dtype,
) -> jax.Array:
    """Published log-time tangent saturation ``K_I * mytan(S * log(t + 1) / (C_sat * (t + 1)))``."""
    if integral_scale == 0.0:
        return jnp.zeros((), dtype=dtype)
    ki = jnp.asarray(integral_scale, dtype=dtype)
    if saturation_const > 0.0:
        t_plus_1 = step.astype(dtype) + jnp.ones((), dtype=dtype)
        c_sat = jnp.asarray(saturation_const, dtype=dtype)
        arg = err_total * jnp.log(t_plus_1) / (c_sat * t_plus_1)
        return ki * _saturating_tan(arg)
    return ki * err_total


@struct.dataclass(slots=True, kw_only=True)
class ConformalPIDState:
    r"""Running state for Conformal PID Control (Angelopoulos, Candès & Tibshirani 2023).

    Tracks exact integer miscoverage counts ``err_count`` so cumulative error
    :math:`S_t = n_{\text{err}}(t) - t \alpha` avoids iterative float accumulation
    drift over long horizons. In ``float32``, single-shot ``float32(alpha)`` rounding
    and backend FMA contraction differences across ``vmap`` can still flip individual
    ``q_t >= s_t`` coverage decisions over long streams; enable
    ``jax_enable_x64=True`` when decisions must match a ``float64`` reference. Under
    32-bit JAX (``jax_enable_x64=False``), counters use ``int32`` and saturate safely
    at :math:`2^{31} - 1` via :func:`optax.safe_increment` without wrapping; once the
    counter reaches that cap (about 24.9 days at 1 kHz), both ``step`` and
    ``err_count`` stop advancing and the integral term stops integrating. Under
    ``x64``, counters use ``int64``.

    Attributes:
        quantile: Current conformal threshold iterate :math:`q_t`.
        last_threshold: Most recently issued combined P + I + D threshold
            :math:`q_t^{\text{PID}} = q_t + I_t + r_t` used for closed-loop error feedback
            and returned directly by :func:`conformal_pid_predict`.
        err_count: Exact integer count of miscovered steps :math:`\sum_{i=1}^t \text{err}_i`.
        step: Integer step counter :math:`t \ge 0`.
        target_alpha: Target miscoverage rate :math:`\alpha \in (0, 1)`.
        learning_rate: Base proportional quantile-tracking gain :math:`\eta \ge 0`
            (scaled by ``lr_scale`` on each update).
        integral_scale: Saturation scale :math:`K_I \ge 0` for the integral term.
        saturation_const: Tangent saturation constant :math:`C_{\text{sat}} \ge 0`
            (``0.0`` selects linear integral feedback ``K_I * S_t``; ``> 0`` selects
            Angelopoulos et al. 2023 ``K_I * mytan(S_t * log(t + 1) / (C_sat * (t + 1)))``).
        decay_power: Optional learning-rate decay exponent :math:`p \in [0, 1]`
            (:math:`\eta_t = \eta / (t + 1)^p`, subsuming Decay-OGD).
    """

    quantile: jax.Array
    last_threshold: jax.Array
    err_count: jax.Array
    step: jax.Array
    target_alpha: float = struct.field(pytree_node=False)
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
    r"""Initialize a :class:`ConformalPIDState` in at least ``float32`` working precision.

    Args:
        init_quantile: Initial conformal threshold :math:`q_0`.
        target_alpha: Target miscoverage level in ``(0, 1)``.
        learning_rate: Base proportional step size :math:`\eta \ge 0` (defaults to
            ``0.05``, one point of the ``[1, 0.5, 0.1, 0.05, 0]`` grid in Angelopoulos
            et al. 2023 ``config1.yaml`` when combined with trailing-window score-range
            ``lr_scale`` for ``proportional_lr=True``).
        integral_scale: Integral feedback gain :math:`K_I \ge 0`.
        saturation_const: Tangent saturation constant :math:`C_{\text{sat}} \ge 0`
            (``0.0`` uses linear integral feedback; ``> 0`` uses Angelopoulos et al. 2023
            ``saturation_fn_log``).
        decay_power: Power-law learning-rate decay exponent in ``[0, 1]``.
        init_scorecast: Initial forecast term :math:`r_0` included in ``last_threshold``.
        dtype: Optional floating dtype (promoted via ``working_float_dtype`` so
            ``bfloat16``/``float16`` inputs never stall online updates).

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

    raw_q0 = jnp.asarray(init_quantile)
    work_dtype = working_float_dtype(raw_q0.dtype if dtype is None else jnp.dtype(dtype))
    q0 = raw_q0.astype(work_dtype)
    count_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    return ConformalPIDState(
        quantile=q0,
        last_threshold=q0 + jnp.asarray(init_scorecast, dtype=work_dtype),
        err_count=jnp.zeros((), dtype=count_dtype),
        step=jnp.zeros((), dtype=count_dtype),
        target_alpha=float(target_alpha),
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
    lr_scale: jax.Array | float = 1.0,
) -> tuple[ConformalPIDState, jax.Array]:
    """Perform one closed-loop Conformal PID update and return ``(next_state, next_threshold)``.

    Evaluates coverage directly as ``covered = (state.last_threshold >= score)``
    (matching Angelopoulos, Candès & Tibshirani 2023 ``qs[t] >= scores[t]``), so
    ``+inf`` and ``NaN`` scores register as misses, ``-inf`` scores as covered, and
    saturated ``±inf`` thresholds remain well-behaved without poisoning subsequent
    steps. Following Optax's ``apply_if_finite`` convention, a non-finite ``scorecast``
    or a negative or non-finite ``lr_scale`` skips the update and returns
    ``(state, state.last_threshold)`` unchanged rather than poisoning the state. Once
    ``state.step`` reaches ``iinfo(state.step.dtype).max`` (``2^31 - 1`` in 32-bit
    mode, about 24.9 days at 1 kHz), ``step`` and ``err_count`` stop advancing and the
    integral term stops integrating.

    Args:
        state: Current :class:`ConformalPIDState`.
        score: Observed nonconformity score :math:`s_t` (``NaN`` counts as a miss).
        scorecast: Optional forecast adjustment :math:`r_{t+1}` (D-term, default ``0.0``).
        lr_scale: Non-negative finite multiplicative scale for the step size (defaults to
            ``1.0`` for fixed-step updates; to reproduce the ``proportional_lr=True``
            schedule of Angelopoulos et al. 2023, pass the score range over the
            ``T_burnin = 100`` strictly preceding scores
            ``max(s_{t-W:t-1}) - min(s_{t-W:t-1})``, excluding ``s_t``). Negative or
            non-finite values skip the update.

    Returns:
        Tuple ``(next_state, next_threshold)`` where ``next_threshold`` is the
        combined P + I + D threshold :math:`q_{t+1} + I_{t+1} + r_{t+1}`.
    """
    dtype = state.quantile.dtype
    count_dtype = state.step.dtype
    score_arr = jnp.asarray(score, dtype=dtype)
    scorecast_arr = jnp.asarray(scorecast, dtype=dtype)
    scale_arr = jnp.asarray(lr_scale, dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)

    inputs_valid = jnp.isfinite(scale_arr) & (scale_arr >= zero) & jnp.isfinite(scorecast_arr)
    safe_scale = jnp.where(inputs_valid, scale_arr, zero)
    safe_scorecast = jnp.where(inputs_valid, scorecast_arr, zero)

    # Direct comparison matches Angelopoulos et al. (2023): covered iff q_t >= s_t.
    covered = state.last_threshold >= score_arr
    err_t = jnp.where(covered, zero, one)

    max_count = jnp.asarray(jnp.iinfo(count_dtype).max, dtype=count_dtype)
    can_advance = state.step < max_count
    step_inc = optax.safe_increment(state.step)
    err_inc = jnp.where(
        covered | (~can_advance), state.err_count, optax.safe_increment(state.err_count)
    )
    step_next = jnp.where(inputs_valid, step_inc, state.step)
    err_count_next = jnp.where(inputs_valid, err_inc, state.err_count)

    alpha_f = jnp.asarray(state.target_alpha, dtype=dtype)
    err_total = err_count_next.astype(dtype) - step_next.astype(dtype) * alpha_f

    lr_base = jnp.asarray(state.learning_rate, dtype=dtype) * safe_scale
    if state.decay_power > 0.0:
        lr_eff = lr_base / jnp.power(
            jnp.maximum(step_next.astype(dtype), one),
            jnp.asarray(state.decay_power, dtype=dtype),
        )
    else:
        lr_eff = lr_base

    # Quantile tracker (P-term): q_{t+1} = q_t + lr_eff * (err_t - alpha).
    q_cand = state.quantile + lr_eff * (err_t - alpha_f)
    q_next = jnp.where(inputs_valid, q_cand, state.quantile)

    # Integral term (I-term): published log-time tangent saturation or linear integrator.
    i_term = _saturation_fn_log(
        err_total,
        step_next,
        integral_scale=state.integral_scale,
        saturation_const=state.saturation_const,
        dtype=dtype,
    )

    thresh_cand = q_next + i_term + safe_scorecast
    next_threshold = jnp.where(inputs_valid, thresh_cand, state.last_threshold)
    next_state = dc.replace(
        state,
        quantile=q_next,
        last_threshold=next_threshold,
        err_count=err_count_next,
        step=step_next,
    )
    return next_state, next_threshold


def conformal_pid_predict(
    *,
    state: ConformalPIDState,
    predictions: jax.Array,
) -> PredictionInterval:
    """Build a symmetric Conformal PID prediction interval around ``predictions``.

    Uses ``state.last_threshold`` directly so the issued prediction interval always
    matches the exact threshold recorded for closed-loop error feedback.

    Args:
        state: Current :class:`ConformalPIDState`.
        predictions: Point predictions array.

    Returns:
        :class:`~opifex.uncertainty.types.PredictionInterval` with half-width
        ``state.last_threshold``.
    """
    dtype = predictions.dtype
    threshold = state.last_threshold.astype(dtype)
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

_DTACI_DEFAULT_GAMMAS: tuple[float, ...] = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)
_DTACI_DEFAULT_ETA: float = 2.72
_DTACI_DEFAULT_SIGMA: float = 1.0 / 1000.0


@struct.dataclass(slots=True, kw_only=True)
class DtACIState:
    r"""Running state for deterministic weighted-mean DtACI (Gibbs & Candès 2024, §3.2).

    Maintains ``K`` candidate ACI experts with distinct step sizes ``gammas`` aggregated
    in log-weight space via pinball-loss exponential weights and fixed-share mixing.
    Per Gibbs & Candès (2024), expert levels :math:`\alpha_t^{(k)}` evolve **unclipped**
    so negative levels recover full-coverage sets when no finite prediction set covers
    (:math:`\beta_t = 0`).

    Attributes:
        expert_alphas: Unclipped per-expert miscoverage levels :math:`\alpha_t^{(k)}`,
            shape ``(K,)``.
        log_weights: Log-probabilities of the ``K`` experts, shape ``(K,)``.
        current_alpha: Probability-weighted aggregated miscoverage level
            :math:`\sum_k p_t^{(k)} \alpha_t^{(k)}`.
        gammas: Candidate step-size grid :math:`\Gamma = (\gamma_1, \dots, \gamma_K)`.
        target_alpha: Target miscoverage rate :math:`\alpha \in (0, 1)`.
        eta: Exponential-weights learning rate :math:`\eta > 0`.
        sigma: Fixed-share mixing probability :math:`\sigma \in [0, 1)`.
    """

    expert_alphas: jax.Array
    log_weights: jax.Array
    current_alpha: jax.Array
    gammas: tuple[float, ...] = struct.field(pytree_node=False)
    target_alpha: float = struct.field(pytree_node=False)
    eta: float = struct.field(pytree_node=False)
    sigma: float = struct.field(pytree_node=False)


def dtaci_init(
    *,
    target_alpha: float,
    gammas: Sequence[float] = _DTACI_DEFAULT_GAMMAS,
    eta: float = _DTACI_DEFAULT_ETA,
    sigma: float = _DTACI_DEFAULT_SIGMA,
    init_alpha: float | None = None,
    dtype: DTypeLike = jnp.float32,
) -> DtACIState:
    """Initialize a :class:`DtACIState` over candidate step-size grid ``gammas``.

    Default hyperparameters match Gibbs & Candès (2024, JMLR 25(162)):
    ``gammas=(0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)``,
    ``eta=2.72``, and ``sigma=1/1000``.

    Args:
        target_alpha: Target miscoverage level in ``(0, 1)``.
        gammas: Non-empty sequence of non-negative candidate step sizes.
        eta: Exponential-weights meta-learning rate (must be ``> 0``).
        sigma: Fixed-share mixing parameter in ``[0, 1)``.
        init_alpha: Optional initial expert ``alpha`` (defaults to ``target_alpha``).
        dtype: Floating-point dtype for array state leaves (promoted via
            ``working_float_dtype`` to at least ``float32``).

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

    arr_dtype = working_float_dtype(jnp.dtype(dtype))
    k = len(gamma_tuple)
    a0 = target_alpha if init_alpha is None else float(init_alpha)
    expert_alphas = jnp.full((k,), a0, dtype=arr_dtype)
    log_weights = jnp.full((k,), -math.log(k), dtype=arr_dtype)
    return DtACIState(
        expert_alphas=expert_alphas,
        log_weights=log_weights,
        current_alpha=jnp.asarray(a0, dtype=arr_dtype),
        gammas=gamma_tuple,
        target_alpha=float(target_alpha),
        eta=float(eta),
        sigma=float(sigma),
    )


def dtaci_update(
    *,
    state: DtACIState,
    beta_t: jax.Array | float,
) -> DtACIState:
    r"""One deterministic weighted-mean DtACI step (Gibbs & Candès 2024, §3.2).

    Given the realized conformal threshold level :math:`\beta_t \in [0, 1]` (the smallest
    level :math:`\alpha` at which :math:`y_t` is miscovered, so expert :math:`k` miscovers
    iff :math:`\alpha_t^{(k)} > \beta_t`), evaluates the pinball loss

    .. math::

        \ell_\alpha(\beta_t, \alpha_t^{(k)}) = \alpha (\beta_t - \alpha_t^{(k)})
        - \min(0, \beta_t - \alpha_t^{(k)}),

    updates expert weights in log space with fixed-share mixing ``sigma``, and advances
    each expert's :math:`\alpha^{(k)}` **without clipping** so :math:`\alpha \le 0`
    recovers full coverage on stretches with :math:`\beta_t = 0`.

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
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    gammas = jnp.asarray(state.gammas, dtype=dtype)
    k = len(state.gammas)

    # Pinball loss per expert (Gibbs & Candès 2024 §2.2).
    diff = beta - state.expert_alphas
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

    # Unclipped per-expert ACI updates (Gibbs & Candès 2024): alpha <= 0 yields full set.
    err_k = jnp.where(state.expert_alphas > beta, one, zero)
    next_alphas = state.expert_alphas + gammas * (alpha - err_k)

    probs = jnp.exp(next_log_w)
    next_agg_alpha = jnp.sum(probs * next_alphas)
    return dc.replace(
        state,
        expert_alphas=next_alphas,
        log_weights=next_log_w,
        current_alpha=next_agg_alpha,
    )
