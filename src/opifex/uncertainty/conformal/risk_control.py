"""Distribution-free risk control: RCPS, Conformal Risk Control, and Learn-then-Test.

References (canonical formulations):
* Bates, Angelopoulos, Lei, Malik, Jordan 2021 — "Distribution-Free,
  Risk-Controlling Prediction Sets" (RCPS, arXiv:2101.02703). For a
  monotonically non-increasing loss in a threshold ``λ``, the smallest
  ``λ`` such that every ``λ' >= λ`` has an upper confidence bound
  (Hoeffding, Hoeffding-Bentkus, or Waudby-Smith-Ramdas) at most ``α``
  controls the population risk at level ``α`` with probability ``1 - δ``.
* Angelopoulos et al. 2022 — "Learn then Test" (LTT, arXiv:2110.01052).
  The general framework: RCPS is the monotonic special case.
* Angelopoulos, Bates, Fisch, Lei, Schuster 2024 — "Conformal Risk
  Control" (CRC, ICLR 2024, arXiv:2208.02814). Replaces the Hoeffding
  concentration slack with the exact finite-sample expectation bound
  ``(sum(L_i(λ)) + B) / (n + 1) <= α`` for bounded losses in ``[0, B]``.

:func:`select_threshold_rcps` and :func:`select_threshold_crc` are pure
``jit`` / ``vmap`` compatible selectors returning a Pattern-B
:class:`RiskControllerState` PyTree. When all inputs are finite but no
candidate threshold satisfies the risk bound, they return ``+inf`` and
``feasible=False`` (safe under ``jax.debug_nans(True)``); when inputs contain
non-finite values, they propagate ``NaN`` via :func:`substrax.solver.nan_when_false`
with ``feasible=False``.

For confidence-interval reporting on calibration statistics,
:func:`bootstrap_threshold_ci` is the percentile bootstrap interval of the mean from
``calibrax.statistics.bootstrap_interval``, resampled with the caller's ``key``.
"""

from __future__ import annotations

import dataclasses as dc
import math
from typing import Literal

import jax
import jax.numpy as jnp
from calibrax.statistics import bootstrap_interval
from calibrax.statistics.sequential import (
    hoeffding_bentkus_upper_bound,
    wsr_upper_bound,
)
from flax import struct
from substrax.rng import require_key
from substrax.solver import nan_when_false

from opifex.uncertainty.types import MetadataItems  # noqa: TC001


RCPSBound = Literal["hoeffding", "hoeffding_bentkus", "wsr"]
_VALID_RCPS_BOUNDS: frozenset[str] = frozenset({"hoeffding", "hoeffding_bentkus", "wsr"})


# ---------------------------------------------------------------------------
# Configuration (Pattern A: plain frozen dataclass, scalar-only)
# ---------------------------------------------------------------------------


@dc.dataclass(frozen=True, slots=True, kw_only=True)
class RiskControlConfig:
    """Static configuration for distribution-free risk control.

    All fields are scalar (no array data), so this is a plain
    ``@dataclasses.dataclass`` passed to jitted kernels via
    ``static_argnames``. Validation happens in ``__post_init__`` and raises
    ``ValueError`` — never ``assert``.

    Args:
        alpha: Target risk level in ``(0, 1)``.
        delta: Confidence-bound failure rate in ``(0, 1)``; the
            population-risk guarantee holds with probability
            ``1 - delta``.
        loss_name: Human-readable identifier for the loss being controlled.
        monotonic: ``True`` when the loss is known to be monotonically
            non-increasing in the threshold; required for the RCPS/CRC
            finite-sample coverage guarantee.

    """

    alpha: float
    delta: float
    loss_name: str
    monotonic: bool = True

    def __post_init__(self) -> None:
        """Validate fields. Raises :class:`ValueError` on any out-of-range value."""
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1); got {self.alpha!r}")
        if not 0.0 < self.delta < 1.0:
            raise ValueError(f"delta must be in (0, 1); got {self.delta!r}")
        if not self.loss_name:
            raise ValueError("loss_name must be a non-empty string")


# ---------------------------------------------------------------------------
# Fitted state (Pattern B: flax.struct pytree)
# ---------------------------------------------------------------------------


@struct.dataclass(slots=True, kw_only=True)
class RiskControllerState:
    """Fitted RCPS / CRC / LTT controller state."""

    threshold: jax.Array
    empirical_loss_at_threshold: jax.Array
    upper_confidence_bound: jax.Array
    config: RiskControlConfig = struct.field(pytree_node=False)
    metadata: MetadataItems = struct.field(pytree_node=False, default=())
    feasible: jax.Array = struct.field(default_factory=lambda: jnp.asarray(True))


# ---------------------------------------------------------------------------
# Hoeffding upper confidence bound and shared tail-safe selector
# ---------------------------------------------------------------------------


def hoeffding_upper_bound(*, empirical_mean: jax.Array, n: int, delta: float) -> jax.Array:
    """One-sided Hoeffding upper confidence bound for ``[0, 1]``-bounded losses.

    Returns ``empirical_mean + sqrt(log(1/delta) / (2 n))``. Valid for
    bounded losses; for unbounded losses, scale them into ``[0, 1]`` first
    or use a sub-Gaussian concentration bound.
    """
    mean = jnp.asarray(empirical_mean)
    dtype = mean.dtype if jnp.issubdtype(mean.dtype, jnp.floating) else jnp.float32
    mean = mean.astype(dtype)
    slack = jnp.sqrt(jnp.asarray(math.log(1.0 / delta) / (2.0 * n), dtype=dtype))
    return mean + slack


def _select_tail_safe_index(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    risk_bounds: jax.Array,
    alpha: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(chosen_idx, feasible, all_finite)`` for the smallest suffix-safe threshold.

    Implements ``inf{lambda_k : risk_bounds[j] <= alpha for all j >= k}``
    (Bates et al. 2021, Eq. 5; Angelopoulos et al. 2024, Theorem 1) while
    distinguishing finite infeasible inputs from non-finite inputs.
    """
    all_finite = (
        jnp.all(jnp.isfinite(losses))
        & jnp.all(jnp.isfinite(thresholds))
        & jnp.all(jnp.isfinite(risk_bounds))
    )
    alpha_arr = jnp.asarray(alpha, dtype=risk_bounds.dtype)
    safe = (risk_bounds <= alpha_arr) & all_finite
    tail_safe = jnp.cumprod(safe[::-1].astype(jnp.int32))[::-1].astype(bool)
    feasible = jnp.any(tail_safe)
    chosen_idx = jnp.argmax(tail_safe.astype(jnp.int32))
    return chosen_idx, feasible, all_finite


def _package_selection(
    *,
    thresholds: jax.Array,
    empirical: jax.Array,
    risk_bounds: jax.Array,
    chosen_idx: jax.Array,
    feasible: jax.Array,
    all_finite: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select threshold/loss/bound; returns ``+inf`` if infeasible and ``NaN`` if non-finite."""
    inf_t = jnp.asarray(jnp.inf, dtype=thresholds.dtype)
    inf_l = jnp.asarray(jnp.inf, dtype=empirical.dtype)
    inf_b = jnp.asarray(jnp.inf, dtype=risk_bounds.dtype)
    threshold_f = jnp.where(feasible, thresholds[chosen_idx], inf_t)
    empirical_f = jnp.where(feasible, empirical[chosen_idx], inf_l)
    bound_f = jnp.where(feasible, risk_bounds[chosen_idx], inf_b)
    return (
        nan_when_false(all_finite, threshold_f),
        nan_when_false(all_finite, empirical_f),
        nan_when_false(all_finite, bound_f),
    )


def _validate_risk_inputs(*, thresholds: jax.Array, losses: jax.Array) -> None:
    """Validate static shapes of ``thresholds`` and ``losses``."""
    if thresholds.ndim != 1 or thresholds.shape[0] == 0:
        raise ValueError(f"thresholds must be a non-empty 1-D array; got shape {thresholds.shape}")
    if losses.ndim != 2 or losses.shape[0] == 0 or losses.shape[1] != thresholds.shape[0]:
        raise ValueError(
            "losses must be a non-empty 2-D array of shape (n_samples, n_thresholds); "
            f"got {losses.shape} for {thresholds.shape[0]} thresholds"
        )


def _compute_rcps_ucb(
    *,
    losses: jax.Array,
    empirical: jax.Array,
    delta: float,
    bound: RCPSBound,
) -> jax.Array:
    """Compute per-threshold RCPS upper confidence bounds for the requested concentration bound."""
    n_samples = losses.shape[0]
    if bound == "hoeffding":
        return hoeffding_upper_bound(empirical_mean=empirical, n=n_samples, delta=delta)
    if bound == "hoeffding_bentkus":
        return hoeffding_bentkus_upper_bound(empirical, n_samples, delta=delta)
    if bound == "wsr":
        return jax.vmap(lambda col: wsr_upper_bound(col, delta=delta), in_axes=1)(losses)
    raise ValueError(f"Unknown bound {bound!r}; valid choices: {sorted(_VALID_RCPS_BOUNDS)}")


# ---------------------------------------------------------------------------
# RCPS threshold selection
# ---------------------------------------------------------------------------


def select_threshold_rcps(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    config: RiskControlConfig,
    bound: RCPSBound = "hoeffding",
) -> RiskControllerState:
    """Select an RCPS threshold and package result + metadata as a fitted state.

    Pure ``jax.jit`` / ``jax.vmap`` compatible selector returning a
    :class:`RiskControllerState` PyTree. When all inputs are finite but no
    threshold satisfies ``UCB(lambda_j) <= alpha`` for all ``j >= k``,
    returns ``threshold=+inf`` and ``feasible=False`` (safe under
    ``jax.debug_nans(True)``); non-finite inputs propagate ``NaN`` with
    ``feasible=False``.

    Args:
        thresholds: 1-D array of candidate thresholds, sorted ascending.
        losses: ``(n_samples, n_thresholds)`` per-sample, per-threshold loss
            in ``[0, 1]``.
        config: Risk-control configuration (alpha, delta, loss_name, monotonic).
        bound: Upper confidence bound family: ``"hoeffding"`` (default),
            ``"hoeffding_bentkus"`` (Bates et al. 2021 §3.1), or ``"wsr"``
            (Waudby-Smith & Ramdas 2024 / Bates et al. 2021 §3.2).

    Returns:
        :class:`RiskControllerState` carrying the chosen threshold, empirical
        loss, UCB, ``feasible`` flag, and calibration metadata.

    Raises:
        ValueError: If ``thresholds`` or ``losses`` have invalid/empty shapes
            or ``bound`` is not recognized.
    """
    if bound not in _VALID_RCPS_BOUNDS:
        raise ValueError(f"Unknown bound {bound!r}; valid choices: {sorted(_VALID_RCPS_BOUNDS)}")
    _validate_risk_inputs(thresholds=thresholds, losses=losses)

    n_samples = losses.shape[0]
    empirical = jnp.mean(losses, axis=0)
    ucb = _compute_rcps_ucb(losses=losses, empirical=empirical, delta=config.delta, bound=bound)
    chosen_idx, feasible, all_finite = _select_tail_safe_index(
        thresholds=thresholds,
        losses=losses,
        risk_bounds=ucb,
        alpha=config.alpha,
    )
    threshold, empirical_at_threshold, ucb_at_threshold = _package_selection(
        thresholds=thresholds,
        empirical=empirical,
        risk_bounds=ucb,
        chosen_idx=chosen_idx,
        feasible=feasible,
        all_finite=all_finite,
    )

    coverage_guarantee = "finite_sample" if config.monotonic else "conservative"
    metadata: MetadataItems = (
        ("method", "rcps"),
        ("bound", bound),
        ("loss_name", config.loss_name),
        ("alpha", float(config.alpha)),
        ("delta", float(config.delta)),
        ("calibration_size", int(n_samples)),
        ("num_thresholds", int(thresholds.shape[0])),
        ("monotonic", bool(config.monotonic)),
        ("coverage_guarantee", coverage_guarantee),
    )
    return RiskControllerState(
        threshold=threshold,
        empirical_loss_at_threshold=empirical_at_threshold,
        upper_confidence_bound=ucb_at_threshold,
        config=config,
        metadata=metadata,
        feasible=feasible,
    )


# ---------------------------------------------------------------------------
# Conformal Risk Control (Angelopoulos et al. ICLR 2024)
# ---------------------------------------------------------------------------


def select_threshold_crc(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    config: RiskControlConfig,
    loss_upper_bound: float = 1.0,
) -> RiskControllerState:
    """Select a Conformal Risk Control threshold and package result + metadata.

    Implements Angelopoulos, Bates, Fisch, Lei & Schuster (ICLR 2024,
    Theorem 1): for bounded, monotonically non-increasing losses
    ``L_i(lambda) in [0, B]``, selects the smallest ``lambda_k`` such that
    ``(sum_i L_i(lambda_j) + B) / (n + 1) <= alpha`` for all ``j >= k``.
    Returns ``+inf`` and ``feasible=False`` when finite inputs are infeasible
    and ``NaN`` with ``feasible=False`` when inputs contain non-finite values.

    Args:
        thresholds: 1-D array of candidate thresholds, sorted ascending.
        losses: ``(n_samples, n_thresholds)`` bounded per-sample losses in
            ``[0, loss_upper_bound]``.
        config: Risk-control configuration (``alpha``, ``delta``, ``loss_name``,
            ``monotonic``).
        loss_upper_bound: Known finite upper bound ``B > 0`` on per-sample loss.

    Returns:
        :class:`RiskControllerState` where ``upper_confidence_bound`` holds the
        exact finite-sample CRC risk ``(sum(L) + B) / (n + 1)`` at the selected
        threshold and ``feasible`` indicates whether a valid threshold existed.

    Raises:
        ValueError: If ``loss_upper_bound`` is not finite and strictly positive,
            or ``thresholds`` / ``losses`` have invalid/empty shapes.

    """
    if not (math.isfinite(loss_upper_bound) and loss_upper_bound > 0.0):
        raise ValueError(f"loss_upper_bound must be finite and positive; got {loss_upper_bound!r}")
    _validate_risk_inputs(thresholds=thresholds, losses=losses)

    n_samples = losses.shape[0]
    empirical = jnp.mean(losses, axis=0)
    work_dtype = empirical.dtype
    bound_arr = jnp.asarray(loss_upper_bound, dtype=work_dtype)
    denom = jnp.asarray(n_samples + 1.0, dtype=work_dtype)
    crc_risk = (jnp.sum(losses.astype(work_dtype), axis=0) + bound_arr) / denom
    chosen_idx, feasible, all_finite = _select_tail_safe_index(
        thresholds=thresholds,
        losses=losses,
        risk_bounds=crc_risk,
        alpha=config.alpha,
    )
    threshold, empirical_at_threshold, crc_at_threshold = _package_selection(
        thresholds=thresholds,
        empirical=empirical,
        risk_bounds=crc_risk,
        chosen_idx=chosen_idx,
        feasible=feasible,
        all_finite=all_finite,
    )

    coverage_guarantee = "finite_sample_expectation" if config.monotonic else "conservative"
    metadata: MetadataItems = (
        ("method", "crc"),
        ("loss_name", config.loss_name),
        ("alpha", float(config.alpha)),
        ("loss_upper_bound", float(loss_upper_bound)),
        ("calibration_size", int(n_samples)),
        ("num_thresholds", int(thresholds.shape[0])),
        ("monotonic", bool(config.monotonic)),
        ("coverage_guarantee", coverage_guarantee),
    )
    return RiskControllerState(
        threshold=threshold,
        empirical_loss_at_threshold=empirical_at_threshold,
        upper_confidence_bound=crc_at_threshold,
        config=config,
        metadata=metadata,
        feasible=feasible,
    )


# ---------------------------------------------------------------------------
# Bootstrap confidence interval (CalibraX reuse)
# ---------------------------------------------------------------------------


def bootstrap_threshold_ci(
    *,
    samples: jax.typing.ArrayLike,
    key: jax.Array,
    confidence: float = 0.95,
    bootstrap_resamples: int = 1000,
) -> tuple[jax.Array, jax.Array]:
    """Percentile bootstrap confidence interval of the mean of ``samples``.

    The interval is ``calibrax.statistics.bootstrap_interval`` over ``jnp.mean``. It depends only on
    ``key``, so the same samples and key give the same interval, and it traces under ``jax.jit``
    with ``bootstrap_resamples`` fixed.

    Args:
        samples: Measurement values along the first axis (e.g., per-bootstrap chosen thresholds,
            per-fold empirical losses).
        key: One JAX PRNG key (``jax.random.key(...)`` or drawn from an ``nnx.Rngs`` stream).
        confidence: Confidence level in ``(0, 1)``; default 0.95 for a 95% interval.
        bootstrap_resamples: Number of bootstrap resamples.

    Returns:
        ``(lower_bound, upper_bound)`` of the percentile bootstrap interval.
    """
    resample_key = require_key(key, name="key")
    interval = bootstrap_interval(
        jnp.mean,
        jnp.asarray(samples),
        key=resample_key,
        num_resamples=bootstrap_resamples,
        confidence=confidence,
    )
    return interval.lower, interval.upper
