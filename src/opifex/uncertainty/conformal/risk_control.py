"""Distribution-free risk control: RCPS, Conformal Risk Control, and Learn-then-Test.

References (canonical formulations):
* Bates, Angelopoulos, Lei, Malik, Jordan 2021 — "Distribution-Free,
  Risk-Controlling Prediction Sets" (RCPS, arXiv:2101.02703). For a
  monotonically non-increasing loss in a threshold ``λ``, the smallest
  ``λ`` such that every ``λ' >= λ`` has Hoeffding upper confidence bound
  at most ``α`` controls the population risk at level ``α`` with
  probability ``1 - δ``.
* Angelopoulos et al. 2022 — "Learn then Test" (LTT, arXiv:2110.01052).
  The general framework: RCPS is the monotonic special case.
* Angelopoulos, Bates, Fisch, Lei, Schuster 2024 — "Conformal Risk
  Control" (CRC, ICLR 2024, arXiv:2208.02814). Replaces the Hoeffding
  concentration slack with the exact finite-sample expectation bound
  ``(sum(L_i(λ)) + B) / (n + 1) <= α`` for bounded losses in ``[0, B]``.

The threshold-selection kernels (:func:`rcps_threshold_kernel` and
:func:`crc_threshold_kernel`) are pure ``jax.Array`` → scalar JAX
transformations; :func:`select_threshold_rcps` and
:func:`select_threshold_crc` wrap them with :class:`RiskControlConfig`
metadata recording and return a Pattern-B :class:`RiskControllerState`
pytree. When no threshold satisfies the bound (or inputs contain
non-finite values), all kernels fail closed by returning ``NaN`` and
``feasible=False``.

For confidence-interval reporting on calibration statistics,
:func:`bootstrap_threshold_ci` is the percentile bootstrap interval of the mean from
``calibrax.statistics.bootstrap_interval``, resampled with the key its caller passes.
"""

from __future__ import annotations

import dataclasses as dc
import math

import jax
import jax.numpy as jnp
from calibrax.statistics import bootstrap_interval
from flax import nnx, struct

from opifex.uncertainty.types import MetadataItems  # noqa: TC001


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
    return empirical_mean + jnp.sqrt(jnp.log(1.0 / delta) / (2.0 * n))


def _select_tail_safe_index(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    risk_bounds: jax.Array,
    alpha: float,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(chosen_idx, feasible)`` for the smallest suffix-safe threshold.

    Implements ``inf{lambda_k : risk_bounds[j] <= alpha for all j >= k}``
    (Bates et al. 2021, Eq. 5; Angelopoulos et al. 2024, Theorem 1) while
    failing closed (``feasible=False``) when inputs are empty or non-finite.
    """
    all_finite = (
        jnp.all(jnp.isfinite(losses))
        & jnp.all(jnp.isfinite(thresholds))
        & jnp.all(jnp.isfinite(risk_bounds))
    )
    non_empty = jnp.asarray((losses.shape[0] > 0) and (thresholds.shape[0] > 0))
    safe = (risk_bounds <= alpha) & all_finite & non_empty
    tail_safe = jnp.cumprod(safe[::-1].astype(jnp.int32))[::-1].astype(bool)
    feasible = jnp.any(tail_safe)
    chosen_idx = jnp.argmax(tail_safe.astype(jnp.int32))
    return chosen_idx, feasible


# ---------------------------------------------------------------------------
# RCPS threshold-selection kernel and wrapper
# ---------------------------------------------------------------------------


def rcps_threshold_kernel(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    alpha: float,
    delta: float,
) -> jax.Array:
    """Smallest suffix-safe threshold whose Hoeffding UCB on mean loss is ``<= alpha``.

    Pure ``jax.Array`` → scalar kernel; ``jit`` / ``vmap`` compatible.
    For monotonically non-increasing losses ``L(lambda)``, returns the
    smallest threshold ``lambda_k`` such that ``UCB(lambda_j) <= alpha`` for
    every ``j >= k`` (Bates et al. 2021, Eq. 5). Fails closed by returning
    ``NaN`` if no threshold satisfies the bound or inputs are non-finite.

    Args:
        thresholds: 1-D array of candidate thresholds, sorted ascending.
        losses: ``(n_samples, n_thresholds)`` per-sample loss for each
            candidate threshold. Each column is the loss vector at that
            threshold.
        alpha: Target risk level in ``(0, 1)``.
        delta: Confidence-bound failure rate in ``(0, 1)``.

    Returns:
        Scalar threshold value, or ``NaN`` when no threshold is feasible.

    """
    n_samples = losses.shape[0]
    empirical = jnp.mean(losses, axis=0)
    ucb = hoeffding_upper_bound(empirical_mean=empirical, n=n_samples, delta=delta)
    chosen_idx, feasible = _select_tail_safe_index(
        thresholds=thresholds,
        losses=losses,
        risk_bounds=ucb,
        alpha=alpha,
    )
    nan_scalar = jnp.asarray(jnp.nan, dtype=thresholds.dtype)
    return jnp.where(feasible, thresholds[chosen_idx], nan_scalar)


def select_threshold_rcps(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    config: RiskControlConfig,
) -> RiskControllerState:
    """Select an RCPS threshold and package result + metadata as a fitted state.

    Args:
        thresholds: 1-D array of candidate thresholds, sorted ascending.
        losses: ``(n_samples, n_thresholds)`` per-sample, per-threshold loss.
        config: Risk-control configuration (alpha, delta, loss_name, monotonic).

    Returns:
        :class:`RiskControllerState` carrying the chosen threshold, empirical
        loss, Hoeffding UCB, ``feasible`` flag, and calibration metadata.

    """
    n_samples = losses.shape[0]
    empirical = jnp.mean(losses, axis=0)
    ucb = hoeffding_upper_bound(empirical_mean=empirical, n=n_samples, delta=config.delta)
    chosen_idx, feasible = _select_tail_safe_index(
        thresholds=thresholds,
        losses=losses,
        risk_bounds=ucb,
        alpha=config.alpha,
    )
    nan_t = jnp.asarray(jnp.nan, dtype=thresholds.dtype)
    nan_l = jnp.asarray(jnp.nan, dtype=empirical.dtype)
    threshold = jnp.where(feasible, thresholds[chosen_idx], nan_t)
    empirical_at_threshold = jnp.where(feasible, empirical[chosen_idx], nan_l)
    ucb_at_threshold = jnp.where(feasible, ucb[chosen_idx], nan_l)

    coverage_guarantee = "finite_sample" if config.monotonic else "conservative"
    metadata: MetadataItems = (
        ("method", "rcps"),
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


def crc_threshold_kernel(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    alpha: float,
    loss_upper_bound: float = 1.0,
) -> jax.Array:
    """Smallest suffix-safe Conformal Risk Control threshold.

    Implements Angelopoulos, Bates, Fisch, Lei & Schuster (ICLR 2024,
    Theorem 1): for bounded, monotonically non-increasing losses
    ``L_i(lambda) in [0, B]``, selects the smallest ``lambda_k`` such that
    ``(sum_i L_i(lambda_j) + B) / (n + 1) <= alpha`` for all ``j >= k``.
    Pure ``jax.Array`` → scalar kernel; ``jit`` / ``vmap`` compatible.
    Fails closed by returning ``NaN`` if no threshold is feasible or inputs
    contain non-finite values.

    Args:
        thresholds: 1-D array of candidate thresholds, sorted ascending.
        losses: ``(n_samples, n_thresholds)`` bounded per-sample losses in ``[0, B]``.
        alpha: Target expected risk level in ``(0, 1)``.
        loss_upper_bound: Known upper bound ``B > 0`` on per-sample loss (default ``1.0``).

    Returns:
        Scalar threshold value, or ``NaN`` when no threshold is feasible.

    """
    n_samples = losses.shape[0]
    crc_risk = (jnp.sum(losses, axis=0) + loss_upper_bound) / (n_samples + 1.0)
    chosen_idx, feasible = _select_tail_safe_index(
        thresholds=thresholds,
        losses=losses,
        risk_bounds=crc_risk,
        alpha=alpha,
    )
    nan_scalar = jnp.asarray(jnp.nan, dtype=thresholds.dtype)
    return jnp.where(feasible, thresholds[chosen_idx], nan_scalar)


def select_threshold_crc(
    *,
    thresholds: jax.Array,
    losses: jax.Array,
    config: RiskControlConfig,
    loss_upper_bound: float = 1.0,
) -> RiskControllerState:
    """Select a Conformal Risk Control threshold and package result + metadata.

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
        ValueError: If ``loss_upper_bound`` is not finite and strictly positive.

    """
    if not (math.isfinite(loss_upper_bound) and loss_upper_bound > 0.0):
        raise ValueError(f"loss_upper_bound must be finite and positive; got {loss_upper_bound!r}")

    n_samples = losses.shape[0]
    empirical = jnp.mean(losses, axis=0)
    crc_risk = (jnp.sum(losses, axis=0) + loss_upper_bound) / (n_samples + 1.0)
    chosen_idx, feasible = _select_tail_safe_index(
        thresholds=thresholds,
        losses=losses,
        risk_bounds=crc_risk,
        alpha=config.alpha,
    )
    nan_t = jnp.asarray(jnp.nan, dtype=thresholds.dtype)
    nan_l = jnp.asarray(jnp.nan, dtype=empirical.dtype)
    threshold = jnp.where(feasible, thresholds[chosen_idx], nan_t)
    empirical_at_threshold = jnp.where(feasible, empirical[chosen_idx], nan_l)
    crc_at_threshold = jnp.where(feasible, crc_risk[chosen_idx], nan_l)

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
    key: jax.Array | nnx.Rngs,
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
        key: The key the resampling indices are drawn from, or an ``nnx.Rngs`` whose ``sample`` or
            ``default`` stream supplies it.
        confidence: Confidence level in ``(0, 1)``; default 0.95 for a 95% interval.
        bootstrap_resamples: Number of bootstrap resamples.

    Returns:
        ``(lower_bound, upper_bound)`` of the percentile bootstrap interval.
    """
    interval = bootstrap_interval(
        jnp.mean,
        jnp.asarray(samples),
        key=key,
        num_resamples=bootstrap_resamples,
        confidence=confidence,
    )
    return interval.lower, interval.upper
