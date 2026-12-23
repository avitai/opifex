"""Nonlinear forward uncertainty propagation separating input and discrepancy bounds.

Provides pure-JAX propagation helpers that keep parameter-propagated intervals strictly
distinct from structural/model discrepancy margins:

* :func:`propagate_box_intervals` — propagates a parameter hyperbox ``[lower, upper]``
  (for example, Bonferroni ``alpha / K``-calibrated marginal conformal bounds whose
  union bound guarantees ``P(theta in Box) >= 1 - alpha``) through a nonlinear model
  using low-discrepancy Halton / Latin-hypercube / uniform sampling plus optional box
  vertices.
* :func:`propagate_joint_samples` — propagates joint parameter draws ``(M, d)`` through
  a nonlinear model and extracts empirical ``[alpha / 2, 1 - alpha / 2]`` intervals.
"""

from __future__ import annotations

import math
from typing import Literal, TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import struct
from jax.core import Tracer
from substrax.math import working_float_dtype
from substrax.solver import nan_when_false

from opifex.uncertainty.scientific.sampling import (
    halton_sequence,
    latin_hypercube_sample,
    random_sample,
    sobol_sequence,
)
from opifex.uncertainty.types import MetadataItems, PredictionInterval


if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike


BoxSamplingKind = Literal["sobol", "sobol_corners", "halton", "halton_corners", "lhs", "uniform"]
_MAX_CORNER_DIM = 12


@struct.dataclass(slots=True, kw_only=True)
class NonlinearPropagationResult:
    """Result of nonlinear forward uncertainty propagation.

    Attributes:
        input_interval: Interval propagated solely from input parameter uncertainty.
        discrepancy_adjusted_interval: Optional widened interval adding an explicit
            structural/model discrepancy half-width, kept strictly separate from
            ``input_interval``.
        samples: Propagated model outputs of shape ``(n_evals, *out_shape)``.
        method: Propagation method label.
        metadata: Immutable hashable metadata items.
    """

    input_interval: PredictionInterval
    discrepancy_adjusted_interval: PredictionInterval | None = None
    samples: jax.Array | None = None
    method: str = struct.field(pytree_node=False, default="nonlinear_propagation")
    metadata: MetadataItems = struct.field(pytree_node=False, default=())


def _validate_alpha(alpha: float) -> float:
    """Validate miscoverage level ``alpha in (0, 1)``."""
    if isinstance(alpha, bool):
        raise TypeError("alpha must be a finite float in (0, 1); got bool.")
    val = float(alpha)
    if not (math.isfinite(val) and 0.0 < val < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha!r}.")
    return val


def _apply_discrepancy(
    input_interval: PredictionInterval,
    discrepancy_half_width: ArrayLike | None,
) -> PredictionInterval | None:
    """Build a separate discrepancy-widened interval when ``discrepancy_half_width`` is given."""
    if discrepancy_half_width is None:
        return None
    dtype = input_interval.lower.dtype
    hw = jnp.asarray(discrepancy_half_width, dtype=dtype)
    if not isinstance(hw, Tracer) and bool(jnp.any(hw < 0.0)):
        raise ValueError("discrepancy_half_width must be non-negative.")
    safe_hw = nan_when_false(hw >= 0.0, hw)
    return PredictionInterval(
        lower=input_interval.lower - safe_hw,
        upper=input_interval.upper + safe_hw,
        coverage=input_interval.coverage,
        method=f"{input_interval.method}_with_discrepancy",
        metadata=(*input_interval.metadata, ("includes_discrepancy", True)),
    )


def _box_vertices(lower: jax.Array, upper: jax.Array) -> jax.Array:
    """Enumerate all ``2^d`` vertices of ``[lower, upper]`` for ``d <= _MAX_CORNER_DIM``."""
    dim = lower.shape[0]
    if dim > _MAX_CORNER_DIM:
        raise ValueError(
            f"include_corners=True supports at most d={_MAX_CORNER_DIM} dimensions; got d={dim}."
        )
    idx = jnp.arange(1 << dim, dtype=jnp.int32)[:, None]
    shifts = jnp.arange(dim, dtype=jnp.int32)[None, :]
    bits = ((idx >> shifts) & 1).astype(lower.dtype)
    return lower[None, :] + bits * (upper - lower)[None, :]


def _sample_parameter_box(
    *,
    lower: jax.Array,
    upper: jax.Array,
    num_samples: int,
    sampling: BoxSamplingKind,
    rng_key: jax.Array | None,
) -> jax.Array:
    """Draw parameter evaluation points inside ``[lower, upper]``."""
    if sampling == "sobol":
        return sobol_sequence(num_samples=num_samples, lower=lower, upper=upper, rng_key=rng_key)
    if sampling == "sobol_corners":
        points = sobol_sequence(num_samples=num_samples, lower=lower, upper=upper, rng_key=rng_key)
        return jnp.concatenate([_box_vertices(lower, upper), points], axis=0)
    if sampling == "halton":
        return halton_sequence(num_samples=num_samples, lower=lower, upper=upper, skip=16)
    if sampling == "halton_corners":
        points = halton_sequence(num_samples=num_samples, lower=lower, upper=upper, skip=16)
        return jnp.concatenate([_box_vertices(lower, upper), points], axis=0)
    if sampling == "lhs":
        if rng_key is None:
            raise ValueError("rng_key is required when sampling='lhs'.")
        return latin_hypercube_sample(
            num_samples=num_samples, lower=lower, upper=upper, rng_key=rng_key
        )
    if sampling == "uniform":
        if rng_key is None:
            raise ValueError("rng_key is required when sampling='uniform'.")
        return random_sample(num_samples=num_samples, lower=lower, upper=upper, rng_key=rng_key)
    raise ValueError(
        "sampling must be 'sobol', 'sobol_corners', 'halton', 'halton_corners', "
        f"'lhs', or 'uniform'; got {sampling!r}."
    )


def propagate_box_intervals(
    model: Callable[[jax.Array], jax.Array],
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    alpha: float = 0.1,
    num_samples: int = 256,
    sampling: BoxSamplingKind = "sobol",
    rng_key: jax.Array | None = None,
    discrepancy_half_width: ArrayLike | None = None,
) -> NonlinearPropagationResult:
    """Propagate a parameter box ``[lower, upper]`` through a nonlinear model.

    Evaluates ``model`` across a low-discrepancy or stratified sample of the parameter
    hyperbox (including all ``2^d`` vertices when ``sampling`` ends in ``"_corners"``) via
    ``jax.vmap`` and returns the sampled range enclosure as ``input_interval`` alongside
    an optional separate ``discrepancy_adjusted_interval``.

    Args:
        model: Pure-JAX callable mapping one parameter vector ``(d,)`` to an output array.
        lower: 1-D lower parameter bounds ``(d,)``.
        upper: 1-D upper parameter bounds ``(d,)``.
        alpha: Nominal miscoverage level in ``(0, 1)`` inherited by the parameter box
            (e.g., Bonferroni ``alpha / K`` across ``K`` marginal parameter intervals).
        num_samples: Positive number of interior parameter samples.
        sampling: Parameter-box design: ``"sobol"`` (default), ``"sobol_corners"``,
            ``"halton"``, ``"halton_corners"``, ``"lhs"``, or ``"uniform"``.
        rng_key: Optional caller-owned JAX PRNG key (required for ``"lhs"`` and
            ``"uniform"``; optional digital shift for ``"sobol"`` / ``"sobol_corners"``).
        discrepancy_half_width: Optional non-negative structural discrepancy margin kept
            in ``discrepancy_adjusted_interval``.

    Returns:
        :class:`NonlinearPropagationResult` PyTree.

    Raises:
        ValueError: On invalid ``alpha``, ``num_samples``, bounds shapes, or missing
            ``rng_key`` for stochastic sampling modes.
    """
    alpha_val = _validate_alpha(alpha)
    if isinstance(num_samples, bool) or num_samples < 1:
        raise ValueError(f"num_samples must be an integer >= 1; got {num_samples!r}.")

    lo_raw = jnp.asarray(lower)
    hi_raw = jnp.asarray(upper)
    if lo_raw.ndim != 1 or lo_raw.shape != hi_raw.shape or lo_raw.shape[0] < 1:
        raise ValueError(
            f"lower and upper must be matching non-empty 1-D arrays; got {lo_raw.shape}, "
            f"{hi_raw.shape}."
        )
    dtype = working_float_dtype(lo_raw.dtype, hi_raw.dtype)
    lo = lo_raw.astype(dtype)
    hi = hi_raw.astype(dtype)
    if not isinstance(lo, Tracer) and not isinstance(hi, Tracer) and bool(jnp.any(lo > hi)):
        raise ValueError("lower bounds must be <= upper bounds in every coordinate.")

    points = _sample_parameter_box(
        lower=lo,
        upper=hi,
        num_samples=int(num_samples),
        sampling=sampling,
        rng_key=rng_key,
    )
    outputs = jax.vmap(model)(points)
    out_lower = jnp.min(outputs, axis=0)
    out_upper = jnp.max(outputs, axis=0)
    metadata: MetadataItems = (
        ("method", "box_sampling_enclosure"),
        ("sampling", sampling),
        ("num_evaluations", int(points.shape[0])),
        ("include_corners", sampling in ("sobol_corners", "halton_corners")),
        ("includes_discrepancy", False),
    )
    input_interval = PredictionInterval(
        lower=out_lower,
        upper=out_upper,
        coverage=1.0 - alpha_val,
        method="box_sampling_enclosure",
        metadata=metadata,
    )
    adjusted = _apply_discrepancy(input_interval, discrepancy_half_width)
    return NonlinearPropagationResult(
        input_interval=input_interval,
        discrepancy_adjusted_interval=adjusted,
        samples=outputs,
        method="box_sampling_enclosure",
        metadata=metadata,
    )


def propagate_joint_samples(
    model: Callable[[jax.Array], jax.Array],
    parameter_samples: ArrayLike,
    *,
    alpha: float = 0.1,
    discrepancy_half_width: ArrayLike | None = None,
) -> NonlinearPropagationResult:
    """Propagate joint parameter draws through a nonlinear model into quantile intervals.

    Args:
        model: Pure-JAX callable mapping one parameter vector ``(d,)`` to an output array.
        parameter_samples: 2-D array of joint parameter draws ``(M, d)`` with ``M >= 2``.
        alpha: Nominal two-sided miscoverage level in ``(0, 1)``.
        discrepancy_half_width: Optional non-negative structural discrepancy margin kept
            in ``discrepancy_adjusted_interval``.

    Returns:
        :class:`NonlinearPropagationResult` PyTree carrying empirical
        ``[alpha / 2, 1 - alpha / 2]`` input intervals and optional discrepancy-widened
        intervals.

    Raises:
        ValueError: If ``alpha`` lies outside ``(0, 1)`` or ``parameter_samples`` is not
            a 2-D array with at least 2 draws.
    """
    alpha_val = _validate_alpha(alpha)
    samples_raw = jnp.asarray(parameter_samples)
    if samples_raw.ndim != 2 or samples_raw.shape[0] < 2 or samples_raw.shape[1] < 1:
        raise ValueError(
            "parameter_samples must be a 2-D array of shape (M >= 2, d >= 1); "
            f"got {samples_raw.shape}."
        )
    dtype = working_float_dtype(samples_raw.dtype)
    draws = samples_raw.astype(dtype)
    outputs = jax.vmap(model)(draws)
    out_lower = jnp.quantile(outputs, alpha_val / 2.0, axis=0)
    out_upper = jnp.quantile(outputs, 1.0 - alpha_val / 2.0, axis=0)
    metadata: MetadataItems = (
        ("method", "joint_sample_propagation"),
        ("num_samples", int(draws.shape[0])),
        ("includes_discrepancy", False),
    )
    input_interval = PredictionInterval(
        lower=out_lower,
        upper=out_upper,
        coverage=1.0 - alpha_val,
        method="joint_sample_propagation",
        metadata=metadata,
    )
    adjusted = _apply_discrepancy(input_interval, discrepancy_half_width)
    return NonlinearPropagationResult(
        input_interval=input_interval,
        discrepancy_adjusted_interval=adjusted,
        samples=outputs,
        method="joint_sample_propagation",
        metadata=metadata,
    )


__all__ = [
    "BoxSamplingKind",
    "NonlinearPropagationResult",
    "propagate_box_intervals",
    "propagate_joint_samples",
]
