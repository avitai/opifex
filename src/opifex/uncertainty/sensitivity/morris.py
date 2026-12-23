"""Morris elementary-effects screening with Campolongo optimal trajectory selection.

Draws ``r`` trajectories of length ``d + 1`` on a ``num_levels`` grid in
``[lower, upper]^d`` (optionally selecting a space-filling subset of ``r`` trajectories
from ``M > r`` candidates following Campolongo et al. 2007 and Ruano et al. 2012).
Supports both scalar-valued and vector-valued models ``f: R^d -> R^{...}`` while
preserving ``float32`` / ``float64`` precision.

References:
    * Morris, M. D. (1991). "Factorial sampling plans for preliminary computational
      experiments." *Technometrics* 33(2), 161-174.
    * Campolongo, F., Cariboni, J., & Saltelli, A. (2007). "An effective screening
      design for sensitivity analysis of large models." *Environmental Modelling &
      Software* 22(10), 1509-1518.
    * Ruano, M. V., Ribes, J., Seco, A., & Ferrer, J. (2012). "An improved sampling
      strategy based on trajectory design for application of the Morris method to
      systems with many input factors." *Environmental Modelling & Software* 37, 103-109.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import struct
from substrax.math import safe_sqrt, working_float_dtype


if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import DTypeLike


@struct.dataclass(slots=True, kw_only=True)
class MorrisResult:
    """PyTree container for Morris elementary-effects screening statistics.

    Attributes:
        mu_star: Mean of absolute elementary effects, shape ``(d, *out_shape)``.
        mu: Mean of signed elementary effects, shape ``(d, *out_shape)``.
        sigma: Standard deviation of elementary effects, shape ``(d, *out_shape)``.
        num_trajectories: ``r``, the number of evaluated trajectories.
        num_levels: ``p``, the number of grid levels per dimension.
    """

    mu_star: jax.Array
    mu: jax.Array
    sigma: jax.Array
    num_trajectories: int = struct.field(pytree_node=False)
    num_levels: int = struct.field(pytree_node=False)


def _build_trajectory(
    rng_key: jax.Array,
    dim: int,
    num_levels: int,
    *,
    dtype: DTypeLike = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Draw a single Morris trajectory of length ``dim + 1`` in ``[0, 1]^d``.

    Args:
        rng_key: Key for the starting point, perturbation order, and step signs.
        dim: Number of input dimensions ``d``.
        num_levels: Number of grid levels ``p >= 2`` per dimension.
        dtype: Floating-point dtype for trajectory coordinates.

    Returns:
        Tuple ``(points, order)`` where ``points`` has shape ``(d + 1, d)`` in
        ``[0, 1]^d`` and ``order`` has shape ``(d,)`` naming the perturbed axis per step.
    """
    delta = jnp.asarray(num_levels / (2.0 * (num_levels - 1)), dtype=dtype)
    denom = jnp.asarray(num_levels - 1, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    base_key, perm_key, sign_key = jax.random.split(rng_key, 3)
    base = (
        jax.random.randint(
            base_key,
            shape=(dim,),
            minval=0,
            maxval=num_levels // 2,
        ).astype(dtype)
        / denom
    )
    order = jax.random.permutation(perm_key, dim)
    signs = jax.random.choice(sign_key, jnp.asarray([1.0, -1.0], dtype=dtype), shape=(dim,))
    signs_by_dimension = jnp.zeros(dim, dtype=dtype).at[order].set(signs)
    start = base + jnp.where(signs_by_dimension < zero, delta, zero)

    def step(point: jax.Array, perturb_idx: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Perturb one input dimension to advance the Morris trajectory."""
        i = order[perturb_idx]
        new_point = point.at[i].add(signs[perturb_idx] * delta)
        return new_point, new_point

    _, perturbed = jax.lax.scan(step, start, jnp.arange(dim))
    points = jnp.concatenate([start[None, :], perturbed], axis=0)
    return points, order


def _select_campolongo_trajectories(
    candidate_points: jax.Array,
    num_trajectories: int,
) -> jax.Array:
    r"""Select ``r`` space-filling trajectories via Campolongo (2007) / Ruano (2012) greedy maximin.

    Maximizes the sum of squared Campolongo trajectory distances
    :math:`D_{ab} = \sum_{i,j} \|X^{(a)}_i - X^{(b)}_j\|_2` using a pure-JAX greedy
    pass seeded with the farthest candidate pair.

    Args:
        candidate_points: Candidate trajectories of shape ``(M, d + 1, d)``.
        num_trajectories: Target subset size ``r <= M``.

    Returns:
        1-D ``int32`` indices of shape ``(r,)`` into ``candidate_points``.
    """
    num_candidates = candidate_points.shape[0]
    dtype = candidate_points.dtype

    def _pair_distance(pts_a: jax.Array, pts_b: jax.Array) -> jax.Array:
        diff = pts_a[:, None, :] - pts_b[None, :, :]
        return jnp.sum(safe_sqrt(jnp.sum(diff * diff, axis=-1)))

    dist_mat = jax.vmap(lambda a: jax.vmap(lambda b: _pair_distance(a, b))(candidate_points))(
        candidate_points
    )
    sq_dist = dist_mat * dist_mat
    diag_mask = jnp.eye(num_candidates, dtype=bool)
    off_diag = jnp.where(diag_mask, jnp.asarray(-1.0, dtype=dtype), sq_dist)
    flat_best = jnp.argmax(off_diag)
    first_idx = (flat_best // num_candidates).astype(jnp.int32)
    second_idx = (flat_best % num_candidates).astype(jnp.int32)

    if num_trajectories == 1:
        return first_idx[None]
    if num_trajectories == 2:
        return jnp.stack([first_idx, second_idx])

    init_mask = (
        jnp.zeros(num_candidates, dtype=bool).at[first_idx].set(True).at[second_idx].set(True)
    )
    init_scores = sq_dist[first_idx] + sq_dist[second_idx]

    def _pick_next(
        carry: tuple[jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        selected_mask, score_sum = carry
        masked_scores = jnp.where(selected_mask, jnp.asarray(-jnp.inf, dtype=dtype), score_sum)
        next_idx = jnp.argmax(masked_scores).astype(jnp.int32)
        new_mask = selected_mask.at[next_idx].set(True)
        new_scores = score_sum + sq_dist[next_idx]
        return (new_mask, new_scores), next_idx

    _, rest_indices = jax.lax.scan(
        _pick_next,
        (init_mask, init_scores),
        None,
        length=num_trajectories - 2,
    )
    return jnp.concatenate([jnp.stack([first_idx, second_idx]), rest_indices], axis=0)


def morris_screening(
    model: Callable[[jax.Array], jax.Array],
    *,
    num_trajectories: int,
    num_levels: int,
    lower: jax.Array,
    upper: jax.Array,
    rng_key: jax.Array,
    num_candidate_trajectories: int | None = None,
) -> MorrisResult:
    """Run Morris elementary-effects screening on scalar- or vector-valued ``model``.

    Args:
        model: Callable ``f(x)`` accepting input arrays of shape ``(..., d)`` and
            returning ``(..., *out_shape)``. JAX-traceable.
        num_trajectories: ``r``, the number of trajectories evaluated on ``model``.
        num_levels: ``p``, the number of grid levels per dimension (must be ``>= 2``).
        lower: Lower box bounds, shape ``(d,)``.
        upper: Upper box bounds, shape ``(d,)``.
        rng_key: Caller-owned JAX PRNG key.
        num_candidate_trajectories: Optional oversampled candidate pool size
            ``M >= num_trajectories`` for Campolongo et al. (2007) optimal trajectory
            selection before evaluating ``model``. When ``None`` or equal to
            ``num_trajectories``, all drawn trajectories are evaluated directly.

    Returns:
        :class:`MorrisResult` PyTree with ``mu_star``, ``mu``, and ``sigma`` of shape
        ``(d, *out_shape)``.

    Raises:
        ValueError: If bounds mismatch, ``num_trajectories <= 0``, ``num_levels < 2``,
            or ``num_candidate_trajectories < num_trajectories``.
    """
    if lower.ndim != 1 or lower.shape != upper.shape or lower.shape[0] < 1:
        raise ValueError(
            f"lower and upper must share non-empty 1-D shape; got {lower.shape} vs {upper.shape}."
        )
    if num_trajectories <= 0:
        raise ValueError(f"num_trajectories must be positive; got {num_trajectories}.")
    if num_levels < 2:
        raise ValueError(f"num_levels must be >= 2; got {num_levels}.")
    pool_size = (
        num_trajectories if num_candidate_trajectories is None else num_candidate_trajectories
    )
    if pool_size < num_trajectories:
        raise ValueError(
            f"num_candidate_trajectories ({pool_size}) must be >= "
            f"num_trajectories ({num_trajectories})."
        )

    dim = int(lower.shape[0])
    dtype = working_float_dtype(lower, upper)
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)
    scale = hi - lo

    keys = jax.random.split(rng_key, pool_size)
    all_points_unit, all_orders = jax.vmap(
        lambda k: _build_trajectory(k, dim, num_levels, dtype=dtype)
    )(keys)

    if pool_size > num_trajectories:
        chosen = _select_campolongo_trajectories(all_points_unit, num_trajectories)
        points_unit_batch = all_points_unit[chosen]
        orders_batch = all_orders[chosen]
    else:
        points_unit_batch = all_points_unit
        orders_batch = all_orders

    def _trajectory_effects(points_unit: jax.Array, order: jax.Array) -> jax.Array:
        """Return one trajectory's signed elementary effects, shape ``(d, *out_shape)``."""
        points = points_unit * scale + lo
        outputs = jnp.asarray(model(points), dtype=dtype)
        diffs = outputs[1:] - outputs[:-1]
        unit_step = points_unit[1:] - points_unit[:-1]
        step_signed = unit_step[jnp.arange(dim), order]
        step_view = step_signed.reshape((dim, *([1] * (diffs.ndim - 1))))
        elementary_effects = diffs / step_view
        out_shape = outputs.shape[1:]
        return jnp.zeros((dim, *out_shape), dtype=dtype).at[order].set(elementary_effects)

    effects = jax.vmap(_trajectory_effects)(points_unit_batch, orders_batch)

    sigma_ddof = 1 if num_trajectories > 1 else 0
    return MorrisResult(
        mu_star=jnp.mean(jnp.abs(effects), axis=0),
        mu=jnp.mean(effects, axis=0),
        sigma=jnp.std(effects, axis=0, ddof=sigma_ddof),
        num_trajectories=num_trajectories,
        num_levels=num_levels,
    )


__all__ = ["MorrisResult", "morris_screening"]
