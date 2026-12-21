r"""Box-constraint utilities for Coleman-Li trust-region Levenberg-Marquardt.

Implements box projection with double-``where`` infinite-bound gradient hygiene,
Coleman-Li affine scaling (Branch, Coleman & Li 1999, Eq. 2.1; Bellavia, Macconi &
Morini 2006), projected Cauchy fallback, and projected-gradient fixed-point stationarity
residuals for implicit differentiation (Blondel et al. 2022, Theorem 1).

References:
    * Branch, M. A., Coleman, T. F., & Li, Y. (1999). "A Subspace, Interior, and
      Conjugate Gradient Method for Large-Scale Bound-Constrained Minimization Problems."
      *SIAM J. Sci. Comput.* 21(1), 1-23.
    * Bellavia, S., Macconi, M., & Morini, B. (2006). "An affine scaling trust-region
      approach to bound-constrained nonlinear systems." *IMA J. Numer. Anal.* 26(3),
      501-522.
    * Blondel, M., et al. (2022). "Efficient and Modular Implicit Differentiation."
      *NeurIPS* 35, 5230-5242.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
from jax.flatten_util import ravel_pytree
from substrax.math import safe_sqrt


class BoxBounds(NamedTuple):
    """Flattened box-constraint bounds matching a solver's raveled parameter vector.

    Attributes:
        lower: Elementwise lower bounds (``-inf`` where unbounded below).
        upper: Elementwise upper bounds (``+inf`` where unbounded above).
        valid: Scalar boolean array indicating no ``NaN`` entries and ``lower <= upper``.
    """

    lower: jax.Array
    upper: jax.Array
    valid: jax.Array


def _broadcast_bound_tree(
    bound: Any,
    template: Any,
    default_fill: float,
    dtype: jnp.dtype,
    name: str,
) -> jax.Array:
    """Broadcast a ``None``, scalar, or matching pytree bound into a flat vector."""
    if bound is None:
        vec, _ = ravel_pytree(
            jax.tree.map(lambda leaf: jnp.full_like(leaf, default_fill), template)
        )
        return vec.astype(dtype)

    if isinstance(bound, (int, float)) or (isinstance(bound, jax.Array) and bound.ndim == 0):
        scalar = jnp.asarray(bound, dtype=dtype)
        vec, _ = ravel_pytree(
            jax.tree.map(lambda leaf: jnp.broadcast_to(scalar, leaf.shape), template)
        )
        return vec.astype(dtype)

    template_def = jax.tree.structure(template)
    bound_def = jax.tree.structure(bound)
    if bound_def != template_def:
        msg = (
            f"{name} pytree structure {bound_def} does not match "
            f"initial_params structure {template_def}"
        )
        raise ValueError(msg)

    def _align_leaf(b_leaf: Any, t_leaf: jax.Array) -> jax.Array:
        arr = jnp.asarray(b_leaf, dtype=dtype)
        try:
            return jnp.broadcast_to(arr, t_leaf.shape)
        except ValueError as exc:
            msg = (
                f"{name} leaf shape {arr.shape} is not broadcastable to "
                f"initial_params leaf shape {t_leaf.shape}"
            )
            raise ValueError(msg) from exc

    aligned = jax.tree.map(_align_leaf, bound, template)
    vec, _ = ravel_pytree(aligned)
    return vec.astype(dtype)


def prepare_box_bounds(
    lower_bounds: Any,
    upper_bounds: Any,
    template_params: Any,
    dtype: jnp.dtype,
) -> BoxBounds | None:
    """Validate and flatten optional box bounds against ``template_params``.

    Returns ``None`` when both ``lower_bounds`` and ``upper_bounds`` are ``None``,
    preserving the unconstrained fast path with zero overhead.

    Args:
        lower_bounds: Optional lower bound (``None``, scalar, or matching pytree).
        upper_bounds: Optional upper bound (``None``, scalar, or matching pytree).
        template_params: Cast initial parameter pytree defining leaves and shapes.
        dtype: Working floating dtype.

    Returns:
        Flattened :class:`BoxBounds` or ``None`` if unconstrained.
    """
    if lower_bounds is None and upper_bounds is None:
        return None
    lower = _broadcast_bound_tree(lower_bounds, template_params, -jnp.inf, dtype, "lower_bounds")
    upper = _broadcast_bound_tree(upper_bounds, template_params, jnp.inf, dtype, "upper_bounds")
    valid = jnp.all(~jnp.isnan(lower)) & jnp.all(~jnp.isnan(upper)) & jnp.all(lower <= upper)
    return BoxBounds(lower=lower, upper=upper, valid=valid)


def safe_box_project(z: jax.Array, lower: jax.Array, upper: jax.Array) -> jax.Array:
    """Project ``z`` onto ``[lower, upper]`` without ``0 * inf`` NaN reverse tangents.

    Args:
        z: Input parameter vector.
        lower: Elementwise lower bounds (may contain ``-inf``).
        upper: Elementwise upper bounds (may contain ``+inf``).

    Returns:
        Projected vector inside ``[lower, upper]``.
    """
    lo_finite = jnp.isfinite(lower)
    hi_finite = jnp.isfinite(upper)
    safe_lo = jnp.where(lo_finite, lower, jnp.zeros_like(z))
    safe_hi = jnp.where(hi_finite, upper, jnp.zeros_like(z))
    clamped_lo = jnp.where(lo_finite & (z < lower), safe_lo, z)
    return jnp.where(hi_finite & (clamped_lo > upper), safe_hi, clamped_lo)


def projected_gradient_norm(
    theta: jax.Array,
    grad: jax.Array,
    bounds: BoxBounds | None,
) -> jax.Array:
    """Compute infinity-norm of the KKT optimality residual (projected gradient when bounded).

    Args:
        theta: Current feasible parameter vector.
        grad: Objective gradient ``J^T W r``.
        bounds: Optional :class:`BoxBounds`.

    Returns:
        Scalar infinity-norm optimality residual.
    """
    if bounds is None:
        return jnp.max(jnp.abs(grad))
    pg_res = theta - safe_box_project(theta - grad, bounds.lower, bounds.upper)
    return jnp.max(jnp.abs(pg_res))


def coleman_li_scaling(
    theta: jax.Array,
    grad: jax.Array,
    bounds: BoxBounds,
) -> tuple[jax.Array, jax.Array]:
    """Compute Coleman-Li affine scaling ``sqrt(v)`` and diagonal curvature ``C = |g * J_v|``.

    Follows Branch, Coleman & Li (1999, Eq. 2.1): ``v_i = u_i - theta_i`` when ``g_i < 0``
    and ``u_i < inf``; ``v_i = theta_i - l_i`` when ``g_i >= 0`` and ``l_i > -inf``;
    and ``v_i = 1`` otherwise.

    Args:
        theta: Current feasible iterate in ``[lower, upper]``.
        grad: Objective gradient ``J^T W r``.
        bounds: Active :class:`BoxBounds`.

    Returns:
        Tuple ``(d_scale, curvature)`` where ``d_scale = sqrt(v) >= 0`` and
        ``curvature = max(grad * J_v, 0) >= 0``.
    """
    dtype = theta.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    use_upper = (grad < zero) & jnp.isfinite(bounds.upper)
    use_lower = (grad >= zero) & jnp.isfinite(bounds.lower)
    safe_hi = jnp.where(jnp.isfinite(bounds.upper), bounds.upper, theta)
    safe_lo = jnp.where(jnp.isfinite(bounds.lower), bounds.lower, theta)
    v = jnp.where(
        use_upper,
        jnp.maximum(safe_hi - theta, zero),
        jnp.where(use_lower, jnp.maximum(theta - safe_lo, zero), one),
    )
    jv_diag = jnp.where(use_upper, -one, jnp.where(use_lower, one, zero))
    curvature = jnp.maximum(grad * jv_diag, zero)
    return safe_sqrt(v), curvature


def solve_scaled_qr_step(
    jac_w: jax.Array,
    res_w: jax.Array,
    col_scale: jax.Array,
    damping: jax.Array,
    d_scale: jax.Array,
    curvature: jax.Array,
) -> jax.Array:
    """Solve Coleman-Li affine-scaled damped least-squares step via thin Householder QR."""
    num_obs = res_w.shape[0]
    scaled_jac = jac_w * d_scale[None, :]
    reg_diag = safe_sqrt(damping * (col_scale * col_scale) + curvature)
    aug_jac = jnp.concatenate([scaled_jac, jnp.diag(reg_diag)], axis=0)
    q_mat, r_tri = jsp_linalg.qr(aug_jac, mode="economic")
    rhs_proj = -(q_mat[:num_obs, :].T @ res_w)
    delta_hat = jsp_linalg.solve_triangular(r_tri, rhs_proj, lower=False)
    return d_scale * delta_hat


def solve_scaled_cholesky_step(
    jac_w: jax.Array,
    grad: jax.Array,
    col_scale: jax.Array,
    damping: jax.Array,
    d_scale: jax.Array,
    curvature: jax.Array,
) -> jax.Array:
    """Solve Coleman-Li affine-scaled damped normal equations via Cholesky with ridge fallback."""
    dtype = grad.dtype
    scaled_jac = jac_w * d_scale[None, :]
    jtj = scaled_jac.T @ scaled_jac
    reg_diag = damping * (col_scale * col_scale) + curvature
    lhs = jtj + jnp.diag(reg_diag)
    neg_scaled_grad = -(d_scale * grad)
    cho_fac = jsp_linalg.cho_factor(lhs, lower=True)
    delta_cho = jsp_linalg.cho_solve(cho_fac, neg_scaled_grad)
    ridge = jnp.finfo(dtype).eps * jnp.maximum(jnp.max(jnp.diag(lhs)), jnp.asarray(1.0, dtype))
    delta_lu = jnp.linalg.solve(lhs + ridge * jnp.eye(grad.shape[0], dtype=dtype), neg_scaled_grad)
    delta_hat = jnp.where(jnp.all(jnp.isfinite(delta_cho)), delta_cho, delta_lu)
    return d_scale * delta_hat


def projected_cauchy_step(
    theta: jax.Array,
    grad: jax.Array,
    j_grad: jax.Array,
    col_scale: jax.Array,
    damping: jax.Array,
    bounds: BoxBounds,
    direction: jax.Array,
) -> jax.Array:
    """Compute exact 1D damped quadratic step along ``-direction`` projected onto the box.

    Args:
        theta: Current feasible iterate.
        grad: Objective gradient ``J^T W r``.
        j_grad: Linearized directional derivative ``J_w @ direction``.
        col_scale: Diagonal trust-region scaling vector.
        damping: Current LM damping parameter.
        bounds: Active :class:`BoxBounds`.
        direction: Scaled gradient direction (e.g. ``d_scale^2 * grad``).

    Returns:
        Feasible increment ``delta`` such that ``theta + delta`` lies in ``[lower, upper]``.
    """
    dtype = theta.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    num = jnp.dot(grad, direction)
    denom = jnp.sum(j_grad * j_grad) + damping * jnp.sum((col_scale * direction) ** 2)
    has_pos = (num > zero) & (denom > zero) & jnp.isfinite(num) & jnp.isfinite(denom)
    alpha = jnp.where(has_pos, num / jnp.where(has_pos, denom, one), zero)
    cand = safe_box_project(theta - alpha * direction, bounds.lower, bounds.upper)
    return cand - theta


def select_best_feasible_step(
    grad: jax.Array,
    candidates: tuple[tuple[jax.Array, jax.Array], ...],
) -> tuple[jax.Array, jax.Array]:
    """Select the feasible ``(delta, J_w @ delta)`` pair maximizing quadratic model reduction."""
    best_delta, best_j_delta = candidates[0]
    best_pred = -jnp.dot(best_delta, grad) - 0.5 * jnp.sum(best_j_delta * best_j_delta)
    best_ok = jnp.all(jnp.isfinite(best_delta)) & jnp.isfinite(best_pred)
    for cand_delta, cand_j_delta in candidates[1:]:
        cand_pred = -jnp.dot(cand_delta, grad) - 0.5 * jnp.sum(cand_j_delta * cand_j_delta)
        cand_ok = jnp.all(jnp.isfinite(cand_delta)) & jnp.isfinite(cand_pred)
        take = cand_ok & ((~best_ok) | (cand_pred > best_pred))
        best_delta = jnp.where(take, cand_delta, best_delta)
        best_j_delta = jnp.where(take, cand_j_delta, best_j_delta)
        best_pred = jnp.where(take, cand_pred, best_pred)
        best_ok = best_ok | cand_ok
    return best_delta, best_j_delta
