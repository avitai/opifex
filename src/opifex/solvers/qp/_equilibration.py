r"""Equilibration, box projection, and PDLP optimality diagnostics for equality-box QPs.

Provides pure-JAX building blocks for problems of the canonical form

.. math::

    \min_{x \in \mathbb{R}^n} \; \frac{1}{2} x^\top Q x + q^\top x
    \quad \text{s.t.} \quad A x = b, \quad l \le x \le u.

References:
    * Ruiz, D. (2001). "A scaling algorithm to equilibrate both rows and columns norms
      in matrices." *Technical Report RAL-TR-2001-034*.
    * Applegate, D., et al. (2021). "Practical large-scale linear programming using
      primal-dual hybrid gradient." *NeurIPS* 34, 20243-20257.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from substrax.math import safe_divide, safe_sqrt


class QPData(struct.PyTreeNode):
    """Normalized array bundle for an equality-box quadratic program."""

    quadratic: jax.Array
    linear: jax.Array
    eq_matrix: jax.Array
    eq_rhs: jax.Array
    lower: jax.Array
    upper: jax.Array


class RuizScaling(struct.PyTreeNode):
    """Diagonal variable and equality-row scaling factors from Ruiz equilibration.

    Attributes:
        var_scale: Per-variable multiplicative scaling vector ``D_var`` of shape ``(n,)``.
        eq_scale: Per-equality-row multiplicative scaling vector ``D_eq`` of shape ``(m,)``.
    """

    var_scale: jax.Array
    eq_scale: jax.Array


class OptimalityMeasures(struct.PyTreeNode):
    """PDLP relative optimality metrics and bound multipliers in the supremum norm.

    Attributes:
        relative_primal_residual: Relative primal feasibility violation.
        relative_dual_residual: Relative dual stationarity violation.
        relative_gap: Relative primal-dual objective gap.
        primal_objective: Primal quadratic objective ``0.5 x^T Q x + q^T x``.
        dual_objective: Lagrangian dual objective reconstructed from reduced costs.
        dual_lower: Non-negative lower-bound multipliers of shape ``(n,)``.
        dual_upper: Non-negative upper-bound multipliers of shape ``(n,)``.
        dual_residual: Residual stationarity vector of shape ``(n,)``.
        primal_residual_norm: Unnormalized primal feasibility violation.
        absolute_gap: Unnormalized primal-dual objective gap.
    """

    relative_primal_residual: jax.Array
    relative_dual_residual: jax.Array
    relative_gap: jax.Array
    primal_objective: jax.Array
    dual_objective: jax.Array
    dual_lower: jax.Array
    dual_upper: jax.Array
    dual_residual: jax.Array
    primal_residual_norm: jax.Array
    absolute_gap: jax.Array


def symmetrize(matrix: jax.Array) -> jax.Array:
    """Return the symmetric part ``0.5 * (matrix + matrix.T)``.

    Args:
        matrix: Square 2-D array of shape ``(n, n)``.

    Returns:
        Symmetric array of shape ``(n, n)``.
    """
    return 0.5 * (matrix + matrix.T)


def max_abs(vector: jax.Array) -> jax.Array:
    """Compute the supremum norm of ``vector``, returning ``0.0`` when empty.

    Args:
        vector: Array of arbitrary shape.

    Returns:
        Scalar non-negative supremum norm matching ``vector.dtype``.
    """
    return jnp.max(jnp.abs(vector), initial=jnp.asarray(0.0, dtype=vector.dtype))


def safe_bounds(
    lower: jax.Array,
    upper: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Clamp crossed bounds so downstream projections stay well-defined.

    Args:
        lower: Lower-bound array of shape ``(n,)`` (may contain ``-inf``).
        upper: Upper-bound array of shape ``(n,)`` (may contain ``+inf``).

    Returns:
        Tuple ``(lower, safe_upper, valid)`` where ``valid`` is ``True`` iff
        ``lower <= upper`` everywhere.
    """
    valid = jnp.all(lower <= upper)
    return lower, jnp.maximum(upper, lower), valid


def project_box(
    values: jax.Array,
    lower: jax.Array,
    upper: jax.Array,
) -> jax.Array:
    """Project ``values`` onto ``[lower, upper]`` with clean boundary and fixed-var AD.

    Explicitly separates fixed variables (``lower >= upper``) from one-sided active bounds
    so JAX forward- and reverse-mode derivatives avoid tie-splitting ambiguity when
    ``lower == upper`` or ``values == bound``.

    Args:
        values: Input vector of shape ``(n,)``.
        lower: Lower bounds of shape ``(n,)``.
        upper: Upper bounds of shape ``(n,)``.

    Returns:
        Projected vector of shape ``(n,)``.
    """
    is_fixed = lower >= upper
    below = values <= lower
    above = values >= upper
    clamped = jnp.where(below, lower, jnp.where(above, upper, values))
    return jnp.where(is_fixed, lower, clamped)


def detect_active_bounds(
    primal: jax.Array,
    lower: jax.Array,
    upper: jax.Array,
    active_tol: float,
) -> tuple[jax.Array, jax.Array]:
    """Identify mutually exclusive lower and upper active-bound indicator masks.

    Args:
        primal: Candidate primal vector of shape ``(n,)``.
        lower: Lower bounds of shape ``(n,)``.
        upper: Upper bounds of shape ``(n,)``.
        active_tol: Primal proximity tolerance for bound activity.

    Returns:
        Tuple ``(active_lower, active_upper)`` of mutually exclusive ``{0, 1}`` float
        masks matching ``primal.dtype``.
    """
    dtype = primal.dtype
    tol = jnp.asarray(active_tol, dtype=dtype)
    finite_lower = jnp.isfinite(lower)
    finite_upper = jnp.isfinite(upper)
    safe_l = jnp.where(finite_lower, lower, primal)
    safe_u = jnp.where(finite_upper, upper, primal)
    active_lower = (finite_lower & (jnp.abs(primal - safe_l) <= tol)).astype(dtype)
    active_upper = (finite_upper & (jnp.abs(primal - safe_u) <= tol)).astype(dtype)
    fixed = (finite_lower & finite_upper & ((safe_u - safe_l) <= tol)).astype(dtype)
    active_lower = jnp.maximum(active_lower, fixed)
    active_upper = active_upper * (1.0 - active_lower)
    return active_lower, active_upper


def _equilibration_factor(norm: jax.Array) -> jax.Array:
    """Return ``1 / sqrt(norm)``, leaving zero-norm axes unscaled at ``1.0``."""
    return safe_divide(jnp.ones_like(norm), safe_sqrt(norm), fill_value=1.0)


def identity_scaling(n_vars: int, n_eq: int, dtype: jnp.dtype) -> RuizScaling:
    """Construct an identity :class:`RuizScaling` no-op preconditioner.

    Args:
        n_vars: Number of primal variables ``n``.
        n_eq: Number of equality constraints ``m``.
        dtype: Floating array dtype.

    Returns:
        :class:`RuizScaling` with all ones.
    """
    return RuizScaling(
        var_scale=jnp.ones(n_vars, dtype=dtype),
        eq_scale=jnp.ones(n_eq, dtype=dtype),
    )


def ruiz_equilibrate(
    quadratic: jax.Array,
    eq_matrix: jax.Array,
    n_iters: int = 10,
) -> RuizScaling:
    """Compute diagonal Ruiz equilibration scaling for ``(quadratic, eq_matrix)``.

    Zero columns and zero rows receive unit scaling ``1.0`` so isolated variables or
    redundant zero rows never compound across equilibration sweeps (Ruiz 2001).

    Args:
        quadratic: Square Hessian matrix of shape ``(n, n)``.
        eq_matrix: Equality constraint matrix of shape ``(m, n)``.
        n_iters: Number of Ruiz equilibration sweeps.

    Returns:
        :class:`RuizScaling` containing diagonal variable and equality-row scales.
    """
    n_vars = quadratic.shape[0]
    n_eq = eq_matrix.shape[0]
    dtype = quadratic.dtype
    hess = symmetrize(quadratic)

    def _sweep(
        carry: tuple[jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        """Run one Ruiz column-and-row infinity-norm equilibration sweep."""
        d_var, d_eq = carry
        h_scaled = d_var[:, None] * hess * d_var[None, :]
        a_scaled = d_eq[:, None] * eq_matrix * d_var[None, :]
        stacked = jnp.concatenate([h_scaled, a_scaled], axis=0)
        col_norm = jnp.max(jnp.abs(stacked), axis=0, initial=jnp.asarray(0.0, dtype=dtype))
        d_var = d_var * _equilibration_factor(col_norm)
        a_scaled = d_eq[:, None] * eq_matrix * d_var[None, :]
        row_norm = jnp.max(jnp.abs(a_scaled), axis=1, initial=jnp.asarray(0.0, dtype=dtype))
        d_eq = d_eq * _equilibration_factor(row_norm)
        return (d_var, d_eq), None

    init = (jnp.ones(n_vars, dtype=dtype), jnp.ones(n_eq, dtype=dtype))
    (d_var, d_eq), _ = jax.lax.scan(_sweep, init, xs=None, length=n_iters)
    return RuizScaling(var_scale=d_var, eq_scale=d_eq)


def apply_ruiz_scaling(scaling: RuizScaling, data: QPData) -> QPData:
    """Transform ``data`` into Ruiz-equilibrated coordinates.

    Args:
        scaling: Precomputed :class:`RuizScaling`.
        data: Canonical :class:`QPData`.

    Returns:
        Equilibrated :class:`QPData`.
    """
    d_var = scaling.var_scale
    d_eq = scaling.eq_scale
    lower_s = data.lower / d_var
    upper_s = data.upper / d_var
    return QPData(
        quadratic=d_var[:, None] * data.quadratic * d_var[None, :],
        linear=d_var * data.linear,
        eq_matrix=d_eq[:, None] * data.eq_matrix * d_var[None, :],
        eq_rhs=d_eq * data.eq_rhs,
        lower=jnp.minimum(lower_s, upper_s),
        upper=jnp.maximum(lower_s, upper_s),
    )


def optimality_measures(
    data: QPData,
    primal: jax.Array,
    dual_eq: jax.Array,
    *,
    eps_ratio: float = 1.0,
) -> OptimalityMeasures:
    """Evaluate PDLP relative primal, dual, and duality-gap criteria (Applegate et al. 2021).

    Uses sign convention ``Q x + q + A^T y - dual_lower + dual_upper = 0``.

    Args:
        data: Canonical :class:`QPData`.
        primal: Primal iterate ``x`` of shape ``(n,)``.
        dual_eq: Equality multiplier ``y`` of shape ``(m,)``.
        eps_ratio: Ratio ``eps_abs / eps_rel`` added to each relative denominator.

    Returns:
        Populated :class:`OptimalityMeasures` pytree.
    """
    dtype = primal.dtype
    eps_r = jnp.asarray(eps_ratio, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    finite_lower = jnp.isfinite(data.lower)
    finite_upper = jnp.isfinite(data.upper)

    a_x = data.eq_matrix @ primal
    q_x = data.quadratic @ primal
    at_y = data.eq_matrix.T @ dual_eq

    primal_residual = jnp.concatenate(
        [
            a_x - data.eq_rhs,
            jnp.maximum(data.lower - primal, zero),
            jnp.maximum(primal - data.upper, zero),
        ]
    )
    primal_obj = jnp.dot(data.linear, primal) + 0.5 * jnp.dot(primal, q_x)

    grad_primal = data.linear + at_y + q_x
    reduced_costs = (
        jnp.maximum(grad_primal, zero) * finite_lower
        + jnp.minimum(grad_primal, zero) * finite_upper
    )
    dual_residual = grad_primal - reduced_costs

    safe_lower = jnp.where(finite_lower, data.lower, zero)
    safe_upper = jnp.where(finite_upper, data.upper, zero)
    bound_term = jnp.sum(
        jnp.where(
            reduced_costs > zero,
            safe_lower * reduced_costs,
            jnp.where(reduced_costs < zero, safe_upper * reduced_costs, zero),
        )
    )
    dual_obj = -jnp.dot(data.eq_rhs, dual_eq) - 0.5 * jnp.dot(primal, q_x) + bound_term

    primal_norm = max_abs(primal_residual)
    rel_primal = primal_norm / (eps_r + jnp.maximum(max_abs(data.eq_rhs), max_abs(a_x)))
    rel_dual = max_abs(dual_residual) / (
        eps_r + jnp.maximum(jnp.maximum(max_abs(data.linear), max_abs(q_x)), max_abs(at_y))
    )
    abs_gap = jnp.abs(primal_obj - dual_obj)
    rel_gap = abs_gap / (eps_r + jnp.maximum(jnp.abs(primal_obj), jnp.abs(dual_obj)))
    return OptimalityMeasures(
        relative_primal_residual=rel_primal,
        relative_dual_residual=rel_dual,
        relative_gap=rel_gap,
        primal_objective=primal_obj,
        dual_objective=dual_obj,
        dual_lower=jnp.maximum(reduced_costs, zero),
        dual_upper=jnp.maximum(-reduced_costs, zero),
        dual_residual=dual_residual,
        primal_residual_norm=primal_norm,
        absolute_gap=abs_gap,
    )


def is_optimal(measures: OptimalityMeasures, tol: jax.Array) -> jax.Array:
    """Return ``True`` when relative primal, dual, and gap criteria all fall below ``tol``.

    Args:
        measures: Evaluated :class:`OptimalityMeasures`.
        tol: Scalar tolerance array.

    Returns:
        Scalar boolean array indicating PDLP optimality.
    """
    return (
        (measures.relative_dual_residual <= tol)
        & (measures.relative_primal_residual <= tol)
        & (measures.relative_gap <= tol)
    )
