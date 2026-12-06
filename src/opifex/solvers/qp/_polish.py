r"""Reduced ``(n + m)`` symmetric active-set KKT polish with iterative refinement.

Given mutually exclusive lower/upper active-bound masks ``(a_l, a_u)`` with fixed-variable
mask ``a = a_l + a_u``, free mask ``f = 1 - a``, and pinned values ``x_fix = a_l l + a_u u``,
solves the reduced symmetric saddle-point system

.. math::

    \begin{bmatrix}
        F Q F + \operatorname{diag}(a) + \varepsilon F & F A^\top \\
        A F & -\varepsilon I_m
    \end{bmatrix}
    \begin{bmatrix} x \\ y \end{bmatrix}
    =
    \begin{bmatrix}
        -F (q + Q x_{\text{fix}}) + x_{\text{fix}} \\
        b - A x_{\text{fix}}
    \end{bmatrix}

with a single LU factorization followed by iterative refinement (Stellato et al. 2020, §4.3).
Active coordinates satisfy ``x_j = x_{\text{fix}, j}`` directly without Tikhonov drift, and
the system size is ``(n + m)`` rather than ``(3n + m)``.

References:
    * Murty, K. G. (1988). *Linear Complementarity, Linear and Nonlinear Programming*.
    * Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.), §16.5.
    * Stellato, B., et al. (2020). "OSQP: An operator splitting solver for quadratic
      programs." *Math. Program. Comput.* 12, 637-672 (§4.3).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from substrax.control_flow import while_loop

from opifex.solvers.qp._equilibration import QPData, symmetrize


_REFINE_ITERS: int = 3


class _PolishCarry(struct.PyTreeNode):
    """Internal carry for early-stopping active-set refinement."""

    active_lower: jax.Array
    active_upper: jax.Array
    primal: jax.Array
    dual_eq: jax.Array
    step_count: jax.Array
    done: jax.Array


def solve_reduced_kkt(
    data: QPData,
    active_lower: jax.Array,
    active_upper: jax.Array,
    kkt_reg: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Solve the reduced ``(n + m)`` symmetric active-set KKT system with iterative refinement.

    Args:
        data: Equality-box :class:`QPData`.
        active_lower: Float ``{0, 1}`` lower-active mask of shape ``(n,)``.
        active_upper: Float ``{0, 1}`` upper-active mask of shape ``(n,)``.
        kkt_reg: Non-negative Tikhonov regularization scalar for rank-deficient constraints.

    Returns:
        Tuple ``(primal, dual_eq)`` of shapes ``(n,)`` and ``(m,)``.
    """
    n_vars = data.linear.shape[0]
    n_eq = data.eq_rhs.shape[0]
    dtype = data.linear.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    reg = jnp.asarray(kkt_reg, dtype=dtype)

    a_l = active_lower.astype(dtype)
    a_u = active_upper.astype(dtype) * (1.0 - a_l)
    fixed = jnp.maximum(a_l, a_u)
    free = 1.0 - fixed

    safe_l = jnp.where(a_l > zero, data.lower, zero)
    safe_u = jnp.where(a_u > zero, data.upper, zero)
    x_fix = a_l * safe_l + a_u * safe_u

    hess = symmetrize(data.quadratic)
    free_col = free[:, None]
    free_row = free[None, :]
    top_left_exact = free_col * hess * free_row + jnp.diag(fixed)
    top_right = free_col * data.eq_matrix.T
    bottom_left = data.eq_matrix * free_row
    bottom_right_exact = jnp.zeros((n_eq, n_eq), dtype=dtype)

    kkt_exact = jnp.concatenate(
        [
            jnp.concatenate([top_left_exact, top_right], axis=1),
            jnp.concatenate([bottom_left, bottom_right_exact], axis=1),
        ],
        axis=0,
    )
    diag_reg = jnp.concatenate([reg * free, jnp.full(n_eq, -reg, dtype=dtype)], axis=0)
    kkt_reg_mat = kkt_exact + jnp.diag(diag_reg)

    rhs_x = -free * (data.linear + hess @ x_fix) + x_fix
    rhs_y = data.eq_rhs - data.eq_matrix @ x_fix
    rhs = jnp.concatenate([rhs_x, rhs_y], axis=0)

    lu_and_piv = jax.scipy.linalg.lu_factor(kkt_reg_mat)
    sol = jax.scipy.linalg.lu_solve(lu_and_piv, rhs)
    for _ in range(_REFINE_ITERS):
        sol = sol + jax.scipy.linalg.lu_solve(lu_and_piv, rhs - kkt_exact @ sol)
    return sol[:n_vars], sol[n_vars:]


def polish_active_set(
    data: QPData,
    active_lower_init: jax.Array,
    active_upper_init: jax.Array,
    *,
    kkt_reg: jax.Array,
    feasibility_tol: float,
    max_refine_iters: int,
    checkpointed: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Polish candidate active set with early-stopping Murty bound refinement.

    Stops as soon as the polished primal satisfies all box bounds within ``feasibility_tol``
    or no new violated bounds are added, avoiding redundant KKT factorizations.

    Args:
        data: Equality-box :class:`QPData`.
        active_lower_init: Initial lower-active mask of shape ``(n,)``.
        active_upper_init: Initial upper-active mask of shape ``(n,)``.
        kkt_reg: Tikhonov regularization scalar for the reduced KKT solve.
        feasibility_tol: Box-violation tolerance triggering active-set expansion.
        max_refine_iters: Maximum number of active-set KKT solves.
        checkpointed: Whether to use a reverse-AD-compatible checkpointed loop.

    Returns:
        Tuple ``(primal, dual_eq, active_lower, active_upper)``.
    """
    dtype = data.linear.dtype
    tol = jnp.asarray(feasibility_tol, dtype=dtype)
    finite_l = jnp.isfinite(data.lower)
    finite_u = jnp.isfinite(data.upper)
    safe_l = jnp.where(finite_l, data.lower, jnp.asarray(0.0, dtype=dtype))
    safe_u = jnp.where(finite_u, data.upper, jnp.asarray(0.0, dtype=dtype))

    init_l = active_lower_init.astype(dtype)
    init_u = active_upper_init.astype(dtype) * (1.0 - init_l)
    init = _PolishCarry(
        active_lower=init_l,
        active_upper=init_u,
        primal=jnp.zeros_like(data.linear),
        dual_eq=jnp.zeros_like(data.eq_rhs),
        step_count=jnp.asarray(0, dtype=jnp.int32),
        done=jnp.asarray(False, dtype=jnp.bool_),
    )

    def _cond(carry: _PolishCarry) -> jax.Array:
        """Continue refining while bounds remain violated within the refinement budget."""
        return (~carry.done) & (carry.step_count < max_refine_iters)

    def _body(carry: _PolishCarry) -> _PolishCarry:
        """Solve the reduced KKT system and add any newly violated box bounds."""
        a_l = carry.active_lower
        a_u = carry.active_upper * (1.0 - a_l)
        x_pol, y_pol = solve_reduced_kkt(data, a_l, a_u, kkt_reg)
        low_viol = (finite_l & (x_pol < safe_l - tol)).astype(dtype)
        up_viol = (finite_u & (x_pol > safe_u + tol)).astype(dtype)
        next_l = jnp.maximum(a_l, low_viol)
        next_u = jnp.maximum(a_u, up_viol) * (1.0 - next_l)
        no_new = jnp.all((next_l == a_l) & (next_u == a_u))
        nonfinite = (~jnp.all(jnp.isfinite(x_pol))) | (~jnp.all(jnp.isfinite(y_pol)))
        return _PolishCarry(
            active_lower=next_l,
            active_upper=next_u,
            primal=x_pol,
            dual_eq=y_pol,
            step_count=carry.step_count + jnp.asarray(1, dtype=jnp.int32),
            done=no_new | nonfinite,
        )

    loop_kind = "checkpointed" if checkpointed else "lax"
    final = while_loop(_cond, _body, init, kind=loop_kind, max_steps=max_refine_iters)
    return final.primal, final.dual_eq, final.active_lower, final.active_upper
