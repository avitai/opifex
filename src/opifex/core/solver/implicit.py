r"""Shared implicit-differentiation, tangent linear solvers, and dtype utilities.

Provides :func:`solve_custom_root_with_aux` and three user-selectable tangent linear
solvers for :func:`jax.lax.custom_root`, all wrapped in
:func:`jax.lax.custom_linear_solve`:

1. :func:`dense_tangent_solve` (default): materializes and partial-pivoting LU-factors
   the dense Jacobian once per linear operator (even when the right-hand side is batched
   under :func:`jax.vmap` or :func:`jax.jacrev`), enforcing an :math:`O(n^2)` alternating
   triangular-solve conditioning policy :math:`\hat{\kappa}(A) < (\sqrt{n}\,u)^{-1}` and a
   Rigal-Gaches (1967; Higham 2002, Ch. 7, §7.1) normwise backward-error
   contract. Returns ``NaN`` on every singular or ill-conditioned operator; an accepted
   dense tangent is normwise backward-stable with relative forward error
   :math:`O(\kappa(A)\,u)`.
2. :func:`lsmr_tangent_solve` and :func:`gmres_tangent_solve` (matrix-free Krylov solvers
   via Fong & Saunders 2011 Golub-Kahan bidiagonalization and Saad & Schultz 1986
   restarted Arnoldi GMRES): Krylov tangent solves enforce the Paige & Saunders (1982, §6)
   and Higham (2002, Ch. 17, §17.5) backward-error compatible-system criterion S1
   (:math:`\|A\hat{x} - b\|_2 \le \text{rtol}\,\|b\|_2 + \text{atol}\,\|A\|\,\|\hat{x}\|_2`,
   with defaults :math:`\text{rtol} = \max(16\,u, 10^{-12})` and :math:`\text{atol} = u`)
   together with the solution-growth / conditioning ceiling S3
   (:math:`\text{conlim} = (\sqrt{n}\,u)^{-1}`, Paige & Saunders 1982, §6.3).
   :func:`lsmr_tangent_solve` accepts only compatible-system status codes
   ``istop in {1, 4}``; :func:`gmres_tangent_solve` runs up to SciPy's default
   ``max(20, ceil(10 * n / restart))`` cycles and accepts iff S1 and S3 hold. Under S1 + S3,
   any inconsistent residual exceeding :math:`(\text{rtol} + \text{atol}\cdot\text{conlim})\|b\|_2`
   is refused as ``NaN``, whereas residuals within :math:`\text{atol}\,\|A\|\,\|\hat{x}\|_2`
   (up to :math:`\sim \|b\|_2 / \sqrt{n}` when S3 approaches ``conlim``) solve a nearby
   compatible system (Rigal & Gaches 1967; setting ``atol=0.0`` tightens refusal to pure
   relative residual ``rtol``). Because GMRES accesses :math:`A` without :math:`A^\top`, use
   :func:`lsmr_tangent_solve` when inconsistent singular systems must be refused via the
   normal-equation criterion S2. A consistent singular system whose Krylov space excludes
   :math:`\ker(A)` receives a solution in :math:`\mathcal{K}(A, b)`. Because
   :math:`\hat{x} - x = A^{-1}(A\hat{x} - b)` and :math:`\|b\|_2 \le \|A\|_2\,\|x\|_2`, an
   accepted nonsingular Krylov tangent satisfies
   :math:`\|\hat{x} - x\|_2 / \|x\|_2 \le \|A\|_2\,\|A^{-1}\|_2\,\|A\hat{x} - b\|_2 /
   \|b\|_2 = \kappa_2(A)\,\|A\hat{x} - b\|_2 / \|b\|_2` (Higham 2002, Ch. 7).

All three tangent solvers apply :func:`substrax.solver.guard_nonfinite_tangents` around
:func:`jax.lax.custom_linear_solve`, establishing Opifex's ``jit``-safe ``NaN`` convention:
whenever a primal solve is refused (``NaN``), forward and reverse derivatives through that
solve also evaluate to ``NaN`` rather than propagating partial coordinate derivatives, while
keeping the primal trace strictly linear for :func:`jax.lax.custom_root` transposition.

References:
    * Rigal, J. L., & Gaches, J. (1967). "On the compatibility of a given solution with
      the data of a linear system." *J. ACM* 14(3), 543-548.
    * Paige, C. C., & Saunders, M. A. (1982). "LSQR: An algorithm for sparse linear
      equations and sparse least squares." *ACM Trans. Math. Softw.* 8(1), 43-71 (§6).
    * Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.).
      SIAM, Ch. 7, Ch. 9 (§9.3), & Ch. 17 (§17.5).
    * Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM,
      Ch. 6 (§6.5).
    * Fong, D. C.-L., & Saunders, M. (2011). "LSMR: An iterative algorithm for sparse
      least-squares problems." *SIAM J. Sci. Comput.* 33(5), 2950-2971 (§3.5-3.6, §7.3).
    * Meurant, G., & Strakoš, Z. (2006). "The Lanczos and conjugate gradient algorithms in
      finite precision arithmetic." *Acta Numerica* 15, 471-542.
    * Saad, Y., & Schultz, M. H. (1986). "GMRES: A generalized minimal residual algorithm
      for solving nonsymmetric linear systems." *SIAM J. Sci. Stat. Comput.* 7(3), 856-869.
    * Brown, P. N., & Walker, H. F. (1997). "GMRES on (nearly) singular systems." *SIAM J.
      Matrix Anal. Appl.* 18(1), 37-51.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
from calibrax.core import eager_scalar_float
from jax.flatten_util import ravel_pytree
from substrax.jacobians import materialize_linear_map
from substrax.math import pow2_divisor, promote_dtypes
from substrax.solver import (
    guard_nonfinite_tangents,
    guard_unconverged_tangents,
    is_successful,
    nan_when_false,
    Status,
)

from opifex.core.solver.lsmr import solve_unit_lsmr_stopping, validate_reorthogonalize
from opifex.linalg import orthogonalize_icgs2


TangentSolverFn = Callable[[Callable[[Any], Any], Any], Any]

# Shared default relative residual tolerance policy across both Krylov tangent solvers:
# 16 * u leaves a 4-bit margin above unit roundoff (~9.5e-7 in float32, where
# u = 2^-24 ~ 5.96e-8) so Krylov orthogonalization rounding does not cause false refusals,
# while 1e-12 caps float64 matvec budgets without chasing unit roundoff.
_KRYLOV_ROUND_FACTOR: float = 16.0
_KRYLOV_RTOL_FLOOR: float = 1e-12


def _default_krylov_rtol(unit_roundoff: float) -> float:
    """Return the shared default relative residual tolerance ``max(16 * u, 1e-12)``."""
    return max(_KRYLOV_ROUND_FACTOR * unit_roundoff, _KRYLOV_RTOL_FLOOR)


def default_krylov_rtol(dtype: jnp.dtype) -> float:
    """Return the shared default Krylov relative tolerance for ``dtype``."""
    return _default_krylov_rtol(_real_unit_roundoff(dtype))


def _is_unary_when_args_omitted(fn: Callable[..., Any]) -> bool:
    """Return ``True`` when ``fn`` should be called as ``fn(params)`` if ``args is None``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params_list = list(sig.parameters.values())
    pos_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    positional = [param for param in params_list if param.kind in pos_kinds]
    if len(positional) == 1:
        return True
    if not positional:
        return any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params_list)
    required_count = sum(param.default is inspect.Parameter.empty for param in positional)
    return required_count == 1 and positional[1].default is not None


def call_unary_or_binary(
    fn: Callable[..., Any],
    params: Any,
    args: Any,
) -> Any:
    """Invoke ``fn(params)`` when ``args is None`` and ``fn`` is unary, else ``fn(params, args)``.

    Args:
        fn: Callable accepting ``(params,)`` or ``(params, args)``.
        params: Primary parameter pytree.
        args: Optional auxiliary argument pytree.

    Returns:
        Raw output of ``fn``.
    """
    if args is None and _is_unary_when_args_omitted(fn):
        return fn(params)
    return fn(params, args)


def solve_custom_root_with_aux(
    optimality_fn: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    forward_solve_fn: Callable[[jax.Array], tuple[jax.Array, ...]],
    tangent_solver: TangentSolverFn,
) -> tuple[jax.Array, ...]:
    """Differentiate ``forward_solve_fn`` implicitly via ``custom_root`` with status guard.

    Wraps ``forward_solve_fn(init_vec) -> (sol_vec, status_i32, steps_i32, *extra_aux)``
    inside :func:`jax.lax.custom_root` (transporting ``status``, ``steps``, and any
    floating diagnostic leaves ``extra_aux`` so ``custom_root`` accepts them across JAX
    versions) and guards tangents with :func:`is_successful` so unconverged solves poison
    forward/reverse derivatives to ``NaN`` while preserving the primal iterate.

    Args:
        optimality_fn: Stationarity or residual map ``x -> F(x)`` vanishing at ``sol_vec``.
        init_vec: Flattened initial iterate ``x_0`` of floating/complex dtype.
        forward_solve_fn: Primal solver returning
            ``(sol_vec, status_i32, steps_i32, *extra_aux)``.
        tangent_solver: Linear solver ``(lin_op, rhs) -> v`` for implicit differentiation.

    Returns:
        Tuple ``(guarded_sol_vec, status_i32, steps_i32, *extra_aux)``.
    """
    # Floor auxiliary packing precision to float32 so low-precision solves (float16/bfloat16)
    # do not truncate integer step counts above 256 while preserving float64 when active.
    real_dtype = jnp.finfo(init_vec.dtype).dtype
    aux_dtype = real_dtype if real_dtype.itemsize >= 4 else jnp.dtype(jnp.float32)

    def _root_solver(
        _: Callable[[jax.Array], jax.Array],
        x0: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, tuple[jax.Array, ...]]]:
        """Run ``forward_solve_fn`` and pack status/step/auxiliary leaves as ``aux_dtype``."""
        sol_vec, st_i32, n_i32, *extra_aux = forward_solve_fn(x0)
        extra_typed = tuple(jnp.asarray(leaf, dtype=aux_dtype) for leaf in extra_aux)
        return sol_vec, (st_i32.astype(aux_dtype), n_i32.astype(aux_dtype), extra_typed)

    root_out: Any = jax.lax.custom_root(
        optimality_fn,
        init_vec,
        _root_solver,
        tangent_solver,
        has_aux=True,
    )
    sol_vec, (status_f, steps_f, extra_out) = root_out
    status = status_f.astype(jnp.int32)
    steps = steps_f.astype(jnp.int32)
    guarded = guard_unconverged_tangents(sol_vec, is_successful(status))
    extra_tuple: tuple[jax.Array, ...] = tuple(extra_out)
    out_items: list[jax.Array] = [guarded, status, steps, *extra_tuple]
    return tuple(out_items)


def loop_status(*, has_nonfinite: jax.Array, converged: jax.Array) -> jax.Array:
    """Map loop termination predicates to a scalar ``int32`` :class:`Status` array.

    Args:
        has_nonfinite: Boolean array indicating whether any non-finite value appeared.
        converged: Boolean array indicating whether the convergence criterion was met.

    Returns:
        Scalar ``int32`` status code (``NONFINITE``, ``SUCCESS``, or ``MAX_ITERS``).
    """
    return jnp.where(
        has_nonfinite,
        jnp.asarray(int(Status.NONFINITE), dtype=jnp.int32),
        jnp.where(
            converged,
            jnp.asarray(int(Status.SUCCESS), dtype=jnp.int32),
            jnp.asarray(int(Status.MAX_ITERS), dtype=jnp.int32),
        ),
    )


def _is_inexact_leaf(leaf: Any) -> bool:
    """Return ``True`` when ``leaf`` is a floating or complex scalar or array."""
    if isinstance(leaf, bool):
        return False
    if isinstance(leaf, float | complex):
        return True
    if isinstance(leaf, jax.Array | np.ndarray | np.number):
        return bool(jax.dtypes.issubdtype(leaf.dtype, jnp.inexact))
    return False


def infer_inexact_dtype(*pytrees: Any) -> jnp.dtype:
    """Resolve the common floating/complex dtype across ``pytrees``, floored at ``float32``.

    Preserves JAX weak-type promotion for Python ``float``/``complex`` scalars and
    weakly typed arrays so ``float32`` inputs stay ``float32`` when ``jax_enable_x64``
    is active.

    Args:
        *pytrees: Arbitrary pytrees whose inexact leaves determine the working dtype.

    Returns:
        Promoted floating/complex ``jnp.dtype`` (at least ``float32`` / ``complex64``).
    """
    inexact_leaves = [leaf for leaf in jax.tree.leaves(pytrees) if _is_inexact_leaf(leaf)]
    if not inexact_leaves:
        return jnp.dtype(jnp.float32)
    res_dtype = jnp.dtype(promote_dtypes(*inexact_leaves))
    if jnp.issubdtype(res_dtype, jnp.complexfloating):
        return res_dtype
    return res_dtype if res_dtype.itemsize >= 4 else jnp.dtype(jnp.float32)


def cast_inexact_pytree(pytree: Any, dtype: jnp.dtype) -> Any:
    """Cast all inexact leaves of ``pytree`` to ``dtype``, leaving other leaves unchanged.

    Args:
        pytree: Arbitrary pytree of parameters or state arrays.
        dtype: Target floating or complex ``jnp.dtype``.

    Returns:
        Pytree with identical structure whose inexact leaves are ``jax.Array`` of ``dtype``.
    """
    return jax.tree.map(
        lambda leaf: jnp.asarray(leaf, dtype=dtype) if _is_inexact_leaf(leaf) else leaf,
        pytree,
    )


def _real_unit_roundoff(dtype: jnp.dtype) -> float:
    """Return unit roundoff ``u = 0.5 * eps`` of the real part of ``dtype``."""
    real_dtype = jnp.finfo(dtype).dtype
    return 0.5 * float(jnp.finfo(real_dtype).eps)


def _lu_backward_error_ceiling(size: int, unit_roundoff: float) -> float:
    r"""Solver acceptance contract on the Rigal-Gaches (1967) normwise backward error.

    Defines the maximum normwise backward error

    .. math::

        \eta(\hat{x}) = \frac{\|A\hat{x} - b\|_2}
        {(\|A\|_F / \sqrt{n})\,\|\hat{x}\|_2 + \|b\|_2}

    accepted by :func:`dense_tangent_solve` before declaring the linear solve inaccurate and
    returning ``NaN``. Note that Higham's worst-case partial-pivoting LU bound (2002, Ch. 9,
    §9.3) gives :math:`|\Delta A| \le \gamma_{3n}|L||U|`, which scales as
    :math:`\rho_n n^{5/2} \gamma_{3n}` in this denominator and exceeds ``1`` at moderate
    :math:`n`; the tighter :math:`\min(\max(64\,u, 8\sqrt{n}\,\gamma_{3n}), 0.1)` threshold
    here is an explicit solver acceptance contract rather than a worst-case rounding bound.
    """
    denom = max(1.0 - 3.0 * size * unit_roundoff, 0.5)
    gamma_3n = (3.0 * size * unit_roundoff) / denom
    return min(max(64.0 * unit_roundoff, 8.0 * math.sqrt(size) * gamma_3n), 0.1)


def _normalize_rhs_lane(
    b_vec: jax.Array,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Normalize active RHS vectors to unit 2-norm without underflow and isolate invalid lanes."""
    has_nonfinite = ~jnp.all(jnp.isfinite(b_vec))
    clean_b = jnp.where(has_nonfinite, jnp.zeros_like(b_vec), b_vec)
    max_abs = jnp.max(jnp.abs(clean_b))
    scale = pow2_divisor(max_abs)
    scaled_b = clean_b / scale.astype(dtype)
    scaled_norm = jnp.linalg.norm(scaled_b)
    b_norm = scale * scaled_norm
    active = (~has_nonfinite) & (max_abs > 0.0) & (scaled_norm > 0.0)
    safe_scaled_norm = jnp.where(active, scaled_norm, jnp.ones_like(scaled_norm))
    safe_b_norm = jnp.where(active, b_norm, jnp.ones_like(b_norm))
    unit_e0 = jnp.zeros_like(b_vec).at[0].set(jnp.asarray(1.0, dtype=dtype))
    unit_b = jnp.where(active, scaled_b / safe_scaled_norm.astype(dtype), unit_e0)
    return unit_b, b_norm, safe_b_norm, active, has_nonfinite


def _finalize_rhs_lane(
    b_vec: jax.Array,
    unit_sol: jax.Array,
    is_valid: jax.Array,
    b_norm: jax.Array,
    safe_b_norm: jax.Array,
    active: jax.Array,
    has_nonfinite: jax.Array,
) -> jax.Array:
    """Rescale ``unit_sol`` on active lanes, zero zero-RHS lanes, and ``NaN``-mask failures."""
    dtype = b_vec.dtype
    finite_sol = jnp.where(jnp.isfinite(unit_sol), unit_sol, jnp.zeros_like(unit_sol))
    scaled_sol = jnp.where(
        b_norm > 0.0,
        finite_sol * safe_b_norm.astype(dtype),
        jnp.zeros_like(b_vec),
    )
    invalid = has_nonfinite | (active & (~is_valid))
    return nan_when_false(~invalid, scaled_sol)


def _wrap_iterative_tangent_solve(
    lin_op: Callable[[Any], Any],
    rhs: Any,
    solve_unit_fn: Callable[
        [Callable[[jax.Array], jax.Array], jax.Array],
        tuple[jax.Array, jax.Array],
    ],
    *,
    transpose_solve_unit_fn: (
        Callable[
            [Callable[[jax.Array], jax.Array], jax.Array],
            tuple[jax.Array, jax.Array],
        ]
        | None
    ) = None,
) -> Any:
    """Wrap a matrix-free iterative unit-RHS solver inside ``jax.lax.custom_linear_solve``."""
    rhs_flat, unravel = ravel_pytree(rhs)
    if rhs_flat.size == 0:
        return jax.tree.map(jnp.zeros_like, rhs)
    dtype = rhs_flat.dtype

    def lin_op_flat(v_vec: jax.Array) -> jax.Array:
        """Apply ``lin_op`` to an unravelled vector and flatten the result."""
        out_vec, _ = ravel_pytree(lin_op(unravel(v_vec)))
        return out_vec.astype(dtype)

    def _make_lane_solver(
        unit_solver: Callable[
            [Callable[[jax.Array], jax.Array], jax.Array],
            tuple[jax.Array, jax.Array],
        ],
    ) -> Callable[[Callable[[jax.Array], jax.Array], jax.Array], jax.Array]:
        def _solve_one(
            mv: Callable[[jax.Array], jax.Array],
            b_vec: jax.Array,
        ) -> jax.Array:
            """Normalize active RHS lanes, dispatch ``unit_solver``, and poison failed lanes."""
            unit_b, b_norm, safe_b_norm, active, has_nonfinite = _normalize_rhs_lane(b_vec, dtype)

            def safe_mv(vec: jax.Array) -> jax.Array:
                """Substitute the identity operator on inactive zero/non-finite RHS lanes."""
                return jnp.where(active, mv(vec), vec)

            unit_sol, is_valid = unit_solver(safe_mv, unit_b)
            return _finalize_rhs_lane(
                b_vec, unit_sol, is_valid, b_norm, safe_b_norm, active, has_nonfinite
            )

        return _solve_one

    fwd_solver = _make_lane_solver(solve_unit_fn)
    rev_solver = (
        fwd_solver
        if transpose_solve_unit_fn is None
        else _make_lane_solver(transpose_solve_unit_fn)
    )
    with jax.default_matmul_precision("highest"):
        sol_flat = jax.lax.custom_linear_solve(
            lin_op_flat,
            rhs_flat,
            solve=fwd_solver,
            transpose_solve=rev_solver,
        )
    # Poison tangents/cotangents at refused primal solves so jacfwd/jacrev/jvp/vjp cannot
    # return finite coordinate derivatives along directions orthogonal to ker(A) when the
    # primal solve at (A, b) itself failed and returned NaN, while keeping the primal trace
    # strictly linear for jax.lax.custom_root transposition.
    sol_flat = guard_nonfinite_tangents(sol_flat)
    return unravel(sol_flat)


def dense_tangent_solve(
    lin_op: Callable[[Any], Any],
    rhs: Any,
    *,
    batch_size: int | None = None,
) -> Any:
    r"""Solve ``lin_op(v) = rhs`` by dense Jacobian materialization and partial-pivoting LU.

    Materializes ``dense_op`` and computes its LU factorization and :math:`O(n^2)`
    alternating triangular-solve condition estimate from ``lin_op`` alone before
    inspecting ``rhs``, so batching over multiple right-hand sides (:func:`jax.vmap` or
    :func:`jax.jacrev`) factors an unbatched :math:`n \times n` operator once and reuses
    ``(lu, piv)`` across all lanes. Enforces the conditioning policy
    :math:`\hat{\kappa}(A) < (\sqrt{n}\,u)^{-1}` and the normwise backward-error contract
    :func:`_lu_backward_error_ceiling`, returning ``NaN`` on every singular or
    ill-conditioned operator; an accepted solve is normwise backward-stable with forward
    error :math:`O(\kappa(A)\,u)` (Higham 2002, Ch. 7).

    The operator is materialized one column per basis vector. When ``lin_op`` is a
    Hessian-vector product of a loss over a model, every column carries the model's inner
    values; ``batch_size`` builds that many columns at a time, each chunk rematerialized
    (:func:`substrax.jacobians.materialize_linear_map`), so the build holds one chunk's.
    Bind it for an adjoint with ``functools.partial(dense_tangent_solve, batch_size=...)``.

    Args:
        lin_op: Linear operator ``v -> A(v)`` on pytrees matching ``rhs``.
        rhs: Right-hand-side pytree ``b``.
        batch_size: ``None`` builds every column at once; an int builds that many at a time.

    Returns:
        Solution pytree ``v`` matching ``rhs`` (``NaN`` if ``lin_op`` fails the
        conditioning or backward-error contract).
    """
    rhs_flat, unravel = ravel_pytree(rhs)
    if rhs_flat.size == 0:
        return jax.tree.map(jnp.zeros_like, rhs)
    size = rhs_flat.shape[0]
    dtype = rhs_flat.dtype
    u_round = _real_unit_roundoff(dtype)
    bwd_ceil = _lu_backward_error_ceiling(size, u_round)
    cond_ceil = 1.0 / (math.sqrt(size) * u_round)
    adj_trans = 2 if jnp.issubdtype(dtype, jnp.complexfloating) else 1

    def lin_op_flat(v_vec: jax.Array) -> jax.Array:
        """Apply ``lin_op`` to an unravelled vector and flatten the result."""
        out_vec, _ = ravel_pytree(lin_op(unravel(v_vec)))
        return out_vec.astype(dtype)

    def _solve_lu_one(
        mv: Callable[[jax.Array], jax.Array],
        b_vec: jax.Array,
    ) -> jax.Array:
        """Factor ``mv`` independent of ``b_vec``, then solve and validate active lanes."""
        dense_op = materialize_linear_map(mv, size, dtype, batch_size=batch_size)
        lu, piv = jsp_linalg.lu_factor(dense_op)

        probe = jnp.linspace(1.0, 2.0, size, dtype=dtype)
        probe = probe / jnp.linalg.norm(probe).astype(dtype)
        for _ in range(2):
            w_vec = jsp_linalg.lu_solve((lu, piv), probe, trans=adj_trans)
            w_norm = jnp.linalg.norm(w_vec)
            probe_mid = jnp.where(w_norm > 0.0, w_vec / w_norm.astype(dtype), probe)
            q_vec = jsp_linalg.lu_solve((lu, piv), probe_mid, trans=0)
            q_norm = jnp.linalg.norm(q_vec)
            probe = jnp.where(q_norm > 0.0, q_vec / q_norm.astype(dtype), probe_mid)
        inv_sigma_min = jnp.linalg.norm(jsp_linalg.lu_solve((lu, piv), probe, trans=adj_trans))

        frob_norm = jnp.linalg.norm(dense_op)
        op_norm_lower = frob_norm / math.sqrt(size)
        cond_est = frob_norm * inv_sigma_min
        diag_u = jnp.abs(jnp.diag(lu))
        op_valid = (
            jnp.all(jnp.isfinite(dense_op))
            & jnp.all(jnp.isfinite(lu))
            & (jnp.min(diag_u) > 0.0)
            & jnp.isfinite(cond_est)
            & (cond_est < cond_ceil)
        )

        unit_b, b_norm, safe_b_norm, active, has_nonfinite = _normalize_rhs_lane(b_vec, dtype)
        unit_sol = jsp_linalg.lu_solve((lu, piv), unit_b)
        finite_sol = jnp.where(jnp.isfinite(unit_sol), unit_sol, jnp.zeros_like(unit_sol))
        res_norm = jnp.linalg.norm(
            jnp.matmul(dense_op, finite_sol, precision=jax.lax.Precision.HIGHEST) - unit_b
        )
        bwd_err = res_norm / (op_norm_lower * jnp.linalg.norm(finite_sol) + 1.0)
        lane_valid = (
            op_valid
            & jnp.all(jnp.isfinite(unit_sol))
            & jnp.isfinite(bwd_err)
            & (bwd_err <= bwd_ceil)
        )
        return _finalize_rhs_lane(
            b_vec, unit_sol, lane_valid, b_norm, safe_b_norm, active, has_nonfinite
        )

    with jax.default_matmul_precision("highest"):
        sol_flat = jax.lax.custom_linear_solve(
            lin_op_flat,
            rhs_flat,
            solve=_solve_lu_one,
            transpose_solve=_solve_lu_one,
        )
    sol_flat = guard_nonfinite_tangents(sol_flat)
    return unravel(sol_flat)


def lsmr_tangent_solve(
    lin_op: Callable[[Any], Any],
    rhs: Any,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    max_steps: int | None = None,
    conlim: float | None = None,
    reorthogonalize: int = 0,
) -> Any:
    r"""Matrix-free Krylov tangent solve via Fong & Saunders (2011, §3.5-3.6, §7.3) LSMR.

    Applies Golub-Kahan bidiagonalization through ``lin_op`` and
    :func:`jax.linear_transpose` without forming :math:`A^\top A`, evaluating the
    Paige & Saunders (1982, §6) / SciPy ``istop`` stopping rules with defaults
    ``btol = rtol = max(16 * u, 1e-12)``, ``atol = u``, ``max_steps = 10 * dim`` (matching
    the ``10 * dim`` default total Krylov matvec budget of :func:`gmres_tangent_solve`, as no
    fixed multiple guarantees short-recurrence convergence under finite-precision loss of
    orthogonality; Fong & Saunders 2011, §7.3), and ``conlim = 1 / (sqrt(dim) * u)``.
    Accepts only compatible-system status codes ``istop in {1, 4}`` satisfying
    :math:`\|A\|_k\,\|\hat{x}\|_2 / \|b\|_2 \le \text{conlim}`, returning ``NaN`` on
    least-squares / incompatible solves (``istop in {2, 5}``), ill-conditioned operators
    (``istop in {3, 6}``), or exhausted budgets (``istop == 7``).

    Role and precision considerations:
        Because :func:`jax.lax.custom_linear_solve` requires a square endomorphism, use
        :func:`opifex.core.solver.lsmr` or
        :func:`opifex.core.solver.lsmr.solve_unit_lsmr_stopping` directly for rectangular
        least-squares problems. On square tangent systems,
        :func:`lsmr_tangent_solve` is the matrix-free solver to choose when inconsistent
        singular systems must be refused via normal-equation criterion S2 or when
        minimum-norm tangents in :math:`\mathcal{K}_k(A^\top A, A^\top b) \subset
        \mathcal{R}(A^\top)` are needed on consistent singular systems; for general
        nonsingular square systems where S1 + S3 suffices, prefer :func:`dense_tangent_solve`
        at small ``dim`` or :func:`gmres_tangent_solve` at large ``dim`` (since LSMR faces
        :math:`\kappa_2(A)^2`). With the default ``reorthogonalize=0``, short-recurrence loss
        of orthogonality causes ``float32`` solves at ``dim = 200`` and
        :math:`\kappa_2(A) \ge 10^3` to exhaust ``10 * dim`` steps and return ``NaN``; pass
        ``reorthogonalize=dim`` for full two-pass Gram-Schmidt reorthogonalization of ``V``
        when :math:`O(\text{dim}^2)` memory allows.

    Since :math:`\hat{x} - x = A^{-1}(A\hat{x} - b)` and
    :math:`\|b\|_2 \le \|A\|_2\,\|x\|_2`, an accepted nonsingular solve satisfies
    :math:`\|\hat{x} - x\|_2 / \|x\|_2 \le \kappa_2(A)\,\|A\hat{x} - b\|_2 / \|b\|_2`
    (Higham 2002, Ch. 7).

    Args:
        lin_op: Matrix-free linear operator ``v -> A(v)`` on pytrees matching ``rhs``.
        rhs: Right-hand-side pytree ``b``.
        rtol: Optional relative right-hand-side tolerance ``btol`` in S1
            (default ``max(16 * u, 1e-12)``).
        atol: Optional relative operator perturbation tolerance in S1 and S2
            (default unit roundoff ``u``; pass ``0.0`` for pure relative residual).
        max_steps: Optional Krylov step limit (default ``10 * dim``).
        conlim: Optional bidiagonal condition ceiling (default ``1 / (sqrt(dim) * u)``).
        reorthogonalize: Static sliding-window size for two-pass classical Gram-Schmidt
            reorthogonalization of right Golub-Kahan vectors ``V`` (Fong & Saunders 2011,
            §7.3). ``0`` (default) uses no reorthogonalization; ``reorthogonalize >= dim``
            performs full reorthogonalization of ``V`` (recommended in ``float32`` when
            memory allows).

    Returns:
        Solution pytree ``v`` matching ``rhs`` (``NaN`` if refused).

    Raises:
        ValueError: When ``rtol <= 0``, ``atol < 0``, ``max_steps < 1``, ``conlim <= 0``, or
            ``reorthogonalize`` is negative or a ``bool``.
    """
    if rtol is not None and rtol <= 0.0:
        raise ValueError("rtol must be positive.")
    if atol is not None and atol < 0.0:
        raise ValueError("atol must be non-negative.")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be at least 1.")
    if conlim is not None and conlim <= 0.0:
        raise ValueError("conlim must be positive.")
    validate_reorthogonalize(reorthogonalize)

    def _solve_unit_lsmr(
        safe_mv: Callable[[jax.Array], jax.Array],
        unit_b: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Solve a unit-norm RHS lane with LSMR and verify criteria S1 and S3."""
        size = unit_b.shape[0]
        u_round = _real_unit_roundoff(unit_b.dtype)
        eff_rtol = _default_krylov_rtol(u_round) if rtol is None else rtol
        eff_atol = u_round if atol is None else atol
        eff_steps = 10 * size if max_steps is None else max_steps
        eff_conlim = (1.0 / (math.sqrt(size) * u_round)) if conlim is None else conlim

        vjp_fn = jax.linear_transpose(safe_mv, unit_b)
        unit_sol, istop, norm_a, cond_a = solve_unit_lsmr_stopping(
            safe_mv,
            lambda u_vec: jnp.conj(vjp_fn(jnp.conj(u_vec))[0]),
            unit_b,
            btol=eff_rtol,
            atol=eff_atol,
            max_steps=eff_steps,
            conlim=eff_conlim,
            reorthogonalize=reorthogonalize,
        )
        finite_sol = jnp.where(jnp.isfinite(unit_sol), unit_sol, jnp.zeros_like(unit_sol))
        x_norm = jnp.linalg.norm(finite_sol).astype(norm_a.dtype)
        s3_ok = (cond_a < eff_conlim) & ((norm_a * x_norm) <= eff_conlim)
        valid = jnp.all(jnp.isfinite(unit_sol)) & ((istop == 1) | (istop == 4)) & s3_ok
        return unit_sol, valid

    return _wrap_iterative_tangent_solve(lin_op, rhs, _solve_unit_lsmr)


def _gmres_givens(
    h_diag: jax.Array,
    h_sub: jax.Array,
    dtype: jnp.dtype,
    real_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Complex/real Givens rotation annihilating non-negative real ``h_sub`` against ``h_diag``."""
    one_r = jnp.ones((), dtype=real_dtype)
    zero_r = jnp.zeros((), dtype=real_dtype)
    abs_diag = jnp.abs(h_diag).astype(real_dtype)
    radius = jnp.hypot(abs_diag, h_sub)
    is_zero = radius == 0.0
    safe_rad = jnp.where(is_zero, one_r, radius)
    safe_abs = jnp.where(abs_diag > 0.0, abs_diag, one_r)
    phase = jnp.where(
        abs_diag > 0.0,
        h_diag / safe_abs.astype(dtype),
        jnp.ones((), dtype=dtype),
    )
    cosine = jnp.where(
        is_zero,
        jnp.ones((), dtype=dtype),
        phase * (abs_diag / safe_rad).astype(dtype),
    )
    sine = jnp.where(is_zero, zero_r, h_sub / safe_rad)
    return cosine, sine, radius


def _gmres_two_pass_icgs(
    v_mat: jax.Array,
    w_vec: jax.Array,
    k: jax.Array,
    eff_restart: int,
    one_r: jax.Array,
    dtype: jnp.dtype,
    real_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Orthogonalize ``w_vec`` against ``v_mat[:k + 1]`` by two-pass ICGS."""
    basis_mask = jnp.arange(eff_restart + 1) <= k
    coeffs, w_orth = orthogonalize_icgs2(v_mat, w_vec, basis_mask)
    h_sub = jnp.linalg.norm(w_orth).astype(real_dtype)
    safe_sub = jnp.where(h_sub > 0.0, h_sub, one_r)
    v_next = jnp.where(h_sub > 0.0, w_orth / safe_sub.astype(dtype), jnp.zeros_like(w_orth))
    return coeffs, h_sub, v_next


@dataclass(frozen=True, slots=True)
class _GmresConfig:
    """Validated GMRES hyperparameters passed into cycle and unit-solve helpers."""

    restart: int
    max_cycles: int | None
    stagnation_iters: int
    rtol: float | jax.Array | None
    atol: float | None
    conlim: float | None
    operator_norm_floor: float | jax.Array | None = None


def _gmres_arnoldi_cycle(
    safe_mv: Callable[[jax.Array], jax.Array],
    unit_b: jax.Array,
    x_curr: jax.Array,
    norms_prev: tuple[jax.Array, jax.Array],
    *,
    cycle_tol: tuple[int, jax.Array, float],
    precond_mv: Callable[[jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run one right-preconditioned two-pass ICGS Arnoldi + Givens-QR defect-correction cycle."""
    eff_restart, eff_rtol, eff_conlim = cycle_tol
    hf_sq_prev, a_norm_prev = norms_prev
    size = unit_b.shape[0]
    dtype = unit_b.dtype
    real_dtype = jnp.finfo(dtype).dtype
    one_r = jnp.ones((), dtype=real_dtype)
    zero_r = jnp.zeros((), dtype=real_dtype)
    apply_precond = (lambda vec: vec) if precond_mv is None else precond_mv

    r_vec = unit_b - safe_mv(x_curr)
    beta = jnp.linalg.norm(r_vec).astype(real_dtype)
    v0 = jnp.where(
        beta > 0.0, r_vec / jnp.where(beta > 0.0, beta, one_r).astype(dtype), jnp.zeros_like(unit_b)
    )
    init_state = (
        jnp.zeros((eff_restart + 1, size), dtype=dtype).at[0].set(v0),
        jnp.zeros((eff_restart, eff_restart), dtype=dtype),
        jnp.zeros((eff_restart,), dtype=dtype),
        jnp.zeros((eff_restart,), dtype=real_dtype),
        jnp.zeros((eff_restart + 1,), dtype=dtype).at[0].set(beta.astype(dtype)),
        beta <= eff_rtol,
        jnp.bool_(False),
        hf_sq_prev,
        a_norm_prev,
    )

    def arnoldi_step(k: jax.Array, state: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        """Advance one two-pass ICGS Arnoldi and Givens-QR step unless converged or broken down."""
        v_mat, r_mat, cs_vec, sn_vec, g_vec, solved, breakdown, hfsq, a_norm = state
        active_k = (~solved) & (~breakdown)
        z_k = apply_precond(v_mat[k])
        w_raw = safe_mv(z_k)
        w_in = jnp.where(active_k, w_raw, jnp.zeros_like(unit_b))
        h_col, h_sub, v_next = _gmres_two_pass_icgs(
            v_mat, w_in, k, eff_restart, one_r, dtype, real_dtype
        )

        col_sq = jnp.sum(jnp.abs(h_col[:eff_restart]) ** 2).astype(real_dtype) + h_sub * h_sub
        hfsq_cand = jnp.where(active_k, hfsq + col_sq, hfsq)
        h_frob = jnp.sqrt(jnp.maximum(hfsq_cand, hf_sq_prev))
        if precond_mv is None:
            a_norm_cand = h_frob
        else:
            z_norm = jnp.linalg.norm(z_k).astype(real_dtype)
            w_norm = jnp.linalg.norm(w_raw).astype(real_dtype)
            pos_z = active_k & (z_norm > zero_r)
            a_norm_cand = jnp.maximum(
                a_norm, jnp.where(pos_z, w_norm / jnp.where(pos_z, z_norm, one_r), zero_r)
            )

        def apply_prev_rot(j: jax.Array, h_vec: jax.Array) -> jax.Array:
            """Apply previous Givens rotations ``0..k-1`` to the active Hessenberg column."""
            sn_j = sn_vec[j].astype(dtype)
            nhj = jnp.conj(cs_vec[j]) * h_vec[j] + sn_j * h_vec[j + 1]
            nhj1 = -sn_j * h_vec[j] + cs_vec[j] * h_vec[j + 1]
            return jnp.where((j < k) & active_k, h_vec.at[j].set(nhj).at[j + 1].set(nhj1), h_vec)

        h_rot = jax.lax.fori_loop(
            0, eff_restart, apply_prev_rot, h_col.at[k + 1].set(h_sub.astype(dtype))
        )
        ck, sk, rad = _gmres_givens(h_rot[k], h_sub, dtype, real_dtype)
        step_bd = active_k & (rad <= h_frob / eff_conlim)
        commit = active_k & (~step_bd)

        gk1_new = -sk.astype(dtype) * g_vec[k]
        r_col = jnp.where(
            jnp.arange(eff_restart) <= k,
            h_rot[:eff_restart].at[k].set(rad.astype(dtype)),
            jnp.zeros((eff_restart,), dtype=dtype),
        )
        idle_col = jnp.zeros((eff_restart,), dtype=dtype).at[k].set(one_r.astype(dtype))
        g_out = jnp.where(
            commit,
            g_vec.at[k].set(jnp.conj(ck) * g_vec[k]).at[k + 1].set(gk1_new),
            g_vec.at[k].set(jnp.zeros((), dtype=dtype)),
        )
        return (
            jnp.where(commit, v_mat.at[k + 1].set(v_next), v_mat),
            r_mat.at[:, k].set(jnp.where(commit, r_col, idle_col)),
            jnp.where(commit, cs_vec.at[k].set(ck), cs_vec),
            jnp.where(commit, sn_vec.at[k].set(sk), sn_vec),
            g_out,
            solved | (commit & (jnp.abs(gk1_new).astype(real_dtype) <= eff_rtol)),
            breakdown | step_bd,
            jnp.where(commit, hfsq_cand, hfsq),
            jnp.where(commit, a_norm_cand, a_norm),
        )

    v_fin, r_fin, _, _, g_fin, _, bd_fin, hfsq_fin, a_norm_fin = jax.lax.fori_loop(
        0, eff_restart, arnoldi_step, init_state
    )
    y_coords = jsp_linalg.solve_triangular(r_fin, g_fin[:eff_restart], lower=False)
    delta_z = jnp.einsum(
        "k,kc->c", y_coords, v_fin[:eff_restart], precision=jax.lax.Precision.HIGHEST
    )
    hfsq_out = jnp.maximum(hfsq_fin, hf_sq_prev)
    a_norm_out = jnp.sqrt(hfsq_out) if precond_mv is None else jnp.maximum(a_norm_fin, a_norm_prev)
    return x_curr + apply_precond(delta_z), bd_fin, hfsq_out, a_norm_out


def _make_unit_gmres_solver(
    cfg: _GmresConfig,
    precond_flat: Callable[[jax.Array], jax.Array] | None,
) -> Callable[[Callable[[jax.Array], jax.Array], jax.Array], tuple[jax.Array, jax.Array]]:
    """Build a unit-norm restarted GMRES solver bound to ``cfg`` and ``precond_flat``."""

    def _solve_unit_gmres(
        safe_mv: Callable[[jax.Array], jax.Array],
        unit_b: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Solve a unit-norm RHS lane by restarted GMRES and verify criteria S1 and S3."""
        size = unit_b.shape[0]
        dtype = unit_b.dtype
        real_dtype = jnp.finfo(dtype).dtype
        u_round = _real_unit_roundoff(dtype)
        eff_restart = min(cfg.restart, size)
        eff_cycles = (
            max(20, math.ceil(10 * size / eff_restart))
            if cfg.max_cycles is None
            else cfg.max_cycles
        )
        eff_rtol = (
            jnp.asarray(_default_krylov_rtol(u_round), dtype=real_dtype)
            if cfg.rtol is None
            else jnp.asarray(cfg.rtol, dtype=real_dtype)
        )
        eff_atol = u_round if cfg.atol is None else cfg.atol
        eff_conlim = (1.0 / (math.sqrt(size) * u_round)) if cfg.conlim is None else cfg.conlim
        zero_r = jnp.zeros((), dtype=real_dtype)
        cycle_tol = (eff_restart, eff_rtol, eff_conlim)

        def cond_fn(carry: tuple[jax.Array, ...]) -> jax.Array:
            """Continue restart cycles while within budget, unstagnated, unbroken, above S1."""
            _y, r_norm, x_norm, _hfsq, a_norm, _r_min, step, stag, bd = carry
            s1_tol = eff_rtol + eff_atol * a_norm * x_norm
            return (step < eff_cycles) & (stag < cfg.stagnation_iters) & (~bd) & (r_norm > s1_tol)

        def body_fn(carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            """Run one GMRES Arnoldi cycle and update the residual and stagnation counters."""
            y_curr, _r_curr, _x_curr, hfsq_prev, a_norm_prev, r_min, step, stag, _bd = carry
            y_next, bd_cyc, hfsq_cyc, a_norm_cyc = _gmres_arnoldi_cycle(
                safe_mv,
                unit_b,
                y_curr,
                (zero_r, a_norm_prev),
                cycle_tol=cycle_tol,
                precond_mv=precond_flat,
            )
            r_next = jnp.linalg.norm(safe_mv(y_next) - unit_b).astype(real_dtype)
            x_next = jnp.linalg.norm(y_next).astype(real_dtype)
            improved = r_next < r_min * (1.0 - 10.0 * u_round)
            return (
                y_next,
                r_next,
                x_next,
                jnp.maximum(hfsq_prev, hfsq_cyc),
                jnp.maximum(a_norm_prev, a_norm_cyc),
                jnp.minimum(r_next, r_min),
                step + jnp.int32(1),
                jnp.where(improved, jnp.int32(0), stag + jnp.int32(1)),
                bd_cyc,
            )

        init_a_norm = (
            zero_r
            if cfg.operator_norm_floor is None
            else jnp.maximum(zero_r, jnp.asarray(cfg.operator_norm_floor, dtype=real_dtype))
        )
        init_carry = (
            jnp.zeros_like(unit_b),
            jnp.ones((), dtype=real_dtype),
            zero_r,
            zero_r,
            init_a_norm,
            jnp.asarray(jnp.finfo(real_dtype).max, dtype=real_dtype),
            jnp.int32(0),
            jnp.int32(0),
            jnp.bool_(False),
        )
        unit_sol, _, _, _hfsq_fin, a_norm_fin, _, _, _, bd_fin = jax.lax.while_loop(
            cond_fn, body_fn, init_carry
        )
        finite_sol = jnp.where(jnp.isfinite(unit_sol), unit_sol, jnp.zeros_like(unit_sol))
        final_res = jnp.linalg.norm(safe_mv(finite_sol) - unit_b).astype(real_dtype)
        final_x_norm = jnp.linalg.norm(finite_sol).astype(real_dtype)
        s1_ok = final_res <= (eff_rtol + eff_atol * a_norm_fin * final_x_norm)
        s3_ok = (a_norm_fin * final_x_norm) <= eff_conlim
        valid = (
            (~bd_fin) & jnp.all(jnp.isfinite(unit_sol)) & jnp.isfinite(final_res) & s1_ok & s3_ok
        )
        return unit_sol, valid

    return _solve_unit_gmres


def _validate_gmres_config(
    *,
    restart: int,
    max_cycles: int | None,
    stagnation_iters: int,
    rtol: float | jax.Array | None,
    atol: float | None,
    conlim: float | None,
    operator_norm_floor: float | jax.Array | None,
) -> _GmresConfig:
    """Validate GMRES hyperparameters and return an immutable :class:`_GmresConfig`."""
    if restart < 1 or stagnation_iters < 1:
        raise ValueError("restart and stagnation_iters must be at least 1.")
    if max_cycles is not None and max_cycles < 1:
        raise ValueError("max_cycles must be at least 1.")
    if rtol is not None:
        rtol_val = eager_scalar_float(rtol)
        if rtol_val is not None and rtol_val <= 0.0:
            raise ValueError("rtol and conlim must be positive.")
    if conlim is not None and conlim <= 0.0:
        raise ValueError("rtol and conlim must be positive.")
    if atol is not None and atol < 0.0:
        raise ValueError("atol must be non-negative.")
    if operator_norm_floor is not None:
        floor_val = eager_scalar_float(operator_norm_floor)
        if floor_val is not None and floor_val < 0.0:
            raise ValueError("operator_norm_floor must be non-negative.")
    return _GmresConfig(
        restart=restart,
        max_cycles=max_cycles,
        stagnation_iters=stagnation_iters,
        rtol=rtol,
        atol=atol,
        conlim=conlim,
        operator_norm_floor=operator_norm_floor,
    )


def gmres_tangent_solve(  # noqa: PLR0913
    lin_op: Callable[[Any], Any],
    rhs: Any,
    *,
    restart: int = 32,
    max_cycles: int | None = None,
    stagnation_iters: int = 20,
    rtol: float | jax.Array | None = None,
    atol: float | None = None,
    conlim: float | None = None,
    right_preconditioner: Callable[[Any], Any] | None = None,
    operator_norm_floor: float | jax.Array | None = None,
) -> Any:
    r"""Matrix-free restarted GMRES tangent solve with S1 + S3 and breakdown verification.

    Runs two-pass iterated classical Gram-Schmidt (ICGS) Givens-QR restarted Arnoldi cycles
    (Saad & Schultz 1986) up to SciPy's default ``max(20, ceil(10 * dim / restart))`` cycle
    budget with stagnation and Hessenberg rank-deficiency / breakdown detection
    (:math:`|R_{k,k}| \le \|H\|_F / \text{conlim}`). Accepts the iterate iff no unhappy
    breakdown occurred and both the compatible-system backward-error criterion S1
    (:math:`\|A\hat{x} - b\|_2 \le \text{rtol}\,\|b\|_2 + \text{atol}\,\|A\|\,
    \|\hat{x}\|_2`, Higham 2002, Ch. 17, §17.5) and the Paige & Saunders (1982, §6.3)
    solution-growth ceiling S3
    (:math:`\|A\|\,\|\hat{x}\|_2 / \|b\|_2 \le \text{conlim}`) hold, returning ``NaN`` on
    inconsistent systems exceeding :math:`(\text{rtol} + \text{atol}\cdot\text{conlim})\|b\|_2`
    (about :math:`\|b\|_2 / \sqrt{\text{dim}}` at ``conlim``; use :func:`lsmr_tangent_solve`
    when smaller inconsistent residuals on singular operators must also be refused via S2),
    singular breakdowns, stagnated restarted cycles when ``restart < dim`` (pass
    ``restart=dim`` for full GMRES), or exhausted cycle budgets. Consistent singular systems
    whose Krylov space excludes :math:`\ker(A)` terminate via happy breakdown in
    :math:`\mathcal{K}(A, b)` (Brown & Walker 1997). Since
    :math:`\hat{x} - x = A^{-1}(A\hat{x} - b)` and :math:`\|b\|_2 \le \|A\|_2\,\|x\|_2`,
    an accepted nonsingular solve satisfies
    :math:`\|\hat{x} - x\|_2 / \|x\|_2 \le \kappa_2(A)\,\|A\hat{x} - b\|_2 / \|b\|_2`
    (Higham 2002, Ch. 7).

    Args:
        lin_op: Matrix-free linear operator ``v -> A(v)`` on pytrees matching ``rhs``.
        rhs: Right-hand-side pytree ``b``.
        restart: Krylov subspace dimension per Arnoldi cycle (clamped to ``dim``).
        max_cycles: Maximum restart cycles (default ``max(20, ceil(10 * dim / restart))``).
        stagnation_iters: Maximum consecutive non-decreasing cycles before early halt.
        rtol: Optional relative right-hand-side tolerance in S1
            (default ``max(16 * u, 1e-12)``).
        atol: Optional relative operator perturbation tolerance in S1
            (default unit roundoff ``u``; pass ``0.0`` for pure relative residual).
        conlim: Optional Paige-Saunders S3 / Hessenberg condition ceiling
            (default ``1 / (sqrt(dim) * u)``).
        right_preconditioner: Optional linear operator ``v -> M(v)`` approximating
            :math:`A^{-1}` on pytrees matching ``rhs``. Forward solves run right-preconditioned
            GMRES on :math:`A M` with defect-correction residual replacement
            :math:`r_k = b - A x_k`; reverse-mode transposition solves :math:`A^\top M^\top`
            using unconjugated :func:`jax.linear_transpose` (matching
            :func:`jax.lax.custom_linear_solve` on both real and complex operators).
        operator_norm_floor: Optional non-negative initial scale floor for the operator norm
            estimate ``a_norm = max(operator_norm_floor, observed_norm)`` used in S1/S3 (for
            example, a spectral norm bound such as ``max(|p|^2) + max(|k^2|)`` when a
            smoothing right preconditioner damps high-frequency modes of :math:`A`).

    Returns:
        Solution pytree ``v`` matching ``rhs`` (``NaN`` if refused). Validation errors
        (``restart < 1``, ``stagnation_iters < 1``, ``max_cycles < 1``, ``rtol <= 0``,
        ``atol < 0``, ``conlim <= 0``, or concrete ``operator_norm_floor < 0``) raise
        ``ValueError``.
    """
    cfg = _validate_gmres_config(
        restart=restart,
        max_cycles=max_cycles,
        stagnation_iters=stagnation_iters,
        rtol=rtol,
        atol=atol,
        conlim=conlim,
        operator_norm_floor=operator_norm_floor,
    )

    if right_preconditioner is None:
        return _wrap_iterative_tangent_solve(lin_op, rhs, _make_unit_gmres_solver(cfg, None))

    rhs_flat, unravel = ravel_pytree(rhs)
    dtype = rhs_flat.dtype
    probe_template = jax.ShapeDtypeStruct(rhs_flat.shape, dtype)

    def _precond_flat(v_vec: jax.Array) -> jax.Array:
        out_vec, _ = ravel_pytree(right_preconditioner(unravel(v_vec)))
        return out_vec.astype(dtype)

    def _precond_t_flat(z_vec: jax.Array) -> jax.Array:
        (out_vec,) = jax.linear_transpose(_precond_flat, probe_template)(z_vec)
        return out_vec.astype(dtype)

    return _wrap_iterative_tangent_solve(
        lin_op,
        rhs,
        _make_unit_gmres_solver(cfg, _precond_flat),
        transpose_solve_unit_fn=_make_unit_gmres_solver(cfg, _precond_t_flat),
    )


__all__ = [
    "TangentSolverFn",
    "call_unary_or_binary",
    "cast_inexact_pytree",
    "default_krylov_rtol",
    "dense_tangent_solve",
    "gmres_tangent_solve",
    "infer_inexact_dtype",
    "loop_status",
    "lsmr_tangent_solve",
    "solve_custom_root_with_aux",
]
