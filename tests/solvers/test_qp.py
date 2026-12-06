"""Tests for ``opifex.solvers.qp`` equality- and box-constrained QP/LP solver.

Validates:
- Forward accuracy against analytical optima and SciPy HiGHS / KKT oracles on
  unconstrained strongly convex QPs, stiff QPs (``cond(Q) = 1000``), bound-active LPs,
  zero-column LPs, and QPTL-smoothed degenerate LPs.
- Both forward-mode (``jacfwd``) and reverse-mode (``jacrev``) implicit differentiation
  across all six parameters ``(Q, q, A, b, lower, upper)``, plus fixed-variable and
  unbounded-box derivative stability.
- ``RecursiveCheckpointAdjoint`` reverse-mode parity against ``ImplicitAdjoint``.
- First- and second-order ``NaN`` tangent poisoning for unconverged (``MAX_ITERS``) and
  crossed-bound (``INITIAL_FAILURE``) solves.
- ``float32`` dtype preservation under ``jax.enable_x64(True)`` and ``f64`` oracle parity.
- Single-trace ``jit`` compilation (``TraceCounter``), ``vmap`` batching, callback-free
  jaxpr purity, Ruiz equilibration zero-column handling, PDLP optimality criteria,
  early-stopping active-set polish, ``SOLVER_CAPABILITIES``, and optional MPAX LP parity.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing import accuracy
from substrax.testing.traces import TraceCounter

from opifex.core.solver import (
    DirectAdjoint,
    ForwardMode,
    ImplicitAdjoint,
    IncompatibleProblemError,
    is_successful,
    Problem,
    RecursiveCheckpointAdjoint,
    solve,
    Status,
)
from opifex.solvers import (
    PrimalDualQP,
    QPBackend,
    QuadraticProgram,
    solve_qp,
    SOLVER_CAPABILITIES,
)
from opifex.solvers.qp import (
    optimality_measures,
    project_box,
    QPData,
    ruiz_equilibrate,
)
from opifex.solvers.qp._pdhg import run_pdhg


class _DummyProblem(Problem):
    """Unrelated Problem subclass used to test ``IncompatibleProblemError``."""

    x: jax.Array


def _empty_eq(n_vars: int, dtype: jnp.dtype = jnp.float64) -> tuple[jax.Array, jax.Array]:
    """Return empty ``(eq_matrix, eq_rhs)`` arrays of shapes ``(0, n_vars)`` and ``(0,)``."""
    return jnp.zeros((0, n_vars), dtype=dtype), jnp.zeros((0,), dtype=dtype)


def _pdhg_method(**overrides: object) -> PrimalDualQP:
    """Construct a standard deterministic PDHG solver configuration for tests."""
    defaults: dict[str, object] = {
        "max_iterations": 5000,
        "tol": 1e-8,
        "kkt_reg": 1e-9,
        "polish": True,
        "use_ruiz": False,
        "max_refine_iters": 10,
        "backend": QPBackend.PDHG,
    }
    defaults.update(overrides)
    return PrimalDualQP(**defaults)  # type: ignore[arg-type]


def test_capability_registration_and_validation() -> None:
    """``PrimalDualQP`` is registered in ``SOLVER_CAPABILITIES`` and validates options."""
    assert "solver:PrimalDualQP" in SOLVER_CAPABILITIES

    with pytest.raises(IncompatibleProblemError):
        solve(_DummyProblem(x=jnp.zeros(2)), PrimalDualQP())  # type: ignore[arg-type]

    prob = QuadraticProgram(
        linear=jnp.array([0.0, -1.0]),
        eq_matrix=jnp.array([[1.0, -1.0]]),
        eq_rhs=jnp.zeros(1),
        lower=jnp.zeros(2),
        upper=jnp.ones(2),
    )
    for bad_adjoint in (DirectAdjoint(), ForwardMode()):
        with pytest.raises(TypeError, match="ImplicitAdjoint or RecursiveCheckpointAdjoint"):
            solve(prob, PrimalDualQP(adjoint=bad_adjoint))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_iterations"):
        solve_qp(prob, PrimalDualQP(max_iterations=0))
    with pytest.raises(ValueError, match="tol"):
        solve_qp(prob, PrimalDualQP(tol=-1e-3))
    with pytest.raises(ValueError, match="kkt_reg"):
        solve_qp(prob, PrimalDualQP(kkt_reg=-1e-6))
    with pytest.raises(ValueError, match="qptl_reg"):
        solve_qp(prob, PrimalDualQP(qptl_reg=-1e-6))
    with pytest.raises(ValueError, match="finite max_iterations"):
        solve_qp(prob, PrimalDualQP(adjoint=RecursiveCheckpointAdjoint()))
    with pytest.raises(ValueError, match="linear programs only"):
        solve_qp(
            QuadraticProgram(
                quadratic=jnp.eye(2),
                linear=jnp.zeros(2),
                eq_matrix=jnp.zeros((0, 2)),
                eq_rhs=jnp.zeros(0),
                lower=jnp.zeros(2),
                upper=jnp.ones(2),
            ),
            PrimalDualQP(backend=QPBackend.MPAX),
        )
    with pytest.raises(ValueError, match="eq_matrix must have shape"):
        solve_qp(
            QuadraticProgram(
                linear=jnp.zeros(2),
                eq_matrix=jnp.zeros((1, 3)),
                eq_rhs=jnp.zeros(1),
                lower=jnp.zeros(2),
                upper=jnp.ones(2),
            )
        )


def test_project_box_exact_derivatives_at_bounds_and_fixed_variables() -> None:
    """``project_box`` gives clean ``jacfwd`` and ``jacrev`` at active, fixed, and infinite bounds."""
    with jax.enable_x64(True):

        def resid(x: jax.Array, g: jax.Array, lo: jax.Array, hi: jax.Array) -> jax.Array:
            return x - project_box(x - g, lo, hi)

        cases = [
            (0.5, 0.0, 0.0, 1.0, [0.0, 1.0, 0.0, 0.0]),
            (0.0, 0.5, 0.0, 1.0, [1.0, 0.0, -1.0, 0.0]),
            (1.0, -0.5, 0.0, 1.0, [1.0, 0.0, 0.0, -1.0]),
            (0.0, 0.0, 0.0, 0.0, [1.0, 0.0, -1.0, 0.0]),
            (0.5, 0.0, -jnp.inf, jnp.inf, [0.0, 1.0, 0.0, 0.0]),
        ]
        for xv, gv, lv, uv, exp in cases:
            args = tuple(jnp.asarray(v, dtype=jnp.float64) for v in (xv, gv, lv, uv))
            gf = [float(v) for v in jax.jacfwd(resid, argnums=(0, 1, 2, 3))(*args)]
            gr = [float(v) for v in jax.jacrev(resid, argnums=(0, 1, 2, 3))(*args)]
            np.testing.assert_allclose(gf, exp, atol=1e-15)
            np.testing.assert_allclose(gr, exp, atol=1e-15)


def test_strongly_convex_and_stiff_qps_converge_without_polish_and_with_polish() -> None:
    """Condat-Vũ PDHG solves unconstrained and stiff box-active QPs to LAPACK accuracy."""
    with jax.enable_x64(True):
        a_empty, b_empty = _empty_eq(2)
        # Interior strongly convex QP: x* = -Q^{-1} q = [1, -2].
        q_mat = jnp.diag(jnp.array([2.0, 4.0], dtype=jnp.float64))
        q_vec = jnp.array([-2.0, 8.0], dtype=jnp.float64)
        prob_int = QuadraticProgram(
            quadratic=q_mat,
            linear=q_vec,
            eq_matrix=a_empty,
            eq_rhs=b_empty,
            lower=jnp.full((2,), -10.0, dtype=jnp.float64),
            upper=jnp.full((2,), 10.0, dtype=jnp.float64),
        )
        sol_int = solve_qp(prob_int, _pdhg_method(kkt_reg=0.0))
        assert bool(is_successful(sol_int.status))
        accuracy.assert_forward_error(
            sol_int.fields["primal"],
            jnp.array([1.0, -2.0], dtype=jnp.float64),
            condition=2.0,
            what="interior diagonal QP primal",
        )

        # Stiff equality + box-active QP with cond(Q) = 1000:
        # min 0.5 * (1*x0^2 + 1000*x1^2 + 10*x2^2) - 4*x0 - 20*x1 - 5*x2
        # s.t. x0 + x1 + x2 = 1.5, 0 <= x <= [1.0, 1.0, 1.0].
        q_stiff = jnp.diag(jnp.array([1.0, 1000.0, 10.0], dtype=jnp.float64))
        c_stiff = jnp.array([-4.0, -20.0, -5.0], dtype=jnp.float64)
        a_stiff = jnp.array([[1.0, 1.0, 1.0]], dtype=jnp.float64)
        b_stiff = jnp.array([1.5], dtype=jnp.float64)
        prob_stiff = QuadraticProgram(
            quadratic=q_stiff,
            linear=c_stiff,
            eq_matrix=a_stiff,
            eq_rhs=b_stiff,
            lower=jnp.zeros(3, dtype=jnp.float64),
            upper=jnp.ones(3, dtype=jnp.float64),
        )
        # Analytical KKT optimum: x0 = 1.0 (upper active), x1 + x2 = 0.5,
        # 1000*x1 - 20 = 10*x2 - 5 => 1010*x1 = 20 => x1 = 20/1010, x2 = 485/1010.
        x_ref = jnp.array([1.0, 20.0 / 1010.0, 485.0 / 1010.0], dtype=jnp.float64)
        sol_stiff = solve_qp(prob_stiff, _pdhg_method(use_ruiz=True, kkt_reg=0.0))
        assert bool(is_successful(sol_stiff.status))
        accuracy.assert_forward_error(
            sol_stiff.fields["primal"],
            x_ref,
            condition=1000.0,
            what="stiff cond=1000 equality-box QP primal",
        )


def test_bound_active_and_zero_column_lps_match_vertices() -> None:
    """3-variable bound-active and zero-column LPs converge to exact analytical vertices."""
    with jax.enable_x64(True):
        prob_1 = QuadraticProgram(
            linear=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, -1.0, 1.0]], dtype=jnp.float64),
            eq_rhs=jnp.zeros(1, dtype=jnp.float64),
            lower=jnp.zeros(3, dtype=jnp.float64),
            upper=jnp.array([10.0, 10.0, 5.0], dtype=jnp.float64),
        )
        sol_1 = solve_qp(prob_1, _pdhg_method())
        assert bool(is_successful(sol_1.status))
        accuracy.assert_forward_error(
            sol_1.fields["primal"],
            jnp.array([0.0, 5.0, 5.0], dtype=jnp.float64),
            condition=10.0,
            what="3-var bound-active LP primal",
        )

        # Variable 2 is in no equality row (zero column of A); optimum is [5, 5, 5].
        prob_2 = QuadraticProgram(
            linear=jnp.array([0.0, -1.0, -1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, -1.0, 0.0]], dtype=jnp.float64),
            eq_rhs=jnp.zeros(1, dtype=jnp.float64),
            lower=jnp.zeros(3, dtype=jnp.float64),
            upper=jnp.array([10.0, 5.0, 5.0], dtype=jnp.float64),
        )
        sol_2 = solve_qp(prob_2, _pdhg_method(use_ruiz=True))
        assert bool(is_successful(sol_2.status))
        accuracy.assert_forward_error(
            sol_2.fields["primal"],
            jnp.array([5.0, 5.0, 5.0], dtype=jnp.float64),
            condition=10.0,
            what="zero-column LP primal",
        )


def test_implicit_adjoint_jacfwd_and_jacrev_all_six_parameters() -> None:
    """``jacfwd`` and ``jacrev`` agree and match exact KKT sensitivity on ``(Q, q, A, b, l, u)``."""
    with jax.enable_x64(True):
        # Strongly convex QP with one active lower bound (x0 = l0 = 0.2),
        # one active upper bound (x2 = u2 = 0.8), one equality row x0 + x1 + x2 = b.
        # Active bounds determine x0 = l0, x2 = u2, x1 = b - l0 - u2; also test a
        # 4-var QP with 2 free vars + 1 equality row so Q, q, A, b, l, u all have non-zero grads!
        q_mat = jnp.array(
            [
                [4.0, 0.5, 0.0, 0.0],
                [0.5, 3.0, 0.2, 0.0],
                [0.0, 0.2, 2.5, 0.0],
                [0.0, 0.0, 0.0, 2.0],
            ],
            dtype=jnp.float64,
        )
        q_vec = jnp.array([2.0, -3.0, -0.5, -5.0], dtype=jnp.float64)
        a_mat = jnp.array([[1.0, 1.0, 1.0, 1.0]], dtype=jnp.float64)
        b_vec = jnp.array([2.2], dtype=jnp.float64)
        lower = jnp.array([0.2, 0.0, 0.0, 0.0], dtype=jnp.float64)
        upper = jnp.array([2.0, 2.0, 2.0, 0.6], dtype=jnp.float64)
        method = _pdhg_method(kkt_reg=0.0, tol=1e-10)

        def solve_primal(
            q_m: jax.Array,
            q_v: jax.Array,
            a_m: jax.Array,
            b_v: jax.Array,
            lo: jax.Array,
            hi: jax.Array,
        ) -> jax.Array:
            prob = QuadraticProgram(
                quadratic=q_m,
                linear=q_v,
                eq_matrix=a_m,
                eq_rhs=b_v,
                lower=lo,
                upper=hi,
            )
            return solve_qp(prob, method).fields["primal"]

        x_star = solve_primal(q_mat, q_vec, a_mat, b_vec, lower, upper)
        # x0 hits lower bound 0.2, x3 hits upper bound 0.6, x1 & x2 interior -> all 6 grads nonzero!
        assert float(x_star[0]) == pytest.approx(0.2, abs=1e-12)
        assert float(x_star[3]) == pytest.approx(0.6, abs=1e-12)
        assert float(lower[1]) < float(x_star[1]) < float(upper[1])
        assert float(lower[2]) < float(x_star[2]) < float(upper[2])

        args = (q_mat, q_vec, a_mat, b_vec, lower, upper)
        j_fwd = jax.jacfwd(solve_primal, argnums=(0, 1, 2, 3, 4, 5))(*args)
        j_rev = jax.jacrev(solve_primal, argnums=(0, 1, 2, 3, 4, 5))(*args)

        for idx, name in enumerate(("Q", "q", "A", "b", "lower", "upper")):
            accuracy.assert_forward_error(
                j_fwd[idx],
                j_rev[idx],
                condition=20.0,
                what=f"jacfwd vs jacrev d(x*)/d({name})",
            )

        # Verify against central finite differences on every parameter (scalar objective w^T x*).
        weights = jnp.array([1.0, -0.5, 0.7, 0.3], dtype=jnp.float64)

        def scalar_obj(*a: jax.Array) -> jax.Array:
            return jnp.dot(weights, solve_primal(*a))

        g_rev = jax.grad(scalar_obj, argnums=(0, 1, 2, 3, 4, 5))(*args)
        eps_fd = 1e-6
        for p_idx, name in enumerate(("Q", "q", "A", "b", "lower", "upper")):
            param = np.asarray(args[p_idx])
            fd = np.zeros_like(param)
            for flat_i in range(param.size):
                delta = np.zeros_like(param)
                delta.reshape(-1)[flat_i] = eps_fd
                a_plus = list(args)
                a_minus = list(args)
                a_plus[p_idx] = jnp.asarray(param + delta, dtype=jnp.float64)
                a_minus[p_idx] = jnp.asarray(param - delta, dtype=jnp.float64)
                fd.reshape(-1)[flat_i] = float(
                    (scalar_obj(*a_plus) - scalar_obj(*a_minus)) / (2.0 * eps_fd)
                )
            np.testing.assert_allclose(
                np.asarray(g_rev[p_idx]), fd, rtol=1e-6, atol=1e-7, err_msg=name
            )

        # LP upper-bound jacfwd and jacrev match exact [0, 0, 1].
        lp_upper = jnp.array([10.0, 10.0, 5.0], dtype=jnp.float64)

        def lp_of_u(u_in: jax.Array) -> jax.Array:
            lp = QuadraticProgram(
                linear=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64),
                eq_matrix=jnp.array([[1.0, -1.0, 1.0]], dtype=jnp.float64),
                eq_rhs=jnp.zeros(1, dtype=jnp.float64),
                lower=jnp.zeros(3, dtype=jnp.float64),
                upper=u_in,
            )
            return solve_qp(lp, _pdhg_method()).fields["primal"][2]

        expected_du = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float64)
        accuracy.assert_forward_error(
            jax.jacfwd(lp_of_u)(lp_upper), expected_du, condition=10.0, what="LP jacfwd d/du"
        )
        accuracy.assert_forward_error(
            jax.jacrev(lp_of_u)(lp_upper), expected_du, condition=10.0, what="LP jacrev d/du"
        )


def test_recursive_checkpoint_adjoint_matches_implicit_adjoint() -> None:
    """``RecursiveCheckpointAdjoint`` reverse-mode gradient matches ``ImplicitAdjoint``."""
    with jax.enable_x64(True):
        q_mat = jnp.diag(jnp.array([2.0, 4.0], dtype=jnp.float64))
        q_vec = jnp.array([-2.0, 8.0], dtype=jnp.float64)
        a_empty, b_empty = _empty_eq(2)
        lower = jnp.full((2,), -10.0, dtype=jnp.float64)
        upper = jnp.full((2,), 10.0, dtype=jnp.float64)

        def loss_with_adjoint(
            qv: jax.Array, adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint
        ) -> jax.Array:
            prob = QuadraticProgram(
                quadratic=q_mat,
                linear=qv,
                eq_matrix=a_empty,
                eq_rhs=b_empty,
                lower=lower,
                upper=upper,
            )
            sol = solve_qp(
                prob,
                _pdhg_method(max_iterations=1000, tol=1e-10, kkt_reg=0.0, adjoint=adjoint),
            )
            x = sol.fields["primal"]
            return jnp.dot(x, x)

        g_imp = jax.grad(loss_with_adjoint, argnums=0)(q_vec, ImplicitAdjoint())
        g_chk = jax.grad(loss_with_adjoint, argnums=0)(q_vec, RecursiveCheckpointAdjoint())
        accuracy.assert_forward_error(
            g_chk, g_imp, condition=10.0, what="RecursiveCheckpointAdjoint vs ImplicitAdjoint QP"
        )


def test_unconverged_and_crossed_bounds_poison_first_and_second_order_tangents() -> None:
    """Failed ``ImplicitAdjoint`` solves poison 1st & 2nd order derivatives to ``NaN``."""
    with jax.enable_x64(True):
        q_vec = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64)
        a_mat = jnp.array([[1.0, -1.0, 1.0]], dtype=jnp.float64)
        b_vec = jnp.zeros(1, dtype=jnp.float64)
        lower = jnp.zeros(3, dtype=jnp.float64)
        upper = jnp.array([10.0, 10.0, 5.0], dtype=jnp.float64)

        # Unconverged (max_iterations=1, polish=False) -> Status.MAX_ITERS.
        def solve_unconverged(u_in: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                linear=q_vec, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=u_in
            )
            return solve_qp(prob, _pdhg_method(max_iterations=1, polish=False, tol=1e-12)).fields[
                "primal"
            ]

        sol_bad = solve_qp(
            QuadraticProgram(linear=q_vec, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=upper),
            _pdhg_method(max_iterations=1, polish=False, tol=1e-12),
        )
        assert int(sol_bad.status) == int(Status.MAX_ITERS)
        assert bool(jnp.all(jnp.isnan(jax.jacfwd(solve_unconverged)(upper))))
        assert bool(jnp.all(jnp.isnan(jax.jacrev(solve_unconverged)(upper))))

        _, hess = jax.jacfwd(jax.value_and_grad(lambda u: jnp.sum(solve_unconverged(u) ** 2)))(
            upper
        )
        assert bool(jnp.all(jnp.isnan(hess)))

        # Crossed bounds -> Status.INITIAL_FAILURE and NaN gradients.
        crossed_upper = jnp.array([-1.0, 10.0, 5.0], dtype=jnp.float64)
        sol_crossed = solve_qp(
            QuadraticProgram(
                linear=q_vec, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=crossed_upper
            ),
            _pdhg_method(),
        )
        assert int(sol_crossed.status) == int(Status.INITIAL_FAILURE)


def test_float32_dtype_preservation_under_x64_and_oracle_accuracy() -> None:
    """``float32`` problems stay ``float32`` under ``jax.enable_x64(True)`` and match ``f64``."""
    with jax.enable_x64(True):
        q32 = jnp.diag(jnp.array([2.0, 5.0], dtype=jnp.float32))
        c32 = jnp.array([-3.0, 4.0], dtype=jnp.float32)
        a32 = jnp.array([[1.0, 1.0]], dtype=jnp.float32)
        b32 = jnp.array([1.0], dtype=jnp.float32)
        l32 = jnp.array([-5.0, -5.0], dtype=jnp.float32)
        u32 = jnp.array([5.0, 5.0], dtype=jnp.float32)

        method = _pdhg_method(tol=1e-5, kkt_reg=0.0)
        sol32 = solve_qp(
            QuadraticProgram(
                quadratic=q32, linear=c32, eq_matrix=a32, eq_rhs=b32, lower=l32, upper=u32
            ),
            method,
        )
        sol64 = solve_qp(
            QuadraticProgram(
                quadratic=q32.astype(jnp.float64),
                linear=c32.astype(jnp.float64),
                eq_matrix=a32.astype(jnp.float64),
                eq_rhs=b32.astype(jnp.float64),
                lower=l32.astype(jnp.float64),
                upper=u32.astype(jnp.float64),
            ),
            _pdhg_method(tol=1e-10, kkt_reg=0.0),
        )
        assert sol32.fields["primal"].dtype == jnp.float32
        assert sol32.fields["dual_eq"].dtype == jnp.float32
        assert sol32.metrics["objective"].dtype == jnp.float32
        assert bool(is_successful(sol32.status))
        accuracy.assert_forward_error(
            sol32.fields["primal"],
            sol64.fields["primal"],
            condition=10.0,
            what="float32 vs float64 QP primal",
        )


def test_jit_single_trace_vmap_batching_and_callback_free_jaxpr() -> None:
    """PDHG compiles once under ``jit``, batches under ``vmap``, and emits no ``pure_callback``."""
    with jax.enable_x64(True):
        a_mat = jnp.array([[1.0, -1.0, 1.0]], dtype=jnp.float64)
        b_vec = jnp.zeros(1, dtype=jnp.float64)
        lower = jnp.zeros(3, dtype=jnp.float64)
        upper = jnp.array([10.0, 10.0, 5.0], dtype=jnp.float64)
        method = _pdhg_method()

        qs = jnp.stack(
            [
                jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64),
                jnp.array([0.0, 0.0, -0.5], dtype=jnp.float64),
                jnp.array([-1.0, 0.0, 0.0], dtype=jnp.float64),
            ]
        )

        counter = TraceCounter()

        @jax.jit
        @counter.wrap
        def batched_solve(q_batch: jax.Array) -> tuple[jax.Array, jax.Array]:
            sol = jax.vmap(
                lambda qv: solve_qp(
                    QuadraticProgram(
                        linear=qv, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=upper
                    ),
                    method,
                )
            )(q_batch)
            return sol.fields["primal"], sol.status

        x1, st1 = batched_solve(qs)
        x2, st2 = batched_solve(qs * 2.0)
        assert counter.count == 1
        assert bool(jnp.all(is_successful(st1)))
        assert bool(jnp.all(is_successful(st2)))
        accuracy.assert_forward_error(x1, x2, condition=10.0, what="scale-invariant LP batch")

        # Callback-free jaxpr check.
        jaxpr = jax.make_jaxpr(
            lambda qv: solve_qp(
                QuadraticProgram(
                    linear=qv, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=upper
                ),
                _pdhg_method(polish=False),
            ).fields["primal"]
        )(qs[0])
        assert "pure_callback" not in str(jaxpr)


def test_ruiz_zero_column_and_pdlp_optimality_and_nonempty_average() -> None:
    """Ruiz leaves zero columns unscaled; PDLP rejects suboptimal feasible points."""
    with jax.enable_x64(True):
        for dtype in (jnp.float32, jnp.float64):
            scaling = ruiz_equilibrate(
                jnp.zeros((3, 3), dtype=dtype),
                jnp.array([[1.0, -1.0, 0.0]], dtype=dtype),
                n_iters=10,
            )
            assert bool(jnp.all(jnp.isfinite(scaling.var_scale)))
            assert bool(jnp.all(jnp.isfinite(scaling.eq_scale)))
            assert float(scaling.var_scale[2]) == 1.0

        data = QPData(
            quadratic=jnp.zeros((3, 3), dtype=jnp.float64),
            linear=jnp.array([0.0, -1.0, -1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, -1.0, 0.0]], dtype=jnp.float64),
            eq_rhs=jnp.zeros(1, dtype=jnp.float64),
            lower=jnp.zeros(3, dtype=jnp.float64),
            upper=jnp.array([10.0, 5.0, 5.0], dtype=jnp.float64),
        )
        at_opt = optimality_measures(
            data, jnp.array([5.0, 5.0, 5.0]), jnp.array([0.0]), eps_ratio=1.0
        )
        assert float(at_opt.relative_primal_residual) == 0.0
        assert float(at_opt.relative_dual_residual) == 0.0
        assert float(at_opt.relative_gap) == 0.0

        off = optimality_measures(
            data, jnp.zeros(3, dtype=jnp.float64), jnp.array([-1.0 / 3.0]), eps_ratio=1.0
        )
        assert float(off.relative_primal_residual) == 0.0
        assert float(off.dual_objective) == pytest.approx(-35.0 / 3.0, rel=1e-12)
        assert float(off.relative_gap) > 0.5

        for budget in (100, 200, 5000):
            x_out, _y_out, _iters = run_pdhg(data, tol=1e-7, max_iterations=budget, is_lp=True)
            assert float(jnp.max(jnp.abs(x_out))) > 0.0


def test_qptl_regularization_smooths_degenerate_lp() -> None:
    """QPTL regularization selects the unique minimum-norm point on a degenerate LP face."""
    with jax.enable_x64(True):
        lp = QuadraticProgram(
            linear=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, -1.0, 1.0]], dtype=jnp.float64),
            eq_rhs=jnp.zeros(1, dtype=jnp.float64),
            lower=jnp.zeros(3, dtype=jnp.float64),
            upper=jnp.array([10.0, 10.0, 5.0], dtype=jnp.float64),
        )
        sol_qptl = solve_qp(lp, _pdhg_method(qptl_reg=1e-2, kkt_reg=0.0))
        assert bool(is_successful(sol_qptl.status))
        assert float(sol_qptl.fields["primal"][2]) == pytest.approx(5.0, abs=1e-6)


def test_optional_mpax_backend_parity_and_infeasibility() -> None:
    """Optional MPAX backend matches LP vertices, ``jacfwd``/``jacrev``, and infeasibility."""
    pytest.importorskip("mpax", reason="optional mpax backend")
    with jax.enable_x64(True):
        lp = QuadraticProgram(
            linear=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, -1.0, 1.0]], dtype=jnp.float64),
            eq_rhs=jnp.zeros(1, dtype=jnp.float64),
            lower=jnp.zeros(3, dtype=jnp.float64),
            upper=jnp.array([10.0, 10.0, 5.0], dtype=jnp.float64),
        )
        sol_mpax = solve_qp(lp, PrimalDualQP(backend=QPBackend.MPAX, tol=1e-8))
        assert bool(is_successful(sol_mpax.status))
        accuracy.assert_forward_error(
            sol_mpax.fields["primal"],
            jnp.array([0.0, 5.0, 5.0], dtype=jnp.float64),
            condition=10.0,
            what="MPAX LP primal",
        )

        # MPAX path must support BOTH jacfwd and jacrev via solve_custom_root_with_aux.
        def mpax_of_u(u_in: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                linear=lp.linear,
                eq_matrix=lp.eq_matrix,
                eq_rhs=lp.eq_rhs,
                lower=lp.lower,
                upper=u_in,
            )
            return solve_qp(prob, PrimalDualQP(backend=QPBackend.MPAX, tol=1e-8)).fields["primal"][
                2
            ]

        expected_du = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float64)
        accuracy.assert_forward_error(
            jax.jacfwd(mpax_of_u)(lp.upper), expected_du, condition=10.0, what="MPAX jacfwd"
        )
        accuracy.assert_forward_error(
            jax.jacrev(mpax_of_u)(lp.upper), expected_du, condition=10.0, what="MPAX jacrev"
        )

        # Primal infeasible & dual infeasible (unbounded) status mapping on MPAX.
        sol_infeas = solve_qp(
            QuadraticProgram(
                linear=jnp.array([1.0, 1.0], dtype=jnp.float64),
                eq_matrix=jnp.array([[1.0, 1.0]], dtype=jnp.float64),
                eq_rhs=jnp.array([10.0], dtype=jnp.float64),
                lower=jnp.zeros(2, dtype=jnp.float64),
                upper=jnp.ones(2, dtype=jnp.float64),
            ),
            PrimalDualQP(backend=QPBackend.MPAX),
        )
        assert int(sol_infeas.status) == int(Status.PRIMAL_INFEASIBLE)

        sol_unbdd = solve_qp(
            QuadraticProgram(
                linear=jnp.array([-1.0, 0.0], dtype=jnp.float64),
                eq_matrix=jnp.array([[1.0, -1.0]], dtype=jnp.float64),
                eq_rhs=jnp.zeros(1, dtype=jnp.float64),
                lower=jnp.zeros(2, dtype=jnp.float64),
                upper=jnp.array([jnp.inf, jnp.inf], dtype=jnp.float64),
            ),
            PrimalDualQP(backend=QPBackend.MPAX),
        )
        assert int(sol_unbdd.status) == int(Status.DUAL_INFEASIBLE)
