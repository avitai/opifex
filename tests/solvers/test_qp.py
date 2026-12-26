"""Tests for ``opifex.solvers.qp`` equality- and box-constrained QP/LP solver.

Validates:
- Forward accuracy against analytical optima and closed-form KKT oracles on
  unconstrained strongly convex QPs, stiff QPs (``cond(Q) = 1000``), bound-active LPs,
  zero-column LPs, primal-degenerate LPs, and QPTL-smoothed degenerate LPs.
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
from jax.typing import DTypeLike
from substrax.solver import is_successful, Status
from substrax.testing import accuracy
from substrax.testing.traces import TraceCounter

from opifex.core.solver import (
    DirectAdjoint,
    ForwardMode,
    ImplicitAdjoint,
    IncompatibleProblemError,
    Problem,
    RecursiveCheckpointAdjoint,
    solve,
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
from opifex.solvers.qp._pdhg import (
    _estimate_matrix_norm,
    _estimate_symmetric_norm,
    _initial_primal_weight,
    _NORM_REL_ERROR,
    run_pdhg,
)


class _DummyProblem(Problem):
    """Unrelated Problem subclass used to test ``IncompatibleProblemError``."""

    x: jax.Array


def _empty_eq(n_vars: int, dtype: DTypeLike = jnp.float64) -> tuple[jax.Array, jax.Array]:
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
    for bad_val in (-1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            solve_qp(prob, PrimalDualQP(tol=bad_val))
        with pytest.raises(ValueError, match="kkt_reg"):
            solve_qp(prob, PrimalDualQP(kkt_reg=bad_val))
        with pytest.raises(ValueError, match="qptl_reg"):
            solve_qp(prob, PrimalDualQP(qptl_reg=bad_val))
        with pytest.raises(ValueError, match="active_tol"):
            solve_qp(prob, PrimalDualQP(active_tol=bad_val))
    assert PrimalDualQP().max_iterations == 50_000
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
            gf = jnp.asarray(jax.jacfwd(resid, argnums=(0, 1, 2, 3))(*args), dtype=jnp.float64)
            gr = jnp.asarray(jax.jacrev(resid, argnums=(0, 1, 2, 3))(*args), dtype=jnp.float64)
            exp_arr = jnp.asarray(exp, dtype=jnp.float64)
            accuracy.assert_forward_error(gf, exp_arr, condition=1.0, what="project_box jacfwd")
            accuracy.assert_forward_error(gr, exp_arr, condition=1.0, what="project_box jacrev")


def test_strongly_convex_and_stiff_qps_converge_without_polish_and_with_polish() -> None:
    """Condat-Vũ PDHG solves unconstrained and stiff box-active QPs with and without polish."""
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
        cond_int = float(np.linalg.cond(np.asarray(q_mat), p=1))
        for use_polish in (False, True):
            sol_int = solve_qp(prob_int, _pdhg_method(kkt_reg=0.0, polish=use_polish, tol=1e-14))
            assert bool(is_successful(sol_int.status))
            accuracy.assert_forward_error(
                sol_int.fields["primal"],
                jnp.array([1.0, -2.0], dtype=jnp.float64),
                condition=cond_int,
                what=f"interior diagonal QP primal (polish={use_polish})",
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
        cond_stiff = float(np.linalg.cond(np.asarray(q_stiff), p=1))
        for use_polish in (False, True):
            sol_stiff = solve_qp(
                prob_stiff,
                _pdhg_method(
                    use_ruiz=True,
                    kkt_reg=0.0,
                    polish=use_polish,
                    tol=1e-13 if not use_polish else 1e-8,
                    max_iterations=20_000,
                ),
            )
            assert bool(is_successful(sol_stiff.status))
            accuracy.assert_forward_error(
                sol_stiff.fields["primal"],
                x_ref,
                condition=cond_stiff,
                what=f"stiff cond=1000 equality-box QP primal (polish={use_polish})",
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


def _exact_4var_kkt_oracle(
    q_np: np.ndarray,
    c_np: np.ndarray,
    a_np: np.ndarray,
    b_np: np.ndarray,
    l_np: np.ndarray,
    u_np: np.ndarray,
    w_np: np.ndarray,
) -> tuple[np.ndarray, float, tuple[np.ndarray, ...]]:
    """Compute exact closed-form KKT primal and 6-parameter sensitivities for active {x0, x3}."""
    kkt_mat = np.block(
        [
            [q_np[1:3, 1:3], a_np[:, 1:3].T],
            [a_np[:, 1:3], np.zeros((1, 1))],
        ]
    )
    rhs_free = -(c_np[1:3] + q_np[1:3, 0] * l_np[0] + q_np[1:3, 3] * u_np[3])
    rhs_eq = b_np - a_np[:, 0] * l_np[0] - a_np[:, 3] * u_np[3]
    sol_free = np.linalg.solve(kkt_mat, np.concatenate([rhs_free, rhs_eq]))
    x_oracle = np.array([l_np[0], sol_free[0], sol_free[1], u_np[3]], dtype=np.float64)
    y_oracle = sol_free[2:]
    cond_kkt = float(np.linalg.cond(kkt_mat, p=1))
    adj = np.linalg.solve(kkt_mat, np.concatenate([w_np[1:3], np.zeros(1)]))
    lam_x = np.array([0.0, adj[0], adj[1], 0.0], dtype=np.float64)
    mu_y = adj[2:]
    dq_exact = -0.5 * (np.outer(lam_x, x_oracle) + np.outer(x_oracle, lam_x))
    da_exact = -(np.outer(mu_y, x_oracle) + np.outer(y_oracle, lam_x))
    dl_exact = np.array(
        [w_np[0] - float(q_np[1:3, 0] @ lam_x[1:3] + a_np[:, 0] @ mu_y), 0.0, 0.0, 0.0]
    )
    du_exact = np.array(
        [0.0, 0.0, 0.0, w_np[3] - float(q_np[1:3, 3] @ lam_x[1:3] + a_np[:, 3] @ mu_y)]
    )
    return x_oracle, cond_kkt, (dq_exact, -lam_x, da_exact, mu_y, dl_exact, du_exact)


def test_implicit_adjoint_jacfwd_and_jacrev_all_six_parameters() -> None:
    """``jacfwd`` and ``jacrev`` agree and match exact KKT sensitivity on ``(Q, q, A, b, l, u)``."""
    with jax.enable_x64(True):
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
        weights = jnp.array([1.0, -0.5, 0.7, 0.3], dtype=jnp.float64)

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
        x_oracle, cond_kkt, exact_grads = _exact_4var_kkt_oracle(
            np.asarray(q_mat),
            np.asarray(q_vec),
            np.asarray(a_mat),
            np.asarray(b_vec),
            np.asarray(lower),
            np.asarray(upper),
            np.asarray(weights),
        )
        accuracy.assert_forward_error(
            x_star, jnp.asarray(x_oracle), condition=cond_kkt, what="4-var KKT primal oracle"
        )
        assert float(lower[1]) < float(x_star[1]) < float(upper[1])
        assert float(lower[2]) < float(x_star[2]) < float(upper[2])

        args = (q_mat, q_vec, a_mat, b_vec, lower, upper)
        j_fwd = jax.jacfwd(solve_primal, argnums=(0, 1, 2, 3, 4, 5))(*args)
        j_rev = jax.jacrev(solve_primal, argnums=(0, 1, 2, 3, 4, 5))(*args)
        g_rev = jax.grad(lambda *a: jnp.dot(weights, solve_primal(*a)), argnums=(0, 1, 2, 3, 4, 5))(
            *args
        )
        for idx, name in enumerate(("Q", "q", "A", "b", "lower", "upper")):
            accuracy.assert_forward_error(
                j_fwd[idx],
                j_rev[idx],
                condition=cond_kkt,
                what=f"jacfwd vs jacrev d(x*)/d({name})",
            )
            accuracy.assert_forward_error(
                g_rev[idx],
                jnp.asarray(exact_grads[idx]),
                condition=cond_kkt * cond_kkt,
                what=f"exact KKT sensitivity d(w^T x*)/d({name})",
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
            qv: jax.Array,
            adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint,
            *,
            polish: bool,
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
                _pdhg_method(
                    max_iterations=1000, tol=1e-13, kkt_reg=0.0, polish=polish, adjoint=adjoint
                ),
            )
            x = sol.fields["primal"]
            return jnp.dot(x, x)

        for use_polish in (False, True):
            g_imp = jax.grad(
                lambda qv, p=use_polish: loss_with_adjoint(qv, ImplicitAdjoint(), polish=p)
            )(q_vec)
            g_chk = jax.grad(
                lambda qv, p=use_polish: loss_with_adjoint(
                    qv, RecursiveCheckpointAdjoint(), polish=p
                )
            )(q_vec)
            accuracy.assert_forward_error(
                g_chk,
                g_imp,
                condition=10.0,
                what=f"RecursiveCheckpointAdjoint vs ImplicitAdjoint QP (polish={use_polish})",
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

        # Crossed bounds -> Status.INITIAL_FAILURE in 0 iters and NaN gradients.
        crossed_upper = jnp.array([-1.0, 10.0, 5.0], dtype=jnp.float64)

        def solve_crossed(u_in: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                linear=q_vec, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=u_in
            )
            return solve_qp(prob, _pdhg_method()).fields["primal"]

        sol_crossed = solve_qp(
            QuadraticProgram(
                linear=q_vec, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=crossed_upper
            ),
            _pdhg_method(),
        )
        assert int(sol_crossed.status) == int(Status.INITIAL_FAILURE)
        assert int(sol_crossed.stats["num_iterations"]) == 0
        assert bool(jnp.all(jnp.isnan(jax.jacfwd(solve_crossed)(crossed_upper))))
        assert bool(jnp.all(jnp.isnan(jax.jacrev(solve_crossed)(crossed_upper))))

        # RecursiveCheckpointAdjoint poisons reverse-mode gradients w.r.t. linear cost on MAX_ITERS.
        def solve_unconverged_ckpt(q_in: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                linear=q_in, eq_matrix=a_mat, eq_rhs=b_vec, lower=lower, upper=upper
            )
            return solve_qp(
                prob,
                _pdhg_method(
                    max_iterations=1,
                    polish=False,
                    tol=1e-12,
                    adjoint=RecursiveCheckpointAdjoint(),
                ),
            ).fields["primal"]

        # All three coords move off lower=0 on step 1 so every component participates in AD.
        g_ckpt = jax.grad(lambda q_in: jnp.sum(solve_unconverged_ckpt(q_in)))(
            jnp.array([-0.5, -0.5, -1.0], dtype=jnp.float64)
        )
        assert bool(jnp.all(jnp.isnan(g_ckpt)))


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

        # Non-degenerate unique-vertex LPs so positive objective scaling leaves x* invariant.
        qs = jnp.stack(
            [
                jnp.array([0.1, 0.0, -1.0], dtype=jnp.float64),
                jnp.array([0.05, 0.0, -0.5], dtype=jnp.float64),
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
        accuracy.assert_forward_error(
            off.dual_objective,
            jnp.asarray(-35.0 / 3.0, dtype=jnp.float64),
            condition=1.0,
            what="PDLP suboptimal dual objective",
        )
        assert float(off.relative_gap) > 0.5

        for budget in (100, 200, 5000):
            x_out, _y_out, _pinf, _dinf, _iters = run_pdhg(
                data, tol=1e-7, max_iterations=budget, is_lp=True
            )
            assert float(jnp.max(jnp.abs(x_out))) > 0.0


def test_qptl_regularization_smooths_degenerate_lp() -> None:
    """QPTL regularization selects the unique minimum-norm point on a degenerate LP face."""
    with jax.enable_x64(True):
        # min -x2 + 0.5 * qptl_reg * ||x||_2^2  s.t. x0 - x1 + x2 = 0, 0 <= x <= [10, 10, 5].
        # With qptl_reg = 1e-2, exact minimum-norm optimum is [0, 5, 5] (x0=0, x1=x2=5).
        lp = QuadraticProgram(
            linear=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, -1.0, 1.0]], dtype=jnp.float64),
            eq_rhs=jnp.zeros(1, dtype=jnp.float64),
            lower=jnp.zeros(3, dtype=jnp.float64),
            upper=jnp.array([10.0, 10.0, 5.0], dtype=jnp.float64),
        )
        sol_qptl = solve_qp(lp, _pdhg_method(qptl_reg=1e-2, kkt_reg=0.0))
        assert bool(is_successful(sol_qptl.status))
        accuracy.assert_forward_error(
            sol_qptl.fields["primal"],
            jnp.array([0.0, 5.0, 5.0], dtype=jnp.float64),
            condition=10.0,
            what="QPTL minimum-norm degenerate LP primal",
        )


def test_pdhg_infeasibility_certificates_lp_and_qp() -> None:
    """PDHG detects primal/dual infeasibility for LPs and QPs (including Q d_x = 0 check)."""
    with jax.enable_x64(True):
        # Primal infeasible LP: x0 + x1 = 10, 0 <= x <= 1.
        prob_pinf = QuadraticProgram(
            linear=jnp.array([1.0, 1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, 1.0]], dtype=jnp.float64),
            eq_rhs=jnp.array([10.0], dtype=jnp.float64),
            lower=jnp.zeros(2, dtype=jnp.float64),
            upper=jnp.ones(2, dtype=jnp.float64),
        )
        sol_pinf = solve_qp(prob_pinf, PrimalDualQP())
        assert int(sol_pinf.status) == int(Status.PRIMAL_INFEASIBLE)
        assert int(sol_pinf.stats["num_iterations"]) < 5000
        g_pinf = jax.grad(
            lambda b: jnp.sum(
                solve_qp(
                    QuadraticProgram(
                        linear=prob_pinf.linear,
                        eq_matrix=prob_pinf.eq_matrix,
                        eq_rhs=b,
                        lower=prob_pinf.lower,
                        upper=prob_pinf.upper,
                    ),
                    PrimalDualQP(),
                ).fields["primal"]
            )
        )(prob_pinf.eq_rhs)
        assert bool(jnp.all(jnp.isnan(g_pinf)))

        # Dual infeasible LP: min -x0 s.t. x0 - x1 = 0, x >= 0.
        prob_dinf_lp = QuadraticProgram(
            linear=jnp.array([-1.0, 0.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1.0, -1.0]], dtype=jnp.float64),
            eq_rhs=jnp.zeros(1, dtype=jnp.float64),
            lower=jnp.zeros(2, dtype=jnp.float64),
            upper=jnp.array([jnp.inf, jnp.inf], dtype=jnp.float64),
        )
        sol_dinf_lp = solve_qp(prob_dinf_lp, PrimalDualQP())
        assert int(sol_dinf_lp.status) == int(Status.DUAL_INFEASIBLE)
        assert int(sol_dinf_lp.stats["num_iterations"]) < 5000

        # Dual infeasible PSD QP: Q = diag([0, 2]), q = [-1, 0], x >= 0 -> ray [1, 0] has Q dx = 0.
        a_empty, b_empty = _empty_eq(2)
        prob_dinf_qp = QuadraticProgram(
            quadratic=jnp.diag(jnp.array([0.0, 2.0], dtype=jnp.float64)),
            linear=jnp.array([-1.0, 0.0], dtype=jnp.float64),
            eq_matrix=a_empty,
            eq_rhs=b_empty,
            lower=jnp.zeros(2, dtype=jnp.float64),
            upper=jnp.array([jnp.inf, jnp.inf], dtype=jnp.float64),
        )
        sol_dinf_qp = solve_qp(prob_dinf_qp, PrimalDualQP())
        assert int(sol_dinf_qp.status) == int(Status.DUAL_INFEASIBLE)

        # Negative control: Q = diag([1, 1]), q = [-1, 0], x >= 0 is bounded (x* = [1, 0]).
        prob_bounded_qp = QuadraticProgram(
            quadratic=jnp.eye(2, dtype=jnp.float64),
            linear=jnp.array([-1.0, 0.0], dtype=jnp.float64),
            eq_matrix=a_empty,
            eq_rhs=b_empty,
            lower=jnp.zeros(2, dtype=jnp.float64),
            upper=jnp.array([jnp.inf, jnp.inf], dtype=jnp.float64),
        )
        sol_bnd = solve_qp(prob_bounded_qp, PrimalDualQP(kkt_reg=0.0))
        assert bool(is_successful(sol_bnd.status))
        accuracy.assert_forward_error(
            sol_bnd.fields["primal"],
            jnp.array([1.0, 0.0], dtype=jnp.float64),
            condition=1.0,
            what="bounded QP negative control for dual infeasibility",
        )


def test_near_bound_interior_and_degenerate_lp_polish_and_ad() -> None:
    """Near-bound interior optima, primal-degenerate LPs, and weakly-active LPs differentiate cleanly."""
    with jax.enable_x64(True):
        # 1. Strictly interior optimum within active_tol of lower bound: x* = 5e-6, dx*/dq = -1.
        a_empty, b_empty = _empty_eq(1)
        q_mat = jnp.array([[1.0]], dtype=jnp.float64)
        q_vec = jnp.array([-5e-6], dtype=jnp.float64)
        lower = jnp.array([0.0], dtype=jnp.float64)
        upper = jnp.array([10.0], dtype=jnp.float64)
        for use_polish in (False, True):
            method = PrimalDualQP(max_iterations=5000, tol=1e-12, kkt_reg=0.0, polish=use_polish)

            def solve_q(qv: jax.Array, m: PrimalDualQP = method) -> jax.Array:
                prob = QuadraticProgram(
                    quadratic=q_mat,
                    linear=qv,
                    eq_matrix=a_empty,
                    eq_rhs=b_empty,
                    lower=lower,
                    upper=upper,
                )
                return solve_qp(prob, m).fields["primal"]

            sol = solve_qp(
                QuadraticProgram(
                    quadratic=q_mat,
                    linear=q_vec,
                    eq_matrix=a_empty,
                    eq_rhs=b_empty,
                    lower=lower,
                    upper=upper,
                ),
                method,
            )
            assert bool(is_successful(sol.status))
            accuracy.assert_forward_error(
                sol.fields["primal"],
                jnp.array([5e-6], dtype=jnp.float64),
                condition=1.0,
                what=f"near-bound interior primal (polish={use_polish})",
            )
            accuracy.assert_forward_error(
                jax.jacfwd(solve_q)(q_vec),
                jnp.array([[-1.0]], dtype=jnp.float64),
                condition=1.0,
                what=f"near-bound interior jacfwd (polish={use_polish})",
            )
            accuracy.assert_forward_error(
                jax.jacrev(solve_q)(q_vec),
                jnp.array([[-1.0]], dtype=jnp.float64),
                condition=1.0,
                what=f"near-bound interior jacrev (polish={use_polish})",
            )

        # 2. Primal-degenerate LP with redundant conservation row and large box bounds u = 1000
        # (n_free < rank(A) < m): polish=True must never regress dual optimality or poison grads.
        # x0 - x1 = 0, x1 - x2 = 0, x0 - x2 = 0 (redundant), x3 - x4 = 0; max x2 + 0.5*x4
        # with 0 <= x <= [1000, 1000, 5, 1000, 10] and extra inactive reactions pinned at 0.
        a_deg = jnp.array(
            [
                [1.0, -1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, -1.0, 1.0, -1.0],
                [1.0, 0.0, -1.0, 1.0, -1.0],  # row0 + row1 (redundant)
                [0.0, 0.0, 0.0, 1.0, 1.0],
            ],
            dtype=jnp.float64,
        )
        b_deg = jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
        q_deg = jnp.array([0.0, 0.0, -1.0, 1.0, 2.0], dtype=jnp.float64)
        l_deg = jnp.zeros(5, dtype=jnp.float64)
        u_deg = jnp.array([1000.0, 1000.0, 5.0, 1000.0, 1000.0], dtype=jnp.float64)
        sol_deg = solve_qp(
            QuadraticProgram(linear=q_deg, eq_matrix=a_deg, eq_rhs=b_deg, lower=l_deg, upper=u_deg),
            PrimalDualQP(tol=1e-8, polish=True),
        )
        assert bool(is_successful(sol_deg.status))
        accuracy.assert_forward_error(
            sol_deg.fields["primal"],
            jnp.array([5.0, 5.0, 5.0, 0.0, 0.0], dtype=jnp.float64),
            condition=10.0,
            what="primal-degenerate LP with redundant row and u=1000",
        )
        g_deg = jax.grad(
            lambda u_in: solve_qp(
                QuadraticProgram(
                    linear=q_deg, eq_matrix=a_deg, eq_rhs=b_deg, lower=l_deg, upper=u_in
                ),
                PrimalDualQP(tol=1e-8, polish=True),
            ).fields["primal"][2]
        )(u_deg)
        accuracy.assert_forward_error(
            g_deg,
            jnp.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=jnp.float64),
            condition=10.0,
            what="primal-degenerate LP gradient d(x2)/du",
        )

        # 3a. LICQ-violating primal-degenerate kink LP: min -x1 s.t. x0 + x1 = b, 0 <= x <= 1
        # at b = 1 has left derivative [0, 1], right derivative [1, 0], and optimal dual face
        # y* in [0, 1]. At PDHG's interior dual y* in (0, 1) both bounds are strictly active,
        # making the unregularized (kkt_reg=0) KKT matrix singular; implicit AD must refuse with
        # NaN rather than emit a bogus finite derivative.
        def kink_lp_of_b(b_in: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                linear=jnp.array([0.0, -1.0], dtype=jnp.float64),
                eq_matrix=jnp.array([[1.0, 1.0]], dtype=jnp.float64),
                eq_rhs=b_in,
                lower=jnp.zeros(2, dtype=jnp.float64),
                upper=jnp.ones(2, dtype=jnp.float64),
            )
            return solve_qp(prob, _pdhg_method(kkt_reg=0.0, tol=1e-10)).fields["primal"]

        b_kink = jnp.array([1.0], dtype=jnp.float64)
        accuracy.assert_forward_error(
            kink_lp_of_b(b_kink),
            jnp.array([0.0, 1.0], dtype=jnp.float64),
            condition=1.0,
            what="degenerate kink LP primal",
        )
        assert bool(jnp.all(jnp.isnan(jax.jacfwd(kink_lp_of_b)(b_kink))))

        # 3b. LICQ-valid weakly-active QP: min 0.5*(x0 - 0.5)^2 + 0.5*(x1 - 1)^2 s.t.
        # x0 + x1 = b, 0 <= x0 <= 2, 0 <= x1 <= 1 at b = 1.5 -> x* = [0.5, 1.0], unique y* = 0,
        # so x1 hits its upper bound with g1 = 0 (weakly active). Strict-inequality Robinson
        # normal map keeps weakly-active x1 free -> dx*/db = [0.5, 0.5] (clamping gives [1, 0]).
        def weakly_active_of_b(b_in: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                quadratic=jnp.eye(2, dtype=jnp.float64),
                linear=jnp.array([-0.5, -1.0], dtype=jnp.float64),
                eq_matrix=jnp.array([[1.0, 1.0]], dtype=jnp.float64),
                eq_rhs=b_in,
                lower=jnp.array([0.0, 0.0], dtype=jnp.float64),
                upper=jnp.array([2.0, 1.0], dtype=jnp.float64),
            )
            return solve_qp(prob, _pdhg_method(kkt_reg=0.0, tol=1e-10)).fields["primal"]

        b_wa = jnp.array([1.5], dtype=jnp.float64)
        expected_wa_jac = jnp.array([[0.5], [0.5]], dtype=jnp.float64)
        accuracy.assert_forward_error(
            jax.jacfwd(weakly_active_of_b)(b_wa),
            expected_wa_jac,
            condition=1.0,
            what="weakly-active QP jacfwd dx*/db",
        )
        accuracy.assert_forward_error(
            jax.jacrev(weakly_active_of_b)(b_wa),
            expected_wa_jac,
            condition=1.0,
            what="weakly-active QP jacrev dx*/db",
        )


def test_differentiable_bound_duals_and_fixed_unbounded_ad() -> None:
    """``dual_lower``/``dual_upper`` differentiate cleanly; fixed and unbounded vars work."""
    with jax.enable_x64(True):
        a_empty, b_empty = _empty_eq(2)
        q_mat = jnp.diag(jnp.array([2.0, 2.0], dtype=jnp.float64))
        q_vec = jnp.array([5.0, -1.0], dtype=jnp.float64)
        lower = jnp.zeros(2, dtype=jnp.float64)
        upper = jnp.full((2,), 10.0, dtype=jnp.float64)
        method = _pdhg_method(kkt_reg=0.0, tol=1e-10)

        def dual_l_of_q(qv: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                quadratic=q_mat,
                linear=qv,
                eq_matrix=a_empty,
                eq_rhs=b_empty,
                lower=lower,
                upper=upper,
            )
            return solve_qp(prob, method).fields["dual_lower"]

        expected_j = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float64)
        accuracy.assert_forward_error(
            jax.jacfwd(dual_l_of_q)(q_vec), expected_j, condition=1.0, what="dual_lower jacfwd"
        )
        accuracy.assert_forward_error(
            jax.jacrev(dual_l_of_q)(q_vec), expected_j, condition=1.0, what="dual_lower jacrev"
        )

        # Fixed variable l0 == u0 = 1.5 and unbounded variable x1 in (-inf, +inf).
        l_mix = jnp.array([1.5, -jnp.inf], dtype=jnp.float64)
        u_mix = jnp.array([1.5, jnp.inf], dtype=jnp.float64)

        def mixed_of_q(qv: jax.Array) -> jax.Array:
            prob = QuadraticProgram(
                quadratic=q_mat,
                linear=qv,
                eq_matrix=a_empty,
                eq_rhs=b_empty,
                lower=l_mix,
                upper=u_mix,
            )
            return solve_qp(prob, method).fields["primal"]

        expected_mix_j = jnp.array([[0.0, 0.0], [0.0, -0.5]], dtype=jnp.float64)
        accuracy.assert_forward_error(
            jax.jacfwd(mixed_of_q)(q_vec), expected_mix_j, condition=1.0, what="fixed/unbdd jacfwd"
        )
        accuracy.assert_forward_error(
            jax.jacrev(mixed_of_q)(q_vec), expected_mix_j, condition=1.0, what="fixed/unbdd jacrev"
        )


def test_float32_rank_deficient_default_kkt_reg_small_norm_lp_and_initial_weight() -> None:
    """Default ``kkt_reg`` works on f32 rank-def QPs; small-norm LPs and zero-RHS weight work."""
    # 1. float32 rank-deficient equality matrix with default PrimalDualQP().
    q32 = jnp.eye(3, dtype=jnp.float32) * 2.0
    c32 = jnp.array([-1.0, -2.0, -3.0], dtype=jnp.float32)
    a32 = jnp.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=jnp.float32)
    b32 = jnp.array([3.0, 6.0], dtype=jnp.float32)
    l32 = jnp.zeros(3, dtype=jnp.float32)
    u32 = jnp.full((3,), 10.0, dtype=jnp.float32)
    sol_rd = solve_qp(
        QuadraticProgram(
            quadratic=q32, linear=c32, eq_matrix=a32, eq_rhs=b32, lower=l32, upper=u32
        ),
        PrimalDualQP(),
    )
    assert bool(is_successful(sol_rd.status))
    assert sol_rd.fields["primal"].dtype == jnp.float32

    def rd_of_c(cv: jax.Array) -> jax.Array:
        return solve_qp(
            QuadraticProgram(
                quadratic=q32, linear=cv, eq_matrix=a32, eq_rhs=b32, lower=l32, upper=u32
            ),
            PrimalDualQP(),
        ).fields["primal"]

    jf = jax.jacfwd(rd_of_c)(c32)
    jr = jax.jacrev(rd_of_c)(c32)
    assert bool(jnp.all(jnp.isfinite(jf)))
    assert bool(jnp.all(jnp.isfinite(jr)))
    accuracy.assert_forward_error(jf, jr, condition=10.0, what="f32 rank-def jacfwd vs jacrev")

    # 2. Small-norm LP without Ruiz (regression for a_norm < 1 clamp bug).
    with jax.enable_x64(True):
        prob_small = QuadraticProgram(
            linear=jnp.array([-2.0, -1.0], dtype=jnp.float64),
            eq_matrix=jnp.array([[1e-5, 1e-5]], dtype=jnp.float64),
            eq_rhs=jnp.array([1e-5], dtype=jnp.float64),
            lower=jnp.zeros(2, dtype=jnp.float64),
            upper=jnp.full((2,), 2.0, dtype=jnp.float64),
        )
        sol_small = solve_qp(prob_small, _pdhg_method(use_ruiz=False, tol=1e-8))
        assert bool(is_successful(sol_small.status))
        accuracy.assert_forward_error(
            sol_small.fields["primal"],
            jnp.array([1.0, 0.0], dtype=jnp.float64),
            condition=10.0,
            what="small-norm LP without Ruiz",
        )

    # 3. _initial_primal_weight has finite gradient when eq_rhs == 0 in float32.
    g_w = jax.grad(
        lambda b_in: _initial_primal_weight(jnp.array([1.0, -2.0], dtype=jnp.float32), b_in)
    )(jnp.zeros(1, dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(g_w)))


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

        # m = 0 (no equality rows) must not crash MPAX.
        a_empty, b_empty = _empty_eq(2)
        sol_m0 = solve_qp(
            QuadraticProgram(
                linear=jnp.array([-1.0, 2.0], dtype=jnp.float64),
                eq_matrix=a_empty,
                eq_rhs=b_empty,
                lower=jnp.zeros(2, dtype=jnp.float64),
                upper=jnp.array([3.0, 4.0], dtype=jnp.float64),
            ),
            PrimalDualQP(backend=QPBackend.MPAX, tol=1e-8),
        )
        assert bool(is_successful(sol_m0.status))
        accuracy.assert_forward_error(
            sol_m0.fields["primal"],
            jnp.array([3.0, 0.0], dtype=jnp.float64),
            condition=1.0,
            what="MPAX m=0 box LP primal",
        )


def test_pdhg_power_iteration_handles_nullspace_aligned_constraints_and_hessian() -> None:
    """PDHG solves QPs whose eq_matrix or quadratic annihilates [1, 2, ..., n]."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        # A = [[1, 1, -1]] satisfies A @ [1, 2, 3] == 0 identically (exact 1D soft-CBF equality).
        q_mat = jnp.zeros((3, 3), dtype=jnp.float64).at[0, 0].set(1.0)
        lin = jnp.array([-2.0, 0.0, 10.0], dtype=jnp.float64)
        a_mat = jnp.array([[1.0, 1.0, -1.0]], dtype=jnp.float64)
        b_vec = jnp.array([1.0], dtype=jnp.float64)
        lower = jnp.array([-jnp.inf, 0.0, 0.0], dtype=jnp.float64)
        upper = jnp.array([jnp.inf, jnp.inf, jnp.inf], dtype=jnp.float64)

        sol = solve_qp(
            QuadraticProgram(
                quadratic=q_mat,
                linear=lin,
                eq_matrix=a_mat,
                eq_rhs=b_vec,
                lower=lower,
                upper=upper,
            ),
            _pdhg_method(kkt_reg=0.0, polish=False),
        )
        assert bool(is_successful(sol.status))
        accuracy.assert_forward_error(
            sol.fields["primal"],
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64),
            condition=10.0,
            what="PDHG primal for A=[[1, 1, -1]] without polish",
        )

        # Symmetric rank-1 Hessian Q = v v^T with v = [1, 1, -1] also annihilates [1, 2, 3].
        v = jnp.array([1.0, 1.0, -1.0], dtype=jnp.float64)
        q_null = jnp.outer(v, v)
        a_empty, b_empty = _empty_eq(3)
        sol_q = solve_qp(
            QuadraticProgram(
                quadratic=q_null,
                linear=jnp.array([0.0, 0.0, 0.0], dtype=jnp.float64),
                eq_matrix=a_empty,
                eq_rhs=b_empty,
                lower=jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64),
                upper=jnp.array([2.0, 2.0, 2.0], dtype=jnp.float64),
            ),
            _pdhg_method(polish=False),
        )
        assert bool(is_successful(sol_q.status))
        assert float(jnp.abs(jnp.dot(v, sol_q.fields["primal"]))) <= 1e-5


def test_pdhg_spectral_norm_and_solve_on_seed_orthogonal_matrix() -> None:
    """Gaussian power iteration estimates ||A||_2 within _NORM_REL_ERROR and PDHG converges."""
    a_np = np.array([[0.0, 2.0], [1.2, 0.0], [-1.8, 0.0]], dtype=np.float64)
    true_norm = float(np.linalg.norm(a_np, 2))
    q_np = a_np.T @ a_np
    true_q_norm = float(np.linalg.norm(q_np, 2))

    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        for dtype in (jnp.float32, jnp.float64):
            a_mat = jnp.asarray(a_np, dtype=dtype)
            est = float(_estimate_matrix_norm(a_mat))
            rel_err = abs(est - true_norm) / true_norm
            assert rel_err <= _NORM_REL_ERROR, (
                f"dtype={dtype}: est={est}, true={true_norm}, rel_err={rel_err}"
            )
            q_mat = jnp.asarray(q_np, dtype=dtype)
            q_est = float(_estimate_symmetric_norm(q_mat))
            q_rel_err = abs(q_est - true_q_norm) / true_q_norm
            assert q_rel_err <= _NORM_REL_ERROR, (
                f"dtype={dtype}: q_est={q_est}, true={true_q_norm}, rel_err={q_rel_err}"
            )

        # Solve a feasible equality-constrained QP with eq_matrix = A (exact solution x* = [1, 1]):
        # A @ [1, 1] = [2.0, 1.2, -1.8].
        a_f64 = jnp.asarray(a_np, dtype=jnp.float64)
        b_f64 = jnp.array([2.0, 1.2, -1.8], dtype=jnp.float64)
        prob = QuadraticProgram(
            quadratic=jnp.eye(2, dtype=jnp.float64),
            linear=jnp.zeros(2, dtype=jnp.float64),
            eq_matrix=a_f64,
            eq_rhs=b_f64,
            lower=jnp.full(2, -10.0, dtype=jnp.float64),
            upper=jnp.full(2, 10.0, dtype=jnp.float64),
        )
        sol = solve_qp(prob, _pdhg_method(kkt_reg=0.0, polish=False, use_ruiz=False))
        assert bool(is_successful(sol.status))
        accuracy.assert_forward_error(
            sol.fields["primal"],
            jnp.array([1.0, 1.0], dtype=jnp.float64),
            condition=float(np.linalg.cond(a_np)),
            what="PDHG primal for seed-orthogonal A=[[0,2],[1.2,0],[-1.8,0]]",
        )
