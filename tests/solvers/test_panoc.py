"""Tests for clean-room matrix-free PANOC+ and Safeguarded Augmented Lagrangian solvers."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import is_successful, Status
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.compiles import expect_compiles

from opifex.core.solver import (
    ImplicitAdjoint,
    lsmr_tangent_solve,
    RecursiveCheckpointAdjoint,
    solve,
)
from opifex.solvers import (
    augmented_lagrangian,
    AugmentedLagrangian,
    CompositeOptimizationProblem,
    ConstrainedOptimizationProblem,
    panoc_plus,
    PANOCPlus,
)


class TestPANOCPlus:
    """Verify PANOC+ convergence, box-constrained optimality, and implicit/unrolled AD."""

    def test_box_constrained_quadratic_optimality_and_implicit_jacfwd_jacrev(self) -> None:
        """PANOC+ solves box-constrained quadratic and matches exact jacfwd == jacrev."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # min 0.5 * (x - target)^T Q (x - target) s.t. lo <= x <= hi
            q_mat = jnp.array(
                [[3.0, 0.5, 0.0], [0.5, 2.0, 0.25], [0.0, 0.25, 4.0]], dtype=jnp.float64
            )
            lo = jnp.array([-0.5, -10.0, -10.0], dtype=jnp.float64)
            hi = jnp.array([0.5, 10.0, 10.0], dtype=jnp.float64)

            def smooth_fn(x: jax.Array, target: jax.Array) -> jax.Array:
                diff = x - target
                return jnp.asarray(0.5, dtype=x.dtype) * jnp.dot(diff, q_mat @ diff)

            def prox_box(x: jax.Array, _step: jax.Array) -> jax.Array:
                return jnp.clip(x, lo, hi)

            eps64 = float(jnp.finfo(jnp.float64).eps)
            method = PANOCPlus(
                max_iterations=250,
                tol=1e-14,
                eps_f=eps64,
                initial_step=1.0,
                lbfgs_memory=5,
                adjoint=ImplicitAdjoint(linear_solver=lsmr_tangent_solve),
            )

            @jax.jit
            def solve_for_target(target: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                prob = CompositeOptimizationProblem(
                    smooth_fn=smooth_fn,
                    prox_fn=prox_box,
                    initial_params=jnp.zeros((3,), dtype=jnp.float64),
                    args=target,
                )
                sol = solve(prob, method)
                return sol.fields["params"], sol.status, sol.stats["num_iterations"]

            # Active coordinate 0 at upper bound x_0 = 0.5; coordinates 1, 2 interior.
            target_act = jnp.array([2.0, -1.0, 0.4], dtype=jnp.float64)
            x_opt, status, iters = solve_for_target(target_act)
            assert bool(is_successful(status))
            assert int(iters) >= 2
            # Second call with different target must not recompile.
            target_scaled = target_act * jnp.asarray(0.9, dtype=jnp.float64)
            with expect_compiles(0):
                _ = solve_for_target(target_scaled)

            # Analytic optimum with x_0 = 0.5 fixed: Q_FF (x_F - t_F) + Q_F0 (0.5 - t_0) = 0.
            q_np = np.asarray(q_mat)
            t_np = np.asarray(target_act)
            q_ff = q_np[1:, 1:]
            x_f_exact = t_np[1:] - np.linalg.solve(q_ff, q_np[1:, 0] * (0.5 - t_np[0]))
            x_exact = np.array([0.5, x_f_exact[0], x_f_exact[1]], dtype=np.float64)
            cond_q = float(np.linalg.cond(q_ff, 1))

            assert_forward_error(
                x_opt,
                jnp.asarray(x_exact, dtype=jnp.float64),
                condition=cond_q,
                what="PANOC+ x*",
            )

            # Exact Jacobian dx*/d(target): row 0 is 0; rows 1..2 are [-Q_FF^-1 Q_F0, I_2].
            jac_exact = np.zeros((3, 3), dtype=np.float64)
            jac_exact[1:, 0] = np.linalg.solve(q_ff, q_np[1:, 0])
            jac_exact[1:, 1:] = np.eye(2)

            j_rev = jax.jacrev(lambda t: solve_for_target(t)[0])(target_act)
            j_fwd = jax.jacfwd(lambda t: solve_for_target(t)[0])(target_act)
            assert_forward_error(
                j_rev,
                jnp.asarray(jac_exact, dtype=jnp.float64),
                condition=cond_q,
                what="PANOC+ jacrev",
            )
            assert_forward_error(
                j_fwd,
                jnp.asarray(jac_exact, dtype=jnp.float64),
                condition=cond_q,
                what="PANOC+ jacfwd",
            )

            # Warm-start at exact optimum verifies 0 iterations and exact Jacobian.
            prob_warm = CompositeOptimizationProblem(
                smooth_fn=smooth_fn,
                prox_fn=prox_box,
                initial_params=jnp.asarray(x_exact, dtype=jnp.float64),
                args=target_act,
            )
            sol_warm = panoc_plus(prob_warm, max_iterations=50, tol=1e-14)
            assert bool(is_successful(sol_warm.status))
            assert int(sol_warm.stats["num_iterations"]) == 0

    def test_panoc_plus_l1_regularized_quadratic_with_nonsmooth_fn(self) -> None:
        """PANOC+ converges to exact L1-regularized optimum when nonsmooth_fn is provided."""
        from opifex.solvers.proximal_gradient import prox_l1

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            lam = jnp.asarray(0.5, dtype=jnp.float64)
            target = jnp.array([2.0, -0.2, -1.5, 0.4], dtype=jnp.float64)
            # min 0.5 ||x - target||^2 + lam ||x||_1 -> exact soft-thresholding solution.
            x_exact = jnp.array([1.5, 0.0, -1.0, 0.0], dtype=jnp.float64)
            prob = CompositeOptimizationProblem(
                smooth_fn=lambda x: jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - target) ** 2),
                prox_fn=lambda x, step: prox_l1(x, step * lam),
                nonsmooth_fn=lambda x: lam * jnp.sum(jnp.abs(x)),
                initial_params=jnp.zeros((4,), dtype=jnp.float64),
            )
            sol = panoc_plus(prob, max_iterations=200, tol=1e-14)
            assert bool(is_successful(sol.status))
            assert_forward_error(
                sol.fields["params"],
                x_exact,
                condition=4.0,
                what="PANOC+ L1 nonsmooth_fn optimum",
            )
            # Unary nonsmooth_fn(x) also works when problem.args is provided, and binary
            # nonsmooth_fn(x, args) works in AugmentedLagrangian too.
            prob_with_args = CompositeOptimizationProblem(
                smooth_fn=lambda x, t: jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - t) ** 2),
                prox_fn=lambda x, step: prox_l1(x, step * lam),
                nonsmooth_fn=lambda x: lam * jnp.sum(jnp.abs(x)),
                initial_params=jnp.zeros((4,), dtype=jnp.float64),
                args=target,
            )
            sol_args = panoc_plus(prob_with_args, max_iterations=200, tol=1e-14)
            assert bool(is_successful(sol_args.status))
            assert_forward_error(
                sol_args.fields["params"],
                x_exact,
                condition=4.0,
                what="PANOC+ unary nonsmooth_fn with args",
            )
            prob_al_bin = ConstrainedOptimizationProblem(
                smooth_fn=lambda x, d: (
                    jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - d["target"]) ** 2)
                ),
                constraint_fn=lambda x, d: jnp.atleast_1d(jnp.sum(x) - d["rhs"]),
                prox_fn=lambda x, step, d: prox_l1(x, step * d["lam"]),
                nonsmooth_fn=lambda x, d: d["lam"] * jnp.sum(jnp.abs(x)),
                initial_params=jnp.zeros((4,), dtype=jnp.float64),
                args={
                    "target": target,
                    "lam": lam,
                    "rhs": jnp.asarray(10.0, dtype=jnp.float64),
                },
            )
            sol_al_bin = augmented_lagrangian(
                prob_al_bin, max_outer_iterations=10, tol=1e-13, constraint_tol=1e-13
            )
            assert bool(is_successful(sol_al_bin.status))
            assert_forward_error(
                sol_al_bin.fields["params"],
                x_exact,
                condition=4.0,
                what="ALM binary nonsmooth_fn with args",
            )

    def test_unrolled_recursive_checkpoint_adjoint_and_unconverged_nan_guard(self) -> None:
        """RecursiveCheckpointAdjoint differentiates PANOC+; unconverged solves poison tangents."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):

            def solve_unrolled(target: jax.Array) -> jax.Array:
                prob = CompositeOptimizationProblem(
                    smooth_fn=lambda x, t: jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - t) ** 2),
                    prox_fn=lambda x, _s: jnp.clip(x, -1.0, 1.0),
                    initial_params=jnp.zeros((2,), dtype=jnp.float64),
                    args=target,
                )
                sol = solve(
                    prob,
                    PANOCPlus(
                        max_iterations=40,
                        tol=1e-12,
                        adjoint=RecursiveCheckpointAdjoint(),
                    ),
                )
                return sol.fields["params"]

            target = jnp.array([0.4, -0.3], dtype=jnp.float64)
            j_rev = jax.jacrev(solve_unrolled)(target)
            assert_forward_error(
                j_rev, jnp.eye(2, dtype=jnp.float64), condition=10.0, what="PANOC+ unrolled jacrev"
            )

        # Unconverged solve (max_iterations=1, tight tol) returns MAX_ITERS and NaN tangents.
        def solve_underbudget(target: jax.Array) -> jax.Array:
            prob = CompositeOptimizationProblem(
                smooth_fn=lambda x, t: (
                    jnp.asarray(0.5, dtype=x.dtype)
                    * jnp.sum(jnp.array([1.0, 50.0], dtype=x.dtype) * (x - t) ** 2)
                ),
                prox_fn=lambda x, _s: x,
                initial_params=jnp.zeros((2,), dtype=jnp.float64),
                args=target,
            )
            return solve(prob, PANOCPlus(max_iterations=1, tol=1e-14)).fields["params"]

        with jax.enable_x64(True):
            t_in = jnp.array([5.0, -5.0], dtype=jnp.float64)
            prob_check = CompositeOptimizationProblem(
                smooth_fn=lambda x, t: (
                    jnp.asarray(0.5, dtype=x.dtype)
                    * jnp.sum(jnp.array([1.0, 50.0], dtype=x.dtype) * (x - t) ** 2)
                ),
                prox_fn=lambda x, _s: x,
                initial_params=jnp.zeros((2,), dtype=jnp.float64),
                args=t_in,
            )
            sol_bad = solve(prob_check, PANOCPlus(max_iterations=1, tol=1e-14))
            assert int(sol_bad.status) == int(Status.MAX_ITERS)
            j_bad = jax.jacrev(solve_underbudget)(t_in)
            assert bool(jnp.all(jnp.isnan(j_bad)))


class TestAugmentedLagrangian:
    """Verify Safeguarded ALM + PANOC+ on equality, inequality, and PyTree constraints + AD."""

    def test_equality_and_inequality_constrained_nlp_with_implicit_jacfwd_jacrev(self) -> None:
        """ALM solves min 0.5||x - c||^2 s.t. a^T x <= b and matches exact KKT + sensitivities."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            a_vec = jnp.array([1.0, 2.0, -1.0], dtype=jnp.float64)
            a_norm_sq = float(jnp.dot(a_vec, a_vec))  # 6.0

            def smooth_fn(x: jax.Array, params: tuple[jax.Array, jax.Array]) -> jax.Array:
                center, _ = params
                return jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - center) ** 2)

            def ineq_fn(x: jax.Array, params: tuple[jax.Array, jax.Array]) -> jax.Array:
                _, rhs = params
                return jnp.atleast_1d(jnp.dot(a_vec, x) - rhs)

            method = AugmentedLagrangian(
                max_outer_iterations=40,
                max_inner_iterations=200,
                tol=1e-14,
                constraint_tol=1e-14,
                initial_penalty=10.0,
                adjoint=ImplicitAdjoint(linear_solver=partial(lsmr_tangent_solve, rtol=1e-15)),
            )

            @jax.jit
            def solve_halfspace(
                center: jax.Array, rhs: jax.Array
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                prob = ConstrainedOptimizationProblem(
                    smooth_fn=smooth_fn,
                    constraint_fn=ineq_fn,
                    initial_params=jnp.zeros((3,), dtype=jnp.float64),
                    args=(center, rhs),
                )
                sol = solve(prob, method)
                return sol.fields["params"], sol.fields["duals"], sol.status

            # Violated halfspace: a^T center = 3 + 4 - (-1) = 8 > rhs = 2.
            c_in = jnp.array([3.0, 2.0, -1.0], dtype=jnp.float64)
            rhs_in = jnp.asarray(2.0, dtype=jnp.float64)
            x_opt, y_opt, status = solve_halfspace(c_in, rhs_in)
            assert bool(is_successful(status))

            # Closed-form: lam* = (a^T c - b) / ||a||^2 = 1.0, x* = c - lam* a = [2, 0, 0].
            # KKT matrix [[I, a], [a^T, 0]] has 1-norm condition number ~ 8.
            kkt_mat = np.block(
                [
                    [np.eye(3), np.asarray(a_vec)[:, None]],
                    [np.asarray(a_vec)[None, :], np.zeros((1, 1))],
                ]
            )
            cond_kkt = float(np.linalg.cond(kkt_mat, 1))
            lam_exact = (jnp.dot(a_vec, c_in) - rhs_in) / jnp.asarray(a_norm_sq, dtype=jnp.float64)
            x_exact = c_in - lam_exact * a_vec
            assert_forward_error(x_opt, x_exact, condition=cond_kkt, what="ALM active halfspace x*")
            assert_forward_error(
                y_opt,
                jnp.atleast_1d(lam_exact),
                condition=cond_kkt,
                what="ALM active halfspace dual",
            )

            # Exact dx*/dc = I - a a^T / ||a||^2 and dx*/db = a / ||a||^2.
            jac_c_exact = jnp.eye(3, dtype=jnp.float64) - jnp.outer(a_vec, a_vec) / a_norm_sq
            jac_b_exact = a_vec / a_norm_sq
            j_rev_c, j_rev_b = jax.jacrev(lambda c, b: solve_halfspace(c, b)[0], argnums=(0, 1))(
                c_in, rhs_in
            )
            j_fwd_c, j_fwd_b = jax.jacfwd(lambda c, b: solve_halfspace(c, b)[0], argnums=(0, 1))(
                c_in, rhs_in
            )
            assert_forward_error(j_rev_c, jac_c_exact, condition=cond_kkt, what="ALM jacrev dx*/dc")
            assert_forward_error(j_fwd_c, jac_c_exact, condition=cond_kkt, what="ALM jacfwd dx*/dc")
            assert_forward_error(j_rev_b, jac_b_exact, condition=cond_kkt, what="ALM jacrev dx*/db")
            assert_forward_error(j_fwd_b, jac_b_exact, condition=cond_kkt, what="ALM jacfwd dx*/db")

            # Inactive halfspace: a^T c = 8 <= rhs = 20 -> x* = c, y* = 0, dx*/dc = I, dx*/db = 0.
            rhs_inact = jnp.asarray(20.0, dtype=jnp.float64)
            x_inact, y_inact, st_inact = solve_halfspace(c_in, rhs_inact)
            assert bool(is_successful(st_inact))
            assert_forward_error(x_inact, c_in, condition=2.0, what="ALM inactive halfspace x*")
            assert float(jnp.max(jnp.abs(y_inact))) <= 1e-14
            j_inact_c, j_inact_b = jax.jacrev(
                lambda c, b: solve_halfspace(c, b)[0], argnums=(0, 1)
            )(c_in, rhs_inact)
            assert_forward_error(
                j_inact_c, jnp.eye(3, dtype=jnp.float64), condition=2.0, what="ALM inactive dx*/dc"
            )
            assert float(jnp.max(jnp.abs(j_inact_b))) <= 1e-14

    def test_nonlinear_equality_constraint_and_validation_errors(self) -> None:
        """ALM solves nonlinear circle constraint ||x||^2 = 1 and validates configs."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # min 0.5 ||x - [3, 4]||^2 s.t. x_0^2 + x_1^2 - 1 = 0 -> x* = [3/5, 4/5].
            # KKT Hessian at x* = [0.6, 0.8], lam* = 2.0 is [[5 I_2, 2 x*], [2 x*^T, 0]].
            kkt_circle = np.array([[5.0, 0.0, 1.2], [0.0, 5.0, 1.6], [1.2, 1.6, 0.0]])
            cond_circle = float(np.linalg.cond(kkt_circle, 1))
            prob = ConstrainedOptimizationProblem(
                smooth_fn=lambda x: (
                    jnp.asarray(0.5, dtype=x.dtype)
                    * jnp.sum((x - jnp.array([3.0, 4.0], dtype=x.dtype)) ** 2)
                ),
                constraint_fn=lambda x: jnp.atleast_1d(jnp.sum(x**2) - jnp.ones((), dtype=x.dtype)),
                constraint_proj=jnp.zeros_like,
                initial_params=jnp.array([1.0, 1.0], dtype=jnp.float64),
            )
            sol = augmented_lagrangian(
                prob, max_outer_iterations=40, tol=1e-14, constraint_tol=1e-14
            )
            assert bool(is_successful(sol.status))
            assert_forward_error(
                sol.fields["params"],
                jnp.array([0.6, 0.8], dtype=jnp.float64),
                condition=cond_circle,
                what="nonlinear circle equality ALM",
            )
            # Decaying inner tolerance schedule eps_k = max(tol, eps_0 * decay^k) converges cleanly.
            sol_decay = AugmentedLagrangian(
                max_outer_iterations=40,
                tol=1e-13,
                constraint_tol=1e-13,
                initial_inner_tol=1e-2,
                inner_tol_decay=0.25,
                eps_f=float(jnp.finfo(jnp.float64).eps),
            ).solve(prob)
            assert bool(is_successful(sol_decay.status))
            assert_forward_error(
                sol_decay.fields["params"],
                jnp.array([0.6, 0.8], dtype=jnp.float64),
                condition=cond_circle,
                what="nonlinear circle equality ALM decaying inner tol",
            )

        with pytest.raises(ValueError, match="max_iterations"):
            PANOCPlus(max_iterations=0)._validate_configuration()
        with pytest.raises(ValueError, match="beta"):
            PANOCPlus(beta=1.5)._validate_configuration()
        with pytest.raises(ValueError, match="penalty_factor"):
            AugmentedLagrangian(penalty_factor=1.0)._validate_configuration()
        with pytest.raises(ValueError, match="penalty_theta"):
            AugmentedLagrangian(penalty_theta=1.0)._validate_configuration()
        with pytest.raises(TypeError, match="CompositeOptimizationProblem"):
            PANOCPlus().solve(prob)  # type: ignore[arg-type]
        bad_problem: Any = CompositeOptimizationProblem(
            smooth_fn=lambda x: jnp.sum(x**2),
            prox_fn=lambda x, _s: x,
            initial_params=jnp.zeros((2,)),
        )
        with pytest.raises(TypeError, match="ConstrainedOptimizationProblem"):
            AugmentedLagrangian().solve(bad_problem)

    def test_value_and_constraints_fn_matches_separate_callbacks_and_implicit_ad(self) -> None:
        """Joint value_and_constraints_fn matches separate callbacks on primal, dual, and AD."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            a_vec = jnp.array([1.0, 2.0, -1.0], dtype=jnp.float64)
            c_in = jnp.array([3.0, 2.0, -1.0], dtype=jnp.float64)
            rhs_in = jnp.asarray(2.0, dtype=jnp.float64)
            separate_calls = 0

            def smooth_fn(x: jax.Array, params: tuple[jax.Array, jax.Array]) -> jax.Array:
                nonlocal separate_calls
                separate_calls += 1
                center, _ = params
                return jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - center) ** 2)

            def ineq_fn(x: jax.Array, params: tuple[jax.Array, jax.Array]) -> jax.Array:
                _, rhs = params
                return jnp.atleast_1d(jnp.dot(a_vec, x) - rhs)

            def joint_fn(
                x: jax.Array, params: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, jax.Array]:
                center, rhs = params
                val = jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - center) ** 2)
                con = jnp.atleast_1d(jnp.dot(a_vec, x) - rhs)
                return val, con

            method = AugmentedLagrangian(
                max_outer_iterations=40,
                max_inner_iterations=200,
                tol=1e-14,
                constraint_tol=1e-14,
                initial_penalty=10.0,
                adjoint=ImplicitAdjoint(linear_solver=partial(lsmr_tangent_solve, rtol=1e-15)),
            )

            @jax.jit
            def solve_joint(center: jax.Array, rhs: jax.Array) -> jax.Array:
                prob = ConstrainedOptimizationProblem(
                    smooth_fn=smooth_fn,
                    constraint_fn=ineq_fn,
                    initial_params=jnp.zeros((3,), dtype=jnp.float64),
                    args=(center, rhs),
                    value_and_constraints_fn=joint_fn,
                )
                return solve(prob, method).fields["params"]

            x_joint = solve_joint(c_in, rhs_in)
            # Only the single final metrics["objective"] evaluation invokes smooth_fn during tracing.
            assert separate_calls == 1
            assert_forward_error(
                x_joint,
                jnp.array([2.0, 0.0, 0.0], dtype=jnp.float64),
                condition=10.0,
                what="ALM joint value_and_constraints_fn primal",
            )
            jac_c_exact = jnp.eye(3, dtype=jnp.float64) - jnp.outer(a_vec, a_vec) / 6.0
            assert_forward_error(
                jax.jacrev(solve_joint, argnums=0)(c_in, rhs_in),
                jac_c_exact,
                condition=10.0,
                what="ALM joint value_and_constraints_fn jacrev",
            )
