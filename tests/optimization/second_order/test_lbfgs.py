"""Tests for pure-JAX matrix-free LBFGSSolver and create_lbfgs_solver."""

from __future__ import annotations

import functools
from collections.abc import Callable  # noqa: TC003

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import Status
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error
from tests.core.solver._import_isolation import assert_allowed_imports
from tests.unrolled_differentiation_support import unrolled_fd_defect_check

import opifex.optimization.second_order.lbfgs as lbfgs_mod
from opifex.core.solver import (
    dense_tangent_solve,
    DirectAdjoint,
    gmres_tangent_solve,
    ImplicitAdjoint,
    lsmr_tangent_solve,
    RecursiveCheckpointAdjoint,
    solve,
)
from opifex.optimization.second_order import (
    create_lbfgs_solver,
    LBFGSConfig,
    LBFGSSolver,
    OptimizationProblem,
)


_LAPACK_C = 30.0


class TestLBFGSSolver:
    """Numerical accuracy, AD modes, transform compatibility, and validation for LBFGSSolver."""

    def test_factory_validation_and_import_isolation(self) -> None:
        """LBFGSSolver validates static options and keeps a clean import graph."""
        allowed_roots = {
            "__future__",
            "collections",
            "flax",
            "jax",
            "opifex",
            "substrax",
            "typing",
        }
        assert_allowed_imports(lbfgs_mod, allowed_roots)

        default_solver = create_lbfgs_solver()
        assert isinstance(default_solver, LBFGSSolver)
        assert isinstance(default_solver.adjoint, ImplicitAdjoint)
        assert default_solver.adjoint.linear_solver is lsmr_tangent_solve

        custom_solver = create_lbfgs_solver(
            LBFGSConfig(memory_size=7, max_iterations=40, tolerance=1e-5),
            adjoint=DirectAdjoint(),
        )
        assert custom_solver.memory_size == 7
        assert custom_solver.max_iterations == 40
        assert isinstance(custom_solver.adjoint, DirectAdjoint)

        prob = OptimizationProblem(
            objective_fn=lambda x: jnp.sum(x**2),
            initial_params=jnp.ones(2),
        )
        with pytest.raises(ValueError, match="memory_size"):
            solve(prob, LBFGSSolver(memory_size=0))
        with pytest.raises(ValueError, match="max_iterations"):
            solve(prob, LBFGSSolver(max_iterations=0))
        with pytest.raises(ValueError, match="rtol"):
            solve(prob, LBFGSSolver(rtol=0.0))
        with pytest.raises(ValueError, match="gtol"):
            solve(prob, LBFGSSolver(gtol=0.0))
        with pytest.raises(TypeError, match="adjoint"):
            solve(prob, LBFGSSolver(adjoint="invalid"))  # type: ignore[arg-type]

    def test_minimizes_quadratic_and_rosenbrock_in_float64(self) -> None:
        """LBFGSSolver recovers exact minimizers on quadratic and Rosenbrock within LAPACK bounds."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            solver = LBFGSSolver(
                memory_size=10,
                max_iterations=250,
                rtol=4.0 * u_64,
                atol=4.0 * u_64,
            )

            # High-dimensional separable quadratic verifying matrix-free O(m N) scaling
            dim = 64
            diag_a = jnp.linspace(1.0, 8.0, dim, dtype=jnp.float64)
            target = jnp.linspace(-2.0, 2.5, dim, dtype=jnp.float64)
            sol_q = solver.minimise(
                lambda x: 0.5 * jnp.sum(diag_a * (x - target) ** 2),
                jnp.zeros(dim, dtype=jnp.float64),
            )
            assert int(sol_q.status) == int(Status.SUCCESS)
            assert_forward_error(
                sol_q.fields["params"],
                target,
                condition=8.0,
                what="L-BFGS 64D quadratic primal",
            )

            # Non-convex Rosenbrock function
            rosen_fn = lambda u: (1.0 - u[0]) ** 2 + 100.0 * (u[1] - u[0] ** 2) ** 2
            sol_r = solver.minimise(rosen_fn, jnp.array([-1.2, 1.0], dtype=jnp.float64))
            assert int(sol_r.status) == int(Status.SUCCESS)
            hess_r = np.array([[802.0, -400.0], [-400.0, 200.0]], dtype=np.float64)
            cond_r = float(np.linalg.cond(hess_r, 1))
            assert_forward_error(
                sol_r.fields["params"],
                np.ones(2, dtype=np.float64),
                condition=cond_r,
                what="L-BFGS Rosenbrock primal",
            )

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    @pytest.mark.parametrize("tangent_kind", ["lsmr", "gmres", "dense"])
    def test_implicit_differentiation_matches_exact_ift_across_tangent_solvers(
        self,
        dtype: jnp.dtype,
        tangent_kind: str,
    ) -> None:
        """ImplicitAdjoint matches analytical IFT in jacfwd and jacrev across all tangent solvers."""
        with jax.enable_x64(dtype == jnp.float64):
            u_round = 0.5 * float(jnp.finfo(dtype).eps)
            if tangent_kind == "lsmr":
                lin_solver = functools.partial(lsmr_tangent_solve, rtol=4.0 * u_round)
            elif tangent_kind == "gmres":
                lin_solver = functools.partial(gmres_tangent_solve, rtol=4.0 * u_round)
            else:
                lin_solver = dense_tangent_solve

            solver = LBFGSSolver(
                memory_size=8,
                max_iterations=200,
                rtol=4.0 * u_round,
                atol=4.0 * u_round,
                adjoint=ImplicitAdjoint(linear_solver=lin_solver),
            )
            a_w = jnp.array([1.0, 2.5, 4.0, 1.5], dtype=dtype)
            c0 = jnp.array([1.3, -2.1, 0.7, -3.4], dtype=dtype)
            x0 = jnp.zeros_like(c0)

            def quartic(x: jax.Array, c: jax.Array) -> jax.Array:
                u = jnp.asarray(1.1, dtype=dtype) * x - c
                return jnp.sum(a_w * (u * u)) + jnp.asarray(0.01, dtype=dtype) * jnp.sum(
                    (u * u) ** 2
                )

            sol_fn = lambda c: solver.minimise(quartic, x0, args=c).fields["params"]
            sol = solver.minimise(quartic, x0, args=c0)
            assert int(sol.status) == int(Status.SUCCESS)

            exact_x = np.asarray(c0, dtype=np.float64) / 1.1
            exact_j = np.eye(4, dtype=np.float64) / 1.1
            assert_forward_error(
                sol.fields["params"], exact_x, condition=4.0, what=f"LBFGS primal ({tangent_kind})"
            )
            jac_rev = jax.jit(jax.jacrev(sol_fn))(c0)
            jac_fwd = jax.jit(jax.jacfwd(sol_fn))(c0)
            assert_forward_error(
                jac_rev, exact_j, condition=4.0, what=f"LBFGS jacrev ({tangent_kind})"
            )
            assert_forward_error(
                jac_fwd, exact_j, condition=4.0, what=f"LBFGS jacfwd ({tangent_kind})"
            )

    def test_direct_and_recursive_checkpoint_adjoints(self) -> None:
        """DirectAdjoint supports both jacfwd/jacrev; RecursiveCheckpointAdjoint supports jacrev."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            q_mat = jnp.array([[4.0, 1.0], [1.0, 2.0]], dtype=jnp.float64)
            b_tgt = jnp.array([1.5, -0.8], dtype=jnp.float64)

            def make_solver_fn(
                adjoint: DirectAdjoint | RecursiveCheckpointAdjoint,
            ) -> Callable[[jax.Array], jax.Array]:
                solver = LBFGSSolver(
                    memory_size=6,
                    max_iterations=25,
                    rtol=1e-11,
                    atol=1e-11,
                    adjoint=adjoint,
                )
                return lambda b: solver.minimise(
                    lambda x, rhs: 0.5 * jnp.dot(x, q_mat @ x) - jnp.dot(rhs, x),
                    jnp.zeros(2, dtype=jnp.float64),
                    args=b,
                ).fields["params"]

            # RecursiveCheckpointAdjoint: reverse mode accurate, forward mode refused
            fn_ckpt = make_solver_fn(RecursiveCheckpointAdjoint())
            jac_ckpt_rev = jax.jit(jax.jacrev(fn_ckpt))(b_tgt)
            assert bool(jnp.all(jnp.isfinite(jac_ckpt_rev)))
            assert unrolled_fd_defect_check(fn_ckpt, b_tgt, jac_ckpt_rev, u_64) < _LAPACK_C
            with pytest.raises(TypeError, match="custom_vjp"):
                jax.jacfwd(fn_ckpt)(b_tgt)

            # DirectAdjoint: both forward and reverse mode accurate
            fn_direct = make_solver_fn(DirectAdjoint())
            jac_dir_rev = jax.jit(jax.jacrev(fn_direct))(b_tgt)
            jac_dir_fwd = jax.jit(jax.jacfwd(fn_direct))(b_tgt)
            assert bool(jnp.all(jnp.isfinite(jac_dir_rev)))
            assert bool(jnp.all(jnp.isfinite(jac_dir_fwd)))
            assert unrolled_fd_defect_check(fn_direct, b_tgt, jac_dir_rev, u_64) < _LAPACK_C
            assert unrolled_fd_defect_check(fn_direct, b_tgt, jac_dir_fwd, u_64) < _LAPACK_C

    def test_gtol_starved_unconverged_poisons_ift_and_vmap_jit_compile_once(self) -> None:
        """Starved solves return MAX_ITERS + NaN tangents; jit+vmap traces once."""
        starved = LBFGSSolver(
            memory_size=5,
            max_iterations=1,
            gtol=1e-12,
            adjoint=ImplicitAdjoint(linear_solver=dense_tangent_solve),
        )
        x0 = jnp.array([-1.2, 1.0], dtype=jnp.float32)
        t_val = jnp.float32(1.0)
        obj = lambda u, th: (th - u[0]) ** 2 + 50.0 * (u[1] - u[0] ** 2) ** 2

        sol = starved.minimise(obj, x0, args=t_val)
        assert int(sol.status) == int(Status.MAX_ITERS)
        assert bool(jnp.all(jnp.isfinite(sol.fields["params"])))
        assert bool(
            jnp.isnan(
                jax.grad(lambda th: jnp.sum(starved.minimise(obj, x0, args=th).fields["params"]))(
                    t_val
                )
            )
        )
        assert bool(
            jnp.isnan(
                jax.jacfwd(lambda th: jnp.sum(starved.minimise(obj, x0, args=th).fields["params"]))(
                    t_val
                )
            )
        )

        # Single-trace verification under jit + vmap with structured pytree params
        solver = LBFGSSolver(memory_size=5, max_iterations=40, rtol=1e-5, atol=1e-5)

        def solve_one(tgt: jax.Array) -> jax.Array:
            init_tree = {"a": jnp.zeros((2,), dtype=jnp.float32), "b": jnp.float32(0.0)}
            res = solver.minimise(
                lambda p, t: 0.5 * jnp.sum((p["a"] - t[:2]) ** 2) + 0.5 * (p["b"] - t[2]) ** 2,
                init_tree,
                args=tgt,
            )
            return jnp.concatenate([res.fields["params"]["a"], res.fields["params"]["b"][None]])

        counter = TraceCounter()
        batched_solve = jax.jit(counter.wrap(jax.vmap(solve_one)))

        batch_a = jnp.array([[1.0, -2.0, 3.0], [-1.5, 0.5, 2.0]], dtype=jnp.float32)
        batch_b = jnp.array([[2.0, 1.0, -1.0], [0.5, -0.5, 1.5]], dtype=jnp.float32)
        with counter.expect(new_traces=1):
            out_a = batched_solve(batch_a)
        with counter.expect(new_traces=0):
            out_b = batched_solve(batch_b)
        assert_forward_error(out_a, batch_a, condition=1.0, what="LBFGS vmap batch A")
        assert_forward_error(out_b, batch_b, condition=1.0, what="LBFGS vmap batch B")

    def test_step0_stationary_warm_start_and_nonfinite(self) -> None:
        """Step-0 warm starts succeed in 0 steps and NaN step-0 fails fast."""
        solver = LBFGSSolver(memory_size=5, max_iterations=40, rtol=1e-6, atol=1e-6)
        target = jnp.array([1.5, -2.0], dtype=jnp.float32)

        # Warm-start at exact stationary point x0 = target: 0 iterations, Status.SUCCESS, exact AD.
        def solve_from(x_init: jax.Array, tgt: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            sol = solver.minimise(lambda x, c: 0.5 * jnp.sum((x - c) ** 2), x_init, args=tgt)
            return sol.fields["params"], sol.status, sol.stats["num_iterations"]

        # Mixed vmap batch: lane 0 already at target (0 steps), lane 1 far from target.
        inits = jnp.stack([target, jnp.zeros_like(target)])
        tgts = jnp.stack([target, target])
        params_b, status_b, steps_b = jax.jit(jax.vmap(solve_from))(inits, tgts)
        assert int(status_b[0]) == int(Status.SUCCESS)
        assert int(steps_b[0]) == 0
        assert int(status_b[1]) == int(Status.SUCCESS)
        assert int(steps_b[1]) >= 1
        assert_forward_error(params_b[0], target, condition=1.0, what="warm-start lane 0")
        assert_forward_error(params_b[1], target, condition=1.0, what="cold-start lane 1")

        # Exact IFT derivative when warm-started at x0 == x*.
        jac_warm = jax.jacfwd(
            lambda c: solver.minimise(
                lambda x, t: 0.5 * jnp.sum((x - t) ** 2), target, args=c
            ).fields["params"]
        )(target)
        assert_forward_error(jac_warm, jnp.eye(2), condition=1.0, what="warm-start IFT jacfwd")

        # Non-finite step 0 returns Status.NONFINITE in 0 steps.
        sol_nan = solver.minimise(
            lambda x: jnp.sum(x**2), jnp.array([jnp.nan, 0.0], dtype=jnp.float32)
        )
        assert int(sol_nan.status) == int(Status.NONFINITE)
        assert int(sol_nan.stats["num_iterations"]) == 0

    def test_stalled_termination_shift_invariance_and_mixed_vmap_eval_count(self) -> None:
        """Unreachable float32 tolerances report STALLED; achievable rtol succeeds; vmap avoids re-evals."""
        from substrax.solver import is_successful

        target = jnp.array([1.5, -2.0], dtype=jnp.float32)

        def aniso_quartic(x: jax.Array) -> jax.Array:
            return (
                jnp.float32(0.5e7) * x[0] ** 2
                + jnp.float32(0.5) * x[1] ** 2
                + jnp.float32(0.25) * x[1] ** 4
            )

        # Unreachable float32 tolerance reports Status.STALLED (never STALLED_SUCCESS).
        tight_f32 = LBFGSSolver(memory_size=5, max_iterations=40, rtol=1e-12, atol=1e-12)
        sol_stall = tight_f32.minimise(
            aniso_quartic,
            jnp.array([5e-6, 100.0], dtype=jnp.float32),
        )
        assert not bool(is_successful(sol_stall.status))
        assert int(sol_stall.status) == int(Status.STALLED)

        # Float32-achievable rtol (grad0_inf ~ 1e6 => threshold ~ 1e-4 > 6.3e-5 floor) succeeds.
        achievable_f32 = LBFGSSolver(memory_size=5, max_iterations=40, rtol=1e-10, atol=1e-5)
        sol_ok = achievable_f32.minimise(
            aniso_quartic,
            jnp.array([5e-6, 100.0], dtype=jnp.float32),
        )
        assert bool(is_successful(sol_ok.status))
        assert int(sol_ok.status) == int(Status.SUCCESS)
        assert float(jnp.max(jnp.abs(sol_ok.fields["params"]))) < 1e-3

        # Negative control (shift invariance): a genuine non-stationary stall with a large
        # constant offset (+1e8) must still report Status.STALLED and poison IFT tangents.
        stiff_solver = LBFGSSolver(memory_size=5, max_iterations=20, rtol=1e-6, atol=1e-6)
        x_stiff0 = jnp.array([5e-5, 2.0], dtype=jnp.float32)
        c_stiff0 = jnp.zeros((2,), dtype=jnp.float32)

        def shifted_stiff(x: jax.Array, c: jax.Array) -> jax.Array:
            return (
                jnp.float32(1e8)
                + jnp.float32(0.5e7) * (x[0] - c[0]) ** 2
                + jnp.float32(0.5) * (x[1] - c[1]) ** 2
                + jnp.float32(0.25) * x[1] ** 4
                - x[1] * c[1]
            )

        sol_stiff = stiff_solver.minimise(shifted_stiff, x_stiff0, args=c_stiff0)
        assert int(sol_stiff.status) == int(Status.STALLED)
        assert not bool(is_successful(sol_stiff.status))
        jac_stiff = jax.jacfwd(
            lambda c: stiff_solver.minimise(shifted_stiff, x_stiff0, args=c).fields["params"]
        )(c_stiff0)
        assert bool(jnp.all(jnp.isnan(jac_stiff)))

        # Mixed vmap batch with a warm-started lane must not re-evaluate step-0 val_and_grad
        # on subsequent iterations (same batched evaluation count as both-cold).
        eval_counts: list[int] = [0]

        def count_eval(val: jax.Array) -> jax.Array:
            jax.debug.callback(lambda _: eval_counts.__setitem__(0, eval_counts[0] + 1), val)
            return val

        def quartic_counted(x: jax.Array, c: jax.Array) -> jax.Array:
            u = x - c
            return count_eval(jnp.float32(0.5) * jnp.sum(u**2) + jnp.float32(0.25) * jnp.sum(u**4))

        q_solver = LBFGSSolver(memory_size=5, max_iterations=30, rtol=1e-5, atol=1e-5)
        batched_q = jax.jit(jax.vmap(lambda x0, c: q_solver.minimise(quartic_counted, x0, args=c)))
        c_pair = jnp.stack([target, target])
        eval_counts[0] = 0
        res_cold = batched_q(jnp.stack([jnp.zeros_like(target), jnp.zeros_like(target)]), c_pair)
        jax.block_until_ready(res_cold.fields["params"])
        cold_evals = eval_counts[0]
        eval_counts[0] = 0
        res_mixed = batched_q(jnp.stack([target, jnp.zeros_like(target)]), c_pair)
        jax.block_until_ready(res_mixed.fields["params"])
        mixed_evals = eval_counts[0]
        assert int(res_mixed.stats["num_iterations"][0]) == 0
        assert int(res_mixed.stats["num_iterations"][1]) >= 2
        assert mixed_evals <= cold_evals
