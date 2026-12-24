"""Tests for pure-JAX second-order optimization wrappers."""

import functools
from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from substrax.solver import Status
from substrax.testing import TraceCounter
from tests.core.solver._import_isolation import assert_allowed_imports
from tests.unrolled_differentiation_support import unrolled_fd_defect_check

import opifex.optimization.second_order._zoom_linesearch as zoom_ls_mod
import opifex.optimization.second_order.wrappers as wrappers_mod
from opifex.core.solver import (
    ImplicitAdjoint,
    lsmr_tangent_solve,
    RecursiveCheckpointAdjoint,
)
from opifex.core.solver.problem import solve
from opifex.optimization.second_order.config import (
    GaussNewtonConfig,
    LBFGSConfig,
    LinesearchType,
)
from opifex.optimization.second_order.wrappers import (
    BFGSSolver,
    create_bfgs_solver,
    create_gauss_newton_solver,
    create_lbfgs_optimizer,
    create_levenberg_marquardt_solver,
    OptimizationProblem,
)
from opifex.solvers.nonlinear_least_squares import (
    LevenbergMarquardt,
    NonlinearLeastSquaresProblem,
)


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


class TestCreateLBFGSOptimizer:
    """Test L-BFGS optimizer creation."""

    def test_creates_valid_optimizer(self):
        """Should create a valid optax optimizer."""
        optimizer = create_lbfgs_optimizer()
        assert optimizer is not None
        # Should be a GradientTransformation
        assert hasattr(optimizer, "init")
        assert hasattr(optimizer, "update")

    def test_default_config_creates_optimizer(self):
        """Default config should work."""
        optimizer = create_lbfgs_optimizer(None)
        assert optimizer is not None

    def test_custom_config_applied(self):
        """Custom config should be applied."""
        config = LBFGSConfig(memory_size=5, linesearch=LinesearchType.BACKTRACKING)
        optimizer = create_lbfgs_optimizer(config)
        assert optimizer is not None

    def test_optimizer_can_be_initialized(self):
        """Optimizer should initialize with parameters."""
        optimizer = create_lbfgs_optimizer()
        params = {"w": jnp.ones(10), "b": jnp.zeros(5)}
        state = optimizer.init(params)
        assert state is not None

    def test_optimizer_can_update(self):
        """Optimizer should compute updates with value_and_grad."""
        optimizer = create_lbfgs_optimizer(LBFGSConfig(memory_size=5))
        params = jnp.array([1.0, 2.0, 3.0])
        state = optimizer.init(params)

        def loss_fn(p):
            return jnp.sum(p**2)

        # L-BFGS requires value and grad from state
        value, grad = optax.value_and_grad_from_state(loss_fn)(params, state=state)
        updates, _new_state = optimizer.update(
            grad,
            state,
            params,
            value=value,  # pyright: ignore[reportCallIssue]
            grad=grad,  # pyright: ignore[reportCallIssue]
            value_fn=loss_fn,  # pyright: ignore[reportCallIssue]
        )
        new_params = optax.apply_updates(params, updates)

        # Should make progress toward minimum
        assert loss_fn(new_params) <= loss_fn(params)

    def test_convergence_on_quadratic(self):
        """L-BFGS should converge on a quadratic function."""
        optimizer = create_lbfgs_optimizer(LBFGSConfig(memory_size=10, max_iterations=50))
        params = jnp.array([5.0, -3.0, 2.0])
        state = optimizer.init(params)

        def loss_fn(p):
            return 0.5 * jnp.sum(p**2)

        # Run several steps
        for _ in range(20):
            value, grad = optax.value_and_grad_from_state(loss_fn)(params, state=state)
            updates, state = optimizer.update(
                grad,
                state,
                params,
                value=value,  # pyright: ignore[reportCallIssue]
                grad=grad,  # pyright: ignore[reportCallIssue]
                value_fn=loss_fn,  # pyright: ignore[reportCallIssue]
            )
            params = optax.apply_updates(params, updates)

        # Should be very close to zero
        assert jnp.allclose(params, 0.0, atol=1e-3)  # type: ignore # noqa: PGH003


class TestCreateGaussNewtonSolver:
    """Test pure-JAX Gauss-Newton solver creation."""

    def test_creates_valid_solver(self):
        """Should create a pure-JAX LevenbergMarquardt solver configured as Gauss-Newton."""
        solver = create_gauss_newton_solver()
        assert solver is not None
        assert isinstance(solver, LevenbergMarquardt)
        assert solver.scaling == "identity"

    def test_default_config_creates_solver(self):
        """Default config should work."""
        solver = create_gauss_newton_solver(None)
        assert solver is not None

    def test_custom_config_applied(self):
        """Custom config should be applied."""
        config = GaussNewtonConfig(rtol=1e-8, atol=1e-8)
        solver = create_gauss_newton_solver(config)
        assert solver.gtol == 1e-8
        assert solver.xtol == 1e-8


@pytest.mark.parametrize("factory", [create_gauss_newton_solver, create_levenberg_marquardt_solver])
def test_the_factories_apply_the_linear_solver_and_jacobian_options(
    factory: Callable[[GaussNewtonConfig], LevenbergMarquardt],
) -> None:
    """The subproblem solver and the Jacobian build are chosen through the config."""
    default = factory(GaussNewtonConfig())
    assert (default.linear_solver, default.jacobian_mode, default.jacobian_batch_size) == (
        "qr",
        "auto",
        None,
    )
    config = GaussNewtonConfig(
        linear_solver="lsmr", jacobian_mode="reverse", jacobian_batch_size=64
    )
    solver = factory(config)
    assert (solver.linear_solver, solver.jacobian_mode, solver.jacobian_batch_size) == (
        "lsmr",
        "reverse",
        64,
    )


class TestCreateLevenbergMarquardtSolver:
    """Test pure-JAX Levenberg-Marquardt solver creation."""

    def test_creates_valid_solver(self):
        """Should create a pure-JAX LevenbergMarquardt solver with Marquardt scaling."""
        solver = create_levenberg_marquardt_solver()
        assert solver is not None
        assert isinstance(solver, LevenbergMarquardt)
        assert solver.scaling == "marquardt"

    def test_can_solve_least_squares(self):
        """Should solve a simple least-squares problem."""
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        solver = create_levenberg_marquardt_solver(
            GaussNewtonConfig(max_iterations=80, rtol=u_32, atol=u_32)
        )

        # Simple linear regression problem: find x such that Ax = b (x* = [1, 1])
        a_mat = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        b_vec = jnp.array([3.0, 7.0, 11.0])

        def residual_fn(x, _args):
            return a_mat @ x - b_vec

        x0 = jnp.zeros(2)
        problem = NonlinearLeastSquaresProblem(residual_fn=residual_fn, initial_params=x0)
        sol = solve(problem, solver)

        assert int(sol.status) in (int(Status.SUCCESS), int(Status.STALLED_SUCCESS))
        a_64 = np.asarray(a_mat, dtype=np.float64)
        b_64 = np.asarray(b_vec, dtype=np.float64)
        norm_a_1 = float(np.linalg.norm(a_64, 1))
        cond_a_1 = norm_a_1 * float(np.linalg.norm(np.linalg.pinv(a_64), 1))
        x_hat_64 = np.asarray(sol.fields["params"], dtype=np.float64)
        x_star_64 = np.ones(2, dtype=np.float64)
        # LAPACK dget04: consistent least-squares forward error (1-norm, kappa_1, no dim factor).
        fwd_lm = float(np.linalg.norm(x_hat_64 - x_star_64, 1)) / (
            cond_a_1 * float(np.linalg.norm(x_star_64, 1)) * u_32
        )
        # LAPACK dqrt16: consistent overdetermined least-squares residual (max(m, n) = 3).
        bwd_lm = float(np.linalg.norm(b_64 - a_64 @ x_hat_64, 1)) / (
            max(3, 2) * norm_a_1 * float(np.linalg.norm(x_hat_64, 1)) * u_32
        )
        assert fwd_lm < _LAPACK_C
        assert bwd_lm < _LAPACK_C


class TestCreateBFGSSolver:
    """Test pure-JAX BFGS solver creation and implicit differentiation."""

    def test_creates_valid_solver(self):
        """Should create a pure-JAX BFGSSolver."""
        solver = create_bfgs_solver()
        assert solver is not None
        assert isinstance(solver, BFGSSolver)

    def test_validation_rejects_invalid_hyperparameters(self):
        """Invalid BFGS iteration budgets or tolerances raise ValueError."""
        prob = OptimizationProblem(
            objective_fn=lambda x: jnp.sum(x**2),
            initial_params=jnp.ones(2),
        )
        with pytest.raises(ValueError, match="max_iterations"):
            solve(prob, BFGSSolver(max_iterations=0))
        with pytest.raises(ValueError, match="rtol"):
            solve(prob, BFGSSolver(rtol=0.0))

    def test_can_minimize_quadratic_and_rosenbrock(self):
        """Should minimize quadratic and non-convex Rosenbrock functions."""
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        solver = create_bfgs_solver(
            GaussNewtonConfig(max_iterations=150, rtol=4.0 * u_32, atol=4.0 * u_32)
        )

        def quad_fn(x, _args):
            return 0.5 * jnp.sum(x**2)

        x0 = jnp.array([5.0, -3.0, 2.0])
        sol = solver.minimise(quad_fn, x0, args=None)
        assert int(sol.status) == int(Status.SUCCESS)
        # Zero optimum reference: scale by problem's initial 1-norm ||x0||_1 = 10 (kappa_1 = 1).
        quad_zero_ratio = float(np.linalg.norm(np.asarray(sol.fields["params"]), 1)) / (
            float(np.linalg.norm(np.asarray(x0), 1)) * u_32
        )
        assert quad_zero_ratio < _LAPACK_C

        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            solver_64 = BFGSSolver(max_iterations=200, rtol=4.0 * u_64, atol=4.0 * u_64)
            rosen_fn = lambda u: (1.0 - u[0]) ** 2 + 100.0 * (u[1] - u[0] ** 2) ** 2
            rosen = solver_64.minimise(
                rosen_fn,
                jnp.array([-1.2, 1.0], dtype=jnp.float64),
            )
            assert int(rosen.status) == int(Status.SUCCESS)
            # At u* = (1, 1), exact Hessian is [[802, -400], [-400, 200]]:
            hess_rosen = np.array([[802.0, -400.0], [-400.0, 200.0]], dtype=np.float64)
            norm_rosen_1 = float(np.linalg.norm(hess_rosen, 1))
            cond_rosen_1 = float(np.linalg.cond(hess_rosen, 1))
            x_rosen = np.asarray(rosen.fields["params"])
            g_rosen_1 = float(
                np.linalg.norm(np.asarray(jax.grad(rosen_fn)(rosen.fields["params"])), 1)
            )
            # LAPACK dget02: square stationarity backward error (1-norm, no dimension factor).
            bwd_rosen = g_rosen_1 / (norm_rosen_1 * float(np.linalg.norm(x_rosen, 1)) * u_64)
            # LAPACK dget04: square minimizer forward error (1-norm, kappa_1, no dimension factor).
            fwd_rosen = float(np.linalg.norm(x_rosen - np.ones(2, dtype=np.float64), 1)) / (
                cond_rosen_1 * 2.0 * u_64
            )
            assert bwd_rosen < _LAPACK_C
            assert fwd_rosen < _LAPACK_C

    def test_implicit_diff_matches_central_finite_difference_and_import_isolation(self):
        """BFGSSolver imports only declared JAX/Flax/Optax/Opifex foundations and matches exact IFT."""
        allowed_roots = {
            "__future__",
            "collections",
            "flax",
            "jax",
            "opifex",
            "substrax",
            "optax",
            "typing",
        }
        assert_allowed_imports(wrappers_mod, allowed_roots)
        assert_allowed_imports(zoom_ls_mod, allowed_roots)

        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            solver = BFGSSolver(max_iterations=150, rtol=4.0 * u_64, atol=4.0 * u_64)
            q_mat = jnp.array([[3.0, 0.8], [0.8, 2.0]], dtype=jnp.float64)
            weights = jnp.array([1.3, -0.7], dtype=jnp.float64)
            obj_fn = lambda x, tgt: 0.5 * jnp.dot(x - tgt, q_mat @ (x - tgt)) + 0.05 * jnp.sum(x**4)

            def bilevel_loss(target: jax.Array) -> jax.Array:
                sol = solver.minimise(obj_fn, jnp.zeros(2, dtype=jnp.float64), args=target)
                return jnp.dot(sol.fields["params"], weights)

            tgt0 = jnp.array([0.9, -0.4], dtype=jnp.float64)
            x_star = solver.minimise(obj_fn, jnp.zeros(2, dtype=jnp.float64), args=tgt0).fields[
                "params"
            ]
            hess_star = q_mat + 0.6 * jnp.diag(x_star**2)
            cond_h_1 = float(np.linalg.cond(np.asarray(hess_star), 1))
            exact_grad = q_mat @ jnp.linalg.solve(hess_star, weights)
            ad_grad = jax.grad(bilevel_loss)(tgt0)
            # LAPACK dget04: implicit tangent solve forward error (1-norm, kappa_1, no dim factor).
            grad_ratio = float(np.linalg.norm(np.asarray(ad_grad - exact_grad), 1)) / (
                cond_h_1 * float(np.linalg.norm(np.asarray(exact_grad), 1)) * u_64
            )
            assert grad_ratio < _LAPACK_C

    def test_varargs_objective_stall_status_and_unconverged_ift_guard(self):
        """*args/defaulted objectives work with args=None, stalled runs never report SUCCESS,
        and unconverged implicit-differentiation runs poison forward/reverse tangents to NaN."""
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        solver = BFGSSolver(max_iterations=80, rtol=4.0 * u_32, atol=4.0 * u_32)
        sol_varargs = solver.minimise(
            lambda *xs: 0.5 * jnp.sum((xs[0] - 2.0) ** 2),
            jnp.zeros(2, dtype=jnp.float32),
        )
        assert int(sol_varargs.status) == int(Status.SUCCESS)
        target_2 = np.full(2, 2.0, dtype=np.float64)
        # LAPACK dget04: isotropic quadratic minimizer forward error (1-norm, kappa_1 = 1).
        varargs_ratio = float(
            np.linalg.norm(np.asarray(sol_varargs.fields["params"], dtype=np.float64) - target_2, 1)
        ) / (float(np.linalg.norm(target_2, 1)) * u_32)
        assert varargs_ratio < _LAPACK_C

        sol_default = solver.minimise(
            lambda x, scale=2.0: scale * jnp.sum((x - 1.5) ** 2),
            jnp.zeros(2, dtype=jnp.float32),
        )
        assert int(sol_default.status) == int(Status.SUCCESS)
        target_15 = np.full(2, 1.5, dtype=np.float64)
        # LAPACK dget04: isotropic quadratic minimizer forward error (1-norm, kappa_1 = 1).
        default_ratio = float(
            np.linalg.norm(
                np.asarray(sol_default.fields["params"], dtype=np.float64) - target_15, 1
            )
        ) / (float(np.linalg.norm(target_15, 1)) * u_32)
        assert default_ratio < _LAPACK_C

        # Starved 1-step solve on Rosenbrock: primal finite, status MAX_ITERS, tangents NaN
        starved_solver = BFGSSolver(
            max_iterations=1, rtol=1e-9, atol=1e-9, adjoint=ImplicitAdjoint()
        )
        x_init = jnp.array([-1.2, 1.0], dtype=jnp.float32)
        t_val = jnp.float32(1.0)

        primal_sol = starved_solver.minimise(
            lambda u, th: (th - u[0]) ** 2 + 50.0 * (u[1] - u[0] ** 2) ** 2,
            x_init,
            args=t_val,
        )
        assert int(primal_sol.status) != int(Status.SUCCESS)
        assert bool(jnp.isfinite(primal_sol.fields["params"]).all())

        def starved_sum(theta: jax.Array) -> jax.Array:
            return jnp.sum(
                starved_solver.minimise(
                    lambda u, th: (th - u[0]) ** 2 + 50.0 * (u[1] - u[0] ** 2) ** 2,
                    x_init,
                    args=theta,
                ).fields["params"]
            )

        assert bool(jnp.isnan(jax.grad(starved_sum)(t_val)))
        assert bool(jnp.isnan(jax.jacfwd(starved_sum)(t_val)))

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    @pytest.mark.parametrize("scale", [1.0, 10.0, 100.0])
    def test_stationarity_stopping_1_over_1_1_quartic_strong_convexity_and_exact_ift(
        self,
        dtype: jnp.dtype,
        scale: float,
    ) -> None:
        """BFGS gradient-norm stationarity stopping converges across scales 1..100 on the
        1/1.1 quartic and recovers exact x* = c / 1.1 and dx*/dc = (1 / 1.1) I within LAPACK bounds."""
        enable_x64 = dtype == jnp.float64
        with jax.enable_x64(enable_x64):
            a_weights = jnp.array([1.0, 2.5, 4.0, 1.5], dtype=dtype)
            c_vec = jnp.array([1.3, -2.1, 0.7, -3.4], dtype=dtype) * jnp.asarray(scale, dtype=dtype)
            x0 = jnp.zeros_like(c_vec)
            u_round = 0.5 * float(jnp.finfo(dtype).eps)

            # At u* = 0, exact Hessian is 2 * 1.1^2 * diag([1, 2.5, 4, 1.5]) => kappa_1 = 4.0:
            norm_h = 2.0 * (1.1**2) * 4.0
            kappa_h = 4.0
            # Derived working-precision gradient stationarity floor: ||H|| * ||x*||_inf * u.
            grad_tol = 4.0 * norm_h * float(jnp.max(jnp.abs(c_vec)) / 1.1) * u_round

            def quartic(x: jax.Array, c: jax.Array) -> jax.Array:
                u = jnp.asarray(1.1, dtype=dtype) * x - c
                return jnp.sum(a_weights * (u * u)) + jnp.asarray(0.01, dtype=dtype) * jnp.sum(
                    (u * u) ** 2
                )

            lsmr_wp = functools.partial(lsmr_tangent_solve, rtol=4.0 * u_round)
            for solver in (
                BFGSSolver(max_iterations=200, rtol=None, atol=grad_tol),
                BFGSSolver(
                    max_iterations=200,
                    rtol=None,
                    atol=grad_tol,
                    adjoint=ImplicitAdjoint(linear_solver=lsmr_wp),
                ),
            ):
                sol = solver.minimise(quartic, x0, args=c_vec)
                assert int(sol.status) == int(Status.SUCCESS)
                assert int(sol.stats["num_iterations"]) >= 2

                x_hat = sol.fields["params"]
                c_64 = np.asarray(c_vec, dtype=np.float64)
                a_64 = np.asarray(a_weights, dtype=np.float64)
                x_hat_64 = np.asarray(x_hat, dtype=np.float64)
                x_star_64 = c_64 / 1.1
                u_64_vec = 1.1 * x_hat_64 - c_64
                grad_64 = 1.1 * (2.0 * a_64 * u_64_vec + 0.04 * (u_64_vec**3))
                dist_1 = float(np.linalg.norm(x_hat_64 - x_star_64, 1))
                grad_norm_1 = float(np.linalg.norm(grad_64, 1))
                x_hat_norm_1 = float(np.linalg.norm(x_hat_64, 1))
                x_star_norm_1 = float(np.linalg.norm(x_star_64, 1))
                exact_jac_64 = np.eye(4, dtype=np.float64) / 1.1
                exact_jac_norm_1 = float(np.linalg.norm(np.ravel(exact_jac_64), 1))

                # LAPACK dget02: square diagonal-Hessian stationarity backward error (1-norm, no dim factor).
                assert grad_norm_1 / (norm_h * x_hat_norm_1 * u_round) < _LAPACK_C
                # LAPACK dget04: square minimizer forward error (1-norm, kappa_1 = 4, no dim factor).
                assert dist_1 / (kappa_h * x_star_norm_1 * u_round) < _LAPACK_C

                jac_rev = jax.jacrev(
                    lambda c, s=solver: s.minimise(quartic, x0, args=c).fields["params"]
                )(c_vec)
                jac_fwd = jax.jacfwd(
                    lambda c, s=solver: s.minimise(quartic, x0, args=c).fields["params"]
                )(c_vec)
                rev_err_1 = float(
                    np.linalg.norm(
                        np.ravel(np.asarray(jac_rev, dtype=np.float64)) - np.ravel(exact_jac_64), 1
                    )
                )
                fwd_err_1 = float(
                    np.linalg.norm(
                        np.ravel(np.asarray(jac_fwd, dtype=np.float64)) - np.ravel(exact_jac_64), 1
                    )
                )
                # LAPACK dget04: implicit Jacobian forward error (1-norm, kappa_1 = 4, no dim factor).
                assert rev_err_1 / (kappa_h * exact_jac_norm_1 * u_round) < _LAPACK_C
                assert fwd_err_1 / (kappa_h * exact_jac_norm_1 * u_round) < _LAPACK_C

    def test_bfgs_implicit_jacobian_from_stationary_and_warm_starts(self) -> None:
        """Implicit BFGS recovers exact J* = I / 1.1 from stationary (d=0) and warm (d=1e-12)
        starts under heterogeneous weights within LAPACK bounds."""
        with jax.enable_x64(True):
            a_w = jnp.array([1.0, 2.5, 4.0, 1.5], dtype=jnp.float64)
            u_dir = jnp.array([0.5, -0.5, 0.5, -0.5], dtype=jnp.float64)
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            norm_h = 2.0 * (1.1**2) * 4.0
            kappa_h = 4.0
            exact_j = np.eye(4, dtype=np.float64) / 1.1
            j_norm_1 = float(np.linalg.norm(np.ravel(exact_j), 1))

            def quartic(x: jax.Array, c: jax.Array) -> jax.Array:
                u = 1.1 * x - c
                return jnp.sum(a_w * (u * u)) + 0.01 * jnp.sum((u * u) ** 2)

            for c0 in (
                jnp.zeros(4, dtype=jnp.float64),
                jnp.array([1.3, -2.1, 0.7, -3.4], dtype=jnp.float64),
            ):
                x_star_c0 = c0 / 1.1
                x_scale_1 = max(float(np.linalg.norm(np.asarray(x_star_c0), 1)), 1.0)
                x_scale_inf = max(float(np.max(np.abs(np.asarray(x_star_c0)))), 1.0)
                # Gradient evaluation floor at fl(x*): O(||H|| * ||x*||_inf * u_64).
                solver = BFGSSolver(
                    max_iterations=150,
                    rtol=None,
                    atol=4.0 * norm_h * x_scale_inf * u_64,
                    adjoint=ImplicitAdjoint(),
                )
                for d_off in (0.0, 1e-12):
                    x_init = x_star_c0 + d_off * u_dir
                    sol_fn = lambda c, x0=x_init, s=solver: s.minimise(quartic, x0, args=c).fields[
                        "params"
                    ]
                    sol = solver.minimise(quartic, x_init, args=c0)
                    assert int(sol.status) == int(Status.SUCCESS)
                    x_err_1 = float(np.linalg.norm(np.asarray(sol.fields["params"] - x_star_c0), 1))
                    # LAPACK dget04: square minimizer forward error (1-norm, kappa_1 = 4).
                    assert x_err_1 / (kappa_h * x_scale_1 * u_64) < _LAPACK_C

                    j_fwd = jax.jit(jax.jacfwd(sol_fn))(c0)
                    j_rev = jax.jit(jax.jacrev(sol_fn))(c0)
                    # LAPACK dget04: implicit Jacobian forward error (1-norm, kappa_1 = 4).
                    assert (
                        float(np.linalg.norm(np.ravel(np.asarray(j_fwd)) - np.ravel(exact_j), 1))
                        / (kappa_h * j_norm_1 * u_64)
                        < _LAPACK_C
                    )
                    assert (
                        float(np.linalg.norm(np.ravel(np.asarray(j_rev)) - np.ravel(exact_j), 1))
                        / (kappa_h * j_norm_1 * u_64)
                        < _LAPACK_C
                    )

    def test_bfgs_unrolled_recursive_checkpoint_rev_fd(self) -> None:
        """BFGSSolver(adjoint=RecursiveCheckpointAdjoint()) differentiates the executed finite
        iterates in reverse mode and refuses forward mode, as optimistix's checkpointed adjoint."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            # 1. Quadratic (cubic zoom coefficient A == 0):
            q_mat = jnp.array([[4.0, 1.0], [1.0, 2.0]], dtype=jnp.float64)
            b_tgt = jnp.array([1.5, -0.8], dtype=jnp.float64)
            quad_unrolled = BFGSSolver(
                max_iterations=25, rtol=1e-11, atol=1e-11, adjoint=RecursiveCheckpointAdjoint()
            )

            def solve_quad(b: jax.Array) -> jax.Array:
                return quad_unrolled.minimise(
                    lambda x, rhs: 0.5 * jnp.dot(x, q_mat @ x) - jnp.dot(rhs, x),
                    jnp.zeros(2, dtype=jnp.float64),
                    args=b,
                ).fields["params"]

            jac_q_rev = jax.jit(jax.jacrev(solve_quad))(b_tgt)
            # Labelled numerical-differentiation defect detector (the executed map has no
            # closed form); the zero-safe interpolation leaves the cotangent finite at A == 0:
            assert bool(jnp.all(jnp.isfinite(jac_q_rev)))
            assert unrolled_fd_defect_check(solve_quad, b_tgt, jac_q_rev, u_64) < _LAPACK_C
            with pytest.raises(TypeError, match="custom_vjp"):
                jax.jacfwd(solve_quad)(b_tgt)

            # 2. Truncated (K=3) and converged (K=80) quartic away from branch switches:
            a_w = jnp.array([1.0, 2.5, 4.0, 1.5], dtype=jnp.float64)
            c0 = jnp.array([1.3, -2.1, 0.7, -3.4], dtype=jnp.float64)
            quartic_fn = lambda x, c: (
                jnp.sum(a_w * (1.1 * x - c) ** 2) + 0.01 * jnp.sum((1.1 * x - c) ** 4)
            )
            norm_h_q = float(2.0 * (1.1**2) * float(jnp.max(a_w)))
            kappa_h_q = float(jnp.max(a_w) / jnp.min(a_w))
            with localcontext() as ctx:
                ctx.prec = 60
                x_q_ref = np.array(
                    [float(Decimal(float(v)) / Decimal("1.1")) for v in np.asarray(c0)],
                    dtype=np.float64,
                )
            x_q_ref_1 = float(np.linalg.norm(x_q_ref, 1))
            grad_tol_q = 4.0 * norm_h_q * float(np.max(np.abs(x_q_ref))) * u_64
            sol_imp = BFGSSolver(
                max_iterations=80, rtol=None, atol=grad_tol_q, adjoint=ImplicitAdjoint()
            ).minimise(quartic_fn, jnp.zeros(4, dtype=jnp.float64), args=c0)
            sol_unr = BFGSSolver(
                max_iterations=80, rtol=None, atol=grad_tol_q, adjoint=RecursiveCheckpointAdjoint()
            ).minimise(quartic_fn, jnp.zeros(4, dtype=jnp.float64), args=c0)
            assert int(sol_imp.stats["num_iterations"]) == int(sol_unr.stats["num_iterations"])
            # Implicit (lax.while_loop) and unrolled (checkpointed loop) are two distinct XLA
            # programs; verify each independently against the exact minimizer c0 / 1.1 via
            # LAPACK dget02 stationarity backward error and dget04 forward error:
            for sol_q in (sol_imp, sol_unr):
                xh_q = np.asarray(sol_q.fields["params"], dtype=np.float64)
                grad_q = np.asarray(jax.grad(quartic_fn)(sol_q.fields["params"], c0))
                bwd_q = float(np.linalg.norm(grad_q, 1)) / (
                    norm_h_q * float(np.linalg.norm(xh_q, 1)) * u_64
                )
                fwd_q = float(np.linalg.norm(xh_q - x_q_ref, 1)) / (kappa_h_q * x_q_ref_1 * u_64)
                assert bwd_q < _LAPACK_C
                assert fwd_q < _LAPACK_C

            probe_delta = u_64 ** (1.0 / 3.0)
            for max_k in (3, 80):
                solver_k = BFGSSolver(
                    max_iterations=max_k,
                    rtol=1e-10,
                    atol=1e-10,
                    adjoint=RecursiveCheckpointAdjoint(),
                )
                sol_k0 = solver_k.minimise(quartic_fn, jnp.zeros(4, dtype=jnp.float64), args=c0)
                fn_k = lambda c, s=solver_k: s.minimise(
                    quartic_fn, jnp.zeros(4, dtype=jnp.float64), args=c
                ).fields["params"]
                # Verify no outer step-count branch switch across +-probe_delta perturbations:
                for i in range(4):
                    n_plus = int(
                        solver_k.minimise(
                            quartic_fn,
                            jnp.zeros(4, dtype=jnp.float64),
                            args=c0.at[i].add(probe_delta),
                        ).stats["num_iterations"]
                    )
                    n_minus = int(
                        solver_k.minimise(
                            quartic_fn,
                            jnp.zeros(4, dtype=jnp.float64),
                            args=c0.at[i].add(-probe_delta),
                        ).stats["num_iterations"]
                    )
                    assert n_plus == int(sol_k0.stats["num_iterations"]) == n_minus

                j_rev = jax.jit(jax.jacrev(fn_k))(c0)
                # Labelled numerical-differentiation defect detector: piecewise Strong Wolfe
                # line-search trajectory has no closed-form or complex-step derivative.
                assert unrolled_fd_defect_check(fn_k, c0, j_rev, u_64) < _LAPACK_C

    def test_bfgs_unrolled_vmap_early_exit_and_per_lane_parity(self) -> None:
        """Heterogeneous vmap batch exits early under RecursiveCheckpointAdjoint with per-lane parity."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            batch_c = jnp.array([[0.15, -0.10], [1.3, -2.1]], dtype=jnp.float64)
            call_ceiling = 200
            vmap_solver = BFGSSolver(
                max_iterations=call_ceiling,
                rtol=1e-10,
                atol=1e-10,
                adjoint=RecursiveCheckpointAdjoint(),
            )
            unbatched_iters = [
                int(
                    vmap_solver.minimise(
                        lambda x, t: (
                            jnp.sum((1.1 * x - t) ** 2) + 0.01 * jnp.sum((1.1 * x - t) ** 4)
                        ),
                        jnp.zeros(2, dtype=jnp.float64),
                        args=batch_c[idx],
                    ).stats["num_iterations"]
                )
                for idx in range(2)
            ]
            eval_box = [0]

            def counted_obj(x: jax.Array, c: jax.Array) -> jax.Array:
                jax.debug.callback(lambda: eval_box.__setitem__(0, eval_box[0] + 1))
                return jnp.sum((1.1 * x - c) ** 2) + 0.01 * jnp.sum((1.1 * x - c) ** 4)

            batched_sol = jax.jit(
                jax.vmap(
                    lambda c: vmap_solver.minimise(
                        counted_obj, jnp.zeros(2, dtype=jnp.float64), args=c
                    )
                )
            )(batch_c)
            jax.block_until_ready(batched_sol.fields["params"])
            assert [int(s) for s in batched_sol.stats["num_iterations"]] == unbatched_iters
            # Without batch early exit, 200 outer steps evaluate counted_obj >= 200 times per lane:
            assert eval_box[0] < call_ceiling

            unrolled_map = lambda c: vmap_solver.minimise(
                lambda x, t: jnp.sum((1.1 * x - t) ** 2) + 0.01 * jnp.sum((1.1 * x - t) ** 4),
                jnp.zeros(2, dtype=jnp.float64),
                args=c,
            ).fields["params"]
            batched_jacs = jax.jit(jax.vmap(jax.jacrev(unrolled_map)))(batch_c)
            for idx in range(2):
                single_jac = jax.jit(jax.jacrev(unrolled_map))(batch_c[idx])
                # Labelled numerical-differentiation defect detector: verify both batched
                # and unbatched unrolled Jacobians against adaptive 8th-order SciPy jacobian.
                assert (
                    unrolled_fd_defect_check(unrolled_map, batch_c[idx], batched_jacs[idx], u_64)
                    < _LAPACK_C
                )
                assert (
                    unrolled_fd_defect_check(unrolled_map, batch_c[idx], single_jac, u_64)
                    < _LAPACK_C
                )
                # LAPACK dget04: batched-vs-single AD Jacobian parity (1-norm, kappa_1 = 1).
                assert (
                    float(np.linalg.norm(np.ravel(np.asarray(batched_jacs[idx] - single_jac)), 1))
                    / (1.0 * float(np.linalg.norm(np.ravel(np.asarray(single_jac)), 1)) * u_64)
                    < _LAPACK_C
                )


# Nocedal & Wright (2006), (6.17): H+ = (I - rho s y^T) H (I - rho y s^T) + rho s s^T, rho = 1/(y^T s),
# with the first step's H scaled to (y^T s / y^T y) I by (6.20). Every case below is chosen so that
# all intermediates are small dyadic rationals, exactly representable in float32: then any correct
# evaluation of (6.17) returns the exact value, and the comparisons need no tolerance.
_UPDATE_H = (
    (4, 1, 0, 0, 1),
    (1, 3, 1, 0, 0),
    (0, 1, 4, 1, 0),
    (0, 0, 1, 3, 1),
    (1, 0, 0, 1, 4),
)
# (s, y, step_count): y^T s is a power of two, so rho is exact; with step_count == 0, y^T y is too,
# so the (6.20) scaling is exact. The last case has y^T s < 0 (no curvature), where H is kept.
_UPDATE_CASES = (
    ((2, 0, 1, 0, 1), (3, 1, 2, 0, 0), 3),
    ((1, 0, 1, 0, 2), (2, 0, 2, 0, 0), 0),
    ((1, 1, 0, 0, 0), (1, 1, 1, -1, 0), 1),
    ((1, 0, 0, 1, 0), (-1, 0, 0, -1, 0), 2),
)
_CURVED_CASES = _UPDATE_CASES[:3]


def _exact_inverse_hessian_update(
    h: tuple[tuple[int, ...], ...],
    s: tuple[int, ...],
    y: tuple[int, ...],
    step_count: int,
) -> np.ndarray:
    """Nocedal & Wright (2006) (6.17) with the (6.20) first-step scaling, in exact arithmetic."""
    n = len(s)
    ys = sum(Fraction(y_i) * s_i for y_i, s_i in zip(y, s, strict=True))
    if ys <= 0:
        return np.asarray(h, dtype=np.float64)
    yy = sum(Fraction(y_i) * y_i for y_i in y)
    base = [
        [
            (ys / yy if i == j else Fraction(0)) if step_count == 0 else Fraction(h[i][j])
            for j in range(n)
        ]
        for i in range(n)
    ]
    rho = 1 / ys
    v = [[Fraction(int(i == j)) - rho * s[i] * y[j] for j in range(n)] for i in range(n)]
    v_base = [[sum(v[i][k] * base[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    out = [
        [sum(v_base[i][k] * v[j][k] for k in range(n)) + rho * s[i] * s[j] for j in range(n)]
        for i in range(n)
    ]
    return np.asarray([[float(entry) for entry in row] for row in out], dtype=np.float64)


def _nocedal_wright_6_17(
    h: jax.Array, s: jax.Array, y: jax.Array, step_count: jax.Array
) -> jax.Array:
    """(6.17) with (6.20) as N&W write it, with two matrix-matrix products; a test oracle."""
    eye = jnp.eye(h.shape[0], dtype=h.dtype)
    ys = y @ s
    base = jnp.where(step_count == 0, (ys / (y @ y)) * eye, h)
    rho = 1.0 / ys
    v = eye - rho * jnp.outer(s, y)
    return v @ base @ v.T + rho * jnp.outer(s, s)


def _matrix_matrix_dot_generals(fn: Callable[..., jax.Array], *args: jax.Array) -> int:
    """Count the ``dot_general`` equations with two matrix operands in ``fn``'s jaxpr."""
    count = 0

    def walk(jaxpr: object) -> None:
        nonlocal count
        for eqn in jaxpr.eqns:  # type: ignore[attr-defined]
            if eqn.primitive.name == "dot_general" and all(
                var.aval.ndim == 2 for var in eqn.invars
            ):
                count += 1
            for value in eqn.params.values():
                sub = getattr(value, "jaxpr", value)
                if hasattr(sub, "eqns"):
                    walk(sub)

    walk(jax.make_jaxpr(fn)(*args).jaxpr)
    return count


class TestBFGSInverseHessianUpdate:
    """The BFGS inverse-Hessian update: N&W (6.17), O(n^2), under JAX transforms."""

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    @pytest.mark.parametrize("jit", [False, True])
    @pytest.mark.parametrize(("s", "y", "step_count"), _UPDATE_CASES)
    def test_update_is_nocedal_wright_6_17_exactly(
        self,
        dtype: jnp.dtype,
        jit: bool,
        s: tuple[int, ...],
        y: tuple[int, ...],
        step_count: int,
    ) -> None:
        """The update returns (6.17) exactly on inputs whose arithmetic is exact."""
        expected = _exact_inverse_hessian_update(_UPDATE_H, s, y, step_count)
        assert np.array_equal(expected.astype(np.float32).astype(np.float64), expected)
        if sum(a * b for a, b in zip(s, y, strict=True)) > 0:
            # N&W (6.17) keeps H positive definite when y^T s > 0: the case is a real update.
            assert float(np.linalg.eigvalsh(expected)[0]) > 0.0
        update = wrappers_mod._bfgs_rank2_update
        update = jax.jit(update) if jit else update
        with jax.enable_x64(dtype == jnp.float64):
            out = update(
                jnp.asarray(_UPDATE_H, dtype=dtype),
                jnp.asarray(s, dtype=dtype),
                jnp.asarray(y, dtype=dtype),
                jnp.asarray(step_count, dtype=jnp.int32),
            )
            assert out.dtype == dtype
            np.testing.assert_array_equal(np.asarray(out, dtype=np.float64), expected)

    def test_update_has_no_matrix_matrix_product(self) -> None:
        """N&W (2006, p. 140): a BFGS iteration costs O(n^2), with no matrix-matrix operation."""
        n = 16
        h = jnp.eye(n, dtype=jnp.float32)
        s = jnp.ones(n, dtype=jnp.float32)
        y = jnp.linspace(1.0, 2.0, n, dtype=jnp.float32)
        step = jnp.asarray(1, dtype=jnp.int32)
        # Positive control: the counter sees (6.17)'s two matrix-matrix products.
        assert _matrix_matrix_dot_generals(_nocedal_wright_6_17, h, s, y, step) >= 2
        assert _matrix_matrix_dot_generals(wrappers_mod._bfgs_rank2_update, h, s, y, step) == 0

    def test_update_under_vmap_matches_each_case(self) -> None:
        """A vmapped batch of updates equals each case's exact (6.17)."""
        h = jnp.broadcast_to(
            jnp.asarray(_UPDATE_H, dtype=jnp.float32), (len(_UPDATE_CASES), *np.shape(_UPDATE_H))
        )
        s = jnp.asarray([case[0] for case in _UPDATE_CASES], dtype=jnp.float32)
        y = jnp.asarray([case[1] for case in _UPDATE_CASES], dtype=jnp.float32)
        steps = jnp.asarray([case[2] for case in _UPDATE_CASES], dtype=jnp.int32)
        out = jax.jit(jax.vmap(wrappers_mod._bfgs_rank2_update))(h, s, y, steps)
        for idx, (s_i, y_i, step_i) in enumerate(_UPDATE_CASES):
            np.testing.assert_array_equal(
                np.asarray(out[idx], dtype=np.float64),
                _exact_inverse_hessian_update(_UPDATE_H, s_i, y_i, step_i),
            )

    @pytest.mark.parametrize(("s", "y", "step_count"), _CURVED_CASES)
    def test_update_derivatives_match_6_17(
        self, s: tuple[int, ...], y: tuple[int, ...], step_count: int
    ) -> None:
        """Forward and reverse derivatives equal those of (6.17) for a symmetric H.

        The O(n^2) form uses y^T H = (H y)^T, so it equals (6.17) on symmetric H, which BFGS
        keeps: the JVP along a symmetric H tangent, the gradients in s and y, and the symmetric
        part of the gradient in H agree exactly (the arithmetic is exact on these inputs).
        """
        h = jnp.asarray(_UPDATE_H, dtype=jnp.float32)
        s_arr = jnp.asarray(s, dtype=jnp.float32)
        y_arr = jnp.asarray(y, dtype=jnp.float32)
        step = jnp.asarray(step_count, dtype=jnp.int32)
        weights = jnp.asarray(np.arange(25).reshape(5, 5) % 3 - 1, dtype=jnp.float32)
        dh = jnp.asarray(np.add.outer(np.arange(5), np.arange(5)) % 2, dtype=jnp.float32)
        ds = jnp.asarray([1, 0, -1, 0, 1], dtype=jnp.float32)
        dy = jnp.asarray([0, 1, 0, 1, 0], dtype=jnp.float32)

        def tangent(fn: Callable[..., jax.Array]) -> jax.Array:
            def at(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
                return fn(a, b, c, step)

            return jax.jit(lambda: jax.jvp(at, (h, s_arr, y_arr), (dh, ds, dy))[1])()

        def gradients(fn: Callable[..., jax.Array]) -> tuple[jax.Array, ...]:
            def loss(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
                return jnp.sum(weights * fn(a, b, c, step))

            return jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(h, s_arr, y_arr)

        update = wrappers_mod._bfgs_rank2_update
        np.testing.assert_array_equal(
            np.asarray(tangent(update)), np.asarray(tangent(_nocedal_wright_6_17))
        )
        g_h, g_s, g_y = gradients(update)
        r_h, r_s, r_y = gradients(_nocedal_wright_6_17)
        np.testing.assert_array_equal(np.asarray(g_s), np.asarray(r_s))
        np.testing.assert_array_equal(np.asarray(g_y), np.asarray(r_y))
        np.testing.assert_array_equal(
            np.asarray(0.5 * (g_h + g_h.T)), np.asarray(0.5 * (r_h + r_h.T))
        )


class TestJITCompatibility:
    """Test single-trace JIT and vmap compatibility of all wrappers."""

    def test_lbfgs_jit_compatible(self):
        """L-BFGS operations should be JIT-compatible."""
        optimizer = create_lbfgs_optimizer()
        params = jnp.array([1.0, 2.0])
        state = optimizer.init(params)

        def loss_fn(p):
            return jnp.sum(p**2)

        @jax.jit
        def step(params, state):
            value, grad = optax.value_and_grad_from_state(loss_fn)(params, state=state)
            updates, new_state = optimizer.update(
                grad,
                state,
                params,
                value=value,  # pyright: ignore[reportCallIssue]
                grad=grad,  # pyright: ignore[reportCallIssue]
                value_fn=loss_fn,  # pyright: ignore[reportCallIssue]
            )
            new_params = optax.apply_updates(params, updates)
            return new_params, new_state

        new_params, _new_state = step(params, state)
        assert jnp.isfinite(new_params).all()

    def test_levenberg_marquardt_and_bfgs_single_trace_jit_vmap(self):
        """LM and BFGS solvers compile once under jit(vmap) and reach working precision."""
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        cfg_wp = GaussNewtonConfig(max_iterations=80, rtol=4.0 * u_32, atol=4.0 * u_32)
        lm_solver = create_levenberg_marquardt_solver(cfg_wp)
        bfgs_solver = create_bfgs_solver(cfg_wp)

        def lm_one(x0: jax.Array) -> jax.Array:
            prob = NonlinearLeastSquaresProblem(
                residual_fn=lambda x, _a: x**2 - 1.0,
                initial_params=x0,
            )
            return solve(prob, lm_solver).fields["params"]

        def bfgs_one(x0: jax.Array) -> jax.Array:
            return bfgs_solver.minimise(lambda x: 0.5 * jnp.sum((x - 1.0) ** 2), x0).fields[
                "params"
            ]

        counter_lm = TraceCounter()
        jitted_lm = jax.jit(counter_lm.wrap(jax.vmap(lm_one)))
        batch = jnp.array([[0.5], [1.5], [2.0]], dtype=jnp.float32)
        with counter_lm.expect(new_traces=1):
            res_lm = jitted_lm(batch)
        with counter_lm.expect(new_traces=0):
            _ = jitted_lm(batch + 0.2)
        # LAPACK dget04: 1-D root forward error (1-norm, kappa_1 = 1).
        assert float(jnp.max(jnp.abs(res_lm - jnp.ones_like(res_lm)))) / (1.0 * u_32) < _LAPACK_C

        counter_bfgs = TraceCounter()
        jitted_bfgs = jax.jit(counter_bfgs.wrap(jax.vmap(bfgs_one)))
        with counter_bfgs.expect(new_traces=1):
            res_bfgs = jitted_bfgs(batch)
        with counter_bfgs.expect(new_traces=0):
            _ = jitted_bfgs(batch - 0.1)
        # LAPACK dget04: 1-D quadratic minimizer forward error (1-norm, kappa_1 = 1).
        assert (
            float(jnp.max(jnp.abs(res_bfgs - jnp.ones_like(res_bfgs)))) / (1.0 * u_32) < _LAPACK_C
        )

    def test_bfgs_nested_vmap_jvp_of_grad_and_nnx_module_bilevel_training(self) -> None:
        """BFGSSolver composes under nested vmap(vmap), jvp(grad), and @nnx.jit nnx.Module."""
        from flax import nnx

        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        solver = BFGSSolver(max_iterations=120, rtol=4.0 * u_32, atol=4.0 * u_32)

        def scalar_bilevel(c: jax.Array) -> jax.Array:
            x_star = solver.minimise(
                lambda x, tgt: jnp.sum((1.1 * x - tgt) ** 2) + 0.01 * jnp.sum((1.1 * x - tgt) ** 4),
                jnp.zeros_like(c),
                args=c,
            ).fields["params"]
            return 0.5 * jnp.sum(x_star * x_star)

        grid_c = jnp.array(
            [[[1.1, -2.2], [0.55, 1.65]], [[-1.1, 0.0], [2.2, -0.55]]],
            dtype=jnp.float32,
        )
        nested = jax.jit(jax.vmap(jax.vmap(scalar_bilevel)))(grid_c)
        expected_nested = np.ravel(
            0.5 * np.sum((np.asarray(grid_c, dtype=np.float64) / 1.1) ** 2, axis=-1)
        )
        assert nested.shape == (2, 2)
        # LAPACK dget04: isotropic quartic bilevel objective forward error (1-norm, kappa_1 = 1).
        nested_ratio = float(
            np.linalg.norm(np.ravel(np.asarray(nested, dtype=np.float64)) - expected_nested, 1)
        ) / (float(np.linalg.norm(expected_nested, 1)) * u_32)
        assert nested_ratio < _LAPACK_C

        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            solver_64 = BFGSSolver(max_iterations=150, rtol=4.0 * u_64, atol=4.0 * u_64)

            def solve_64(c: jax.Array) -> jax.Array:
                return solver_64.minimise(
                    lambda x, tgt: (
                        jnp.sum((1.1 * x - tgt) ** 2) + 0.01 * jnp.sum((1.1 * x - tgt) ** 4)
                    ),
                    jnp.zeros_like(c),
                    args=c,
                ).fields["params"]

            def bilevel_64(c: jax.Array) -> jax.Array:
                xs = solve_64(c)
                return 0.5 * jnp.sum(xs * xs)

            c0 = jnp.array([1.3, -2.1], dtype=jnp.float64)
            v_dir = jnp.array([0.4, -0.7], dtype=jnp.float64)
            grad_ref = np.asarray(c0 / (1.1**2))
            hvp_ref = np.asarray(v_dir / (1.1**2))
            grad_val, hvp_val = jax.jvp(jax.grad(bilevel_64), (c0,), (v_dir,))
            # LAPACK dget04: isotropic 1st/2nd-order bilevel tangent forward error (1-norm, kappa_1 = 1).
            assert (
                float(np.linalg.norm(np.asarray(grad_val) - grad_ref, 1))
                / (1.0 * float(np.linalg.norm(grad_ref, 1)) * u_64)
                < _LAPACK_C
            )
            assert (
                float(np.linalg.norm(np.asarray(hvp_val) - hvp_ref, 1))
                / (1.0 * float(np.linalg.norm(hvp_ref, 1)) * u_64)
                < _LAPACK_C
            )

        class _TargetShiftNet(nnx.Module):
            def __init__(self, *, rngs: nnx.Rngs) -> None:
                self.linear = nnx.Linear(2, 2, rngs=rngs)

            def __call__(self, z: jax.Array) -> jax.Array:
                return self.linear(z)

        net = _TargetShiftNet(rngs=nnx.Rngs(0))
        opt = nnx.Optimizer(net, optax.adam(5e-2), wrt=nnx.Param)
        z_in = jnp.array([1.0, -0.5], dtype=jnp.float32)
        desired_x = jnp.array([0.8, -0.4], dtype=jnp.float32)

        @nnx.jit
        def step_fn(model: _TargetShiftNet, optimizer: nnx.Optimizer) -> jax.Array:
            def outer(m: _TargetShiftNet) -> jax.Array:
                c_pred = m(z_in)
                xs = solver.minimise(
                    lambda x, tgt: jnp.sum((1.1 * x - tgt) ** 2),
                    jnp.zeros(2, dtype=jnp.float32),
                    args=c_pred,
                ).fields["params"]
                return jnp.mean((xs - desired_x) ** 2)

            loss, grads = nnx.value_and_grad(outer)(model)
            optimizer.update(model, grads)
            return loss

        first_loss = step_fn(net, opt)
        final_loss = first_loss
        for _ in range(10):
            final_loss = step_fn(net, opt)
        assert float(final_loss) < float(first_loss)
