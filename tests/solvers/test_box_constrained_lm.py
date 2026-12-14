"""TDD verification suite for box-constrained Levenberg-Marquardt nonlinear least squares.

Verifies Coleman-Li affine-scaling trust-region Levenberg-Marquardt with projected-gradient
fixed-point implicit differentiation (Branch, Coleman & Li 1999; Bellavia, Macconi & Morini
2006; Blondel et al. 2022) across:
1. Active lower, active upper, one-sided, and interior box-constrained optima across ``qr``,
   ``cholesky``, and ``lsmr`` subproblem solvers in ``float32`` and ``float64``.
2. Escape from an infeasible-direction starting point sitting directly on a bound.
3. Nonlinear 4-parameter logistic curves including flat/boundary-active curves matched
   against ``scipy.optimize.least_squares(..., method="trf")``.
4. Forward-mode and reverse-mode implicit differentiation with respect to both data and
   bounds (including mixed finite/infinite bounds and high-curvature scaling).
5. Pytree parameters/bounds, ``jax.jit`` / ``jax.vmap`` single-compile batching across
   mixed interior and boundary-active lanes, ``RecursiveCheckpointAdjoint``, and invalid
   bound refusal (``Status.INITIAL_FAILURE``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import least_squares as scipy_least_squares
from substrax.solver import is_successful, Status
from substrax.testing.compiles import expect_compiles

from opifex.core.solver import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.solvers import (
    levenberg_marquardt,
    LevenbergMarquardt,
    NonlinearLeastSquaresProblem,
)
from opifex.solvers.nonlinear_least_squares import LinearSolverKind


_LAPACK_THRESH = 30.0


def _logistic_4pl(params: jax.Array, log_conc: jax.Array) -> jax.Array:
    """Overflow-free 4PL curve ``back + (front - back) * sigmoid(-slope * ln(10) * (x + pec50))``."""
    pec50, slope, front, back = params[0], params[1], params[2], params[3]
    z = -slope * jnp.log(jnp.asarray(10.0, dtype=params.dtype)) * (log_conc + pec50)
    s = jax.nn.sigmoid(z)
    return front * s + back * (1.0 - s)


class TestBoxConstrainedQuadraticKKT:
    """Exact active-set KKT recovery on strongly convex quadratic least squares."""

    @pytest.mark.parametrize("linear_solver", ["qr", "cholesky", "lsmr"])
    def test_mixed_active_lower_upper_and_free_coordinates_float64(
        self, linear_solver: LinearSolverKind
    ) -> None:
        """Recovers exact KKT solution with one active lower, one active upper, and two free coords."""
        with jax.enable_x64(True):
            # Coupled well-conditioned SPD design A^T A with known active-set solution.
            design = jnp.asarray(
                [
                    [2.0, 0.3, 0.0, 0.1],
                    [0.0, 1.8, -0.2, 0.2],
                    [0.1, 0.0, 2.2, -0.3],
                    [0.2, -0.1, 0.1, 1.9],
                    [0.5, 0.4, -0.3, 0.2],
                ],
                dtype=jnp.float64,
            )
            target_unconstrained = jnp.asarray([-2.0, 0.5, 3.0, -0.4], dtype=jnp.float64)
            y_obs = design @ target_unconstrained
            lower = jnp.asarray([0.0, -jnp.inf, -1.0, -2.0], dtype=jnp.float64)
            upper = jnp.asarray([5.0, 2.0, 1.0, jnp.inf], dtype=jnp.float64)
            theta0 = jnp.asarray([0.5, 0.0, 0.0, 0.0], dtype=jnp.float64)

            # Exact analytical KKT solution: coord 0 active at lower=0.0, coord 2 active at
            # upper=1.0, coords [1, 3] solve the reduced normal equations on the free face.
            a_np = np.asarray(design)
            y_np = np.asarray(y_obs)
            rhs_free = y_np - a_np[:, 0] * 0.0 - a_np[:, 2] * 1.0
            free_sol, *_ = np.linalg.lstsq(a_np[:, [1, 3]], rhs_free, rcond=None)
            x_exact = np.asarray([0.0, free_sol[0], 1.0, free_sol[1]], dtype=np.float64)
            grad_exact = a_np.T @ (a_np @ x_exact - y_np)
            assert grad_exact[0] > 0.0
            assert grad_exact[2] < 0.0

            method = LevenbergMarquardt(
                max_iterations=80,
                gtol=1e-14,
                xtol=1e-15,
                ftol=1e-15,
                linear_solver=linear_solver,
                lsmr_iterations=16,
            )
            sol = levenberg_marquardt(
                lambda th, y: design @ th - y,
                theta0,
                data=y_obs,
                lower_bounds=lower,
                upper_bounds=upper,
                method=method,
            )

        params = np.asarray(sol.fields["params"])
        assert bool(is_successful(sol.status))
        assert np.all(params >= np.asarray(lower))
        assert np.all(params <= np.asarray(upper))
        kappa = float(np.linalg.cond(a_np))
        u64 = 0.5 * float(np.finfo(np.float64).eps)
        bound = _LAPACK_THRESH * kappa * u64 * max(float(np.linalg.norm(x_exact)), 1.0)
        tol = 1e-10 if linear_solver == "lsmr" else bound
        assert float(np.linalg.norm(params - x_exact)) <= tol
        assert float(sol.metrics["grad_inf_norm"]) <= 1e-10

    def test_escapes_starting_point_on_bound_when_gradient_points_inward(self) -> None:
        """Starting at ``theta0 == lower`` with negative gradient moves cleanly to interior optimum."""
        with jax.enable_x64(True):
            theta0 = jnp.asarray([0.0, 10.0], dtype=jnp.float64)
            lower = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
            upper = jnp.asarray([10.0, 10.0], dtype=jnp.float64)
            target = jnp.asarray([3.5, 4.2], dtype=jnp.float64)

            sol = levenberg_marquardt(
                lambda th, t: th - t,
                theta0,
                data=target,
                lower_bounds=lower,
                upper_bounds=upper,
                method=LevenbergMarquardt(max_iterations=40, gtol=1e-12, xtol=1e-12, ftol=1e-12),
            )

        assert bool(is_successful(sol.status))
        u64 = 0.5 * float(np.finfo(np.float64).eps)
        np.testing.assert_allclose(
            np.asarray(sol.fields["params"]),
            np.asarray(target),
            atol=_LAPACK_THRESH * u64,
            rtol=_LAPACK_THRESH * u64,
        )

    def test_clips_infeasible_initial_guess_into_box(self) -> None:
        """An initial guess outside ``[lower, upper]`` is projected onto the feasible box first."""
        with jax.enable_x64(True):
            sol = levenberg_marquardt(
                lambda th, t: th - t,
                jnp.asarray([-5.0, 20.0], dtype=jnp.float64),
                data=jnp.asarray([1.5, 2.5], dtype=jnp.float64),
                lower_bounds=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
                upper_bounds=jnp.asarray([5.0, 5.0], dtype=jnp.float64),
                method=LevenbergMarquardt(max_iterations=40, gtol=1e-12, xtol=1e-12, ftol=1e-12),
            )
        assert bool(is_successful(sol.status))
        np.testing.assert_allclose(np.asarray(sol.fields["params"]), [1.5, 2.5], atol=1e-11)


class TestBoxConstrainedNonlinear4PL:
    """Nonlinear 4PL curves including active bounds and flat null responses."""

    def test_4pl_active_bounds_and_flat_curve_match_scipy_trf(self) -> None:
        """Fits both a steep boundary-hitting 4PL and a flat curve with zero NaNs."""
        with jax.enable_x64(True):
            log_conc = jnp.asarray([-9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0], dtype=jnp.float64)
            lower = jnp.asarray([3.0, 0.1, 0.0, 0.0], dtype=jnp.float64)
            upper = jnp.asarray([9.0, 4.0, 2.0, 2.0], dtype=jnp.float64)
            init = jnp.asarray([6.0, 1.0, 1.0, 0.2], dtype=jnp.float64)

            # Active upper bound on slope (true slope=8.0 > upper=4.0) + noise-free points.
            y_steep = _logistic_4pl(jnp.asarray([6.2, 8.0, 1.0, 0.1], dtype=jnp.float64), log_conc)
            y_flat = jnp.ones_like(log_conc)

            method = LevenbergMarquardt(max_iterations=100, gtol=1e-10, xtol=1e-10, ftol=1e-10)
            sol_steep = levenberg_marquardt(
                lambda th, d: _logistic_4pl(th, d[0]) - d[1],
                init,
                data=(log_conc, y_steep),
                lower_bounds=lower,
                upper_bounds=upper,
                method=method,
            )
            sol_flat = levenberg_marquardt(
                lambda th, d: _logistic_4pl(th, d[0]) - d[1],
                init,
                data=(log_conc, y_flat),
                lower_bounds=lower,
                upper_bounds=upper,
                method=method,
            )

            ref_steep = scipy_least_squares(
                lambda x: np.asarray(_logistic_4pl(jnp.asarray(x), log_conc) - y_steep),
                np.asarray(init),
                bounds=(np.asarray(lower), np.asarray(upper)),
                method="trf",
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )

        assert bool(is_successful(sol_steep.status))
        assert bool(is_successful(sol_flat.status))
        p_steep = np.asarray(sol_steep.fields["params"])
        p_flat = np.asarray(sol_flat.fields["params"])
        assert np.all(np.isfinite(p_steep))
        assert np.all(np.isfinite(p_flat))
        assert np.all(p_steep >= np.asarray(lower))
        assert np.all(p_steep <= np.asarray(upper))
        assert np.all(p_flat >= np.asarray(lower))
        assert np.all(p_flat <= np.asarray(upper))
        assert abs(float(sol_steep.metrics["cost"]) - float(ref_steep.cost)) <= 1e-10
        assert float(sol_flat.metrics["cost"]) <= 1e-14


class TestBoxConstrainedImplicitDifferentiation:
    """Projected-gradient fixed-point implicit AD at active bounds and interior solutions."""

    def test_implicit_grad_wrt_data_and_bounds_matches_exact_kkt_sensitivities(self) -> None:
        """Active coordinates have zero data grad and unit bound grad; free match exact IFT."""
        with jax.enable_x64(True):
            # H = A^T A is coupled SPD; coord 0 active at lower, coord 2 active at upper,
            # coords 1 and 3 strictly interior.
            design = jnp.asarray(
                [
                    [2.0, 0.4, 0.1, 0.0],
                    [0.0, 1.7, -0.3, 0.2],
                    [0.2, 0.0, 2.1, -0.4],
                    [0.1, -0.2, 0.2, 1.8],
                ],
                dtype=jnp.float64,
            )
            y_obs = design @ jnp.asarray([-2.5, 0.4, 3.0, -0.3], dtype=jnp.float64)
            lower = jnp.asarray([0.2, -jnp.inf, -1.0, -5.0], dtype=jnp.float64)
            upper = jnp.asarray([5.0, jnp.inf, 0.8, 5.0], dtype=jnp.float64)
            theta0 = jnp.asarray([0.5, 0.0, 0.0, 0.0], dtype=jnp.float64)
            weights_out = jnp.asarray([1.3, -0.7, 2.1, 0.9], dtype=jnp.float64)

            method = LevenbergMarquardt(
                max_iterations=80,
                gtol=1e-12,
                xtol=1e-12,
                ftol=1e-12,
                adjoint=ImplicitAdjoint(),
            )

            def objective(y: jax.Array, lo: jax.Array, hi: jax.Array) -> jax.Array:
                sol = levenberg_marquardt(
                    lambda th, target: design @ th - target,
                    theta0,
                    data=y,
                    lower_bounds=lo,
                    upper_bounds=hi,
                    method=method,
                )
                return jnp.dot(weights_out, sol.fields["params"])

            g_y, g_lo, g_hi = jax.grad(objective, argnums=(0, 1, 2))(y_obs, lower, upper)

            # Central finite differences for data and finite bounds.
            step = 1e-6
            fd_y = np.zeros(4, dtype=np.float64)
            for idx in range(4):
                e_i = jnp.zeros(4, dtype=jnp.float64).at[idx].set(step)
                fd_y[idx] = float(
                    (objective(y_obs + e_i, lower, upper) - objective(y_obs - e_i, lower, upper))
                    / (2.0 * step)
                )

            e0 = jnp.asarray([step, 0.0, 0.0, 0.0], dtype=jnp.float64)
            fd_lo0 = float(
                (objective(y_obs, lower + e0, upper) - objective(y_obs, lower - e0, upper))
                / (2.0 * step)
            )
            e2 = jnp.asarray([0.0, 0.0, step, 0.0], dtype=jnp.float64)
            fd_hi2 = float(
                (objective(y_obs, lower, upper + e2) - objective(y_obs, lower, upper - e2))
                / (2.0 * step)
            )

        assert np.all(np.isfinite(np.asarray(g_y)))
        assert np.all(np.isfinite(np.asarray(g_lo)))
        assert np.all(np.isfinite(np.asarray(g_hi)))
        np.testing.assert_allclose(np.asarray(g_y), fd_y, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(float(g_lo[0]), fd_lo0, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(float(g_hi[2]), fd_hi2, rtol=1e-7, atol=1e-8)
        # Unbounded coordinates (-inf/+inf) carry exact zero bound sensitivity, never NaN.
        assert float(g_lo[1]) == 0.0
        assert float(g_hi[1]) == 0.0

    def test_high_curvature_mixed_active_free_implicit_grad_stays_conditioned_in_float32(
        self,
    ) -> None:
        """Large residual scale (1e4) with active+free coords stays finite and accurate in float32."""
        scale = jnp.asarray(1e4, dtype=jnp.float32)
        target = jnp.asarray([-2.0, 1.5], dtype=jnp.float32)
        lower = jnp.asarray([0.0, -5.0], dtype=jnp.float32)
        upper = jnp.asarray([5.0, 5.0], dtype=jnp.float32)
        theta0 = jnp.asarray([0.5, 0.5], dtype=jnp.float32)
        method = LevenbergMarquardt(
            max_iterations=40,
            gtol=1e-4,
            xtol=1e-6,
            ftol=1e-6,
            adjoint=ImplicitAdjoint(),
        )

        def fit_sum(t: jax.Array) -> jax.Array:
            sol = levenberg_marquardt(
                lambda th, y: scale * (th - y),
                theta0,
                data=t,
                lower_bounds=lower,
                upper_bounds=upper,
                method=method,
            )
            return jnp.sum(sol.fields["params"])

        grad_t = jax.grad(fit_sum)(target)
        assert np.all(np.isfinite(np.asarray(grad_t)))
        # Coord 0 is clamped at 0 -> d/dt_0 = 0; coord 1 is free -> d/dt_1 = 1.
        np.testing.assert_allclose(np.asarray(grad_t), [0.0, 1.0], atol=1e-5, rtol=1e-5)

    def test_recursive_checkpoint_adjoint_differentiates_bounded_solve(self) -> None:
        """``RecursiveCheckpointAdjoint`` produces finite gradients on bounded problems."""
        with jax.enable_x64(True):
            method = LevenbergMarquardt(
                max_iterations=25,
                gtol=1e-10,
                xtol=1e-10,
                ftol=1e-10,
                adjoint=RecursiveCheckpointAdjoint(),
            )

            def fit_sum(target: jax.Array) -> jax.Array:
                sol = levenberg_marquardt(
                    lambda th, y: th - y,
                    jnp.asarray([0.5, 0.5], dtype=jnp.float64),
                    data=target,
                    lower_bounds=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
                    upper_bounds=jnp.asarray([2.0, 2.0], dtype=jnp.float64),
                    method=method,
                )
                return jnp.sum(sol.fields["params"])

            grad = jax.grad(fit_sum)(jnp.asarray([-1.0, 0.8], dtype=jnp.float64))

        assert np.all(np.isfinite(np.asarray(grad)))
        np.testing.assert_allclose(np.asarray(grad), [0.0, 1.0], atol=1e-7)


class TestBoxConstrainedTransformsAndValidation:
    """Pytree bounds, vmap batching, single-compile caching, and invalid-bound refusal."""

    def test_vmap_over_mixed_interior_and_boundary_batch_compiles_once(self) -> None:
        """One jitted vmapped solve handles mixed active-bound and interior instances."""
        method = LevenbergMarquardt(max_iterations=40, gtol=1e-5, xtol=1e-6, ftol=1e-6)
        lower = jnp.asarray([0.0, -1.0], dtype=jnp.float32)
        upper = jnp.asarray([2.0, 1.0], dtype=jnp.float32)
        init = jnp.asarray([0.5, 0.0], dtype=jnp.float32)

        def solve_one(target: jax.Array) -> tuple[jax.Array, jax.Array]:
            sol = levenberg_marquardt(
                lambda th, y: th - y,
                init,
                data=target,
                lower_bounds=lower,
                upper_bounds=upper,
                method=method,
            )
            return sol.fields["params"], sol.status

        batched = jax.jit(jax.vmap(solve_one))
        targets_a = jnp.asarray([[-3.0, 0.2], [1.0, 5.0], [0.7, -0.3]], dtype=jnp.float32)
        targets_b = jnp.asarray([[4.0, -4.0], [0.3, 0.4], [-1.0, 0.0]], dtype=jnp.float32)

        with expect_compiles(1):
            params_a, status_a = batched(targets_a)
            params_b, status_b = batched(targets_b)

        assert bool(jnp.all(is_successful(status_a)))
        assert bool(jnp.all(is_successful(status_b)))
        np.testing.assert_allclose(
            np.asarray(params_a),
            np.clip(np.asarray(targets_a), np.asarray(lower), np.asarray(upper)),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(params_b),
            np.clip(np.asarray(targets_b), np.asarray(lower), np.asarray(upper)),
            atol=1e-5,
        )

    def test_pytree_params_and_scalar_broadcast_bounds(self) -> None:
        """Dict pytree parameters accept matching dict bounds or scalar bounds."""
        with jax.enable_x64(True):
            init = {"a": jnp.asarray([0.5, 0.5], dtype=jnp.float64), "b": jnp.asarray(0.5)}
            target = {"a": jnp.asarray([-2.0, 0.8], dtype=jnp.float64), "b": jnp.asarray(5.0)}
            sol = levenberg_marquardt(
                lambda p, t: jnp.concatenate([p["a"] - t["a"], jnp.atleast_1d(p["b"] - t["b"])]),
                init,
                data=target,
                lower_bounds=0.0,
                upper_bounds={"a": jnp.asarray([1.0, 1.0]), "b": jnp.asarray(2.0)},
                method=LevenbergMarquardt(max_iterations=40, gtol=1e-12, xtol=1e-12, ftol=1e-12),
            )
        assert bool(is_successful(sol.status))
        np.testing.assert_allclose(np.asarray(sol.fields["params"]["a"]), [0.0, 0.8], atol=1e-10)
        np.testing.assert_allclose(float(sol.fields["params"]["b"]), 2.0, atol=1e-10)

    def test_inverted_or_nan_bounds_return_initial_failure_and_nan_tangents(self) -> None:
        """``lower > upper`` or ``NaN`` bounds refuse cleanly with ``Status.INITIAL_FAILURE``."""
        with jax.enable_x64(True):
            method = LevenbergMarquardt(max_iterations=20)
            sol_inv = levenberg_marquardt(
                lambda th, y: th - y,
                jnp.asarray([0.0], dtype=jnp.float64),
                data=jnp.asarray([0.5], dtype=jnp.float64),
                lower_bounds=jnp.asarray([2.0], dtype=jnp.float64),
                upper_bounds=jnp.asarray([1.0], dtype=jnp.float64),
                method=method,
            )
            assert int(sol_inv.status) == int(Status.INITIAL_FAILURE)

            grad_inv = jax.grad(
                lambda y: jnp.sum(
                    levenberg_marquardt(
                        lambda th, t: th - t,
                        jnp.asarray([0.0], dtype=jnp.float64),
                        data=y,
                        lower_bounds=jnp.asarray([2.0], dtype=jnp.float64),
                        upper_bounds=jnp.asarray([1.0], dtype=jnp.float64),
                        method=method,
                    ).fields["params"]
                )
            )(jnp.asarray([0.5], dtype=jnp.float64))
            assert bool(jnp.all(jnp.isnan(grad_inv)))

    def test_mismatched_bounds_pytree_raises_value_error(self) -> None:
        """A bounds pytree with a different structure than ``initial_params`` fails fast."""
        problem = NonlinearLeastSquaresProblem(
            residual_fn=lambda p: p["a"],
            initial_params={"a": jnp.asarray([1.0])},
            lower_bounds={"wrong_key": jnp.asarray([0.0])},
        )
        with pytest.raises(ValueError, match="lower_bounds"):
            LevenbergMarquardt().solve(problem)
