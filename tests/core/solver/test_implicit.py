"""Tests for shared pure-JAX solver dtype inference, pytree casting, and tangent solves."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import is_successful, Status
from substrax.testing import TraceCounter
from tests.jaxpr_intermediates import intermediate_shapes

from opifex.core.solver import (
    cast_inexact_pytree,
    dense_tangent_solve,
    gmres_tangent_solve,
    infer_inexact_dtype,
    lsmr_tangent_solve,
    solve_custom_root_with_aux,
    TangentSolverFn,
)
from opifex.neural.quantum.dft._fixed_point import (
    anderson_fixed_point,
    AndersonAcceleration,
)
from opifex.optimization.second_order.wrappers import BFGSSolver, OptimizationProblem
from opifex.solvers.nonlinear_least_squares import (
    LevenbergMarquardt,
    NonlinearLeastSquaresProblem,
)
from opifex.solvers.stiff_ode import InitialValueProblem, Rodas4, solve_stiff_ode
from opifex.solvers.ude import tsit5_solve, UDEConfig


class TestInferInexactDtypeAndCastPytree:
    """Verify float32 floor, weak-type scalar preservation under x64, and pytree casting."""

    def test_infer_inexact_dtype_floors_at_float32_and_preserves_weak_scalars_under_x64(
        self,
    ) -> None:
        with jax.enable_x64(True):
            assert infer_inexact_dtype() == jnp.float32
            assert infer_inexact_dtype(None, 3, True, "label", jnp.arange(4, dtype=jnp.int32)) == (
                jnp.float32
            )
            assert infer_inexact_dtype(jnp.ones(2, dtype=jnp.float16)) == jnp.float32
            assert infer_inexact_dtype(jnp.ones(2, dtype=jnp.bfloat16)) == jnp.float32

            # Python float scalars and weakly typed jax scalars must not promote float32 to float64
            vec_f32 = jnp.ones(3, dtype=jnp.float32)
            assert infer_inexact_dtype(vec_f32, 0.0, 1.0) == jnp.float32
            assert infer_inexact_dtype(vec_f32, jnp.asarray(0.0), jnp.asarray(1.0)) == jnp.float32
            # Standalone 0-D jax.Array(0.0) under x64 keeps its float64 dtype
            assert infer_inexact_dtype(jnp.array(0.0)) == jnp.float64

            # Explicit float64 arrays or numpy float64 scalars promote to float64 when x64 is active
            vec_f64 = jnp.ones(3, dtype=jnp.float64)
            assert infer_inexact_dtype(vec_f64, 0.0) == jnp.float64
            assert infer_inexact_dtype(vec_f32, vec_f64) == jnp.float64
            assert infer_inexact_dtype(vec_f32, np.float64(1.0)) == jnp.float64

            # Complex leaves preserve complex64 vs complex128
            assert infer_inexact_dtype(jnp.ones(2, dtype=jnp.complex64), 1.0j) == jnp.complex64
            assert infer_inexact_dtype(jnp.ones(2, dtype=jnp.complex128), 1.0) == jnp.complex128

    def test_cast_inexact_pytree_converts_only_inexact_leaves(self) -> None:
        with jax.enable_x64(True):
            raw_tree = {
                "weights": jnp.array([1.0, -2.0], dtype=jnp.float64),
                "half": jnp.array([0.5], dtype=jnp.float16),
                "scalar": 2.5,
                "indices": jnp.array([0, 2], dtype=jnp.int32),
                "flag": True,
            }
            cast_f32 = cast_inexact_pytree(raw_tree, jnp.dtype(jnp.float32))
            assert cast_f32["weights"].dtype == jnp.float32
            assert cast_f32["half"].dtype == jnp.float32
            assert isinstance(cast_f32["scalar"], jax.Array)
            assert cast_f32["scalar"].dtype == jnp.float32
            assert cast_f32["indices"].dtype == jnp.int32
            assert cast_f32["flag"] is True

            cast_f64 = cast_inexact_pytree(raw_tree, jnp.dtype(jnp.float64))
            assert cast_f64["weights"].dtype == jnp.float64
            assert cast_f64["half"].dtype == jnp.float64
            assert cast_f64["scalar"].dtype == jnp.float64
            assert cast_f64["indices"].dtype == jnp.int32


class TestAllSolverCallersPreserveFloat32AndFloat64UnderX64:
    """Verify all 5 pure-JAX solver callers keep float32 inputs in float32 under x64."""

    def test_levenberg_marquardt_preserves_input_dtype_under_x64(self) -> None:
        method = LevenbergMarquardt(max_iterations=25, gtol=1e-6, xtol=1e-6, ftol=1e-6)
        with jax.enable_x64(True):
            for dtype in (jnp.float32, jnp.float64):
                x0 = jnp.array([0.2, -0.3], dtype=dtype)
                target = jnp.array([1.5, -0.5], dtype=dtype)
                prob = NonlinearLeastSquaresProblem(
                    residual_fn=lambda th, tgt: th - tgt,
                    initial_params=x0,
                    data=target,
                )
                sol = method.solve(prob)
                assert bool(is_successful(sol.status))
                assert sol.fields["params"].dtype == dtype
                assert sol.fields["residuals"].dtype == dtype
                assert sol.metrics["cost"].dtype == dtype
                grad = jax.grad(
                    lambda tgt, init=x0: jnp.sum(
                        method.solve(
                            NonlinearLeastSquaresProblem(
                                residual_fn=lambda th, t: th - t,
                                initial_params=init,
                                data=tgt,
                            )
                        ).fields["params"]
                    )
                )(target)
                assert grad.dtype == dtype

    def test_rodas4_and_solve_stiff_ode_preserve_float32_with_python_float_times_under_x64(
        self,
    ) -> None:
        rodas = Rodas4(num_steps=16)
        with jax.enable_x64(True):
            for dtype in (jnp.float32, jnp.float64):
                y0 = jnp.array([1.0, -0.5], dtype=dtype)
                ivp = InitialValueProblem(
                    vector_field=lambda _t, y, scale: -scale * y,
                    y0=y0,
                    t0=0.0,
                    t1=1.0,
                    args=0.5,
                )
                sol_direct = rodas.solve(ivp)
                assert bool(is_successful(sol_direct.status))
                assert sol_direct.fields["y"].dtype == dtype
                assert sol_direct.fields["t"].dtype == dtype

                sol_fn = solve_stiff_ode(
                    lambda _t, y, scale: -scale * y,
                    y0,
                    t0=0.0,
                    t1=1.0,
                    args=0.5,
                    method=rodas,
                )
                assert bool(is_successful(sol_fn.status))
                assert sol_fn.fields["y"].dtype == dtype
                assert sol_fn.fields["t"].dtype == dtype

    def test_tsit5_solve_preserves_input_dtype_under_x64(self) -> None:
        cfg = UDEConfig(dt0=0.05, rtol=1e-5, atol=1e-6, max_steps=128)
        with jax.enable_x64(True):
            for dtype in (jnp.float32, jnp.float64):
                y0 = jnp.array([1.0, 0.5], dtype=dtype)
                ts = jnp.linspace(0.0, 0.5, 5, dtype=dtype)
                sol = tsit5_solve(
                    lambda _t, y, rate: -rate * y,
                    y0,
                    ts,
                    config=cfg,
                    args=1.0,
                )
                assert bool(is_successful(sol.status))
                assert sol.fields["y"].dtype == dtype
                assert sol.fields["t"].dtype == dtype

    def test_anderson_fixed_point_preserves_input_dtype_under_x64(self) -> None:
        anderson = AndersonAcceleration(rtol=1e-6, atol=1e-6, history_size=4)
        with jax.enable_x64(True):
            for dtype in (jnp.float32, jnp.float64):
                y0 = jnp.array([0.0, 0.2], dtype=dtype)
                sol = anderson_fixed_point(
                    lambda y, shift: 0.5 * y + shift,
                    anderson,
                    y0,
                    args=1.0,
                    max_steps=32,
                )
                assert bool(sol.is_converged)
                assert sol.value.dtype == dtype

    def test_bfgs_solver_preserves_input_dtype_under_x64(self) -> None:
        solver = BFGSSolver(max_iterations=40, rtol=1e-5, atol=1e-5)
        with jax.enable_x64(True):
            for dtype in (jnp.float32, jnp.float64):
                x0 = jnp.array([2.0, -1.5], dtype=dtype)
                prob = OptimizationProblem(
                    objective_fn=lambda x, shift: 0.5 * jnp.sum((x - shift) ** 2),
                    initial_params=x0,
                    args=1.0,
                )
                sol = solver.solve(prob)
                assert bool(is_successful(sol.status))
                assert sol.fields["params"].dtype == dtype
                assert sol.metrics["loss"].dtype == dtype


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30

# The dense solve, building its matrix two columns at a time: it must meet every contract the
# unchunked one does, wherever the tests loop over the tangent solvers.
_CHUNKED_DENSE_SOLVE = functools.partial(dense_tangent_solve, batch_size=2)


def _collect_lu_input_shapes(closed_jaxpr: object) -> list[tuple[int, ...]]:
    """Recursively collect every ``lu`` primitive's operand shape across nested jaxprs."""
    shapes: list[tuple[int, ...]] = []
    core = getattr(closed_jaxpr, "jaxpr", closed_jaxpr)
    for eqn in getattr(core, "eqns", ()):
        if eqn.primitive.name == "lu":
            shapes.extend(v.aval.shape for v in eqn.invars if hasattr(v, "aval"))
        for val in eqn.params.values():
            if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
                shapes.extend(_collect_lu_input_shapes(val))
            elif isinstance(val, tuple | list):
                for item in val:
                    if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
                        shapes.extend(_collect_lu_input_shapes(item))
    return shapes


class TestTangentSolversDenseLsmrAndGmres:
    """Verify dense LU default, matrix-free LSMR, stagnation-aware GMRES, and Higham bounds."""

    def test_nonsymmetric_indefinite_m0_50x50_and_150x150_dense_lsmr_and_gmres_stagnation(
        self,
    ) -> None:
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            for size, seed in ((50, 0), (150, 3)):
                rng = np.random.default_rng(seed)
                u_mat, _ = np.linalg.qr(rng.standard_normal((size, size)))
                v_mat, _ = np.linalg.qr(rng.standard_normal((size, size)))
                mat_np = (u_mat * np.logspace(0.0, -2.0, size)) @ v_mat.T
                norm_mat_1 = float(np.linalg.norm(mat_np, 1))
                mat = jnp.asarray(mat_np, dtype=jnp.float64)
                rhs = jnp.asarray(rng.standard_normal(size), dtype=jnp.float64)

                sol_dense = jax.jit(lambda b, m=mat: dense_tangent_solve(lambda x: m @ x, b))(rhs)
                # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
                bwd_dense = float(np.linalg.norm(np.asarray(rhs - mat @ sol_dense), 1)) / (
                    norm_mat_1 * float(np.linalg.norm(np.asarray(sol_dense), 1)) * u_64
                )
                assert bwd_dense < _LAPACK_C

                sol_lsmr = jax.jit(
                    lambda b, m=mat: lsmr_tangent_solve(lambda x: m @ x, b, rtol=4.0 * u_64)
                )(rhs)
                # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
                bwd_lsmr = float(np.linalg.norm(np.asarray(rhs - mat @ sol_lsmr), 1)) / (
                    norm_mat_1 * float(np.linalg.norm(np.asarray(sol_lsmr), 1)) * u_64
                )
                assert bwd_lsmr < _LAPACK_C

                # Default restarted GMRES (restart=32 < size) stagnates on indefinite Haar M0
                # and must halt early and emit NaN rather than returning an inaccurate vector.
                sol_gmres_default = jax.jit(
                    lambda b, m=mat: gmres_tangent_solve(lambda x: m @ x, b)
                )(rhs)
                assert bool(jnp.all(jnp.isnan(sol_gmres_default)))

            # Full-Krylov GMRES (restart=50 on 50x50) converges cleanly at working precision.
            rng50 = np.random.default_rng(0)
            u_50, _ = np.linalg.qr(rng50.standard_normal((50, 50)))
            v_50, _ = np.linalg.qr(rng50.standard_normal((50, 50)))
            mat_50_np = (u_50 * np.logspace(0.0, -2.0, 50)) @ v_50.T
            norm_50_1 = float(np.linalg.norm(mat_50_np, 1))
            cond_50_1 = float(np.linalg.cond(mat_50_np, 1))
            cond_50_t_1 = float(np.linalg.cond(mat_50_np.T, 1))
            mat_50 = jnp.asarray(mat_50_np, dtype=jnp.float64)
            rhs_50 = jnp.asarray(rng50.standard_normal(50), dtype=jnp.float64)
            sol_gmres_50 = gmres_tangent_solve(
                lambda x: mat_50 @ x, rhs_50, restart=50, rtol=4.0 * u_64
            )
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_gmres_50 = float(np.linalg.norm(np.asarray(rhs_50 - mat_50 @ sol_gmres_50), 1)) / (
                norm_50_1 * float(np.linalg.norm(np.asarray(sol_gmres_50), 1)) * u_64
            )
            assert bwd_gmres_50 < _LAPACK_C

            # Verify forward (JVP) and reverse (grad) through custom_root for dense and LSMR.
            weights = jnp.asarray(rng50.standard_normal(50), dtype=jnp.float64)
            exact_sol = jnp.linalg.solve(mat_50, rhs_50)
            expected_grad = jnp.linalg.solve(mat_50.T, weights)
            tangent_dir = jnp.asarray(rng50.standard_normal(50), dtype=jnp.float64)
            jvp_sol_exact = jnp.linalg.solve(mat_50, tangent_dir)
            expected_primal = float(jnp.dot(exact_sol, weights))
            expected_jvp = float(jnp.dot(jvp_sol_exact, weights))
            cond_primal = (
                float(np.linalg.norm(np.asarray(weights), 1))
                * float(np.linalg.norm(np.asarray(exact_sol), np.inf))
            ) / abs(expected_primal)
            cond_jvp = (
                cond_50_1
                * float(np.linalg.norm(np.asarray(weights), 1))
                * float(np.linalg.norm(np.asarray(jvp_sol_exact), np.inf))
            ) / abs(expected_jvp)
            lsmr_wp = functools.partial(lsmr_tangent_solve, rtol=4.0 * u_64)
            for t_solver in (dense_tangent_solve, lsmr_wp):

                def root_loss(theta: jax.Array, ts=t_solver) -> jax.Array:
                    y_star = jax.lax.custom_root(
                        lambda y: mat_50 @ y - theta,
                        jnp.zeros_like(theta),
                        lambda _f, _x0: jnp.linalg.solve(mat_50, theta),
                        ts,
                    )
                    return jnp.dot(y_star, weights)

                grad_theta = jax.grad(root_loss)(rhs_50)
                # LAPACK dget04: transpose square linear solve forward error (1-norm, kappa_1).
                grad_ratio = float(np.linalg.norm(np.asarray(grad_theta - expected_grad), 1)) / (
                    cond_50_t_1 * float(np.linalg.norm(np.asarray(expected_grad), 1)) * u_64
                )
                assert grad_ratio < _LAPACK_C
                primal_val, jvp_val = jax.jvp(root_loss, (rhs_50,), (tangent_dir,))
                # LAPACK dget04: scalar inner-product forward error with condition number cond_primal.
                primal_ratio = abs(float(primal_val) - expected_primal) / (
                    cond_primal * abs(expected_primal) * u_64
                )
                assert primal_ratio < _LAPACK_C
                # LAPACK dget04: scalar JVP forward error with condition number cond_jvp.
                jvp_ratio = abs(float(jvp_val) - expected_jvp) / (
                    cond_jvp * abs(expected_jvp) * u_64
                )
                assert jvp_ratio < _LAPACK_C

    def test_float32_cond_1e6_dense_default_and_lsmr_with_extended_max_steps(
        self,
    ) -> None:
        rng = np.random.default_rng(11)
        size = 16
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        u_16, _ = np.linalg.qr(rng.standard_normal((size, size)))
        v_16, _ = np.linalg.qr(rng.standard_normal((size, size)))
        mat_cond = jnp.asarray((u_16 * np.logspace(0.0, -6.0, size)) @ v_16.T, dtype=jnp.float32)
        mat_cond_64 = np.asarray(mat_cond, dtype=np.float64)
        norm_cond_1 = float(np.linalg.norm(mat_cond_64, 1))
        x_ref = jnp.linspace(-1.0, 1.0, size, dtype=jnp.float32)
        rhs = mat_cond @ x_ref
        rhs_64 = np.asarray(rhs, dtype=np.float64)

        sol_lu = dense_tangent_solve(lambda v: mat_cond @ v, rhs)
        assert bool(jnp.all(jnp.isfinite(sol_lu)))
        sol_lu_64 = np.asarray(sol_lu, dtype=np.float64)
        # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
        bwd_lu = float(np.linalg.norm(rhs_64 - mat_cond_64 @ sol_lu_64, 1)) / (
            norm_cond_1 * float(np.linalg.norm(sol_lu_64, 1)) * u_32
        )
        assert bwd_lu < _LAPACK_C

        # An exhausted iteration budget refuses (SciPy's test_maxiter runs one iteration): one
        # Golub-Kahan step cannot reach S1 at kappa = 1e6. Near the default max_steps = 160 the
        # outcome depends on the CPU's rounding, so the refusal is not asserted there. The default
        # float32 conlim 1 / (4 * u_32) ~ 4.19e6 exceeds 1e6, and max_steps=512 reaches S1.
        assert bool(
            jnp.all(jnp.isnan(lsmr_tangent_solve(lambda v: mat_cond @ v, rhs, max_steps=1)))
        )
        sol_lsmr = lsmr_tangent_solve(lambda v: mat_cond @ v, rhs, rtol=4.0 * u_32, max_steps=512)
        assert bool(jnp.all(jnp.isfinite(sol_lsmr)))
        sol_lsmr_64 = np.asarray(sol_lsmr, dtype=np.float64)
        # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
        bwd_lsmr = float(np.linalg.norm(rhs_64 - mat_cond_64 @ sol_lsmr_64, 1)) / (
            norm_cond_1 * float(np.linalg.norm(sol_lsmr_64, 1)) * u_32
        )
        assert bwd_lsmr < _LAPACK_C

    def test_nonsymmetric_200x200_cond_1e4_gmres_and_tiny_rhs_scale_invariance(self) -> None:
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            rng = np.random.default_rng(7)
            q_200, _ = np.linalg.qr(rng.standard_normal((200, 200)))
            diag_200 = np.logspace(0.0, -4.0, 200)
            raw_skew = rng.standard_normal((200, 200)) / np.sqrt(200.0)
            skew = 0.1 * (raw_skew - raw_skew.T)
            mat_200_np = q_200 @ (np.diag(diag_200) + diag_200[:, None] * skew) @ q_200.T
            mat_200 = jnp.asarray(mat_200_np, dtype=jnp.float64)
            rhs_200 = jnp.asarray(rng.standard_normal(200), dtype=jnp.float64)
            norm_200_1 = float(np.linalg.norm(mat_200_np, 1))

            sol_dense_200 = jax.jit(lambda b: dense_tangent_solve(lambda x: mat_200 @ x, b))(
                rhs_200
            )
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_dense_200 = float(
                np.linalg.norm(np.asarray(rhs_200 - mat_200 @ sol_dense_200), 1)
            ) / (norm_200_1 * float(np.linalg.norm(np.asarray(sol_dense_200), 1)) * u_64)
            assert bwd_dense_200 < _LAPACK_C

            # An exhausted cycle budget refuses with NaN (SciPy's test_maxiter runs one
            # iteration): one GMRES(32) cycle cannot reach S1 at cond = 1e4. Whether the default
            # 63-cycle budget suffices depends on the CPU's rounding, so it is not asserted.
            # Full GMRES (restart=200) has a finite-step Krylov guarantee and meets working
            # precision.
            assert bool(
                jnp.all(
                    jnp.isnan(gmres_tangent_solve(lambda x: mat_200 @ x, rhs_200, max_cycles=1))
                )
            )

            sol_gmres_200 = jax.jit(
                lambda b: gmres_tangent_solve(
                    lambda x: mat_200 @ x, b, restart=200, rtol=4.0 * u_64
                )
            )(rhs_200)
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_gmres_200 = float(
                np.linalg.norm(np.asarray(rhs_200 - mat_200 @ sol_gmres_200), 1)
            ) / (norm_200_1 * float(np.linalg.norm(np.asarray(sol_gmres_200), 1)) * u_64)
            assert bwd_gmres_200 < _LAPACK_C

            # Tiny cotangent scale (1e-20) must not exit early at x=0 due to unscaled atol
            tiny_rhs = rhs_200 * 1e-20
            sol_dense_tiny = dense_tangent_solve(lambda x: mat_200 @ x, tiny_rhs)
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_dense_tiny = float(
                np.linalg.norm(np.asarray(tiny_rhs - mat_200 @ sol_dense_tiny), 1)
            ) / (norm_200_1 * float(np.linalg.norm(np.asarray(sol_dense_tiny), 1)) * u_64)
            assert bwd_dense_tiny < _LAPACK_C

            sol_gmres_tiny = gmres_tangent_solve(
                lambda x: mat_200 @ x, tiny_rhs, restart=200, rtol=4.0 * u_64
            )
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_gmres_tiny = float(
                np.linalg.norm(np.asarray(tiny_rhs - mat_200 @ sol_gmres_tiny), 1)
            ) / (norm_200_1 * float(np.linalg.norm(np.asarray(sol_gmres_tiny), 1)) * u_64)
            assert bwd_gmres_tiny < _LAPACK_C

            # Unpreconditioned Golub-Kahan on a dense geometric spectrum with kappa=1e4 > 2000
            # does not converge in default max_steps=10*n=2000 and must emit NaN rather than an
            # inaccurate iterate, whereas on 200x200 kappa=1e2 LSMR converges cleanly.
            assert bool(jnp.all(jnp.isnan(lsmr_tangent_solve(lambda x: mat_200 @ x, rhs_200))))
            diag_c2 = np.logspace(0.0, -2.0, 200)
            mat_200_c2_np = q_200 @ (np.diag(diag_c2) + diag_c2[:, None] * skew) @ q_200.T
            mat_200_c2 = jnp.asarray(mat_200_c2_np, dtype=jnp.float64)
            norm_c2_1 = float(np.linalg.norm(mat_200_c2_np, 1))
            sol_lsmr_200 = jax.jit(
                lambda b: lsmr_tangent_solve(lambda x: mat_200_c2 @ x, b, rtol=4.0 * u_64)
            )(rhs_200)
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_lsmr_200 = float(
                np.linalg.norm(np.asarray(rhs_200 - mat_200_c2 @ sol_lsmr_200), 1)
            ) / (norm_c2_1 * float(np.linalg.norm(np.asarray(sol_lsmr_200), 1)) * u_64)
            assert bwd_lsmr_200 < _LAPACK_C
            sol_lsmr_tiny = lsmr_tangent_solve(lambda x: mat_200_c2 @ x, tiny_rhs, rtol=4.0 * u_64)
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_lsmr_tiny = float(
                np.linalg.norm(np.asarray(tiny_rhs - mat_200_c2 @ sol_lsmr_tiny), 1)
            ) / (norm_c2_1 * float(np.linalg.norm(np.asarray(sol_lsmr_tiny), 1)) * u_64)
            assert bwd_lsmr_tiny < _LAPACK_C

    def test_nonsymmetric_200x200_reverse_mode_transpose_solve(self) -> None:
        """Reverse-mode transpose_solve on 200x200 non-symmetric operators meets LAPACK bounds."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            rng = np.random.default_rng(7)
            q_200, _ = np.linalg.qr(rng.standard_normal((200, 200)))
            diag_200 = np.logspace(0.0, -4.0, 200)
            raw_skew = rng.standard_normal((200, 200)) / np.sqrt(200.0)
            skew = 0.1 * (raw_skew - raw_skew.T)
            mat_200_np = q_200 @ (np.diag(diag_200) + diag_200[:, None] * skew) @ q_200.T
            mat_200 = jnp.asarray(mat_200_np, dtype=jnp.float64)
            diag_c2 = np.logspace(0.0, -2.0, 200)
            mat_200_c2_np = q_200 @ (np.diag(diag_c2) + diag_c2[:, None] * skew) @ q_200.T
            mat_200_c2 = jnp.asarray(mat_200_c2_np, dtype=jnp.float64)
            rhs_200 = jnp.asarray(rng.standard_normal(200), dtype=jnp.float64)
            norm_200_t_1 = float(np.linalg.norm(mat_200_np.T, 1))
            norm_c2_t_1 = float(np.linalg.norm(mat_200_c2_np.T, 1))

            probe = jnp.asarray(rng.standard_normal(200), dtype=jnp.float64)
            expected_grad_200 = jnp.linalg.solve(mat_200.T, probe)
            cond_200_t_1 = float(np.linalg.cond(mat_200_np.T, 1))
            full_gmres = functools.partial(gmres_tangent_solve, restart=200, rtol=4.0 * u_64)
            for t_solver in (dense_tangent_solve, full_gmres):
                grad_200 = jax.grad(
                    lambda b, ts=t_solver: jnp.dot(ts(lambda x: mat_200 @ x, b), probe)
                )(rhs_200)
                # LAPACK dget02: transpose square system backward error (1-norm, no dimension factor).
                bwd_t = float(np.linalg.norm(np.asarray(probe - mat_200.T @ grad_200), 1)) / (
                    norm_200_t_1 * float(np.linalg.norm(np.asarray(grad_200), 1)) * u_64
                )
                assert bwd_t < _LAPACK_C
                # LAPACK dget04: transpose square system forward error (1-norm, kappa_1).
                fwd_t = float(np.linalg.norm(np.asarray(grad_200 - expected_grad_200), 1)) / (
                    cond_200_t_1 * float(np.linalg.norm(np.asarray(expected_grad_200), 1)) * u_64
                )
                assert fwd_t < _LAPACK_C

            grad_lsmr_200 = jax.grad(
                lambda b: jnp.dot(
                    lsmr_tangent_solve(lambda x: mat_200_c2 @ x, b, rtol=4.0 * u_64), probe
                )
            )(rhs_200)
            expected_grad_c2 = jnp.linalg.solve(mat_200_c2.T, probe)
            cond_c2_t_1 = float(np.linalg.cond(mat_200_c2_np.T, 1))
            # LAPACK dget02: transpose square system backward error (1-norm, no dimension factor).
            bwd_c2 = float(np.linalg.norm(np.asarray(probe - mat_200_c2.T @ grad_lsmr_200), 1)) / (
                norm_c2_t_1 * float(np.linalg.norm(np.asarray(grad_lsmr_200), 1)) * u_64
            )
            assert bwd_c2 < _LAPACK_C
            # LAPACK dget04: transpose square system forward error (1-norm, kappa_1).
            fwd_c2 = float(np.linalg.norm(np.asarray(grad_lsmr_200 - expected_grad_c2), 1)) / (
                cond_c2_t_1 * float(np.linalg.norm(np.asarray(expected_grad_c2), 1)) * u_64
            )
            assert fwd_c2 < _LAPACK_C

    def test_singular_and_stagnated_systems_return_nan_in_primal_jvp_grad_and_vmap(self) -> None:
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
            rng = np.random.default_rng(13)

            # 0) Diagonal operator with constructed ||A||_1 = 1, kappa_1 = 1e4, and known x:
            diag_vec = jnp.logspace(0.0, -4.0, 32, dtype=jnp.float64)
            x_diag_true = jnp.linspace(0.5, 2.0, 32, dtype=jnp.float64)
            b_diag = diag_vec * x_diag_true
            norm_diag_1 = 1.0
            cond_diag_1 = 1.0e4
            for krylov_s in (lsmr_tangent_solve, gmres_tangent_solve):
                sol_d = krylov_s(lambda v: diag_vec * v, b_diag, rtol=4.0 * u_64)
                # LAPACK dget02: diagonal square system backward error (1-norm, no dimension factor).
                bwd_d = float(np.linalg.norm(np.asarray(b_diag - diag_vec * sol_d), 1)) / (
                    norm_diag_1 * float(np.linalg.norm(np.asarray(sol_d), 1)) * u_64
                )
                assert bwd_d < _LAPACK_C
                # LAPACK dget04: diagonal square system forward error (1-norm, kappa_1 = 1e4).
                fwd_d = float(np.linalg.norm(np.asarray(sol_d - x_diag_true), 1)) / (
                    cond_diag_1 * float(np.linalg.norm(np.asarray(x_diag_true), 1)) * u_64
                )
                assert fwd_d < _LAPACK_C

            # 1) Consistent vs inconsistent exact singular 2x2: H = [[1, 1], [1, 1]].
            # Dense LU rejects every singular operator; Krylov solves return [0.5, 0.5] in
            # K(H, b) on consistent b = [1, 1] and refuse inconsistent b = [1, 0].
            h_sing_2 = jnp.array([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64)
            b_cons_2 = jnp.array([1.0, 1.0], dtype=jnp.float64)
            b_inc_2 = jnp.array([1.0, 0.0], dtype=jnp.float64)
            ref_cons_2 = np.array([0.5, 0.5], dtype=np.float64)
            assert bool(jnp.all(jnp.isnan(dense_tangent_solve(lambda v: h_sing_2 @ v, b_cons_2))))
            for krylov_s in (lsmr_tangent_solve, gmres_tangent_solve):
                sol_cons = krylov_s(lambda v: h_sing_2 @ v, b_cons_2)
                # LAPACK dget04: rank-1 consistent minimum-norm solve (kappa_1(H^+) = 1).
                cons_ratio = float(np.linalg.norm(np.asarray(sol_cons) - ref_cons_2, 1)) / (
                    float(np.linalg.norm(ref_cons_2, 1)) * u_64
                )
                assert cons_ratio < _LAPACK_C
            for t_solver in (
                dense_tangent_solve,
                _CHUNKED_DENSE_SOLVE,
                lsmr_tangent_solve,
                gmres_tangent_solve,
            ):
                assert bool(jnp.all(jnp.isnan(t_solver(lambda v: h_sing_2 @ v, b_inc_2))))

            # 2) Zero-row inconsistent family (A[0, :] == 0, b_0 = delta) with delta chosen
            # directly from S1 + S3 refusal inequality delta / ||b||_2 > btol + atol * conlim
            # across float32 (n = 200, where plain GMRES(32) blows up ||x|| > conlim) and
            # float64 (n = 8, 200):
            for n_zr, dt_zr, u_zr in (
                (200, jnp.float32, u_32),
                (8, jnp.float64, u_64),
                (200, jnp.float64, u_64),
            ):
                btol_zr = max(16.0 * u_zr, 1e-12)
                # atol * conlim = u * (1 / (sqrt(n) * u)) = 1 / sqrt(n)
                tau_refuse = btol_zr + 1.0 / math.sqrt(n_zr)
                ratio_target = min(2.0 * tau_refuse, 0.9)
                delta_zr = ratio_target / math.sqrt(1.0 - ratio_target**2)
                b_rest = jnp.ones(n_zr - 1, dtype=dt_zr) / math.sqrt(n_zr - 1)
                b_zr = jnp.concatenate([jnp.array([delta_zr], dtype=dt_zr), b_rest])
                diag_zr = jnp.ones(n_zr, dtype=dt_zr).at[0].set(0.0)
                for t_solver in (
                    dense_tangent_solve,
                    _CHUNKED_DENSE_SOLVE,
                    lsmr_tangent_solve,
                    gmres_tangent_solve,
                ):
                    out_zr = t_solver(lambda v, d=diag_zr: d * v, b_zr)
                    assert bool(jnp.all(jnp.isnan(out_zr)))

            # 3) Exact duplicate-row inconsistent 16x16 and 160x160 with bitwise precondition.
            for n_dup in (16, 160):
                u_d, _ = np.linalg.qr(rng.standard_normal((n_dup, n_dup)))
                v_d, _ = np.linalg.qr(rng.standard_normal((n_dup, n_dup)))
                base_d = jnp.asarray(
                    (u_d * np.linspace(1.0, 0.7, n_dup)) @ v_d.T, dtype=jnp.float64
                )
                mat_dup = base_d.at[-1].set(base_d[0])
                # Row -1 is a copy of row 0, so the matrix is singular by construction:
                np.testing.assert_array_equal(np.asarray(mat_dup[0]), np.asarray(mat_dup[-1]))
                b_dup = jnp.zeros(n_dup, dtype=jnp.float64).at[0].set(1.0).at[-1].set(-1.0)
                for t_solver in (
                    dense_tangent_solve,
                    _CHUNKED_DENSE_SOLVE,
                    lsmr_tangent_solve,
                    gmres_tangent_solve,
                ):
                    assert bool(jnp.all(jnp.isnan(t_solver(lambda x, m=mat_dup: m @ x, b_dup))))

    def test_refused_primal_derivatives_and_rounding_singular_perturbations(self) -> None:
        """Refused solves poison jvp/grad/jacfwd/jacrev and reject 200 singular perturbations."""
        with jax.enable_x64(True):
            # 1) Refused-primal derivatives: along db in range(A) with dA = 0 (the case
            # that escapes unguarded custom_linear_solve), along dA != 0 with db = 0, and
            # across grad, jacfwd, and jacrev — all must be NaN!
            mat_refused = jnp.diag(jnp.array([2.0, 0.0], dtype=jnp.float64))
            b_refused = jnp.array([1.0, 1.0], dtype=jnp.float64)
            db_in_range = jnp.array([1.0, 0.0], dtype=jnp.float64)
            da_pert = jnp.diag(jnp.array([1.0, 0.0], dtype=jnp.float64))
            for t_solver in (
                dense_tangent_solve,
                _CHUNKED_DENSE_SOLVE,
                lsmr_tangent_solve,
                gmres_tangent_solve,
            ):
                solve_ab = lambda m, b, ts=t_solver: ts(lambda v: m @ v, b)
                p_db, t_db = jax.jvp(
                    solve_ab, (mat_refused, b_refused), (jnp.zeros_like(mat_refused), db_in_range)
                )
                assert bool(jnp.all(jnp.isnan(p_db)))
                assert bool(jnp.all(jnp.isnan(t_db)))

                p_da, t_da = jax.jvp(
                    solve_ab, (mat_refused, b_refused), (da_pert, jnp.zeros_like(b_refused))
                )
                assert bool(jnp.all(jnp.isnan(p_da)))
                assert bool(jnp.all(jnp.isnan(t_da)))

                g_b = jax.grad(lambda b, ts=t_solver: jnp.sum(ts(lambda v: mat_refused @ v, b)))(
                    b_refused
                )
                assert bool(jnp.all(jnp.isnan(g_b)))
                assert bool(
                    jnp.all(
                        jnp.isnan(
                            jax.jacfwd(lambda b, ts=t_solver: ts(lambda v: mat_refused @ v, b))(
                                b_refused
                            )
                        )
                    )
                )
                assert bool(
                    jnp.all(
                        jnp.isnan(
                            jax.jacrev(lambda b, ts=t_solver: ts(lambda v: mat_refused @ v, b))(
                                b_refused
                            )
                        )
                    )
                )

            # 2) 200 rounding-level perturbations of mat_sing_16:
            rng = np.random.default_rng(131)
            u_16, _ = np.linalg.qr(rng.standard_normal((16, 16)))
            v_16, _ = np.linalg.qr(rng.standard_normal((16, 16)))
            sing_vals_16 = np.ones(16)
            sing_vals_16[-1] = 0.0
            base_sing_16 = (u_16 * sing_vals_16) @ v_16.T
            rhs_16 = jnp.ones(16, dtype=jnp.float64)
            j_dense = jax.jit(lambda m, b: dense_tangent_solve(lambda x: m @ x, b))
            j_lsmr = jax.jit(lambda m, b: lsmr_tangent_solve(lambda x: m @ x, b))
            j_gmres = jax.jit(lambda m, b: gmres_tangent_solve(lambda x: m @ x, b))
            for seed in range(200):
                pert_rng = np.random.default_rng(1000 + seed)
                pert_16 = jnp.asarray(
                    base_sing_16
                    * (1.0 + 2.220446049250313e-16 * pert_rng.standard_normal((16, 16))),
                    dtype=jnp.float64,
                )
                assert bool(jnp.all(jnp.isnan(j_dense(pert_16, rhs_16))))
                assert bool(jnp.all(jnp.isnan(j_lsmr(pert_16, rhs_16))))
                assert bool(jnp.all(jnp.isnan(j_gmres(pert_16, rhs_16))))

    def test_krylov_residual_ceiling_boundary_and_mixed_vmap_batch(self) -> None:
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            # 1) Krylov acceptance vs refusal boundaries in float64:
            # - kappa = 1e6: accepted by dense LU, LSMR, and GMRES.
            # - kappa = 1e12: accepted by dense LU and full-reorthogonalized 16-step GMRES
            #   (backward-stable within Higham Eq. 17.33c), while unpreconditioned Golub-Kahan
            #   LSMR hits max_steps (istop = 7) and refuses; with pure relative residual
            #   atol = 0.0, GMRES also refuses kappa = 1e12!
            # - kappa = 1e16 (> conlim = 1 / (4 * u_64)): refused by all three solvers via S3.
            rng_b = np.random.default_rng(42)
            u_b, _ = np.linalg.qr(rng_b.standard_normal((16, 16)))
            v_b, _ = np.linalg.qr(rng_b.standard_normal((16, 16)))
            rhs_b = jnp.asarray(rng_b.standard_normal(16), dtype=jnp.float64)
            mat_k6 = jnp.asarray((u_b * np.logspace(0.0, -6.0, 16)) @ v_b.T, dtype=jnp.float64)
            mat_k12 = jnp.asarray((u_b * np.logspace(0.0, -12.0, 16)) @ v_b.T, dtype=jnp.float64)
            mat_k16 = jnp.asarray((u_b * np.logspace(0.0, -16.0, 16)) @ v_b.T, dtype=jnp.float64)
            for t_solver in (
                dense_tangent_solve,
                _CHUNKED_DENSE_SOLVE,
                lsmr_tangent_solve,
                gmres_tangent_solve,
            ):
                assert bool(jnp.all(jnp.isfinite(t_solver(lambda x: mat_k6 @ x, rhs_b))))
                assert bool(jnp.all(jnp.isnan(t_solver(lambda x: mat_k16 @ x, rhs_b))))
            assert bool(jnp.all(jnp.isfinite(dense_tangent_solve(lambda x: mat_k12 @ x, rhs_b))))
            sol_gm_k12 = gmres_tangent_solve(lambda x: mat_k12 @ x, rhs_b)
            assert bool(jnp.all(jnp.isfinite(sol_gm_k12)))
            norm_k12_1 = float(np.linalg.norm(np.asarray(mat_k12), 1))
            # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
            bwd_gm_k12 = float(np.linalg.norm(np.asarray(rhs_b - mat_k12 @ sol_gm_k12), 1)) / (
                norm_k12_1 * float(np.linalg.norm(np.asarray(sol_gm_k12), 1)) * u_64
            )
            assert bwd_gm_k12 < _LAPACK_C
            assert bool(jnp.all(jnp.isnan(lsmr_tangent_solve(lambda x: mat_k12 @ x, rhs_b))))
            assert bool(
                jnp.all(jnp.isnan(gmres_tangent_solve(lambda x: mat_k12 @ x, rhs_b, atol=0.0)))
            )

    def test_mixed_vmap_batch_tangent_solvers(self) -> None:
        """Mixed vmap batch holds accepted, singular, and zero-RHS lanes across JVP/VJP/Jacobians."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            mat_zero_8 = jnp.eye(8, dtype=jnp.float64).at[-1, -1].set(0.0)
            mats_batch = jnp.stack([jnp.eye(8, dtype=jnp.float64) * 2.0, mat_zero_8, jnp.eye(8)])
            rhs_batch = jnp.stack(
                [
                    jnp.ones(8, dtype=jnp.float64) * 4.0,
                    jnp.ones(8, dtype=jnp.float64),
                    jnp.zeros(8, dtype=jnp.float64),
                ]
            )
            da_batch = jnp.stack(
                [
                    0.25 * jnp.eye(8, dtype=jnp.float64),
                    0.1 * jnp.eye(8, dtype=jnp.float64),
                    0.5 * jnp.eye(8, dtype=jnp.float64),
                ]
            )
            db_batch = jnp.ones_like(rhs_batch)
            # For lane 0: A = 2 I, x = 2 * 1, dA = 0.25 I, db = 1 ->
            # -A^{-1} dA x + A^{-1} db = -0.5 * 0.25 * 2 + 0.5 * 1 = 0.25.
            # For lane 2: A = I, x = 0, db = 1 -> -A^{-1} dA (0) + I^{-1} 1 = 1.0.
            cotangent_w = jnp.linspace(0.5, 1.2, 8, dtype=jnp.float64)
            half_eye_8 = 0.5 * jnp.eye(8, dtype=jnp.float64)
            ref_vmap_0 = np.full(8, 2.0, dtype=np.float64)
            ref_jvp_0 = np.full(8, 0.25, dtype=np.float64)
            ref_jvp_2 = np.full(8, 1.0, dtype=np.float64)
            ref_vjp_0 = 0.5 * np.asarray(cotangent_w)
            ref_vjp_2 = np.asarray(cotangent_w)
            ref_eye_flat = np.ravel(np.asarray(half_eye_8))
            for t_solver in (
                dense_tangent_solve,
                _CHUNKED_DENSE_SOLVE,
                lsmr_tangent_solve,
                gmres_tangent_solve,
            ):
                batch_fn = jax.vmap(lambda m, b, ts=t_solver: ts(lambda v: m @ v, b))
                vmapped = batch_fn(mats_batch, rhs_batch)
                # LAPACK dget04: scaled-identity square system forward error (kappa_1 = 1).
                vmap0_ratio = float(np.linalg.norm(np.asarray(vmapped[0]) - ref_vmap_0, 1)) / (
                    float(np.linalg.norm(ref_vmap_0, 1)) * u_64
                )
                assert vmap0_ratio < _LAPACK_C
                assert bool(jnp.all(jnp.isnan(vmapped[1])))
                np.testing.assert_array_equal(np.asarray(vmapped[2]), np.zeros(8))

                _, jvp_ab = jax.jvp(batch_fn, (mats_batch, rhs_batch), (da_batch, db_batch))
                # LAPACK dget04: JVP tangent solve forward error on 2*I and I (kappa_1 = 1).
                jvp0_ratio = float(np.linalg.norm(np.asarray(jvp_ab[0]) - ref_jvp_0, 1)) / (
                    float(np.linalg.norm(ref_jvp_0, 1)) * u_64
                )
                jvp2_ratio = float(np.linalg.norm(np.asarray(jvp_ab[2]) - ref_jvp_2, 1)) / (
                    float(np.linalg.norm(ref_jvp_2, 1)) * u_64
                )
                assert jvp0_ratio < _LAPACK_C
                assert bool(jnp.all(jnp.isnan(jvp_ab[1])))
                assert jvp2_ratio < _LAPACK_C

                vjp_lanes = jax.vmap(
                    lambda m, b, ts=t_solver: jax.grad(
                        lambda rhs_one: jnp.dot(ts(lambda v: m @ v, rhs_one), cotangent_w)
                    )(b)
                )(mats_batch, rhs_batch[:3])
                # LAPACK dget04: VJP transpose solve forward error on 2*I and I (kappa_1 = 1).
                vjp0_ratio = float(np.linalg.norm(np.asarray(vjp_lanes[0]) - ref_vjp_0, 1)) / (
                    float(np.linalg.norm(ref_vjp_0, 1)) * u_64
                )
                vjp2_ratio = float(np.linalg.norm(np.asarray(vjp_lanes[2]) - ref_vjp_2, 1)) / (
                    float(np.linalg.norm(ref_vjp_2, 1)) * u_64
                )
                assert vjp0_ratio < _LAPACK_C
                assert bool(jnp.all(jnp.isnan(vjp_lanes[1])))
                assert vjp2_ratio < _LAPACK_C

                jf_lanes = jax.vmap(
                    lambda m, b, ts=t_solver: jax.jacfwd(lambda r: ts(lambda v: m @ v, r))(b)
                )(mats_batch[:2], rhs_batch[:2])
                jr_lanes = jax.vmap(
                    lambda m, b, ts=t_solver: jax.jacrev(lambda r: ts(lambda v: m @ v, r))(b)
                )(mats_batch[:2], rhs_batch[:2])
                # LAPACK dget04: Jacobian forward error on 2*I (kappa_1 = 1, flattened 1-norm).
                jf_ratio = float(
                    np.linalg.norm(np.ravel(np.asarray(jf_lanes[0])) - ref_eye_flat, 1)
                ) / (float(np.linalg.norm(ref_eye_flat, 1)) * u_64)
                jr_ratio = float(
                    np.linalg.norm(np.ravel(np.asarray(jr_lanes[0])) - ref_eye_flat, 1)
                ) / (float(np.linalg.norm(ref_eye_flat, 1)) * u_64)
                assert jf_ratio < _LAPACK_C
                assert jr_ratio < _LAPACK_C
                assert bool(jnp.all(jnp.isnan(jf_lanes[1])))
                assert bool(jnp.all(jnp.isnan(jr_lanes[1])))

    def test_solve_custom_root_with_aux_uses_is_successful_predicate(self) -> None:
        """solve_custom_root_with_aux preserves 1st/2nd-order tangents on ok codes and NaNs others."""
        for ok_status in (Status.SUCCESS, Status.TERMINATED, Status.STALLED_SUCCESS):

            def ok_loss(target: jax.Array, st=ok_status) -> jax.Array:
                sol, status, steps = solve_custom_root_with_aux(
                    lambda x: 2.0 * x - target,
                    jnp.zeros_like(target),
                    lambda _x0: (
                        0.5 * target,
                        jnp.int32(int(st)),
                        jnp.int32(3),
                    ),
                    dense_tangent_solve,
                )
                assert int(status) == int(st)
                assert int(steps) == 3
                return 0.5 * jnp.sum(sol**2)

            # sol = 0.5 * target -> ok_loss = 0.125 * target^2 -> grad = 0.25 * target = 1.0 at 4.0,
            # hessian = 0.25 exact in binary floating point!
            pt = jnp.float32(4.0)
            assert float(jax.grad(ok_loss)(pt)) == 1.0
            (val_p, grad_p), (val_dot, grad_dot) = jax.jvp(
                jax.value_and_grad(ok_loss), (pt,), (jnp.float32(1.0),)
            )
            assert float(val_p) == 2.0
            assert float(grad_p) == 1.0
            assert float(val_dot) == 1.0
            assert float(grad_dot) == 0.25

        for bad_status in (Status.MAX_ITERS, Status.INITIAL_FAILURE):

            def bad_loss(target: jax.Array, st=bad_status) -> jax.Array:
                sol, _status, _steps = solve_custom_root_with_aux(
                    lambda x: 2.0 * x - target,
                    jnp.zeros_like(target),
                    lambda _x0: (0.5 * target, jnp.int32(int(st)), jnp.int32(0)),
                    dense_tangent_solve,
                )
                return jnp.sum(sol)

            def bad_quad_loss(target: jax.Array, st=bad_status) -> jax.Array:
                sol, _status, _steps = solve_custom_root_with_aux(
                    lambda x: 2.0 * x - target,
                    jnp.zeros_like(target),
                    lambda _x0: (0.5 * target, jnp.int32(int(st)), jnp.int32(0)),
                    dense_tangent_solve,
                )
                return 0.5 * jnp.sum(sol**2)

            pt_bad = jnp.float32(4.0)
            assert bool(jnp.isnan(jax.grad(bad_loss)(pt_bad)))
            assert bool(jnp.isnan(jax.jacfwd(bad_loss)(pt_bad)))
            # Higher-order guard check: outer JVP / jacfwd of value_and_grad must poison
            # value_dot and grad on linear losses, and also grad_dot on nonlinear losses where
            # the gradient depends on the guarded primal!
            (b_val, b_grad), (b_val_dot, _) = jax.jvp(
                jax.value_and_grad(bad_loss), (pt_bad,), (jnp.float32(1.0),)
            )
            assert float(b_val) == 2.0
            assert bool(jnp.isnan(b_grad))
            assert bool(jnp.isnan(b_val_dot))
            jf_val_dot, _ = jax.jacfwd(jax.value_and_grad(bad_loss))(pt_bad)
            assert bool(jnp.isnan(jf_val_dot))

            (bq_val, bq_grad), (bq_val_dot, bq_grad_dot) = jax.jvp(
                jax.value_and_grad(bad_quad_loss), (pt_bad,), (jnp.float32(1.0),)
            )
            assert float(bq_val) == 2.0
            assert bool(jnp.isnan(bq_grad))
            assert bool(jnp.isnan(bq_val_dot))
            assert bool(jnp.isnan(bq_grad_dot))
            jfq_val_dot, jfq_grad_dot = jax.jacfwd(jax.value_and_grad(bad_quad_loss))(pt_bad)
            assert bool(jnp.isnan(jfq_val_dot))
            assert bool(jnp.isnan(jfq_grad_dot))

    def test_krylov_parameter_validation_raises_value_error(self) -> None:
        """gmres_tangent_solve and lsmr_tangent_solve reject invalid limits and tolerances."""
        op = lambda v: v
        rhs = jnp.ones(2, dtype=jnp.float32)
        with pytest.raises(ValueError, match="restart"):
            gmres_tangent_solve(op, rhs, restart=0)
        with pytest.raises(ValueError, match="stagnation_iters"):
            gmres_tangent_solve(op, rhs, stagnation_iters=0)
        with pytest.raises(ValueError, match="max_cycles"):
            gmres_tangent_solve(op, rhs, max_cycles=0)
        with pytest.raises(ValueError, match="rtol"):
            gmres_tangent_solve(op, rhs, rtol=0.0)
        with pytest.raises(ValueError, match="rtol"):
            gmres_tangent_solve(op, rhs, rtol=-1e-6)
        with pytest.raises(ValueError, match="atol"):
            gmres_tangent_solve(op, rhs, atol=-1e-8)
        with pytest.raises(ValueError, match="conlim"):
            gmres_tangent_solve(op, rhs, conlim=0.0)

        with pytest.raises(ValueError, match="rtol"):
            lsmr_tangent_solve(op, rhs, rtol=0.0)
        with pytest.raises(ValueError, match="atol"):
            lsmr_tangent_solve(op, rhs, atol=-1e-8)
        with pytest.raises(ValueError, match="max_steps"):
            lsmr_tangent_solve(op, rhs, max_steps=0)
        with pytest.raises(ValueError, match="conlim"):
            lsmr_tangent_solve(op, rhs, conlim=0.0)
        with pytest.raises(ValueError, match="reorthogonalize"):
            lsmr_tangent_solve(op, rhs, reorthogonalize=-1)
        with pytest.raises(ValueError, match="reorthogonalize"):
            lsmr_tangent_solve(op, rhs, reorthogonalize=True)

    def test_float32_accuracy_and_single_trace_compilation_caching(self) -> None:
        rng = np.random.default_rng(29)
        size = 24
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        u_24, _ = np.linalg.qr(rng.standard_normal((size, size)))
        v_24, _ = np.linalg.qr(rng.standard_normal((size, size)))
        mat_24 = jnp.asarray((u_24 * np.linspace(1.0, 0.2, size)) @ v_24.T, dtype=jnp.float32)
        mat_24_64 = np.asarray(mat_24, dtype=np.float64)
        norm_24_1 = float(np.linalg.norm(mat_24_64, 1))
        cond_24_1 = float(np.linalg.cond(mat_24_64, 1))
        rhs_a = jnp.asarray(rng.standard_normal((4, size)), dtype=jnp.float32)
        rhs_a_64 = np.asarray(rhs_a, dtype=np.float64)
        rhs_b = rhs_a * jnp.float32(0.5)
        ref_a = np.linalg.solve(mat_24_64, rhs_a_64.T).T

        for t_solver in (
            dense_tangent_solve,
            _CHUNKED_DENSE_SOLVE,
            lsmr_tangent_solve,
            gmres_tangent_solve,
        ):
            counter = TraceCounter()
            batched_solve = jax.jit(
                counter.wrap(jax.vmap(lambda b, ts=t_solver: ts(lambda x: mat_24 @ x, b)))
            )
            with counter.expect(new_traces=1):
                out_a = batched_solve(rhs_a)
            with counter.expect(new_traces=0):
                out_b = batched_solve(rhs_b)

            assert out_a.dtype == jnp.float32
            out_a_64 = np.asarray(out_a, dtype=np.float64)
            out_b_64 = np.asarray(out_b, dtype=np.float64)
            # LAPACK dget02: max per-RHS square backward error (1-norm, no dimension factor).
            res_1 = np.sum(np.abs(rhs_a_64 - out_a_64 @ mat_24_64.T), axis=-1)
            x_1 = np.sum(np.abs(out_a_64), axis=-1)
            bwd_batch = float(np.max(res_1 / (norm_24_1 * x_1 * u_32)))
            assert bwd_batch < _LAPACK_C
            # LAPACK dget04: max per-RHS square forward error (1-norm, kappa_1, no dimension factor).
            err_a_1 = np.sum(np.abs(out_a_64 - ref_a), axis=-1)
            err_b_1 = np.sum(np.abs(out_b_64 - 0.5 * ref_a), axis=-1)
            ref_1 = np.sum(np.abs(ref_a), axis=-1)
            fwd_batch_a = float(np.max(err_a_1 / (cond_24_1 * ref_1 * u_32)))
            fwd_batch_b = float(np.max(err_b_1 / (cond_24_1 * (0.5 * ref_1) * u_32)))
            assert fwd_batch_a < _LAPACK_C
            assert fwd_batch_b < _LAPACK_C

        # Complex64 linear systems across dense LU, Hermitian-adjoint LSMR, and GMRES:
        mat_c = jnp.array(
            [[2.0 + 1.0j, 0.5 - 0.3j], [-0.2 + 0.4j, 3.0 - 0.5j]], dtype=jnp.complex64
        )
        rhs_c = jnp.array([1.0 + 0.5j, -0.5 + 1.2j], dtype=jnp.complex64)
        mat_c_128 = np.asarray(mat_c, dtype=np.complex128)
        rhs_c_128 = np.asarray(rhs_c, dtype=np.complex128)
        norm_c_1 = float(np.linalg.norm(mat_c_128, 1))
        for t_solver in (
            dense_tangent_solve,
            _CHUNKED_DENSE_SOLVE,
            lsmr_tangent_solve,
            gmres_tangent_solve,
        ):
            sol_c = t_solver(lambda v: mat_c @ v, rhs_c)
            assert sol_c.dtype == jnp.complex64
            sol_c_128 = np.asarray(sol_c, dtype=np.complex128)
            # LAPACK cget02/dget02: complex square system backward error (1-norm, no dimension factor).
            bwd_c = float(np.linalg.norm(rhs_c_128 - mat_c_128 @ sol_c_128, 1)) / (
                norm_c_1 * float(np.linalg.norm(sol_c_128, 1)) * u_32
            )
            assert bwd_c < _LAPACK_C

    def test_dense_tangent_solve_factors_operator_once_under_batched_rhs_and_jacrev(
        self,
    ) -> None:
        """When only the RHS is batched (vmap over RHS or jacrev of custom_root),
        dense_tangent_solve must materialize and LU-factor an unbatched (n, n) Jacobian."""
        mat_16 = jnp.eye(16, dtype=jnp.float32) * 2.0 + 0.1 * jnp.ones((16, 16), dtype=jnp.float32)
        rhs_batch = jnp.ones((8, 16), dtype=jnp.float32)

        jaxpr_vmap = jax.make_jaxpr(
            jax.vmap(lambda b: dense_tangent_solve(lambda x: mat_16 @ x, b))
        )(rhs_batch)
        vmap_lu_shapes = _collect_lu_input_shapes(jaxpr_vmap)
        assert vmap_lu_shapes
        assert all(shape == (16, 16) for shape in vmap_lu_shapes)

        def root_fn(theta: jax.Array) -> jax.Array:
            return jax.lax.custom_root(
                lambda y: mat_16 @ y - theta,
                jnp.zeros_like(theta),
                lambda _f, _x0: jnp.linalg.solve(mat_16, theta),
                dense_tangent_solve,
            )

        jaxpr_jacrev = jax.make_jaxpr(jax.jacrev(root_fn))(jnp.ones(16, dtype=jnp.float32))
        jacrev_lu_shapes = _collect_lu_input_shapes(jaxpr_jacrev)
        assert jacrev_lu_shapes
        assert all(shape == (16, 16) for shape in jacrev_lu_shapes)

    def test_lsmr_float32_reorthogonalization_spd_and_nonsymmetric(self) -> None:
        """Full CGS2 reorthogonalization rescues float32 n=200 kappa in {1e3, 1e4} SPD and
        nonsymmetric solves (while reorthogonalize=0 returns NaN), agrees with local window
        where both converge, and traces once per static window."""
        rng = np.random.default_rng(0)
        dim = 200
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        q_a, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        q_b, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        rhs = jnp.asarray(rng.standard_normal(dim).astype(np.float32))

        for kappa in (1.0e3, 1.0e4):
            svals = np.logspace(0.0, -math.log10(kappa), dim)
            spd_mat = jnp.asarray((q_a * svals) @ q_a.T, dtype=jnp.float32)
            nonsym_mat = jnp.asarray((q_a * svals) @ q_b.T, dtype=jnp.float32)
            rhs_64 = np.asarray(rhs, dtype=np.float64)
            for op_mat in (spd_mat, nonsym_mat):
                op_64 = np.asarray(op_mat, dtype=np.float64)
                norm_op_1 = float(np.linalg.norm(op_64, 1))
                cond_op_1 = float(np.linalg.cond(op_64, 1))
                ref_sol = np.linalg.solve(op_64, rhs_64)
                ref_norm_1 = float(np.linalg.norm(ref_sol, 1))
                refused_0 = lsmr_tangent_solve(lambda v, m=op_mat: m @ v, rhs, reorthogonalize=0)
                assert bool(jnp.all(jnp.isnan(refused_0)))
                accepted_full = lsmr_tangent_solve(
                    lambda v, m=op_mat: m @ v, rhs, reorthogonalize=dim
                )
                assert bool(jnp.all(jnp.isfinite(accepted_full)))
                acc_64 = np.asarray(accepted_full, dtype=np.float64)
                # LAPACK dget02: square linear system backward error (1-norm, no dimension factor).
                bwd_full = float(np.linalg.norm(rhs_64 - op_64 @ acc_64, 1)) / (
                    norm_op_1 * float(np.linalg.norm(acc_64, 1)) * u_32
                )
                # LAPACK dget04: square linear system forward error (1-norm, kappa_1, no dimension factor).
                fwd_full = float(np.linalg.norm(acc_64 - ref_sol, 1)) / (
                    cond_op_1 * ref_norm_1 * u_32
                )
                assert bwd_full < _LAPACK_C
                assert fwd_full < _LAPACK_C

                if kappa == 1.0e3:
                    local_50 = lsmr_tangent_solve(
                        lambda v, m=op_mat: m @ v, rhs, reorthogonalize=50
                    )
                    assert bool(jnp.all(jnp.isfinite(local_50)))
                    # LAPACK dget04: square linear system forward error (1-norm, kappa_1, no dimension factor).
                    fwd_local = float(
                        np.linalg.norm(np.asarray(local_50, dtype=np.float64) - ref_sol, 1)
                    ) / (cond_op_1 * ref_norm_1 * u_32)
                    assert fwd_local < _LAPACK_C

        spd_1e3 = jnp.asarray((q_a * np.logspace(0.0, -3.0, dim)) @ q_a.T, dtype=jnp.float32)
        counter = TraceCounter()
        jitted_reorth = jax.jit(
            counter.wrap(
                lambda b_in: lsmr_tangent_solve(lambda v: spd_1e3 @ v, b_in, reorthogonalize=dim)
            )
        )
        with counter.expect(new_traces=1):
            out_1 = jitted_reorth(rhs)
        with counter.expect(new_traces=0):
            out_2 = jitted_reorth(0.5 * rhs)
        assert bool(jnp.all(jnp.isfinite(out_1))) and bool(jnp.all(jnp.isfinite(out_2)))

    def test_lsmr_reorthogonalization_vmap_and_ad(self) -> None:
        """Reorthogonalized lsmr_tangent_solve composes with vmap (mixed acceptance) and
        jvp/vjp/grad within LAPACK forward-error bounds."""
        n_ad = 32
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        kappa_ad = 2.0
        mat_ok = jnp.diag(jnp.linspace(1.0, 2.0, n_ad, dtype=jnp.float32))
        mat_sing = jnp.diag(
            jnp.concatenate([jnp.zeros(1, dtype=jnp.float32), jnp.linspace(1.0, 2.0, n_ad - 1)])
        )
        mats_v = jnp.stack([mat_ok, mat_sing])
        rhs_v = jnp.ones((2, n_ad), dtype=jnp.float32)
        vmap_out = jax.jit(
            jax.vmap(lambda m, b: lsmr_tangent_solve(lambda v: m @ v, b, reorthogonalize=n_ad))
        )(mats_v, rhs_v)
        assert bool(jnp.all(jnp.isfinite(vmap_out[0])))
        assert bool(jnp.all(jnp.isnan(vmap_out[1])))

        b_ad = jnp.linspace(0.5, 1.5, n_ad, dtype=jnp.float32)
        db_ad = jnp.ones(n_ad, dtype=jnp.float32)
        da_ad = 0.1 * jnp.eye(n_ad, dtype=jnp.float32)
        solve_reorth = lambda m, b: lsmr_tangent_solve(
            lambda v: m @ v, b, rtol=4.0 * u_32, reorthogonalize=n_ad
        )
        primal_ad, jvp_ad = jax.jvp(solve_reorth, (mat_ok, b_ad), (da_ad, db_ad))
        inv_diag = 1.0 / np.asarray(jnp.diag(mat_ok), dtype=np.float64)
        expected_primal = inv_diag * np.asarray(b_ad, dtype=np.float64)
        expected_jvp = inv_diag * (np.asarray(db_ad, dtype=np.float64) - 0.1 * expected_primal)
        # LAPACK dget04: diagonal square system forward error (1-norm, kappa_1 = 2, no dimension factor).
        primal_ratio = float(
            np.linalg.norm(np.asarray(primal_ad, dtype=np.float64) - expected_primal, 1)
        ) / (kappa_ad * float(np.linalg.norm(expected_primal, 1)) * u_32)
        jvp_ratio = float(
            np.linalg.norm(np.asarray(jvp_ad, dtype=np.float64) - expected_jvp, 1)
        ) / (kappa_ad * float(np.linalg.norm(expected_jvp, 1)) * u_32)
        assert primal_ratio < _LAPACK_C
        assert jvp_ratio < _LAPACK_C
        _, vjp_fn = jax.vjp(lambda b: solve_reorth(mat_ok, b), b_ad)
        cot = jnp.linspace(-1.0, 1.0, n_ad, dtype=jnp.float32)
        (vjp_b,) = vjp_fn(cot)
        grad_b = jax.grad(lambda b: jnp.dot(solve_reorth(mat_ok, b), cot))(b_ad)
        expected_vjp = inv_diag * np.asarray(cot, dtype=np.float64)
        # LAPACK dget04: diagonal transpose solve forward error (1-norm, kappa_1 = 2, no dimension factor).
        vjp_ratio = float(np.linalg.norm(np.asarray(vjp_b, dtype=np.float64) - expected_vjp, 1)) / (
            kappa_ad * float(np.linalg.norm(expected_vjp, 1)) * u_32
        )
        grad_ratio = float(
            np.linalg.norm(np.asarray(grad_b, dtype=np.float64) - expected_vjp, 1)
        ) / (kappa_ad * float(np.linalg.norm(expected_vjp, 1)) * u_32)
        assert vjp_ratio < _LAPACK_C
        assert grad_ratio < _LAPACK_C


@pytest.mark.parametrize("batch_size", [1, 3, 8])
def test_a_chunked_dense_solve_equals_the_unchunked_one_exactly(batch_size: int) -> None:
    """The operator's columns are the same numbers however many are built at a time, so the LU
    factors, the conditioning verdict and the solution are identical."""
    with jax.enable_x64(True):
        mat = jnp.asarray(np.arange(1.0, 50.0).reshape(7, 7) * 0.125 + 2.0 * np.eye(7))
        rhs = jnp.asarray(np.linspace(-1.0, 1.0, 7))
        whole = dense_tangent_solve(lambda v: mat @ v, rhs)
        chunked = dense_tangent_solve(lambda v: mat @ v, rhs, batch_size=batch_size)
        np.testing.assert_array_equal(np.asarray(chunked), np.asarray(whole))


def _hessian_operator_largest_value(n_params: int, batch_size: int | None) -> int:
    """Largest value in a traced dense solve of a network loss's Hessian-vector product."""
    width, points = 64, jnp.linspace(0.0, 1.0, 256)[:, None]
    slopes = jnp.linspace(-1.0, 1.0, width)

    def loss(theta: jax.Array) -> jax.Array:
        hidden = jnp.tanh(slopes * points + theta[0])
        return 0.5 * jnp.sum((hidden @ jnp.ones(width) * jnp.mean(theta[1:]) - 1.0) ** 2)

    theta = jnp.linspace(0.1, 0.9, n_params)

    def solve_once(rhs: jax.Array) -> jax.Array:
        def hvp(v: jax.Array) -> jax.Array:
            return jax.jvp(jax.grad(loss), (theta,), (v,))[1]

        return dense_tangent_solve(hvp, rhs, batch_size=batch_size)

    shapes = intermediate_shapes(jax.make_jaxpr(solve_once)(jnp.ones(n_params)))
    return max(int(np.prod(shape)) for _, shape in shapes)


def test_a_chunked_dense_solve_does_not_grow_with_the_parameter_count() -> None:
    """Built two columns at a time, the operator's largest value is two Hessian-vector products'
    256 x 64 inner values whatever n is; built at once it is n of them (the control)."""
    assert _hessian_operator_largest_value(4, 2) == _hessian_operator_largest_value(8, 2)
    assert _hessian_operator_largest_value(8, None) > _hessian_operator_largest_value(4, None)


@pytest.mark.parametrize(
    "tangent_solver",
    [dense_tangent_solve, lsmr_tangent_solve, gmres_tangent_solve],
    ids=["dense", "lsmr", "gmres"],
)
def test_all_tangent_solvers_transpose_linearly_under_custom_root(
    tangent_solver: TangentSolverFn,
) -> None:
    """All three tangent solvers stay linear in RHS for custom_root VJP and higher-order AD."""
    mat = jnp.array([[2.0, 0.5], [0.0, 4.0]], dtype=jnp.float32)
    theta = jnp.array([1.0, 2.0], dtype=jnp.float32)
    weights = jnp.array([1.0, -1.0], dtype=jnp.float32)

    jaxpr = jax.make_jaxpr(lambda b: tangent_solver(lambda v: mat @ v, b))(theta)
    top_level_prims = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
    assert "reduce_and" not in top_level_prims
    assert "is_finite" not in top_level_prims

    def root_fn(rhs: jax.Array) -> jax.Array:
        return jax.lax.custom_root(
            lambda y: mat @ y - rhs,
            jnp.zeros_like(rhs),
            lambda _f, _x0: jnp.linalg.solve(mat, rhs),
            tangent_solver,
        )

    # Exact inverse of [[2, 0.5], [0, 4]] is [[0.5, -0.0625], [0, 0.25]];
    # cond_1(mat) = 4.5 * 0.5625 = 2.53125.
    inv_mat = np.array([[0.5, -0.0625], [0.0, 0.25]], dtype=np.float64)
    cond_1 = float(np.linalg.cond(np.asarray(mat, dtype=np.float64), 1))
    u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)

    expected_grad = inv_mat.T @ np.asarray(weights, dtype=np.float64)
    grad_val = np.asarray(
        jax.jit(jax.grad(lambda r: jnp.dot(root_fn(r), weights)))(theta), dtype=np.float64
    )
    grad_err = float(np.linalg.norm(grad_val - expected_grad, 1)) / (
        cond_1 * float(np.linalg.norm(expected_grad, 1)) * u_32
    )
    assert grad_err < _LAPACK_C

    jac_rev = np.asarray(jax.jit(jax.jacrev(root_fn))(theta), dtype=np.float64)
    jac_err = float(np.linalg.norm(jac_rev - inv_mat, 1)) / (
        cond_1 * float(np.linalg.norm(inv_mat, 1)) * u_32
    )
    assert jac_err < _LAPACK_C

    hess = np.asarray(
        jax.jit(jax.hessian(lambda r: 0.5 * jnp.sum(root_fn(r) ** 2)))(theta),
        dtype=np.float64,
    )
    expected_hess = inv_mat.T @ inv_mat
    hess_err = float(np.linalg.norm(hess - expected_hess, 1)) / (
        cond_1**2 * float(np.linalg.norm(expected_hess, 1)) * u_32
    )
    assert hess_err < _LAPACK_C


class TestRightPreconditionedAndComplexGmres:
    """Verify right-preconditioned real/complex GMRES, defect-correction restarts, and complex VJP."""

    def test_right_preconditioned_restarted_gmres_converges_and_matches_vjp(self) -> None:
        """Right-preconditioned restarted GMRES solves multi-cycle systems and exact transpose VJP."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(123)
            dim = 20
            # Strongly non-normal right-scaled + perturbed operator A = (I + pert) @ D.
            diag_scale = np.geomspace(1.0, 1e3, dim)
            pert = 0.08 * rng.standard_normal((dim, dim))
            mat_np = (np.eye(dim) + pert) @ np.diag(diag_scale)
            # Genuine right preconditioner M = D^{-1} @ (I - 0.5 * pert) => A @ M ≈ I.
            inv_diag = 1.0 / diag_scale
            precond_np = np.diag(inv_diag) @ (np.eye(dim) - 0.5 * pert)

            mat = jnp.asarray(mat_np, dtype=jnp.float64)
            precond = jnp.asarray(precond_np, dtype=jnp.float64)
            rhs = jnp.asarray(rng.standard_normal(dim), dtype=jnp.float64)
            weights = jnp.asarray(rng.standard_normal(dim), dtype=jnp.float64)

            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            solver = functools.partial(
                gmres_tangent_solve,
                restart=5,
                rtol=16.0 * u_64,
                right_preconditioner=lambda v: precond @ v,
            )
            sol = jax.jit(lambda b: solver(lambda x: mat @ x, b))(rhs)
            bwd = float(np.linalg.norm(np.asarray(rhs - mat @ sol), 1)) / (
                float(np.linalg.norm(mat_np, 1)) * float(np.linalg.norm(np.asarray(sol), 1)) * u_64
            )
            assert bwd < _LAPACK_C

            def root_loss(theta: jax.Array) -> jax.Array:
                y_star = jax.lax.custom_root(
                    lambda y: mat @ y - theta,
                    jnp.zeros_like(theta),
                    lambda _f, _x0: jnp.linalg.solve(mat, theta),
                    solver,
                )
                return jnp.dot(y_star, weights)

            grad_theta = jax.jit(jax.grad(root_loss))(rhs)
            expected_grad = np.linalg.solve(mat_np.T, np.asarray(weights))
            cond_t_1 = float(np.linalg.cond(mat_np.T, 1))
            grad_ratio = float(np.linalg.norm(np.asarray(grad_theta) - expected_grad, 1)) / (
                cond_t_1 * float(np.linalg.norm(expected_grad, 1)) * u_64
            )
            assert grad_ratio < _LAPACK_C

    @pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
    def test_complex_non_hermitian_right_preconditioned_gmres_forward_and_vjp(
        self, dtype: jnp.dtype
    ) -> None:
        """Complex non-Hermitian GMRES with non-Hermitian right preconditioner matches exact VJP."""
        with jax.enable_x64(dtype == jnp.complex128):
            rng = np.random.default_rng(77)
            dim = 12
            # Non-Hermitian complex matrix A != A^T != A^H and non-Hermitian M != M^T != M^H.
            diag_c = np.linspace(2.0, 8.0, dim) + 1j * np.linspace(-1.5, 2.5, dim)
            pert = 0.08 * (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)))
            mat_np = np.diag(diag_c) + pert
            precond_np = np.diag(1.0 / diag_c) + 0.02 * (
                rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
            )

            mat = jnp.asarray(mat_np, dtype=dtype)
            precond = jnp.asarray(precond_np, dtype=dtype)
            rhs = jnp.asarray(rng.standard_normal(dim) + 1j * rng.standard_normal(dim), dtype=dtype)
            cotangent = jnp.asarray(
                rng.standard_normal(dim) + 1j * rng.standard_normal(dim), dtype=dtype
            )

            real_dtype = jnp.real(rhs).dtype
            u_val = 0.5 * float(jnp.finfo(real_dtype).eps)
            solver = functools.partial(
                gmres_tangent_solve,
                restart=4,
                rtol=4.0 * u_val,
                right_preconditioner=lambda v: precond @ v,
            )

            sol = jax.jit(lambda b: solver(lambda x: mat @ x, b))(rhs)
            assert sol.dtype == dtype
            bwd = float(np.linalg.norm(np.asarray(rhs - mat @ sol), 1)) / (
                float(np.linalg.norm(mat_np, 1)) * float(np.linalg.norm(np.asarray(sol), 1)) * u_val
            )
            assert bwd < _LAPACK_C

            # Compare reverse-mode VJP through gmres_tangent_solve against exact dense jnp.linalg.solve.
            _, vjp_gmres = jax.vjp(lambda b: solver(lambda x: mat @ x, b), rhs)
            _, vjp_dense = jax.vjp(lambda b: jnp.linalg.solve(mat, b), rhs)
            (g_gmres,) = vjp_gmres(cotangent)
            (g_dense,) = vjp_dense(cotangent)
            cond_1 = float(np.linalg.cond(mat_np.T, 1))
            vjp_ratio = float(
                np.linalg.norm(
                    np.asarray(g_gmres, dtype=np.complex128)
                    - np.asarray(g_dense, dtype=np.complex128),
                    1,
                )
            ) / (
                cond_1 * float(np.linalg.norm(np.asarray(g_dense, dtype=np.complex128), 1)) * u_val
            )
            assert vjp_ratio < _LAPACK_C

    def test_complex64_underflow_rhs_rescaling(self) -> None:
        """Tiny complex64 RHS (1e-20) does not underflow squared norms in GMRES."""
        rng = np.random.default_rng(91)
        dim = 6
        mat_np = np.diag(np.linspace(1.5, 4.0, dim) + 1j * np.linspace(-0.5, 0.8, dim)) + 0.05 * (
            rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        )
        mat = jnp.asarray(mat_np, dtype=jnp.complex64)
        x_true = jnp.asarray(
            (rng.standard_normal(dim) + 1j * rng.standard_normal(dim)) * 1e-20,
            dtype=jnp.complex64,
        )
        rhs = mat @ x_true
        sol = jax.jit(lambda b: gmres_tangent_solve(lambda x: mat @ x, b))(rhs)
        assert sol.dtype == jnp.complex64
        assert bool(jnp.all(jnp.isfinite(sol)))
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        cond_1 = float(np.linalg.cond(mat_np, 1))
        rel_err = float(
            np.linalg.norm(
                np.asarray(sol, dtype=np.complex128) - np.asarray(x_true, dtype=np.complex128), 1
            )
        ) / (cond_1 * float(np.linalg.norm(np.asarray(x_true, dtype=np.complex128), 1)) * u_32)
        assert rel_err < _LAPACK_C

    @pytest.mark.parametrize("scale", [1e-8, 1e8])
    def test_right_preconditioned_s1_s3_scale_invariance_float32(self, scale: float) -> None:
        """Right-preconditioned S1/S3 tracks ||A|| separately from ||A M|| under extreme scaling."""
        dim = 6
        mat = jnp.asarray(scale, dtype=jnp.float32) * jnp.eye(dim, dtype=jnp.float32)
        inv_scale = jnp.asarray(1.0 / scale, dtype=jnp.float32)
        rhs = jnp.arange(1.0, dim + 1.0, dtype=jnp.float32)
        sol = jax.jit(
            lambda b: gmres_tangent_solve(
                lambda x: mat @ x,
                b,
                right_preconditioner=lambda v: inv_scale * v,
            )
        )(rhs)
        assert bool(jnp.all(jnp.isfinite(sol)))
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        expected = np.asarray(rhs, dtype=np.float64) / scale
        rel_err = float(np.linalg.norm(np.asarray(sol, dtype=np.float64) - expected, 1)) / (
            float(np.linalg.norm(expected, 1)) * u_32
        )
        assert rel_err < _LAPACK_C
