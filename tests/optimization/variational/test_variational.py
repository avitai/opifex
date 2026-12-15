"""Tests for opifex.optimization.variational (3D-Var, 4D-Var, weak-constraint 4D-Var, VarBC)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error

from opifex.optimization.variational import (
    BackgroundCovariance,
    DiagonalCovariance,
    four_dvar,
    ObservationData,
    three_dvar,
    VarAdjoint,
    VarBCConfig,
    VarBCResult,
    VarConfig,
    VarTangentSolver,
    weak_constraint_four_dvar,
    WeakConstraint4DVarResult,
)


class TestDiagonalCovariance:
    """Protocol conformance, exact Euclidean adjoint, and multi-rank channel axis support."""

    @pytest.mark.parametrize(
        ("shape", "channel_axis"),
        [((3,), 0), ((2, 3), 1), ((2, 3, 4, 4), 1), ((5, 3), -1)],
    )
    def test_euclidean_adjoint_identity_across_ranks(
        self,
        shape: tuple[int, ...],
        channel_axis: int,
    ) -> None:
        """<B^{1/2} z, w> == <z, (B^{1/2})^T w> within float64 machine precision."""
        with jax.enable_x64(True):
            chol = np.array(
                [[1.0, 0.0, 0.0], [0.35, 0.9, 0.0], [-0.2, 0.25, 0.85]],
                dtype=np.float64,
            )
            cov = DiagonalCovariance(std=0.7, channel_cholesky=chol, channel_axis=channel_axis)
            assert isinstance(cov, BackgroundCovariance)
            key = jax.random.key(0)
            k1, k2 = jax.random.split(key)
            z = jax.random.normal(k1, shape, dtype=jnp.float64)
            w = jax.random.normal(k2, shape, dtype=jnp.float64)

            assert cov.zeros_control(z).shape == shape
            lhs = jnp.sum(cov.apply_sqrt(z) * w)
            rhs = jnp.sum(z * cov.apply_sqrt_transpose(w))
            assert_forward_error(
                lhs, rhs, condition=float(np.linalg.cond(chol, 1)), what="B^{1/2} adjoint"
            )

    def test_validation_rejects_invalid_parameters(self) -> None:
        """DiagonalCovariance validates positive std, square Cholesky, and valid channel_axis."""
        with pytest.raises(ValueError, match="strictly positive"):
            DiagonalCovariance(std=0.0)
        with pytest.raises(ValueError, match="square 2D"):
            DiagonalCovariance(std=1.0, channel_cholesky=np.ones((2, 3)))
        with pytest.raises(TypeError, match="channel_axis"):
            DiagonalCovariance(std=1.0, channel_axis=True)  # type: ignore[arg-type]
        cov = DiagonalCovariance(std=1.0, channel_cholesky=np.eye(2), channel_axis=5)
        with pytest.raises(ValueError, match="out of bounds"):
            cov.apply_sqrt(jnp.ones((2, 2)))


def _linear_4d_fixture() -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    list[np.ndarray],
    np.ndarray,
]:
    """Build deterministic linear forced 4D-Var fixture and analytical rolled-out terms."""
    a_mat = jnp.array([[0.85, 0.15], [-0.1, 0.9]], dtype=jnp.float64)
    b_in = jnp.array([[0.2], [0.1]], dtype=jnp.float64)
    u_seq = jnp.array([[0.5], [-0.3], [0.8]], dtype=jnp.float64)
    h_mat = jnp.array([[1.0, 0.0], [0.3, 0.7]], dtype=jnp.float64)
    bg = jnp.array([0.5, -0.4], dtype=jnp.float64)
    obs = jnp.array([[0.7, 0.1], [0.6, -0.1], [0.9, 0.2]], dtype=jnp.float64)
    a_np = np.asarray(a_mat)
    b_np = np.asarray(b_in)
    u_np = np.asarray(u_seq)
    h_np = np.asarray(h_mat)
    obs_np = np.asarray(obs)
    a_pow = [a_np, a_np @ a_np, a_np @ a_np @ a_np]
    forced: list[np.ndarray] = []
    cur = np.zeros(2)
    for t in range(3):
        cur = a_np @ cur + b_np @ u_np[t]
        forced.append(cur.copy())
    y_resid = np.concatenate([obs_np[t] - h_np @ forced[t] for t in range(3)])
    return a_mat, b_in, u_seq, h_mat, bg, obs, a_pow, y_resid


class TestVariationalAssimilation:
    """Analytical Kalman MAP, smoother, VarBC, weak-constraint, and AD checks."""

    def test_three_dvar_and_varbc_match_exact_augmented_kalman_map_and_ad(self) -> None:
        """3D-Var + VarBC matches exact augmented Kalman posterior in implicit and checkpoint AD."""
        with jax.enable_x64(True):
            n_state = 4
            n_pred = 2
            chol = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.3, 0.9, 0.0, 0.0],
                    [-0.1, 0.2, 0.85, 0.0],
                    [0.05, -0.15, 0.25, 0.8],
                ],
                dtype=np.float64,
            )
            cov = DiagonalCovariance(std=0.7, channel_cholesky=chol, channel_axis=0)
            h_mat = jnp.array(
                [
                    [1.0, 0.2, 0.0, -0.1],
                    [0.0, 0.8, 0.5, 0.0],
                    [-0.2, 0.0, 0.4, 0.9],
                ],
                dtype=jnp.float64,
            )
            obs_op = lambda x: h_mat @ x
            obs_var = jnp.array([0.25, 0.4, 0.3], dtype=jnp.float64)
            bg = jnp.array([0.4, -0.6, 0.8, -0.2], dtype=jnp.float64)
            obs = jnp.array([0.9, 0.1, -0.4], dtype=jnp.float64)
            obs_data = ObservationData(values=obs, variance=obs_var)
            predictors = jnp.array([[1.0, 0.2], [1.0, -0.5], [1.0, 0.8]], dtype=jnp.float64)
            prior_beta = jnp.array([0.1, -0.05], dtype=jnp.float64)
            beta_std = jnp.array([0.5, 0.4], dtype=jnp.float64)
            varbc_cfg = VarBCConfig(predictors=predictors, prior_beta=prior_beta, beta_std=beta_std)

            b_sqrt = 0.7 * chol
            p_np = np.asarray(predictors)
            h_np = np.asarray(h_mat)
            r_inv = np.diag(1.0 / np.asarray(obs_var))
            s_beta = np.diag(np.asarray(beta_std))
            g_mat = np.concatenate([h_np @ b_sqrt, p_np @ s_beta], axis=1)
            hess = np.eye(n_state + n_pred) + g_mat.T @ r_inv @ g_mat
            cond_h = float(np.linalg.cond(hess, 1))
            rhs = (
                g_mat.T
                @ r_inv
                @ (np.asarray(obs) - h_np @ np.asarray(bg) - p_np @ np.asarray(prior_beta))
            )
            z_exact = np.linalg.solve(hess, rhs)
            exact_xa = np.asarray(bg) + b_sqrt @ z_exact[:n_state]
            exact_beta = np.asarray(prior_beta) + s_beta @ z_exact[n_state:]
            exact_dx_db = (
                np.eye(n_state)
                - b_sqrt @ np.linalg.solve(hess, g_mat.T @ r_inv @ h_np)[:n_state, :]
            )

            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            modes: tuple[tuple[VarAdjoint, VarTangentSolver], ...] = (
                ("implicit", "lsmr"),
                ("implicit", "gmres"),
                ("checkpoint", "lsmr"),
            )
            for adj, t_solver in modes:
                cfg = VarConfig(
                    num_steps=80,
                    adjoint=adj,
                    tangent_solver=t_solver,
                    rtol=4.0 * u_64,
                    atol=4.0 * u_64,
                )
                solve_fn = lambda x_b, c=cfg: three_dvar(
                    x_b,
                    obs_data,
                    obs_op,
                    config=c,
                    background_covariance=cov,
                    varbc=varbc_cfg,
                )
                res = jax.jit(solve_fn)(bg)
                assert isinstance(res, VarBCResult)
                assert_forward_error(
                    res.analysis,
                    exact_xa,
                    condition=cond_h,
                    what=f"3DVar+VarBC x ({adj}/{t_solver})",
                )
                assert_forward_error(
                    res.beta,
                    exact_beta,
                    condition=cond_h,
                    what=f"3DVar+VarBC beta ({adj}/{t_solver})",
                )

                jac_rev = jax.jit(jax.jacrev(lambda x_b, fn=solve_fn: fn(x_b).analysis))(bg)
                jac_fwd = jax.jit(jax.jacfwd(lambda x_b, fn=solve_fn: fn(x_b).analysis))(bg)
                assert_forward_error(
                    jac_rev, exact_dx_db, condition=cond_h, what=f"3DVar jacrev ({adj}/{t_solver})"
                )
                assert_forward_error(
                    jac_fwd, exact_dx_db, condition=cond_h, what=f"3DVar jacfwd ({adj}/{t_solver})"
                )

    def test_nan_masked_observations_and_unconverged_tangent_poisoning(self) -> None:
        """NaN unobserved entries stay finite; unconverged solves poison AD in both modes."""
        bg = jnp.array([1.0, -0.5, 0.2], dtype=jnp.float32)
        obs = ObservationData(
            values=jnp.array([1.5, jnp.nan, -0.2], dtype=jnp.float32),
            variance=0.5,
            mask=jnp.array([True, False, True]),
        )
        obs_op = lambda x: x
        cfg = VarConfig(num_steps=40, gtol=1e-5)

        res = jax.jit(lambda x_b: three_dvar(x_b, obs, obs_op, config=cfg))(bg)
        assert bool(jnp.all(jnp.isfinite(res)))
        grad_bg = jax.grad(lambda x_b: jnp.sum(three_dvar(x_b, obs, obs_op, config=cfg)))(bg)
        assert bool(jnp.all(jnp.isfinite(grad_bg)))
        assert_forward_error(res[1], bg[1], condition=1.0, what="masked channel primal")
        assert_forward_error(
            grad_bg[1], jnp.float32(1.0), condition=1.0, what="masked channel grad"
        )

        nl_op = lambda x: x + 0.3 * x**3
        adjoints: tuple[VarAdjoint, ...] = ("implicit", "checkpoint")
        for adj in adjoints:
            starved_cfg = VarConfig(num_steps=1, adjoint=adj, gtol=1e-12)
            g_unconv = jax.grad(
                lambda x_b, c=starved_cfg, op=nl_op: jnp.sum(
                    three_dvar(x_b, jnp.ones(3), op, config=c)
                )
            )(bg)
            assert bool(jnp.all(jnp.isnan(g_unconv)))

    def test_strong_constraint_four_dvar_matches_exact_kalman_smoother(self) -> None:
        """Strong-constraint 4D-Var with step_inputs matches exact smoother and traces once."""
        with jax.enable_x64(True):
            a_mat, b_in, u_seq, h_mat, bg, obs, a_pow, y_resid = _linear_4d_fixture()
            b_std = 0.6
            r_var = 0.25
            h_np = np.asarray(h_mat)
            h_stack = np.vstack([h_np @ p for p in a_pow])
            hess_4d = (1.0 / (b_std**2)) * np.eye(2) + (1.0 / r_var) * (h_stack.T @ h_stack)
            rhs_4d = (1.0 / (b_std**2)) * np.asarray(bg) + (1.0 / r_var) * (h_stack.T @ y_resid)
            x0_exact = np.linalg.solve(hess_4d, rhs_4d)

            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            cfg = VarConfig(num_steps=100, rtol=4.0 * u_64, atol=4.0 * u_64)
            obs_data = ObservationData(values=obs, variance=r_var)

            def _run_4d_body(x_b: jax.Array) -> jax.Array:
                return four_dvar(
                    lambda s, u: a_mat @ s + b_in @ u,
                    x_b,
                    obs_data,
                    lambda x: h_mat @ x,
                    step_inputs=u_seq,
                    config=cfg,
                    background_covariance=DiagonalCovariance(std=b_std),
                )

            counter = TraceCounter()
            run_4d = jax.jit(counter.wrap(_run_4d_body))
            with counter.expect(new_traces=1):
                x0_hat = run_4d(bg)
            with counter.expect(new_traces=0):
                _ = run_4d(bg + 0.1)
            assert_forward_error(
                x0_hat, x0_exact, condition=float(np.linalg.cond(hess_4d, 1)), what="4D-Var primal"
            )

    def test_weak_constraint_four_dvar_matches_exact_block_kalman_smoother(self) -> None:
        """Weak-constraint 4D-Var matches exact joint block MAP smoother for (x_0, eta_t)."""
        with jax.enable_x64(True):
            a_mat, b_in, u_seq, h_mat, bg, obs, a_pow, y_resid = _linear_4d_fixture()
            b_std = 0.6
            q_std = 0.2
            r_var = 0.25
            a_np = np.asarray(a_mat)
            h_np = np.asarray(h_mat)

            z_blocks = np.zeros((6, 8))
            for t in range(3):
                r0, r1 = 2 * t, 2 * (t + 1)
                z_blocks[r0:r1, 0:2] = h_np @ a_pow[t]
                for s in range(t + 1):
                    p_ts = np.linalg.matrix_power(a_np, t - s)
                    z_blocks[r0:r1, 2 * (s + 1) : 2 * (s + 2)] = h_np @ p_ts
            prior_prec = np.diag([1.0 / (b_std**2)] * 2 + [1.0 / (q_std**2)] * 6)
            hess_wc = prior_prec + (1.0 / r_var) * (z_blocks.T @ z_blocks)
            prior_mean = np.concatenate([np.asarray(bg), np.zeros(6)])
            rhs_wc = prior_prec @ prior_mean + (1.0 / r_var) * (z_blocks.T @ y_resid)
            wc_exact = np.linalg.solve(hess_wc, rhs_wc)

            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            cfg = VarConfig(num_steps=100, rtol=4.0 * u_64, atol=4.0 * u_64)
            wc_res = jax.jit(
                lambda x_b: weak_constraint_four_dvar(
                    lambda s, u: a_mat @ s + b_in @ u,
                    x_b,
                    ObservationData(values=obs, variance=r_var),
                    lambda x: h_mat @ x,
                    step_inputs=u_seq,
                    config=cfg,
                    background_covariance=DiagonalCovariance(std=b_std),
                    model_error_covariance=DiagonalCovariance(std=q_std),
                )
            )(bg)
            assert isinstance(wc_res, WeakConstraint4DVarResult)
            cond_wc = float(np.linalg.cond(hess_wc, 1))
            assert_forward_error(
                wc_res.initial_analysis, wc_exact[:2], condition=cond_wc, what="weak 4D-Var x0"
            )
            assert_forward_error(
                wc_res.model_errors.reshape(-1),
                wc_exact[2:],
                condition=cond_wc,
                what="weak 4D-Var eta",
            )

    def test_four_dvar_unary_step_fn_varbc_and_adam_solver(self) -> None:
        """Unary step_fn without step_inputs, 4D VarBC, and Adam solver branch all work cleanly."""
        bg = jnp.array([0.2, -0.3], dtype=jnp.float32)
        obs = jnp.array([[0.3, -0.2], [0.35, -0.15]], dtype=jnp.float32)
        preds = jnp.ones((2, 2, 1), dtype=jnp.float32)
        varbc = VarBCConfig(
            predictors=preds, prior_beta=jnp.zeros(1, dtype=jnp.float32), beta_std=0.5
        )

        res_4d = four_dvar(
            lambda x: 0.9 * x,
            bg,
            obs,
            lambda x: x,
            config=VarConfig(num_steps=30, gtol=1e-4),
            varbc=varbc,
        )
        assert isinstance(res_4d, VarBCResult)
        assert bool(jnp.all(jnp.isfinite(res_4d.analysis)))
        assert bool(jnp.all(jnp.isfinite(res_4d.beta)))

        adam_adjoints: tuple[VarAdjoint, ...] = ("implicit", "checkpoint")
        for adj in adam_adjoints:
            res_adam = three_dvar(
                bg,
                obs[0],
                lambda x: x,
                config=VarConfig(
                    solver="adam",
                    adjoint=adj,
                    num_steps=120,
                    learning_rate=0.1,
                    background_weight=0.0,
                    rtol=1e-3,
                    atol=1e-3,
                ),
            )
            assert bool(jnp.all(jnp.isfinite(res_adam)))
            assert_forward_error(res_adam, obs[0], condition=500.0, what=f"Adam 3DVar ({adj})")

        with pytest.raises(ValueError, match="num_steps"):
            VarConfig(num_steps=0)
        with pytest.raises(ValueError, match="solver"):
            VarConfig(solver="sgd")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="leading time axis"):
            four_dvar(lambda x: x, bg, jnp.zeros((0, 2)), lambda x: x)
        with pytest.raises(ValueError, match="observation_variance"):
            three_dvar(bg, ObservationData(values=obs[0], variance=-1.0), lambda x: x)
