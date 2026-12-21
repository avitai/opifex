"""Tests for opifex.optimization.variational (3D-Var, 4D-Var, weak-constraint 4D-Var, VarBC)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error

from opifex.core.solver import (
    DirectAdjoint,
    gmres_tangent_solve,
    ImplicitAdjoint,
    lsmr_tangent_solve,
    RecursiveCheckpointAdjoint,
)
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
            modes: tuple[tuple[str, VarAdjoint, bool], ...] = (
                ("implicit/lsmr", ImplicitAdjoint(linear_solver=lsmr_tangent_solve), True),
                ("implicit/gmres", ImplicitAdjoint(linear_solver=gmres_tangent_solve), True),
                ("direct", DirectAdjoint(), True),
                ("recursive_checkpoint", RecursiveCheckpointAdjoint(), False),
            )
            for label, adj, supports_fwd in modes:
                cfg = VarConfig(
                    num_steps=80,
                    adjoint=adj,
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
                with jax.debug_nans(True):
                    res = jax.jit(solve_fn)(bg)
                assert isinstance(res, VarBCResult)
                assert_forward_error(
                    res.analysis,
                    exact_xa,
                    condition=cond_h,
                    what=f"3DVar+VarBC x ({label})",
                )
                assert_forward_error(
                    res.beta,
                    exact_beta,
                    condition=cond_h,
                    what=f"3DVar+VarBC beta ({label})",
                )

                jac_rev = jax.jit(jax.jacrev(lambda x_b, fn=solve_fn: fn(x_b).analysis))(bg)
                assert_forward_error(
                    jac_rev, exact_dx_db, condition=cond_h, what=f"3DVar jacrev ({label})"
                )
                if supports_fwd:
                    jac_fwd = jax.jit(jax.jacfwd(lambda x_b, fn=solve_fn: fn(x_b).analysis))(bg)
                    assert_forward_error(
                        jac_fwd, exact_dx_db, condition=cond_h, what=f"3DVar jacfwd ({label})"
                    )

    def test_nan_masked_observations_and_adjoint_unconverged_behavior(self) -> None:
        """NaN unobserved entries stay finite; only ImplicitAdjoint poisons unconverged AD."""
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

        # ImplicitAdjoint relies on the implicit function theorem at a stationary point, so an
        # unconverged solve must poison tangents to NaN. Unrolled adjoints (DirectAdjoint and
        # RecursiveCheckpointAdjoint) differentiate the exact finite-step map itself, so their
        # truncated sensitivities remain finite and match central finite differences.
        nl_op = lambda x: x + 0.3 * x**3
        starved_implicit = VarConfig(num_steps=1, adjoint=ImplicitAdjoint(), gtol=1e-12)
        g_implicit = jax.grad(
            lambda x_b: jnp.sum(three_dvar(x_b, jnp.ones(3), nl_op, config=starved_implicit))
        )(bg)
        assert bool(jnp.all(jnp.isnan(g_implicit)))

        with jax.enable_x64(True):
            bg64 = bg.astype(jnp.float64)
            obs64 = jnp.ones(3, dtype=jnp.float64)
            for adj in (DirectAdjoint(), RecursiveCheckpointAdjoint()):
                starved_unrolled = VarConfig(num_steps=1, adjoint=adj, gtol=1e-12)
                fn_unrolled = lambda x_b, c=starved_unrolled: jnp.sum(
                    three_dvar(x_b, obs64, nl_op, config=c)
                )
                g_unrolled = jax.grad(fn_unrolled)(bg64)
                assert bool(jnp.all(jnp.isfinite(g_unrolled)))
                eps = 1e-6
                fd = np.array(
                    [
                        (
                            float(fn_unrolled(bg64.at[i].add(eps)))
                            - float(fn_unrolled(bg64.at[i].add(-eps)))
                        )
                        / (2.0 * eps)
                        for i in range(3)
                    ],
                    dtype=np.float64,
                )
                assert_forward_error(
                    g_unrolled,
                    fd,
                    condition=1e6,
                    what=f"unrolled 1-step grad ({type(adj).__name__})",
                )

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

        adam_adjoints: tuple[VarAdjoint, ...] = (
            ImplicitAdjoint(linear_solver=lsmr_tangent_solve),
            RecursiveCheckpointAdjoint(),
            DirectAdjoint(),
        )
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
            assert_forward_error(
                res_adam, obs[0], condition=500.0, what=f"Adam 3DVar ({type(adj).__name__})"
            )

        with pytest.raises(ValueError, match="num_steps"):
            VarConfig(num_steps=0)
        with pytest.raises(ValueError, match="solver"):
            VarConfig(solver="sgd")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="adjoint"):
            VarConfig(adjoint="implicit")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="leading time axis"):
            four_dvar(lambda x: x, bg, jnp.zeros((0, 2)), lambda x: x)
        with pytest.raises(ValueError, match="observation_variance"):
            three_dvar(bg, ObservationData(values=obs[0], variance=-1.0), lambda x: x)

    def test_covariance_and_varbc_are_tracer_safe_nnx_pytrees(self) -> None:
        """DiagonalCovariance and VarBCConfig compile once in nnx.jit(graph=True/False) and grad."""
        bg = jnp.array([0.4, -0.3], dtype=jnp.float32)
        obs = jnp.array([0.8, -0.1], dtype=jnp.float32)
        preds = jnp.array([[1.0], [0.5]], dtype=jnp.float32)
        vbc_a = VarBCConfig(
            predictors=preds,
            prior_beta=jnp.asarray([0.1], dtype=jnp.float32),
            beta_std=jnp.asarray(0.4, dtype=jnp.float32),
        )
        vbc_b = VarBCConfig(
            predictors=preds,
            prior_beta=jnp.asarray([-0.2], dtype=jnp.float32),
            beta_std=jnp.asarray(0.6, dtype=jnp.float32),
        )

        for graph in (True, False):
            tc = TraceCounter()

            def run_once(cov: DiagonalCovariance, vbc: VarBCConfig) -> jax.Array:
                return three_dvar(
                    bg,
                    obs,
                    lambda x: x,
                    config=VarConfig(num_steps=30, gtol=1e-5),
                    background_covariance=cov,
                    varbc=vbc,
                ).analysis

            jitted = nnx.jit(tc.wrap(run_once), graph=graph)
            cov_a = DiagonalCovariance(std=jnp.asarray(0.5, dtype=jnp.float32))
            cov_b = DiagonalCovariance(std=jnp.asarray(0.8, dtype=jnp.float32))
            with jax.debug_nans(True), jax.numpy_dtype_promotion("strict"):
                with tc.expect(new_traces=1):
                    out_a = jitted(cov_a, vbc_a)
                with tc.expect(new_traces=0):
                    out_b = jitted(cov_b, vbc_b)
            assert bool(jnp.all(jnp.isfinite(out_a)))
            assert bool(jnp.all(jnp.isfinite(out_b)))

        # Differentiate directly through DiagonalCovariance and VarBCConfig PyTrees (including
        # negative cotangents, zeros_like, jacrev/jacfwd, vmap, and closed-over jit/eval_shape).
        cov_grad = jax.grad(
            lambda c: (
                -jnp.sum(
                    three_dvar(
                        bg,
                        obs,
                        lambda x: x,
                        config=VarConfig(num_steps=40, gtol=1e-6),
                        background_covariance=c,
                    )
                )
            )
        )(DiagonalCovariance(std=jnp.asarray(0.7, dtype=jnp.float32)))
        assert bool(jnp.isfinite(cov_grad.std)) and float(jnp.abs(cov_grad.std)) > 0.0

        vbc_grad = jax.grad(
            lambda v: jnp.sum(
                three_dvar(
                    bg,
                    obs,
                    lambda x: x,
                    config=VarConfig(num_steps=40, gtol=1e-6),
                    varbc=v,
                ).analysis
            )
        )(vbc_a)
        assert bool(jnp.isfinite(vbc_grad.beta_std))

        # zeros_like, closed-over jit/eval_shape, and vmap on DiagonalCovariance & VarBCConfig.
        chol2 = jnp.eye(2, dtype=jnp.float32)
        cov_chol = DiagonalCovariance(
            std=jnp.asarray(0.5, dtype=jnp.float32), channel_cholesky=chol2
        )
        zeros_cov = jax.tree.map(jnp.zeros_like, cov_chol)
        assert float(zeros_cov.std) == 0.0
        zeros_vbc = jax.tree.map(jnp.zeros_like, vbc_a)
        assert float(zeros_vbc.beta_std) == 0.0

        std_const = jnp.asarray(0.5, dtype=jnp.float32)
        out_closed = jax.jit(
            lambda x: DiagonalCovariance(
                std=std_const, channel_cholesky=chol2, channel_axis=0
            ).apply_sqrt(x)
        )(bg)
        assert bool(jnp.all(jnp.isfinite(out_closed)))
        shape_out = jax.eval_shape(
            lambda s: DiagonalCovariance(std=s, channel_cholesky=chol2), std_const
        )
        assert shape_out.std.shape == ()

        batched_cov = jax.vmap(
            lambda s, ch: DiagonalCovariance(std=s, channel_cholesky=ch, channel_axis=0)
        )(
            jnp.array([0.5, 0.8], dtype=jnp.float32),
            jnp.stack([chol2, 2.0 * chol2]),
        )
        vmapped = jax.vmap(lambda c: c.apply_sqrt(bg))(batched_cov)
        assert vmapped.shape == (2, 2)

        with pytest.raises(TypeError, match="bool"):
            DiagonalCovariance(std=True)

        # Masked-out slot with zero or NaN variance must stay finite under jax.debug_nans(True).
        obs_masked_zero_var = ObservationData(
            values=jnp.array([0.8, jnp.nan], dtype=jnp.float32),
            variance=jnp.array([0.25, 0.0], dtype=jnp.float32),
            mask=jnp.array([True, False]),
        )
        with jax.debug_nans(True):
            res_masked = three_dvar(
                bg, obs_masked_zero_var, lambda x: x, config=VarConfig(num_steps=30, gtol=1e-5)
            )
        assert bool(jnp.all(jnp.isfinite(res_masked)))

    def test_four_dvar_observe_initial_remat_policy_and_carry_name(self) -> None:
        """observe_initial=True scores x_0 against observations[0] and honors custom remat policy."""
        with jax.enable_x64(True):
            a_mat, b_in, u_seq, h_mat, bg, obs_steps, a_pow, y_resid = _linear_4d_fixture()
            obs0 = jnp.array([0.45, -0.25], dtype=jnp.float64)
            obs_all = jnp.concatenate([obs0[None], obs_steps], axis=0)
            b_std = 0.6
            r_var = 0.25
            h_np = np.asarray(h_mat)
            h_stack = np.vstack([h_np, *[h_np @ p for p in a_pow]])
            y_all = np.concatenate([np.asarray(obs0), y_resid])
            hess = (1.0 / (b_std**2)) * np.eye(2) + (1.0 / r_var) * (h_stack.T @ h_stack)
            rhs = (1.0 / (b_std**2)) * np.asarray(bg) + (1.0 / r_var) * (h_stack.T @ y_all)
            x0_exact = np.linalg.solve(hess, rhs)

            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            cfg = VarConfig(
                num_steps=100,
                rtol=4.0 * u_64,
                atol=4.0 * u_64,
                remat=True,
                remat_policy=jax.checkpoint_policies.save_only_these_names("da_carry"),
                carry_checkpoint_name="da_carry",
                observe_initial=True,
            )
            with jax.debug_nans(True):
                x0_hat = jax.jit(
                    lambda x_b: four_dvar(
                        lambda s, u: a_mat @ s + b_in @ u,
                        x_b,
                        ObservationData(values=obs_all, variance=r_var),
                        lambda x: h_mat @ x,
                        step_inputs=u_seq,
                        config=cfg,
                        background_covariance=DiagonalCovariance(std=b_std),
                    )
                )(bg)
            assert_forward_error(
                x0_hat,
                x0_exact,
                condition=float(np.linalg.cond(hess, 1)),
                what="4D-Var observe_initial=True",
            )

            wc_res = weak_constraint_four_dvar(
                lambda s, u: a_mat @ s + b_in @ u,
                bg,
                ObservationData(values=obs_all, variance=r_var),
                lambda x: h_mat @ x,
                step_inputs=u_seq,
                config=cfg,
                background_covariance=DiagonalCovariance(std=b_std),
                model_error_covariance=DiagonalCovariance(std=0.2),
            )
            assert wc_res.trajectory.shape == (4, 2)
            assert wc_res.model_errors.shape == (3, 2)
            assert_forward_error(
                wc_res.trajectory[0],
                wc_res.initial_analysis,
                condition=1.0,
                what="weak 4D-Var trajectory[0] == initial_analysis",
            )

    def test_three_dvar_mixed_precision_observations_under_strict_promotion(self) -> None:
        """_precision_observation_quad casts observations to predicted.dtype under strict mode."""
        with jax.enable_x64(True):
            obs_masked = ObservationData(
                values=jnp.array([1.0, jnp.nan], dtype=jnp.float64),
                variance=jnp.array([1.0, jnp.nan], dtype=jnp.float64),
                mask=jnp.array([True, False]),
            )
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            bg = jnp.zeros(2, dtype=jnp.float32)
            obs_unmasked = ObservationData(
                values=jnp.ones(2, dtype=jnp.float64),
                variance=jnp.ones(2, dtype=jnp.float64),
            )
            res_u = three_dvar(
                bg,
                obs_unmasked,
                lambda x: x,
                background_covariance=DiagonalCovariance(std=jnp.ones(2, dtype=jnp.float32)),
                config=VarConfig(num_steps=20, gtol=1e-5),
            )
            assert res_u.dtype == jnp.float32
            assert_forward_error(
                res_u,
                jnp.full(2, 0.5, dtype=jnp.float32),
                condition=10.0,
                what="3D-Var mixed f32/f64 strict unmasked",
            )

            res_m = three_dvar(
                bg,
                obs_masked,
                lambda x: x,
                background_covariance=DiagonalCovariance(std=jnp.ones(2, dtype=jnp.float32)),
                config=VarConfig(num_steps=20, gtol=1e-5),
            )
            assert res_m.dtype == jnp.float32
            assert_forward_error(
                res_m,
                jnp.array([0.5, 0.0], dtype=jnp.float32),
                condition=10.0,
                what="3D-Var mixed f32/f64 strict masked",
            )
