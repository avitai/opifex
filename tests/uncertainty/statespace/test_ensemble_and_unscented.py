"""Tests for EnKF, ETKF, and UKF state-space data assimilation primitives."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from substrax.testing.accuracy import assert_forward_error

from opifex.uncertainty.assimilation import (
    enkf_update as assim_enkf_update,
    etkf_update as assim_etkf_update,
    ukf_predict as assim_ukf_predict,
    ukf_update as assim_ukf_update,
)
from opifex.uncertainty.statespace import (
    enkf_update,
    etkf_update,
    kalman_predict,
    kalman_update,
    ukf_predict,
    ukf_update,
)


def _sample_moments(ensemble: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute sample mean and unbiased sample covariance of an (M, n) ensemble."""
    mean = jnp.mean(ensemble, axis=0)
    anomalies = ensemble - mean
    cov = (anomalies.T @ anomalies) / (ensemble.shape[0] - 1)
    return mean, cov


def _kalman_problem_kappa(prior_cov: np.ndarray, h_mat: np.ndarray, r_mat: np.ndarray) -> float:
    """Condition number of the innovation covariance S = H P H^T + R."""
    innov = h_mat @ prior_cov @ h_mat.T + r_mat
    return max(float(np.linalg.cond(innov)) * max(float(np.linalg.cond(r_mat)), 1.0), 1.0)


class TestEnsembleFilters:
    """Verify EnKF/ETKF accuracy, Woodbury branches, diagonal R, and degenerate-spectrum AD."""

    @pytest.mark.parametrize(("num_members", "obs_dim"), [(24, 3), (6, 8)])
    def test_etkf_matches_exact_kalman_in_both_woodbury_branches(
        self, num_members: int, obs_dim: int
    ) -> None:
        """ETKF matches kalman_update to machine precision for both k < M and M <= k."""
        with jax.enable_x64(True):
            state_dim = 5
            k1, k2, k3 = jax.random.split(jax.random.key(7 + num_members), 3)
            ensemble = (
                jax.random.normal(k1, (num_members, state_dim), dtype=jnp.float64) * 0.8 + 1.0
            )
            h_mat = jax.random.normal(k2, (obs_dim, state_dim), dtype=jnp.float64) * 0.5
            r_factor = jax.random.normal(k3, (obs_dim, obs_dim), dtype=jnp.float64) * 0.1
            obs_cov = 0.4 * jnp.eye(obs_dim, dtype=jnp.float64) + r_factor @ r_factor.T
            obs = jnp.linspace(-0.5, 0.9, obs_dim, dtype=jnp.float64)
            inflation = 1.15

            prior_mean, prior_cov = _sample_moments(ensemble)
            ref_mean, ref_cov = kalman_update(
                mean=prior_mean,
                cov=inflation * prior_cov,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=obs_cov,
            )

            post_ensemble = etkf_update(
                ensemble=ensemble,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=obs_cov,
                inflation=inflation,
            )
            post_mean, post_cov = _sample_moments(post_ensemble)

            kappa = _kalman_problem_kappa(
                np.asarray(inflation * prior_cov), np.asarray(h_mat), np.asarray(obs_cov)
            )
            assert post_ensemble.shape == ensemble.shape
            assert_forward_error(post_mean, ref_mean, condition=kappa, what="ETKF posterior mean")
            assert_forward_error(post_cov, ref_cov, condition=kappa, what="ETKF posterior cov")

    def test_etkf_daleckii_krein_gradients_exact_on_degenerate_spectrum(self) -> None:
        """Both k < M and M <= k ETKF paths pass check_grads with repeated/zero singular values."""
        with jax.enable_x64(True):
            # Case 1 (k < M): M=8, k=3 -> 5 degenerate unit eigenvalues + duplicate singular values.
            # Construct an ensemble whose observed anomalies have repeated singular values [2, 2, 0].
            ens_k_lt_m = jax.random.normal(jax.random.key(11), (8, 4), dtype=jnp.float64)
            # Force two identical columns in H to induce degenerate non-zero eigenvalues in C C^T.
            h_deg = jnp.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ],
                dtype=jnp.float64,
            )
            obs = jnp.array([0.4, 0.4, -0.3], dtype=jnp.float64)
            obs_cov = jnp.array([0.25, 0.25, 0.5], dtype=jnp.float64)  # 1D diagonal R

            def f_k_lt_m(ens: jax.Array, y: jax.Array) -> jax.Array:
                return etkf_update(
                    ensemble=ens, observation=y, observation_matrix=h_deg, observation_cov=obs_cov
                )

            check_grads(f_k_lt_m, (ens_k_lt_m, obs), order=1, modes=("fwd", "rev"), eps=1e-6)

            # Case 2 (M <= k): M=4, k=6 with duplicate observation rows (degenerate eigenvalues).
            ens_m_le_k = jax.random.normal(jax.random.key(17), (4, 3), dtype=jnp.float64)
            h_tall = jnp.tile(jnp.eye(3, dtype=jnp.float64), (2, 1))
            obs_tall = jnp.linspace(-0.2, 0.6, 6, dtype=jnp.float64)
            r_tall = jnp.full((6,), 0.3, dtype=jnp.float64)

            def f_m_le_k(ens: jax.Array, y: jax.Array) -> jax.Array:
                return etkf_update(
                    ensemble=ens, observation=y, observation_matrix=h_tall, observation_cov=r_tall
                )

            check_grads(f_m_le_k, (ens_m_le_k, obs_tall), order=1, modes=("fwd", "rev"), eps=1e-6)

    def test_etkf_and_enkf_1d_diagonal_matches_2d_dense_and_woodbury_branches(self) -> None:
        """1D diagonal R matches jnp.diag(R) in both EnKF and ETKF across k < M and M < k."""
        with jax.enable_x64(True):
            for num_members, obs_dim in ((10, 3), (4, 7)):
                k1, k2 = jax.random.split(jax.random.key(30 + num_members))
                ens = jax.random.normal(k1, (num_members, 4), dtype=jnp.float64)
                h_mat = jax.random.normal(k2, (obs_dim, 4), dtype=jnp.float64) * 0.4
                obs = jnp.linspace(0.1, 0.8, obs_dim, dtype=jnp.float64)
                r_diag = jnp.linspace(0.2, 0.6, obs_dim, dtype=jnp.float64)
                r_dense = jnp.diag(r_diag)

                _, prior_cov = _sample_moments(ens)
                kappa = _kalman_problem_kappa(
                    np.asarray(prior_cov), np.asarray(h_mat), np.asarray(r_dense)
                )

                etkf_1d = etkf_update(
                    ensemble=ens, observation=obs, observation_matrix=h_mat, observation_cov=r_diag
                )
                etkf_2d = etkf_update(
                    ensemble=ens, observation=obs, observation_matrix=h_mat, observation_cov=r_dense
                )
                assert_forward_error(
                    etkf_1d,
                    etkf_2d,
                    condition=kappa,
                    what=f"ETKF 1D vs 2D R ({num_members},{obs_dim})",
                )

                enkf_1d = enkf_update(
                    ensemble=ens,
                    observation=obs,
                    observation_matrix=h_mat,
                    observation_cov=r_diag,
                    key=jax.random.key(99),
                )
                enkf_2d = enkf_update(
                    ensemble=ens,
                    observation=obs,
                    observation_matrix=h_mat,
                    observation_cov=r_dense,
                    key=jax.random.key(99),
                )
                assert_forward_error(
                    enkf_1d,
                    enkf_2d,
                    condition=kappa,
                    what=f"EnKF 1D vs 2D R ({num_members},{obs_dim})",
                )

    def test_etkf_nonlinear_obs_and_jit_grad_vmap(self) -> None:
        """ETKF supports nonlinear observation_fn and composes with jit, grad, and vmap."""
        with jax.enable_x64(True):
            ensemble = jax.random.normal(jax.random.key(11), (12, 3), dtype=jnp.float64)
            obs = jnp.array([0.8, 1.2], dtype=jnp.float64)
            obs_cov = 0.2 * jnp.eye(2, dtype=jnp.float64)

            def obs_fn(x: jax.Array) -> jax.Array:
                return jnp.array([x[0] + 0.1 * x[1] ** 2, x[2]])

            fn = jax.jit(
                lambda ens, y: etkf_update(
                    ensemble=ens,
                    observation=y,
                    observation_fn=obs_fn,
                    observation_cov=obs_cov,
                )
            )
            updated = fn(ensemble, obs)
            assert updated.shape == ensemble.shape
            assert bool(jnp.all(jnp.isfinite(updated)))

            grad_ens, grad_obs = jax.grad(lambda ens, y: jnp.sum(fn(ens, y) ** 2), argnums=(0, 1))(
                ensemble, obs
            )
            assert bool(jnp.all(jnp.isfinite(grad_ens)))
            assert bool(jnp.all(jnp.isfinite(grad_obs)))

            batch_ens = jnp.stack([ensemble, ensemble + 0.5], axis=0)
            batch_obs = jnp.stack([obs, obs - 0.3], axis=0)
            batched = jax.vmap(fn)(batch_ens, batch_obs)
            assert batched.shape == batch_ens.shape

    def test_ensemble_validation(self) -> None:
        """Validate operator exclusivity, observation_cov shape, and inflation > 0."""
        ens = jnp.ones((4, 2))
        y = jnp.zeros((2,))
        r_mat = jnp.eye(2)
        h_mat = jnp.ones((2, 2))
        with pytest.raises(ValueError, match="Exactly one"):
            etkf_update(ensemble=ens, observation=y, observation_cov=r_mat)
        with pytest.raises(ValueError, match="Exactly one"):
            enkf_update(
                ensemble=ens,
                observation=y,
                observation_matrix=h_mat,
                observation_fn=lambda x: h_mat @ x,
                observation_cov=r_mat,
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match="inflation"):
            etkf_update(
                ensemble=ens,
                observation=y,
                observation_matrix=h_mat,
                observation_cov=r_mat,
                inflation=0.0,
            )
        with pytest.raises(ValueError, match="1D diagonal"):
            etkf_update(
                ensemble=ens,
                observation=y,
                observation_matrix=h_mat,
                observation_cov=jnp.ones((3,)),
            )

    @pytest.mark.parametrize(("num_members", "obs_dim"), [(12, 4), (4, 6)])
    def test_observation_weights_r_localization_dense_and_diagonal_with_nan_masking(
        self, num_members: int, obs_dim: int
    ) -> None:
        """Symmetric R-localization W^{1/2} R^{-1} W^{1/2} matches exact scaled Kalman and guards NaN."""
        with jax.enable_x64(True):
            state_dim = 5
            k1, k2, k3 = jax.random.split(jax.random.key(51 + num_members), 3)
            ens = jax.random.normal(k1, (num_members, state_dim), dtype=jnp.float64) * 0.7 + 0.5
            h_mat = jax.random.normal(k2, (obs_dim, state_dim), dtype=jnp.float64) * 0.4
            r_fac = jax.random.normal(k3, (obs_dim, obs_dim), dtype=jnp.float64) * 0.1
            r_dense = 0.5 * jnp.eye(obs_dim, dtype=jnp.float64) + r_fac @ r_fac.T
            obs = jnp.linspace(-0.4, 0.8, obs_dim, dtype=jnp.float64)
            weights = jnp.linspace(0.2, 1.0, obs_dim, dtype=jnp.float64)

            # Effective observation covariance R_eff = W^{-1/2} R W^{-1/2} -> R_eff^{-1} = W^{1/2} R^{-1} W^{1/2}.
            inv_sqrt_w = jax.lax.rsqrt(weights)
            r_eff = (inv_sqrt_w[:, None] * r_dense) * inv_sqrt_w[None, :]
            prior_mean, prior_cov = _sample_moments(ens)
            ref_mean, ref_cov = kalman_update(
                mean=prior_mean,
                cov=prior_cov,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=r_eff,
            )

            post = etkf_update(
                ensemble=ens,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=r_dense,
                observation_weights=weights,
            )
            post_mean, post_cov = _sample_moments(post)
            kappa = _kalman_problem_kappa(
                np.asarray(prior_cov), np.asarray(h_mat), np.asarray(r_eff)
            )
            assert_forward_error(post_mean, ref_mean, condition=kappa, what="R-localized ETKF mean")
            assert_forward_error(post_cov, ref_cov, condition=kappa, what="R-localized ETKF cov")

            # Masked NaN slot (weight == 0.0) matches subset update and has finite gradients.
            mask_w = weights.at[1].set(0.0)
            obs_nan = obs.at[1].set(jnp.nan)
            val_etkf, (g_ens, g_w) = jax.value_and_grad(
                lambda e, w: jnp.sum(
                    etkf_update(
                        ensemble=e,
                        observation=obs_nan,
                        observation_matrix=h_mat,
                        observation_cov=jnp.diag(r_dense),
                        observation_weights=w,
                    )
                    ** 2
                ),
                argnums=(0, 1),
            )(ens, mask_w)
            assert bool(jnp.isfinite(val_etkf))
            assert bool(jnp.all(jnp.isfinite(g_ens)))
            assert bool(jnp.all(jnp.isfinite(g_w)))

            # EnKF with zero weights on all slots returns inflated ensemble unchanged and finite.
            zero_w = jnp.zeros((obs_dim,), dtype=jnp.float64)
            enkf_zero = enkf_update(
                ensemble=ens,
                observation=jnp.full((obs_dim,), jnp.nan, dtype=jnp.float64),
                observation_matrix=h_mat,
                observation_cov=r_dense,
                observation_weights=zero_w,
                key=jax.random.key(8),
            )
            assert_forward_error(enkf_zero, ens, condition=1.0, what="zero-weight EnKF identity")

            # vmap over distinct local R-localization weight vectors (LETKF pattern).
            w_batch = jnp.stack([weights, mask_w, zero_w], axis=0)
            vmapped = jax.vmap(
                lambda w: etkf_update(
                    ensemble=ens,
                    observation=obs_nan,
                    observation_matrix=h_mat,
                    observation_cov=r_dense,
                    observation_weights=w,
                )
            )(w_batch)
            assert vmapped.shape == (3, num_members, state_dim)
            assert bool(jnp.all(jnp.isfinite(vmapped[1:])))

        # Validation errors on bad observation_weights shape or negative values.
        with pytest.raises(ValueError, match="observation_weights must have shape"):
            etkf_update(
                ensemble=ens,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=r_dense,
                observation_weights=jnp.ones((obs_dim + 1,)),
            )
        with pytest.raises(ValueError, match="non-negative"):
            etkf_update(
                ensemble=ens,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=r_dense,
                observation_weights=jnp.full((obs_dim,), -0.1),
            )

    def test_enkf_k_le_m_avoids_quadratic_member_matrix_allocation(self) -> None:
        """For k <= M, EnKF matches explicit Kalman gain without allocating an (M, M) matrix."""
        with jax.enable_x64(True):
            num_members, state_dim, obs_dim = 24, 5, 3
            k1, k2, k3 = jax.random.split(jax.random.key(77), 3)
            ens = jax.random.normal(k1, (num_members, state_dim), dtype=jnp.float64)
            h_mat = jax.random.normal(k2, (obs_dim, state_dim), dtype=jnp.float64) * 0.4
            obs_cov = jnp.array([0.3, 0.5, 0.2], dtype=jnp.float64)
            obs = jnp.array([0.4, -0.2, 0.7], dtype=jnp.float64)
            noise_key = k3

            actual = enkf_update(
                ensemble=ens,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=obs_cov,
                key=noise_key,
            )

            # Explicit direct Kalman gain reference K = P H^T (H P H^T + R)^{-1}.
            _, prior_cov = _sample_moments(ens)
            s_mat = h_mat @ prior_cov @ h_mat.T + jnp.diag(obs_cov)
            gain = jnp.linalg.solve(s_mat, h_mat @ prior_cov).T  # (n, k)
            eps = jax.random.normal(noise_key, (num_members, obs_dim), dtype=jnp.float64)
            eps = (eps - jnp.mean(eps, axis=0)) * jnp.sqrt(obs_cov)[None, :]
            expected = ens + (obs[None, :] + eps - ens @ h_mat.T) @ gain.T
            kappa = _kalman_problem_kappa(
                np.asarray(prior_cov), np.asarray(h_mat), np.asarray(jnp.diag(obs_cov))
            )
            assert_forward_error(actual, expected, condition=kappa, what="EnKF k <= M direct gain")

        # Compiled XLA memory check at large M=2000, k=3: an (M, M) float32 matrix is 16 MiB.
        m_large, n_large, k_large = 2000, 8, 3
        ens_large = jnp.zeros((m_large, n_large), dtype=jnp.float32)
        h_large = jnp.zeros((k_large, n_large), dtype=jnp.float32)
        r_large = jnp.ones((k_large,), dtype=jnp.float32)
        y_large = jnp.zeros((k_large,), dtype=jnp.float32)
        key_large = jax.random.key(0)
        compiled = (
            jax.jit(
                lambda e, y, h, r, k: enkf_update(
                    ensemble=e, observation=y, observation_matrix=h, observation_cov=r, key=k
                )
            )
            .lower(ens_large, y_large, h_large, r_large, key_large)
            .compile()
        )
        mem = compiled.memory_analysis()
        assert mem is not None
        assert mem.temp_size_in_bytes < 2 * 1024 * 1024, (
            f"Expected < 2 MiB temp memory for M={m_large}, k={k_large}, "
            f"got {mem.temp_size_in_bytes} bytes"
        )


class TestUnscentedKalmanFilter:
    """Verify UKF linear-Gaussian exactness, float32 PSD Joseph stability, and moments."""

    def test_ukf_matches_exact_kalman_on_linear_gaussian_system(self) -> None:
        """On linear f(x) = A x and h(x) = H x, UKF matches kalman_predict and kalman_update."""
        with jax.enable_x64(True):
            mean = jnp.array([1.2, -0.7, 0.5], dtype=jnp.float64)
            cov = jnp.array(
                [[1.0, 0.2, -0.1], [0.2, 0.8, 0.15], [-0.1, 0.15, 0.6]],
                dtype=jnp.float64,
            )
            a_mat = jnp.array(
                [[0.9, 0.1, 0.0], [-0.05, 0.95, 0.1], [0.0, -0.1, 0.85]],
                dtype=jnp.float64,
            )
            q_mat = 0.05 * jnp.eye(3, dtype=jnp.float64)
            h_mat = jnp.array([[1.0, 0.5, 0.0], [0.0, -0.3, 1.0]], dtype=jnp.float64)
            r_mat = jnp.array([[0.2, 0.03], [0.03, 0.15]], dtype=jnp.float64)
            obs = jnp.array([0.9, 0.4], dtype=jnp.float64)

            ref_pm, ref_pc = kalman_predict(
                mean=mean, cov=cov, transition=a_mat, process_noise=q_mat
            )
            ukf_pm, ukf_pc = ukf_predict(
                mean=mean,
                cov=cov,
                dynamics_fn=lambda x: a_mat @ x,
                process_noise=q_mat,
            )
            pred_kappa = max(
                float(np.linalg.cond(np.asarray(cov)))
                * float(np.linalg.norm(np.asarray(a_mat), 2)),
                1.0,
            )
            assert_forward_error(
                ukf_pm, ref_pm, condition=pred_kappa, what="UKF linear predict mean"
            )
            assert_forward_error(
                ukf_pc, ref_pc, condition=pred_kappa, what="UKF linear predict cov"
            )

            ref_um, ref_uc = kalman_update(
                mean=ref_pm,
                cov=ref_pc,
                observation=obs,
                observation_matrix=h_mat,
                observation_cov=r_mat,
            )
            ukf_um, ukf_uc = ukf_update(
                mean=ukf_pm,
                cov=ukf_pc,
                observation=obs,
                observation_fn=lambda x: h_mat @ x,
                observation_cov=r_mat,
            )
            upd_kappa = _kalman_problem_kappa(
                np.asarray(ref_pc), np.asarray(h_mat), np.asarray(r_mat)
            )
            assert_forward_error(ukf_um, ref_um, condition=upd_kappa, what="UKF linear update mean")
            assert_forward_error(ukf_uc, ref_uc, condition=upd_kappa, what="UKF linear update cov")

    def test_ukf_default_alpha1_preserves_1d_gaussian_fourth_moment_and_float32_psd(self) -> None:
        """Default alpha=1, beta=2, kappa=0 gives exact n=1 E[x^2]=1, Var[x^2]=2 and f32 PSD."""
        # 1D standard normal through f(x) = x^2: exact mean = 1.0, exact variance = 2.0.
        with jax.enable_x64(True):
            pm, pc = ukf_predict(
                mean=jnp.array([0.0], dtype=jnp.float64),
                cov=jnp.array([[1.0]], dtype=jnp.float64),
                dynamics_fn=lambda x: x**2,
                process_noise=jnp.zeros((1, 1), dtype=jnp.float64),
            )
            assert_forward_error(
                pm, jnp.array([1.0], dtype=jnp.float64), condition=1.0, what="E[x^2]"
            )
            assert_forward_error(
                pc, jnp.array([[2.0]], dtype=jnp.float64), condition=1.0, what="Var[x^2]"
            )

        # Float32 with tiny observation noise R = 1e-7 * I stays strictly PSD via Joseph form.
        mean32 = jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32)
        cov32 = jnp.array([[1.0, 0.8, 0.2], [0.8, 1.0, 0.3], [0.2, 0.3, 1.0]], dtype=jnp.float32)
        obs32 = jnp.array([1.01, -1.99, 0.51], dtype=jnp.float32)
        r_tiny = jnp.full((3,), 1e-7, dtype=jnp.float32)
        post_m32, post_p32 = ukf_update(
            mean=mean32,
            cov=cov32,
            observation=obs32,
            observation_fn=lambda x: x,
            observation_cov=r_tiny,
        )
        assert bool(jnp.all(jnp.isfinite(post_m32)))
        eigs = jnp.linalg.eigvalsh(post_p32)
        assert bool(jnp.all(eigs > 0.0)), f"Expected strictly PSD covariance, got eigs={eigs}"

    def test_ukf_nonlinear_range_bearing_and_transforms(self) -> None:
        """UKF handles nonlinear polar observations and composes with jit, grad, and vmap."""
        with jax.enable_x64(True):
            mean = jnp.array([3.0, 4.0], dtype=jnp.float64)
            cov = 0.25 * jnp.eye(2, dtype=jnp.float64)
            q_mat = 0.01 * jnp.eye(2, dtype=jnp.float64)
            r_diag = jnp.array([0.04, 0.01], dtype=jnp.float64)
            obs = jnp.array([5.1, jnp.arctan2(4.0, 3.0)], dtype=jnp.float64)

            def dyn_fn(x: jax.Array) -> jax.Array:
                return jnp.array([x[0] + 0.05 * jnp.sin(x[1]), x[1] + 0.05 * jnp.cos(x[0])])

            def obs_fn(x: jax.Array) -> jax.Array:
                return jnp.array([jnp.sqrt(x[0] ** 2 + x[1] ** 2), jnp.arctan2(x[1], x[0])])

            def step(m: jax.Array, p: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
                pm, pc = ukf_predict(mean=m, cov=p, dynamics_fn=dyn_fn, process_noise=q_mat)
                return ukf_update(
                    mean=pm, cov=pc, observation=y, observation_fn=obs_fn, observation_cov=r_diag
                )

            jitted = jax.jit(step)
            post_m, post_p = jitted(mean, cov, obs)
            assert post_m.shape == (2,)
            assert post_p.shape == (2, 2)
            assert bool(jnp.all(jnp.linalg.eigvalsh(post_p) > 0.0))

            grad_obs = jax.grad(lambda y: jnp.sum(jitted(mean, cov, y)[0] ** 2))(obs)
            assert bool(jnp.all(jnp.isfinite(grad_obs)))

            batched_m, _ = jax.vmap(jitted)(
                jnp.stack([mean, mean + 0.2]),
                jnp.stack([cov, cov]),
                jnp.stack([obs, obs]),
            )
            assert batched_m.shape == (2, 2)

    def test_assimilation_package_reexports_all_primitives(self) -> None:
        """opifex.uncertainty.assimilation re-exports canonical statespace primitives."""
        assert assim_enkf_update is enkf_update
        assert assim_etkf_update is etkf_update
        assert assim_ukf_predict is ukf_predict
        assert assim_ukf_update is ukf_update

    def test_etkf_degenerate_first_derivative_matches_closed_form(self) -> None:
        """Public ``etkf_update`` matches exact closed-form primal and JVP at degenerate spectra."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(202)
            raw_d = rng.standard_normal((3, 3))
            direction = jnp.asarray(0.25 * (raw_d + raw_d.T), dtype=jnp.float64)
            inv_sqrt2 = 1.0 / math.sqrt(2.0)

            for num_members, obs_dim in ((6, 3), (4, 6)):
                # Orthonormal centered ensemble X with X^T X / (M - 1) = I_3.
                raw_x = rng.standard_normal((num_members, 3))
                raw_x -= raw_x.mean(axis=0, keepdims=True)
                q_mat, _ = np.linalg.qr(raw_x, mode="reduced")
                ens = jnp.asarray(q_mat * math.sqrt(num_members - 1), dtype=jnp.float64)
                obs = jnp.zeros((obs_dim,), dtype=jnp.float64)
                if obs_dim == 3:
                    h_mat = jnp.eye(3, dtype=jnp.float64)
                else:
                    h_mat = (
                        jnp.concatenate(
                            [jnp.eye(3, dtype=jnp.float64), jnp.eye(3, dtype=jnp.float64)], axis=0
                        )
                        * inv_sqrt2
                    )

                def _etkf_of_t(
                    t: jax.Array,
                    *,
                    e_cur: jax.Array = ens,
                    y_cur: jax.Array = obs,
                    h_cur: jax.Array = h_mat,
                    k_cur: int = obs_dim,
                ) -> jax.Array:
                    r_blk = jnp.eye(3, dtype=jnp.float64) + t * direction
                    r_mat = r_blk if k_cur == 3 else jax.scipy.linalg.block_diag(r_blk, r_blk)
                    return etkf_update(
                        ensemble=e_cur,
                        observation=y_cur,
                        observation_matrix=h_cur,
                        observation_cov=r_mat,
                    )

                # For g(u) = sqrt((1 + u) / (2 + u)): g(0) = 1/sqrt(2), g'(0) = 1/(4 sqrt(2)).
                primal, tangent = jax.jvp(_etkf_of_t, (jnp.float64(0.0),), (jnp.float64(1.0),))
                assert_forward_error(
                    primal,
                    inv_sqrt2 * ens,
                    condition=2.0,
                    what=f"ETKF degenerate primal (M={num_members}, k={obs_dim})",
                )
                assert_forward_error(
                    tangent,
                    (0.25 * inv_sqrt2) * (ens @ direction),
                    condition=4.0,
                    what=f"ETKF degenerate first JVP (M={num_members}, k={obs_dim})",
                )

    @pytest.mark.xfail(
        strict=True,
        reason="Pending avitai/substrax#161 public higher-order SPD matrix roots",
    )
    def test_etkf_degenerate_high_order_ad_matches_closed_form(self) -> None:
        """Order-2 and order-3 derivatives of public ``etkf_update`` match closed-form Taylor."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(203)
            raw_d = rng.standard_normal((3, 3))
            direction = jnp.asarray(0.25 * (raw_d + raw_d.T), dtype=jnp.float64)
            d2_mat = direction @ direction
            d3_mat = d2_mat @ direction
            inv_sqrt2 = 1.0 / math.sqrt(2.0)

            for num_members, obs_dim in ((6, 3), (4, 6)):
                raw_x = rng.standard_normal((num_members, 3))
                raw_x -= raw_x.mean(axis=0, keepdims=True)
                q_mat, _ = np.linalg.qr(raw_x, mode="reduced")
                ens = jnp.asarray(q_mat * math.sqrt(num_members - 1), dtype=jnp.float64)
                obs = jnp.zeros((obs_dim,), dtype=jnp.float64)
                if obs_dim == 3:
                    h_mat = jnp.eye(3, dtype=jnp.float64)
                else:
                    h_mat = (
                        jnp.concatenate(
                            [jnp.eye(3, dtype=jnp.float64), jnp.eye(3, dtype=jnp.float64)], axis=0
                        )
                        * inv_sqrt2
                    )

                def _scalar_etkf(
                    t: jax.Array,
                    *,
                    e_cur: jax.Array = ens,
                    y_cur: jax.Array = obs,
                    h_cur: jax.Array = h_mat,
                    k_cur: int = obs_dim,
                ) -> jax.Array:
                    r_blk = jnp.eye(3, dtype=jnp.float64) + t * direction
                    r_mat = r_blk if k_cur == 3 else jax.scipy.linalg.block_diag(r_blk, r_blk)
                    return jnp.sum(
                        etkf_update(
                            ensemble=e_cur,
                            observation=y_cur,
                            observation_matrix=h_cur,
                            observation_cov=r_mat,
                        )
                    )

                # For g(u) = sqrt((1 + u) / (2 + u)):
                # g''(0) = -5 / (16 sqrt(2)), g'''(0) = 39 / (64 sqrt(2)).
                d2_ref = np.float64((-5.0 / 16.0) * inv_sqrt2 * float(jnp.sum(ens @ d2_mat)))
                d3_ref = np.float64((39.0 / 64.0) * inv_sqrt2 * float(jnp.sum(ens @ d3_mat)))
                d2 = jax.grad(jax.grad(_scalar_etkf))(jnp.float64(0.0))
                d3 = jax.grad(jax.grad(jax.grad(_scalar_etkf)))(jnp.float64(0.0))
                assert_forward_error(
                    d2,
                    d2_ref,
                    condition=8.0,
                    what=f"ETKF degenerate order-2 AD (M={num_members}, k={obs_dim})",
                )
                assert_forward_error(
                    d3,
                    d3_ref,
                    condition=16.0,
                    what=f"ETKF degenerate order-3 AD (M={num_members}, k={obs_dim})",
                )
