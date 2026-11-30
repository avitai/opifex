r"""Linear multi-fidelity GP (Kennedy & O'Hagan AR(1)) test suite.

Tests the canonical linear autoregressive multi-fidelity model

    f_i(x) = rho_i * f_{i-1}(x) + delta_i(x),

where each ``delta_i`` is an independent GP, parametrised by per-level
length-scales and output-scales plus the inter-level scaling factor
``rho_i`` (Kennedy & O'Hagan 2000 §2.5).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


# -----------------------------------------------------------------------------
# Joint kernel
# -----------------------------------------------------------------------------


def test_linear_multi_fidelity_kernel_gives_psd_gram_on_two_fidelities() -> None:
    """The K+O AR(1) block kernel produces a PSD joint Gram matrix."""
    from opifex.uncertainty.multi_fidelity import linear_multi_fidelity_kernel

    key = jax.random.PRNGKey(0)
    x_low = jax.random.uniform(key, (5, 1))
    x_high = jax.random.uniform(jax.random.PRNGKey(1), (3, 1))
    x = jnp.concatenate(
        [
            jnp.concatenate([x_low, jnp.zeros((5, 1))], axis=1),
            jnp.concatenate([x_high, jnp.ones((3, 1))], axis=1),
        ],
        axis=0,
    )
    gram = linear_multi_fidelity_kernel(
        x,
        x,
        lengthscales=(0.5, 0.5),
        output_scales=(1.0, 0.3),
        scaling_factors=(1.5,),
    )
    eigvals = jnp.linalg.eigvalsh(gram + 1e-6 * jnp.eye(gram.shape[0]))
    assert jnp.all(eigvals > 0.0)


def test_linear_multi_fidelity_kernel_reduces_to_single_kernel_at_one_fidelity() -> None:
    """With a single fidelity level the joint kernel must equal the base kernel."""
    from opifex.uncertainty.gp import rbf_kernel
    from opifex.uncertainty.multi_fidelity import linear_multi_fidelity_kernel

    x = jnp.linspace(0.0, 1.0, 6).reshape(-1, 1)
    x_levelled = jnp.concatenate([x, jnp.zeros((6, 1))], axis=1)
    gram_mf = linear_multi_fidelity_kernel(
        x_levelled,
        x_levelled,
        lengthscales=(0.4,),
        output_scales=(1.0,),
        scaling_factors=(),
    )
    gram_single = rbf_kernel(x, x, lengthscale=0.4, output_scale=1.0)
    assert jnp.allclose(gram_mf, gram_single, atol=1e-6)


# -----------------------------------------------------------------------------
# Fit / predict
# -----------------------------------------------------------------------------


def test_fit_linear_multi_fidelity_gp_returns_finite_alpha_and_cholesky() -> None:
    """fit_linear_multi_fidelity_gp produces a usable Cholesky + alpha."""
    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        LinearMultiFidelityGPState,
    )

    x_low = jnp.linspace(0.0, 1.0, 20).reshape(-1, 1)
    x_high = jnp.linspace(0.1, 0.9, 5).reshape(-1, 1)
    y_low = jnp.sin(2.0 * jnp.pi * x_low.flatten())
    y_high = jnp.sin(2.0 * jnp.pi * x_high.flatten()) + 0.1 * jnp.cos(
        4.0 * jnp.pi * x_high.flatten()
    )
    state = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.3, 0.3),
        output_scales=(1.0, 0.3),
        scaling_factors=(1.0,),
        noise_std=0.05,
    )
    assert isinstance(state, LinearMultiFidelityGPState)
    assert jnp.all(jnp.isfinite(state.cholesky))
    assert jnp.all(jnp.isfinite(state.alpha))


def test_predict_linear_multi_fidelity_gp_recovers_high_fidelity_signal() -> None:
    """Predicting at high fidelity recovers the high-fidelity training signal."""
    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        predict_linear_multi_fidelity_gp,
    )
    from opifex.uncertainty.types import PredictiveDistribution

    x_low = jnp.linspace(0.0, 1.0, 30).reshape(-1, 1)
    x_high = jnp.linspace(0.1, 0.9, 6).reshape(-1, 1)

    def low_fidelity(x: jax.Array) -> jax.Array:
        return jnp.sin(2.0 * jnp.pi * x.flatten())

    def high_fidelity(x: jax.Array) -> jax.Array:
        return jnp.sin(2.0 * jnp.pi * x.flatten()) + 0.1 * jnp.cos(4.0 * jnp.pi * x.flatten())

    y_low = low_fidelity(x_low)
    y_high = high_fidelity(x_high)
    state = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.2, 0.15),
        output_scales=(1.0, 0.3),
        scaling_factors=(1.0,),
        noise_std=0.05,
    )
    x_test = jnp.linspace(0.15, 0.85, 5).reshape(-1, 1)
    predictive_high = predict_linear_multi_fidelity_gp(state=state, x_test=x_test, target_level=1)
    assert isinstance(predictive_high, PredictiveDistribution)
    assert predictive_high.variance is not None
    truth = high_fidelity(x_test)
    assert jnp.allclose(predictive_high.mean, truth, atol=0.3)


def test_predict_linear_multi_fidelity_gp_low_fidelity_has_smaller_variance_with_more_data() -> (
    None
):
    """Low-fidelity predict has smaller variance than high-fidelity at the same x."""
    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        predict_linear_multi_fidelity_gp,
    )

    x_low = jnp.linspace(0.0, 1.0, 40).reshape(-1, 1)
    x_high = jnp.array([[0.3], [0.6]])
    y_low = jnp.sin(2.0 * jnp.pi * x_low.flatten())
    y_high = jnp.sin(2.0 * jnp.pi * x_high.flatten())
    state = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.2, 0.2),
        output_scales=(1.0, 0.3),
        scaling_factors=(1.0,),
        noise_std=0.05,
    )
    x_test = jnp.linspace(0.2, 0.8, 4).reshape(-1, 1)
    low_pred = predict_linear_multi_fidelity_gp(state=state, x_test=x_test, target_level=0)
    high_pred = predict_linear_multi_fidelity_gp(state=state, x_test=x_test, target_level=1)
    assert low_pred.variance is not None
    assert high_pred.variance is not None
    assert jnp.all(low_pred.variance < high_pred.variance)


def test_predict_linear_multi_fidelity_gp_metadata_advertises_multi_fidelity() -> None:
    """``predict_linear_multi_fidelity_gp`` advertises the linear-MF estimator."""
    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        predict_linear_multi_fidelity_gp,
    )

    x_low = jnp.linspace(0.0, 1.0, 12).reshape(-1, 1)
    x_high = jnp.linspace(0.2, 0.8, 4).reshape(-1, 1)
    y_low = jnp.sin(2.0 * jnp.pi * x_low.flatten())
    y_high = jnp.sin(2.0 * jnp.pi * x_high.flatten())
    state = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.3, 0.3),
        output_scales=(1.0, 0.3),
        scaling_factors=(1.0,),
        noise_std=0.05,
    )
    predictive = predict_linear_multi_fidelity_gp(
        state=state,
        x_test=jnp.array([[0.5]]),
        target_level=1,
    )
    metadata = dict(predictive.metadata)
    assert metadata.get("estimator") == "linear_multi_fidelity_gp"
    assert "Kennedy" in str(metadata.get("paper", ""))


def test_predict_linear_multi_fidelity_gp_evaluates_test_diagonal_in_linear_work() -> None:
    """``predict_linear_multi_fidelity_gp`` uses ``kernel_diagonal`` in ``O(m)`` without ``(m, m)``."""
    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        linear_multi_fidelity_kernel,
        predict_linear_multi_fidelity_gp,
    )

    call_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def linear_dot_kernel(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: float | jax.Array,
        output_scale: float | jax.Array,
    ) -> jax.Array:
        call_shapes.append((x1.shape, x2.shape))
        return (output_scale**2) * (0.3 + (x1 @ x2.T) / (lengthscale**2))

    x_low = jnp.array([[-1.0, 0.5], [0.2, -0.3], [1.5, 2.0], [0.8, -1.2]], dtype=jnp.float32)
    x_high = jnp.array([[-0.5, 0.4], [1.1, 0.7], [0.3, -0.9]], dtype=jnp.float32)
    y_low = jnp.array([0.4, -0.2, 2.1, -0.7], dtype=jnp.float32)
    y_high = jnp.array([0.6, 1.9, -0.4], dtype=jnp.float32)
    x_test = jnp.linspace(-1.0, 1.5, 18, dtype=jnp.float32).reshape(9, 2)

    state = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.7, 0.5),
        output_scales=(1.1, 0.4),
        scaling_factors=(1.3,),
        noise_std=0.05,
        base_kernel_fn=linear_dot_kernel,
    )
    call_shapes.clear()
    pred = predict_linear_multi_fidelity_gp(state=state, x_test=x_test, target_level=1)
    assert pred.variance is not None

    # Must NEVER materialize the (m, m) = (9, 9) test-test Gram matrix!
    assert (9, 2) not in [s1 for s1, s2 in call_shapes if s1 == s2]

    # Independent float64 linear-solve posterior variance reference against the full joint
    # block matrix, bounded via Higham (2002, Ch. 8 & Ch. 10) Cholesky + triangular
    # solve quadratic-form perturbation:
    # |v_32 - v_64| <= kappa_2(A) * gamma_{3N+1}(u_32) * ||k_*||_2 * ||A^{-1} k_*||_2
    #                  + gamma_{N+2}(u_32) * K_{ii}(x, x), with N = 7.
    with jax.enable_x64(True):
        aug_train_64 = state.x_augmented.astype(jnp.float64)
        aug_test_64 = jnp.concatenate(
            [x_test.astype(jnp.float64), jnp.ones((9, 1), dtype=jnp.float64)], axis=1
        )
        k_tt_64 = linear_multi_fidelity_kernel(
            aug_train_64,
            aug_train_64,
            lengthscales=state.lengthscales,
            output_scales=state.output_scales,
            scaling_factors=state.scaling_factors,
            base_kernel_fn=linear_dot_kernel,
        ) + (0.05**2) * jnp.eye(7, dtype=jnp.float64)
        k_xt_64 = linear_multi_fidelity_kernel(
            aug_test_64,
            aug_train_64,
            lengthscales=state.lengthscales,
            output_scales=state.output_scales,
            scaling_factors=state.scaling_factors,
            base_kernel_fn=linear_dot_kernel,
        )
        k_xx_diag_64 = jnp.diag(
            linear_multi_fidelity_kernel(
                aug_test_64,
                aug_test_64,
                lengthscales=state.lengthscales,
                output_scales=state.output_scales,
                scaling_factors=state.scaling_factors,
                base_kernel_fn=linear_dot_kernel,
            )
        )
        a_inv_k = jnp.linalg.solve(k_tt_64, k_xt_64.T)
        expected_var_64 = np.asarray(
            jnp.maximum(k_xx_diag_64 - jnp.sum(k_xt_64 * a_inv_k.T, axis=1), 0.0)
        )
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        cond_a_1 = float(np.linalg.cond(np.asarray(k_tt_64), 1))
        assert pred.variance is not None
        # LAPACK dget04: SPD joint-Gram predictive-variance forward error (1-norm, kappa_1).
        var_ratio = float(
            np.linalg.norm(np.asarray(pred.variance, dtype=np.float64) - expected_var_64, 1)
        ) / (cond_a_1 * float(np.linalg.norm(expected_var_64, 1)) * u_32)
        assert var_ratio < _LAPACK_C


def test_predict_linear_multi_fidelity_gp_validates_target_level_and_scales_equivariantly() -> None:
    """Out-of-range target_level raises ValueError, and radix-power 2^-13 amplitude scaling
    scales posterior variance by exact 2^-26 without a fixed floor clamp."""
    import pytest

    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        predict_linear_multi_fidelity_gp,
    )

    x_low = jnp.linspace(0.0, 1.0, 16, dtype=jnp.float32).reshape(-1, 1)
    x_high = jnp.array([[0.2], [0.5], [0.8]], dtype=jnp.float32)
    y_low = jnp.sin(2.0 * jnp.pi * x_low.flatten())
    y_high = jnp.sin(2.0 * jnp.pi * x_high.flatten())
    os_unit = (jnp.float32(1.0), jnp.float32(0.3))
    noise_unit = jnp.float32(0.02)

    state_unit = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.25, 0.25),
        output_scales=os_unit,
        scaling_factors=(1.0,),
        noise_std=noise_unit,
    )
    for bad_level in (-1, 2, 7, True):
        with pytest.raises(ValueError, match="target_level"):
            predict_linear_multi_fidelity_gp(
                state=state_unit,
                x_test=jnp.array([[0.2], [0.95]], dtype=jnp.float32),
                target_level=bad_level,  # type: ignore[arg-type]
            )

    scale = 2.0**-13
    s32 = jnp.float32(scale)
    state_scaled = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(s32 * y_low, s32 * y_high),
        lengthscales=(0.25, 0.25),
        output_scales=(s32 * os_unit[0], s32 * os_unit[1]),
        scaling_factors=(1.0,),
        noise_std=s32 * noise_unit,
    )
    x_query = jnp.array([[0.2], [0.95]], dtype=jnp.float32)
    pred_unit = predict_linear_multi_fidelity_gp(state=state_unit, x_test=x_query, target_level=1)
    pred_scaled = predict_linear_multi_fidelity_gp(
        state=state_scaled, x_test=x_query, target_level=1
    )
    assert pred_unit.variance is not None and pred_scaled.variance is not None
    # Radix-2 scaling shifts exponents by -13 / -26 with zero mantissa rounding: exact equality
    # fails immediately if any unscaled jitter or variance floor exists.
    np.testing.assert_array_equal(
        np.asarray(pred_scaled.variance),
        np.float32(scale**2) * np.asarray(pred_unit.variance),
    )
    with jax.enable_x64(True):
        from opifex.uncertainty.multi_fidelity import linear_multi_fidelity_kernel

        a_u64 = linear_multi_fidelity_kernel(
            state_unit.x_augmented.astype(jnp.float64),
            state_unit.x_augmented.astype(jnp.float64),
            lengthscales=state_unit.lengthscales.astype(jnp.float64),
            output_scales=state_unit.output_scales.astype(jnp.float64),
            scaling_factors=state_unit.scaling_factors.astype(jnp.float64),
        ) + (float(noise_unit) ** 2) * jnp.eye(state_unit.x_augmented.shape[0], dtype=jnp.float64)
        aug_q64 = jnp.concatenate(
            [x_query.astype(jnp.float64), jnp.ones((2, 1), dtype=jnp.float64)], axis=1
        )
        k_q64 = linear_multi_fidelity_kernel(
            aug_q64,
            state_unit.x_augmented.astype(jnp.float64),
            lengthscales=state_unit.lengthscales.astype(jnp.float64),
            output_scales=state_unit.output_scales.astype(jnp.float64),
            scaling_factors=state_unit.scaling_factors.astype(jnp.float64),
        )
        k_qq64 = jnp.diag(
            linear_multi_fidelity_kernel(
                aug_q64,
                aug_q64,
                lengthscales=state_unit.lengthscales.astype(jnp.float64),
                output_scales=state_unit.output_scales.astype(jnp.float64),
                scaling_factors=state_unit.scaling_factors.astype(jnp.float64),
            )
        )
        ainv_kq = jnp.linalg.solve(a_u64, k_q64.T)
        exact_var_64 = np.asarray(k_qq64 - jnp.sum(k_q64 * ainv_kq.T, axis=1))
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        cond_a_1 = float(np.linalg.cond(np.asarray(a_u64), 1))
        var_norm_1 = float(np.linalg.norm(exact_var_64, 1))
        # LAPACK dget04: each run checked against its float64 reference (1-norm, kappa_1, no dim factor).
        unit_var_ratio = float(
            np.linalg.norm(np.asarray(pred_unit.variance, dtype=np.float64) - exact_var_64, 1)
        ) / (cond_a_1 * var_norm_1 * u_32)
        scaled_ref_64 = (scale**2) * exact_var_64
        scaled_var_ratio = float(
            np.linalg.norm(np.asarray(pred_scaled.variance, dtype=np.float64) - scaled_ref_64, 1)
        ) / (cond_a_1 * float(np.linalg.norm(scaled_ref_64, 1)) * u_32)
        assert unit_var_ratio < _LAPACK_C
        assert scaled_var_ratio < _LAPACK_C


def test_fit_and_predict_linear_mf_gp_jit_and_grad_over_hyperparameters() -> None:
    """Linear MF GP fit and predict trace cleanly under jit and match complex-step gradients."""
    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        linear_multi_fidelity_kernel,
        predict_linear_multi_fidelity_gp,
    )

    with jax.enable_x64(True):
        x_lo = jnp.linspace(0.0, 1.0, 8, dtype=jnp.float64)[:, None]
        x_hi = jnp.linspace(0.1, 0.9, 5, dtype=jnp.float64)[:, None]
        y_lo = jnp.sin(3.0 * x_lo[:, 0])
        y_hi = 1.5 * jnp.sin(3.0 * x_hi[:, 0]) + 0.2 * x_hi[:, 0]
        x_q = jnp.array([[0.25], [0.65]], dtype=jnp.float64)
        y_q = 1.5 * jnp.sin(3.0 * x_q[:, 0]) + 0.2 * x_q[:, 0]

        def hp_loss(params: jax.Array) -> jax.Array:
            ls = params[:2]
            os = params[2:4]
            rho = params[4:5]
            noise = params[5]
            st = fit_linear_multi_fidelity_gp(
                x_train_per_level=(x_lo, x_hi),
                y_train_per_level=(y_lo, y_hi),
                lengthscales=ls,
                output_scales=os,
                scaling_factors=rho,
                noise_std=noise,
            )
            pred = predict_linear_multi_fidelity_gp(state=st, x_test=x_q, target_level=1)
            assert pred.variance is not None
            return jnp.sum((pred.mean - y_q) ** 2 + pred.variance)

        theta0 = jnp.array([0.35, 0.45, 0.9, 0.4, 1.4, 0.03], dtype=jnp.float64)
        val, grad_ad = jax.jit(jax.value_and_grad(hp_loss))(theta0)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grad_ad)))

        # Holomorphic complex-step reference (Martins, Sturdza & Alonso 2003) using
        # complex-symmetric linear solves (Kennedy & O'Hagan 2000, §2.5):
        x_all = jnp.concatenate([x_lo, x_hi], axis=0)
        y_all_c = jnp.concatenate([y_lo, y_hi], axis=0).astype(jnp.complex128)
        n0, n1 = x_lo.shape[0], x_hi.shape[0]
        n_tot = n0 + n1

        def _holomorphic_hp_loss(params_c: jax.Array) -> jax.Array:
            ls0, ls1, os0, os1, rho_c, noise_c = (
                params_c[0],
                params_c[1],
                params_c[2],
                params_c[3],
                params_c[4],
                params_c[5],
            )
            k0_aa = (os0**2) * jnp.exp(-0.5 * (x_all - x_all.T) ** 2 / (ls0**2))
            k1_hh = (os1**2) * jnp.exp(-0.5 * (x_hi - x_hi.T) ** 2 / (ls1**2))
            top = jnp.concatenate([k0_aa[:n0, :n0], rho_c * k0_aa[:n0, n0:]], axis=1)
            bot = jnp.concatenate(
                [rho_c * k0_aa[n0:, :n0], (rho_c**2) * k0_aa[n0:, n0:] + k1_hh], axis=1
            )
            a_c = jnp.concatenate([top, bot], axis=0) + (noise_c**2) * jnp.eye(
                n_tot, dtype=jnp.complex128
            )
            k0_qa = (os0**2) * jnp.exp(-0.5 * (x_q - x_all.T) ** 2 / (ls0**2))
            k1_qh = (os1**2) * jnp.exp(-0.5 * (x_q - x_hi.T) ** 2 / (ls1**2))
            k_qa = jnp.concatenate(
                [rho_c * k0_qa[:, :n0], (rho_c**2) * k0_qa[:, n0:] + k1_qh], axis=1
            )
            mean_c = k_qa @ jnp.linalg.solve(a_c, y_all_c)
            var_c = ((rho_c**2) * (os0**2) + (os1**2)) - jnp.sum(
                k_qa * jnp.linalg.solve(a_c, k_qa.T).T, axis=1
            )
            return jnp.sum((mean_c - y_q.astype(jnp.complex128)) ** 2 + var_c)

        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        step_cs = 2.0**-60
        cs_grad = jnp.array(
            [
                jnp.imag(
                    _holomorphic_hp_loss(theta0.astype(jnp.complex128).at[i].add(1j * step_cs))
                )
                / step_cs
                for i in range(theta0.shape[0])
            ],
            dtype=jnp.float64,
        )
        st0 = fit_linear_multi_fidelity_gp(
            x_train_per_level=(x_lo, x_hi),
            y_train_per_level=(y_lo, y_hi),
            lengthscales=theta0[:2],
            output_scales=theta0[2:4],
            scaling_factors=theta0[4:5],
            noise_std=theta0[5],
        )
        gram0 = linear_multi_fidelity_kernel(
            st0.x_augmented,
            st0.x_augmented,
            lengthscales=st0.lengthscales,
            output_scales=st0.output_scales,
            scaling_factors=st0.scaling_factors,
        ) + (theta0[5] ** 2) * jnp.eye(n_tot, dtype=jnp.float64)
        cond_gram_1 = float(np.linalg.cond(np.asarray(gram0), 1))
        val_ref = float(jnp.real(_holomorphic_hp_loss(theta0.astype(jnp.complex128))))
        # LAPACK dget04: SPD joint-Gram objective and gradient forward error (1-norm, kappa_1).
        assert abs(float(val) - val_ref) / (cond_gram_1 * abs(val_ref) * u_64) < _LAPACK_C
        grad_ratio = float(np.linalg.norm(np.asarray(grad_ad - cs_grad), 1)) / (
            cond_gram_1 * float(np.linalg.norm(np.asarray(cs_grad), 1)) * u_64
        )
        assert grad_ratio < _LAPACK_C
