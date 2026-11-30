r"""Non-linear multi-fidelity GP (NARGP, Perdikaris+ 2017) — Task 11.3 slice 34.

Tests the Perdikaris autoregressive non-linear multi-fidelity model

    f_0(x) ~ GP(0, k_0(x, x')),
    f_i(x) = g_i(x, f_{i-1}(x))    with g_i ~ GP composing the
                                   previous-fidelity output as an
                                   extra input dimension.

Prediction uncertainty propagates through the
fidelity chain via Monte-Carlo sampling on the previous-level
predictive distribution.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


def _assert_nargp_small_scale_equivariance(x_high: jax.Array) -> None:
    """Verify NARGP posterior variance exact radix-2 scale equivariance (scale = 2^-13)."""
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    os_small = 2.0**-13
    s32 = jnp.float32(os_small)
    noise_unit_32 = jnp.float32(0.05)
    x_low_eq = jnp.linspace(0.0, 1.0, 8, dtype=jnp.float32).reshape(-1, 1)
    y_low_32 = jnp.sin(x_low_eq.flatten())
    y_high_32 = jnp.sin(x_high.flatten())
    unit_eq_state = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low_eq, x_high),
        y_train_per_level=(y_low_32, y_high_32),
        lengthscales=(0.25, 0.4),
        output_scales=(jnp.float32(1.0), jnp.float32(1.0)),
        f_lengthscales=(jnp.float32(1.0),),
        noise_std=noise_unit_32,
    )
    small_state = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low_eq, x_high),
        y_train_per_level=(s32 * y_low_32, s32 * y_high_32),
        lengthscales=(0.25, 0.4),
        output_scales=(s32, s32),
        f_lengthscales=(s32,),
        noise_std=s32 * noise_unit_32,
    )
    unit_eq_pred = predict_nonlinear_multi_fidelity_gp(
        state=unit_eq_state,
        x_test=x_high,
        target_level=1,
        num_samples=32,
        rng_key=jax.random.key(12),
    )
    small_pred = predict_nonlinear_multi_fidelity_gp(
        state=small_state,
        x_test=x_high,
        target_level=1,
        num_samples=32,
        rng_key=jax.random.key(12),
    )
    assert unit_eq_pred.variance is not None and small_pred.variance is not None
    # Radix-2 scaling shifts exponents by -13 / -26 with zero mantissa rounding: exact equality
    # fails immediately if any unscaled jitter or variance floor exists.
    np.testing.assert_array_equal(
        np.asarray(small_pred.variance),
        np.float32(os_small**2) * np.asarray(unit_eq_pred.variance),
    )
    # Evaluate float64 reference on the identical standard-normal realization z_32 (jax.random.normal
    # draws uncorrelated uint32 vs uint64 streams when called with float32 vs float64 dtypes):
    lvl_key = jax.random.split(jax.random.key(12), 1)[0]
    z_32 = jax.random.normal(lvl_key, (32, x_high.shape[0]), dtype=jnp.float32)
    with jax.enable_x64(True):
        from opifex.uncertainty.gp import predict_exact_gp
        from opifex.uncertainty.multi_fidelity.nonlinear import _predict_level_samples

        x_low_eq64 = x_low_eq.astype(jnp.float64)
        x_high64 = x_high.astype(jnp.float64)
        y_low_64 = y_low_32.astype(jnp.float64)
        y_high_64 = y_high_32.astype(jnp.float64)
        noise_unit_64 = float(noise_unit_32)
        z_64 = z_32.astype(jnp.float64)
        unit_st64 = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low_eq64, x_high64),
            y_train_per_level=(y_low_64, y_high_64),
            lengthscales=(float(jnp.float32(0.25)), float(jnp.float32(0.4))),
            output_scales=(1.0, 1.0),
            f_lengthscales=(1.0,),
            noise_std=noise_unit_64,
        )
        small_st64 = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low_eq64, x_high64),
            y_train_per_level=(os_small * y_low_64, os_small * y_high_64),
            lengthscales=(float(jnp.float32(0.25)), float(jnp.float32(0.4))),
            output_scales=(os_small, os_small),
            f_lengthscales=(os_small,),
            noise_std=os_small * noise_unit_64,
        )

        def _ref_var_64(st64: object) -> np.ndarray:
            p0 = predict_exact_gp(state=st64.level_states[0], x_test=x_high64)  # type: ignore[attr-defined]
            assert p0.variance is not None
            f_samp = p0.mean[None, :] + jnp.sqrt(jnp.maximum(p0.variance[None, :], 0.0)) * z_64
            sm, sv = _predict_level_samples(st64, 1, x_high64, f_samp)  # type: ignore[arg-type]
            return np.asarray(jnp.maximum(jnp.mean(sv, axis=0) + jnp.var(sm, axis=0), 0.0))

        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        l0 = np.asarray(unit_st64.level_states[0].cholesky)
        l1 = np.asarray(unit_st64.level_states[1].cholesky)
        cond_eq_1 = max(
            float(np.linalg.cond(l0 @ l0.T, 1)),
            float(np.linalg.cond(l1 @ l1.T, 1)),
        )
        unit_ref_64 = _ref_var_64(unit_st64)
        small_ref_64 = _ref_var_64(small_st64)
        # LAPACK dget04: each run checked against its float64 reference (1-norm, kappa_1, no dim factor).
        unit_eq_ratio = float(
            np.linalg.norm(np.asarray(unit_eq_pred.variance, dtype=np.float64) - unit_ref_64, 1)
        ) / (cond_eq_1 * float(np.linalg.norm(unit_ref_64, 1)) * u_32)
        small_eq_ratio = float(
            np.linalg.norm(np.asarray(small_pred.variance, dtype=np.float64) - small_ref_64, 1)
        ) / (cond_eq_1 * float(np.linalg.norm(small_ref_64, 1)) * u_32)
        assert unit_eq_ratio < _LAPACK_C
        assert small_eq_ratio < _LAPACK_C


def _holomorphic_nargp_objective(
    hp_c: jax.Array,
    x0: jax.Array,
    y0: jax.Array,
    x1: jax.Array,
    y1: jax.Array,
    xt_q: jax.Array,
) -> jax.Array:
    """Complex-analytic continuation of 2-level NARGP objective for complex-step verification."""
    mc_noise = jax.random.normal(
        jax.random.split(jax.random.key(44), 1)[0], (32, xt_q.shape[0]), dtype=jnp.float64
    )
    w_obj_c = jnp.array([0.4, -0.7, 0.9], dtype=jnp.complex128)
    ls0, ls1, os0, os1, fls, bls, bos, ns0, ns1 = (
        hp_c[0],
        hp_c[1],
        hp_c[2],
        hp_c[3],
        hp_c[4],
        hp_c[5],
        hp_c[6],
        hp_c[7],
        hp_c[8],
    )
    k0_00 = (os0**2) * jnp.exp(-0.5 * (x0 - x0.T) ** 2 / (ls0**2)) + (ns0**2) * jnp.eye(
        x0.shape[0], dtype=jnp.complex128
    )
    alpha0 = jnp.linalg.solve(k0_00, y0.astype(jnp.complex128))
    f_tr = (((os0**2) * jnp.exp(-0.5 * (x1 - x0.T) ** 2 / (ls0**2))) @ alpha0)[:, None]
    k0_q0 = (os0**2) * jnp.exp(-0.5 * (xt_q - x0.T) ** 2 / (ls0**2))
    mu0_q = k0_q0 @ alpha0
    var0_q = (os0**2) - jnp.sum(k0_q0 * jnp.linalg.solve(k0_00, k0_q0.T).T, axis=1)

    k_rho_11 = (os1**2) * jnp.exp(-0.5 * (x1 - x1.T) ** 2 / (ls1**2))
    k_f_11 = jnp.exp(-0.5 * (f_tr - f_tr.T) ** 2 / (fls**2))
    k_bias_11 = (bos**2) * jnp.exp(-0.5 * (x1 - x1.T) ** 2 / (bls**2))
    gram1 = k_rho_11 * k_f_11 + k_bias_11 + (ns1**2) * jnp.eye(x1.shape[0], dtype=jnp.complex128)
    alpha1 = jnp.linalg.solve(gram1, y1.astype(jnp.complex128))

    f_flat = (mu0_q[None, :] + jnp.sqrt(var0_q)[None, :] * mc_noise).reshape(-1, 1)
    k_rho_c = (os1**2) * jnp.exp(-0.5 * (x1 - xt_q.T) ** 2 / (ls1**2))
    k_bias_c = (bos**2) * jnp.exp(-0.5 * (x1 - xt_q.T) ** 2 / (bls**2))
    k_f_c = jnp.exp(-0.5 * (f_tr - f_flat.T) ** 2 / (fls**2)).reshape(
        x1.shape[0], 32, xt_q.shape[0]
    )
    k_cross = (k_rho_c[:, None, :] * k_f_c + k_bias_c[:, None, :]).reshape(
        x1.shape[0], 32 * xt_q.shape[0]
    )
    s_means = (k_cross.T @ alpha1).reshape(32, xt_q.shape[0])
    s_vars = (
        ((os1**2) + (bos**2)) - jnp.sum(k_cross * jnp.linalg.solve(gram1, k_cross), axis=0)
    ).reshape(32, xt_q.shape[0])
    p_mean = jnp.mean(s_means, axis=0)
    p_var = jnp.mean(s_vars, axis=0) + jnp.mean((s_means - p_mean[None, :]) ** 2, axis=0)
    return jnp.sum(p_mean * w_obj_c) + 0.5 * jnp.sum(p_var)


def test_fit_nonlinear_multi_fidelity_gp_returns_per_level_states() -> None:
    """fit_nonlinear_multi_fidelity_gp produces one fitted GP per fidelity level."""
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        NonLinearMultiFidelityGPState,
    )

    x_low = jnp.linspace(0.0, 1.0, 20).reshape(-1, 1)
    x_high = jnp.linspace(0.1, 0.9, 6).reshape(-1, 1)
    y_low = jnp.sin(2.0 * jnp.pi * x_low.flatten())
    y_high = jnp.sin(2.0 * jnp.pi * x_high.flatten()) ** 2  # non-linear
    state = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.3, 0.3),
        output_scales=(1.0, 0.5),
        noise_std=0.05,
    )
    assert isinstance(state, NonLinearMultiFidelityGPState)
    assert len(state.level_states) == 2


def test_predict_nonlinear_multi_fidelity_gp_recovers_high_fidelity_signal() -> None:
    """Predicting at level 1 recovers the non-linear ``sin(2 pi x)^2`` truth."""
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )
    from opifex.uncertainty.types import PredictiveDistribution

    x_low = jnp.linspace(0.0, 1.0, 40).reshape(-1, 1)
    x_high = jnp.linspace(0.05, 0.95, 10).reshape(-1, 1)

    def low_fidelity(x: jax.Array) -> jax.Array:
        return jnp.sin(2.0 * jnp.pi * x.flatten())

    def high_fidelity(x: jax.Array) -> jax.Array:
        return jnp.sin(2.0 * jnp.pi * x.flatten()) ** 2

    state = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(low_fidelity(x_low), high_fidelity(x_high)),
        lengthscales=(0.15, 0.2),
        output_scales=(1.0, 0.5),
        noise_std=0.03,
    )
    x_test = jnp.linspace(0.2, 0.8, 4).reshape(-1, 1)
    predictive = predict_nonlinear_multi_fidelity_gp(
        state=state,
        x_test=x_test,
        target_level=1,
        num_samples=128,
        rng_key=jax.random.PRNGKey(0),
    )
    assert isinstance(predictive, PredictiveDistribution)
    assert predictive.variance is not None
    truth = high_fidelity(x_test)
    # Posterior z-score calibration bound: |mean - truth| <= 3.5 * sqrt(var + noise_std^2)
    # (one-sided Gaussian tail Phi(-3.5) = 2.33e-4 per point):
    pred_std = jnp.sqrt(predictive.variance + 0.03**2)
    assert bool(jnp.all(jnp.abs(predictive.mean - truth) <= 3.5 * pred_std))


def test_predict_nonlinear_multi_fidelity_gp_metadata_advertises_nargp() -> None:
    """Metadata advertises the NARGP non-linear MF estimator."""
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    x_low = jnp.linspace(0.0, 1.0, 12).reshape(-1, 1)
    x_high = jnp.linspace(0.2, 0.8, 5).reshape(-1, 1)
    y_low = jnp.sin(2.0 * jnp.pi * x_low.flatten())
    y_high = jnp.sin(2.0 * jnp.pi * x_high.flatten()) ** 2
    state = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.3, 0.3),
        output_scales=(1.0, 0.5),
        noise_std=0.05,
    )
    predictive = predict_nonlinear_multi_fidelity_gp(
        state=state,
        x_test=jnp.array([[0.5]]),
        target_level=1,
        num_samples=64,
        rng_key=jax.random.PRNGKey(1),
    )
    metadata = dict(predictive.metadata)
    assert metadata.get("estimator") == "nonlinear_multi_fidelity_gp"
    assert "Perdikaris" in str(metadata.get("paper", ""))


def test_predict_nonlinear_multi_fidelity_gp_level_zero_matches_exact_gp() -> None:
    """Predict at level 0 reduces to the underlying low-fidelity ExactGP."""
    from opifex.uncertainty.gp import fit_exact_gp, predict_exact_gp
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    x_low = jnp.linspace(0.0, 1.0, 12).reshape(-1, 1)
    x_high = jnp.linspace(0.2, 0.8, 4).reshape(-1, 1)
    y_low = jnp.sin(2.0 * jnp.pi * x_low.flatten())
    y_high = jnp.sin(2.0 * jnp.pi * x_high.flatten()) ** 2
    state = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_high),
        y_train_per_level=(y_low, y_high),
        lengthscales=(0.3, 0.3),
        output_scales=(1.0, 0.5),
        noise_std=0.05,
    )
    exact_state = fit_exact_gp(
        x_train=x_low,
        y_train=y_low,
        lengthscale=0.3,
        output_scale=1.0,
        noise_std=0.05,
    )
    x_test = jnp.linspace(0.2, 0.8, 5).reshape(-1, 1)
    nargp_pred = predict_nonlinear_multi_fidelity_gp(
        state=state,
        x_test=x_test,
        target_level=0,
        num_samples=1,
        rng_key=jax.random.PRNGKey(2),
    )
    exact_pred = predict_exact_gp(state=exact_state, x_test=x_test)
    assert jnp.allclose(nargp_pred.mean, exact_pred.mean, atol=1e-5)


def test_nargp_structured_base_kernel_isolates_domain_features_and_supports_jit_grad() -> None:
    """Custom ``base_kernel_fn`` only sees ``d``-dim ``x`` (never ``f_{i-1}``) and jit/grad work."""
    import pytest
    from substrax.testing import TraceCounter

    from opifex.uncertainty.gp import rbf_kernel
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    d = 4

    def tanimoto_domain_kernel(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: float | jax.Array,
        output_scale: float | jax.Array,
    ) -> jax.Array:
        # Strict contract: domain fingerprint kernel only accepts d-dimensional x!
        if x1.shape[1] != d or x2.shape[1] != d:
            raise AssertionError(f"Expected feature dim {d}, got {x1.shape[1]} and {x2.shape[1]}")
        del lengthscale
        dot = x1 @ x2.T
        n1 = jnp.sum(x1 * x1, axis=-1, keepdims=True)
        n2 = jnp.sum(x2 * x2, axis=-1, keepdims=True).T
        denom = jnp.maximum(n1 + n2 - dot, jnp.asarray(1e-8, dtype=x1.dtype))
        return (output_scale**2) * (dot / denom)

    x_low = jnp.array(
        [
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    y_low = jnp.array([0.5, 0.8, -0.2, 0.1, 0.3, 1.1], dtype=jnp.float32)
    x_high = x_low[:4]
    y_high = y_low[:4] ** 2 + 0.2
    x_test = jnp.array([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]], dtype=jnp.float32)

    counter = TraceCounter()

    def run_nargp(params: jax.Array) -> jax.Array:
        st = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low, x_high),
            y_train_per_level=(y_low, y_high),
            lengthscales=(params[0], params[1]),
            output_scales=(params[2], params[3]),
            noise_std=params[4],
            base_kernel_fn=tanimoto_domain_kernel,
            f_kernel_fn=rbf_kernel,
        )
        pd = predict_nonlinear_multi_fidelity_gp(
            state=st,
            x_test=x_test,
            target_level=1,
            num_samples=32,
            rng_key=jax.random.key(7),
        )
        assert pd.variance is not None
        return jnp.sum(pd.mean**2 + pd.variance)

    jitted = jax.jit(counter.wrap(run_nargp))
    init_params = jnp.array([0.5, 0.6, 1.0, 0.8, 0.05], dtype=jnp.float32)
    with counter.expect(new_traces=1):
        val1 = jitted(init_params)
    with counter.expect(new_traces=0):
        _ = jitted(init_params + 0.05)
    assert bool(jnp.isfinite(val1))

    grads = jax.grad(run_nargp)(init_params)
    assert grads.shape == (5,)
    assert bool(jnp.all(jnp.isfinite(grads)))

    with pytest.raises(ValueError, match="kernel_fns"):
        fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low, x_high),
            y_train_per_level=(y_low, y_high),
            lengthscales=(0.5, 0.5),
            output_scales=(1.0, 1.0),
            noise_std=0.05,
            kernel_fns=(tanimoto_domain_kernel,),
        )

    with jax.enable_x64(True):
        st64 = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low.astype(jnp.float64), x_high.astype(jnp.float64)),
            y_train_per_level=(y_low.astype(jnp.float64), y_high.astype(jnp.float64)),
            lengthscales=(0.5, 0.6),
            output_scales=(1.0, 0.8),
            noise_std=0.05,
            base_kernel_fn=tanimoto_domain_kernel,
            f_kernel_fn=rbf_kernel,
        )
        pd64 = predict_nonlinear_multi_fidelity_gp(
            state=st64,
            x_test=x_test.astype(jnp.float64),
            target_level=1,
            num_samples=16,
            rng_key=jax.random.key(9),
        )
        assert pd64.mean.dtype == jnp.float64
        assert pd64.variance is not None and pd64.variance.dtype == jnp.float64


def test_nargp_large_amplitude_linear_scaling_and_multilevel_contracts() -> None:
    """NARGP evaluates raw unnormalized f_{i-1} with explicit f_lengthscales, splits RNG keys
    per level, preserves small-scale variance without a 1e-6 floor, and validates target_level."""
    import pytest

    from opifex.uncertainty.gp import fit_exact_gp, predict_exact_gp, rbf_kernel
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    x_low = jnp.linspace(0.0, 1.0, 45).reshape(-1, 1)
    x_high_uniform = jnp.linspace(0.0, 1.0, 5).reshape(-1, 1)
    x_high_osc = jnp.linspace(0.0, 1.0, 4).reshape(-1, 1)
    y_low = 50.0 * jnp.sin(4.0 * x_low.flatten())
    y_high_uniform = 100.0 * jnp.sin(4.0 * x_high_uniform.flatten())
    y_low_osc = 50.0 * jnp.sin(10.0 * x_low.flatten())
    y_high_osc = 100.0 * jnp.sin(10.0 * x_high_osc.flatten())
    x_test = jnp.linspace(0.05, 0.95, 25).reshape(-1, 1)
    y_true = 100.0 * jnp.sin(4.0 * x_test.flatten())
    y_true_osc = 100.0 * jnp.sin(10.0 * x_test.flatten())

    # Scaling check for raw unnormalized f_0 in [-50, +50]: smooth 100*sin(4x) completes only
    # 4/(2*pi) = 0.64 cycles on [0, 1] (well above the 5-knot Nyquist rate, so a 1-D single-
    # fidelity ExactGP interpolates to ~0.30 RMSE without needing low-fidelity data). Here we
    # specifically isolate f_lengthscales scaling: unit f_lengthscales=(1.0,) treats f_0 as
    # O(1), collapsing k_f(f, f') toward an identity matrix (~57.5 RMSE vs ~1.1 RMSE with
    # matched f_lengthscales=(120.0,)). Multi-fidelity advantage over the best single-fidelity
    # GP is tested immediately below on under-sampled 100*sin(10x) (4 knots for 1.59 cycles).
    unit_f_scale_uniform = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low[:30], x_high_uniform),
        y_train_per_level=(y_low[:30], y_high_uniform),
        lengthscales=(0.5, 5.0),
        output_scales=(50.0, 240.0),
        f_lengthscales=(1.0,),
        bias_lengthscales=(1.0,),
        bias_output_scales=(1.0,),
        noise_std=0.1,
    )
    unit_f_scale_uniform_rmse = float(
        jnp.sqrt(
            jnp.mean(
                (
                    predict_nonlinear_multi_fidelity_gp(
                        state=unit_f_scale_uniform,
                        x_test=x_test,
                        target_level=1,
                        num_samples=64,
                        rng_key=jax.random.key(11),
                    ).mean
                    - y_true
                )
                ** 2
            )
        )
    )
    sf_best_osc_rmse = min(
        float(
            jnp.sqrt(
                jnp.mean(
                    (
                        predict_exact_gp(
                            state=fit_exact_gp(
                                x_train=x_high_osc,
                                y_train=y_high_osc,
                                lengthscale=ls,
                                output_scale=100.0,
                                noise_std=0.5,
                            ),
                            x_test=x_test,
                        ).mean
                        - y_true_osc
                    )
                    ** 2
                )
            )
        )
        for ls in (0.15, 0.5, 1.0)
    )

    for kernel in (
        rbf_kernel,
        lambda x1, x2, *, lengthscale, output_scale: rbf_kernel(
            x1, x2, lengthscale=lengthscale, output_scale=output_scale
        ),
    ):
        mf_uniform = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low[:30], x_high_uniform),
            y_train_per_level=(y_low[:30], y_high_uniform),
            lengthscales=(0.5, 5.0),
            output_scales=(50.0, 240.0),
            f_lengthscales=(120.0,),
            bias_lengthscales=(1.0,),
            bias_output_scales=(1.0,),
            noise_std=0.1,
            base_kernel_fn=kernel,
        )
        pred_uniform = predict_nonlinear_multi_fidelity_gp(
            state=mf_uniform,
            x_test=x_test,
            target_level=1,
            num_samples=64,
            rng_key=jax.random.key(11),
        )
        rmse_uniform = float(jnp.sqrt(jnp.mean((pred_uniform.mean - y_true) ** 2)))
        assert rmse_uniform < unit_f_scale_uniform_rmse

        mf_osc = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low, x_high_osc),
            y_train_per_level=(y_low_osc, y_high_osc),
            lengthscales=(0.15, 5.0),
            output_scales=(50.0, 240.0),
            f_lengthscales=(120.0,),
            bias_lengthscales=(1.0,),
            bias_output_scales=(1.0,),
            noise_std=0.5,
            base_kernel_fn=kernel,
        )
        pred_osc = predict_nonlinear_multi_fidelity_gp(
            state=mf_osc,
            x_test=x_test,
            target_level=1,
            num_samples=64,
            rng_key=jax.random.key(11),
        )
        rmse_osc = float(jnp.sqrt(jnp.mean((pred_osc.mean - y_true_osc) ** 2)))
        assert rmse_osc < sf_best_osc_rmse

    x_high = x_high_uniform
    y_high = y_high_uniform
    _assert_nargp_small_scale_equivariance(x_high)

    # 3-level fit + f_lengthscales + validation bounds (no RecursionError on target_level=-1)
    st3 = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_low, x_low[::2], x_high),
        y_train_per_level=(y_low, 1.5 * y_low[::2], y_high),
        lengthscales=(0.5, 0.5, 0.5),
        output_scales=(50.0, 75.0, 100.0),
        noise_std=0.05,
        f_lengthscales=(25.0, 40.0),
    )
    pd3 = predict_nonlinear_multi_fidelity_gp(
        state=st3,
        x_test=x_test[:4],
        target_level=2,
        num_samples=32,
        rng_key=jax.random.key(13),
    )
    assert bool(jnp.all(jnp.isfinite(pd3.mean)))

    for bad_level in (-1, 3):
        with pytest.raises(ValueError, match="target_level"):
            predict_nonlinear_multi_fidelity_gp(
                state=st3,
                x_test=x_test[:2],
                target_level=bad_level,
                rng_key=jax.random.key(14),
            )
    with pytest.raises(ValueError, match="at least 1 fidelity"):
        fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(),
            y_train_per_level=(),
            lengthscales=(),
            output_scales=(),
            noise_std=0.05,
        )


def _decimal_perdikaris_gram_and_condition(
    z1: jax.Array,
    z2: jax.Array,
    *,
    ls_rho: float,
    os_rho: float,
    ls_f: float,
    ls_bias: float,
    os_bias: float,
) -> tuple[np.ndarray, float]:
    """Compute 60-digit Decimal Perdikaris composite Gram reference and 1-norm condition."""
    with localcontext() as ctx:
        ctx.prec = 60

        def _dec_rbf(a_row: np.ndarray, b_row: np.ndarray, ls_v: float, os_v: float) -> Decimal:
            d_l, d_o = Decimal(ls_v), Decimal(os_v)
            sq = sum(
                (Decimal(float(u)) - Decimal(float(v))) ** 2
                for u, v in zip(a_row, b_row, strict=True)
            )
            return (d_o * d_o) * (Decimal("-0.5") * sq / (d_l * d_l)).exp()

        z1_np, z2_np = np.asarray(z1), np.asarray(z2)
        expected_gram = np.zeros((z1_np.shape[0], z2_np.shape[0]), dtype=np.float64)
        for r_i in range(z1_np.shape[0]):
            for c_j in range(z2_np.shape[0]):
                kr = _dec_rbf(z1_np[r_i, :-1], z2_np[c_j, :-1], ls_rho, os_rho)
                kf = _dec_rbf(z1_np[r_i, -1:], z2_np[c_j, -1:], ls_f, 1.0)
                kb = _dec_rbf(z1_np[r_i, :-1], z2_np[c_j, :-1], ls_bias, os_bias)
                expected_gram[r_i, c_j] = float(kr * kf + kb)

    def _cf_nargp_gram(
        a_in: jax.Array,
        b_in: jax.Array,
        l_rho: jax.Array,
        o_rho: jax.Array,
        l_f: jax.Array,
        l_b: jax.Array,
        o_b: jax.Array,
    ) -> jax.Array:
        dx = a_in[:, None, :-1] - b_in[None, :, :-1]
        sq_x = jnp.sum(dx * dx, axis=-1)
        df = a_in[:, None, -1:] - b_in[None, :, -1:]
        sq_f = jnp.sum(df * df, axis=-1)
        kr = (o_rho**2) * jnp.exp(-0.5 * sq_x / (l_rho**2))
        kf = jnp.exp(-0.5 * sq_f / (l_f**2))
        kb = (o_b**2) * jnp.exp(-0.5 * sq_x / (l_b**2))
        return jnp.ravel(kr * kf + kb)

    gram_in = (
        z1,
        z2,
        jnp.float64(ls_rho),
        jnp.float64(os_rho),
        jnp.float64(ls_f),
        jnp.float64(ls_bias),
        jnp.float64(os_bias),
    )
    gram_jacs = jax.jacrev(_cf_nargp_gram, argnums=(0, 1, 2, 3, 4, 5, 6))(*gram_in)
    out_size = expected_gram.size
    gram_ref_1 = float(np.linalg.norm(np.ravel(expected_gram), 1))
    gram_num_1 = sum(
        float(np.sum(np.abs(np.asarray(j).reshape(out_size, -1)) @ np.abs(np.ravel(np.asarray(x)))))
        for j, x in zip(gram_jacs, gram_in, strict=True)
    )
    cond_nargp_gram = max(1.0, gram_num_1 / gram_ref_1)
    return expected_gram, cond_nargp_gram


def test_perdikaris_two_term_gram_parity_and_level_state_contract() -> None:
    """Exact Gram-matrix parity with Perdikaris et al. (2017, Eq. 2.12) and per-level ExactGPState contract."""

    from opifex.uncertainty.gp import (
        exact_gp_loocv_log_predictive,
        predict_exact_gp,
        rbf_kernel,
    )
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        nargp_composite_kernel,
        predict_nonlinear_multi_fidelity_gp,
    )

    with jax.enable_x64(True):
        z1 = jnp.array([[0.1, -0.4, 1.2], [0.5, 0.2, -0.7], [0.9, -0.1, 0.3]], dtype=jnp.float64)
        z2 = jnp.array([[0.2, 0.3, 0.5], [0.8, -0.2, -0.4]], dtype=jnp.float64)
        ls_rho, os_rho = 0.35, 1.4
        ls_f = 0.85
        ls_bias, os_bias = 0.65, 0.45

        gram = nargp_composite_kernel(
            z1,
            z2,
            interaction_lengthscale=ls_rho,
            interaction_output_scale=os_rho,
            f_lengthscale=ls_f,
            bias_lengthscale=ls_bias,
            bias_output_scale=os_bias,
            base_kernel_fn=rbf_kernel,
            f_kernel_fn=rbf_kernel,
        )
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        expected_gram, cond_nargp_gram = _decimal_perdikaris_gram_and_condition(
            z1,
            z2,
            ls_rho=ls_rho,
            os_rho=os_rho,
            ls_f=ls_f,
            ls_bias=ls_bias,
            os_bias=os_bias,
        )
        gram_ref_1 = float(np.linalg.norm(np.ravel(expected_gram), 1))
        # Mixed condition over all 7 real inputs via jax.jacrev (Gohberg & Koltracht 1993,
        # Eq. 2.7; Beltrán, Noferini & Vannieuwenhoven 2024, Theorem 5.11):
        gram_ratio = float(np.linalg.norm(np.ravel(np.asarray(gram) - expected_gram), 1)) / (
            cond_nargp_gram * gram_ref_1 * u_64
        )
        assert gram_ratio < _LAPACK_C

        x0 = jnp.linspace(0.0, 1.0, 15, dtype=jnp.float64).reshape(-1, 1)
        y0 = jnp.sin(2.0 * jnp.pi * x0[:, 0])
        x1 = jnp.array([[0.15], [0.45], [0.75], [0.90]], dtype=jnp.float64)
        y1 = (x1[:, 0] - 0.5) * (jnp.sin(2.0 * jnp.pi * x1[:, 0]) ** 2) + 0.1 * x1[:, 0]
        noise_1 = 2e-3
        state_exact = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x0, x1),
            y_train_per_level=(y0, y1),
            lengthscales=(0.25, ls_rho),
            output_scales=(1.0, os_rho),
            f_lengthscales=(ls_f,),
            bias_lengthscales=(ls_bias,),
            bias_output_scales=(os_bias,),
            noise_std=(1e-4, noise_1),
        )
        f0_on_x1 = predict_nonlinear_multi_fidelity_gp(
            state=state_exact, x_test=x1, target_level=0, num_samples=1, rng_key=jax.random.key(0)
        ).mean
        raw_aug = jnp.concatenate([x1, f0_on_x1[:, None]], axis=1)
        # At target_level=0, predict returns predict_exact_gp(level 0, x1) (nonlinear.py:626), the
        # same call fit makes to build level 1's inputs (nonlinear.py:544), on the same inputs:
        np.testing.assert_array_equal(
            np.asarray(state_exact.level_states[1].x_train), np.asarray(raw_aug)
        )
        gram_1_np = np.asarray(
            nargp_composite_kernel(
                raw_aug,
                raw_aug,
                interaction_lengthscale=ls_rho,
                interaction_output_scale=os_rho,
                f_lengthscale=ls_f,
                bias_lengthscale=ls_bias,
                bias_output_scale=os_bias,
            )
            + (noise_1**2) * jnp.eye(x1.shape[0], dtype=jnp.float64)
        )
        chol_1_np = np.asarray(state_exact.level_states[1].cholesky)
        chol_dim = gram_1_np.shape[0]
        # LAPACK dpot01/dget01: Cholesky factorization residual ||L L^T - A||_1 / (n ||A||_1 u).
        chol_ratio = float(np.linalg.norm(chol_1_np @ chol_1_np.T - gram_1_np, 1)) / (
            chol_dim * float(np.linalg.norm(gram_1_np, 1)) * u_64
        )
        assert chol_ratio < _LAPACK_C

        direct_lvl1 = predict_exact_gp(
            state=state_exact.level_states[1],
            x_test=state_exact.level_states[1].x_train,
        )
        # Exact GP posterior mean identity at training points: mu(X) = y - sigma_n^2 * alpha
        expected_mean_1 = np.asarray(y1 - (noise_1**2) * state_exact.level_states[1].alpha)
        cond_gram_1 = float(np.linalg.cond(gram_1_np, 1))
        # LAPACK dget04: SPD Gram posterior-mean forward error (1-norm, kappa_1, no dim factor).
        mean1_ratio = float(np.linalg.norm(np.asarray(direct_lvl1.mean) - expected_mean_1, 1)) / (
            cond_gram_1 * float(np.linalg.norm(expected_mean_1, 1)) * u_64
        )
        assert mean1_ratio < _LAPACK_C
        assert bool(jnp.isfinite(exact_gp_loocv_log_predictive(state=state_exact.level_states[1])))

        def strict_1d_x_kernel(
            xa: jax.Array,
            xb: jax.Array,
            *,
            lengthscale: float | jax.Array,
            output_scale: float | jax.Array,
        ) -> jax.Array:
            if xa.shape[1] != 1 or xb.shape[1] != 1:
                raise ValueError(f"Expected 1-D x columns, got {xa.shape} and {xb.shape}.")
            return rbf_kernel(xa, xb, lengthscale=lengthscale, output_scale=output_scale)

        state_strict = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x0, x1),
            y_train_per_level=(y0, y1),
            lengthscales=(0.25, ls_rho),
            output_scales=(1.0, os_rho),
            f_lengthscales=(ls_f,),
            bias_lengthscales=(ls_bias,),
            bias_output_scales=(os_bias,),
            noise_std=(1e-4, noise_1),
            base_kernel_fn=strict_1d_x_kernel,
            f_kernel_fn=rbf_kernel,
        )
        direct_strict = predict_exact_gp(
            state=state_strict.level_states[1],
            x_test=state_strict.level_states[1].x_train,
        )
        expected_strict = np.asarray(y1 - (noise_1**2) * state_strict.level_states[1].alpha)
        # LAPACK dget04: SPD Gram posterior-mean forward error (1-norm, kappa_1, no dim factor).
        strict_ratio = float(
            np.linalg.norm(np.asarray(direct_strict.mean) - expected_strict, 1)
        ) / (cond_gram_1 * float(np.linalg.norm(expected_strict, 1)) * u_64)
        assert strict_ratio < _LAPACK_C


def test_perdikaris_nonlinear_sin_and_forrester_benchmarks() -> None:
    """NARGP beats the best single-fidelity ExactGP across log-spaced lengthscales by >2x on
    Perdikaris et al. (2017) nonlinear_sin and multi-fidelity Forrester benchmarks."""

    import numpy as np

    from opifex.uncertainty.gp import fit_exact_gp, predict_exact_gp
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    def _best_single_fidelity_rmse(
        x_tr: jax.Array,
        y_tr: jax.Array,
        x_ev: jax.Array,
        y_ev: jax.Array,
        *,
        output_scale: float,
        noise_std: float,
    ) -> float:
        return min(
            float(
                jnp.sqrt(
                    jnp.mean(
                        (
                            predict_exact_gp(
                                state=fit_exact_gp(
                                    x_train=x_tr,
                                    y_train=y_tr,
                                    lengthscale=float(ls),
                                    output_scale=output_scale,
                                    noise_std=noise_std,
                                ),
                                x_test=x_ev,
                            ).mean
                            - y_ev
                        )
                        ** 2
                    )
                )
            )
            for ls in np.logspace(-1.5, 0.5, 17)
        )

    with jax.enable_x64(True):
        x_grid = jnp.linspace(0.0, 1.0, 200, dtype=jnp.float64).reshape(-1, 1)

        # 1. Perdikaris et al. (2017) nonlinear_sin benchmark (n_low=50, n_high=14)
        x_low_sin = jnp.linspace(0.0, 1.0, 50, dtype=jnp.float64).reshape(-1, 1)
        x_high_sin = jnp.linspace(0.0, 1.0, 14, dtype=jnp.float64).reshape(-1, 1)
        y_low_sin = jnp.sin(8.0 * jnp.pi * x_low_sin[:, 0])
        y_high_sin = (x_high_sin[:, 0] - jnp.sqrt(2.0)) * (
            jnp.sin(8.0 * jnp.pi * x_high_sin[:, 0]) ** 2
        )
        y_true_sin = (x_grid[:, 0] - jnp.sqrt(2.0)) * (jnp.sin(8.0 * jnp.pi * x_grid[:, 0]) ** 2)

        state_sin = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low_sin, x_high_sin),
            y_train_per_level=(y_low_sin, y_high_sin),
            lengthscales=(0.06, 0.8),
            output_scales=(1.0, 1.2),
            f_lengthscales=(0.8,),
            bias_lengthscales=(1.0,),
            bias_output_scales=(0.05,),
            noise_std=(1e-5, 1e-4),
        )
        pred_sin = predict_nonlinear_multi_fidelity_gp(
            state=state_sin,
            x_test=x_grid,
            target_level=1,
            num_samples=128,
            rng_key=jax.random.key(21),
        )
        rmse_sin = float(jnp.sqrt(jnp.mean((pred_sin.mean - y_true_sin) ** 2)))
        best_sf_sin = _best_single_fidelity_rmse(
            x_high_sin, y_high_sin, x_grid, y_true_sin, output_scale=1.2, noise_std=1e-4
        )
        # NARGP fuses 50 low-fidelity phase knots to beat every single-fidelity lengthscale by >2x
        assert rmse_sin < 0.5 * best_sf_sin

        # 2. Multi-fidelity Forrester benchmark (n_low=25, n_high=6)
        x_low_for = jnp.linspace(0.0, 1.0, 25, dtype=jnp.float64).reshape(-1, 1)
        x_high_for = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64).reshape(-1, 1)
        y_high_for_train = ((6.0 * x_high_for[:, 0] - 2.0) ** 2) * jnp.sin(
            12.0 * x_high_for[:, 0] - 4.0
        )
        y_low_for_train = (
            0.5 * ((6.0 * x_low_for[:, 0] - 2.0) ** 2) * jnp.sin(12.0 * x_low_for[:, 0] - 4.0)
            + 10.0 * (x_low_for[:, 0] - 0.5)
            + 5.0
        )
        state_for = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x_low_for, x_high_for),
            y_train_per_level=(y_low_for_train, y_high_for_train),
            lengthscales=(0.15, 2.0),
            output_scales=(6.0, 20.0),
            f_lengthscales=(15.0,),
            bias_lengthscales=(1.0,),
            bias_output_scales=(15.0,),
            noise_std=(1e-4, 1e-3),
        )
        pred_for = predict_nonlinear_multi_fidelity_gp(
            state=state_for,
            x_test=x_grid,
            target_level=1,
            num_samples=128,
            rng_key=jax.random.key(22),
        )
        y_true_for = ((6.0 * x_grid[:, 0] - 2.0) ** 2) * jnp.sin(12.0 * x_grid[:, 0] - 4.0)
        rmse_for = float(jnp.sqrt(jnp.mean((pred_for.mean - y_true_for) ** 2)))
        best_sf_for = _best_single_fidelity_rmse(
            x_high_for, y_high_for_train, x_grid, y_true_for, output_scale=20.0, noise_std=1e-3
        )
        assert rmse_for < 0.5 * best_sf_for


def test_perdikaris_nargp_jit_vmap_and_grad() -> None:
    """Separate jit(fit) -> state PyTree -> single-trace jit(predict), vmap, and FD grad
    parity across all hyperparameters."""
    from substrax.testing import TraceCounter

    from opifex.uncertainty.gp import predict_exact_gp
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    with jax.enable_x64(True):
        x0 = jnp.linspace(0.0, 1.0, 15, dtype=jnp.float64).reshape(-1, 1)
        y0 = jnp.sin(2.0 * jnp.pi * x0[:, 0])
        x1 = jnp.array([[0.15], [0.45], [0.75], [0.90]], dtype=jnp.float64)
        y1 = (x1[:, 0] - 0.5) * (jnp.sin(2.0 * jnp.pi * x1[:, 0]) ** 2) + 0.1 * x1[:, 0]
        hp_vec = jnp.array([0.22, 0.55, 0.9, 1.1, 0.75, 0.65, 0.35, 0.02, 0.03], dtype=jnp.float64)

        @jax.jit
        def jitted_fit(hp: jax.Array):
            return fit_nonlinear_multi_fidelity_gp(
                x_train_per_level=(x0, x1),
                y_train_per_level=(y0, y1),
                lengthscales=(hp[0], hp[1]),
                output_scales=(hp[2], hp[3]),
                f_lengthscales=(hp[4],),
                bias_lengthscales=(hp[5],),
                bias_output_scales=(hp[6],),
                noise_std=(hp[7], hp[8]),
            )

        st_jit = jitted_fit(hp_vec)
        pred_counter = TraceCounter()
        jitted_predict = jax.jit(
            pred_counter.wrap(
                lambda st, xt, k: predict_nonlinear_multi_fidelity_gp(
                    state=st, x_test=xt, target_level=1, num_samples=24, rng_key=k
                )
            )
        )
        xt_q = jnp.array([[0.25], [0.60], [0.85]], dtype=jnp.float64)
        with pred_counter.expect(new_traces=1):
            p1 = jitted_predict(st_jit, xt_q, jax.random.key(31))
        with pred_counter.expect(new_traces=0):
            _ = jitted_predict(st_jit, xt_q + 0.02, jax.random.key(32))
        assert p1.mean.shape == (3,)

        lvl_counter = TraceCounter()
        jitted_lvl_predict = jax.jit(
            lvl_counter.wrap(lambda lvl_st, zq: predict_exact_gp(state=lvl_st, x_test=zq))
        )
        st_jit_2 = jitted_fit(hp_vec * 1.05)
        with lvl_counter.expect(new_traces=1):
            _ = jitted_lvl_predict(st_jit.level_states[1], st_jit.level_states[1].x_train)
        with lvl_counter.expect(new_traces=0):
            _ = jitted_lvl_predict(st_jit_2.level_states[1], st_jit_2.level_states[1].x_train)

        batched_means = jax.vmap(
            lambda xt_b: (
                predict_nonlinear_multi_fidelity_gp(
                    state=st_jit,
                    x_test=xt_b,
                    target_level=1,
                    num_samples=16,
                    rng_key=jax.random.key(33),
                ).mean
            )
        )(jnp.stack([xt_q, xt_q + 0.05]))
        assert batched_means.shape == (2, 3)

        def scalar_obj(hp: jax.Array) -> jax.Array:
            st = jitted_fit(hp)
            pd = predict_nonlinear_multi_fidelity_gp(
                state=st, x_test=xt_q, target_level=1, num_samples=32, rng_key=jax.random.key(44)
            )
            assert pd.variance is not None
            return jnp.sum(pd.mean * jnp.array([0.4, -0.7, 0.9])) + 0.5 * jnp.sum(pd.variance)

        ad_grad = jax.grad(scalar_obj)(hp_vec)
        u_64_cs = 0.5 * float(jnp.finfo(jnp.float64).eps)
        step_cs = 2.0**-60
        cs_grad = jnp.array(
            [
                jnp.imag(
                    _holomorphic_nargp_objective(
                        hp_vec.astype(jnp.complex128).at[i].add(1j * step_cs),
                        x0,
                        y0,
                        x1,
                        y1,
                        xt_q,
                    )
                )
                / step_cs
                for i in range(hp_vec.shape[0])
            ],
            dtype=jnp.float64,
        )
        l0_jit = np.asarray(st_jit.level_states[0].cholesky)
        l1_jit = np.asarray(st_jit.level_states[1].cholesky)
        cond_nargp_1 = max(
            float(np.linalg.cond(l0_jit @ l0_jit.T, 1)),
            float(np.linalg.cond(l1_jit @ l1_jit.T, 1)),
        )
        # LAPACK dget04: NARGP hyperparameter gradient forward error (1-norm, kappa_1, no dim factor).
        grad_ratio = float(np.linalg.norm(np.asarray(ad_grad - cs_grad), 1)) / (
            cond_nargp_1 * float(np.linalg.norm(np.asarray(cs_grad), 1)) * u_64_cs
        )
        assert grad_ratio < _LAPACK_C


def test_perdikaris_nargp_float32_dtype_and_validation() -> None:
    """Preserve float32 state/posterior dtypes under x64 and reject invalid hyperparameters."""
    import pytest

    from opifex.uncertainty.gp import rbf_kernel
    from opifex.uncertainty.multi_fidelity import (
        fit_nonlinear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    with jax.enable_x64(True):
        x0 = jnp.linspace(0.0, 1.0, 15, dtype=jnp.float32).reshape(-1, 1)
        y0 = jnp.sin(2.0 * jnp.pi * x0[:, 0]).astype(jnp.float32)
        x1 = jnp.array([[0.15], [0.45], [0.75], [0.90]], dtype=jnp.float32)
        y1 = ((x1[:, 0] - 0.5) * (jnp.sin(2.0 * jnp.pi * x1[:, 0]) ** 2) + 0.1 * x1[:, 0]).astype(
            jnp.float32
        )
        xt_q = jnp.array([[0.25], [0.60], [0.85]], dtype=jnp.float32)
        st32 = fit_nonlinear_multi_fidelity_gp(
            x_train_per_level=(x0, x1),
            y_train_per_level=(y0, y1),
            lengthscales=(0.25, 0.4),
            output_scales=(1.0, 1.0),
            noise_std=0.05,
        )
        pd32 = predict_nonlinear_multi_fidelity_gp(
            state=st32,
            x_test=xt_q,
            target_level=1,
            num_samples=16,
            rng_key=jax.random.key(55),
        )
        assert st32.level_states[0].cholesky.dtype == jnp.float32
        assert st32.level_states[1].cholesky.dtype == jnp.float32
        assert pd32.mean.dtype == jnp.float32
        assert pd32.variance is not None and pd32.variance.dtype == jnp.float32

    for bad_kwargs, pattern in (
        ({"noise_std": 0.05, "bias_lengthscales": (0.2, 0.3)}, "bias_lengthscales"),
        ({"noise_std": 0.05, "bias_output_scales": (-0.1,)}, "strictly positive"),
        ({"noise_std": (0.05,)}, "noise_std"),
        ({"noise_std": (0.05, 0.0)}, "strictly positive"),
        (
            {"noise_std": 0.05, "kernel_fns": (rbf_kernel, rbf_kernel), "f_lengthscales": (0.5,)},
            "kernel_fns",
        ),
        (
            {
                "noise_std": 0.05,
                "kernel_fns": (rbf_kernel, rbf_kernel),
                "bias_lengthscales": (0.5,),
            },
            "kernel_fns",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            fit_nonlinear_multi_fidelity_gp(
                x_train_per_level=(x0.astype(jnp.float32), x1.astype(jnp.float32)),
                y_train_per_level=(y0.astype(jnp.float32), y1.astype(jnp.float32)),
                lengthscales=(0.3, 0.3),
                output_scales=(1.0, 1.0),
                **bad_kwargs,  # type: ignore[arg-type]
            )

    for bad_level in (-1, 2, True, 1.5):
        with pytest.raises(ValueError, match="target_level"):
            predict_nonlinear_multi_fidelity_gp(
                state=st32,
                x_test=xt_q.astype(jnp.float32),
                target_level=bad_level,  # type: ignore[arg-type]
                num_samples=8,
                rng_key=jax.random.key(56),
            )
