"""Tests for ensemble mixture quantiles, Tree-Mode UQ heads, beta-NLL, and nonlinear propagation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.nnx_conformance import Case, CHECKS

from opifex.uncertainty import (
    beta_nll,
    HeteroscedasticHead,
    propagate_box_intervals,
    propagate_joint_samples,
    QuantileHead,
)
from opifex.uncertainty.aggregators import (
    compute_ensemble_predictive,
    gaussian_mixture_quantile,
)


class TestEnsemblePredictiveAndMixtureQuantiles:
    """Accuracy, IFT differentiability, and collapsed-ensemble guards."""

    def test_gaussian_mixture_quantile_cdf_inversion_and_ift_grad_parity(self) -> None:
        with jax.enable_x64(True):
            means = jnp.array([[-2.0, 0.5], [1.5, 1.2], [4.0, 3.5]], dtype=jnp.float64)
            scales = jnp.array([[0.4, 0.3], [0.7, 0.5], [0.6, 0.8]], dtype=jnp.float64)

            for q in (0.05, 0.25, 0.5, 0.75, 0.95):
                z = gaussian_mixture_quantile(means, scales, q=q)
                cdf_at_z = jnp.mean(jsp.stats.norm.cdf((z[None, :] - means) / scales), axis=0)
                np.testing.assert_allclose(np.asarray(cdf_at_z), q, rtol=0.0, atol=1e-13)

            # Verify log-space IFT custom_jvp against central finite differences in float64.
            def _scalar_q(m: jax.Array, s: jax.Array) -> jax.Array:
                return jnp.sum(gaussian_mixture_quantile(m, s, q=0.15))

            grad_m, grad_s = jax.grad(_scalar_q, argnums=(0, 1))(means, scales)
            eps = 1e-6
            for idx in np.ndindex(means.shape):
                dm = jnp.zeros_like(means).at[idx].set(eps)
                fd_m = (_scalar_q(means + dm, scales) - _scalar_q(means - dm, scales)) / (2 * eps)
                assert float(grad_m[idx]) == pytest.approx(float(fd_m), rel=1e-7, abs=1e-9)

                ds = jnp.zeros_like(scales).at[idx].set(eps)
                fd_s = (_scalar_q(means, scales + ds) - _scalar_q(means, scales - ds)) / (2 * eps)
                assert float(grad_s[idx]) == pytest.approx(float(fd_s), rel=1e-7, abs=1e-9)

    def test_compute_ensemble_predictive_law_of_total_variance_and_collapse_guard(self) -> None:
        means = jnp.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
        scales = jnp.array([[0.5, 0.3], [0.5, 0.4], [0.5, 0.5]])
        dist = compute_ensemble_predictive(means, scales, quantile_levels=(0.1, 0.5, 0.9))
        dist.validate()

        expected_epistemic = jnp.var(means, axis=0)
        expected_aleatoric = jnp.mean(scales**2, axis=0)
        assert dist.epistemic is not None
        assert dist.aleatoric is not None
        assert dist.total_uncertainty is not None
        assert jnp.allclose(dist.mean, jnp.array([2.0, 4.0]))
        assert jnp.allclose(dist.epistemic, expected_epistemic)
        assert jnp.allclose(dist.aleatoric, expected_aleatoric)
        assert jnp.allclose(dist.total_uncertainty, expected_epistemic + expected_aleatoric)
        assert bool(jnp.all(dist.quantile(0.1) < dist.quantile(0.5)))
        assert bool(jnp.all(dist.quantile(0.5) < dist.quantile(0.9)))

        # Collapsed ensemble raises eagerly and returns NaN under jit.
        collapsed = jnp.ones((3, 4))
        with pytest.raises(ValueError, match="collapsed"):
            compute_ensemble_predictive(collapsed)

        jitted_collapsed = jax.jit(compute_ensemble_predictive)(collapsed)
        assert bool(jnp.all(jnp.isnan(jitted_collapsed.variance)))


class TestTreeModeUQHeadsAndBetaNLL:
    """NNX conformance, monotonicity, positivity, and beta-NLL scaling."""

    def test_heteroscedastic_head_nnx_conformance_and_tree_mode(self) -> None:
        case = Case(
            build=lambda rngs: HeteroscedasticHead(8, 3, min_std=1e-3, initial_std=1.5, rngs=rngs),
            inputs=lambda key: (jax.random.normal(key, (4, 8)),),
            call=lambda m, x: m(x)[0] + m(x)[1],
        )
        for check_fn, applies in CHECKS.values():
            if applies(case):
                check_fn(case)

        head = HeteroscedasticHead(8, 3, min_std=1e-3, initial_std=1.5, rngs=nnx.Rngs(0))
        x = jax.random.normal(jax.random.key(1), (5, 8))
        mean, std = head(x)
        assert mean.shape == (5, 3)
        assert std.shape == (5, 3)
        assert bool(jnp.all(std >= 1e-3))

        # Tree-mode compatibility: nnx.jit + nnx.vmap + nnx.value_and_grad.
        def _loss(model: HeteroscedasticHead, inp: jax.Array, y: jax.Array) -> jax.Array:
            m, s = model(inp)
            return jnp.mean(beta_nll(y, mean=m, scale=s, beta=0.5))

        loss_val, grads = nnx.value_and_grad(_loss)(head, x, jnp.zeros((5, 3)))
        assert bool(jnp.isfinite(loss_val))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))

    def test_quantile_head_nnx_conformance_and_strict_non_crossing(self) -> None:
        case = Case(
            build=lambda rngs: QuantileHead(
                8, 4, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95), rngs=rngs
            ),
            inputs=lambda key: (jax.random.normal(key, (6, 8)),),
        )
        for check_fn, applies in CHECKS.values():
            if applies(case):
                check_fn(case)

        head = QuantileHead(
            8, 4, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95), min_gap=1e-4, rngs=nnx.Rngs(2)
        )
        x = jax.random.normal(jax.random.key(3), (16, 8)) * 5.0
        q_out = head(x)
        assert q_out.shape == (16, 4, 5)
        assert bool(jnp.all(jnp.diff(q_out, axis=-1) >= 1e-4))

    def test_beta_nll_exact_gradient_reweighting(self) -> None:
        y = jnp.array([1.0, -2.0])
        mean = jnp.array([0.0, 0.0])
        scale = jnp.array([0.5, 2.0])

        grad_nll = jax.grad(lambda m: jnp.sum(beta_nll(y, mean=m, scale=scale, beta=0.0)))(mean)
        grad_half = jax.grad(lambda m: jnp.sum(beta_nll(y, mean=m, scale=scale, beta=0.5)))(mean)
        grad_one = jax.grad(lambda m: jnp.sum(beta_nll(y, mean=m, scale=scale, beta=1.0)))(mean)

        # At beta=1, d/d(mean) beta_nll = (mean - y) (exact MSE gradient independent of scale).
        assert jnp.allclose(grad_one, mean - y, atol=1e-6)
        assert jnp.allclose(grad_half, scale * grad_nll, atol=1e-6)


class TestNonlinearPropagation:
    """Separate input-propagated and discrepancy-widened intervals."""

    def test_box_and_joint_propagation_keep_input_and_discrepancy_distinct(self) -> None:
        def _model(theta: jax.Array) -> jax.Array:
            return jnp.array([theta[0] ** 2 + theta[1], jnp.exp(0.5 * theta[0])])

        lo = jnp.array([1.0, -0.5])
        hi = jnp.array([2.0, 0.5])
        res = propagate_box_intervals(
            _model,
            lo,
            hi,
            alpha=0.1,
            num_samples=64,
            sampling="sobol_corners",
            discrepancy_half_width=jnp.array([0.2, 0.1]),
        )
        res.input_interval.validate()
        assert res.discrepancy_adjusted_interval is not None
        res.discrepancy_adjusted_interval.validate()

        # Monotone box vertices capture exact extrema [1^2 - 0.5, 2^2 + 0.5] = [0.5, 4.5].
        assert float(res.input_interval.lower[0]) == pytest.approx(0.5, abs=1e-6)
        assert float(res.input_interval.upper[0]) == pytest.approx(4.5, abs=1e-6)
        assert res.input_interval.metadata_dict()["includes_discrepancy"] is False
        assert res.discrepancy_adjusted_interval.metadata_dict()["includes_discrepancy"] is True
        assert jnp.allclose(
            res.discrepancy_adjusted_interval.upper - res.input_interval.upper,
            jnp.array([0.2, 0.1]),
        )

        # Joint sample propagation under jax.jit.
        draws = jax.random.normal(jax.random.key(0), (200, 2)) * 0.2 + jnp.array([1.5, 0.0])
        j_res = jax.jit(
            lambda d: propagate_joint_samples(_model, d, alpha=0.1, discrepancy_half_width=0.05)
        )(draws)
        assert bool(jnp.all(j_res.input_interval.lower < j_res.input_interval.upper))
        assert j_res.discrepancy_adjusted_interval is not None
        assert bool(jnp.all(j_res.discrepancy_adjusted_interval.lower < j_res.input_interval.lower))

    def test_heads_and_propagation_sampling_modes_and_validation(self) -> None:
        # Heads edge cases and validation branches.
        rngs = nnx.Rngs(0)
        large_std_head = HeteroscedasticHead(4, 2, min_std=1e-3, initial_std=25.0, rngs=rngs)
        _, std_big = large_std_head(jnp.zeros((2, 4)))
        assert float(jnp.min(std_big)) > 20.0

        single_q = QuantileHead(4, 2, quantiles=(0.5,), rngs=rngs)
        assert single_q(jnp.ones((3, 4))).shape == (3, 2, 1)

        with pytest.raises(ValueError, match="in_features"):
            HeteroscedasticHead(0, 2, rngs=rngs)
        with pytest.raises(ValueError, match="min_std"):
            HeteroscedasticHead(4, 2, min_std=0.0, rngs=rngs)
        with pytest.raises(ValueError, match="initial_std"):
            HeteroscedasticHead(4, 2, min_std=1.0, initial_std=0.5, rngs=rngs)
        with pytest.raises(ValueError, match="in_features"):
            QuantileHead(0, 1, rngs=rngs)
        with pytest.raises(ValueError, match="quantiles"):
            QuantileHead(4, 1, quantiles=(), rngs=rngs)
        with pytest.raises(ValueError, match="strictly increasing"):
            QuantileHead(4, 1, quantiles=(0.5, 0.5), rngs=rngs)
        with pytest.raises(ValueError, match="min_gap"):
            QuantileHead(4, 1, min_gap=-0.1, rngs=rngs)

        # Propagation sampling modes and validation branches.
        def _lin(theta: jax.Array) -> jax.Array:
            return jnp.sum(theta)

        lo = jnp.array([0.0, 1.0])
        hi = jnp.array([1.0, 2.0])
        key = jax.random.key(42)
        for mode in ("sobol", "halton", "halton_corners", "lhs", "uniform"):
            out = propagate_box_intervals(_lin, lo, hi, num_samples=16, sampling=mode, rng_key=key)
            assert out.discrepancy_adjusted_interval is None
            assert float(out.input_interval.lower) <= float(out.input_interval.upper)

        with pytest.raises(TypeError, match="bool"):
            propagate_box_intervals(_lin, lo, hi, alpha=True)
        with pytest.raises(ValueError, match="alpha"):
            propagate_box_intervals(_lin, lo, hi, alpha=1.0)
        with pytest.raises(ValueError, match="num_samples"):
            propagate_box_intervals(_lin, lo, hi, num_samples=0)
        with pytest.raises(ValueError, match="matching"):
            propagate_box_intervals(_lin, lo, jnp.array([1.0]))
        with pytest.raises(ValueError, match="lower bounds"):
            propagate_box_intervals(_lin, hi, lo)
        with pytest.raises(ValueError, match="rng_key"):
            propagate_box_intervals(_lin, lo, hi, sampling="lhs")
        with pytest.raises(ValueError, match="rng_key"):
            propagate_box_intervals(_lin, lo, hi, sampling="uniform")
        with pytest.raises(ValueError, match="sampling"):
            propagate_box_intervals(_lin, lo, hi, sampling="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="include_corners"):
            propagate_box_intervals(
                _lin, jnp.zeros(13), jnp.ones(13), num_samples=4, sampling="sobol_corners"
            )
        with pytest.raises(ValueError, match="non-negative"):
            propagate_box_intervals(_lin, lo, hi, num_samples=8, discrepancy_half_width=-0.1)
        with pytest.raises(ValueError, match="2-D"):
            propagate_joint_samples(_lin, jnp.ones((1, 2)))

    def test_heads_forward_precision_and_param_dtype(self) -> None:
        with jax.enable_x64(True):
            het64 = HeteroscedasticHead(
                4,
                2,
                param_dtype=jnp.float64,
                precision=jax.lax.Precision.HIGHEST,
                rngs=nnx.Rngs(11),
            )
            assert het64.mean_proj.precision == jax.lax.Precision.HIGHEST
            assert het64.scale_proj.precision == jax.lax.Precision.HIGHEST
            assert het64.mean_proj.kernel[...].dtype == jnp.float64
            m64, s64 = het64(jnp.ones((2, 4), dtype=jnp.float64))
            assert m64.dtype == jnp.float64 and s64.dtype == jnp.float64

            q64 = QuantileHead(
                4,
                2,
                quantiles=(0.1, 0.9),
                param_dtype=jnp.float64,
                precision=jax.lax.Precision.HIGHEST,
                rngs=nnx.Rngs(12),
            )
            assert q64.proj.precision == jax.lax.Precision.HIGHEST
            assert q64.proj.kernel[...].dtype == jnp.float64
            assert q64(jnp.ones((2, 4), dtype=jnp.float64)).dtype == jnp.float64
