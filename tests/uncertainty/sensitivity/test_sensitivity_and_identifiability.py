"""Tests for Sobol QMC, 64-prime Halton, Janon-2014 Sobol, Campolongo Morris, and identifiability."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opifex.uncertainty.scientific.sampling import (
    _HALTON_PRIMES,
    halton_sequence,
    latin_hypercube_sample,
    random_sample,
    sobol_sequence,
)
from opifex.uncertainty.sensitivity import (
    collinearity_index_for_subset,
    IdentifiabilityResult,
    jacobian_identifiability,
    morris_screening,
    sobol_indices,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


class TestSamplingUpgrades:
    """Overflow-free 64-prime Halton, Joe-Kuo Sobol QMC, and float64 dtype preservation."""

    def test_halton_64_primes_valid_and_overflow_free_in_float32_and_float64(self) -> None:
        assert len(_HALTON_PRIMES) == 64
        assert all(_is_prime(p) for p in _HALTON_PRIMES)
        assert list(_HALTON_PRIMES) == sorted(set(_HALTON_PRIMES))
        # Confirm contiguous first 64 primes.
        primes_ref = [n for n in range(2, 312) if _is_prime(n)]
        assert list(_HALTON_PRIMES) == primes_ref

        pts32 = halton_sequence(num_samples=128, lower=jnp.zeros(64), upper=jnp.ones(64), skip=10)
        assert pts32.shape == (128, 64)
        assert pts32.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(pts32)))
        assert bool(jnp.all((pts32 >= 0.0) & (pts32 < 1.0)))

        with jax.enable_x64(True):
            lo64 = jnp.zeros(64, dtype=jnp.float64)
            hi64 = jnp.ones(64, dtype=jnp.float64)
            pts64 = halton_sequence(num_samples=64, lower=lo64, upper=hi64, skip=1)
            assert pts64.dtype == jnp.float64
            assert bool(jnp.all(jnp.isfinite(pts64)))
            # Exact van der Corput check at index 1: 1/p_i for every prime p_i.
            np.testing.assert_allclose(
                np.asarray(pts64[0]), 1.0 / np.asarray(_HALTON_PRIMES, dtype=np.float64), rtol=1e-14
            )
            lhs64 = latin_hypercube_sample(
                num_samples=16, lower=lo64[:4], upper=hi64[:4], rng_key=jax.random.key(0)
            )
            rnd64 = random_sample(
                num_samples=16, lower=lo64[:4], upper=hi64[:4], rng_key=jax.random.key(1)
            )
            assert lhs64.dtype == jnp.float64
            assert rnd64.dtype == jnp.float64

    def test_sobol_sequence_digital_shift_jit_and_high_dim(self) -> None:
        with jax.enable_x64(True):
            lo = jnp.zeros(100, dtype=jnp.float64)
            hi = jnp.full(100, 2.0, dtype=jnp.float64)

            @jax.jit
            def _draw(key: jax.Array) -> jax.Array:
                return sobol_sequence(num_samples=256, lower=lo, upper=hi, rng_key=key)

            pts_a = _draw(jax.random.key(0))
            pts_b = _draw(jax.random.key(1))
            assert pts_a.shape == (256, 100)
            assert pts_a.dtype == jnp.float64
            assert bool(jnp.all((pts_a >= 0.0) & (pts_a < 2.0)))
            assert not bool(jnp.allclose(pts_a, pts_b))
            # Exact 1D dyadic balance: mean of 2^m points is close to 1.0 on [0, 2].
            assert float(jnp.max(jnp.abs(jnp.mean(pts_a, axis=0) - 1.0))) < 0.02


class TestSensitivityUpgrades:
    """Janon-2014 shift-invariance, Ishigami accuracy, Campolongo Morris, vector outputs."""

    def test_sobol_janon_shift_invariance_and_ishigami_accuracy(self) -> None:
        # Large constant offset C=1e6 tests cancellation immunity even in float32.
        def _shifted_linear(x: jax.Array) -> jax.Array:
            return 1.0e6 + x[..., 0] + 2.0 * x[..., 1]

        res = sobol_indices(
            _shifted_linear,
            num_samples=1024,
            lower=jnp.zeros(2),
            upper=jnp.ones(2),
            rng_key=jax.random.key(42),
            sampling="sobol",
        )
        np.testing.assert_allclose(np.asarray(res.first_order), [0.2, 0.8], atol=0.02)
        np.testing.assert_allclose(np.asarray(res.total_order), [0.2, 0.8], atol=0.02)

        # Classic Ishigami function in float64 with vector output (2 outputs simultaneously).
        with jax.enable_x64(True):
            a_coef, b_coef = 7.0, 0.1

            def _ishigami_vec(x: jax.Array) -> jax.Array:
                y0 = (
                    jnp.sin(x[..., 0])
                    + a_coef * jnp.sin(x[..., 1]) ** 2
                    + b_coef * (x[..., 2] ** 4) * jnp.sin(x[..., 0])
                )
                y1 = x[..., 0] + 3.0 * x[..., 2]
                return jnp.stack([y0, y1], axis=-1)

            res_v = sobol_indices(
                _ishigami_vec,
                num_samples=2048,
                lower=jnp.full(3, -jnp.pi, dtype=jnp.float64),
                upper=jnp.full(3, jnp.pi, dtype=jnp.float64),
                rng_key=jax.random.key(7),
                sampling="sobol",
            )
            assert res_v.first_order.shape == (3, 2)
            assert res_v.total_order.shape == (3, 2)
            assert res_v.first_order.dtype == jnp.float64
            # Closed-form Ishigami indices: S ≈ [0.3139, 0.4424, 0.0], T ≈ [0.5576, 0.4424, 0.2437].
            np.testing.assert_allclose(
                np.asarray(res_v.first_order[:, 0]), [0.3139, 0.4424, 0.0], atol=0.03
            )
            np.testing.assert_allclose(
                np.asarray(res_v.total_order[:, 0]), [0.5576, 0.4424, 0.2437], atol=0.03
            )
            # Linear output y1 = x0 + 3 x2 -> S = [0.1, 0.0, 0.9].
            np.testing.assert_allclose(
                np.asarray(res_v.first_order[:, 1]), [0.1, 0.0, 0.9], atol=0.02
            )

    def test_morris_float64_vector_output_and_campolongo_selection(self) -> None:
        with jax.enable_x64(True):

            def _vec_model(x: jax.Array) -> jax.Array:
                return jnp.stack(
                    [10.0 * x[..., 0] + x[..., 1], 5.0 * x[..., 2] - x[..., 0]], axis=-1
                )

            res = jax.jit(
                lambda k: morris_screening(
                    _vec_model,
                    num_trajectories=8,
                    num_levels=6,
                    lower=jnp.zeros(3, dtype=jnp.float64),
                    upper=jnp.ones(3, dtype=jnp.float64),
                    rng_key=k,
                    num_candidate_trajectories=32,
                )
            )(jax.random.key(3))
            assert res.mu_star.shape == (3, 2)
            assert res.mu_star.dtype == jnp.float64
            np.testing.assert_allclose(np.asarray(res.mu_star[:, 0]), [10.0, 1.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(np.asarray(res.mu_star[:, 1]), [1.0, 0.0, 5.0], atol=1e-12)


class TestJacobianIdentifiability:
    """Brun et al. (2001) scaled Jacobian SVD and collinearity index contracts."""

    def test_identifiable_vs_collinear_parameters_and_chunked_parity(self) -> None:
        with jax.enable_x64(True):
            t_grid = jnp.linspace(0.1, 5.0, 25, dtype=jnp.float64)

            # Structural collinearity: y(t) = (p0 * p1) * exp(-p2 * t) -> p0 and p1 are strictly
            # collinear (gamma_{0,1} = +inf), while (p0, p2) is well-identified.
            def _collinear_model(theta: jax.Array) -> jax.Array:
                return (theta[0] * theta[1]) * jnp.exp(-theta[2] * t_grid)

            params = jnp.array([2.0, 3.0, 0.5], dtype=jnp.float64)
            res_full = jacobian_identifiability(_collinear_model, params)
            res_chunk = jacobian_identifiability(_collinear_model, params, batch_size=1)
            assert isinstance(res_full, IdentifiabilityResult)
            np.testing.assert_allclose(
                np.asarray(res_full.sensitivity_matrix),
                np.asarray(res_chunk.sensitivity_matrix),
                rtol=0.0,
                atol=1e-14,
            )
            # Full 3-parameter set is collinear -> collinearity_index is huge (> 1e14 or inf).
            assert float(res_full.collinearity_index) > 1e12
            # Subset (0, 2) is cleanly identifiable (low collinearity index).
            gamma_02 = float(
                collinearity_index_for_subset(res_full.normalized_sensitivity, jnp.array([0, 2]))
            )
            gamma_01 = float(
                collinearity_index_for_subset(res_full.normalized_sensitivity, jnp.array([0, 1]))
            )
            assert 1.0 <= gamma_02 < 5.0
            assert gamma_01 > 1e12

            # Dead parameter gets identifiable_mask == False under norm_threshold.
            def _with_dead(theta: jax.Array) -> jax.Array:
                return theta[0] * t_grid + 0.0 * theta[1]

            res_dead = jax.jit(
                lambda p: jacobian_identifiability(_with_dead, p, norm_threshold=1e-3)
            )(jnp.array([1.5, 2.0], dtype=jnp.float64))
            assert list(np.asarray(res_dead.identifiable_mask)) == [True, False]

    def test_identifiability_scaling_underdetermined_and_validation(self) -> None:
        with jax.enable_x64(True):
            params = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)

            def _underdetermined(theta: jax.Array) -> jax.Array:
                return jnp.array([theta[0] + theta[1], theta[2]])

            res_u = jacobian_identifiability(
                _underdetermined,
                params,
                param_scales=jnp.array([1.0, 1.0, 1.0]),
                output_scales=jnp.array([0.5, 0.5]),
            )
            assert np.isinf(float(res_u.collinearity_index))
            assert np.isinf(float(res_u.condition_number))
            assert np.isinf(
                float(
                    collinearity_index_for_subset(
                        res_u.normalized_sensitivity, jnp.array([0, 1, 2], dtype=jnp.int32)
                    )
                )
            )

            with pytest.raises(ValueError, match="norm_threshold"):
                jacobian_identifiability(_underdetermined, params, norm_threshold=-1.0)
            with pytest.raises(ValueError, match="1-D"):
                jacobian_identifiability(_underdetermined, jnp.ones((2, 2)))
            with pytest.raises(ValueError, match="param_scales"):
                jacobian_identifiability(
                    _underdetermined, params, param_scales=jnp.array([1.0, 2.0])
                )
            with pytest.raises(ValueError, match="output_scales"):
                jacobian_identifiability(
                    _underdetermined, params, output_scales=jnp.array([1.0, 2.0, 3.0])
                )
            with pytest.raises(ValueError, match="strictly positive"):
                jacobian_identifiability(
                    _underdetermined, params, output_scales=jnp.array([1.0, 0.0])
                )
            with pytest.raises(ValueError, match="at least one"):
                jacobian_identifiability(lambda _p: jnp.empty((0,)), params)
            with pytest.raises(ValueError, match="2-D"):
                collinearity_index_for_subset(jnp.ones((3,)), jnp.array([0], dtype=jnp.int32))
            with pytest.raises(ValueError, match="non-empty"):
                collinearity_index_for_subset(
                    res_u.normalized_sensitivity, jnp.empty((0,), dtype=jnp.int32)
                )
