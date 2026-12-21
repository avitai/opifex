"""Correctness tests for the real spherical harmonic transform (SHT).

These guards pin the JAX real-SHT (``opifex.neural.operators.fno._sht_quadrature``)
against the analytic orthonormalized real spherical harmonics ``Y_l^m`` (with the
Condon-Shortley phase) evaluated through SciPy.

References
----------
- Bonev et al. 2023, "Spherical Fourier Neural Operators: Learning Stable Dynamics
  on the Sphere" (arXiv:2306.03838).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import roots_legendre

from opifex.neural.operators.fno._sht_quadrature import RealSphericalHarmonicTransform


def _real_part_sh(degree: int, order: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Evaluate the real part of the complex spherical harmonic ``Y_l^m`` on a grid.

    Uses the orthonormal convention
    ``Re(Y_l^m) = clm * P_l^m(cos theta) * cos(m phi)`` with
    ``clm = sqrt((2l + 1)/(4 pi) (l - m)!/(l + m)!)``; the Condon-Shortley phase is
    carried by the associated Legendre evaluation. This is the field whose forward SHT
    concentrates on the ``(l, m)`` coefficient (with magnitude ``1`` for ``m == 0``
    and ``1/2`` for ``m > 0``, since the real FFT stores only non-negative orders).

    Args:
        degree: Spherical harmonic degree ``l``.
        order: Non-negative azimuthal order ``m``.
        theta: Colatitude grid of shape ``(nlat,)`` in radians.
        phi: Longitude grid of shape ``(nlon,)`` in radians.

    Returns:
        Array of shape ``(nlat, nlon)`` with the real spherical harmonic values.
    """
    from scipy.special import lpmv

    cos_theta = np.cos(theta)
    # clm: orthonormal spherical harmonic normalization.
    clm = math.sqrt((2 * degree + 1) / (4 * math.pi)) * math.sqrt(
        math.factorial(degree - order) / math.factorial(degree + order)
    )
    # scipy lpmv already carries the Condon-Shortley phase (-1)^m.
    legendre = clm * lpmv(order, degree, cos_theta)  # (nlat,)
    azimuth = np.cos(order * phi)  # (nlon,)
    return legendre[:, None] * azimuth[None, :]  # (nlat, nlon)


@pytest.fixture
def gauss_grid() -> tuple[int, int, np.ndarray, np.ndarray]:
    """Provide a small Gauss-Legendre latitude / equiangular longitude grid."""
    nlat, nlon = 16, 32
    cost, _ = roots_legendre(nlat)
    # Colatitudes arccos(cost) in ascending order, as in RealSphericalHarmonicTransform.
    theta = np.flip(np.arccos(cost))
    phi = np.linspace(0.0, 2.0 * math.pi, nlon, endpoint=False)
    return nlat, nlon, theta, phi


class TestRealSphericalHarmonicTransform:
    """Pin the real SHT forward/inverse against analytic spherical harmonics."""

    def test_round_trip_band_limited_field(self, gauss_grid):
        """``inverse(forward(f)) approx f`` for a band-limited field on the sphere."""
        nlat, nlon, theta, phi = gauss_grid
        basis = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8)

        # Build a band-limited field from a few low-degree real harmonics.
        field = (
            0.7 * _real_part_sh(0, 0, theta, phi)
            + 1.3 * _real_part_sh(2, 1, theta, phi)
            - 0.5 * _real_part_sh(3, 2, theta, phi)
        )
        field_jax = jnp.asarray(field)

        coeffs = basis.forward(field_jax)
        reconstructed = basis.inverse(coeffs)

        max_abs_error = float(jnp.max(jnp.abs(reconstructed - field_jax)))
        assert max_abs_error < 1e-4, f"round-trip error too large: {max_abs_error}"

    def test_forward_of_single_harmonic_is_single_coefficient(self, gauss_grid):
        """``forward(Re Y_l^m)`` yields a single nonzero coefficient at ``(l, m)``.

        For the real-FFT SHT a ``cos(m phi)`` harmonic (``m > 0``) deposits half its
        energy at the stored ``+m`` order, so the complex coefficient magnitude is
        ``1/2`` (and ``1`` for ``m == 0``).
        """
        nlat, nlon, theta, phi = gauss_grid
        basis = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8)
        target_l, target_m = 3, 2

        field = jnp.asarray(_real_part_sh(target_l, target_m, theta, phi))
        coeffs = basis.forward(field)

        magnitudes = np.asarray(jnp.abs(coeffs))
        peak = magnitudes[target_l, target_m]
        assert peak == pytest.approx(0.5, abs=1e-3)

        masked = magnitudes.copy()
        masked[target_l, target_m] = 0.0
        assert float(masked.max()) < 1e-3

    def test_forward_of_zonal_harmonic_is_unit_coefficient(self, gauss_grid):
        """``forward(Y_l^0)`` yields a unit coefficient at ``(l, 0)``."""
        nlat, nlon, theta, phi = gauss_grid
        basis = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8)
        target_l = 4

        field = jnp.asarray(_real_part_sh(target_l, 0, theta, phi))
        coeffs = basis.forward(field)

        magnitudes = np.asarray(jnp.abs(coeffs))
        assert magnitudes[target_l, 0] == pytest.approx(1.0, abs=1e-3)
        masked = magnitudes.copy()
        masked[target_l, 0] = 0.0
        assert float(masked.max()) < 1e-3

    def test_synthesis_of_unit_coefficient_reproduces_harmonic(self, gauss_grid):
        """Synthesizing a unit coefficient at ``(l, m)`` reproduces ``2 Re(Y_l^m)``.

        The inverse of the forward analysis above: a unit complex coefficient at
        ``(l, m > 0)`` synthesizes ``2 * Re(Y_l^m)`` (the factor-two inverse of the
        ``1/2`` analysis coefficient for non-negative-only stored orders).
        """
        nlat, nlon, theta, phi = gauss_grid
        basis = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8)
        target_l, target_m = 4, 1

        coeffs = jnp.zeros((basis.lmax, basis.mmax), dtype=jnp.complex64)
        coeffs = coeffs.at[target_l, target_m].set(1.0 + 0.0j)
        reconstructed = basis.inverse(coeffs)

        expected = 2.0 * _real_part_sh(target_l, target_m, theta, phi)
        max_abs_error = float(jnp.max(jnp.abs(reconstructed - jnp.asarray(expected))))
        assert max_abs_error < 1e-4, f"synthesis error too large: {max_abs_error}"

    def test_forward_is_jit_grad_vmap_compatible(self, gauss_grid):
        """The forward/inverse transforms compose with jit, grad and vmap."""
        nlat, nlon, theta, phi = gauss_grid
        basis = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8)

        def energy(field: jax.Array) -> jax.Array:
            return jnp.sum(jnp.abs(basis.forward(field)) ** 2)

        field = jnp.asarray(_real_part_sh(2, 1, theta, phi))

        jit_value = jax.jit(energy)(field)
        assert jnp.isfinite(jit_value)

        grad_value = jax.grad(energy)(field)
        assert grad_value.shape == field.shape
        assert jnp.all(jnp.isfinite(grad_value))

        batch = jnp.stack([field, 2.0 * field, -field], axis=0)
        round_trip = jax.vmap(lambda f: basis.inverse(basis.forward(f)))(batch)
        assert round_trip.shape == batch.shape
        assert jnp.all(jnp.isfinite(round_trip))

    @pytest.mark.parametrize(
        ("grid", "nlat", "nlon", "lmax"),
        [
            ("legendre-gauss", 16, 32, 8),
            ("equiangular", 16, 32, 8),
            ("clenshaw-curtis", 17, 32, 8),
            ("equiangular-poles", 17, 32, 8),
            ("driscoll-healy", 16, 32, 8),
        ],
    )
    def test_multigrid_exact_round_trip_in_float64(
        self, grid: str, nlat: int, nlon: int, lmax: int
    ) -> None:
        """Exact quadrature grids achieve machine-precision float64 SHT round-trips."""
        from substrax.testing.accuracy import assert_forward_error

        from opifex.neural.operators.fno.spherical import quadrature_nodes_and_weights

        cost, weights = quadrature_nodes_and_weights(nlat, grid)
        theta = np.arccos(cost)
        phi = np.linspace(0.0, 2.0 * math.pi, nlon, endpoint=False)
        basis = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=lmax, grid=grid)

        with jax.enable_x64(True):
            # Quadrature weight sum condition number: sum(|w|) / |sum(w)|.
            weight_kappa = max(float(np.sum(np.abs(weights)) / abs(float(np.sum(weights)))), 1.0)
            assert_forward_error(
                jnp.asarray(np.sum(weights), dtype=jnp.float64),
                jnp.asarray(2.0, dtype=jnp.float64),
                condition=weight_kappa,
                what=f"{grid} quadrature weight sum",
            )
            field = jnp.asarray(
                0.7 * _real_part_sh(0, 0, theta, phi)
                + 1.3 * _real_part_sh(2, 1, theta, phi)
                - 0.5 * _real_part_sh(3, 2, theta, phi),
                dtype=jnp.float64,
            )
            reconstructed = basis.inverse(basis.forward(field))
            # Problem condition number for SHT synthesis-analysis: ||P||_2 * ||W||_2 * sqrt(nlon).
            p_norm = float(np.linalg.norm(basis._legendre.reshape(-1, nlat), ord=2))
            w_norm = float(np.linalg.norm(basis._forward_weights.reshape(-1, nlat), ord=2))
            sht_kappa = max(p_norm * w_norm * (2.0 * math.pi), 1.0)
            assert_forward_error(
                reconstructed,
                field,
                condition=sht_kappa,
                what=f"{grid} float64 SHT round-trip",
            )

    def test_rejects_non_exact_lmax_and_unsupported_grid(self) -> None:
        """Transform refuses ``lmax`` above the grid's exact degree limit and unsupported grids."""
        with pytest.raises(ValueError, match="exact quadrature degree limit"):
            RealSphericalHarmonicTransform(nlat=16, nlon=32, lmax=9, grid="equiangular")
        with pytest.raises(ValueError, match="exact quadrature degree limit"):
            RealSphericalHarmonicTransform(nlat=16, nlon=32, lmax=9, grid="clenshaw-curtis")
        with pytest.raises(ValueError, match="exact quadrature degree limit"):
            RealSphericalHarmonicTransform(nlat=16, nlon=32, lmax=9, grid="driscoll-healy")
        with pytest.raises(ValueError, match="exact quadrature degree limit"):
            RealSphericalHarmonicTransform(nlat=16, nlon=32, lmax=17, grid="legendre-gauss")
        with pytest.raises(ValueError, match="Unsupported SHT grid"):
            RealSphericalHarmonicTransform(nlat=15, nlon=16, lmax=4, grid="healpix")

    def test_nyquist_clamp_rectangular_truncation_and_bfloat16(self) -> None:
        """Basis clamps mmax to nlon//2 + 1, preserves mmax < lmax, and handles bfloat16."""
        # Small nlon: mmax clamped to nlon // 2 + 1 = 4 without shape mismatch.
        small_lon = RealSphericalHarmonicTransform(nlat=16, nlon=6, lmax=8)
        assert small_lon.lmax == 8
        assert small_lon.mmax == 4
        x_small = jax.random.normal(jax.random.key(0), (16, 6))
        c_small = small_lon.forward(x_small)
        assert c_small.shape == (8, 4)
        assert small_lon.inverse(c_small).shape == (16, 6)

        # Rectangular truncation preserves mmax < lmax.
        rect = RealSphericalHarmonicTransform(nlat=16, nlon=32, lmax=8, mmax=4)
        assert rect.lmax == 8
        assert rect.mmax == 4

        # bfloat16 input promotes cleanly around FFT and casts back when out_dtype is set.
        x_bf16 = jax.random.normal(jax.random.key(1), (16, 32), dtype=jnp.bfloat16)
        c_bf16 = rect.forward(x_bf16)
        assert c_bf16.dtype == jnp.complex64
        rec_bf16 = rect.inverse(c_bf16, out_dtype=jnp.bfloat16)
        assert rec_bf16.dtype == jnp.bfloat16
        assert bool(jnp.all(jnp.isfinite(rec_bf16)))

    def test_sfno_uses_nnx_list_equiangular_grid_and_nyquist_power_spectrum(self) -> None:
        """SFNO uses nnx.List, handles bfloat16/equiangular, and does not double-count Nyquist."""
        from flax import nnx

        from opifex.neural.operators.fno.spherical import SphericalFourierNeuralOperator

        sfno = SphericalFourierNeuralOperator(
            in_channels=2,
            out_channels=2,
            hidden_channels=8,
            lmax=4,
            num_layers=2,
            grid="equiangular",
            rngs=nnx.Rngs(0),
        )
        assert isinstance(sfno.convs, nnx.List)
        assert isinstance(sfno.skips, nnx.List)
        assert len(sfno.convs) == 2
        assert len(sfno.skips) == 2

        x = jax.random.normal(jax.random.key(0), (1, 2, 16, 32))
        y = nnx.jit(lambda m, inp: m(inp))(sfno, x)
        assert y.shape == x.shape
        assert bool(jnp.all(jnp.isfinite(y)))

        grads = nnx.grad(lambda m, inp: jnp.mean(m(inp) ** 2))(sfno, x)
        assert any(bool(jnp.linalg.norm(g) > 0) for g in jax.tree.leaves(grads))

        # Verify Nyquist mode m = nlon // 2 is weighted by 1.0 (not 2.0) on even nlon.
        sfno_nyq = SphericalFourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=1,
            lmax=4,
            mmax=4,
            num_layers=1,
            grid="legendre-gauss",
            rngs=nnx.Rngs(0),
        )
        # Even nlon=6 -> Nyquist order is m = 3 < mmax = 4.
        x_nyq = jax.random.normal(jax.random.key(5), (1, 1, 8, 6))
        modes = sfno_nyq.get_spherical_modes(x_nyq)
        sq = jnp.abs(modes) ** 2
        expected_spec = sq[..., 0] + 2.0 * (sq[..., 1] + sq[..., 2]) + sq[..., 3]
        actual_spec = sfno_nyq.compute_power_spectrum(x_nyq)
        assert bool(jnp.allclose(actual_spec, expected_spec, rtol=1e-6, atol=1e-6))

    def test_sht_is_hashable_for_static_jit_preserves_astuple_and_strict_dtype(self) -> None:
        """Transform hashes by (nlat, nlon, lmax, mmax, grid) without breaking astuple."""
        import dataclasses

        from flax import nnx
        from substrax.testing import TraceCounter

        from opifex.neural.operators import (
            quadrature_nodes_and_weights as op_quadrature,
            RealSphericalHarmonicTransform as OpSHT,
            SphericalHarmonicConvolution,
        )

        assert OpSHT is RealSphericalHarmonicTransform
        assert callable(op_quadrature)

        lg_a = RealSphericalHarmonicTransform(
            nlat=16, nlon=32, lmax=8, mmax=8, grid="legendre-gauss"
        )
        lg_b = RealSphericalHarmonicTransform(
            nlat=16, nlon=32, lmax=8, mmax=8, grid="legendre-gauss"
        )
        eq = RealSphericalHarmonicTransform(nlat=16, nlon=32, lmax=8, mmax=8, grid="equiangular")

        assert lg_a == lg_b
        assert hash(lg_a) == hash(lg_b)
        assert lg_a != eq
        assert lg_a.grid == "legendre-gauss"
        assert eq.grid == "equiangular"
        assert np.array_equal(lg_a.forward_weights, lg_a._forward_weights)
        assert np.array_equal(lg_a.legendre, lg_a._legendre)
        assert not lg_a.forward_weights.flags.writeable
        assert not lg_a.legendre.flags.writeable
        assert [f.name for f in dataclasses.fields(lg_a)][:5] == [
            "nlat",
            "nlon",
            "lmax",
            "mmax",
            "grid",
        ]

        counter = TraceCounter()
        jitted_fwd = jax.jit(
            counter.wrap(lambda field, basis: basis.forward(field)), static_argnums=(1,)
        )
        x = jax.random.normal(jax.random.key(7), (16, 32), dtype=jnp.float32)

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            with counter.expect(new_traces=1):
                c_lg_a = jitted_fwd(x, lg_a)
            with counter.expect(new_traces=0):
                c_lg_b = jitted_fwd(x, lg_b)
            with counter.expect(new_traces=1):
                c_eq = jitted_fwd(x, eq)
            assert bool(jnp.array_equal(c_lg_a, c_lg_b))
            assert not bool(jnp.allclose(c_lg_a, c_eq))

            conv32 = SphericalHarmonicConvolution(2, 2, lmax=8, mmax=8, rngs=nnx.Rngs(0))
            modes32 = jnp.broadcast_to(c_lg_a[None, None, :, :], (1, 2, 8, 8))
            out32 = conv32(modes32)
            assert out32.shape == (1, 2, 8, 8)
            assert out32.dtype == jnp.complex64
            assert bool(jnp.all(jnp.isfinite(out32)))

            # Cross-precision conv: float32/float64 params with complex128/complex64 modes.
            x64 = x.astype(jnp.float64)
            c64 = lg_a.forward(x64)
            assert c64.dtype == jnp.complex128
            modes64 = jnp.broadcast_to(c64[None, None, :, :], (1, 2, 8, 8))
            out64 = conv32(modes64)
            assert out64.dtype == jnp.complex128
            assert bool(jnp.all(jnp.isfinite(out64)))
