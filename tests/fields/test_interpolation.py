"""Tests for reciprocal 2D bilinear grid gather and adjoint splat."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from opifex.fields import (
    bilinear_gather,
    bilinear_gather_stencil,
    bilinear_splat,
    bilinear_splat_stencil,
    bilinear_stencil,
    BilinearStencil,
    scale_bilinear_stencil,
)
from opifex.physics import sbp4_norm_weights


class TestBilinearInterpolationAndAdjoint:
    """Verify exact bilinear gather/splat reciprocity, clamping, and AD compatibility."""

    def test_exact_adjoint_reciprocity_and_linear_transpose_in_float64(self) -> None:
        """``<gather(u), v> == <u, splat(v)>`` and ``splat == jax.linear_transpose(gather)``."""
        rng = np.random.default_rng(11)
        nx, nz = 17, 13
        n_pts = 25

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            u = jnp.asarray(rng.standard_normal((nx, nz)), dtype=jnp.float64)
            v = jnp.asarray(rng.standard_normal((n_pts,)), dtype=jnp.float64)
            # Include interior, exact node, upper boundary, and out-of-bounds points.
            gx = jnp.asarray(rng.uniform(-1.5, nx + 0.5, size=n_pts), dtype=jnp.float64)
            gz = jnp.asarray(rng.uniform(-1.5, nz + 0.5, size=n_pts), dtype=jnp.float64)

            stencil = bilinear_stencil(nx, nz, gx, gz, dtype=jnp.float64)
            assert isinstance(stencil, BilinearStencil)
            # Partition of unity: w00 + w10 + w01 + w11 == 1 everywhere.
            w_sum = stencil.w00 + stencil.w10 + stencil.w01 + stencil.w11
            assert_forward_error(
                w_sum,
                jnp.ones_like(w_sum),
                condition=2.0,
                what="bilinear weight partition of unity",
            )

            gathered = bilinear_gather(u, gx, gz)
            splatted = bilinear_splat((nx, nz), gx, gz, v, dtype=jnp.float64)
            assert gathered.dtype == jnp.float64
            assert splatted.dtype == jnp.float64

            lhs = jnp.sum(gathered * v)
            rhs = jnp.sum(u * splatted)
            cond = max(
                float(jnp.linalg.norm(u) * jnp.linalg.norm(v)) / max(abs(float(lhs)), 1e-12),
                1.0,
            )
            assert_forward_error(lhs, rhs, condition=cond, what="bilinear gather/splat dot test")

            # Compare directly against jax.linear_transpose of bilinear_gather_stencil.
            (transposed_v,) = jax.linear_transpose(
                lambda grid: bilinear_gather_stencil(grid, stencil),
                jax.ShapeDtypeStruct((nx, nz), jnp.float64),
            )(v)
            assert_forward_error(
                splatted, transposed_v, condition=4.0, what="splat vs jax.linear_transpose(gather)"
            )

    def test_exact_reproduction_of_bilinear_polynomial_and_boundary_clamping(self) -> None:
        """Gather reproduces affine/bilinear fields exactly and clamps out-of-bounds queries."""
        nx, nz = 8, 6
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            ix = jnp.arange(nx, dtype=jnp.float64)[:, None]
            iz = jnp.arange(nz, dtype=jnp.float64)[None, :]
            # Bilinear function f(x, z) = 1.5 + 2.0 x - 0.7 z + 0.3 x z is exact under bilinear interp.
            u = 1.5 + 2.0 * ix - 0.7 * iz + 0.3 * ix * iz

            gx = jnp.asarray(
                [0.0, 2.35, 6.8, float(nx - 1), -3.0, float(nx + 5)], dtype=jnp.float64
            )
            gz = jnp.asarray(
                [0.0, 1.25, 4.9, float(nz - 1), -2.0, float(nz + 4)], dtype=jnp.float64
            )
            gx_clamped = jnp.clip(gx, 0.0, float(nx - 1))
            gz_clamped = jnp.clip(gz, 0.0, float(nz - 1))
            expected = 1.5 + 2.0 * gx_clamped - 0.7 * gz_clamped + 0.3 * gx_clamped * gz_clamped

            actual = bilinear_gather(u, gx, gz)
            assert_forward_error(
                actual, expected, condition=10.0, what="bilinear polynomial exactness"
            )

    def test_splat_accumulates_into_base_and_composes_with_jit_vmap_grad(self) -> None:
        """Splat supports base accumulation, jit, vmap, and differentiation w.r.t. coords."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            base = jnp.ones((6, 6), dtype=jnp.float32) * jnp.float32(2.0)
            gx = jnp.asarray([1.5, 1.5], dtype=jnp.float32)
            gz = jnp.asarray([2.5, 2.5], dtype=jnp.float32)
            vals = jnp.asarray([4.0, 8.0], dtype=jnp.float32)
            accum = jax.jit(lambda b, v: bilinear_splat((6, 6), gx, gz, v, base=b))(base, vals)
            # Total mass added to base equals sum(vals) = 12.0.
            assert_forward_error(
                jnp.sum(accum - base),
                jnp.asarray(12.0, dtype=jnp.float32),
                condition=4.0,
                what="splat mass conservation",
            )

            # Differentiate gather w.r.t. continuous coordinates (gx, gz).
            ix = jnp.arange(6, dtype=jnp.float32)[:, None]
            iz = jnp.arange(6, dtype=jnp.float32)[None, :]
            linear_field = jnp.float32(3.0) * ix - jnp.float32(2.0) * iz
            g_x, g_z = jax.grad(
                lambda cx, cz: jnp.sum(bilinear_gather(linear_field, cx, cz)), argnums=(0, 1)
            )(jnp.asarray([2.4], dtype=jnp.float32), jnp.asarray([3.2], dtype=jnp.float32))
            assert_forward_error(
                g_x, jnp.asarray([3.0], dtype=jnp.float32), condition=2.0, what="d gather / d gx"
            )
            assert_forward_error(
                g_z, jnp.asarray([-2.0], dtype=jnp.float32), condition=2.0, what="d gather / d gz"
            )

            # Vmap across batched fields using a shared precomputed BilinearStencil PyTree.
            stencil = bilinear_stencil(6, 6, gx, gz, dtype=jnp.float32)
            batch_u = jax.random.normal(jax.random.key(0), (4, 6, 6), dtype=jnp.float32)
            out = jax.vmap(lambda field: bilinear_gather_stencil(field, stencil))(batch_u)
            assert out.shape == (4, 2)
            splat_batch = jax.vmap(lambda b, v: bilinear_splat_stencil(b, stencil, v))(
                jnp.zeros((4, 6, 6), dtype=jnp.float32), out
            )
            assert splat_batch.shape == (4, 6, 6)

    def test_validation_errors(self) -> None:
        """Invalid grid sizes, ranks, or base shapes raise ValueError."""
        with pytest.raises(ValueError, match="nx >= 2 and nz >= 2"):
            bilinear_stencil(1, 5, 0.0, 0.0)
        with pytest.raises(ValueError, match="2D field"):
            bilinear_gather(jnp.ones((4,)), 0.0, 0.0)
        with pytest.raises(ValueError, match="2D shape"):
            bilinear_splat((4, 4, 4), 0.0, 0.0, 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="base shape"):
            bilinear_splat((4, 4), 0.0, 0.0, 1.0, base=jnp.zeros((5, 5)))
        with pytest.raises(TypeError, match="floating dtype"):
            bilinear_stencil(4, 4, 1.5, 1.5, dtype=jnp.int32)

    def test_integer_inputs_strict_promotion_and_bfloat16_large_grid(self) -> None:
        """Integer grids/values promote without truncation; bfloat16 grids >257 keep weights in [0,1]."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            grid_i32 = jnp.arange(16, dtype=jnp.int32).reshape(4, 4)
            val = bilinear_gather(grid_i32, 1.5, 1.5)
            assert jnp.issubdtype(val.dtype, jnp.floating)
            assert_forward_error(
                val, jnp.asarray(7.5, dtype=val.dtype), condition=2.0, what="int32 gather"
            )

            splat_i32 = bilinear_splat((4, 4), 1.5, 1.5, jnp.array(2, dtype=jnp.int32))
            assert jnp.issubdtype(splat_i32.dtype, jnp.floating)
            assert_forward_error(
                jnp.sum(splat_i32),
                jnp.asarray(2.0, dtype=splat_i32.dtype),
                condition=2.0,
                what="int32 splat mass",
            )

            splat_base_i32 = bilinear_splat(
                (4, 4), 1.5, 1.5, 1.0, base=jnp.zeros((4, 4), dtype=jnp.int32)
            )
            assert jnp.issubdtype(splat_base_i32.dtype, jnp.floating)
            assert_forward_error(
                splat_base_i32[1, 1],
                jnp.asarray(0.25, dtype=splat_base_i32.dtype),
                condition=2.0,
                what="int32 base splat corner",
            )

            # bfloat16 grid with nx=260 > 257 must preserve w in [0, 1] and sum(w) == 1.
            bf_stencil = bilinear_stencil(260, 260, 259.0, 258.5, dtype=jnp.bfloat16)
            for w in (bf_stencil.w00, bf_stencil.w10, bf_stencil.w01, bf_stencil.w11):
                assert float(w) >= 0.0
                assert float(w) <= 1.0
            w_sum = bf_stencil.w00 + bf_stencil.w10 + bf_stencil.w01 + bf_stencil.w11
            assert abs(float(w_sum) - 1.0) <= 1e-2

    def test_sbp4_diagonal_norm_h_adjoint_reciprocity_at_boundary_and_corners(self) -> None:
        """``scale_bilinear_stencil`` and ``inv_cell_weights`` achieve ~1e-15 SBP-4-2 reciprocity."""
        rng = np.random.default_rng(31)
        nx, nz = 24, 20
        dx, dz = 0.5, 0.75
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            u = jnp.asarray(rng.standard_normal((nx, nz)), dtype=jnp.float64)
            hx = sbp4_norm_weights(nx, dx, dtype=jnp.float64)
            hz = sbp4_norm_weights(nz, dz, dtype=jnp.float64)
            h_2d = hx[:, None] * hz[None, :]
            inv_hx = jnp.ones((), dtype=jnp.float64) / hx
            inv_hz = jnp.ones((), dtype=jnp.float64) / hz

            # Include corner (0, 0), boundary edges, 4-cell boundary strip, and interior.
            gx = jnp.array([0.0, 0.0, 0.5, 2.7, float(nx - 1), 10.3], dtype=jnp.float64)
            gz = jnp.array([0.0, 10.0, 0.5, 3.2, float(nz - 1), 11.7], dtype=jnp.float64)
            v = jnp.asarray(rng.standard_normal(gx.shape), dtype=jnp.float64)

            stencil = bilinear_stencil(nx, nz, gx, gz, dtype=jnp.float64)
            gathered = bilinear_gather_stencil(u, stencil)
            lhs = jnp.sum(gathered * v)

            # Method 1: pre-scaled stencil via scale_bilinear_stencil (zero runtime overhead in scan).
            h_stencil = scale_bilinear_stencil(stencil, inv_hx, inv_hz)
            splat_prescaled = bilinear_splat_stencil(jnp.zeros_like(u), h_stencil, v)
            rhs_prescaled = jnp.sum(h_2d * u * splat_prescaled)

            # Method 2: inline inv_cell_weights on bilinear_splat_stencil and bilinear_splat.
            splat_inline = bilinear_splat_stencil(
                jnp.zeros_like(u), stencil, v, inv_cell_weights=(inv_hx, inv_hz)
            )
            splat_fn = bilinear_splat(
                (nx, nz), gx, gz, v, dtype=jnp.float64, inv_cell_weights=(inv_hx, inv_hz)
            )
            rhs_inline = jnp.sum(h_2d * u * splat_inline)
            rhs_fn = jnp.sum(h_2d * u * splat_fn)

            cond = max(
                float(jnp.linalg.norm(u) * jnp.linalg.norm(v)) / max(abs(float(lhs)), 1e-12),
                1.0,
            )
            assert_forward_error(
                lhs, rhs_prescaled, condition=cond, what="SBP-4-2 pre-scaled H-reciprocity"
            )
            assert_forward_error(
                lhs, rhs_inline, condition=cond, what="SBP-4-2 inline H-reciprocity"
            )
            assert_forward_error(
                lhs, rhs_fn, condition=cond, what="SBP-4-2 bilinear_splat H-reciprocity"
            )

        with pytest.raises(ValueError, match="1D arrays"):
            scale_bilinear_stencil(
                bilinear_stencil(8, 8, 1.0, 1.0), jnp.ones((8, 1)), jnp.ones((8,))
            )
        with pytest.raises(ValueError, match="inv_cell_weights shapes"):
            bilinear_splat_stencil(
                jnp.zeros((8, 8)),
                bilinear_stencil(8, 8, 1.0, 1.0),
                1.0,
                inv_cell_weights=(jnp.ones((7,)), jnp.ones((8,))),
            )
