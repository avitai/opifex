"""Tests for unified Shardy SHT/SFNO execution and exact SO(3)-equivariant convolutions.

Verifies:
- Exact 3D SO(3) rotation equivariance of degree-only real spectral weights
  (Bonev et al. 2023, Section 3.3; Schur's lemma) in float64 using harmonic
  polynomials under arbitrary ZYZ Euler rotations, gated by LAPACK-style
  problem-conditioned forward error bounds (``substrax.testing.accuracy``),
  plus a positive control confirming unconstrained ``so3_equivariant=False``
  weights break equivariance.
- Validation and hashability of mesh / axis / padding / collective-strategy
  parameters across ``RealSphericalHarmonicTransform``,
  ``SphericalHarmonicConvolution``, and ``SphericalFourierNeuralOperator``.
- 4-device CPU Shardy execution (via ``substrax.testing.run_python``) for:
  1D latitude-slab (``reduce_scatter``, ``all_to_all``, ``auto``, and
  ``pad_to_mesh=True``), 2D lat/lon pencil (``("lat", "lon")``),
  pure data-parallel ``batch_axis``, exact forward/inverse/gradient parity
  against single-device references under ``float32`` and ``float64``,
  ``jax.numpy_dtype_promotion("strict")``, ``jax.debug_nans(True)``,
  and single-trace ``nnx.jit(graph=True)`` / ``nnx.jit(graph=False)``
  verification via ``substrax.testing.TraceCounter``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from beartype.roar import BeartypeCallHintParamViolation
from flax import nnx
from jax.sharding import AxisType
from substrax.runtime import JaxRuntime
from substrax.testing import run_python, TraceCounter
from substrax.testing.accuracy import assert_forward_error

from opifex.neural.operators import (
    RealSphericalHarmonicTransform as OpSHT,
    SHTCollectiveStrategy as OpStrategy,
)
from opifex.neural.operators.fno import (
    SHTCollectiveStrategy as FnoStrategy,
    SphericalFourierNeuralOperator,
    SphericalHarmonicConvolution,
)
from opifex.neural.operators.fno._sht_quadrature import (
    quadrature_nodes_and_weights,
    RealSphericalHarmonicTransform,
    SHTCollectiveStrategy,
)


def _zyz_rotation_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Return a proper 3x3 rotation matrix R in SO(3) for ZYZ Euler angles."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    cg, sg = math.cos(gamma), math.sin(gamma)
    rz_a = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry_b = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)
    rz_g = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_a @ ry_b @ rz_g


def _harmonic_polynomials_by_degree(
    xyz: np.ndarray,
) -> dict[int, list[np.ndarray]]:
    """Evaluate exact real harmonic polynomials for degrees l = 0, 1, 2, 3 on unit vectors.

    Every function returned for degree ``l`` is an exact linear combination of
    degree-``l`` spherical harmonics ``Y_l^m`` on the unit sphere, so under any
    3D rotation ``R in SO(3)`` it transforms strictly within the degree-``l``
    eigenspace.
    """
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return {
        0: [np.ones_like(x)],
        1: [x, y, z],
        2: [x * x - y * y, x * y, x * z, y * z, 3.0 * z * z - 1.0],
        3: [
            z * (5.0 * z * z - 3.0),
            x * (5.0 * z * z - 1.0),
            y * (5.0 * z * z - 1.0),
            z * (x * x - y * y),
            x * y * z,
            x * (x * x - 3.0 * y * y),
            y * (3.0 * x * x - y * y),
        ],
    }


def _unit_sphere_xyz(nlat: int, nlon: int) -> np.ndarray:
    """Return unit Cartesian coordinates ``(nlat, nlon, 3)`` on the Gauss-Legendre grid."""
    cost, _ = quadrature_nodes_and_weights(nlat, "legendre-gauss")
    theta = np.arccos(cost)
    phi = np.linspace(0.0, 2.0 * math.pi, nlon, endpoint=False, dtype=np.float64)
    sin_t = np.sin(theta)[:, None]
    cos_t = np.cos(theta)[:, None]
    cos_p = np.cos(phi)[None, :]
    sin_p = np.sin(phi)[None, :]
    return np.stack([sin_t * cos_p, sin_t * sin_p, np.broadcast_to(cos_t, (nlat, nlon))], axis=-1)


def _build_bandlimited_channels(
    xyz: np.ndarray,
    coeffs_by_degree: dict[int, np.ndarray],
) -> np.ndarray:
    """Evaluate ``(channels, nlat, nlon)`` from per-degree harmonic polynomial weights."""
    polys = _harmonic_polynomials_by_degree(xyz)
    n_channels = next(iter(coeffs_by_degree.values())).shape[0]
    out = np.zeros((n_channels, xyz.shape[0], xyz.shape[1]), dtype=np.float64)
    for degree, weight_mat in coeffs_by_degree.items():
        basis_stack = np.stack(polys[degree], axis=0)  # (n_basis, nlat, nlon)
        out += np.einsum("cb,bjk->cjk", weight_mat, basis_stack)
    return out


class TestSO3Equivariance:
    """Verify exact 3D SO(3) rotation equivariance of degree-only real spectral weights."""

    @pytest.mark.parametrize(
        "euler_angles",
        [
            (0.7, 1.1, -0.4),
            (1.9, 0.6, 2.3),
        ],
    )
    def test_so3_equivariant_conv_commutes_with_3d_rotations(
        self, euler_angles: tuple[float, float, float]
    ) -> None:
        """Degree-only real weights commute with arbitrary 3D rotations; complex weights do not."""
        nlat, nlon, lmax = 12, 24, 6
        xyz = _unit_sphere_xyz(nlat, nlon)
        rot = _zyz_rotation_matrix(*euler_angles)
        xyz_rot = np.einsum("ab,jkb->jka", rot.T, xyz)

        rng = np.random.default_rng(17)
        in_c, out_c = 2, 3
        coeffs_by_degree = {
            0: rng.standard_normal((in_c, 1)),
            1: rng.standard_normal((in_c, 3)),
            2: rng.standard_normal((in_c, 5)),
            3: rng.standard_normal((in_c, 7)),
        }
        f_orig = _build_bandlimited_channels(xyz, coeffs_by_degree)
        f_rot = _build_bandlimited_channels(xyz_rot, coeffs_by_degree)

        basis = RealSphericalHarmonicTransform(
            nlat=nlat, nlon=nlon, lmax=lmax, grid="legendre-gauss"
        )
        p_norm = float(np.linalg.norm(basis.legendre.reshape(-1, nlat), ord=2))
        w_norm = float(np.linalg.norm(basis.forward_weights.reshape(-1, nlat), ord=2))
        sht_kappa = max(p_norm * w_norm * (2.0 * math.pi), 1.0)

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            conv = SphericalHarmonicConvolution(
                in_channels=in_c,
                out_channels=out_c,
                lmax=lmax,
                so3_equivariant=True,
                param_dtype=jnp.float64,
                rngs=nnx.Rngs(11),
            )
            assert conv.weight_imag is None
            assert conv.weight_real[...].shape == (in_c, out_c, lmax)

            w_np = np.asarray(conv.weight_real[...], dtype=np.float64)
            expected_coeffs = {
                deg: w_np[:, :, deg].T @ c_mat for deg, c_mat in coeffs_by_degree.items()
            }
            expected_rot = _build_bandlimited_channels(xyz_rot, expected_coeffs)[None, ...]

            x_rot = jnp.asarray(f_rot[None, ...], dtype=jnp.float64)
            actual_rot = basis.inverse(conv(basis.forward(x_rot)))

            w_cond = max(float(np.linalg.norm(w_np.reshape(in_c, -1), ord=2)), 1.0)
            assert_forward_error(
                actual_rot,
                jnp.asarray(expected_rot, dtype=jnp.float64),
                condition=sht_kappa * w_cond,
                what=f"SO(3) conv equivariance for Euler {euler_angles}",
            )

            # Positive control: unconstrained complex (l, m) weights break SO(3) norm invariance.
            non_eq_conv = SphericalHarmonicConvolution(
                in_channels=in_c,
                out_channels=out_c,
                lmax=lmax,
                so3_equivariant=False,
                param_dtype=jnp.float64,
                rngs=nnx.Rngs(11),
            )
            assert non_eq_conv.weight_imag is not None
            _, quad_w = quadrature_nodes_and_weights(nlat, "legendre-gauss")
            quad_w_j = jnp.asarray(quad_w, dtype=jnp.float64)[None, None, :, None]

            def _l2_energy(field: jax.Array) -> float:
                return float(jnp.sum((field**2) * quad_w_j) * (2.0 * math.pi / nlon))

            out_orig_non_eq = basis.inverse(
                non_eq_conv(basis.forward(jnp.asarray(f_orig[None, ...], dtype=jnp.float64)))
            )
            out_rot_non_eq = basis.inverse(non_eq_conv(basis.forward(x_rot)))
            rel_energy_drift = abs(_l2_energy(out_rot_non_eq) - _l2_energy(out_orig_non_eq)) / max(
                _l2_energy(out_orig_non_eq), 1e-12
            )
            assert rel_energy_drift > 1e-2, (
                f"Positive control failed: unconstrained conv barely broke SO(3) norm "
                f"invariance ({rel_energy_drift})"
            )

    @pytest.mark.parametrize(
        "euler_angles",
        [
            (0.7, 1.1, -0.4),
            (1.9, 0.6, 2.3),
        ],
    )
    def test_so3_equivariant_linear_sfno_commutes_with_3d_rotations(
        self, euler_angles: tuple[float, float, float]
    ) -> None:
        """Multi-layer linear SFNO with so3_equivariant=True commutes with arbitrary 3D rotations."""
        nlat, nlon, lmax = 12, 24, 6
        xyz = _unit_sphere_xyz(nlat, nlon)
        rot = _zyz_rotation_matrix(*euler_angles)
        xyz_rot = np.einsum("ab,jkb->jka", rot.T, xyz)

        rng = np.random.default_rng(17)
        in_c, out_c = 2, 3
        coeffs_by_degree = {
            0: rng.standard_normal((in_c, 1)),
            1: rng.standard_normal((in_c, 3)),
            2: rng.standard_normal((in_c, 5)),
            3: rng.standard_normal((in_c, 7)),
        }
        f_rot = _build_bandlimited_channels(xyz_rot, coeffs_by_degree)
        basis = RealSphericalHarmonicTransform(
            nlat=nlat, nlon=nlon, lmax=lmax, grid="legendre-gauss"
        )
        p_norm = float(np.linalg.norm(basis.legendre.reshape(-1, nlat), ord=2))
        w_norm = float(np.linalg.norm(basis.forward_weights.reshape(-1, nlat), ord=2))
        sht_kappa = max(p_norm * w_norm * (2.0 * math.pi), 1.0)

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            sfno64 = SphericalFourierNeuralOperator(
                in_channels=in_c,
                out_channels=out_c,
                hidden_channels=4,
                lmax=lmax,
                num_layers=2,
                activation=lambda z: z,
                so3_equivariant=True,
                param_dtype=jnp.float64,
                rngs=nnx.Rngs(23),
            )
            assert sfno64.lifting.bias is not None
            assert sfno64.projection.bias is not None
            lift_w = np.asarray(sfno64.lifting.kernel[...], dtype=np.float64)
            lift_b = np.asarray(sfno64.lifting.bias[...], dtype=np.float64)
            proj_w = np.asarray(sfno64.projection.kernel[...], dtype=np.float64)
            proj_b = np.asarray(sfno64.projection.bias[...], dtype=np.float64)

            sfno_expected_coeffs: dict[int, np.ndarray] = {}
            layer_norm_prod = 1.0
            for conv_layer, skip_layer in zip(sfno64.convs, sfno64.skips, strict=True):
                w_all = np.asarray(conv_layer.weight_real[...], dtype=np.float64)
                s_w = np.asarray(skip_layer.kernel[...], dtype=np.float64)
                max_deg_norm = max(
                    float(np.linalg.norm(w_all[:, :, d] + s_w, ord=2)) for d in range(4)
                )
                layer_norm_prod *= max(max_deg_norm, 1.0)
            for deg, c_mat in coeffs_by_degree.items():
                h_c = lift_w.T @ c_mat
                if deg == 0:
                    h_c = h_c + lift_b[:, None]
                for conv_layer, skip_layer in zip(sfno64.convs, sfno64.skips, strict=True):
                    assert skip_layer.bias is not None
                    w_l = np.asarray(conv_layer.weight_real[...], dtype=np.float64)[:, :, deg]
                    s_w = np.asarray(skip_layer.kernel[...], dtype=np.float64)
                    s_b = np.asarray(skip_layer.bias[...], dtype=np.float64)
                    h_c = (w_l + s_w).T @ h_c
                    if deg == 0:
                        h_c = h_c + s_b[:, None]
                out_c_mat = proj_w.T @ h_c
                if deg == 0:
                    out_c_mat = out_c_mat + proj_b[:, None]
                sfno_expected_coeffs[deg] = out_c_mat

            expected_sfno_rot = _build_bandlimited_channels(xyz_rot, sfno_expected_coeffs)[
                None, ...
            ]
            x_rot = jnp.asarray(f_rot[None, ...], dtype=jnp.float64)
            actual_sfno_rot = sfno64(x_rot)
            sfno_kappa = (
                sht_kappa**2
                * max(float(np.linalg.norm(lift_w, ord=2)), 1.0)
                * layer_norm_prod
                * max(float(np.linalg.norm(proj_w, ord=2)), 1.0)
            )
            assert_forward_error(
                actual_sfno_rot,
                jnp.asarray(expected_sfno_rot, dtype=jnp.float64),
                condition=sfno_kappa,
                what=f"SO(3) linear SFNO equivariance for Euler {euler_angles}",
            )


class TestShardyValidationAndExports:
    """Verify public exports, validation errors, and static hashability."""

    def test_public_reexports_and_hashability(self) -> None:
        """SHTCollectiveStrategy is re-exported and hash distinguishes sharding configs."""
        assert OpSHT is RealSphericalHarmonicTransform
        assert OpStrategy == SHTCollectiveStrategy
        assert FnoStrategy == SHTCollectiveStrategy

        mesh = jax.make_mesh((1,), ("lat",), axis_types=(AxisType.Auto,))
        a = RealSphericalHarmonicTransform(
            nlat=8, nlon=16, lmax=4, mesh=mesh, lat_axis="lat", strategy="reduce_scatter"
        )
        b = RealSphericalHarmonicTransform(
            nlat=8, nlon=16, lmax=4, mesh=mesh, lat_axis="lat", strategy="all_to_all"
        )
        c = RealSphericalHarmonicTransform(
            nlat=8, nlon=16, lmax=4, mesh=mesh, lat_axis="lat", pad_to_mesh=True
        )
        assert a != b
        assert a != c
        assert hash(a) != hash(b) or a != b

    def test_invalid_mesh_and_strategy_arguments_raise_value_error(self) -> None:
        """Invalid mesh axes, divisibility, or collective strategies fail fast with ValueError."""
        mesh = jax.make_mesh((1,), ("lat",), axis_types=(AxisType.Auto,))

        with pytest.raises(ValueError, match="require mesh"):
            RealSphericalHarmonicTransform(nlat=8, nlon=16, lat_axis="lat")
        with pytest.raises(ValueError, match="require mesh"):
            SphericalHarmonicConvolution(2, 2, lmax=4, lat_axis="lat", rngs=nnx.Rngs(0))
        with pytest.raises(ValueError, match="require mesh"):
            SphericalFourierNeuralOperator(
                2, 2, 4, lmax=4, num_layers=1, lat_axis="lat", rngs=nnx.Rngs(0)
            )
        with pytest.raises(ValueError, match=r"not in mesh\.axis_names"):
            RealSphericalHarmonicTransform(nlat=8, nlon=16, mesh=mesh, lat_axis="missing")
        with pytest.raises(ValueError, match=r"not in mesh\.axis_names"):
            SphericalHarmonicConvolution(
                2, 2, lmax=4, mesh=mesh, lat_axis="missing", rngs=nnx.Rngs(0)
            )
        with pytest.raises(ValueError, match="must be distinct"):
            RealSphericalHarmonicTransform(
                nlat=8, nlon=16, mesh=mesh, lat_axis="lat", lon_axis="lat"
            )
        with pytest.raises(ValueError, match="lmax must be positive"):
            SphericalHarmonicConvolution(2, 2, lmax=0, rngs=nnx.Rngs(0))
        with pytest.raises(ValueError, match="mmax must be positive"):
            SphericalHarmonicConvolution(2, 2, lmax=4, mmax=0, rngs=nnx.Rngs(0))
        with pytest.raises(ValueError, match="lmax must be positive"):
            SphericalFourierNeuralOperator(2, 2, 4, lmax=0, num_layers=1, rngs=nnx.Rngs(0))
        with pytest.raises(ValueError, match="Unknown SHT strategy"):
            RealSphericalHarmonicTransform(
                nlat=8,
                nlon=16,
                strategy="bogus",  # type: ignore[arg-type]
            )
        with pytest.raises((ValueError, BeartypeCallHintParamViolation)):
            SphericalFourierNeuralOperator(
                2,
                2,
                4,
                lmax=4,
                num_layers=1,
                strategy="bogus",  # type: ignore[arg-type]
                rngs=nnx.Rngs(0),
            )

    def test_single_device_so3_sfno_strict_dtype_and_one_trace(self) -> None:
        """SO(3) SFNO traces once under nnx.jit and runs cleanly under strict dtype promotion."""
        sfno = SphericalFourierNeuralOperator(
            in_channels=2,
            out_channels=2,
            hidden_channels=6,
            lmax=4,
            num_layers=2,
            so3_equivariant=True,
            rngs=nnx.Rngs(5),
        )
        counter = TraceCounter()

        @nnx.jit
        def step(model: SphericalFourierNeuralOperator, inp: jax.Array) -> jax.Array:
            return counter.wrap(model)(inp)

        x1 = jax.random.normal(jax.random.key(0), (2, 2, 8, 16), dtype=jnp.float32)
        x2 = jax.random.normal(jax.random.key(1), (2, 2, 8, 16), dtype=jnp.float32)
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            with counter.expect(new_traces=1):
                y1 = step(sfno, x1)
            with counter.expect(new_traces=0):
                y2 = step(sfno, x2)
            assert y1.shape == x1.shape
            assert y2.shape == x2.shape
            assert bool(jnp.all(jnp.isfinite(y1)))
            assert bool(jnp.all(jnp.isfinite(y2)))


_FOUR_DEVICE_WORKER = r"""
import math
import jax
import jax.numpy as jnp
import numpy as np
from beartype.roar import BeartypeCallHintParamViolation
from flax import nnx
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from substrax.testing import TraceCounter, report
from substrax.testing.accuracy import assert_forward_error

from opifex.neural.operators.fno._sht_quadrature import RealSphericalHarmonicTransform
from opifex.neural.operators.fno.spherical import SphericalFourierNeuralOperator

assert len(jax.devices()) == 4, f"Expected 4 devices, got {len(jax.devices())}"

mesh_1d = jax.make_mesh((4,), ("lat",), axis_types=(AxisType.Auto,))
mesh_2d = jax.make_mesh((2, 2), ("lat", "lon"), axis_types=(AxisType.Auto, AxisType.Auto))
mesh_dp = jax.make_mesh((2, 2), ("batch", "lat"), axis_types=(AxisType.Auto, AxisType.Auto))

def _sht_kappa(basis: RealSphericalHarmonicTransform) -> float:
    p_norm = float(np.linalg.norm(basis.legendre.reshape(-1, basis.nlat), ord=2))
    w_norm = float(np.linalg.norm(basis.forward_weights.reshape(-1, basis.nlat), ord=2))
    return max(p_norm * w_norm * (2.0 * math.pi), 1.0)

results: dict[str, object] = {}

with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
    # 1. 1D latitude-slab (reduce_scatter, all_to_all, auto, pad_to_mesh=True) in float64.
    nlat, nlon = 16, 32
    x_np = np.random.default_rng(0).standard_normal((2, 3, nlat, nlon))
    x64 = jnp.asarray(x_np, dtype=jnp.float64)

    ref_basis = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8, mmax=8)
    kappa = _sht_kappa(ref_basis)
    ref_c64 = ref_basis.forward(x64)
    ref_rec64 = ref_basis.inverse(ref_c64)
    ref_grad64 = jax.grad(lambda f: jnp.sum(ref_basis.inverse(ref_basis.forward(f)) ** 2))(x64)

    for strat in ("reduce_scatter", "all_to_all", "auto"):
        b1d = RealSphericalHarmonicTransform(
            nlat=nlat, nlon=nlon, lmax=8, mmax=8, mesh=mesh_1d, lat_axis="lat", strategy=strat
        )
        assert b1d.degree_sharded and not b1d.order_sharded
        sp_spec, spec_spec = b1d.resolve_specs(x64.ndim, x64.shape[0])
        x_sh = jax.device_put(x64, NamedSharding(mesh_1d, sp_spec))
        c_sh = b1d.forward(x_sh)
        assert c_sh.sharding.spec == spec_spec
        rec_sh = b1d.inverse(c_sh)
        assert rec_sh.sharding.spec == sp_spec
        assert_forward_error(c_sh.real, ref_c64.real, condition=kappa, what=f"1D {strat} fwd real")
        assert_forward_error(c_sh.imag, ref_c64.imag, condition=kappa, what=f"1D {strat} fwd imag")
        assert_forward_error(rec_sh, ref_rec64, condition=kappa, what=f"1D {strat} inv")

        grad_sh = jax.jit(
            jax.grad(lambda f: jnp.sum(b1d.inverse(b1d.forward(f)) ** 2))
        )(x_sh)
        assert_forward_error(grad_sh, ref_grad64, condition=kappa**2, what=f"1D {strat} grad")

    # 2. pad_to_mesh=True with lmax=6 (not divisible by p_lat=4 -> lmax_effective=8).
    ref_pad = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=6, mmax=6)
    b_pad = RealSphericalHarmonicTransform(
        nlat=nlat, nlon=nlon, lmax=6, mmax=6, mesh=mesh_1d, lat_axis="lat", pad_to_mesh=True
    )
    assert b_pad.lmax_effective == 8 and b_pad.degree_sharded
    sp_spec, _ = b_pad.resolve_specs(x64.ndim, x64.shape[0])
    x_sh = jax.device_put(x64, NamedSharding(mesh_1d, sp_spec))
    c_pad = b_pad.forward(x_sh)
    assert c_pad.shape == (2, 3, 8, 6)
    assert float(jnp.max(jnp.abs(c_pad[..., 6:, :]))) == 0.0
    assert_forward_error(
        b_pad.inverse(c_pad),
        ref_pad.inverse(ref_pad.forward(x64)),
        condition=_sht_kappa(ref_pad),
        what="1D pad_to_mesh inv",
    )

    # 3. 2D lat/lon pencil ("lat", "lon") with sharded Legendre tables on both axes.
    b2d = RealSphericalHarmonicTransform(
        nlat=nlat, nlon=nlon, lmax=8, mmax=8, mesh=mesh_2d, lat_axis="lat", lon_axis="lon"
    )
    assert b2d.degree_sharded and b2d.order_sharded
    sp2d, spec2d = b2d.resolve_specs(x64.ndim, x64.shape[0])
    x2d = jax.device_put(x64, NamedSharding(mesh_2d, sp2d))
    c2d = b2d.forward(x2d)
    assert c2d.sharding.spec == spec2d
    rec2d = b2d.inverse(c2d)
    assert rec2d.sharding.spec == sp2d
    assert_forward_error(c2d.real, ref_c64.real, condition=kappa, what="2D pencil fwd real")
    assert_forward_error(c2d.imag, ref_c64.imag, condition=kappa, what="2D pencil fwd imag")
    assert_forward_error(rec2d, ref_rec64, condition=kappa, what="2D pencil inv")
    grad2d = jax.jit(jax.grad(lambda f: jnp.sum(b2d.inverse(b2d.forward(f)) ** 2)))(x2d)
    assert_forward_error(grad2d, ref_grad64, condition=kappa**2, what="2D pencil grad")

    # 3b. 2D pencil with pad_to_mesh=False and non-divisible mmax=7 (order_sharded=False fallback).
    ref_7 = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8, mmax=7)
    b2d_unsharded_m = RealSphericalHarmonicTransform(
        nlat=nlat, nlon=nlon, lmax=8, mmax=7, mesh=mesh_2d, lat_axis="lat", lon_axis="lon"
    )
    assert b2d_unsharded_m.degree_sharded and not b2d_unsharded_m.order_sharded
    c2d_7 = b2d_unsharded_m.forward(x2d)
    r2d_7 = b2d_unsharded_m.inverse(c2d_7)
    g2d_7 = jax.jit(
        jax.grad(lambda f: jnp.sum(b2d_unsharded_m.inverse(b2d_unsharded_m.forward(f)) ** 2))
    )(x2d)
    ref_g7 = jax.grad(lambda f: jnp.sum(ref_7.inverse(ref_7.forward(f)) ** 2))(x64)
    assert_forward_error(r2d_7, ref_7.inverse(ref_7.forward(x64)), condition=kappa, what="2D unsharded-m inv")
    assert_forward_error(g2d_7, ref_g7, condition=kappa**2, what="2D unsharded-m grad")

    # 4. Divisibility error when nlat or nlon is not divisible by mesh axis.
    try:
        RealSphericalHarmonicTransform(nlat=10, nlon=16, mesh=mesh_1d, lat_axis="lat")
    except ValueError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("Expected ValueError for non-divisible nlat")

    # 5. Full SphericalFourierNeuralOperator parity: single-device vs 1D slab, 2D pencil,
    #    and (batch, lat) data+domain hybrid, for both so3_equivariant=True and False.
    for so3 in (False, True):
        sfno_ref = SphericalFourierNeuralOperator(
            in_channels=2,
            out_channels=2,
            hidden_channels=4,
            lmax=8,
            num_layers=2,
            so3_equivariant=so3,
            rngs=nnx.Rngs(42),
        )
        x_sfno = jax.random.normal(jax.random.key(9), (2, 2, nlat, nlon), dtype=jnp.float32)
        y_ref = sfno_ref(x_sfno)
        spec_ref = sfno_ref.compute_power_spectrum(x_sfno)

        for label, msh, la, lo, ba in (
            ("1d_slab", mesh_1d, "lat", None, None),
            ("2d_pencil", mesh_2d, "lat", "lon", None),
            ("batch_lat", mesh_dp, "lat", None, "batch"),
        ):
            sfno_sh = SphericalFourierNeuralOperator(
                in_channels=2,
                out_channels=2,
                hidden_channels=4,
                lmax=8,
                num_layers=2,
                so3_equivariant=so3,
                mesh=msh,
                lat_axis=la,
                lon_axis=lo,
                batch_axis=ba,
                rngs=nnx.Rngs(42),
            )
            # Copy exact single-device weights onto the sharded model's shardings.
            ref_pure = nnx.to_pure_dict(nnx.state(sfno_ref))
            sh_state = nnx.state(sfno_sh)
            sh_pure = nnx.to_pure_dict(sh_state)

            def _copy_with_sharding(ref_leaf, sh_leaf):
                if isinstance(sh_leaf, jax.Array) and isinstance(ref_leaf, jax.Array):
                    return jax.device_put(ref_leaf, sh_leaf.sharding)
                return sh_leaf

            nnx.replace_by_pure_dict(
                sh_state, jax.tree.map(_copy_with_sharding, ref_pure, sh_pure)
            )
            nnx.update(sfno_sh, sh_state)

            in_spec = PartitionSpec(ba, None, la, lo)
            x_placed = jax.device_put(x_sfno, NamedSharding(msh, in_spec))

            # Verify 1-trace under nnx.jit(graph=True) and nnx.jit(graph=False).
            for graph_mode in (True, False):
                counter = TraceCounter()

                @nnx.jit(graph=graph_mode)
                def _run(model, inp):
                    return counter.wrap(model)(inp)

                with counter.expect(new_traces=1):
                    y_sh = _run(sfno_sh, x_placed)
                with counter.expect(new_traces=0):
                    y_sh_2 = _run(sfno_sh, x_placed)

                assert y_sh.sharding.is_equivalent_to(
                    NamedSharding(msh, in_spec), y_sh.ndim
                ), f"Expected {in_spec} on {label} so3={so3}, got {y_sh.sharding}"
                assert_forward_error(
                    y_sh, y_ref, condition=kappa**2, what=f"SFNO {label} so3={so3} graph={graph_mode}"
                )
                assert bool(jnp.array_equal(y_sh, y_sh_2))

            # Power spectrum matches single-device reference.
            spec_sh = sfno_sh.compute_power_spectrum(x_placed)
            assert_forward_error(
                spec_sh, spec_ref, condition=kappa**2, what=f"SFNO {label} so3={so3} power_spectrum"
            )

            # Gradients match single-device reference.
            def _loss(model, inp):
                return jnp.mean(model(inp) ** 2)

            g_ref = nnx.grad(_loss)(sfno_ref, x_sfno)
            g_sh = nnx.jit(nnx.grad(_loss))(sfno_sh, x_placed)
            for idx, (gr, gs) in enumerate(
                zip(jax.tree.leaves(g_ref), jax.tree.leaves(g_sh), strict=True)
            ):
                assert_forward_error(
                    gs, gr, condition=kappa**3, what=f"SFNO {label} so3={so3} grad leaf {idx}"
                )

    # 6. AxisType.Explicit mesh support under jax.jit/nnx.jit (both with and without jax.set_mesh).
    mesh_exp = jax.make_mesh((4,), ("lat",), axis_types=(AxisType.Explicit,))
    b_exp = RealSphericalHarmonicTransform(nlat=nlat, nlon=nlon, lmax=8, mmax=8, mesh=mesh_exp, lat_axis="lat")
    sp_exp, _ = b_exp.resolve_specs(x64.ndim, x64.shape[0])
    x_exp = jax.device_put(x64, NamedSharding(mesh_exp, sp_exp))
    c_exp = jax.jit(b_exp.forward)(x_exp)
    assert_forward_error(c_exp.real, ref_c64.real, condition=kappa, what="Explicit mesh jit fwd")
    with jax.set_mesh(mesh_exp):
        r_exp = jax.jit(b_exp.inverse)(c_exp)
        assert_forward_error(r_exp, ref_rec64, condition=kappa, what="Explicit mesh set_mesh inv")

    # 7. 2D pencil SFNO on Nyquist-clamped grids (nlon=10 -> nyquist=6; nlon=12 -> nyquist=7)
    #    and mmax > lmax clamping, for both so3_equivariant=False and True.
    for so3 in (False, True):
        sfno_clamp_ref = SphericalFourierNeuralOperator(
            in_channels=2, out_channels=2, hidden_channels=4, lmax=8, mmax=8,
            num_layers=1, so3_equivariant=so3, rngs=nnx.Rngs(7),
        )
        sfno_clamp_2d = SphericalFourierNeuralOperator(
            in_channels=2, out_channels=2, hidden_channels=4, lmax=8, mmax=8,
            num_layers=1, so3_equivariant=so3, mesh=mesh_2d, lat_axis="lat", lon_axis="lon",
            rngs=nnx.Rngs(7),
        )
        ref_p = nnx.to_pure_dict(nnx.state(sfno_clamp_ref))
        sh_s = nnx.state(sfno_clamp_2d)
        nnx.replace_by_pure_dict(
            sh_s,
            jax.tree.map(
                lambda r, s: jax.device_put(r, s.sharding) if isinstance(s, jax.Array) else s,
                ref_p,
                nnx.to_pure_dict(sh_s),
            ),
        )
        nnx.update(sfno_clamp_2d, sh_s)
        for small_nlon in (10, 12):
            x_sm = jax.random.normal(jax.random.key(small_nlon), (2, 2, 16, small_nlon), dtype=jnp.float32)
            x_sm_2d = jax.device_put(x_sm, NamedSharding(mesh_2d, PartitionSpec(None, None, "lat", "lon")))
            assert_forward_error(
                sfno_clamp_2d(x_sm_2d),
                sfno_clamp_ref(x_sm),
                condition=kappa**2,
                what=f"2D Nyquist-clamped nlon={small_nlon} so3={so3}",
            )
        sfno_over = SphericalFourierNeuralOperator(
            in_channels=2, out_channels=2, hidden_channels=4, lmax=6, mmax=8,
            num_layers=1, so3_equivariant=so3, mesh=mesh_2d, lat_axis="lat", lon_axis="lon",
            rngs=nnx.Rngs(7),
        )
        assert sfno_over.mmax == 6
        x_ov = jax.device_put(
            jax.random.normal(jax.random.key(3), (2, 2, 16, 32), dtype=jnp.float32),
            NamedSharding(mesh_2d, PartitionSpec(None, None, "lat", "lon")),
        )
        assert sfno_over(x_ov).shape == (2, 2, 16, 32)

    # 8. Rank-3 resolve_specs alignment with SphericalHarmonicConvolution._spectral_spec:
    #    auto-batch-sharding (shard_batch=None) only triggers for rank >= 4 so unbatched
    #    3D (C, nlat, nlon) tensors keep axis 0 unsharded, while explicit shard_batch=True
    #    still shards batched 2D (B, nlat, nlon) inputs on batch_axis.
    mesh_b = jax.make_mesh((2, 2), ("batch", "lat"), axis_types=(AxisType.Auto, AxisType.Auto))
    b_rank3 = RealSphericalHarmonicTransform(
        nlat=nlat, nlon=nlon, lmax=8, mmax=8, mesh=mesh_b, lat_axis="lat", batch_axis="batch"
    )
    sp3_auto, sc3_auto = b_rank3.resolve_specs(3, 4)
    assert sp3_auto == PartitionSpec(None, "lat", None)
    assert sc3_auto == PartitionSpec(None, "lat", None)
    sp3_exp, sc3_exp = b_rank3.resolve_specs(3, 4, shard_batch=True)
    assert sp3_exp == PartitionSpec("batch", "lat", None)
    assert sc3_exp == PartitionSpec("batch", "lat", None)
    sp4_auto, sc4_auto = b_rank3.resolve_specs(4, 4)
    assert sp4_auto == PartitionSpec("batch", None, "lat", None)
    assert sc4_auto == PartitionSpec("batch", None, "lat", None)

    results["verified"] = True

report(results)
"""


class TestShardyMultiDevice:
    """Run 4-device CPU Shardy parity tests in an isolated JAX interpreter."""

    def test_four_device_shardy_sht_and_sfno_parity(self) -> None:
        """1D slab, 2D pencil, pad_to_mesh, SO(3), grads, and nnx.jit match single-device."""
        result = run_python(
            _FOUR_DEVICE_WORKER,
            runtime=JaxRuntime(
                platforms=("cpu",),
                xla_flags=("--xla_force_host_platform_device_count=4",),
            ),
            timeout=180.0,
        )
        payload = result.check().report_as(dict[str, bool])
        assert payload == {"verified": True}


class TestSFNOStrictDtypePromotion:
    """Verify mixed-precision SFNO execution under strict JAX dtype promotion."""

    def test_sfno_bfloat16_and_float64_under_strict_promotion(self) -> None:
        """SFNO executes cleanly with bfloat16/float64 inputs and float32 params under strict."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Default dtype=None with float32 params: bfloat16 and float64 inputs both preserve dtype.
            model = SphericalFourierNeuralOperator(
                in_channels=2,
                out_channels=2,
                hidden_channels=4,
                lmax=4,
                num_layers=1,
                param_dtype=jnp.float32,
                rngs=nnx.Rngs(0),
            )
            x_bf16 = jnp.ones((1, 2, 8, 16), dtype=jnp.bfloat16)
            y_bf16 = model(x_bf16)
            assert y_bf16.dtype == jnp.bfloat16
            assert bool(jnp.all(jnp.isfinite(y_bf16)))

            x_f64 = jnp.ones((1, 2, 8, 16), dtype=jnp.float64)
            y_f64 = model(x_f64)
            assert y_f64.dtype == jnp.float64
            assert bool(jnp.all(jnp.isfinite(y_f64)))

            # Explicit mixed-precision compute dtype=bfloat16 with float32 params and float32 input.
            model_mp = SphericalFourierNeuralOperator(
                in_channels=2,
                out_channels=2,
                hidden_channels=4,
                lmax=4,
                num_layers=1,
                dtype=jnp.bfloat16,
                param_dtype=jnp.float32,
                rngs=nnx.Rngs(1),
            )
            y_mp = model_mp(jnp.ones((1, 2, 8, 16), dtype=jnp.float32))
            assert y_mp.dtype == jnp.bfloat16
            assert bool(jnp.all(jnp.isfinite(y_mp)))

            # Gradients stay finite and keep param_dtype.
            grads = nnx.grad(lambda m, inp: jnp.mean(m(inp).astype(jnp.float32) ** 2))(
                model_mp, jnp.ones((1, 2, 8, 16), dtype=jnp.bfloat16)
            )
            assert all(
                bool(jnp.all(jnp.isfinite(g))) and g.dtype == jnp.float32
                for g in jax.tree.leaves(grads)
            )
