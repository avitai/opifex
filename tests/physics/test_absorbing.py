"""Tests for Cerjan/telegrapher sponges and clean-room CFS-PML absorbing boundaries."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest
from substrax.testing.accuracy import assert_forward_error

from opifex.physics import (
    BoundaryFace,
    build_cfs_pml_coefficients,
    cerjan_sponge_profile,
    cfs_pml_scaled_derivative,
    cfs_pml_update_memory,
    CFSPMLCoefficients,
    CFSPMLConfig,
    telegrapher_sponge_profile,
)


class TestSpongeProfiles:
    """Verify Cerjan Gaussian taper and 2nd-order telegrapher damping profiles."""

    def test_cerjan_sponge_interior_symmetry_free_surface_and_strict_dtype(self) -> None:
        """Cerjan profile is 1 in interior, strictly < 1 in rim, and honors free_surface_faces."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            taper = cerjan_sponge_profile((24, 24), width=6, decay=0.015, dtype=jnp.float64)
            assert taper.shape == (24, 24)
            assert taper.dtype == jnp.float64
            # Interior is identically 1.0.
            assert bool(jnp.array_equal(taper[6:18, 6:18], jnp.ones((12, 12), dtype=jnp.float64)))
            # Corner at (0, 0) has q_x = q_z = 1 -> exp(-2 * (0.015 * 6)^2).
            expected_corner = math.exp(-2.0 * (0.015 * 6.0) ** 2)
            assert_forward_error(
                taper[0, 0],
                jnp.asarray(expected_corner, dtype=jnp.float64),
                condition=2.0,
                what="Cerjan corner value",
            )
            # Symmetric across both axes.
            assert bool(jnp.array_equal(taper, taper[::-1, :]))
            assert bool(jnp.array_equal(taper, taper[:, ::-1]))

            # Free top surface (axis=1, side=-1): z=0 interior in x has taper == 1.0,
            # while damped z=-1 edge at x=12 (q_x=0, q_z=1) equals exp(-(decay * width)^2).
            expected_edge = math.exp(-((0.015 * 6.0) ** 2))
            free = cerjan_sponge_profile(
                (24, 24),
                width=6,
                decay=0.015,
                free_surface_faces=(BoundaryFace(1, -1),),
                dtype=jnp.float64,
            )
            assert bool(jnp.array_equal(free[6:18, 0], jnp.ones((12,), dtype=jnp.float64)))
            assert_forward_error(
                free[12, -1],
                jnp.asarray(expected_edge, dtype=jnp.float64),
                condition=1.0,
                what="Cerjan free-low damped z=-1 edge",
            )

            # Free high-index surface (axis=1, side=1): z=-1 interior in x has taper == 1.0,
            # while damped z=0 edge at x=12 (q_x=0, q_z=1) equals exp(-(decay * width)^2).
            free_hi = cerjan_sponge_profile(
                (24, 24),
                width=6,
                decay=0.015,
                free_surface_faces=(BoundaryFace(1, 1),),
                dtype=jnp.float64,
            )
            assert bool(jnp.array_equal(free_hi[6:18, -1], jnp.ones((12,), dtype=jnp.float64)))
            assert_forward_error(
                free_hi[12, 0],
                jnp.asarray(expected_edge, dtype=jnp.float64),
                condition=1.0,
                what="Cerjan free-high damped z=0 edge",
            )

            # Both faces of axis 1 free: z contributes no damping, matching the 1-D x profile.
            free_both = cerjan_sponge_profile(
                (24, 24),
                width=6,
                decay=0.015,
                free_surface_faces=(BoundaryFace(1, -1), BoundaryFace(1, 1)),
                dtype=jnp.float64,
            )
            taper_1d = cerjan_sponge_profile((24,), width=6, decay=0.015, dtype=jnp.float64)
            assert bool(jnp.array_equal(free_both, jnp.broadcast_to(taper_1d[:, None], (24, 24))))
            assert bool(jnp.array_equal(free_both[6:18, :], jnp.ones((12, 24), dtype=jnp.float64)))
            assert_forward_error(
                free_both[0, :],
                jnp.full((24,), expected_edge, dtype=jnp.float64),
                condition=1.0,
                what="Cerjan both-faces-free x=0 edge",
            )

            # width=0 returns exact ones.
            assert bool(
                jnp.array_equal(
                    cerjan_sponge_profile((8, 8), width=0, dtype=jnp.float64),
                    jnp.ones((8, 8), dtype=jnp.float64),
                )
            )

    def test_telegrapher_sponge_matches_quadratic_formula(self) -> None:
        """Telegrapher sponge is 0 in interior, alpha*dt*(qx^2 + qz^2) in rim, and >= 0."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            beta = telegrapher_sponge_profile(
                20, 20, width=5, alpha=12.0, dt=0.002, dtype=jnp.float64
            )
            assert beta.shape == (20, 20)
            assert beta.dtype == jnp.float64
            assert bool(jnp.array_equal(beta[5:15, 5:15], jnp.zeros((10, 10), dtype=jnp.float64)))
            assert_forward_error(
                beta[0, 0],
                jnp.asarray(12.0 * 0.002 * 2.0, dtype=jnp.float64),
                condition=2.0,
                what="telegrapher corner beta",
            )
            assert_forward_error(
                beta[0, 10],
                jnp.asarray(12.0 * 0.002, dtype=jnp.float64),
                condition=2.0,
                what="telegrapher edge beta",
            )
            free = telegrapher_sponge_profile(
                20, 20, width=5, alpha=12.0, dt=0.002, free_surface_top=True, dtype=jnp.float64
            )
            assert bool(jnp.array_equal(free[5:15, 0], jnp.zeros((10,), dtype=jnp.float64)))
            assert float(free[10, -1]) > 0.0


class TestCFSPML:
    """Verify Komatitsch & Martin (2007) CFS-PML coefficients, q=0 hygiene, and scan AD."""

    def test_coefficients_exact_formula_q_zero_guard_and_free_surface(self) -> None:
        """CFS-PML coefficients match Komatitsch & Martin (2007) with zero 0/0 NaNs at q=0."""
        cfg = CFSPMLConfig(
            width=8,
            dx=10.0,
            dz=10.0,
            dt=0.001,
            c_max=2000.0,
            reflection_coeff=1e-5,
            power=2.0,
            kappa_max=2.0,
            alpha_max=15.0,
            free_surface_top=True,
        )
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            coeffs = build_cfs_pml_coefficients(32, 32, cfg, dtype=jnp.float64)
            assert isinstance(coeffs, CFSPMLCoefficients)
            assert coeffs.b_x.shape == (32, 1)
            assert coeffs.b_z.shape == (1, 32)
            assert coeffs.b_x.dtype == jnp.float64

            # Strictly interior cells (dist > width): b == 1, a == 0, inv_kappa == 1.
            assert bool(jnp.array_equal(coeffs.b_x[9:23, 0], jnp.ones((14,), dtype=jnp.float64)))
            assert bool(jnp.array_equal(coeffs.a_x[8:24, 0], jnp.zeros((16,), dtype=jnp.float64)))
            assert bool(
                jnp.array_equal(coeffs.inv_kappa_x[8:24, 0], jnp.ones((16,), dtype=jnp.float64))
            )
            # Interface nodes (dist == width, q == 0): Komatitsch & Martin (2007)
            # abscissa_in_PML >= 0 gives d == 0, kappa == 1, alpha == alpha_max, so
            # b == exp(-alpha_max * dt) and a == 0 identically under eager and jit.
            b_iface = math.exp(-cfg.alpha_max * cfg.dt)
            assert_forward_error(
                coeffs.b_x[8, 0],
                jnp.asarray(b_iface, dtype=jnp.float64),
                condition=2.0,
                what="b(interface dist==width)",
            )
            assert_forward_error(
                coeffs.b_x[23, 0],
                jnp.asarray(b_iface, dtype=jnp.float64),
                condition=2.0,
                what="b(high interface dist==width)",
            )

            # Free top surface at z = 0: b_z == 1, a_z == 0, inv_kappa_z == 1.
            assert float(coeffs.b_z[0, 0]) == 1.0
            assert float(coeffs.a_z[0, 0]) == 0.0
            assert float(coeffs.inv_kappa_z[0, 0]) == 1.0
            assert float(coeffs.a_z[0, -1]) < 0.0

            # Verify outer edge (q = 1) matches closed-form Komatitsch & Martin (2007) formulas.
            thickness = 8.0 * 10.0
            d_max = -(2.0 + 1.0) * 2000.0 * math.log(1e-5) / (2.0 * thickness)
            b_exact = math.exp(-(d_max / 2.0) * 0.001)
            a_exact = (d_max / (2.0 * d_max)) * (b_exact - 1.0)
            assert_forward_error(
                coeffs.b_x[0, 0],
                jnp.asarray(b_exact, dtype=jnp.float64),
                condition=4.0,
                what="b(q=1)",
            )
            assert_forward_error(
                coeffs.a_x[0, 0],
                jnp.asarray(a_exact, dtype=jnp.float64),
                condition=4.0,
                what="a(q=1)",
            )
            assert_forward_error(
                coeffs.inv_kappa_x[0, 0],
                jnp.asarray(0.5, dtype=jnp.float64),
                condition=2.0,
                what="1/kappa(q=1)",
            )

    def test_cfs_pml_scan_reverse_ad_and_wave_reflection_damping(self) -> None:
        """CFS-PML attenuates 1D/2D wave reflections and differentiates cleanly through lax.scan."""
        nx, nz = 48, 48
        dx, dz, dt, c0 = 10.0, 10.0, 0.002, 1500.0
        cfg = CFSPMLConfig(
            width=10,
            dx=dx,
            dz=dz,
            dt=dt,
            c_max=c0,
            reflection_coeff=1e-5,
            power=2.0,
            kappa_max=1.0,
            alpha_max=10.0,
        )

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            coeffs = build_cfs_pml_coefficients(nx, nz, cfg, dtype=jnp.float64)
            # Build a smooth Gaussian pressure pulse at the domain center.
            x = (jnp.arange(nx, dtype=jnp.float64) - nx / 2.0) * dx
            z = (jnp.arange(nz, dtype=jnp.float64) - nz / 2.0) * dz
            p0 = jnp.exp(-((x[:, None] ** 2 + z[None, :] ** 2) / (2.0 * (25.0**2))))

            def _rollout(scale_amp: jax.Array, use_pml: bool) -> tuple[jax.Array, jax.Array]:
                p_init = scale_amp * p0
                vx_init = jnp.zeros((nx, nz), dtype=jnp.float64)
                vz_init = jnp.zeros((nx, nz), dtype=jnp.float64)
                psi_px = jnp.zeros((nx, nz), dtype=jnp.float64)
                psi_pz = jnp.zeros((nx, nz), dtype=jnp.float64)
                psi_vx = jnp.zeros((nx, nz), dtype=jnp.float64)
                psi_vz = jnp.zeros((nx, nz), dtype=jnp.float64)
                c2_dt = jnp.asarray((c0**2) * dt, dtype=jnp.float64)
                dt_arr = jnp.asarray(dt, dtype=jnp.float64)
                inv_dx = jnp.asarray(1.0 / dx, dtype=jnp.float64)
                inv_dz = jnp.asarray(1.0 / dz, dtype=jnp.float64)

                def _step(carry, _):
                    p, vx, vz, p_px, p_pz, p_vx, p_vz = carry
                    # Forward finite differences with zero Dirichlet edge.
                    dp_dx = jnp.concatenate(
                        [(p[1:, :] - p[:-1, :]) * inv_dx, jnp.zeros((1, nz), dtype=jnp.float64)],
                        axis=0,
                    )
                    dp_dz = jnp.concatenate(
                        [(p[:, 1:] - p[:, :-1]) * inv_dz, jnp.zeros((nx, 1), dtype=jnp.float64)],
                        axis=1,
                    )
                    if use_pml:
                        p_px = cfs_pml_update_memory(p_px, dp_dx, coeffs.b_x, coeffs.a_x)
                        p_pz = cfs_pml_update_memory(p_pz, dp_dz, coeffs.b_z, coeffs.a_z)
                        dp_dx = cfs_pml_scaled_derivative(dp_dx, p_px, coeffs.inv_kappa_x)
                        dp_dz = cfs_pml_scaled_derivative(dp_dz, p_pz, coeffs.inv_kappa_z)
                    vx = vx - dt_arr * dp_dx
                    vz = vz - dt_arr * dp_dz

                    dvx_dx = jnp.concatenate(
                        [jnp.zeros((1, nz), dtype=jnp.float64), (vx[1:, :] - vx[:-1, :]) * inv_dx],
                        axis=0,
                    )
                    dvz_dz = jnp.concatenate(
                        [jnp.zeros((nx, 1), dtype=jnp.float64), (vz[:, 1:] - vz[:, :-1]) * inv_dz],
                        axis=1,
                    )
                    if use_pml:
                        p_vx = cfs_pml_update_memory(p_vx, dvx_dx, coeffs.b_x, coeffs.a_x)
                        p_vz = cfs_pml_update_memory(p_vz, dvz_dz, coeffs.b_z, coeffs.a_z)
                        dvx_dx = cfs_pml_scaled_derivative(dvx_dx, p_vx, coeffs.inv_kappa_x)
                        dvz_dz = cfs_pml_scaled_derivative(dvz_dz, p_vz, coeffs.inv_kappa_z)
                    p = p - c2_dt * (dvx_dx + dvz_dz)
                    return (p, vx, vz, p_px, p_pz, p_vx, p_vz), None

                final, _ = jax.lax.scan(
                    _step,
                    (p_init, vx_init, vz_init, psi_px, psi_pz, psi_vx, psi_vz),
                    None,
                    length=160,
                )
                p_final = final[0]
                interior_energy = jnp.sum(p_final[10:38, 10:38] ** 2)
                return interior_energy, p_final

            e_pml, _ = jax.jit(lambda s: _rollout(s, True))(jnp.asarray(1.0, dtype=jnp.float64))
            e_nopml, _ = jax.jit(lambda s: _rollout(s, False))(jnp.asarray(1.0, dtype=jnp.float64))
            # After the outgoing wave crosses the boundary, CFS-PML absorbs > 95% of interior energy.
            assert float(e_pml) < 0.05 * float(e_nopml), (
                f"Expected CFS-PML to absorb outgoing wave energy: e_pml={e_pml}, e_nopml={e_nopml}"
            )

            # Exact reverse-mode AD w.r.t. initial amplitude: E(s) = s^2 * E(1) => dE/ds = 2*s*E(1).
            grad_s = jax.jit(jax.grad(lambda s: _rollout(s, True)[0]))(
                jnp.asarray(1.5, dtype=jnp.float64)
            )
            assert_forward_error(
                grad_s,
                jnp.asarray(2.0 * 1.5, dtype=jnp.float64) * e_pml,
                condition=20.0,
                what="CFS-PML reverse-mode AD through lax.scan",
            )

    def test_validation_errors(self) -> None:
        """Invalid sponge or CFS-PML parameters fail fast with ValueError."""
        with pytest.raises(ValueError, match="shape"):
            cerjan_sponge_profile((), width=2)
        with pytest.raises(ValueError, match="width"):
            cerjan_sponge_profile((8, 8), width=-1)
        with pytest.raises(ValueError, match="decay"):
            cerjan_sponge_profile((8, 8), width=2, decay=-0.1)
        with pytest.raises(ValueError, match="free_surface_faces"):
            cerjan_sponge_profile((8, 8), width=2, free_surface_faces=(BoundaryFace(3, -1),))
        with pytest.raises(TypeError, match="free_surface_faces"):
            cerjan_sponge_profile((8, 8), width=2, free_surface_faces=(1,))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dt"):
            telegrapher_sponge_profile(8, 8, width=2, alpha=1.0, dt=0.0)
        with pytest.raises(ValueError, match="width"):
            CFSPMLConfig(width=0, dx=1.0, dz=1.0, dt=0.1, c_max=1.0)
        with pytest.raises(ValueError, match="reflection_coeff"):
            CFSPMLConfig(width=4, dx=1.0, dz=1.0, dt=0.1, c_max=1.0, reflection_coeff=1.0)
        with pytest.raises(ValueError, match="kappa_max"):
            CFSPMLConfig(width=4, dx=1.0, dz=1.0, dt=0.1, c_max=1.0, kappa_max=0.5)
        cfg = CFSPMLConfig(width=4, dx=1.0, dz=1.0, dt=0.1, c_max=1.0)
        with pytest.raises(ValueError, match="nx and nz"):
            build_cfs_pml_coefficients(0, 8, cfg)

    def test_float16_ultrasonic_cfs_pml_and_large_cerjan_stay_nan_free(self) -> None:
        """Fine ultrasonic CFS-PML and steep Cerjan sponges remain finite in float16 under debug_nans."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            cfg = CFSPMLConfig(width=10, dx=0.01, dz=0.01, dt=1e-6, c_max=3000.0)
            coeffs = build_cfs_pml_coefficients(32, 32, cfg, dtype=jnp.float16)
            assert bool(jnp.all(jnp.isfinite(coeffs.b_x)))
            assert bool(jnp.all(jnp.isfinite(coeffs.a_x)))
            assert bool(jnp.array_equal(coeffs.b_x[10:22, 0], jnp.ones((12,), dtype=jnp.float16)))
            assert bool(jnp.array_equal(coeffs.a_x[10:22, 0], jnp.zeros((12,), dtype=jnp.float16)))

            taper = cerjan_sponge_profile((64, 64), width=30, decay=10.0, dtype=jnp.float16)
            assert bool(jnp.all(jnp.isfinite(taper)))
            assert bool(jnp.array_equal(taper[30:34, 30:34], jnp.ones((4, 4), dtype=jnp.float16)))

    @pytest.mark.parametrize("width", [5, 6, 7, 12, 24])
    def test_cfs_pml_coefficients_eager_and_jit_agree(self, width: int) -> None:
        """Eager and JIT CFS-PML coefficients agree on CPU within derived rounding bound."""
        cfg = CFSPMLConfig(
            width=width,
            dx=10.0,
            dz=10.0,
            dt=0.002,
            c_max=1500.0,
            kappa_max=1.5,
            alpha_max=15.0,
        )
        thickness = float(cfg.width) * cfg.dx
        d_dt_max = (
            -(cfg.power + 1.0)
            * cfg.c_max
            * math.log(cfg.reflection_coeff)
            * cfg.dt
            / (2.0 * thickness)
        )
        rate_max = d_dt_max / cfg.kappa_max + cfg.alpha_max * cfg.dt
        eps64 = float(jnp.finfo(jnp.float64).eps)
        bound = (1.0 + cfg.power + rate_max) * eps64

        cpu_dev = jax.devices("cpu")[0]
        with (
            jax.default_device(cpu_dev),
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
        ):
            eager = build_cfs_pml_coefficients(48, 48, cfg, dtype=jnp.float64)
            compiled = jax.jit(lambda: build_cfs_pml_coefficients(48, 48, cfg, dtype=jnp.float64))()
            for leaf_e, leaf_j in zip(
                jax.tree.leaves(eager), jax.tree.leaves(compiled), strict=True
            ):
                assert float(jnp.max(jnp.abs(leaf_e - leaf_j))) <= bound
            # Interface node (when PML rims do not overlap) has b == exp(-alpha_max * dt) and a == 0.
            if 2 * width < 48:
                b_iface = math.exp(-cfg.alpha_max * cfg.dt)
                assert abs(float(eager.b_x[width, 0]) - b_iface) <= bound
                assert abs(float(compiled.b_x[width, 0]) - b_iface) <= bound
                assert float(eager.a_x[width, 0]) == 0.0
                assert float(compiled.a_x[width, 0]) == 0.0
