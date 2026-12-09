"""Tests for uniform-Cartesian conservation and Eulerian continuity PDE residuals."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, THRESHOLD, unit_roundoff

import opifex.core.physics.losses as physics_losses_mod
import opifex.fields as fields_pkg
import opifex.fields.operations as fields_ops_mod
from opifex.core.physics import (
    ConservationLawEnforcer,
    continuity_residual_loss as core_pkg_continuity,
)
from opifex.core.physics.continuity import (
    BoundaryMode,
    central_difference,
    conservation_residual_loss,
    continuity_residual_loss,
    spatial_divergence,
)
from opifex.fields import Box, CenteredGrid, Extrapolation
from opifex.fields.operations import divergence, gradient, laplacian
from opifex.fields.staggered import divergence as staggered_divergence, StaggeredGrid
from opifex.neural.operators.physics.attention import PhysicsCrossAttention


def _gaussian_advection_2d(
    resolution: int,
    *,
    num_steps: int = 3,
    cfl: float = 0.25,
) -> tuple[jax.Array, jax.Array, float, float]:
    """Sample exact 2D Gaussian advection rho(t, x, y) on [-1.5, 1.5]^2."""
    domain_min = -1.5
    domain_max = 1.5
    cell_size = (domain_max - domain_min) / resolution
    dt = cfl * cell_size
    u0 = 0.5
    v0 = -0.35
    sigma = 0.55

    coords = domain_min + (jnp.arange(resolution, dtype=jnp.float64) + 0.5) * cell_size
    xx, yy = jnp.meshgrid(coords, coords, indexing="ij")
    times = jnp.arange(num_steps, dtype=jnp.float64) * dt

    dx = xx[None, :, :] - u0 * times[:, None, None]
    dy = yy[None, :, :] - v0 * times[:, None, None]
    density = jnp.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
    vel_x = jnp.full_like(density, u0)
    vel_y = jnp.full_like(density, v0)
    velocity = jnp.stack([vel_x, vel_y], axis=-1)
    return density, velocity, dt, cell_size


def _gaussian_leading_truncation_rms(
    resolution: int, *, num_steps: int = 3, cfl: float = 0.25
) -> float:
    """Analytical O(h^2 + dt^2) midpoint/central truncation RMS on interior cells.

    For rho(t, x, y) advected at constant (u0, v0),
    T_2 = -(dt^2 / 12) d_t^3 rho + (h^2 / 6) (u0 d_x^3 rho + v0 d_y^3 rho)
    evaluated at time midpoints (t_k + dt / 2) on interior cell centers.
    """
    domain_min = -1.5
    domain_max = 1.5
    h = (domain_max - domain_min) / resolution
    dt = cfl * h
    u0 = 0.5
    v0 = -0.35
    sigma = 0.55

    def rho_point(t: jax.Array, x: jax.Array, y: jax.Array) -> jax.Array:
        dx = x - u0 * t
        dy = y - v0 * t
        return jnp.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))

    d3_t = jax.grad(jax.grad(jax.grad(rho_point, argnums=0), argnums=0), argnums=0)
    d3_x = jax.grad(jax.grad(jax.grad(rho_point, argnums=1), argnums=1), argnums=1)
    d3_y = jax.grad(jax.grad(jax.grad(rho_point, argnums=2), argnums=2), argnums=2)

    def t2_point(t: jax.Array, x: jax.Array, y: jax.Array) -> jax.Array:
        return -(dt * dt / 12.0) * d3_t(t, x, y) + (h * h / 6.0) * (
            u0 * d3_x(t, x, y) + v0 * d3_y(t, x, y)
        )

    coords = domain_min + (jnp.arange(1, resolution - 1, dtype=jnp.float64) + 0.5) * h
    xx, yy = jnp.meshgrid(coords, coords, indexing="ij")
    t_mid = (jnp.arange(num_steps - 1, dtype=jnp.float64) + 0.5) * dt
    tt, gx, gy = jnp.meshgrid(t_mid, coords, coords, indexing="ij")
    vals = jax.vmap(t2_point)(tt.reshape(-1), gx.reshape(-1), gy.reshape(-1))
    _ = (xx, yy)
    return math.sqrt(float(jnp.mean(vals * vals)))


def _closed_box_standing_wave_2d(
    resolution: int,
    *,
    cfl: float = 0.25,
) -> tuple[jax.Array, jax.Array, float, float, jax.Array]:
    """Exact 2D closed-box solution on [0, 1]^2 centered at t_mid=0.25 with zero normal wall flux."""
    h = 1.0 / resolution
    dt = cfl * h
    t_mid = 0.25
    xs = (jnp.arange(resolution, dtype=jnp.float64) + 0.5) * h
    xx, yy = jnp.meshgrid(xs, xs, indexing="ij")
    ts = jnp.array([t_mid - 0.5 * dt, t_mid + 0.5 * dt], dtype=jnp.float64)

    cx = jnp.cos(jnp.pi * xx)[None, :, :]
    sx = jnp.sin(jnp.pi * xx)[None, :, :]
    cy = jnp.cos(jnp.pi * yy)[None, :, :]
    sy = jnp.sin(jnp.pi * yy)[None, :, :]
    ct = jnp.cos(jnp.pi * ts)[:, None, None]
    st = jnp.sin(jnp.pi * ts)[:, None, None]

    rho = 2.0 + 0.3 * cx * cy * ct
    fx = 0.15 * sx * cy * st
    fy = 0.15 * cx * sy * st
    velocity = jnp.stack([fx / rho, fy / rho], axis=-1)

    sinc_dt = math.sin(0.5 * math.pi * dt) / (0.5 * math.pi * dt)
    sinc_h = math.sin(math.pi * h) / (math.pi * h)
    bracket = math.cos(0.5 * math.pi * dt) * sinc_h - sinc_dt
    exact_disc_res = (
        0.3
        * math.pi
        * jnp.cos(jnp.pi * xx)
        * jnp.cos(jnp.pi * yy)
        * math.sin(math.pi * t_mid)
        * bracket
    )
    return rho, velocity, dt, h, exact_disc_res


class TestContinuityResidualExportsAndValidation:
    """Single canonical public export path, dtype handling, and precondition checks."""

    def test_single_canonical_public_export_path(self) -> None:
        """opifex.core.physics owns continuity_residual_loss without duplicate re-exports."""
        assert continuity_residual_loss is core_pkg_continuity
        assert "continuity_residual_loss" not in fields_pkg.__all__
        assert "continuity_residual_loss" not in fields_ops_mod.__all__
        assert "continuity_residual_loss" not in physics_losses_mod.__all__

    def test_weakly_typed_float64_bfloat16_numpy_scalars_and_lists_preserve_dtypes(self) -> None:
        """bfloat16, weakly typed float64, NumPy scalar spacings, and lists keep expected dtypes."""
        bf_vals = jnp.ones((4,), dtype=jnp.bfloat16)
        assert central_difference(bf_vals, axis=0, spacing=0.5).dtype == jnp.bfloat16
        bf_field = jnp.zeros((4, 4, 2), dtype=jnp.bfloat16)
        assert spatial_divergence(bf_field, cell_sizes=np.float32(0.5)).dtype == jnp.bfloat16
        bf_rho = jnp.ones((2, 4, 4), dtype=jnp.bfloat16)
        bf_vel = jnp.zeros((2, 4, 4, 2), dtype=jnp.bfloat16)
        assert (
            continuity_residual_loss(
                bf_rho,
                bf_vel,
                dt=np.float64(0.1),
                cell_sizes=np.float32(0.5),
            ).dtype
            == jnp.bfloat16
        )

        list_rho: Any = [[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]]
        list_vel: Any = [[[[0.0], [0.0], [0.0]], [[0.0], [0.0], [0.0]]]]
        out_f32 = continuity_residual_loss(list_rho, list_vel, dt=0.1, cell_sizes=0.5)
        assert out_f32.dtype == jnp.float32
        assert float(out_f32) == 0.0

        with jax.enable_x64(True):
            out_list_64 = continuity_residual_loss(list_rho, list_vel, dt=0.1, cell_sizes=0.5)
            assert out_list_64.dtype == jnp.float64

            # Weakly typed float64 expression: lo + (jnp.arange(n) + 0.5) * h
            n = 16
            h = 1.0 / n
            weak_x = 0.0 + (jnp.arange(n) + 0.5) * h
            assert weak_x.aval.weak_type is True
            weak_rho = jnp.stack([weak_x, weak_x], axis=0)
            weak_vel = jnp.zeros((2, n, 1))
            out_weak_64 = continuity_residual_loss(
                weak_rho, weak_vel, dt=0.1, cell_sizes=np.float64(h)
            )
            assert out_weak_64.dtype == jnp.float64

            # Strongly typed float32 inputs stay float32 under x64
            strong_rho_32 = jnp.ones((2, 8), dtype=jnp.float32)
            strong_vel_32 = jnp.zeros((2, 8, 1), dtype=jnp.float32)
            out_strong_32 = continuity_residual_loss(
                strong_rho_32, strong_vel_32, dt=0.1, cell_sizes=0.25
            )
            assert out_strong_32.dtype == jnp.float32

    def test_invalid_hyperparameters_and_shapes_raise_value_error(self) -> None:
        """Non-positive dt/cell_sizes, bad axis_signs, and shape mismatches fail fast."""
        rho = jnp.ones((2, 3, 6, 6))
        vel = jnp.zeros((2, 3, 6, 6, 2))

        with pytest.raises(ValueError, match="dt"):
            continuity_residual_loss(rho, vel, dt=0.0, cell_sizes=0.5)

        with pytest.raises(ValueError, match="cell_sizes"):
            continuity_residual_loss(rho, vel, dt=0.1, cell_sizes=-0.5)

        with pytest.raises(ValueError, match="cell_sizes"):
            continuity_residual_loss(rho, vel, dt=0.1, cell_sizes=(0.5, 0.5, 0.5))

        with pytest.raises(ValueError, match="axis_signs"):
            continuity_residual_loss(rho, vel, dt=0.1, cell_sizes=0.5, axis_signs=(1.0, 0.0))

        with pytest.raises(ValueError, match="boundary"):
            continuity_residual_loss(
                rho,
                vel,
                dt=0.1,
                cell_sizes=0.5,
                boundary="dirichlet",  # type: ignore[arg-type]
            )

        with pytest.raises(ValueError, match="time_discretization"):
            continuity_residual_loss(
                rho,
                vel,
                dt=0.1,
                cell_sizes=0.5,
                time_discretization="backward",  # type: ignore[arg-type]
            )

        with pytest.raises(ValueError, match="shape"):
            continuity_residual_loss(rho, jnp.zeros((2, 3, 5, 6, 2)), dt=0.1, cell_sizes=0.5)

        with pytest.raises(ValueError, match="interior"):
            continuity_residual_loss(
                jnp.ones((3, 2, 2)),
                jnp.zeros((3, 2, 2, 2)),
                dt=0.1,
                cell_sizes=0.5,
                boundary="interior",
            )


class TestContinuityResidualNumerics:
    """Analytical truncation verification, no-flux wall convergence, and JAX transforms."""

    def test_second_order_convergence_matches_analytical_leading_taylor_term(self) -> None:
        """Interior midpoint residual matches analytical O(h^2) Taylor term with O(h^4) remainder."""
        with jax.enable_x64(True):
            resolutions = [16, 32, 64]
            rms_errors: list[float] = []
            t2_norms: list[float] = []
            remainders: list[float] = []
            for res in resolutions:
                rho, vel, dt, h = _gaussian_advection_2d(res)
                mse = continuity_residual_loss(
                    rho,
                    vel,
                    dt=dt,
                    cell_sizes=h,
                    boundary="interior",
                    time_discretization="midpoint",
                )
                err = math.sqrt(float(mse))
                t2 = _gaussian_leading_truncation_rms(res)
                rms_errors.append(err)
                t2_norms.append(t2)
                remainders.append(abs(err - t2))

            # Roy (2005, J. Comput. Phys. 205, p. 136) 1% rounding-floor admission at 16 * N_finest.
            rho_fine, vel_fine, dt_fine, h_fine = _gaussian_advection_2d(16 * resolutions[-1])
            floor_rms = math.sqrt(
                float(
                    continuity_residual_loss(
                        rho_fine,
                        vel_fine,
                        dt=dt_fine,
                        cell_sizes=h_fine,
                        boundary="interior",
                        time_discretization="midpoint",
                    )
                )
            )
            for err_n in rms_errors:
                assert 100.0 * floor_rms < err_n

            # Derived convergence rate check: |e(h) - ||T_2(h)||| is the O(h^4) Taylor remainder,
            # which must shrink by ~16x per halving, and the observed log2 rate must match the
            # analytical leading-term rate within the measured O(h^4) remainder + rounding bar.
            assert remainders[1] < 0.1 * remainders[0]
            assert remainders[2] < 0.1 * remainders[1]
            for idx in range(len(resolutions) - 1):
                observed_rate = math.log2(rms_errors[idx] / rms_errors[idx + 1])
                leading_rate = math.log2(t2_norms[idx] / t2_norms[idx + 1])
                taylor_bar = (
                    remainders[idx] / t2_norms[idx] + remainders[idx + 1] / t2_norms[idx + 1]
                ) / math.log(2.0)
                round_bar = (
                    floor_rms / rms_errors[idx] + floor_rms / rms_errors[idx + 1]
                ) / math.log(2.0)
                assert abs(observed_rate - leading_rate) <= taylor_bar + round_bar

    def test_no_flux_boundary_matches_closed_form_discrete_residual_and_converges_order_two(
        self,
    ) -> None:
        """Odd-reflected no_flux boundary reproduces exact Fourier stencil and order-2 wall convergence."""
        with jax.enable_x64(True):
            resolutions = [32, 64, 128]
            measured_rms: list[float] = []
            exact_rms: list[float] = []
            for res in resolutions:
                rho, vel, dt, h, exact_res = _closed_box_standing_wave_2d(res)
                mse = continuity_residual_loss(
                    rho,
                    vel,
                    dt=dt,
                    cell_sizes=h,
                    boundary="no_flux",
                    time_discretization="midpoint",
                )
                exact_mse = jnp.mean(exact_res * exact_res)
                # Condition number of (rho_{t+1} - rho_t)/dt + div(F) wrt cancellation at step h:
                kappa = float(jnp.max(jnp.abs(rho))) / (dt * max(float(jnp.sqrt(exact_mse)), 1e-30))
                assert_forward_error(
                    np.asarray(mse),
                    np.asarray(exact_mse),
                    condition=2.0 * kappa,
                    what=f"no_flux closed-box exact discrete MSE at N={res}",
                )
                measured_rms.append(math.sqrt(float(mse)))
                exact_rms.append(math.sqrt(float(exact_mse)))

            u64 = unit_roundoff(np.float64)
            cfl = 0.25
            gamma = (1.0 / 120.0 + (cfl**2) / 48.0 + 7.0 * (cfl**4) / 1920.0) / (
                1.0 / 6.0 + (cfl**2) / 12.0
            )
            for idx in range(len(resolutions) - 1):
                obs_rate = math.log2(measured_rms[idx] / measured_rms[idx + 1])
                ana_rate = math.log2(exact_rms[idx] / exact_rms[idx + 1])
                h_coarse = 1.0 / resolutions[idx]
                # Exact O(h^2) Taylor rate deviation of cos(pi*c*h/2)*sinc(pi*h) - sinc(pi*c*h/2):
                taylor_rate_bound = (0.75 * (math.pi**2) * gamma * (h_coarse**2)) / (
                    (1.0 - (math.pi**2) * gamma * (h_coarse**2)) * math.log(2.0)
                )
                assert abs(ana_rate - 2.0) <= taylor_rate_bound
                round_bar = (
                    THRESHOLD * (1.0 / (h_coarse * measured_rms[idx + 1])) * u64 / math.log(2.0)
                )
                assert abs(obs_rate - ana_rate) <= round_bar

    def test_axis_signs_cartesian_reflection_invariance(self) -> None:
        """Flipping Cartesian grid axes with axis_signs=(-1, -1) preserves the PDE residual to 30 * u."""
        with jax.enable_x64(True):
            rho, vel, dt, h = _gaussian_advection_2d(40)
            ref = continuity_residual_loss(
                rho,
                vel,
                dt=dt,
                cell_sizes=(h, h),
                axis_signs=(1.0, 1.0),
                boundary="interior",
            )
            rho_bev = jnp.flip(jnp.flip(rho, axis=-2), axis=-1)
            vel_bev = jnp.flip(jnp.flip(vel, axis=-3), axis=-2)
            flipped = continuity_residual_loss(
                rho_bev,
                vel_bev,
                dt=dt,
                cell_sizes=(h, h),
                axis_signs=(-1.0, -1.0),
                boundary="interior",
            )

        assert_forward_error(
            np.asarray(flipped),
            np.asarray(ref),
            condition=1.0,
            what="Cartesian axis_signs=(-1, -1) reflection invariance",
        )

    def test_3d_periodic_jit_vmap_over_varying_dt_and_grad(self) -> None:
        """3D continuity residual supports periodic boundary, jit, vmap over traced dt, and grad."""
        key_rho, key_vel = jax.random.split(jax.random.key(31))
        rho = jax.random.uniform(key_rho, (3, 4, 8, 8, 8), minval=0.2, maxval=1.2)
        vel = 0.3 * jax.random.normal(key_vel, (3, 4, 8, 8, 8, 3))
        dts = jnp.array([0.05, 0.10, 0.20], dtype=jnp.float32)

        vmapped_dt = jax.jit(
            jax.vmap(
                lambda r, v, step_dt: continuity_residual_loss(
                    r,
                    v,
                    dt=step_dt,
                    cell_sizes=(0.5, 0.4, 0.25),
                    axis_signs=(1.0, -1.0, 1.0),
                    boundary="periodic",
                )
            )
        )(rho, vel, dts)
        separate_dt = jnp.stack(
            [
                continuity_residual_loss(
                    rho[idx],
                    vel[idx],
                    dt=float(dts[idx]),
                    cell_sizes=(0.5, 0.4, 0.25),
                    axis_signs=(1.0, -1.0, 1.0),
                    boundary="periodic",
                )
                for idx in range(3)
            ]
        )
        assert_forward_error(
            np.asarray(vmapped_dt),
            np.asarray(separate_dt),
            condition=1.0,
            what="3D vmap over varying traced dt",
        )

        grad_rho, grad_vel = jax.grad(
            lambda r, v: continuity_residual_loss(
                r,
                v,
                dt=0.1,
                cell_sizes=(0.5, 0.4, 0.25),
                boundary="interior",
                time_discretization="forward",
            ),
            argnums=(0, 1),
        )(rho, vel)
        assert float(jnp.linalg.norm(grad_rho)) > 0.0
        assert float(jnp.linalg.norm(grad_vel)) > 0.0

    def test_jit_with_python_scalars_across_all_boundaries_and_consumers(self) -> None:
        """jax.jit / nnx.jit compile cleanly when Python float dt, cell_sizes, and spacing are passed."""
        rho = jnp.ones((3, 5, 5), dtype=jnp.float32)
        vel = jnp.full((3, 5, 5, 2), 0.25, dtype=jnp.float32)
        modes: tuple[BoundaryMode, ...] = ("interior", "periodic", "no_flux", "neumann", "zero")
        for mode in modes:

            def _eval_mode(
                r: jax.Array,
                v: jax.Array,
                b: BoundaryMode = mode,
            ) -> jax.Array:
                return continuity_residual_loss(r, v, dt=0.1, cell_sizes=0.5, boundary=b)

            val = jax.jit(_eval_mode)(rho, vel)
            assert jnp.isfinite(val)

        flux = jnp.ones((2, 8, 3), dtype=jnp.float32)
        cons_val = jax.jit(lambda f: conservation_residual_loss(f, spatial_axis=1, spacing=1.0))(
            flux
        )
        assert float(cons_val) == 0.0

        cross_attn = PhysicsCrossAttention(
            embed_dim=8,
            num_heads=2,
            physics_constraints=["mass"],
            num_physics_systems=1,
            rngs=nnx.Rngs(0),
        )

        @nnx.jit
        def run_cross(mod: PhysicsCrossAttention, inp: jax.Array) -> jax.Array:
            _, c_loss = mod.forward_with_conservation(inp)
            return c_loss

        assert jnp.isfinite(run_cross(cross_attn, jnp.ones((2, 6, 8), dtype=jnp.float32)))

        enforcer = ConservationLawEnforcer(["mass"], tolerance=1e-6)
        grid_res = jax.jit(
            lambda v: enforcer.compute_residual("mass", v, cell_sizes=0.5, boundary="interior")
        )(jnp.ones((5, 5, 2), dtype=jnp.float32))
        assert float(grid_res) == 0.0

        with pytest.raises(ValueError, match="missing a leading time axis"):
            continuity_residual_loss(
                jnp.ones((8, 8)), jnp.ones((8, 8, 2)), dt=0.1, cell_sizes=0.125
            )

    def test_centered_and_staggered_grid_operators_preserve_float32_and_float64_under_x64(
        self,
    ) -> None:
        """CenteredGrid and StaggeredGrid keep explicit float32 and float64 dtypes under x64."""
        with jax.enable_x64(True):
            box = Box(lower=(0.0, 0.0), upper=(1.0, 2.0))

            # Explicit float32 grids inside x64.
            scalar32 = CenteredGrid(jnp.ones((8, 8), dtype=jnp.float32), box, Extrapolation.NEUMANN)
            vec32 = CenteredGrid(jnp.ones((8, 8, 2), dtype=jnp.float32), box, Extrapolation.NEUMANN)
            assert scalar32.dx.dtype == jnp.float32
            assert gradient(scalar32).values.dtype == jnp.float32
            assert laplacian(scalar32).values.dtype == jnp.float32
            assert divergence(vec32).values.dtype == jnp.float32

            stag32 = StaggeredGrid(
                (
                    jnp.zeros((8, 8), dtype=jnp.float32),
                    jnp.zeros((8, 8), dtype=jnp.float32),
                ),
                box,
                Extrapolation.PERIODIC,
                (8, 8),
            )
            assert stag32.dx.dtype == jnp.float32
            assert staggered_divergence(stag32).dtype == jnp.float32

            stag64 = StaggeredGrid.zeros((8, 8), box, Extrapolation.PERIODIC)
            assert stag64.dx.dtype == jnp.float64
            assert staggered_divergence(stag64).dtype == jnp.float64

            coords = CenteredGrid(jnp.zeros((16, 16), dtype=jnp.float64), box).cell_centers()
            vec64 = jnp.stack([3.0 * coords[..., 0], -1.25 * coords[..., 1]], axis=-1)
            grid64 = CenteredGrid(vec64, box, Extrapolation.NEUMANN)
            div64 = divergence(grid64)
            assert div64.values.dtype == jnp.float64
            interior = div64.values[2:-2, 2:-2]
            expected = jnp.full_like(interior, 1.75)

        assert_forward_error(
            np.asarray(interior),
            np.asarray(expected),
            condition=3.0 / 1.75,
            what="float64 CenteredGrid divergence",
        )
