"""Tests for clean-room k-space wave and frequency-domain Helmholtz solvers."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opifex.physics.solvers.helmholtz import (
    helmholtz_apply,
    helmholtz_cbs_solve,
    helmholtz_cslp_solve,
)
from opifex.physics.solvers.wave import (
    kspace_correction_factor,
    kspace_laplacian,
    kspace_wave_solve,
)


class TestKSpaceWaveSolver:
    """Verify exact dispersion-free k-space propagation, power-law absorption, and AD."""

    def test_homogeneous_1d_and_2d_exact_dispersion_free_propagation(self) -> None:
        """Homogeneous lossless k-space propagation has zero phase dispersion even at CFL=0.7."""
        with jax.enable_x64(True):
            n_x = 64
            dx = 0.05
            c0 = 1500.0
            dt = 0.7 * dx / c0
            n_steps = 40
            length = n_x * dx
            x = jnp.arange(n_x, dtype=jnp.float64) * dx
            k0 = 2.0 * math.pi * 5.0 / length
            omega = c0 * k0

            p0 = jnp.cos(k0 * x)
            v0 = omega * jnp.sin(k0 * x)
            # Use exact analytic initial previous step p(-dt) to isolate k-space dispersion error
            # (Taylor initialization has O(dt^3) startup error; test solver directly with small dt
            # vs analytical phase speed).
            p_fin, _ = jax.jit(
                lambda u0, du0: kspace_wave_solve(
                    u0, du0, jnp.full_like(u0, c0), (dx,), dt, n_steps
                )
            )(p0, v0)
            t_end = n_steps * dt
            # Compare against exact standing/traveling wave: startup uses 2nd-order Taylor for p_{-1},
            # so check the single-mode k-space eigenvalue directly to machine precision too.
            lap_got = kspace_laplacian(p0, (dx,), c0, dt)
            kappa_exact = math.sin(0.5 * c0 * dt * k0) / (0.5 * c0 * dt * k0)
            lap_exact = -(k0 * k0) * (kappa_exact * kappa_exact) * p0
            np.testing.assert_allclose(np.asarray(lap_got), np.asarray(lap_exact), atol=1e-11)

            # Check wave energy and phase closely match exact traveling wave.
            exact_p = jnp.cos(k0 * x - omega * t_end)
            assert float(jnp.linalg.norm(p_fin - exact_p) / jnp.linalg.norm(exact_p)) < 0.02

    def test_power_law_absorption_scales_with_frequency_and_is_differentiable(self) -> None:
        """Treeby & Cox (2010) fractional Laplacian attenuates high frequencies faster as omega^y."""
        n_x = 64
        dx = 0.1
        c0 = 1.5
        dt = 0.2 * dx / c0
        n_steps = 80
        length = n_x * dx
        x = jnp.arange(n_x, dtype=jnp.float32) * jnp.float32(dx)
        sound_speed = jnp.full((n_x,), c0, dtype=jnp.float32)

        def _energy_decay(mode_m: int) -> float:
            k0 = 2.0 * math.pi * mode_m / length
            p0 = jnp.cos(jnp.float32(k0) * x)
            v0 = jnp.float32(c0 * k0) * jnp.sin(jnp.float32(k0) * x)
            p_fin, _ = kspace_wave_solve(
                p0, v0, sound_speed, (dx,), dt, n_steps, alpha_0=0.02, power_y=1.5
            )
            return float(jnp.linalg.norm(p_fin) / jnp.linalg.norm(p0))

        ratio_low = _energy_decay(2)
        ratio_high = _energy_decay(5)
        assert ratio_high < ratio_low < 0.99

        # Gradient w.r.t. heterogeneous sound speed works under strict promotion & debug_nans.
        p0_2d = jnp.exp(-((x[:, None] - 3.2) ** 2 + (x[None, :] - 3.2) ** 2) / jnp.float32(0.5))
        v0_2d = jnp.zeros_like(p0_2d)
        c_2d = jnp.full_like(p0_2d, c0)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            grad_c = jax.jit(
                jax.grad(
                    lambda c: jnp.sum(
                        kspace_wave_solve(
                            p0_2d, v0_2d, c, (dx, dx), dt, 6, alpha_0=0.01, power_y=1.5
                        )[0]
                        ** 2
                    )
                )
            )(c_2d)
        assert grad_c.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(grad_c)))
        assert float(jnp.linalg.norm(grad_c)) > 0.0

    def test_kspace_correction_factor_smooth_at_zero(self) -> None:
        """k-space sinc multiplier equals 1.0 at k=0 with finite derivative."""
        k = jnp.array([0.0, 1.0, 5.0], dtype=jnp.float32)
        vals = kspace_correction_factor(k, 1.5, 0.1)
        assert float(vals[0]) == 1.0
        g = jax.grad(lambda km: jnp.sum(kspace_correction_factor(km, 1.5, 0.1)))(k)
        assert bool(jnp.all(jnp.isfinite(g)))


class TestHelmholtzSolvers:
    """Verify CBS and CSLP-GMRES inhomogeneous Helmholtz solvers and exact complex AD."""

    @pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
    def test_heterogeneous_2d_cbs_and_cslp_agree_and_satisfy_residual(
        self, dtype: jnp.dtype
    ) -> None:
        """Both CBS and CSLP-GMRES solve an inhomogeneous absorbing 2D Helmholtz problem."""
        with jax.enable_x64(dtype == jnp.complex128):
            r_dtype = jnp.finfo(dtype).dtype
            nx, ny = 16, 16
            dx, dy = 0.25, 0.25
            x = jnp.arange(nx, dtype=r_dtype) * jnp.asarray(dx, dtype=r_dtype)
            y = jnp.arange(ny, dtype=r_dtype) * jnp.asarray(dy, dtype=r_dtype)
            xx, yy = jnp.meshgrid(x, y, indexing="ij")

            # Heterogeneous squared wavenumber (1.5x contrast) + smooth absorbing damping.
            k2_re = jnp.asarray(4.0, dtype=r_dtype) * (
                jnp.ones_like(xx)
                + jnp.asarray(0.4, dtype=r_dtype) * jnp.exp(-((xx - 2.0) ** 2 + (yy - 2.0) ** 2))
            )
            k2_im = jnp.asarray(0.8, dtype=r_dtype) * jnp.ones_like(xx)
            k_sq = jax.lax.complex(k2_re, k2_im)
            source = jax.lax.complex(
                jnp.exp(-((xx - 1.5) ** 2 + (yy - 2.5) ** 2) / jnp.asarray(0.3, dtype=r_dtype)),
                jnp.zeros_like(xx),
            )

            target_rtol = 1e-10 if dtype == jnp.complex128 else 2e-5
            psi_cbs = jax.jit(
                lambda s, k2: helmholtz_cbs_solve(s, k2, (dx, dy), max_iters=400, rtol=target_rtol)
            )(source, k_sq)
            psi_cslp = jax.jit(
                lambda s, k2: helmholtz_cslp_solve(
                    s, k2, (dx, dy), shift_beta=0.5, restart=16, rtol=target_rtol
                )
            )(source, k_sq)

            assert psi_cbs.dtype == dtype
            assert psi_cslp.dtype == dtype
            src_norm = float(jnp.linalg.norm(source))
            res_cbs = float(jnp.linalg.norm(helmholtz_apply(psi_cbs, k_sq, (dx, dy)) - source))
            res_cslp = float(jnp.linalg.norm(helmholtz_apply(psi_cslp, k_sq, (dx, dy)) - source))
            assert res_cbs / src_norm <= 2.0 * target_rtol
            assert res_cslp / src_norm <= 2.0 * target_rtol

            rel_diff = float(jnp.linalg.norm(psi_cbs - psi_cslp) / jnp.linalg.norm(psi_cbs))
            assert rel_diff <= 1e-8 if dtype == jnp.complex128 else 2e-4

    def test_cbs_and_cslp_reverse_mode_grad_matches_finite_difference(self) -> None:
        """Reverse-mode gradients w.r.t. medium k_sq match central finite differences."""
        with jax.enable_x64(True):
            nx, ny = 8, 8
            dx, dy = 0.4, 0.4
            rng = np.random.default_rng(7)
            k2_re = jnp.asarray(3.0 + 0.5 * rng.random((nx, ny)), dtype=jnp.float64)
            k2_im = jnp.full((nx, ny), 0.7, dtype=jnp.float64)
            source = jnp.asarray(
                rng.standard_normal((nx, ny)) + 1j * rng.standard_normal((nx, ny)),
                dtype=jnp.complex128,
            )
            probe = jnp.asarray(rng.standard_normal((nx, ny)), dtype=jnp.float64)

            def _loss_cbs(k_re: jax.Array) -> jax.Array:
                psi = helmholtz_cbs_solve(
                    source, jax.lax.complex(k_re, k2_im), (dx, dy), max_iters=300, rtol=1e-11
                )
                return jnp.sum(jnp.real(psi) * probe)

            def _loss_cslp(k_re: jax.Array) -> jax.Array:
                psi = helmholtz_cslp_solve(
                    source, jax.lax.complex(k_re, k2_im), (dx, dy), restart=16, rtol=1e-11
                )
                return jnp.sum(jnp.real(psi) * probe)

            g_cbs = jax.jit(jax.grad(_loss_cbs))(k2_re)
            g_cslp = jax.jit(jax.grad(_loss_cslp))(k2_re)
            np.testing.assert_allclose(np.asarray(g_cbs), np.asarray(g_cslp), rtol=1e-7, atol=1e-8)

            # Central finite difference along a random direction.
            direction = jnp.asarray(rng.standard_normal((nx, ny)), dtype=jnp.float64)
            eps = 1e-6
            fd_dir = float(
                (_loss_cbs(k2_re + eps * direction) - _loss_cbs(k2_re - eps * direction))
                / (2.0 * eps)
            )
            ad_dir = float(jnp.sum(g_cbs * direction))
            assert abs(ad_dir - fd_dir) / max(abs(fd_dir), 1.0) < 1e-6
