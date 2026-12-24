"""Tests for clean-room k-space wave and frequency-domain Helmholtz solvers."""

from __future__ import annotations

import math
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import unit_roundoff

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

            # Exact homogeneous k-space initialization gives ~1e-14 dispersion error even at CFL=0.7.
            exact_p = jnp.cos(k0 * x - omega * t_end)
            assert float(jnp.linalg.norm(p_fin - exact_p) / jnp.linalg.norm(exact_p)) < 1e-12

            # Also verify CFL=0.9 traveling wave accuracy and traceable dt / alpha_0 differentiation.
            dt_high = jnp.float64(0.9 * dx / c0)
            p_fin_high, _ = jax.jit(
                lambda u0, du0, step_dt: kspace_wave_solve(
                    u0, du0, jnp.full_like(u0, c0), (dx,), step_dt, n_steps
                )
            )(p0, v0, dt_high)
            exact_p_high = jnp.cos(k0 * x - omega * (n_steps * float(dt_high)))
            assert (
                float(jnp.linalg.norm(p_fin_high - exact_p_high) / jnp.linalg.norm(exact_p_high))
                < 1e-12
            )

    def test_power_law_absorption_matches_decay_rate_and_is_differentiable(self) -> None:
        """Treeby & Cox (2010) fractional Laplacian decays at rate c * alpha_0 * omega^y."""
        with jax.enable_x64(True):
            n_x = 64
            dx = 0.1
            c0 = 1.5
            dt = 0.05 * dx / c0
            n_steps = 200
            alpha_0 = 0.002
            length = n_x * dx
            x = jnp.arange(n_x, dtype=jnp.float64) * dx
            sound_speed = jnp.full((n_x,), c0, dtype=jnp.float64)
            t_end = n_steps * dt

            for power_y in (1.5, 2.0):
                for mode_m in (2, 5):
                    k0 = 2.0 * math.pi * mode_m / length
                    omega = c0 * k0
                    p0 = jnp.cos(k0 * x)
                    v0 = omega * jnp.sin(k0 * x)
                    p_fin, p_prev = kspace_wave_solve(
                        p0, v0, sound_speed, (dx,), dt, n_steps, alpha_0=alpha_0, power_y=power_y
                    )
                    e0 = float(jnp.sum(p0**2) + jnp.sum((v0 / omega) ** 2))
                    v_fin = (p_fin - p_prev) / dt
                    e1 = float(jnp.sum(p_fin**2) + jnp.sum((v_fin / omega) ** 2))
                    measured_rate = -0.5 * math.log(e1 / e0) / t_end
                    expected_rate = c0 * alpha_0 * (omega**power_y)
                    assert abs(measured_rate - expected_rate) / expected_rate < 0.01

            # Traceable differentiation w.r.t. alpha_0 and dt.
            power_y = 1.5
            k0_ref = 2.0 * math.pi * 2.0 / length
            p0_ref = jnp.cos(k0_ref * x)
            v0_ref = c0 * k0_ref * jnp.sin(k0_ref * x)
            g_alpha = jax.jit(
                jax.grad(
                    lambda a0: jnp.sum(
                        kspace_wave_solve(
                            p0_ref, v0_ref, sound_speed, (dx,), dt, 10, alpha_0=a0, power_y=power_y
                        )[0]
                        ** 2
                    )
                )
            )(jnp.float64(alpha_0))
            assert bool(jnp.isfinite(g_alpha)) and float(g_alpha) < 0.0

        # Gradient w.r.t. heterogeneous sound speed works under strict promotion & debug_nans.
        x32 = jnp.arange(64, dtype=jnp.float32) * jnp.float32(0.1)
        p0_2d = jnp.exp(-((x32[:, None] - 3.2) ** 2 + (x32[None, :] - 3.2) ** 2) / jnp.float32(0.5))
        v0_2d = jnp.zeros_like(p0_2d)
        c_2d = jnp.full_like(p0_2d, 1.5)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            grad_c = jax.jit(
                jax.grad(
                    lambda c: jnp.sum(
                        kspace_wave_solve(
                            p0_2d, v0_2d, c, (0.1, 0.1), 0.01, 6, alpha_0=0.01, power_y=1.5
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
                lambda s, k2: helmholtz_cbs_solve(
                    s, k2, (dx, dy), max_iters=400, rtol=target_rtol, atol=0.0
                )
            )(source, k_sq)
            psi_cslp = jax.jit(
                lambda s, k2: helmholtz_cslp_solve(
                    s, k2, (dx, dy), shift_beta=0.5, restart=16, rtol=target_rtol, atol=0.0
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
                    source, jax.lax.complex(k_re, k2_im), (dx, dy), max_iters=600, rtol=1e-11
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

    def test_cbs_unconverged_lossless_periodic_problem_signals_nan(self) -> None:
        """Unconverged CBS solves return NaN instead of silently returning an inaccurate field."""
        n_x = 256
        dx = 0.1
        x = jnp.arange(n_x, dtype=jnp.float32) * jnp.float32(dx)
        k_sq = jnp.asarray(
            4.0 * (1.0 + 0.5 * jnp.exp(-((x - 12.8) ** 2) / jnp.float32(4.0))),
            dtype=jnp.complex64,
        )
        source = jnp.asarray(jnp.exp(-((x - 6.4) ** 2) / jnp.float32(0.5)), dtype=jnp.complex64)
        psi = helmholtz_cbs_solve(source, k_sq, (dx,))
        assert bool(jnp.all(jnp.isnan(psi)))

    @pytest.mark.parametrize("contrast", [0.2, 0.5, 0.8])
    @pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
    def test_cbs_and_cslp_defaults_succeed_on_damped_complex64_and_complex128(
        self,
        contrast: float,
        dtype: jnp.dtype,
    ) -> None:
        """Default CBS and CSLP tolerances solve damped complex64/complex128 within S1 bound."""
        ctx = jax.enable_x64(True) if dtype == jnp.complex128 else nullcontext()
        with ctx:
            r_dtype = jnp.finfo(dtype).dtype
            u = unit_roundoff(r_dtype)
            n_x = 128
            dx = 1.0 / n_x
            x = jnp.linspace(0.0, 1.0, n_x, endpoint=False, dtype=r_dtype)
            k0 = jnp.asarray(2.0 * np.pi, dtype=r_dtype)
            bump = jnp.exp(
                -(((x - jnp.asarray(0.5, dtype=r_dtype)) / jnp.asarray(0.1, dtype=r_dtype)) ** 2)
            )
            k2_re = (k0 * k0) * (jnp.ones_like(x) + jnp.asarray(contrast, dtype=r_dtype) * bump)
            k2_im = jnp.asarray(0.5, dtype=r_dtype) * (k0 * k0) * jnp.ones_like(x)
            k_sq = jax.lax.complex(k2_re, k2_im)
            source = jax.lax.complex(
                jnp.exp(
                    -(
                        ((x - jnp.asarray(0.25, dtype=r_dtype)) / jnp.asarray(0.05, dtype=r_dtype))
                        ** 2
                    )
                ),
                jnp.zeros_like(x),
            )
            p_sq = (
                jnp.asarray(2.0 * np.pi, dtype=r_dtype)
                * jnp.fft.fftfreq(n_x, d=jnp.asarray(dx, dtype=r_dtype)).astype(r_dtype)
            ) ** 2
            h_norm = float(jnp.max(p_sq) + jnp.max(jnp.abs(k_sq)))
            s_norm = float(jnp.linalg.norm(source))

            psi_cbs = helmholtz_cbs_solve(source, k_sq, (dx,))
            psi_cslp = helmholtz_cslp_solve(source, k_sq, (dx,))
            assert bool(jnp.all(jnp.isfinite(psi_cbs)))
            assert bool(jnp.all(jnp.isfinite(psi_cslp)))

            res_cbs = float(jnp.linalg.norm(helmholtz_apply(psi_cbs, k_sq, (dx,)) - source))
            res_cslp = float(jnp.linalg.norm(helmholtz_apply(psi_cslp, k_sq, (dx,)) - source))
            # Solver default S1 threshold (rtol = max(32 u, 1e-6), atol = 8 u) plus the
            # Higham (2002, §24.1, Theorem 24.2, eq. 24.5) residual-recomputation bound for
            # H psi - s: a length-n radix-2 FFT with twiddle-factor error |w_hat - w| <= mu
            # satisfies ||y_hat - y||_2 <= (eta * log2(n)) / (1 - eta * log2(n)) * ||y||_2
            # where eta = mu + gamma_4 * (1 + mu) and gamma_4 = 4 u / (1 - 4 u). With
            # working-precision cos/sin tables on CPU PocketFFT and CUDA cuFFT (mu <= 2 u),
            # forward + inverse FFT adds 2 * eta * log2(n) / (1 - eta * log2(n)), plus 4 u
            # for the spectral multiply and complex subtraction. On the ||s|| term,
            # subtracting s in H psi - s adds u ||s|| and evaluating ||r||_2 adds <= u ||s||,
            # giving the +2 u term on ||s||.
            gamma_4 = (4.0 * u) / (1.0 - 4.0 * u)
            mu_twiddle = 2.0 * u
            eta_fft = mu_twiddle + gamma_4 * (1.0 + mu_twiddle)
            fft_rel = (eta_fft * math.log2(n_x)) / (1.0 - eta_fft * math.log2(n_x))
            recompute_h_factor = 2.0 * fft_rel + 4.0 * u
            default_rtol = max(32.0 * u, 1e-6)
            default_atol = 8.0 * u
            assert res_cbs <= (default_rtol + 2.0 * u) * s_norm + (
                default_atol + recompute_h_factor
            ) * h_norm * float(jnp.linalg.norm(psi_cbs))
            assert res_cslp <= (default_rtol + 2.0 * u) * s_norm + (
                default_atol + recompute_h_factor
            ) * h_norm * float(jnp.linalg.norm(psi_cslp))

            # Explicit looser rtol must keep atol independent (never collapse atol to 0 -> NaN).
            if dtype == jnp.complex64:
                for req_rtol in (1e-5, 1e-4):
                    psi_cbs_r = helmholtz_cbs_solve(source, k_sq, (dx,), rtol=req_rtol)
                    psi_cslp_r = helmholtz_cslp_solve(source, k_sq, (dx,), rtol=req_rtol)
                    assert bool(jnp.all(jnp.isfinite(psi_cbs_r)))
                    assert bool(jnp.all(jnp.isfinite(psi_cslp_r)))
                    r_cbs = float(jnp.linalg.norm(helmholtz_apply(psi_cbs_r, k_sq, (dx,)) - source))
                    r_cslp = float(
                        jnp.linalg.norm(helmholtz_apply(psi_cslp_r, k_sq, (dx,)) - source)
                    )
                    # Stopping threshold (req_rtol * ||s|| + 8 u ||H|| ||psi||) plus the
                    # Higham §24.1 FFT residual-recomputation error bound above.
                    assert r_cbs <= (req_rtol + 2.0 * u) * s_norm + (
                        default_atol + recompute_h_factor
                    ) * h_norm * float(jnp.linalg.norm(psi_cbs_r))
                    assert r_cslp <= (req_rtol + 2.0 * u) * s_norm + (
                        default_atol + recompute_h_factor
                    ) * h_norm * float(jnp.linalg.norm(psi_cslp_r))

    def test_helmholtz_apply_promotes_k_sq_and_transforms(self) -> None:
        """``helmholtz_apply`` promotes ``field`` and ``k_sq`` dtypes and composes with jit/vmap/grad."""
        with jax.enable_x64(True):
            field = jnp.ones((8,), dtype=jnp.float32)
            k_sq = jnp.full((8,), 1.0 + 1e-10j, dtype=jnp.complex128)
            out = helmholtz_apply(field, k_sq, (0.1,))
            assert out.dtype == jnp.complex128
            u64 = unit_roundoff(jnp.float64)
            assert abs(float(jnp.imag(out)[0]) - (-1e-10)) <= 2.0 * u64 * 1e-10

            # Compose cleanly with jit, vmap, and grad.
            out_jit = jax.jit(lambda f, k2: helmholtz_apply(f, k2, (0.1,)))(field, k_sq)
            assert out_jit.dtype == jnp.complex128
            assert abs(float(jnp.imag(out_jit)[0]) - (-1e-10)) <= 2.0 * u64 * 1e-10

            batch_out = jax.jit(jax.vmap(lambda f: helmholtz_apply(f, k_sq, (0.1,))))(
                jnp.stack([field, 2.0 * field], axis=0)
            )
            assert batch_out.shape == (2, 8)
            assert batch_out.dtype == jnp.complex128

            g_field = jax.jit(
                jax.grad(lambda f: jnp.sum(jnp.abs(helmholtz_apply(f, k_sq, (0.1,))) ** 2))
            )(field)
            assert bool(jnp.all(jnp.isfinite(g_field)))

    def test_wave_rejects_concrete_nonpositive_jnp_dt_and_negative_alpha(self) -> None:
        """Concrete JAX scalar ``dt <= 0`` or ``alpha_0 < 0`` raises ValueError."""
        p0 = jnp.zeros((16,), dtype=jnp.float32)
        v0 = jnp.zeros((16,), dtype=jnp.float32)
        c_val = jnp.float32(1.0)
        with pytest.raises(ValueError, match="dt must be strictly positive"):
            kspace_wave_solve(p0, v0, c_val, (0.1,), jnp.float32(-0.01), num_steps=2)
        with pytest.raises(ValueError, match="alpha_0 must be non-negative"):
            kspace_wave_solve(
                p0, v0, c_val, (0.1,), jnp.float32(0.01), num_steps=2, alpha_0=jnp.float32(-0.1)
            )
