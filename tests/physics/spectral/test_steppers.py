"""Analytical tests for the pseudo-spectral PDE steppers.

Ground truth comes from each PDE's conservation laws, the exact KdV soliton, and
the formal fourth-order accuracy of ETDRK4 -- not from the implementation. Burgers
conserves mass and dissipates energy; KdV conserves mass and the L2 invariant and
translates a soliton at a speed set by its amplitude; Kuramoto-Sivashinsky is
chaotic but remains bounded and (with the zero-mode fix) conserves mass.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from calibrax.analysis import scaling_fit

from opifex.physics.spectral.etdrk import etdrk4_coefficients, etdrk4_step, integrate_etdrk4
from opifex.physics.spectral.semilinear import convection_nonlinearity, laplace_operator
from opifex.physics.spectral.steppers import (
    solve_burgers_spectral,
    solve_kdv_spectral,
    solve_kuramoto_sivashinsky_spectral,
)


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


def _burgers_etdrk4_propagated_defect_and_control(
    u0_32: jax.Array,
    u0_64: jax.Array,
    *,
    viscosity: float,
    domain: float,
    time_final: float,
    num_steps: int,
) -> tuple[float, np.ndarray]:
    """Compute propagated float32 per-step defect bound via JVP and a perturbed-step control."""
    num_points = u0_64.shape[-1]
    dt = time_final / num_steps
    n_modes = num_points // 2 + 1
    eye_real = jnp.eye(2 * n_modes, dtype=jnp.float64)

    with jax.enable_x64(False):
        lin_32 = jnp.float32(viscosity) * laplace_operator(num_points, domain)
        nonlin_32 = convection_nonlinearity(num_points, domain, scale=1.0)
        coeffs_32 = etdrk4_coefficients(lin_32, dt)
        u_hat0_32 = jnp.fft.rfft(u0_32, axis=-1)

        def step_c32(h: jax.Array) -> jax.Array:
            return etdrk4_step(h, coeffs_32, nonlin_32)

        def perturbed_rollout() -> jax.Array:
            def body(k: int, h: jax.Array) -> jax.Array:
                nxt = etdrk4_step(h, coeffs_32, nonlin_32)
                bump = jnp.zeros_like(nxt).at[1].set(jnp.complex64(5e-2))
                return jnp.where(k == num_steps // 2, nxt + bump, nxt)

            h_fin = jax.lax.fori_loop(0, num_steps, body, u_hat0_32)
            return jnp.fft.irfft(h_fin, n=num_points, axis=-1)

        perturbed_32 = np.asarray(jax.jit(perturbed_rollout)(), dtype=np.float64)

    with jax.enable_x64(True):
        lin_64 = viscosity * laplace_operator(num_points, domain)
        nonlin_64 = convection_nonlinearity(num_points, domain, scale=1.0)
        coeffs_64 = etdrk4_coefficients(lin_64, dt)
        u_hat0_64 = jnp.fft.rfft(u0_64, axis=-1)
        traj_hat_64 = jnp.concatenate(
            [u_hat0_64[None], integrate_etdrk4(lin_64, nonlin_64, u_hat0_64, dt, num_steps)],
            axis=0,
        )

        def pack_c(h: jax.Array) -> jax.Array:
            return jnp.concatenate([h.real, h.imag], axis=-1)

        def unpack_c(z: jax.Array) -> jax.Array:
            return z[:n_modes] + 1j * z[n_modes:]

        def step_r64(z: jax.Array) -> jax.Array:
            return pack_c(etdrk4_step(unpack_c(z), coeffs_64, nonlin_64))

        def readout_r64(z: jax.Array) -> jax.Array:
            return jnp.fft.irfft(unpack_c(z), n=num_points, axis=-1)

        jac_step = jax.jit(
            jax.vmap(
                lambda z: jax.vmap(lambda e: jax.jvp(step_r64, (z,), (e,))[1], out_axes=1)(eye_real)
            )
        )
        z_states = jax.vmap(pack_c)(traj_hat_64[:-1])
        j_mats = np.asarray(jac_step(z_states))
        g_mat = np.asarray(
            jax.vmap(
                lambda e: jax.jvp(readout_r64, (pack_c(traj_hat_64[-1]),), (e,))[1], out_axes=1
            )(eye_real)
        )
        h_prev_c32 = traj_hat_64[:-1].astype(jnp.complex64)
        h_prev_64 = h_prev_c32.astype(jnp.complex128)
        next_64 = jax.vmap(lambda h: pack_c(etdrk4_step(h, coeffs_64, nonlin_64)))(h_prev_64)
        h_end_c32 = traj_hat_64[-1].astype(jnp.complex64)
        out_64 = np.asarray(jnp.fft.irfft(h_end_c32.astype(jnp.complex128), n=num_points, axis=-1))
        delta_init = np.asarray(pack_c(u_hat0_32.astype(jnp.complex128) - u_hat0_64))

    with jax.enable_x64(False):
        next_32 = np.asarray(
            jax.vmap(lambda h: jnp.concatenate([step_c32(h).real, step_c32(h).imag], axis=-1))(
                h_prev_c32
            ),
            dtype=np.float64,
        )
        out_32 = np.asarray(jnp.fft.irfft(h_end_c32, n=num_points, axis=-1), dtype=np.float64)

    defects = next_32 - np.asarray(next_64)
    bound = float(np.linalg.norm(out_32 - out_64, 1))
    for idx in range(num_steps - 1, -1, -1):
        bound += float(np.linalg.norm(g_mat, 1)) * float(np.linalg.norm(defects[idx], 1))
        g_mat = g_mat @ j_mats[idx]
    bound += float(np.linalg.norm(g_mat, 1)) * float(np.linalg.norm(delta_init, 1))
    return bound, perturbed_32


def _smooth_periodic(num_points: int, domain: float, seed: int = 0) -> jax.Array:
    """A smooth, strictly periodic field built from a few low Fourier modes."""
    x = np.linspace(0.0, domain, num_points, endpoint=False)
    rng = np.random.default_rng(seed)
    field = np.zeros(num_points)
    for mode in range(1, 5):
        phase = rng.uniform(0, 2 * np.pi)
        field += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * mode * x / domain + phase)
    return jnp.asarray(field)


class TestBurgersSpectral:
    """Viscous Burgers: mass conserved, energy dissipated, ETDRK4 4th order."""

    def test_mass_is_conserved(self) -> None:
        u0 = _smooth_periodic(128, 1.0, seed=1)
        traj = solve_burgers_spectral(
            u0, 0.02, domain_extent=1.0, time_final=0.5, num_steps=300, num_snapshots=4
        )
        masses = np.asarray(traj.sum(axis=-1))
        assert np.allclose(masses, masses[0], atol=1e-5)

    def test_energy_dissipates(self) -> None:
        u0 = _smooth_periodic(128, 1.0, seed=2)
        traj = solve_burgers_spectral(
            u0, 0.05, domain_extent=1.0, time_final=0.5, num_steps=300, num_snapshots=4
        )
        energy = np.asarray((traj**2).sum(axis=-1))
        assert np.all(np.diff(energy) <= 1e-8)
        assert energy[-1] < energy[0]

    def test_fourth_order_temporal_convergence(self) -> None:
        """Halving ``dt`` cuts the error by ~16x (ETDRK4 is fourth order).

        Measured in a smooth, well-resolved regime so the temporal error -- not an
        under-resolved shock -- dominates the difference from the fine reference.
        """
        x = np.linspace(0.0, 1.0, 256, endpoint=False)
        u0 = jnp.asarray(np.sin(2.0 * np.pi * x))

        def final(num_steps: int) -> jax.Array:
            return solve_burgers_spectral(
                u0, 0.1, domain_extent=1.0, time_final=0.2, num_steps=num_steps
            )[-1]

        reference = final(8000)
        err_coarse = float(jnp.max(jnp.abs(final(50) - reference)))
        err_fine = float(jnp.max(jnp.abs(final(100) - reference)))
        order = np.log2(err_coarse / err_fine)
        assert order > 3.5

    def test_jit_and_vmap(self) -> None:
        batch = jnp.stack([_smooth_periodic(64, 1.0, seed=s) for s in range(3)])
        solve = lambda ic: solve_burgers_spectral(
            ic, 0.05, domain_extent=1.0, time_final=0.3, num_steps=100
        )
        out = jax.jit(jax.vmap(solve))(batch)
        assert out.shape == (3, 2, 64)
        assert bool(jnp.all(jnp.isfinite(out)))

    def test_matches_exact_cole_hopf_periodic_solution(self) -> None:
        """Closed-form periodic Cole-Hopf oracle ``u = -2 * nu * phi_x / phi`` where
        ``phi_t = nu * phi_xx`` converges at 4th-order ETDRK4 slope against exact truth."""
        num_points = 128
        domain = 1.0
        viscosity = 0.05
        time_final = 0.2
        x = np.linspace(0.0, domain, num_points, endpoint=False)
        k1 = 2.0 * np.pi / domain
        k2 = 4.0 * np.pi / domain

        def cole_hopf_exact(t: float) -> np.ndarray:
            c1 = 0.4 * np.exp(-viscosity * (k1**2) * t)
            c2 = 0.15 * np.exp(-viscosity * (k2**2) * t)
            phi = 1.0 + c1 * np.cos(k1 * x) + c2 * np.sin(k2 * x)
            phi_x = -c1 * k1 * np.sin(k1 * x) + c2 * k2 * np.cos(k2 * x)
            return -2.0 * viscosity * (phi_x / phi)

        with jax.enable_x64(True):
            u0_64 = jnp.asarray(cole_hopf_exact(0.0), dtype=jnp.float64)
            u_final_exact = jnp.asarray(cole_hopf_exact(time_final), dtype=jnp.float64)
            step_grid = [50, 100, 200]
            errs_64: list[float] = []
            sols_64: list[jax.Array] = []
            for n_steps in step_grid:
                ours_64 = solve_burgers_spectral(
                    u0_64,
                    viscosity,
                    domain_extent=domain,
                    time_final=time_final,
                    num_steps=n_steps,
                    num_snapshots=1,
                )[-1]
                assert ours_64.dtype == jnp.float64
                sols_64.append(ours_64)
                errs_64.append(float(jnp.max(jnp.abs(ours_64 - u_final_exact))))

            assert errs_64[2] < errs_64[1] < errs_64[0] < float(jnp.max(jnp.abs(u_final_exact)))
            # Roy (2005, J. Comput. Phys. 205, p. 136) rounding-admission check: F = e(4 * N_finest)
            # bounds the rounding floor (Croci & Rosilho de Souza 2022, §3.1) and must stay at least
            # 100x below every discretization error e(N) used in the order estimate.
            f_floor_64 = float(
                jnp.max(
                    jnp.abs(
                        solve_burgers_spectral(
                            u0_64,
                            viscosity,
                            domain_extent=domain,
                            time_final=time_final,
                            num_steps=4 * step_grid[-1],
                            num_snapshots=1,
                        )[-1]
                        - u_final_exact
                    )
                )
            )
            for err_n in errs_64:
                assert 100 * f_floor_64 < err_n
            rate_bars = [
                f"r_{k}={math.log2(errs_64[k] / errs_64[k + 1]):.4f}+-"
                f"{(f_floor_64 / errs_64[k] + f_floor_64 / errs_64[k + 1]) / math.log(2.0):.4f}"
                for k in range(len(errs_64) - 1)
            ]
            # Empirical acceptance band |slope - 4| < 0.2 has no derived truncation basis (field
            # practice surveyed across Rackauckas & Nie 2017; Kidger 2022; Ranocha et al. 2022;
            # Permann et al. 2020; Balay et al. 2024; Ham et al. 2023; Celik et al. 2008;
            # Rider et al. 2016):
            fit = scaling_fit([float(n) for n in step_grid], errs_64)
            assert abs((-fit.exponent) - 4.0) < 0.2, ", ".join(rate_bars)

        with jax.enable_x64(False):
            u0_32 = jnp.asarray(cole_hopf_exact(0.0), dtype=jnp.float32)
            ours_32 = solve_burgers_spectral(
                u0_32,
                viscosity,
                domain_extent=domain,
                time_final=time_final,
                num_steps=200,
                num_snapshots=1,
            )[-1]
            assert ours_32.dtype == jnp.float32
        ref_64_fine = np.asarray(sols_64[-1])
        defect_bound, perturbed_32 = _burgers_etdrk4_propagated_defect_and_control(
            u0_32,
            u0_64,
            viscosity=viscosity,
            domain=domain,
            time_final=time_final,
            num_steps=200,
        )
        # Propagated per-step defect bound: ||u32_N - u64_N||_1 <= 30 * sum_n ||G_(N<-n)||_1 ||delta_n||_1.
        assert (
            float(np.linalg.norm(np.asarray(ours_32, dtype=np.float64) - ref_64_fine, 1))
            <= _LAPACK_C * defect_bound
        )
        # Positive control: a deliberately perturbed step in the float32 recursion must fail.
        assert float(np.linalg.norm(perturbed_32 - ref_64_fine, 1)) > _LAPACK_C * defect_bound


class TestKdVSpectral:
    """KdV conserves mass and the L2 invariant; a soliton moves at speed ~ c."""

    def _soliton(self, num_points: int, domain: float, c: float, x0: float) -> jax.Array:
        # u_t + 6 u u_x + u_xxx = 0 admits u = (c/2) sech^2(sqrt(c)/2 (x - c t - x0)).
        x = np.linspace(0.0, domain, num_points, endpoint=False)
        return jnp.asarray((c / 2.0) / np.cosh(np.sqrt(c) / 2.0 * (x - x0)) ** 2)

    def test_mass_and_l2_invariants_conserved(self) -> None:
        u0 = self._soliton(256, 20.0, c=1.0, x0=20.0 / 3.0)
        traj = solve_kdv_spectral(
            u0, domain_extent=20.0, time_final=2.0, num_steps=8000, num_snapshots=4
        )
        mass = np.asarray(traj.sum(axis=-1))
        l2 = np.asarray((traj**2).sum(axis=-1))
        assert np.allclose(mass, mass[0], atol=1e-7)
        assert np.allclose(l2, l2[0], rtol=1e-3)

    def test_single_soliton_translates_at_amplitude_speed(self) -> None:
        # A unit-amplitude soliton (width ~2) is well resolved on dx = 20/256.
        num_points, domain, c, t = 256, 20.0, 1.0, 2.0
        u0 = self._soliton(num_points, domain, c, x0=domain / 3.0)
        final = solve_kdv_spectral(u0, domain_extent=domain, time_final=t, num_steps=8000)[-1]
        dx = domain / num_points
        peak_shift = (int(np.argmax(np.asarray(final))) - int(np.argmax(np.asarray(u0)))) * dx
        # KdV soliton speed equals its amplitude parameter c.
        assert abs(peak_shift - c * t) < 5 * dx
        # Shape is preserved (amplitude essentially unchanged).
        assert abs(float(final.max()) - float(u0.max())) < 0.05 * float(u0.max())

    def test_fourth_order_temporal_convergence(self) -> None:
        """KdV (purely imaginary ``L = i k^3``) achieves fourth-order ETDRK4 convergence."""
        with jax.enable_x64(True):
            num_points, domain, time_final = 128, 20.0, 0.5
            u0 = self._soliton(num_points, domain, c=1.0, x0=domain / 2.0).astype(jnp.float64)

            def final(num_steps: int) -> jax.Array:
                return solve_kdv_spectral(
                    u0,
                    domain_extent=domain,
                    time_final=time_final,
                    num_steps=num_steps,
                    num_snapshots=1,
                )[-1]

            reference = final(12800)
            step_grid = [400, 800, 1600]
            errs = [float(jnp.max(jnp.abs(final(n) - reference))) for n in step_grid]
            assert errs[2] < errs[1] < errs[0]
            # Roy (2005) 1% rounding-floor admission against 4 * N_finest.
            f_floor = float(jnp.max(jnp.abs(final(4 * step_grid[-1]) - reference)))
            for err_n in errs:
                assert 100 * f_floor < err_n
            fit = scaling_fit([float(n) for n in step_grid], errs)
            assert abs((-fit.exponent) - 4.0) < 0.2, f"KdV slope={-fit.exponent:.3f}, errs={errs}"


class TestKuramotoSivashinskySpectral:
    """KS is chaotic but stays bounded; the zero-mode fix conserves mass."""

    def test_remains_bounded_through_chaos(self) -> None:
        u0 = 0.1 * _smooth_periodic(256, 32.0 * np.pi, seed=5)
        traj = solve_kuramoto_sivashinsky_spectral(
            u0, domain_extent=32.0 * np.pi, time_final=40.0, num_steps=2000, num_snapshots=5
        )
        assert bool(jnp.all(jnp.isfinite(traj)))
        # Saturated chaos: amplitude is O(1), not blowing up or decaying to zero.
        assert 0.1 < float(jnp.max(jnp.abs(traj[-1]))) < 10.0

    def test_mass_is_conserved(self) -> None:
        u0 = 0.1 * _smooth_periodic(256, 32.0 * np.pi, seed=6)
        traj = solve_kuramoto_sivashinsky_spectral(
            u0, domain_extent=32.0 * np.pi, time_final=20.0, num_steps=1000, num_snapshots=4
        )
        masses = np.asarray(traj.sum(axis=-1))
        assert np.allclose(masses, masses[0], atol=1e-4)

    def test_fourth_order_temporal_convergence(self) -> None:
        """Kuramoto-Sivashinsky (real ``L = k^2 - k^4``) preserves fourth-order convergence."""
        with jax.enable_x64(True):
            num_points, domain, time_final = 128, 32.0 * np.pi, 10.0
            u0 = (0.1 * _smooth_periodic(num_points, domain, seed=7)).astype(jnp.float64)

            def final(num_steps: int) -> jax.Array:
                return solve_kuramoto_sivashinsky_spectral(
                    u0,
                    domain_extent=domain,
                    time_final=time_final,
                    num_steps=num_steps,
                    num_snapshots=1,
                )[-1]

            reference = final(2000)
            step_grid = [12, 24, 48]
            errs = [float(jnp.max(jnp.abs(final(n) - reference))) for n in step_grid]
            assert errs[2] < errs[1] < errs[0]
            f_floor = float(jnp.max(jnp.abs(final(4 * step_grid[-1]) - reference)))
            for err_n in errs:
                assert 100 * f_floor < err_n
            fit = scaling_fit([float(n) for n in step_grid], errs)
            assert abs((-fit.exponent) - 4.0) < 0.2, f"KS slope={-fit.exponent:.3f}, errs={errs}"
