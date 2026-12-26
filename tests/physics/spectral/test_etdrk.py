"""Analytical tests for the general ETDRK4 integrator.

For a purely linear PDE (``N = 0``) ETDRK4 reduces to ``u_hat <- exp(dt L) u_hat``,
so it must reproduce the exact solution to machine precision. These tests pin that
exactness on diffusion (real eigenvalues) and advection (imaginary eigenvalues),
which together exercise the contour-integral coefficients away from and along the
imaginary axis. Written before the implementation was trusted: the ground truth is
the analytic propagator, not the code.
"""

from typing import Any

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from opifex.physics.spectral.etdrk import etdrk4_coefficients, integrate_etdrk4
from opifex.physics.spectral.semilinear import (
    first_derivative_operator,
    laplace_operator,
    rfft_wavenumbers,
)


def _mp_etdrk4_phi_tuple(z: Any, dt_m: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Closed-form ETDRK4 coefficients at active ``mpmath`` precision for nonzero ``z``."""
    e_full = mpmath.exp(z)
    e_half = mpmath.exp(z / 2)
    z2 = z * z
    z3 = z2 * z
    q = dt_m * (e_half - 1) / z
    f1 = dt_m * (-4 - z + e_full * (4 - 3 * z + z2)) / z3
    f2 = dt_m * (2 + z + e_full * (-2 + z)) / z3
    f3 = dt_m * (-4 - 3 * z - z2 + e_full * (4 - z)) / z3
    return e_full, e_half, q, f1, f2, f3


def _closed_form_etdrk4_coeffs(
    linear_np: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact closed-form ETDRK4 coefficients at 60-digit ``mpmath`` precision."""
    is_complex = np.iscomplexobj(linear_np)
    out_dtype = np.complex128 if is_complex else np.float64
    res = [np.empty(linear_np.shape, dtype=out_dtype) for _ in range(6)]
    with mpmath.workdps(60):
        dt_m = mpmath.mpf(float(dt))
        for idx, val in np.ndenumerate(linear_np):
            z = dt_m * mpmath.mpc(float(np.real(val)), float(np.imag(val)))
            vals = _mp_etdrk4_phi_tuple(z, dt_m)
            for out_arr, cval in zip(res, vals, strict=True):
                out_arr[idx] = (
                    complex(float(cval.real), float(cval.imag)) if is_complex else float(cval.real)
                )
    return tuple(res)  # type: ignore[return-value]


def _closed_form_etdrk4_scalar_loss_grads(
    linear_np: np.ndarray,
    dt: float,
    weights_np: np.ndarray,
) -> tuple[float, float, float]:
    """Compute exact 60-digit directional derivatives of the scalar loss via ``mpmath.diff``."""
    with mpmath.workdps(60):
        lin_m = [mpmath.mpc(float(np.real(v)), float(np.imag(v))) for v in linear_np]
        w_m = [mpmath.mpf(float(w)) for w in weights_np]
        dt_m = mpmath.mpf(float(dt))

        def _loss_mp(lin_vals: list[Any], step_val: Any) -> Any:
            acc = mpmath.mpf(0)
            for lam, w in zip(lin_vals, w_m, strict=True):
                total = sum(_mp_etdrk4_phi_tuple(step_val * lam, step_val), mpmath.mpc(0))
                acc += w * (total.real + mpmath.mpf("0.5") * total.imag)
            return acc

        d_dt = float(mpmath.diff(lambda s: _loss_mp(lin_m, s), dt_m))
        d_re = float(
            mpmath.diff(
                lambda eps: _loss_mp([lam + eps for lam in lin_m], dt_m),
                mpmath.mpf(0),
            )
        )
        d_im = float(
            mpmath.diff(
                lambda eps: _loss_mp([lam + mpmath.mpc(0, eps) for lam in lin_m], dt_m),
                mpmath.mpf(0),
            )
        )
        return d_dt, d_re, d_im


def _zero_nonlinear(u_hat: jax.Array) -> jax.Array:
    return jnp.zeros_like(u_hat)


class TestETDRK4LinearExactness:
    """With no nonlinear term the integrator is the exact Fourier propagator."""

    def test_diffusion_decay_is_exact(self) -> None:
        """Heat equation: each mode decays as ``exp(-nu k^2 t)`` exactly."""
        num_points, domain, nu, t_final, steps = 64, 2.0 * np.pi, 0.05, 2.0, 40
        x = np.linspace(0.0, domain, num_points, endpoint=False)
        u0 = jnp.asarray(np.sin(x) + 0.5 * np.cos(2.0 * x))
        linear = nu * laplace_operator(num_points, domain)

        u_hat0 = jnp.fft.rfft(u0)
        trajectory = integrate_etdrk4(linear, _zero_nonlinear, u_hat0, t_final / steps, steps)
        u_final = jnp.fft.irfft(trajectory[-1], n=num_points)

        wavenumbers = np.asarray(rfft_wavenumbers(num_points, domain))
        exact = jnp.fft.irfft(u_hat0 * np.exp(-nu * wavenumbers**2 * t_final), n=num_points)
        assert float(jnp.max(jnp.abs(u_final - exact))) < 1e-11

    def test_advection_translation_is_exact(self) -> None:
        """Linear advection ``u_t = -c u_x`` translates the field exactly."""
        num_points, domain, speed, t_final, steps = 128, 2.0 * np.pi, 1.0, 1.0, 100
        x = np.linspace(0.0, domain, num_points, endpoint=False)
        u0 = jnp.asarray(np.exp(np.sin(x)))  # smooth, strictly periodic
        linear = -speed * first_derivative_operator(num_points, domain)

        u_hat0 = jnp.fft.rfft(u0)
        trajectory = integrate_etdrk4(linear, _zero_nonlinear, u_hat0, t_final / steps, steps)
        u_final = jnp.fft.irfft(trajectory[-1], n=num_points)

        wavenumbers = np.asarray(rfft_wavenumbers(num_points, domain))
        exact = jnp.fft.irfft(u_hat0 * np.exp(-1j * wavenumbers * speed * t_final), n=num_points)
        assert float(jnp.max(jnp.abs(u_final - exact))) < 1e-9

    def test_zero_mode_coefficients_are_finite(self) -> None:
        """The contour integral keeps coefficients finite where ``L = 0``.

        The zero Fourier mode has ``L = 0``; the naive ``(e^z - 1)/z`` forms are
        0/0 there. The Kassam-Trefethen contour must yield finite coefficients.
        """
        num_points, domain = 32, 2.0 * np.pi
        linear = laplace_operator(num_points, domain)  # entry 0 is exactly 0
        u_hat0 = jnp.fft.rfft(jnp.asarray(np.ones(num_points)))  # only zero mode
        trajectory = integrate_etdrk4(linear, _zero_nonlinear, u_hat0, 0.1, 5)
        assert bool(jnp.all(jnp.isfinite(trajectory)))

    def test_etdrk4_coefficients_reverse_mode_grad_in_float32(self) -> None:
        """``jax.grad`` and ``jax.jit(jax.grad)`` work w.r.t. ``dt`` and ``L`` in float32."""
        linear = jnp.asarray([0.0, -0.5, -2.0, -10.0], dtype=jnp.float32)
        dt = jnp.asarray(0.25, dtype=jnp.float32)

        def loss_fn(lin: jax.Array, step: jax.Array) -> jax.Array:
            c = etdrk4_coefficients(lin, step)
            return jnp.sum(c.exp_full + c.exp_half + c.coef_q + c.coef_f1 + c.coef_f2 + c.coef_f3)

        g_lin, g_dt = jax.grad(loss_fn, argnums=(0, 1))(linear, dt)
        g_lin_jit, g_dt_jit = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))(linear, dt)
        assert g_lin.dtype == jnp.float32 and g_dt.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(g_lin))) and bool(jnp.isfinite(g_dt))
        assert_forward_error(g_lin_jit, g_lin, condition=1.0, what="ETDRK4 jit vs eager g_lin")
        assert_forward_error(g_dt_jit, g_dt, condition=1.0, what="ETDRK4 jit vs eager g_dt")

        # Verify float32 gradients against float64 central finite differences.
        with jax.enable_x64(True):
            lin64 = linear.astype(jnp.float64)
            dt64 = dt.astype(jnp.float64)
            eps = 1e-6
            fd_dt = float((loss_fn(lin64, dt64 + eps) - loss_fn(lin64, dt64 - eps)) / (2.0 * eps))
            fd_lin = np.array(
                [
                    float(
                        (loss_fn(lin64.at[i].add(eps), dt64) - loss_fn(lin64.at[i].add(-eps), dt64))
                        / (2.0 * eps)
                    )
                    for i in range(len(linear))
                ]
            )
            kappas = mixed_condition_number(
                lambda pair: jax.grad(loss_fn, argnums=(0, 1))(pair[0], pair[1]),
                (lin64, dt64),
            )
            assert_forward_error(
                (g_lin, g_dt),
                (fd_lin, np.float64(fd_dt)),
                condition=kappas,
                what="ETDRK4 float32 gradients (dL/dL, dL/ddt)",
            )


def _contour_quadrature_condition(
    linear_np: np.ndarray,
    dt: float,
    *,
    num_contour_points: int = 32,
    contour_radius: float = 1.0,
) -> tuple[float, float, float, float]:
    """Higham (2002, Ch. 4) condition of the contour sum including numerator cancellation."""
    z = dt * linear_np.astype(np.complex128)
    angles = 2.0 * np.pi * (np.arange(1, num_contour_points + 1) - 0.5) / num_contour_points
    roots = np.exp(1j * angles).reshape((num_contour_points,) + (1,) * z.ndim)
    c = z[None, ...] + contour_radius * roots
    exp_c = np.exp(c)
    ac = np.abs(c)
    ae = np.abs(exp_c)
    c2 = c * c
    c3 = c2 * c
    ac3 = ac**3
    integrands = (
        ((np.exp(c / 2.0) - 1.0) / c, (np.abs(np.exp(c / 2.0)) + 1.0) / ac),
        (
            (-4.0 - c + exp_c * (4.0 - 3.0 * c + c2)) / c3,
            (4.0 + ac + ae * (4.0 + 3.0 * ac + ac**2)) / ac3,
        ),
        (
            (2.0 + c + exp_c * (-2.0 + c)) / c3,
            (2.0 + ac + ae * (2.0 + ac)) / ac3,
        ),
        (
            (-4.0 - 3.0 * c - c2 + exp_c * (4.0 - c)) / c3,
            (4.0 + 3.0 * ac + ac**2 + ae * (4.0 + ac)) / ac3,
        ),
    )
    conds = []
    for g, abs_terms in integrands:
        num = np.mean(abs_terms, axis=0)
        den = np.abs(np.mean(g, axis=0))
        assert bool(np.all(den > 0.0)), "contour mean vanished for test operator"
        conds.append(float(np.max(num / den)))
    return tuple(conds)  # type: ignore[return-value]


class TestETDRK4ComplexAndRealCoefficients:
    """Verify complex-L contour retention, real-L control, dtypes, and JAX transforms."""

    def test_complex_dispersive_coefficients_match_closed_form(self) -> None:
        """Purely imaginary ``L = i k^3`` retains complex phi coefficients to LAPACK accuracy."""
        with jax.enable_x64(True):
            modes = np.arange(1, 9, dtype=np.float64)
            linear_np = 1j * (modes**3)
            dt = 0.05
            refs = _closed_form_etdrk4_coeffs(linear_np, dt)
            quad_conds = (1.0, 1.0, *_contour_quadrature_condition(linear_np, dt))
            linear_128 = jnp.asarray(linear_np, dtype=jnp.complex128)
            coeffs_128 = etdrk4_coefficients(linear_128, dt)
            got_128 = (
                coeffs_128.exp_full,
                coeffs_128.exp_half,
                coeffs_128.coef_q,
                coeffs_128.coef_f1,
                coeffs_128.coef_f2,
                coeffs_128.coef_f3,
            )
            names = ("exp_full", "exp_half", "coef_q", "coef_f1", "coef_f2", "coef_f3")
            for name, arr, ref, qcond in zip(names, got_128, refs, quad_conds, strict=True):
                assert arr.dtype == jnp.complex128, f"{name} expected complex128, got {arr.dtype}"

                def _real_pair(
                    inputs: tuple[jax.Array, jax.Array, jax.Array],
                    attr: str = name,
                ) -> tuple[jax.Array, jax.Array]:
                    re, im, step = inputs
                    out = getattr(etdrk4_coefficients(jax.lax.complex(re, im), step), attr)
                    return jnp.real(out), jnp.imag(out)

                cond_re, cond_im = mixed_condition_number(
                    _real_pair,
                    (jnp.real(linear_128), jnp.imag(linear_128), jnp.float64(dt)),
                )
                assert_forward_error(
                    (jnp.real(arr), jnp.imag(arr)),
                    (np.real(ref), np.imag(ref)),
                    condition=(max(float(cond_re), qcond, 1.0), max(float(cond_im), qcond, 1.0)),
                    what=f"complex128 {name} on L=i*k^3",
                )

            # Complex64 preserves complex64 dtype and matches the 60-digit reference to
            # problem-conditioned single-precision LAPACK accuracy.
            linear_64 = jnp.asarray(linear_np, dtype=jnp.complex64)
            dt_32 = jnp.float32(dt)
            coeffs_64 = etdrk4_coefficients(linear_64, dt_32)
            refs_c64 = _closed_form_etdrk4_coeffs(
                np.asarray(linear_64, dtype=np.complex128), float(dt_32)
            )
            for name, ref, qcond in zip(names, refs_c64, quad_conds, strict=True):
                arr64 = getattr(coeffs_64, name)
                assert arr64.dtype == jnp.complex64, f"{name} expected complex64, got {arr64.dtype}"
                assert bool(jnp.all(jnp.isfinite(arr64)))

                def _real_pair_64(
                    inputs: tuple[jax.Array, jax.Array, jax.Array],
                    attr: str = name,
                ) -> tuple[jax.Array, jax.Array]:
                    re, im, step = inputs
                    out = getattr(etdrk4_coefficients(jax.lax.complex(re, im), step), attr)
                    return jnp.real(out), jnp.imag(out)

                cond_re, cond_im = mixed_condition_number(
                    _real_pair_64,
                    (
                        jnp.real(linear_64).astype(jnp.float64),
                        jnp.imag(linear_64).astype(jnp.float64),
                        jnp.float64(float(dt_32)),
                    ),
                )
                assert_forward_error(
                    (jnp.real(arr64), jnp.imag(arr64)),
                    (np.real(ref), np.imag(ref)),
                    condition=(max(float(cond_re), qcond, 1.0), max(float(cond_im), qcond, 1.0)),
                    what=f"complex64 {name} on L=i*k^3",
                )

    def test_real_operator_control_remains_real_and_matches_closed_form(self) -> None:
        """Real ``L = -k^2`` keeps real-valued coefficients matching 60-digit closed forms."""
        with jax.enable_x64(True):
            modes = np.arange(1, 9, dtype=np.float64)
            linear_np = -(modes**2)
            dt = 0.05
            refs = _closed_form_etdrk4_coeffs(linear_np, dt)
            quad_conds = (1.0, 1.0, *_contour_quadrature_condition(linear_np, dt))
            linear_64 = jnp.asarray(linear_np, dtype=jnp.float64)
            coeffs = etdrk4_coefficients(linear_64, dt)
            for name, ref, qcond in zip(
                ("exp_full", "exp_half", "coef_q", "coef_f1", "coef_f2", "coef_f3"),
                refs,
                quad_conds,
                strict=True,
            ):
                arr = getattr(coeffs, name)
                assert arr.dtype == jnp.float64, f"{name} expected float64, got {arr.dtype}"
                cond = mixed_condition_number(
                    lambda pair, attr=name: getattr(etdrk4_coefficients(pair[0], pair[1]), attr),
                    (linear_64, jnp.float64(dt)),
                )
                assert_forward_error(
                    arr,
                    ref,
                    condition=max(float(cond), qcond, 1.0),
                    what=f"real float64 {name} on L=-k^2",
                )

            # Float32 real L retains float32 dtype and matches the 60-digit reference.
            linear_32 = jnp.asarray(linear_np, dtype=jnp.float32)
            dt_32 = jnp.float32(dt)
            coeffs_32 = etdrk4_coefficients(linear_32, dt_32)
            refs_32 = _closed_form_etdrk4_coeffs(
                np.asarray(linear_32, dtype=np.float64), float(dt_32)
            )
            for name, ref, qcond in zip(
                ("exp_full", "exp_half", "coef_q", "coef_f1", "coef_f2", "coef_f3"),
                refs_32,
                quad_conds,
                strict=True,
            ):
                arr32 = getattr(coeffs_32, name)
                assert arr32.dtype == jnp.float32, f"{name} expected float32, got {arr32.dtype}"
                cond32 = mixed_condition_number(
                    lambda pair, attr=name: getattr(etdrk4_coefficients(pair[0], pair[1]), attr),
                    (linear_32.astype(jnp.float64), jnp.float64(float(dt_32))),
                )
                assert_forward_error(
                    arr32,
                    ref,
                    condition=max(float(cond32), qcond, 1.0),
                    what=f"real float32 {name} on L=-k^2",
                )

    def test_complex_coefficients_jit_vmap_grad_and_trace_count(self) -> None:
        """``jit``, ``vmap(dt)``, ``grad(dt)``, ``grad(L)``, and trace count hold on complex ``L``."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            modes = np.arange(1, 9, dtype=np.float64)
            linear_128 = jnp.asarray(1j * (modes**3), dtype=jnp.complex128)
            dt = jnp.float64(0.05)

            # Trace count: 1 trace on first call, 0 retraces for new dt, 1 retrace for complex64.
            counter = TraceCounter()

            def _coeffs_tuple(lin: jax.Array, step: jax.Array) -> tuple[jax.Array, ...]:
                c = etdrk4_coefficients(lin, step)
                return (c.exp_full, c.exp_half, c.coef_q, c.coef_f1, c.coef_f2, c.coef_f3)

            jitted_coeffs = jax.jit(counter.wrap(_coeffs_tuple))

            with counter.expect(new_traces=1):
                out_jit = jitted_coeffs(linear_128, dt)
            with counter.expect(new_traces=0):
                _ = jitted_coeffs(linear_128, jnp.float64(0.08))
            with counter.expect(new_traces=1):
                _ = jitted_coeffs(linear_128.astype(jnp.complex64), jnp.float32(0.05))

            eager = etdrk4_coefficients(linear_128, dt)
            for a, b in zip(
                out_jit,
                (
                    eager.exp_full,
                    eager.exp_half,
                    eager.coef_q,
                    eager.coef_f1,
                    eager.coef_f2,
                    eager.coef_f3,
                ),
                strict=True,
            ):
                assert_forward_error(
                    (jnp.real(a), jnp.imag(a)),
                    (np.real(np.asarray(b)), np.imag(np.asarray(b))),
                    condition=1.0,
                    what="ETDRK4 jit vs eager",
                )

            # vmap over dt matches per-dt loop.
            dts = jnp.asarray([0.02, 0.05, 0.1], dtype=jnp.float64)
            vmapped = jax.vmap(lambda s: etdrk4_coefficients(linear_128, s))(dts)
            for idx, step in enumerate(dts):
                ref_c = etdrk4_coefficients(linear_128, step)
                for attr in ("exp_full", "exp_half", "coef_q", "coef_f1", "coef_f2", "coef_f3"):
                    got_v = getattr(vmapped, attr)[idx]
                    ref_v = np.asarray(getattr(ref_c, attr))
                    assert_forward_error(
                        (jnp.real(got_v), jnp.imag(got_v)),
                        (np.real(ref_v), np.imag(ref_v)),
                        condition=1.0,
                        what=f"vmap(dt) {attr}[{idx}]",
                    )

            # grad w.r.t. dt and complex L against 60-digit mpmath.diff closed-form derivatives.
            weights_np = np.linspace(0.5, 1.5, len(modes), dtype=np.float64)
            weights = jnp.asarray(weights_np, dtype=jnp.float64)
            linear_np = 1j * (modes**3)
            ref_d_dt, ref_d_re, ref_d_im = _closed_form_etdrk4_scalar_loss_grads(
                linear_np, float(dt), weights_np
            )
            max_qcond = max(_contour_quadrature_condition(linear_np, float(dt)))

            def scalar_loss(lin: jax.Array, step: jax.Array) -> jax.Array:
                c = etdrk4_coefficients(lin, step)
                total = c.exp_full + c.exp_half + c.coef_q + c.coef_f1 + c.coef_f2 + c.coef_f3
                return jnp.sum(weights * (jnp.real(total) + 0.5 * jnp.imag(total)))

            def _grad_dt_map(inputs: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
                re, im, step = inputs
                return jax.grad(scalar_loss, argnums=1)(jax.lax.complex(re, im), step)

            g_dt = jax.grad(scalar_loss, argnums=1)(linear_128, dt)
            cond_g_dt = mixed_condition_number(
                _grad_dt_map,
                (jnp.real(linear_128), jnp.imag(linear_128), dt),
            )
            assert_forward_error(
                g_dt,
                ref_d_dt,
                condition=max(float(cond_g_dt), max_qcond, 1.0),
                what="ETDRK4 grad w.r.t. dt against 60-digit mpmath.diff",
            )

            g_lin = jax.grad(scalar_loss, argnums=0)(linear_128, dt)
            # JAX returns the conjugate Wirtinger gradient (dL/dx - i dL/dy), so the
            # real directional derivative along dL = dx + i dy is Re(sum(g_lin * dL)).
            for label, direction, ref_dir in (
                ("real_dir", jnp.ones_like(linear_128), ref_d_re),
                ("imag_dir", 1j * jnp.ones_like(linear_128), ref_d_im),
            ):

                def _grad_dir_map(
                    inputs: tuple[jax.Array, jax.Array, jax.Array],
                    vec: jax.Array = direction,
                ) -> jax.Array:
                    re, im, step = inputs
                    g = jax.grad(scalar_loss, argnums=0)(jax.lax.complex(re, im), step)
                    return jnp.real(jnp.sum(g * vec))

                ad_dir = jnp.real(jnp.sum(g_lin * direction))
                cond_dir = mixed_condition_number(
                    _grad_dir_map,
                    (jnp.real(linear_128), jnp.imag(linear_128), dt),
                )
                assert_forward_error(
                    ad_dir,
                    ref_dir,
                    condition=max(float(cond_dir), max_qcond, 1.0),
                    what=f"ETDRK4 grad along {label} against 60-digit mpmath.diff",
                )


class TestETDRK4MemoryBudget:
    """Verify 3D ETDRK4 coefficient build temporary memory is O(modes), not O(M * modes)."""

    def test_3d_coefficient_build_temp_memory_scales_with_modes_not_contour_points(self) -> None:
        """Compiled XLA temporary memory stays within the 6-grid scan live-buffer budget.

        Live-buffer count ``k = 6`` for the ``jax.lax.scan`` contour loop:
        - 1 grid for ``dt * linear_operator`` held live across the scan body;
        - 1 grid for the per-root contour temporary (``z = dt * L + root`` / ``exp(z)``);
        - 4 grids worst-case for the four scan carry accumulators ``(q, f1, f2, f3)`` if
          a backend does not alias carry buffers into outputs.
        By contrast, materialising ``(num_contour_points, *shape)`` at ``M = 32`` requires
        at least ``32`` complex grids (``66 MiB`` at ``(64, 64, 33)`` in ``complex128``).
        """
        with jax.enable_x64(True):
            shape = (64, 64, 33)
            linear = jnp.zeros(shape, dtype=jnp.complex128)
            compiled = jax.jit(etdrk4_coefficients).lower(linear, jnp.float64(0.05)).compile()
            mem = compiled.memory_analysis()
            assert mem is not None
            one_complex_grid_bytes = int(np.prod(shape)) * np.dtype(np.complex128).itemsize
            max_live_grids = 6
            assert mem.temp_size_in_bytes <= max_live_grids * one_complex_grid_bytes, (
                f"ETDRK4 temp_size_in_bytes={mem.temp_size_in_bytes} exceeds "
                f"{max_live_grids} * one_complex_grid_bytes="
                f"{max_live_grids * one_complex_grid_bytes}"
            )

    def test_single_precision_strict_promotion_jit_vmap_grad_and_trace_count(self) -> None:
        """``float32`` and ``complex64`` pass ``jit``, ``vmap(dt)``, and ``grad`` under strict promotion."""
        with jax.numpy_dtype_promotion("strict"):
            modes = np.arange(1, 9, dtype=np.float32)
            for label, lin in (
                ("float32", jnp.asarray(-(modes**2), dtype=jnp.float32)),
                ("complex64", jnp.asarray(1j * (modes**3), dtype=jnp.complex64)),
            ):
                dt = jnp.float32(0.05)
                counter = TraceCounter()

                def _coeffs_tuple(op: jax.Array, step: jax.Array) -> tuple[jax.Array, ...]:
                    c = etdrk4_coefficients(op, step)
                    return (
                        c.exp_full,
                        c.exp_half,
                        c.coef_q,
                        c.coef_f1,
                        c.coef_f2,
                        c.coef_f3,
                    )

                jitted = jax.jit(counter.wrap(_coeffs_tuple))
                with counter.expect(new_traces=1):
                    first = jitted(lin, dt)
                with counter.expect(new_traces=0):
                    _ = jitted(lin, jnp.float32(0.08))
                for arr in first:
                    assert arr.dtype == lin.dtype
                    assert bool(jnp.all(jnp.isfinite(arr)))

                dts = jnp.asarray([0.02, 0.05, 0.1], dtype=jnp.float32)
                vmapped = jax.vmap(lambda s, op=lin: etdrk4_coefficients(op, s))(dts)
                for idx, step in enumerate(dts):
                    ref_c = etdrk4_coefficients(lin, step)
                    for attr in ("exp_full", "exp_half", "coef_q", "coef_f1", "coef_f2", "coef_f3"):
                        got_v = getattr(vmapped, attr)[idx]
                        ref_v = getattr(ref_c, attr)
                        if jnp.iscomplexobj(lin):
                            assert_forward_error(
                                (jnp.real(got_v), jnp.imag(got_v)),
                                (np.real(np.asarray(ref_v)), np.imag(np.asarray(ref_v))),
                                condition=1.0,
                                what=f"{label} vmap(dt) {attr}[{idx}]",
                            )
                        else:
                            assert_forward_error(
                                got_v,
                                np.asarray(ref_v, dtype=np.float64),
                                condition=1.0,
                                what=f"{label} vmap(dt) {attr}[{idx}]",
                            )

                def _loss(op: jax.Array, step: jax.Array) -> jax.Array:
                    c = etdrk4_coefficients(op, step)
                    total = c.exp_full + c.exp_half + c.coef_q + c.coef_f1 + c.coef_f2 + c.coef_f3
                    return jnp.sum(jnp.real(total) + 0.5 * jnp.imag(total))

                g_lin, g_dt = jax.jit(jax.grad(_loss, argnums=(0, 1)))(lin, dt)
                assert g_lin.dtype == lin.dtype
                assert g_dt.dtype == jnp.float32
                assert bool(jnp.all(jnp.isfinite(g_lin)))
                assert bool(jnp.isfinite(g_dt))

    def test_real_operator_scans_half_circle_and_rejects_odd_contour_points(self) -> None:
        """Real ``L`` scans ``M // 2`` upper-half roots (Kassam-Trefethen §2); complex scans ``M``."""
        real_lin = jnp.asarray([-1.0, -0.1, 0.0], dtype=jnp.float32)
        complex_lin = jnp.asarray([1j, -2j, 0.0j], dtype=jnp.complex64)
        dt = jnp.float32(0.05)

        def _scan_lengths(op: jax.Array, m: int) -> list[int]:
            jaxpr = jax.make_jaxpr(lambda x, s: etdrk4_coefficients(x, s, num_contour_points=m))(
                op, dt
            ).jaxpr
            return [int(eqn.params["length"]) for eqn in jaxpr.eqns if eqn.primitive.name == "scan"]

        assert _scan_lengths(real_lin, 32) == [16]
        assert _scan_lengths(complex_lin, 32) == [32]
        assert _scan_lengths(real_lin, 16) == [8]
        assert _scan_lengths(complex_lin, 16) == [16]

        for bad_val in (0, -2, 1, 3, 31):
            with pytest.raises(ValueError, match="even integer"):
                etdrk4_coefficients(real_lin, dt, num_contour_points=bad_val)
            with pytest.raises(ValueError, match="even integer"):
                etdrk4_coefficients(complex_lin, dt, num_contour_points=bad_val)
        with pytest.raises(TypeError, match="num_contour_points"):
            etdrk4_coefficients(real_lin, dt, num_contour_points=True)
