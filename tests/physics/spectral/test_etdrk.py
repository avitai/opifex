"""Analytical tests for the general ETDRK4 integrator.

For a purely linear PDE (``N = 0``) ETDRK4 reduces to ``u_hat <- exp(dt L) u_hat``,
so it must reproduce the exact solution to machine precision. These tests pin that
exactness on diffusion (real eigenvalues) and advection (imaginary eigenvalues),
which together exercise the contour-integral coefficients away from and along the
imaginary axis. Written before the implementation was trusted: the ground truth is
the analytic propagator, not the code.
"""

import decimal
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from opifex.physics.spectral.etdrk import etdrk4_coefficients, integrate_etdrk4
from opifex.physics.spectral.semilinear import (
    first_derivative_operator,
    laplace_operator,
    rfft_wavenumbers,
)


def _dec_sin_cos(y: Decimal) -> tuple[Decimal, Decimal]:
    """Evaluate ``(sin(y), cos(y))`` via range-reduced Taylor series at active Decimal precision."""

    # Compute pi to active precision via Machin's formula: pi/4 = 4*atan(1/5) - atan(1/239).
    def _atan_inv(inv_x: int) -> Decimal:
        x_sq = Decimal(inv_x * inv_x)
        term = Decimal(1) / Decimal(inv_x)
        total = term
        k = 1
        while True:
            term = -term / x_sq
            delta = term / Decimal(2 * k + 1)
            if delta == 0:
                break
            total += delta
            k += 1
        return total

    two_pi = Decimal(8) * (Decimal(4) * _atan_inv(5) - _atan_inv(239))
    y_red = y % two_pi
    y_sq = y_red * y_red
    sin_term = y_red
    cos_term = Decimal(1)
    sin_sum = sin_term
    cos_sum = cos_term
    k = 1
    while True:
        cos_term = -cos_term * y_sq / Decimal((2 * k - 1) * (2 * k))
        sin_term = -sin_term * y_sq / Decimal((2 * k) * (2 * k + 1))
        if cos_term == 0 and sin_term == 0:
            break
        cos_sum += cos_term
        sin_sum += sin_term
        k += 1
    return sin_sum, cos_sum


def _dec_complex_exp(re: Decimal, im: Decimal) -> tuple[Decimal, Decimal]:
    """Return ``exp(re + i im)`` as a ``(real, imag)`` pair at active Decimal precision."""
    mag = re.exp()
    if im == 0:
        return mag, Decimal(0)
    sin_y, cos_y = _dec_sin_cos(im)
    return mag * cos_y, mag * sin_y


def _dec_cmul(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _dec_cdiv(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    denom = b[0] * b[0] + b[1] * b[1]
    return (a[0] * b[0] + a[1] * b[1]) / denom, (a[1] * b[0] - a[0] * b[1]) / denom


def _dec_cadd(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return a[0] + b[0], a[1] + b[1]


def _dec_csub(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
    return a[0] - b[0], a[1] - b[1]


def _closed_form_etdrk4_coeffs(
    linear_np: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact closed-form ETDRK4 coefficients at 60-digit precision for nonzero ``L``."""
    is_complex = np.iscomplexobj(linear_np)
    out_dtype = np.complex128 if is_complex else np.float64
    res = [np.empty(linear_np.shape, dtype=out_dtype) for _ in range(6)]
    with decimal.localcontext(prec=60):
        dt_d = Decimal.from_float(float(dt))
        one = (Decimal(1), Decimal(0))
        two = (Decimal(2), Decimal(0))
        three = (Decimal(3), Decimal(0))
        four = (Decimal(4), Decimal(0))
        dt_c = (dt_d, Decimal(0))
        for idx, val in np.ndenumerate(linear_np):
            z = (
                dt_d * Decimal.from_float(float(np.real(val))),
                dt_d * Decimal.from_float(float(np.imag(val))),
            )
            z_half = (z[0] / Decimal(2), z[1] / Decimal(2))
            e_full = _dec_complex_exp(z[0], z[1])
            e_half = _dec_complex_exp(z_half[0], z_half[1])
            z2 = _dec_cmul(z, z)
            z3 = _dec_cmul(z2, z)
            q = _dec_cmul(dt_c, _dec_cdiv(_dec_csub(e_half, one), z))
            p1 = _dec_cadd(_dec_csub(four, _dec_cmul(three, z)), z2)
            f1 = _dec_cmul(
                dt_c,
                _dec_cdiv(_dec_cadd((-four[0] - z[0], -z[1]), _dec_cmul(e_full, p1)), z3),
            )
            p2 = (-two[0] + z[0], z[1])
            f2 = _dec_cmul(
                dt_c,
                _dec_cdiv(_dec_cadd((two[0] + z[0], z[1]), _dec_cmul(e_full, p2)), z3),
            )
            p3 = (four[0] - z[0], -z[1])
            num3_lead = (-four[0] - Decimal(3) * z[0] - z2[0], -Decimal(3) * z[1] - z2[1])
            f3 = _dec_cmul(
                dt_c,
                _dec_cdiv(_dec_cadd(num3_lead, _dec_cmul(e_full, p3)), z3),
            )
            for out_arr, cval in zip(res, (e_full, e_half, q, f1, f2, f3), strict=True):
                out_arr[idx] = (
                    complex(float(cval[0]), float(cval[1])) if is_complex else float(cval[0])
                )
    return tuple(res)  # type: ignore[return-value]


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
        conds.append(float(np.max(num / np.maximum(den, 1e-30))))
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

        # Complex64 preserves complex64 dtype across all six fields and stays accurate.
        linear_64 = jnp.asarray(linear_np, dtype=jnp.complex64)
        coeffs_64 = etdrk4_coefficients(linear_64, jnp.float32(dt))
        for name in ("exp_full", "exp_half", "coef_q", "coef_f1", "coef_f2", "coef_f3"):
            arr64 = getattr(coeffs_64, name)
            assert arr64.dtype == jnp.complex64, f"{name} expected complex64, got {arr64.dtype}"
            assert bool(jnp.all(jnp.isfinite(arr64)))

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

            # grad w.r.t. dt and complex L against central finite differences.
            weights = jnp.asarray(np.linspace(0.5, 1.5, len(modes)), dtype=jnp.float64)

            def scalar_loss(lin: jax.Array, step: jax.Array) -> jax.Array:
                c = etdrk4_coefficients(lin, step)
                total = c.exp_full + c.exp_half + c.coef_q + c.coef_f1 + c.coef_f2 + c.coef_f3
                return jnp.sum(weights * (jnp.real(total) + 0.5 * jnp.imag(total)))

            g_dt = jax.grad(scalar_loss, argnums=1)(linear_128, dt)
            h = 1e-6
            fd_dt = float(
                (scalar_loss(linear_128, dt + h) - scalar_loss(linear_128, dt - h)) / (2.0 * h)
            )
            fd_dt_half = float(
                (scalar_loss(linear_128, dt + 0.5 * h) - scalar_loss(linear_128, dt - 0.5 * h)) / h
            )
            trunc_dt = abs(fd_dt - fd_dt_half)
            assert abs(float(g_dt) - fd_dt_half) <= 10.0 * max(trunc_dt, 1e-13 * abs(fd_dt_half))

            g_lin = jax.grad(scalar_loss, argnums=0)(linear_128, dt)
            # JAX returns the conjugate Wirtinger gradient (dL/dx - i dL/dy), so the
            # real directional derivative along dL = dx + i dy is Re(sum(g_lin * dL)).
            for label, direction in (
                ("real_dir", jnp.ones_like(linear_128)),
                ("imag_dir", 1j * jnp.ones_like(linear_128)),
            ):
                ad_dir = float(jnp.real(jnp.sum(g_lin * direction)))
                fd_dir = float(
                    (
                        scalar_loss(linear_128 + h * direction, dt)
                        - scalar_loss(linear_128 - h * direction, dt)
                    )
                    / (2.0 * h)
                )
                fd_dir_half = float(
                    (
                        scalar_loss(linear_128 + 0.5 * h * direction, dt)
                        - scalar_loss(linear_128 - 0.5 * h * direction, dt)
                    )
                    / h
                )
                trunc_dir = abs(fd_dir - fd_dir_half)
                assert abs(ad_dir - fd_dir_half) <= 10.0 * max(
                    trunc_dir, 1e-13 * abs(fd_dir_half)
                ), f"{label}: ad={ad_dir}, fd={fd_dir_half}"
