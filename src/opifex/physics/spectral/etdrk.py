"""General exponential time-differencing (ETDRK4) integrator for semilinear PDEs.

Integrates ``u_t = L u + N(u)`` on a periodic torus, where ``L`` is *diagonal in
Fourier space* (a precomputed multiplier array, one entry per mode) and ``N`` is
a pseudo-spectral nonlinear term (a callable ``u_hat -> N_hat``). The fourth-order
ETDRK scheme of Cox & Matthews evaluates the exponential ``phi``-functions via the
Kassam-Trefethen contour integral so the coefficients stay accurate even where
``|L|`` is tiny (the naive ``(e^z - 1)/z`` forms cancel catastrophically there).

This module is deliberately FFT-agnostic: it performs only elementwise Fourier
arithmetic, so it works for any spatial dimensionality. The FFT conventions, the
derivative/Laplacian operators and the nonlinear terms live in
:mod:`opifex.physics.spectral.semilinear`; concrete PDE solvers live in
:mod:`opifex.physics.spectral.steppers`.

References:
    S. M. Cox, P. C. Matthews, "Exponential Time Differencing for Stiff
        Systems", J. Comput. Phys. 176, 430-455 (2002).
    A.-K. Kassam, L. N. Trefethen, "Fourth-Order Time-Stepping for Stiff
        PDEs", SIAM J. Sci. Comput. 26, 1214-1233 (2005).
    FourierFlows.jl ``getetdcoeffs`` (``src/timesteppers.jl``) for retaining
        complex contour means when ``L`` is complex and taking the real part
        only when ``L`` is real.
    Cross-checked against exponax (github.com/Ceyron/exponax) in the test suite
        for real operators (Burgers); exponax's ETDRK4 takes the real part of
        each contour term (``exponax/etdrk/_etdrk_4.py``, ``scan_body``), so it
        cannot serve as a reference for complex ``L``.
"""

import operator
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct


NonlinearFun = Callable[[jax.Array], jax.Array]


@struct.dataclass
class ETDRK4Coefficients:
    """Precomputed per-mode ETDRK4 coefficient arrays (all same shape as ``L``)."""

    exp_full: jax.Array  # exp(dt * L)
    exp_half: jax.Array  # exp(dt * L / 2)
    coef_q: jax.Array  # phi_1(dt L / 2) * dt / 2  (predictor weight)
    coef_f1: jax.Array  # final-update weight on N(u_n)
    coef_f2: jax.Array  # final-update weight on the two midpoint stages
    coef_f3: jax.Array  # final-update weight on N(c)


def etdrk4_coefficients(
    linear_operator: jax.Array,
    dt: float | jax.Array,
    *,
    num_contour_points: int = 32,
    contour_radius: float = 1.0,
) -> ETDRK4Coefficients:
    """Build the ETDRK4 coefficients for a Fourier-diagonal linear operator.

    The ``phi``-functions are averaged over ``num_contour_points`` equally spaced
    points on a circle of radius ``contour_radius`` centred on each ``dt * L``
    value (Kassam & Trefethen 2005, §2), which removes the cancellation error of
    the closed forms near ``L = 0`` (e.g. the zero Fourier mode). Following
    ``FourierFlows.jl`` ``getetdcoeffs``, the complex contour mean is preserved
    whenever ``linear_operator`` is complex (e.g. dispersive operators such as
    KdV ``L = i k^3``), scanning all ``num_contour_points`` roots. When
    ``linear_operator`` is real-valued, conjugate symmetry reduces the contour
    average to ``num_contour_points // 2`` upper-half roots at angles
    ``pi * (j - 1/2) / (num_contour_points // 2)`` (Kassam & Trefethen 2005,
    §2, ``kursiv.m``) before taking the real part.

    Args:
        linear_operator: Fourier-diagonal linear operator ``L`` (any shape).
        dt: Time-step size (scalar float or JAX array).
        num_contour_points: Full-circle count of contour points for the ``phi``
            integrals (must be a positive even integer).
        contour_radius: Radius of the contour circle.

    Returns:
        The precomputed :class:`ETDRK4Coefficients`, with every field cast to
        ``linear_operator.dtype``.

    Raises:
        TypeError: If ``num_contour_points`` is a ``bool`` or not an integer.
        ValueError: If ``num_contour_points`` is less than ``2`` or odd.
    """
    if isinstance(num_contour_points, bool):
        raise TypeError(f"num_contour_points must be an integer, got {num_contour_points!r}")
    try:
        contour_count = operator.index(num_contour_points)
    except TypeError as exc:
        raise TypeError(
            f"num_contour_points must be an integer, got {num_contour_points!r}"
        ) from exc
    if contour_count < 2 or contour_count % 2 != 0:
        raise ValueError(
            f"num_contour_points must be a positive even integer, got {num_contour_points!r}"
        )

    out_dtype = linear_operator.dtype
    is_complex = jnp.iscomplexobj(linear_operator)
    real_dtype = jnp.finfo(out_dtype).dtype
    complex_dtype = jnp.complex128 if real_dtype == jnp.float64 else jnp.complex64

    dt_real = jnp.asarray(dt, dtype=real_dtype)
    dt_out = dt_real.astype(out_dtype)
    dt_l = dt_out * linear_operator
    exp_full = jnp.exp(dt_l)
    exp_half = jnp.exp(dt_l / 2.0)

    if is_complex:
        contour_steps = contour_count
        angles_np = (
            2.0 * np.pi * (np.arange(1, contour_steps + 1, dtype=np.float64) - 0.5) / contour_steps
        )
    else:
        contour_steps = contour_count // 2
        angles_np = (
            np.pi * (np.arange(1, contour_steps + 1, dtype=np.float64) - 0.5) / contour_steps
        )
    roots = jnp.asarray(contour_radius * np.exp(1j * angles_np), dtype=complex_dtype)
    dt_l_complex = dt_l.astype(complex_dtype)
    zero_acc = jnp.zeros(linear_operator.shape, dtype=out_dtype)

    # Accumulate the four Kassam-Trefethen contour sums inside jax.lax.scan (following
    # exponax/etdrk/_etdrk_4.py scan_body, while retaining the complex contour mean for
    # complex L per FourierFlows.jl getetdcoeffs and exploiting upper-half conjugate
    # symmetry for real L per Kassam & Trefethen 2005 Section 2 / kursiv.m) so XLA
    # temporary memory stays O(modes) instead of materialising (M, *L.shape).
    def _contour_step(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        root: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], None]:
        acc_q, acc_f1, acc_f2, acc_f3 = carry
        z = dt_l_complex + root
        exp_z = jnp.exp(z)
        z_sq = z * z
        z_cubed = z_sq * z
        q_term = (jnp.exp(z / 2.0) - 1.0) / z
        f1_term = (-4.0 - z + exp_z * (4.0 - 3.0 * z + z_sq)) / z_cubed
        f2_term = (2.0 + z + exp_z * (-2.0 + z)) / z_cubed
        f3_term = (-4.0 - 3.0 * z - z_sq + exp_z * (4.0 - z)) / z_cubed
        if is_complex:
            return (acc_q + q_term, acc_f1 + f1_term, acc_f2 + f2_term, acc_f3 + f3_term), None
        return (
            acc_q + jnp.real(q_term),
            acc_f1 + jnp.real(f1_term),
            acc_f2 + jnp.real(f2_term),
            acc_f3 + jnp.real(f3_term),
        ), None

    (sum_q, sum_f1, sum_f2, sum_f3), _ = jax.lax.scan(
        _contour_step,
        (zero_acc, zero_acc, zero_acc, zero_acc),
        roots,
    )
    scale = (dt_real / float(contour_steps)).astype(out_dtype)
    return ETDRK4Coefficients(
        exp_full.astype(out_dtype),
        exp_half.astype(out_dtype),
        (scale * sum_q).astype(out_dtype),
        (scale * sum_f1).astype(out_dtype),
        (scale * sum_f2).astype(out_dtype),
        (scale * sum_f3).astype(out_dtype),
    )


def etdrk4_step(
    u_hat: jax.Array,
    coefficients: ETDRK4Coefficients,
    nonlinear_fun: NonlinearFun,
) -> jax.Array:
    """Advance the Fourier-space state ``u_hat`` by one ETDRK4 step."""
    c = coefficients
    n_u = nonlinear_fun(u_hat)
    stage_a = c.exp_half * u_hat + c.coef_q * n_u
    n_a = nonlinear_fun(stage_a)
    stage_b = c.exp_half * u_hat + c.coef_q * n_a
    n_b = nonlinear_fun(stage_b)
    stage_c = c.exp_half * stage_a + c.coef_q * (2.0 * n_b - n_u)
    n_c = nonlinear_fun(stage_c)
    return c.exp_full * u_hat + c.coef_f1 * n_u + 2.0 * c.coef_f2 * (n_a + n_b) + c.coef_f3 * n_c


def integrate_etdrk4(
    linear_operator: jax.Array,
    nonlinear_fun: NonlinearFun,
    u_hat0: jax.Array,
    dt: float | jax.Array,
    num_steps: int,
    *,
    num_contour_points: int = 32,
) -> jax.Array:
    """Integrate ``u_t = L u + N(u)`` and return the full Fourier-space trajectory.

    Args:
        linear_operator: Fourier-diagonal ``L`` (broadcasts against ``u_hat0``).
        nonlinear_fun: Pseudo-spectral nonlinear term ``u_hat -> N_hat``.
        u_hat0: Initial Fourier-space state.
        dt: Time-step size.
        num_steps: Number of steps to take.
        num_contour_points: Contour points for the coefficient ``phi`` integrals.

    Returns:
        Trajectory of shape ``(num_steps, *u_hat0.shape)`` (excluding the initial
        state), one Fourier-space state per step. ``lax.scan``-based, so the call
        is ``jit``/``vmap``-compatible.
    """
    coefficients = etdrk4_coefficients(linear_operator, dt, num_contour_points=num_contour_points)

    def body(state: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
        next_state = etdrk4_step(state, coefficients, nonlinear_fun)
        return next_state, next_state

    _, trajectory = jax.lax.scan(body, u_hat0, None, length=num_steps)
    return trajectory


__all__ = [
    "ETDRK4Coefficients",
    "NonlinearFun",
    "etdrk4_coefficients",
    "etdrk4_step",
    "integrate_etdrk4",
]
