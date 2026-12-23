r"""Clean-room k-space pseudospectral acoustic wave solver with power-law absorption.

Implements dispersion-free k-space time stepping (Mast et al. 2001) and causal
fractional-Laplacian power-law absorption and dispersion (Treeby & Cox 2010, Eqs. 19-22)
in pure JAX on top of :func:`jax.lax.scan` and :func:`jax.checkpoint`.

References:
    * Mast, T. D., Souriau, L. P., Liu, D.-L. D., Tabei, M., Nachman, A. I., & Waag, R. C.
      (2001). "A k-space method for large-scale models of wave propagation in tissue."
      *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 48(2), 341-354.
    * Treeby, B. E., & Cox, B. T. (2010). "Modeling power law absorption and dispersion for
      acoustic propagation using the fractional Laplacian." *J. Acoust. Soc. Am.* 127(5),
      2741-2748.
"""

import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp

from opifex.core.spectral.spectral_utils import wavenumber_grid


def _rfft_wavenumber_magnitude(
    shape: tuple[int, ...],
    spacing: Sequence[float],
    dtype: jnp.dtype,
) -> jax.Array:
    """Build real-FFT angular wavenumber magnitude ``|k|`` for an N-D grid."""
    if len(shape) != len(spacing):
        raise ValueError(
            f"Grid shape rank {len(shape)} does not match spacing length {len(spacing)}."
        )
    if any(dx <= 0.0 for dx in spacing):
        raise ValueError(f"All grid spacings must be strictly positive; got {tuple(spacing)}.")
    if 1 <= len(shape) <= 3:
        k_mag = wavenumber_grid(shape, list(spacing), magnitude=True)
        if not isinstance(k_mag, jax.Array):
            raise TypeError(
                f"Expected wavenumber_grid(..., magnitude=True) to return jax.Array, "
                f"got {type(k_mag).__name__}."
            )
        return k_mag.astype(dtype)

    two_pi = jnp.asarray(2.0 * math.pi, dtype=dtype)
    axes_k: list[jax.Array] = []
    for axis, (n_pts, dx) in enumerate(zip(shape, spacing, strict=True)):
        d_val = jnp.asarray(dx, dtype=dtype)
        freq = (
            jnp.fft.rfftfreq(n_pts, d=d_val)
            if axis == len(shape) - 1
            else jnp.fft.fftfreq(n_pts, d=d_val)
        ).astype(dtype)
        axes_k.append(two_pi * freq)
    grids = jnp.meshgrid(*axes_k, indexing="ij")
    k_sq = sum((g * g for g in grids), jnp.zeros_like(grids[0]))
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    pos = k_sq > zero
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, k_sq, one)), zero)


def kspace_correction_factor(
    k_mag: jax.Array,
    c_ref: jax.Array | float,
    dt: jax.Array | float,
) -> jax.Array:
    r"""Compute the Mast et al. (2001) k-space multiplier :math:`\kappa(\mathbf{k})`.

    Evaluates :math:`\operatorname{sinc}(c_{\text{ref}} \Delta t |\mathbf{k}| / (2\pi))`
    using normalized :func:`jax.numpy.sinc` so :math:`\kappa(0) = 1` smoothly with zero
    ``0 / 0`` singularity.

    Args:
        k_mag: Angular wavenumber magnitude array :math:`|\mathbf{k}|`.
        c_ref: Reference sound speed :math:`c_{\text{ref}}`.
        dt: Time step :math:`\Delta t`.

    Returns:
        Array of k-space correction factors matching ``k_mag.shape`` and ``k_mag.dtype``.
    """
    dtype = k_mag.dtype
    scale = (
        jnp.asarray(c_ref, dtype=dtype)
        * jnp.asarray(dt, dtype=dtype)
        / jnp.asarray(2.0 * math.pi, dtype=dtype)
    )
    return jnp.sinc(scale * k_mag)


def kspace_laplacian(
    field: jax.Array,
    spacing: Sequence[float],
    c_ref: jax.Array | float,
    dt: jax.Array | float,
) -> jax.Array:
    r"""Apply the k-space dispersion-corrected Laplacian :math:`\nabla_\kappa^2 p`.

    Args:
        field: Real-valued N-D acoustic pressure field of shape ``(n_1, ..., n_d)``.
        spacing: Physical grid spacing ``(dx_1, ..., dx_d)``.
        c_ref: Reference sound speed used in the k-space multiplier.
        dt: Time step :math:`\Delta t`.

    Returns:
        Dispersion-corrected Laplacian matching ``field.shape`` and ``field.dtype``.
    """
    dtype = field.dtype
    k_mag = _rfft_wavenumber_magnitude(field.shape, spacing, dtype)
    kappa = kspace_correction_factor(k_mag, c_ref, dt)
    spec = jnp.fft.rfftn(field)
    mult = (-(k_mag * k_mag) * (kappa * kappa)).astype(spec.dtype)
    return jnp.fft.irfftn(spec * mult, s=field.shape).astype(dtype)


def _power_law_absorption_rhs(
    p_curr: jax.Array,
    p_prev: jax.Array,
    k_mag: jax.Array,
    dt: jax.Array,
    sound_speed: jax.Array,
    *,
    alpha_0: jax.Array | float,
    power_y: float,
) -> jax.Array:
    """Evaluate Treeby & Cox (2010, Eqs. 19-21) fractional-Laplacian absorption + dispersion."""
    dtype = p_curr.dtype
    if isinstance(alpha_0, (int, float)) and alpha_0 == 0.0:
        return jnp.zeros_like(p_curr)

    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    pos_k = k_mag > zero
    safe_k = jnp.where(pos_k, k_mag, one)
    y_val = jnp.asarray(power_y, dtype=dtype)
    a0 = jnp.asarray(alpha_0, dtype=dtype)

    k_pow_y = jnp.where(pos_k, jnp.power(safe_k, y_val), zero)
    dp_dt = (p_curr - p_prev) / dt
    tau = jnp.asarray(-2.0, dtype=dtype) * a0 * jnp.power(sound_speed, y_val - one)
    dp_spec = jnp.fft.rfftn(dp_dt)
    loss_term = tau * jnp.fft.irfftn(
        dp_spec * k_pow_y.astype(dp_spec.dtype), s=p_curr.shape
    ).astype(dtype)

    if abs(power_y - 2.0) < 1e-12:
        # Classical thermoviscous (Stokes) limit y = 2: dispersion term vanishes identically.
        return loss_term

    k_pow_yp1 = jnp.where(pos_k, jnp.power(safe_k, y_val + one), zero)
    eta = (
        jnp.asarray(2.0 * math.tan(0.5 * math.pi * power_y), dtype=dtype)
        * a0
        * jnp.power(sound_speed, y_val)
    )
    p_spec = jnp.fft.rfftn(p_curr)
    disp_term = eta * jnp.fft.irfftn(
        p_spec * k_pow_yp1.astype(p_spec.dtype), s=p_curr.shape
    ).astype(dtype)
    return loss_term + disp_term


def kspace_wave_solve(  # noqa: PLR0913
    p0: jax.Array,
    v0: jax.Array,
    sound_speed: jax.Array,
    spacing: Sequence[float],
    dt: jax.Array | float,
    num_steps: int,
    *,
    source_fn: Callable[[jax.Array], jax.Array] | None = None,
    alpha_0: jax.Array | float = 0.0,
    power_y: float = 1.5,
    sponge_mask: jax.Array | None = None,
    c_ref: jax.Array | float | None = None,
    checkpoint: bool = True,
) -> tuple[jax.Array, jax.Array]:
    r"""Integrate the N-D k-space acoustic wave equation with optional power-law absorption.

    Advances :math:`\partial_{tt} p = c^2 \nabla_\kappa^2 p + c^2 \mathcal{L}_{\text{abs}} + s`
    via a k-space leapfrog integrator with exact homogeneous k-space initialization
    :math:`p^{-1} = \mathcal{F}^{-1}[\cos(c_{\text{ref}}|\mathbf{k}|\Delta t) \hat{p}^0
    - \Delta t \operatorname{sinc}(c_{\text{ref}}|\mathbf{k}|\Delta t/\pi)\hat{v}^0]`
    plus an :math:`O(\Delta t^2)` correction for heterogeneity, absorption, or sources.

    Args:
        p0: Initial pressure field of shape ``(n_1, ..., n_d)``.
        v0: Initial time derivative :math:`\partial_t p(0)` matching ``p0.shape``.
        sound_speed: Spatially varying (or scalar-broadcastable) sound speed :math:`c(\mathbf{r})`.
        spacing: Grid spacing ``(dx_1, ..., dx_d)``.
        dt: Positive time step :math:`\Delta t` (float or traced scalar array).
        num_steps: Number of time steps to advance (static under ``jax.jit``).
        source_fn: Optional callable ``step_idx -> s(r, t_n)`` returning a source field
            matching ``p0.shape``.
        alpha_0: Power-law absorption prefactor :math:`\alpha_0 \ge 0` (float or traced scalar).
        power_y: Power-law exponent :math:`y \in (1, 2]` (default ``1.5``; ``2.0`` is
            dispersionless Stokes attenuation).
        sponge_mask: Optional multiplicative absorbing boundary taper in ``[0, 1]``
            (e.g. from :func:`opifex.physics.absorbing.cerjan_sponge_profile`).
        c_ref: Optional scalar reference sound speed for the k-space multiplier
            (defaults to ``max(sound_speed)``).
        checkpoint: Rematerialize each time step during reverse-mode AD (default ``True``).

    Returns:
        Tuple ``(p_final, p_prev)`` at time ``num_steps * dt`` and ``(num_steps - 1) * dt``.

    Raises:
        ValueError: If concrete ``dt <= 0``, ``num_steps < 1``, concrete ``alpha_0 < 0``,
            or ``power_y`` is outside ``(1, 2]``.
    """
    try:
        bad_dt = bool(jnp.asarray(dt) <= 0.0)
    except jax.errors.TracerBoolConversionError:
        bad_dt = False
    if bad_dt:
        raise ValueError(f"dt must be strictly positive; got {dt}.")
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1; got {num_steps}.")
    try:
        bad_alpha = bool(jnp.asarray(alpha_0) < 0.0)
    except jax.errors.TracerBoolConversionError:
        bad_alpha = False
    if bad_alpha:
        raise ValueError(f"alpha_0 must be non-negative; got {alpha_0}.")
    if not (1.0 < power_y <= 2.0):
        raise ValueError(f"power_y must lie in (1, 2]; got {power_y}.")

    dtype = p0.dtype
    dt_arr = jnp.asarray(dt, dtype=dtype)
    c_arr = jnp.broadcast_to(jnp.asarray(sound_speed, dtype=dtype), p0.shape)
    c_sq = c_arr * c_arr
    c_ref_arr = jnp.max(c_arr) if c_ref is None else jnp.asarray(c_ref, dtype=dtype)
    k_mag = _rfft_wavenumber_magnitude(p0.shape, spacing, dtype)
    kappa = kspace_correction_factor(k_mag, c_ref_arr, dt_arr)
    lap_mult = -(k_mag * k_mag) * (kappa * kappa)
    taper = jnp.ones_like(p0) if sponge_mask is None else sponge_mask.astype(dtype)

    def _accel(p_curr: jax.Array, p_prev_for_abs: jax.Array, step_idx: jax.Array) -> jax.Array:
        p_spec = jnp.fft.rfftn(p_curr)
        lap = jnp.fft.irfftn(p_spec * lap_mult.astype(p_spec.dtype), s=p0.shape).astype(dtype)
        abs_term = _power_law_absorption_rhs(
            p_curr,
            p_prev_for_abs,
            k_mag,
            dt_arr,
            c_arr,
            alpha_0=alpha_0,
            power_y=power_y,
        )
        src = jnp.zeros_like(p0) if source_fn is None else source_fn(step_idx).astype(dtype)
        return c_sq * (lap + abs_term) + src

    # Exact homogeneous k-space initialization (zero phase dispersion for constant c, alpha_0=0)
    # plus O(dt^2) correction for spatial heterogeneity, absorption, or external sources.
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    p0_spec = jnp.fft.rfftn(p0)
    v0_spec = jnp.fft.rfftn(v0.astype(dtype))
    omega_dt = c_ref_arr * k_mag * dt_arr
    cos_mult = jnp.cos(omega_dt).astype(p0_spec.dtype)
    sinc_mult = (dt_arr * jnp.sinc(omega_dt / jnp.asarray(math.pi, dtype=dtype))).astype(
        v0_spec.dtype
    )
    p_hom_prev = jnp.fft.irfftn(cos_mult * p0_spec - sinc_mult * v0_spec, s=p0.shape).astype(dtype)
    lap0_ref = (c_ref_arr * c_ref_arr) * jnp.fft.irfftn(
        p0_spec * lap_mult.astype(p0_spec.dtype), s=p0.shape
    ).astype(dtype)
    a0 = _accel(p0, p_hom_prev, jnp.int32(0))
    p_prev_init = p_hom_prev + half * (dt_arr * dt_arr) * (a0 - lap0_ref)

    def _step(
        carry: tuple[jax.Array, jax.Array],
        step_idx: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        p_curr, p_prev = carry
        acc = _accel(p_curr, p_prev, step_idx)
        p_next = (two * p_curr - p_prev + (dt_arr * dt_arr) * acc) * taper
        return (p_next, p_curr * taper), None

    step_fn = jax.checkpoint(_step) if checkpoint else _step
    (p_final, p_prev_final), _ = jax.lax.scan(
        step_fn, (p0, p_prev_init), jnp.arange(num_steps, dtype=jnp.int32)
    )
    return p_final, p_prev_final


__all__ = [
    "kspace_correction_factor",
    "kspace_laplacian",
    "kspace_wave_solve",
]
