r"""Absorbing boundary layers for wave and hyperbolic PDE solvers.

Provides JAX-native, ``jax.numpy_dtype_promotion("strict")``- and
``jax.debug_nans(True)``-safe absorbing boundary formulations:

* :func:`cerjan_sponge_profile` — Cerjan et al. (1985) multiplicative Gaussian
  taper in an ``N``-D boundary rim.
* :func:`telegrapher_sponge_profile` — second-order :math:`O(\Delta t^2)`
  dimensionless telegrapher damping profile :math:`\beta \ge 0` with zero CFL
  penalty for leapfrog wave propagators.
* :class:`CFSPMLConfig`, :class:`CFSPMLCoefficients`, :func:`build_cfs_pml_coefficients`,
  :func:`cfs_pml_update_memory`, and :func:`cfs_pml_scaled_derivative` —
  unsplit Convolutional / Complex-Frequency-Shifted Perfectly Matched Layer
  (CFS-PML; Komatitsch & Martin 2007, *Geophysics* 72(5), SM155-SM167) with
  auxiliary memory variables carried purely as JAX arrays inside ``jax.lax.scan``
  for exact reverse-mode automatic differentiation.

References:
    * Cerjan, C., Kosloff, D., Kosloff, R., & Reshef, M. (1985). "A nonreflecting
      boundary condition for discrete acoustic and elastic wave equations."
      *Geophysics* 50(4), 705-708.
    * Komatitsch, D., & Martin, R. (2007). "An unsplit convolutional perfectly
      matched layer improved at grazing incidence for the seismic wave equation."
      *Geophysics* 72(5), SM155-SM167.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike


def _rim_integer_distance(n: int, *, skip_low: bool = False) -> Array:
    """Return integer cell distance from the nearest absorbing boundary."""
    idx = jnp.arange(n, dtype=jnp.int32)
    dist_hi = jnp.int32(n - 1) - idx
    return dist_hi if skip_low else jnp.minimum(idx, dist_hi)


def _normalized_rim_distance(
    n: int,
    width: int,
    *,
    dtype: jnp.dtype,
    skip_low: bool = False,
) -> Array:
    """Return normalized depth ``q in [0, 1]`` inside boundary rim (0 in interior, 1 at edge)."""
    if width <= 0:
        return jnp.zeros((n,), dtype=dtype)
    dist = _rim_integer_distance(n, skip_low=skip_low)
    zero = jnp.zeros((), dtype=dtype)
    w_arr = jnp.asarray(float(width), dtype=dtype)
    in_rim = dist <= width
    return jnp.where(in_rim, (w_arr - dist.astype(dtype)) / w_arr, zero)


def _normalize_free_surface_axes(
    free_surface_axes: tuple[int, ...],
    ndim: int,
) -> set[int]:
    """Normalize negative axis indices and validate bounds for an ``ndim``-D grid."""
    normalized: set[int] = set()
    for ax in free_surface_axes:
        norm_ax = ax + ndim if ax < 0 else ax
        if norm_ax < 0 or norm_ax >= ndim:
            raise ValueError(f"free_surface_axes entry {ax} out of bounds for {ndim}D shape.")
        normalized.add(norm_ax)
    return normalized


def _validate_finite_bound(name: str, val: float, lower: float, *, strict: bool = False) -> None:
    """Validate that ``val`` is finite and satisfies ``val > lower`` or ``val >= lower``."""
    ok = math.isfinite(val) and (val > lower if strict else val >= lower)
    if not ok:
        op = ">" if strict else ">="
        raise ValueError(f"{name} must be finite and {op} {lower:g}; got {val}.")


def _validate_cerjan_args(
    shape: tuple[int, ...],
    width: int,
    decay: float,
    free_surface_axes: tuple[int, ...],
) -> set[int]:
    """Validate Cerjan sponge inputs and return normalized free-surface axis indices."""
    if not shape or any(dim <= 0 for dim in shape):
        raise ValueError(f"shape must be a non-empty tuple of positive ints; got {shape}.")
    if width < 0:
        raise ValueError(f"width must be >= 0; got {width}.")
    _validate_finite_bound("decay", decay, 0.0)
    return _normalize_free_surface_axes(free_surface_axes, len(shape))


def cerjan_sponge_profile(
    shape: tuple[int, ...],
    width: int,
    decay: float = 0.015,
    *,
    free_surface_axes: tuple[int, ...] = (),
    dtype: DTypeLike = jnp.float32,
) -> Array:
    r"""Build an ``N``-D Cerjan multiplicative Gaussian absorbing taper in ``(0, 1]``.

    Implements Cerjan et al. (1985):

    .. math::

        G(x) = \prod_{d} \exp\!\left(-(\text{decay} \cdot \max(w - \text{dist}_d, 0))^2\right),

    equal to ``1`` everywhere in the interior and smoothly decaying toward the
    domain boundaries.

    Args:
        shape: Spatial grid shape ``(n_0, ..., n_{D-1})``.
        width: Absorbing boundary width in grid cells (``0`` returns all ones).
        decay: Non-negative Cerjan Gaussian decay constant (typical value ``0.015``).
        free_surface_axes: Optional axis indices whose low-index boundary (``idx = 0``)
            is left undamped (e.g. a free top surface).
        dtype: Output floating-point dtype.

    Returns:
        Multiplicative taper array of shape ``shape`` with entries in ``(0, 1]``.
    """
    normalized_free = _validate_cerjan_args(shape, width, decay, free_surface_axes)
    ndim = len(shape)

    target_dtype = jnp.dtype(dtype)
    if width == 0 or decay == 0.0:
        return jnp.ones(shape, dtype=target_dtype)

    zero = jnp.zeros((), dtype=target_dtype)
    scale = jnp.asarray(decay * float(width), dtype=target_dtype)
    exponent = jnp.zeros(shape, dtype=target_dtype)
    for axis, dim in enumerate(shape):
        q = _normalized_rim_distance(
            dim, width, dtype=target_dtype, skip_low=(axis in normalized_free)
        )
        # Guard q > 0 before multiplying by scale so large (decay * width) in float16
        # cannot produce inf * 0 = NaN in the undamped interior.
        arg = jnp.where(q > zero, scale * q, zero)
        view_shape = tuple(dim if i == axis else 1 for i in range(ndim))
        exponent = exponent - (arg * arg).reshape(view_shape)
    return jnp.exp(exponent)


def telegrapher_sponge_profile(
    nx: int,
    nz: int,
    width: int,
    alpha: float,
    dt: float,
    *,
    free_surface_top: bool = False,
    dtype: DTypeLike = jnp.float32,
) -> Array:
    r"""Build the dimensionless 2nd-order telegrapher sponge profile ``beta >= 0``.

    Computes ``beta(x, z) = alpha * dt * (q_x^2 + q_z^2)`` where
    ``q = clip(1 - dist / width, 0, 1)`` is 1 at the outer boundary and 0 in the
    interior. Used in the centered telegrapher wave update

    .. math::

        (1 + \beta) u^{n+1} - 2 u^n + (1 - \beta) u^{n-1} = (c \Delta t)^2 L u^n + s,

    which discretizes :math:`u_{tt} + 2\sigma u_t = c^2 L u` to :math:`O(\Delta t^2)`
    with :math:`\sigma = \beta / \Delta t` and preserves the undamped leapfrog CFL
    stability bound for all :math:`\beta \ge 0`.

    Args:
        nx: Number of grid nodes along x (must be ``>= 1``).
        nz: Number of grid nodes along z (must be ``>= 1``).
        width: Sponge width in grid cells (``0`` disables damping).
        alpha: Non-negative damping rate scale at the outer edge (1/s).
        dt: Positive time step size (s).
        free_surface_top: When ``True``, omit damping at ``z = 0`` (free top surface).
        dtype: Output floating-point dtype.

    Returns:
        Non-negative damping array ``beta`` of shape ``(nx, nz)`` and dtype ``dtype``.

    Raises:
        ValueError: If ``nx < 1``, ``nz < 1``, ``width < 0``, ``alpha < 0``, or ``dt <= 0``.
    """
    if nx < 1 or nz < 1:
        raise ValueError(f"nx and nz must be >= 1; got ({nx}, {nz}).")
    if width < 0:
        raise ValueError(f"width must be >= 0; got {width}.")
    if not (math.isfinite(alpha) and alpha >= 0.0):
        raise ValueError(f"alpha must be finite and >= 0; got {alpha}.")
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"dt must be finite and > 0; got {dt}.")

    target_dtype = jnp.dtype(dtype)
    if width == 0 or alpha == 0.0:
        return jnp.zeros((nx, nz), dtype=target_dtype)
    qx = _normalized_rim_distance(nx, width, dtype=target_dtype, skip_low=False)
    qz = _normalized_rim_distance(nz, width, dtype=target_dtype, skip_low=free_surface_top)
    scale = jnp.asarray(alpha * dt, dtype=target_dtype)
    return scale * (qx[:, None] ** 2 + qz[None, :] ** 2)


@dataclass(frozen=True, slots=True, kw_only=True)
class CFSPMLConfig:
    """Configuration for a 2D unsplit CFS-PML (Komatitsch & Martin 2007).

    Attributes:
        width: PML thickness in grid cells along each padded boundary (``>= 1``).
        dx: Grid spacing along axis 0 (positive).
        dz: Grid spacing along axis 1 (positive).
        dt: Time step size (positive).
        c_max: Reference maximum wave speed used to calibrate ``d_max`` (positive).
        reflection_coeff: Target theoretical reflection coefficient ``R_0 in (0, 1)``.
        power: Polynomial damping profile exponent ``N_p >= 1`` (standard: ``2.0``).
        kappa_max: Maximum coordinate stretching ``kappa_max >= 1.0``.
        alpha_max: Maximum complex frequency shift ``alpha_max >= 0.0`` (rad/s).
        free_surface_top: When ``True``, disable the PML at ``z = 0``.
    """

    width: int
    dx: float
    dz: float
    dt: float
    c_max: float
    reflection_coeff: float = 1e-5
    power: float = 2.0
    kappa_max: float = 1.0
    alpha_max: float = 0.0
    free_surface_top: bool = False

    def __post_init__(self) -> None:
        """Validate physical and numerical CFS-PML parameters."""
        if isinstance(self.width, bool) or self.width < 1:
            raise ValueError(f"width must be >= 1; got {self.width}.")
        for name, val in (("dx", self.dx), ("dz", self.dz), ("dt", self.dt), ("c_max", self.c_max)):
            _validate_finite_bound(name, val, 0.0, strict=True)
        if not (math.isfinite(self.reflection_coeff) and 0.0 < self.reflection_coeff < 1.0):
            raise ValueError(
                f"reflection_coeff must lie strictly in (0, 1); got {self.reflection_coeff}."
            )
        _validate_finite_bound("power", self.power, 1.0)
        _validate_finite_bound("kappa_max", self.kappa_max, 1.0)
        _validate_finite_bound("alpha_max", self.alpha_max, 0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CFSPMLCoefficients:
    """Precomputed 2D broadcast-ready CFS-PML recursive-convolution coefficients.

    Attributes:
        b_x: Exponential decay factor along x, shape ``(nx, 1)``.
        a_x: Recursive memory weight along x, shape ``(nx, 1)``.
        inv_kappa_x: Reciprocal coordinate stretch ``1 / kappa_x``, shape ``(nx, 1)``.
        b_z: Exponential decay factor along z, shape ``(1, nz)``.
        a_z: Recursive memory weight along z, shape ``(1, nz)``.
        inv_kappa_z: Reciprocal coordinate stretch ``1 / kappa_z``, shape ``(1, nz)``.
    """

    b_x: Array
    a_x: Array
    inv_kappa_x: Array
    b_z: Array
    a_z: Array
    inv_kappa_z: Array


def _cfs_pml_axis_coefficients(
    n: int,
    h: float,
    cfg: CFSPMLConfig,
    *,
    skip_low: bool,
    dtype: jnp.dtype,
) -> tuple[Array, Array, Array]:
    """Build 1D ``(b, a, inv_kappa)`` CFS-PML arrays with cancellation-free ``expm1``."""
    dist = _rim_integer_distance(n, skip_low=skip_low)
    # Komatitsch & Martin (2007) SEISMIC_CPML convention (abscissa_in_PML >= 0):
    # integer membership includes the interface node (dist == width, q == 0) so
    # eager and XLA-compiled lowerings agree identically.
    in_pml = dist <= cfg.width
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    w_arr = jnp.asarray(float(cfg.width), dtype=dtype)
    q = jnp.where(in_pml, (w_arr - dist.astype(dtype)) / w_arr, zero)

    # Komatitsch & Martin (2007): d_0 = -(N_p + 1) * c_max * ln(R_0) / (2 * L_pml).
    # Compute dimensionless products (d_0 * dt, alpha_max * dt) in host float64 before
    # casting to dtype so fine ultrasonic grids (small dx, dt) never overflow float16.
    thickness = float(cfg.width) * h
    d_dt_max = (
        -(cfg.power + 1.0) * cfg.c_max * math.log(cfg.reflection_coeff) * cfg.dt / (2.0 * thickness)
    )
    alpha_dt_max = cfg.alpha_max * cfg.dt
    q_pow = jnp.where(in_pml, q ** jnp.asarray(cfg.power, dtype=dtype), zero)
    d_dt_prof = jnp.where(in_pml, jnp.asarray(d_dt_max, dtype=dtype) * q_pow, zero)
    kappa = one + jnp.asarray(cfg.kappa_max - 1.0, dtype=dtype) * q_pow
    inv_kappa = one / kappa
    # Linear alpha taper inside PML (alpha_max at interior interface dist == width,
    # 0 at outer edge); zero in strictly interior cells (dist > width).
    alpha_dt = jnp.where(in_pml, jnp.asarray(alpha_dt_max, dtype=dtype) * (one - q), zero)

    rate = d_dt_prof * inv_kappa + alpha_dt
    b = jnp.exp(-rate)
    # Cancellation-free formula for a = d / (kappa * (d + kappa * alpha)) * (b - 1)
    # = -(d * dt / kappa^2) * (-expm1(-rate) / rate), guarded cleanly at rate == 0.
    rate_pos = rate > zero
    safe_rate = jnp.where(rate_pos, rate, one)
    phi1 = jnp.where(rate_pos, -jnp.expm1(-rate) / safe_rate, one)
    a = -d_dt_prof * (inv_kappa * inv_kappa) * phi1
    a = jnp.where(in_pml, a, zero)
    return b, a, inv_kappa


def build_cfs_pml_coefficients(
    nx: int,
    nz: int,
    config: CFSPMLConfig,
    *,
    dtype: DTypeLike = jnp.float32,
) -> CFSPMLCoefficients:
    """Precompute broadcast-ready 2D CFS-PML coefficients for an ``(nx, nz)`` grid.

    Args:
        nx: Number of grid nodes along x (must be ``>= 1``).
        nz: Number of grid nodes along z (must be ``>= 1``).
        config: Validated :class:`CFSPMLConfig`.
        dtype: Working floating-point dtype.

    Returns:
        :class:`CFSPMLCoefficients` with shapes ``(nx, 1)`` along x and ``(1, nz)`` along z.

    Raises:
        ValueError: If ``nx < 1`` or ``nz < 1``.
    """
    if nx < 1 or nz < 1:
        raise ValueError(f"nx and nz must be >= 1; got ({nx}, {nz}).")
    target_dtype = jnp.dtype(dtype)
    b_x, a_x, inv_k_x = _cfs_pml_axis_coefficients(
        nx, config.dx, config, skip_low=False, dtype=target_dtype
    )
    b_z, a_z, inv_k_z = _cfs_pml_axis_coefficients(
        nz, config.dz, config, skip_low=config.free_surface_top, dtype=target_dtype
    )
    return CFSPMLCoefficients(
        b_x=b_x[:, None],
        a_x=a_x[:, None],
        inv_kappa_x=inv_k_x[:, None],
        b_z=b_z[None, :],
        a_z=a_z[None, :],
        inv_kappa_z=inv_k_z[None, :],
    )


def cfs_pml_update_memory(psi: Array, deriv: Array, b: Array, a: Array) -> Array:
    r"""Update one CFS-PML auxiliary memory variable: ``psi^{n+1} = b * psi^n + a * deriv``.

    Args:
        psi: Previous auxiliary memory field of shape ``(nx, nz)``.
        deriv: Spatial derivative field of shape ``(nx, nz)``.
        b: Broadcastable exponential decay factor (``b_x`` or ``b_z``).
        a: Broadcastable memory update weight (``a_x`` or ``a_z``).

    Returns:
        Updated memory field ``psi^{n+1}`` with the same shape and dtype as ``psi``.
    """
    dtype = psi.dtype
    return b.astype(dtype) * psi + a.astype(dtype) * deriv.astype(dtype)


def cfs_pml_scaled_derivative(deriv: Array, psi: Array, inv_kappa: Array) -> Array:
    r"""Combine stretched spatial derivative with updated CFS-PML memory variable.

    Evaluates :math:`\tilde{\partial} u = \kappa^{-1} \partial u + \psi`.

    Args:
        deriv: Unstretched spatial derivative field.
        psi: Updated auxiliary memory field from :func:`cfs_pml_update_memory`.
        inv_kappa: Broadcastable reciprocal stretch factor (``inv_kappa_x`` or ``inv_kappa_z``).

    Returns:
        CFS-PML modified spatial derivative with the same shape and dtype as ``deriv``.
    """
    dtype = deriv.dtype
    return inv_kappa.astype(dtype) * deriv + psi.astype(dtype)


__all__ = [
    "CFSPMLCoefficients",
    "CFSPMLConfig",
    "build_cfs_pml_coefficients",
    "cerjan_sponge_profile",
    "cfs_pml_scaled_derivative",
    "cfs_pml_update_memory",
    "telegrapher_sponge_profile",
]
