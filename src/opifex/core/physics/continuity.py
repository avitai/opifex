"""Discrete conservation-law and continuity PDE residuals on uniform Cartesian grids.

Provides the shared cell-centered uniform-Cartesian central-difference divergence
stencil, ghost-boundary padding, and local conservation-law / Eulerian continuity PDE
residual losses in flux form

    ∂_t q + ∇ · F = 0

and ``∂_t ρ + ∇ · (ρ v) = 0`` on uniform Euclidean / Cartesian grids (Landau & Lifshitz,
*Fluid Mechanics*, §1; LeVeque, *Finite Volume Methods for Hyperbolic Problems*, 2002,
§2.1, §7.3.2). Optional ``axis_signs`` apply ``{+1.0, -1.0}`` coordinate-axis orientation
reflections (for example top-down rasterized grids whose array indices run opposite
physical axes); curvilinear manifolds with non-constant metric determinants require
metric scale factors and are outside this Cartesian operator's scope.
"""

import math
from collections.abc import Sequence
from typing import Any, Literal

import jax
import jax.numpy as jnp
from calibrax.core import validate_scalar_numeric
from jax.typing import ArrayLike
from substrax.math import promote_dtypes


BoundaryMode = Literal["interior", "periodic", "no_flux", "neumann", "zero"]
PaddingBoundaryMode = Literal["periodic", "no_flux", "neumann", "zero"]
TimeDiscretization = Literal["midpoint", "forward"]

_PADDING_MODES: dict[str, str] = {
    "periodic": "wrap",
    "neumann": "edge",
    "zero": "constant",
}
_VALID_BOUNDARIES = ("interior", "periodic", "no_flux", "neumann", "zero")
_EXTRAPOLATION_BOUNDARIES: dict[str, PaddingBoundaryMode] = {
    "zero": "zero",
    "periodic": "periodic",
    "neumann": "neumann",
}


def extrapolation_to_boundary(extrapolation: object) -> PaddingBoundaryMode:
    """Map a grid ``Extrapolation`` enum or string name to a Cartesian boundary mode.

    Args:
        extrapolation: Grid extrapolation enum (exposing ``.value``) or string name
            (``"zero"``, ``"periodic"``, or ``"neumann"``).

    Returns:
        Canonical :data:`PaddingBoundaryMode` literal.

    Raises:
        ValueError: If ``extrapolation`` is not one of ``"zero"``, ``"periodic"``, or
            ``"neumann"``.
    """
    raw_val = getattr(extrapolation, "value", extrapolation)
    if not isinstance(raw_val, str) or raw_val not in _EXTRAPOLATION_BOUNDARIES:
        raise ValueError(f"Unknown extrapolation: {extrapolation!r}")
    return _EXTRAPOLATION_BOUNDARIES[raw_val]


def _floating_dtype(*arrays: jax.Array) -> jnp.dtype:
    """Resolve the working floating-point dtype, preserving bfloat16/float16 and x64."""
    return promote_dtypes(*arrays, 0.0)


def _validate_positive_scalar(value: float | ArrayLike, name: str) -> float | jax.Array:
    """Validate a concrete or traced positive scalar spacing or time step."""
    eager, raw = validate_scalar_numeric(value, name=name, allow_traced=True)
    if eager is not None:
        if not math.isfinite(eager) or eager <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive; got {value!r}.")
        return eager
    return raw


def _normalize_spacings(
    cell_sizes: float | ArrayLike | Sequence[float | ArrayLike],
    spatial_dim: int,
) -> tuple[float | jax.Array, ...]:
    """Validate and expand scalar, 1D-array, or per-axis grid cell spacings."""
    if isinstance(cell_sizes, str | bytes):
        raise TypeError(f"cell_sizes must be numeric; got {type(cell_sizes).__name__}.")
    if not isinstance(cell_sizes, Sequence):
        arr = jnp.asarray(cell_sizes)
        if arr.ndim == 0:
            spacing = _validate_positive_scalar(cell_sizes, "cell_sizes")
            return (spacing,) * spatial_dim
        if arr.ndim != 1:
            raise ValueError(f"cell_sizes array must be 0D or 1D; got shape {arr.shape}.")
        items: list[Any] = [arr[idx] for idx in range(arr.shape[0])]
    else:
        items = list(cell_sizes)
    if len(items) != spatial_dim:
        raise ValueError(
            f"cell_sizes length ({len(items)}) must match spatial_dim ({spatial_dim})."
        )
    return tuple(_validate_positive_scalar(item, "cell_sizes") for item in items)


def _normalize_axis_signs(
    axis_signs: Sequence[float] | None,
    spatial_dim: int,
) -> tuple[float, ...]:
    """Validate optional ``{+1.0, -1.0}`` Cartesian axis orientation signs."""
    if axis_signs is None:
        return (1.0,) * spatial_dim
    signs = tuple(float(s) for s in axis_signs)
    if len(signs) != spatial_dim:
        raise ValueError(
            f"axis_signs length ({len(signs)}) must match spatial_dim ({spatial_dim})."
        )
    if any(s not in (-1.0, 1.0) for s in signs):
        raise ValueError(f"axis_signs entries must each be +1.0 or -1.0; got {signs!r}.")
    return signs


def pad_cartesian_boundary(
    values: jax.Array,
    *,
    boundary: PaddingBoundaryMode,
    axes: Sequence[int] | None = None,
) -> jax.Array:
    """Pad uniform-Cartesian grid values with one ghost cell per side on ``axes``.

    Args:
        values: Grid tensor to pad.
        boundary: Ghost-cell rule: ``"periodic"`` wraps across opposite faces;
            ``"no_flux"`` applies odd reflection ``F_ghost = -F_interior`` so the
            boundary face midpoint vanishes (impermeable wall ``F · n = 0``, LeVeque
            2002, §7.3.2); ``"neumann"`` repeats the boundary cell ``F_ghost =
            F_interior``; ``"zero"`` sets ``F_ghost = 0``.
        axes: Spatial axes to pad. Defaults to all axes of ``values``.

    Returns:
        Ghost-padded array with extent ``+2`` along each padded axis.

    Raises:
        ValueError: If ``boundary`` is not a supported padding boundary mode.
    """
    target_axes = (
        tuple(range(values.ndim)) if axes is None else tuple(ax % values.ndim for ax in axes)
    )
    if boundary in _PADDING_MODES:
        pad_width = [(1, 1) if idx in target_axes else (0, 0) for idx in range(values.ndim)]
        return jnp.pad(values, pad_width, mode=_PADDING_MODES[boundary])
    if boundary == "no_flux":
        out = values
        for ax in target_axes:
            left = -jax.lax.slice_in_dim(out, 0, 1, axis=ax)
            right = -jax.lax.slice_in_dim(out, out.shape[ax] - 1, out.shape[ax], axis=ax)
            out = jnp.concatenate([left, out, right], axis=ax)
        return out
    raise ValueError(
        f"boundary must be one of ('periodic', 'no_flux', 'neumann', 'zero'); got {boundary!r}."
    )


def central_difference(
    values: ArrayLike,
    axis: int,
    spacing: float | jax.Array,
    *,
    boundary: BoundaryMode = "periodic",
    sign: float = 1.0,
) -> jax.Array:
    """Second-order central finite difference ``sign * (f_{i+1} - f_{i-1}) / (2 * h)``.

    Args:
        values: Uniform-grid samples.
        axis: Axis along which to differentiate.
        spacing: Positive grid spacing ``Δx`` along ``axis``.
        boundary: ``"interior"`` returns the ``N - 2`` interior differences;
            ``"periodic"``, ``"no_flux"``, ``"neumann"``, and ``"zero"`` pad one
            ghost cell on each side of ``axis`` before differencing.
        sign: Coordinate orientation sign ``+1.0`` or ``-1.0``.

    Returns:
        Central-difference derivative preserving floating-point input precision.

    Raises:
        ValueError: If ``boundary``, ``spacing``, ``sign``, or axis extent is invalid.
    """
    if boundary not in _VALID_BOUNDARIES:
        raise ValueError(f"boundary must be one of {_VALID_BOUNDARIES}; got {boundary!r}.")
    if sign not in (-1.0, 1.0):
        raise ValueError(f"sign must be +1.0 or -1.0; got {sign!r}.")
    validated_spacing = _validate_positive_scalar(spacing, "spacing")

    raw = jnp.asarray(values)
    dtype = _floating_dtype(raw)
    arr = raw if raw.dtype == dtype else raw.astype(dtype)
    norm_axis = axis % arr.ndim

    if boundary == "interior":
        if arr.shape[norm_axis] < 3:
            raise ValueError(
                f"axis {norm_axis} extent ({arr.shape[norm_axis]}) must be >= 3 "
                "for boundary='interior'."
            )
        source = arr
    else:
        if arr.shape[norm_axis] < 1:
            raise ValueError(f"axis {norm_axis} must be non-empty.")
        source = pad_cartesian_boundary(arr, boundary=boundary, axes=(norm_axis,))

    fwd = jax.lax.slice_in_dim(source, 2, source.shape[norm_axis], axis=norm_axis)
    bwd = jax.lax.slice_in_dim(source, 0, source.shape[norm_axis] - 2, axis=norm_axis)
    denom = jnp.asarray(2.0, dtype=dtype) * jnp.asarray(validated_spacing, dtype=dtype)
    diff = (fwd - bwd) / denom
    return diff if sign == 1.0 else -diff


def spatial_divergence(
    field: ArrayLike,
    *,
    cell_sizes: float | ArrayLike | Sequence[float | ArrayLike] = 1.0,
    axis_signs: Sequence[float] | None = None,
    boundary: BoundaryMode = "periodic",
) -> jax.Array:
    """Uniform-Cartesian central-difference divergence ``Σ_d s_d ∂F_d / ∂x_d``.

    Args:
        field: Vector or flux field of shape ``(..., *spatial, D)`` where the trailing
            dimension ``D`` matches the ``D`` spatial grid axes immediately preceding it.
        cell_sizes: Scalar or ``D``-element per-axis positive grid spacings.
        axis_signs: Optional ``D``-element sequence of ``+1.0`` or ``-1.0`` orientation
            signs mapping array index direction to physical Cartesian axis direction.
        boundary: Boundary stencil mode (``"interior"``, ``"periodic"``, ``"no_flux"``,
            ``"neumann"``, or ``"zero"``). For ``"no_flux"``, each component ``F_d`` is
            odd-reflected across its normal axis ``d`` so the normal wall flux vanishes.

    Returns:
        Scalar divergence array of shape ``(..., *spatial)`` (or interior shape
        ``(..., *(N_d - 2))`` when ``boundary="interior"``) in the input floating dtype.

    Raises:
        ValueError: If ``field`` rank/shape, ``cell_sizes``, ``axis_signs``, or
            ``boundary`` is invalid.
    """
    if boundary not in _VALID_BOUNDARIES:
        raise ValueError(f"boundary must be one of {_VALID_BOUNDARIES}; got {boundary!r}.")
    raw = jnp.asarray(field)
    if raw.ndim < 2:
        raise ValueError(f"field must have shape (..., *spatial, D); got shape {raw.shape}.")
    spatial_dim = raw.shape[-1]
    if spatial_dim < 1 or raw.ndim < spatial_dim + 1:
        raise ValueError(
            f"field shape {raw.shape} cannot hold {spatial_dim} spatial axes plus vector axis."
        )
    lead_ndim = raw.ndim - 1 - spatial_dim
    spatial_shape = raw.shape[lead_ndim:-1]
    min_extent = 3 if boundary == "interior" else 1
    if any(extent < min_extent for extent in spatial_shape):
        raise ValueError(
            f"spatial extents {spatial_shape} must each be >= {min_extent} "
            f"for boundary={boundary!r}."
        )

    spacings = _normalize_spacings(cell_sizes, spatial_dim)
    signs = _normalize_axis_signs(axis_signs, spatial_dim)
    dtype = _floating_dtype(raw)
    arr = raw if raw.dtype == dtype else raw.astype(dtype)

    out_spatial = (
        tuple(extent - 2 for extent in spatial_shape) if boundary == "interior" else spatial_shape
    )
    div_total = jnp.zeros((*arr.shape[:lead_ndim], *out_spatial), dtype=dtype)
    for axis_idx in range(spatial_dim):
        comp = arr[..., axis_idx]
        if boundary == "interior":
            trim = tuple(
                [slice(None)] * lead_ndim
                + [slice(None) if d == axis_idx else slice(1, -1) for d in range(spatial_dim)]
            )
            comp = comp[trim]
        deriv = central_difference(
            comp,
            axis=lead_ndim + axis_idx,
            spacing=spacings[axis_idx],
            boundary=boundary,
            sign=signs[axis_idx],
        )
        div_total = div_total + deriv
    return div_total


def flux_divergence(
    flux: ArrayLike,
    *,
    spatial_axis: int,
    spacing: float | jax.Array,
) -> jax.Array:
    """Discrete 1D periodic flux divergence ``Σ_c ∂F_c / ∂x`` along ``spatial_axis``.

    Differentiates each trailing channel component of a 1D-sampled operator flux field
    ``(..., n_points, n_components)`` along ``spatial_axis`` via :func:`central_difference`
    with periodic wrapping and sums across components.

    Args:
        flux: Flux tensor of shape ``(..., n_points, n_components)``.
        spatial_axis: Axis indexing the 1D spatial grid points.
        spacing: Positive uniform grid spacing along ``spatial_axis``.

    Returns:
        Scalar divergence field of shape ``(..., n_points)``.
    """
    derivative = central_difference(flux, axis=spatial_axis, spacing=spacing, boundary="periodic")
    return jnp.sum(derivative, axis=-1)


def conservation_residual_loss(
    flux: ArrayLike,
    *,
    spatial_axis: int,
    spacing: float | jax.Array = 1.0,
    time_derivative: ArrayLike | None = None,
) -> jax.Array:
    """Mean-squared local conservation-law residual ``mean((∂_t q + ∇ · F)²)``.

    Args:
        flux: Predicted flux ``F`` of shape ``(..., n_points, n_components)``.
        spatial_axis: Axis indexing the 1D spatial grid points.
        spacing: Positive uniform grid spacing ``Δx`` along ``spatial_axis``.
        time_derivative: Optional density time derivative ``∂_t q`` broadcastable to
            ``(..., n_points)``.

    Returns:
        Scalar mean-squared conservation residual in the inputs' floating-point dtype.
    """
    div_val = flux_divergence(flux, spatial_axis=spatial_axis, spacing=spacing)
    if time_derivative is None:
        residual = div_val
    else:
        dt_raw = jnp.asarray(time_derivative)
        out_dtype = _floating_dtype(div_val, dt_raw)
        residual = div_val.astype(out_dtype) + dt_raw.astype(out_dtype)
    return jnp.mean(residual * residual)


def _validate_continuity_arrays(
    rho_raw: jax.Array,
    vel_raw: jax.Array,
    *,
    boundary: str,
    time_discretization: str,
) -> int:
    """Validate continuity density/velocity array shapes and discretization modes."""
    if boundary not in _VALID_BOUNDARIES:
        raise ValueError(f"boundary must be one of {_VALID_BOUNDARIES}; got {boundary!r}.")
    if time_discretization not in ("midpoint", "forward"):
        raise ValueError(
            f"time_discretization must be 'midpoint' or 'forward'; got {time_discretization!r}."
        )
    if vel_raw.ndim < 3:
        raise ValueError(
            f"velocity must have shape (..., T, *spatial, D); got shape {vel_raw.shape}."
        )
    spatial_dim = vel_raw.shape[-1]
    if spatial_dim not in (1, 2, 3):
        raise ValueError(f"spatial dimension D must be 1, 2, or 3; got {spatial_dim}.")
    if vel_raw.shape[:-1] != rho_raw.shape:
        raise ValueError(
            f"density shape {rho_raw.shape} must match velocity.shape[:-1] {vel_raw.shape[:-1]}."
        )
    if rho_raw.ndim < spatial_dim + 1:
        raise ValueError(
            f"density {rho_raw.shape} and velocity {vel_raw.shape} are missing a leading time "
            f"axis for {spatial_dim}D spatial continuity (expected (..., T, *spatial))."
        )
    num_steps = rho_raw.shape[-(spatial_dim + 1)]
    if num_steps < 2:
        raise ValueError(f"time axis must have at least 2 frames; got {num_steps}.")
    min_extent = 3 if boundary == "interior" else 2
    spatial_shape = rho_raw.shape[-spatial_dim:]
    if any(extent < min_extent for extent in spatial_shape):
        raise ValueError(
            f"spatial extents {spatial_shape} must each be >= {min_extent} "
            f"for boundary={boundary!r}."
        )
    return spatial_dim


def continuity_residual_loss(
    density: ArrayLike,
    velocity: ArrayLike,
    *,
    dt: float | ArrayLike,
    cell_sizes: float | ArrayLike | Sequence[float | ArrayLike],
    axis_signs: Sequence[float] | None = None,
    time_discretization: TimeDiscretization = "midpoint",
    boundary: BoundaryMode = "interior",
) -> jax.Array:
    """Mean-squared discrete continuity residual ``mean((∂_t ρ + ∇ · (ρ v))²)``.

    Evaluates ``∂_t ρ + Σ_d s_d ∂(ρ v_d)/∂x_d`` on 1D, 2D, or 3D uniform Euclidean /
    Cartesian grids (without curvilinear metric terms).

    Boundary flux semantics:
        - ``"interior"``: open domain; evaluates only interior grid cells
          ``1 .. N_d - 2`` with no ghost extrapolation, giving second-order
          ``O(dt² + h²)`` truncation error with ``time_discretization="midpoint"``.
        - ``"periodic"``: periodic wrap ``F(x + L_d e_d) = F(x)``; second-order across
          all cells on smooth periodic fields.
        - ``"no_flux"``: impermeable wall ``(ρ v) · n = 0`` on outer cell faces via odd
          normal-flux ghost reflection ``F_{d,ghost} = -F_{d,interior}`` (LeVeque 2002,
          §7.3.2); on a general smooth impermeable-wall flux the collocated stencil has
          ``O(h)`` boundary-cell truncation (global ``L2`` order ``1.5``), reaching
          global ``L2`` order ``2`` when the normal flux is odd about the wall (for
          second-order wall accuracy on general fluxes, store face-normal velocities on
          :class:`opifex.fields.StaggeredGrid` and use
          :func:`opifex.fields.staggered.divergence`, Harlow & Welch 1965).
        - ``"neumann"``: zero-gradient ghost extrapolation ``F_ghost = F_interior``;
          ``O(1)`` truncation error at boundary cells where ``∂_n F != 0``, yielding
          global ``L2`` order ``0.5``.
        - ``"zero"``: zero exterior ghost cell ``F_ghost = 0``; ``O(1/h)`` boundary
          error where ``F != 0`` on the wall (diverges under refinement unless ``F``
          vanishes identically on and outside the boundary).

    Args:
        density: Scalar density array-like of shape ``(..., T, *spatial)`` over ``D``
            spatial axes (``D in {1, 2, 3}``) and ``T >= 2`` time frames.
        velocity: Velocity field array-like of shape ``(..., T, *spatial, D)`` aligned
            with the ``D`` physical Cartesian axes.
        dt: Strictly positive scalar time step (concrete ``float`` or scalar JAX array,
            supporting ``jax.vmap`` over per-sequence step sizes).
        cell_sizes: Uniform scalar spacing or ``D``-element per-axis grid spacings.
        axis_signs: Optional ``D``-element sequence of ``+1.0`` or ``-1.0`` Cartesian
            orientation signs mapping array index direction to physical coordinate sign.
        time_discretization: ``"midpoint"`` averages spatial flux across ``t`` and
            ``t + 1`` for second-order ``O(dt² + h²)`` accuracy; ``"forward"`` uses
            ``ρ_t v_t``.
        boundary: Boundary stencil mode (``"interior"``, ``"periodic"``, ``"no_flux"``,
            ``"neumann"``, or ``"zero"``).

    Returns:
        Scalar mean-squared PDE residual in the inputs' floating-point dtype
        (preserving ``bfloat16``, ``float32``, and ``float64`` when ``jax_enable_x64``
        is active).

    Raises:
        ValueError: If shapes mismatch, ``D`` is outside ``{1, 2, 3}``, ``T < 2``,
            spatial extents are smaller than the stencil width, or ``dt``,
            ``cell_sizes``, ``axis_signs``, ``time_discretization``, or ``boundary``
            are invalid.
    """
    if time_discretization not in ("midpoint", "forward"):
        raise ValueError(
            f"time_discretization must be 'midpoint' or 'forward'; got {time_discretization!r}."
        )
    validated_dt = _validate_positive_scalar(dt, "dt")
    rho_raw = jnp.asarray(density)
    vel_raw = jnp.asarray(velocity)
    spatial_dim = _validate_continuity_arrays(
        rho_raw,
        vel_raw,
        boundary=boundary,
        time_discretization=time_discretization,
    )

    dtype = _floating_dtype(rho_raw, vel_raw)
    rho = rho_raw if rho_raw.dtype == dtype else rho_raw.astype(dtype)
    vel = vel_raw if vel_raw.dtype == dtype else vel_raw.astype(dtype)

    time_axis = -(spatial_dim + 1)
    num_steps = rho.shape[time_axis]
    rho_curr = jax.lax.slice_in_dim(rho, 0, num_steps - 1, axis=time_axis)
    rho_next = jax.lax.slice_in_dim(rho, 1, num_steps, axis=time_axis)
    vel_curr = jax.lax.slice_in_dim(vel, 0, num_steps - 1, axis=time_axis - 1)
    vel_next = jax.lax.slice_in_dim(vel, 1, num_steps, axis=time_axis - 1)

    drho_dt = (rho_next - rho_curr) / jnp.asarray(validated_dt, dtype=dtype)
    if time_discretization == "midpoint":
        half = jnp.asarray(0.5, dtype=dtype)
        flux = half * (rho_curr[..., None] * vel_curr + rho_next[..., None] * vel_next)
    else:
        flux = rho_curr[..., None] * vel_curr

    div_flux = spatial_divergence(
        flux,
        cell_sizes=cell_sizes,
        axis_signs=axis_signs,
        boundary=boundary,
    )
    if boundary == "interior":
        lead_ndim = drho_dt.ndim - spatial_dim
        interior_slices = tuple([slice(None)] * lead_ndim + [slice(1, -1)] * spatial_dim)
        drho_dt = drho_dt[interior_slices]

    residual = drho_dt + div_flux
    return jnp.mean(residual * residual)


__all__ = [
    "BoundaryMode",
    "PaddingBoundaryMode",
    "TimeDiscretization",
    "central_difference",
    "conservation_residual_loss",
    "continuity_residual_loss",
    "extrapolation_to_boundary",
    "flux_divergence",
    "pad_cartesian_boundary",
    "spatial_divergence",
]
