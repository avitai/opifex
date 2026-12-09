"""Differential operators for grid fields.

Finite-difference implementations of gradient, divergence, curl, and
Laplacian on CenteredGrid fields. First-order central differences, ghost-cell
padding, and spatial divergence delegate to :mod:`opifex.core.physics.continuity`;
:func:`laplacian` applies the second-order three-point stencil on the shared
ghost-padded field.
"""

from __future__ import annotations

import jax.numpy as jnp

from opifex.core.physics.continuity import (
    central_difference,
    extrapolation_to_boundary,
    pad_cartesian_boundary,
    spatial_divergence,
)
from opifex.fields.field import CenteredGrid, Extrapolation


def _pad_field(
    values: jnp.ndarray,
    extrapolation: Extrapolation,
) -> jnp.ndarray:
    """Pad field values with one ghost cell on each side.

    Args:
        values: Field values, shape (*spatial_dims).
        extrapolation: Boundary condition type.

    Returns:
        Padded values with shape (*[dim+2 for dim in spatial_dims]).
    """
    return pad_cartesian_boundary(values, boundary=extrapolation_to_boundary(extrapolation))


def gradient(field: CenteredGrid) -> CenteredGrid:
    """Compute spatial gradient using shared central finite differences.

    For a scalar field u, returns ∇u as a vector field with an extra
    trailing dimension for the gradient components.

    Args:
        field: Scalar CenteredGrid.

    Returns:
        CenteredGrid with values shape (*resolution, spatial_dim).
    """
    boundary = extrapolation_to_boundary(field.extrapolation)
    dx = field.dx
    components = [
        central_difference(field.values, axis=d, spacing=dx[d], boundary=boundary)
        for d in range(field.spatial_dim)
    ]
    grad_values = jnp.stack(components, axis=-1)
    return CenteredGrid(values=grad_values, box=field.box, extrapolation=field.extrapolation)


def divergence(field: CenteredGrid) -> CenteredGrid:
    """Compute divergence of a vector field using shared central differences.

    For a vector field v with shape (*resolution, spatial_dim), returns
    the scalar divergence ∇·v via :func:`opifex.core.physics.continuity.spatial_divergence`.

    Args:
        field: Vector CenteredGrid with trailing vector dimension.

    Returns:
        Scalar CenteredGrid with divergence values.
    """
    boundary = extrapolation_to_boundary(field.extrapolation)
    div_values = spatial_divergence(field.values, cell_sizes=field.dx, boundary=boundary)
    return CenteredGrid(values=div_values, box=field.box, extrapolation=field.extrapolation)


def laplacian(field: CenteredGrid) -> CenteredGrid:
    """Compute Laplacian using second-order central differences.

    ∇²u = Σ_d (u[i+1] - 2u[i] + u[i-1]) / dx_d²

    Args:
        field: Scalar CenteredGrid.

    Returns:
        Scalar CenteredGrid with Laplacian values.
    """
    padded = _pad_field(field.values, field.extrapolation)
    dx = field.dx
    ndim = field.spatial_dim
    lap_values = jnp.zeros(field.resolution, dtype=field.values.dtype)

    interior = tuple(slice(1, -1) for _ in range(ndim))
    for d in range(ndim):
        slc_fwd = tuple(slice(2, None) if i == d else slice(1, -1) for i in range(ndim))
        slc_bwd = tuple(slice(None, -2) if i == d else slice(1, -1) for i in range(ndim))

        lap_d = (padded[slc_fwd] - 2.0 * padded[interior] + padded[slc_bwd]) / (dx[d] ** 2)
        lap_values = lap_values + lap_d

    return CenteredGrid(values=lap_values, box=field.box, extrapolation=field.extrapolation)


def curl_2d(field: CenteredGrid) -> CenteredGrid:
    """Compute 2D curl (vorticity) of a vector field.

    For v = (vx, vy), curl = ∂vy/∂x - ∂vx/∂y.

    Args:
        field: 2D vector CenteredGrid with shape (Nx, Ny, 2).

    Returns:
        Scalar CenteredGrid with vorticity values.

    Raises:
        ValueError: If ``field`` is not 2D.
    """
    if field.spatial_dim != 2:
        raise ValueError(f"2D curl requires 2D field, got {field.spatial_dim}D")

    boundary = extrapolation_to_boundary(field.extrapolation)
    dx = field.dx
    vx = field.values[..., 0]
    vy = field.values[..., 1]

    dvy_dx = central_difference(vy, axis=0, spacing=dx[0], boundary=boundary)
    dvx_dy = central_difference(vx, axis=1, spacing=dx[1], boundary=boundary)

    curl_values = dvy_dx - dvx_dy
    return CenteredGrid(values=curl_values, box=field.box, extrapolation=field.extrapolation)


__all__ = ["curl_2d", "divergence", "gradient", "laplacian"]
