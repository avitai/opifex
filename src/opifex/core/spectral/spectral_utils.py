"""Common spectral analysis utilities.

This module provides spectral analysis tools and utilities that are commonly
used across the Opifex framework for frequency domain analysis, energy
calculations, and wavenumber operations.
"""

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from opifex.core.spectral.fft_operations import (
    ensure_static_grid_spacing,
    standardized_fft,
)
from opifex.typing import Axis, GridSpacing


def power_spectral_density(
    x: jax.Array,
    spatial_dims: int,
    dx: GridSpacing,
    axis: Axis | None = None,
) -> jax.Array:
    """
    Compute power spectral density of input signal.

    Args:
        x: Input tensor (batch, channels, *spatial)
        spatial_dims: Number of spatial dimensions
        dx: Grid spacing (scalar or sequence for each dimension)
        axis: Axis for PSD computation (None for all spatial dimensions)

    Returns:
        Power spectral density tensor

    Raises:
        ValueError: If spatial dimensions are invalid
    """
    if spatial_dims < 1 or spatial_dims > 3:
        raise ValueError(f"Unsupported spatial dimensions: {spatial_dims}")

    # Ensure dx is properly validated and normalized for the given shape
    dx_list = ensure_static_grid_spacing(dx, spatial_dims)

    # Compute FFT
    x_ft = standardized_fft(x, spatial_dims)

    # Compute power spectral density
    psd = jnp.abs(x_ft) ** 2

    # Normalize by grid spacing and size
    for i, dx_i in enumerate(dx_list):
        spatial_size = x.shape[-(spatial_dims - i)]
        psd = psd / (dx_i * spatial_size)

    # Average over batch and channel dimensions if present
    if axis is None:
        # Average over all non-spatial dimensions
        reduce_axes = tuple(range(len(x.shape) - spatial_dims))
        if reduce_axes:
            psd = jnp.mean(psd, axis=reduce_axes)

    return psd


def energy_spectrum(
    x: jax.Array,
    spatial_dims: int,
    dx: GridSpacing,
    axis: Axis | None = None,  # noqa: ARG001 - spectral-utility API parity across signatures
) -> jax.Array:
    """
    Compute energy spectrum of input signal.

    Args:
        x: Input tensor (batch, channels, *spatial)
        spatial_dims: Number of spatial dimensions
        dx: Grid spacing (scalar or sequence for each dimension)

    Returns:
        Energy spectrum tensor

    Raises:
        ValueError: If spatial dimensions are invalid
    """
    if spatial_dims < 1 or spatial_dims > 3:
        raise ValueError(f"Unsupported spatial dimensions: {spatial_dims}")

    # Ensure dx is properly validated and normalized for the given shape
    dx_list = ensure_static_grid_spacing(dx, spatial_dims)

    # Compute FFT
    x_ft = standardized_fft(x, spatial_dims)

    # Compute energy spectrum (squared magnitude)
    energy = jnp.abs(x_ft) ** 2

    # Scale by grid spacing
    for dx_i in dx_list:
        energy = energy * dx_i

    return energy


def spectral_energy(
    x: jax.Array,
    spatial_dims: int,
    dx: GridSpacing,
    axis: Axis | None = None,  # noqa: ARG001 - spectral-utility API parity across signatures
) -> jax.Array:
    """
    Compute total spectral energy of input signal.

    Args:
        x: Input tensor (batch, channels, *spatial)
        spatial_dims: Number of spatial dimensions
        dx: Grid spacing (scalar or sequence for each dimension)

    Returns:
        Total spectral energy (scalar per batch/channel)

    Raises:
        ValueError: If spatial dimensions are invalid
    """
    if spatial_dims < 1 or spatial_dims > 3:
        raise ValueError(f"Unsupported spatial dimensions: {spatial_dims}")

    # Ensure dx is properly validated and normalized for the given shape
    _ = ensure_static_grid_spacing(dx, spatial_dims)

    # Compute energy spectrum
    energy_spec = energy_spectrum(x, spatial_dims, dx)

    # Sum over all spatial (frequency) dimensions
    spatial_axes = tuple(range(-spatial_dims, 0))
    return jnp.sum(energy_spec, axis=spatial_axes)


def wavenumber_axes(
    shape: Sequence[int],
    spacing: Sequence[float],
    *,
    real_fft: bool = True,
    dtype: DTypeLike | None = None,
) -> list[jax.Array]:
    """Generate 1-D angular wavenumber arrays ``2 * pi * freq`` for an N-D grid.

    Args:
        shape: Non-empty spatial grid shape ``(n_1, ..., n_d)``.
        spacing: Strictly positive grid spacing ``(dx_1, ..., dx_d)``.
        real_fft: When ``True`` (default), the last axis uses :func:`jax.numpy.fft.rfftfreq`;
            when ``False``, every axis uses full :func:`jax.numpy.fft.fftfreq`.
        dtype: Optional real floating dtype for the returned arrays.

    Returns:
        List of 1-D angular wavenumber arrays, one per spatial axis.

    Raises:
        ValueError: If ``shape`` is empty, ``len(spacing) != len(shape)``, or any spacing
            is non-positive.
    """
    spatial_dims = len(shape)
    if spatial_dims < 1:
        raise ValueError(f"Unsupported spatial dimensions: {spatial_dims}")
    if len(spacing) != spatial_dims:
        raise ValueError(
            f"Grid shape rank {spatial_dims} does not match spacing length {len(spacing)}."
        )
    if any(dx <= 0.0 for dx in spacing):
        raise ValueError(f"All grid spacings must be strictly positive; got {tuple(spacing)}.")

    target_dtype = None if dtype is None else jnp.dtype(dtype)
    two_pi = (
        jnp.asarray(2.0 * math.pi, dtype=target_dtype) if target_dtype is not None else 2.0 * jnp.pi
    )
    k_arrays: list[jax.Array] = []
    for axis_idx, (size, dx_i) in enumerate(zip(shape, spacing, strict=True)):
        d_arg = jnp.asarray(dx_i, dtype=target_dtype) if target_dtype is not None else dx_i
        freq = (
            jnp.fft.rfftfreq(size, d=d_arg)
            if real_fft and axis_idx == spatial_dims - 1
            else jnp.fft.fftfreq(size, d=d_arg)
        )
        if target_dtype is not None:
            freq = freq.astype(target_dtype)
        k_arrays.append(two_pi * freq)
    return k_arrays


def wavenumber_squared(
    shape: Sequence[int],
    spacing: Sequence[float],
    *,
    real_fft: bool = True,
    dtype: DTypeLike | None = None,
) -> jax.Array:
    """Build N-D squared angular wavenumber grid ``|k|^2`` for real or full FFTs.

    Args:
        shape: Non-empty spatial grid shape ``(n_1, ..., n_d)``.
        spacing: Strictly positive grid spacing ``(dx_1, ..., dx_d)``.
        real_fft: When ``True`` (default), uses ``rfftfreq`` on the last axis; when
            ``False``, uses full ``fftfreq`` on every axis.
        dtype: Optional real floating dtype for the returned array.

    Returns:
        Array of squared angular wavenumbers matching the FFT grid shape.
    """
    k_arrays = wavenumber_axes(shape, spacing, real_fft=real_fft, dtype=dtype)
    if len(k_arrays) == 1:
        return k_arrays[0] * k_arrays[0]
    grids = jnp.meshgrid(*k_arrays, indexing="ij")
    return sum((g * g for g in grids), jnp.zeros_like(grids[0]))


def wavenumber_grid(
    shape: Sequence[int],
    dx: GridSpacing,
    axis: Axis | None = None,  # noqa: ARG001 - spectral-utility API parity across signatures
    magnitude: bool = False,
) -> list[jax.Array] | jax.Array:
    """
    Generate wavenumber grids for spectral analysis.

    Args:
        shape: Shape of spatial dimensions
        dx: Grid spacing (scalar or sequence for each dimension)
        magnitude: If True, return magnitude of wavenumber vector

    Returns:
        List of wavenumber arrays for each dimension, or magnitude array

    Raises:
        ValueError: If shape and dx dimensions don't match
    """
    spatial_dims = len(shape)

    if spatial_dims < 1 or spatial_dims > 3:
        raise ValueError(f"Unsupported spatial dimensions: {spatial_dims}")

    # Ensure dx is properly validated and normalized for the given shape
    dx_list = ensure_static_grid_spacing(dx, spatial_dims)

    if len(dx_list) != spatial_dims:
        raise ValueError(f"dx length {len(dx_list)} doesn't match shape dimensions {spatial_dims}")

    k_arrays = wavenumber_axes(shape, dx_list, real_fft=True)
    if not magnitude:
        return k_arrays

    if spatial_dims == 1:
        return jnp.abs(k_arrays[0])
    grids = jnp.meshgrid(*k_arrays, indexing="ij")
    return jnp.sqrt(sum((g * g for g in grids), jnp.zeros_like(grids[0])))
