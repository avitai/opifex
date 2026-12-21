r"""Reciprocal bilinear grid interpolation (gather) and adjoint deposition (splat).

Provides an exact-adjoint pair of 2D structured-grid point operators:

* :func:`bilinear_gather` / :func:`bilinear_gather_stencil` — samples a 2D field
  ``u`` of shape ``(nx, nz)`` at arbitrary continuous grid-index coordinates
  ``(gx, gz)`` clamped to ``[0, nx - 1] x [0, nz - 1]``.
* :func:`bilinear_splat` / :func:`bilinear_splat_stencil` — deposits point values
  onto a 2D grid using the exact algebraic transpose of :func:`bilinear_gather`,
  satisfying :math:`\langle \text{gather}(u), v \rangle = \langle u, \text{splat}(v) \rangle`
  in the Euclidean inner product or
  :math:`\langle \text{gather}(u), v \rangle = \langle u, \text{splat}_H(v) \rangle_H`
  in any diagonal quadrature/metric inner product :math:`H = H_x \otimes H_z`
  via :func:`scale_bilinear_stencil` or ``inv_cell_weights``.

All operations preserve the working floating-point dtype under
``jax.numpy_dtype_promotion("strict")``, remain clean under ``jax.debug_nans(True)``,
and compose with ``jax.jit``, ``jax.vmap``, ``jax.grad``, and ``jax.linear_transpose``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp


if TYPE_CHECKING:
    from jax import Array
    from jax.typing import ArrayLike, DTypeLike


def _canonical_floating_dtype(dtype: jnp.dtype) -> jnp.dtype:
    """Return floating ``dtype`` unchanged, or canonical float dtype for integer inputs."""
    if jnp.issubdtype(dtype, jnp.floating):
        return dtype
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise TypeError(f"Bilinear interpolation requires real floating dtype, got {dtype}.")
    return jnp.dtype(jax.dtypes.canonicalize_dtype(jnp.float_))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BilinearStencil:
    """Precomputed clamped 2D bilinear interpolation indices and weights.

    Registered as a JAX PyTree so precomputed source/receiver stencils can be
    passed directly into ``jax.lax.scan``, ``jax.jit``, and ``jax.vmap`` without
    recomputing floor indices or weights at every time step.

    Attributes:
        ix0: Base integer indices along axis 0 in ``[0, nx - 2]``.
        iz0: Base integer indices along axis 1 in ``[0, nz - 2]``.
        w00: Corner weight at ``(ix0, iz0)``.
        w10: Corner weight at ``(ix0 + 1, iz0)``.
        w01: Corner weight at ``(ix0, iz0 + 1)``.
        w11: Corner weight at ``(ix0 + 1, iz0 + 1)``.
    """

    ix0: Array
    iz0: Array
    w00: Array
    w10: Array
    w01: Array
    w11: Array


def bilinear_stencil(
    nx: int,
    nz: int,
    gx: ArrayLike,
    gz: ArrayLike,
    *,
    dtype: DTypeLike = jnp.float32,
) -> BilinearStencil:
    """Compute clamped 2D bilinear stencil indices and weights on ``[0, nx - 1] x [0, nz - 1]``.

    Args:
        nx: Number of grid nodes along axis 0 (must satisfy ``nx >= 2``).
        nz: Number of grid nodes along axis 1 (must satisfy ``nz >= 2``).
        gx: Continuous grid-index coordinates along axis 0.
        gz: Continuous grid-index coordinates along axis 1 (broadcastable with ``gx``).
        dtype: Floating-point dtype for the interpolation weights.

    Returns:
        Precomputed :class:`BilinearStencil` whose four weights sum to 1 everywhere.

    Raises:
        TypeError: If ``dtype`` is not a real floating-point dtype.
        ValueError: If ``nx < 2`` or ``nz < 2``.
    """
    if nx < 2 or nz < 2:
        raise ValueError(f"Bilinear stencil requires nx >= 2 and nz >= 2; got ({nx}, {nz}).")
    target_dtype = jnp.dtype(dtype)
    if not jnp.issubdtype(target_dtype, jnp.floating):
        raise TypeError(f"bilinear_stencil requires a floating dtype, got {target_dtype}.")
    # Compute clamped coordinates and fractional offsets in at least float32 so bfloat16 /
    # float16 grids with nx > 256 do not round (nx - 1) above the representable integer range.
    coord_dtype = target_dtype if target_dtype.itemsize >= 4 else jnp.dtype(jnp.float32)
    zero_c = jnp.zeros((), dtype=coord_dtype)
    one_c = jnp.ones((), dtype=coord_dtype)
    gx_arr, gz_arr = jnp.broadcast_arrays(
        jnp.asarray(gx, dtype=coord_dtype),
        jnp.asarray(gz, dtype=coord_dtype),
    )
    gx_c = jnp.clip(gx_arr, zero_c, jnp.asarray(float(nx - 1), dtype=coord_dtype))
    gz_c = jnp.clip(gz_arr, zero_c, jnp.asarray(float(nz - 1), dtype=coord_dtype))
    ix0 = jnp.minimum(jnp.floor(gx_c).astype(jnp.int32), jnp.int32(nx - 2))
    iz0 = jnp.minimum(jnp.floor(gz_c).astype(jnp.int32), jnp.int32(nz - 2))
    fx = jnp.clip(gx_c - ix0.astype(coord_dtype), zero_c, one_c).astype(target_dtype)
    fz = jnp.clip(gz_c - iz0.astype(coord_dtype), zero_c, one_c).astype(target_dtype)
    one = jnp.ones((), dtype=target_dtype)
    return BilinearStencil(
        ix0=ix0,
        iz0=iz0,
        w00=(one - fx) * (one - fz),
        w10=fx * (one - fz),
        w01=(one - fx) * fz,
        w11=fx * fz,
    )


def scale_bilinear_stencil(
    stencil: BilinearStencil,
    inv_weights_x: ArrayLike,
    inv_weights_z: ArrayLike,
) -> BilinearStencil:
    r"""Pre-scale a :class:`BilinearStencil` by separable inverse quadrature weights.

    Given 1D inverse diagonal-norm weights :math:`(H_x^{-1}, H_z^{-1})`, multiplies
    each corner weight :math:`w_{ab}` by :math:`H_x^{-1}[i_0 + a]\,H_z^{-1}[j_0 + b]`.
    Precomputing the scaled stencil once outside ``jax.lax.scan`` achieves exact
    :math:`H`-inner-product reciprocity
    :math:`\langle \text{gather}(u), v \rangle = \langle u, \text{splat}_H(v) \rangle_H`
    for diagonal-norm SBP operators at zero runtime overhead inside the loop.

    Args:
        stencil: Precomputed :class:`BilinearStencil` on ``(nx, nz)``.
        inv_weights_x: 1D reciprocal norm weights along axis 0, shape ``(nx,)``.
        inv_weights_z: 1D reciprocal norm weights along axis 1, shape ``(nz,)``.

    Returns:
        New :class:`BilinearStencil` with corner weights scaled by
        ``inv_weights_x[i] * inv_weights_z[j]``.

    Raises:
        ValueError: If ``inv_weights_x`` or ``inv_weights_z`` is not 1D.
    """
    dtype = stencil.w00.dtype
    inv_x = jnp.asarray(inv_weights_x, dtype=dtype)
    inv_z = jnp.asarray(inv_weights_z, dtype=dtype)
    if inv_x.ndim != 1 or inv_z.ndim != 1:
        raise ValueError(
            "inv_weights_x and inv_weights_z must be 1D arrays; "
            f"got shapes {inv_x.shape} and {inv_z.shape}."
        )
    ix0, iz0 = stencil.ix0, stencil.iz0
    return BilinearStencil(
        ix0=ix0,
        iz0=iz0,
        w00=stencil.w00 * inv_x[ix0] * inv_z[iz0],
        w10=stencil.w10 * inv_x[ix0 + 1] * inv_z[iz0],
        w01=stencil.w01 * inv_x[ix0] * inv_z[iz0 + 1],
        w11=stencil.w11 * inv_x[ix0 + 1] * inv_z[iz0 + 1],
    )


def bilinear_gather_stencil(u: Array, stencil: BilinearStencil) -> Array:
    """Gather values from a 2D field ``u`` using a precomputed :class:`BilinearStencil`.

    Args:
        u: 2D grid field of shape ``(nx, nz)``.
        stencil: Precomputed :class:`BilinearStencil` on ``(nx, nz)``.

    Returns:
        Interpolated values matching ``stencil.w00.shape`` and ``u``'s floating dtype.

    Raises:
        ValueError: If ``u`` is not a 2D array.
    """
    if u.ndim != 2:
        raise ValueError(f"bilinear_gather_stencil expects a 2D field, got shape {u.shape}.")
    dtype = _canonical_floating_dtype(u.dtype)
    u_f = u.astype(dtype)
    ix0, iz0 = stencil.ix0, stencil.iz0
    return (
        stencil.w00.astype(dtype) * u_f[ix0, iz0]
        + stencil.w10.astype(dtype) * u_f[ix0 + 1, iz0]
        + stencil.w01.astype(dtype) * u_f[ix0, iz0 + 1]
        + stencil.w11.astype(dtype) * u_f[ix0 + 1, iz0 + 1]
    )


def bilinear_splat_stencil(
    u: Array,
    stencil: BilinearStencil,
    values: ArrayLike,
    *,
    inv_cell_weights: tuple[ArrayLike, ArrayLike] | None = None,
) -> Array:
    r"""Deposit ``values`` onto a 2D grid ``u`` via the exact adjoint of gather.

    Accumulates into ``u`` using scatter-add across the four bilinear corners, so
    when ``u`` starts as zeros, ``bilinear_splat_stencil(zeros, stencil, v)`` is
    the exact Euclidean adjoint of ``bilinear_gather_stencil(u, stencil)``. When
    ``inv_cell_weights=(inv_hx, inv_hz)`` is provided (or ``stencil`` was pre-scaled
    with :func:`scale_bilinear_stencil`), it computes the exact :math:`H`-adjoint
    :math:`H^{-1} G^T v` under the diagonal quadrature norm :math:`H = H_x \otimes H_z`.

    Args:
        u: Base 2D grid field of shape ``(nx, nz)`` to accumulate into.
        stencil: Precomputed :class:`BilinearStencil` on ``(nx, nz)``.
        values: Point values broadcastable to ``stencil.w00.shape``.
        inv_cell_weights: Optional pair ``(inv_hx, inv_hz)`` of 1D inverse quadrature
            weights along axes 0 and 1.

    Returns:
        Updated 2D grid array with the same shape and floating dtype as ``u``.

    Raises:
        ValueError: If ``u`` is not a 2D array or ``inv_cell_weights`` shapes mismatch ``u``.
    """
    if u.ndim != 2:
        raise ValueError(f"bilinear_splat_stencil expects a 2D field, got shape {u.shape}.")
    dtype = _canonical_floating_dtype(u.dtype)
    u_f = u.astype(dtype)
    eff_stencil = stencil
    if inv_cell_weights is not None:
        inv_x, inv_z = inv_cell_weights
        inv_x_arr = jnp.asarray(inv_x, dtype=dtype)
        inv_z_arr = jnp.asarray(inv_z, dtype=dtype)
        if inv_x_arr.shape != (u_f.shape[0],) or inv_z_arr.shape != (u_f.shape[1],):
            raise ValueError(
                f"inv_cell_weights shapes {(inv_x_arr.shape, inv_z_arr.shape)} "
                f"must match grid shape {u_f.shape}."
            )
        eff_stencil = scale_bilinear_stencil(stencil, inv_x_arr, inv_z_arr)
    ix0, iz0 = eff_stencil.ix0, eff_stencil.iz0
    val = jnp.asarray(values, dtype=dtype)
    u_f = u_f.at[ix0, iz0].add(val * eff_stencil.w00.astype(dtype))
    u_f = u_f.at[ix0 + 1, iz0].add(val * eff_stencil.w10.astype(dtype))
    u_f = u_f.at[ix0, iz0 + 1].add(val * eff_stencil.w01.astype(dtype))
    return u_f.at[ix0 + 1, iz0 + 1].add(val * eff_stencil.w11.astype(dtype))


def bilinear_gather(u: ArrayLike, gx: ArrayLike, gz: ArrayLike) -> Array:
    """Sample 2D field ``u`` at continuous grid-index coordinates ``(gx, gz)``.

    Args:
        u: 2D grid field of shape ``(nx, nz)`` with ``nx >= 2`` and ``nz >= 2``.
        gx: Continuous grid-index coordinates along axis 0.
        gz: Continuous grid-index coordinates along axis 1.

    Returns:
        Bilinearly interpolated values at ``(gx, gz)`` with ``u``'s floating dtype.

    Raises:
        ValueError: If ``u`` is not 2D or has a dimension ``< 2``.
    """
    u_arr = jnp.asarray(u)
    if u_arr.ndim != 2:
        raise ValueError(f"bilinear_gather expects a 2D field, got shape {u_arr.shape}.")
    target_dtype = _canonical_floating_dtype(u_arr.dtype)
    u_f = u_arr.astype(target_dtype)
    nx, nz = u_f.shape
    stencil = bilinear_stencil(nx, nz, gx, gz, dtype=target_dtype)
    return bilinear_gather_stencil(u_f, stencil)


def bilinear_splat(
    shape: tuple[int, int],
    gx: ArrayLike,
    gz: ArrayLike,
    values: ArrayLike,
    *,
    base: Array | None = None,
    dtype: DTypeLike | None = None,
    inv_cell_weights: tuple[ArrayLike, ArrayLike] | None = None,
) -> Array:
    """Deposit point ``values`` at ``(gx, gz)`` onto a 2D grid of ``shape``.

    Exact algebraic adjoint of :func:`bilinear_gather` with respect to the 2D
    field when ``base is None`` (in the Euclidean inner product, or in the
    :math:`H`-inner product when ``inv_cell_weights`` is supplied).

    Args:
        shape: Target 2D grid shape ``(nx, nz)`` with ``nx >= 2`` and ``nz >= 2``.
        gx: Continuous grid-index coordinates along axis 0.
        gz: Continuous grid-index coordinates along axis 1.
        values: Point values broadcastable to ``(gx, gz)``.
        base: Optional existing 2D array of shape ``shape`` to accumulate into.
            When ``None``, starts from a zero grid.
        dtype: Optional output floating dtype (inferred from ``base`` or ``values`` when ``None``).
        inv_cell_weights: Optional pair ``(inv_hx, inv_hz)`` of 1D inverse quadrature
            weights along axes 0 and 1 for :math:`H`-inner-product reciprocity.

    Returns:
        2D grid array of shape ``shape`` containing the deposited values.

    Raises:
        ValueError: If ``shape`` is not a 2-tuple with entries ``>= 2``, or
            ``base.shape != shape``.
    """
    if len(shape) != 2:
        raise ValueError(f"bilinear_splat expects a 2D shape (nx, nz), got {shape}.")
    nx, nz = shape
    val_arr = jnp.asarray(values)
    if base is not None:
        if base.shape != shape:
            raise ValueError(f"base shape {base.shape} does not match target shape {shape}.")
        target_dtype = (
            jnp.dtype(dtype) if dtype is not None else _canonical_floating_dtype(base.dtype)
        )
        grid = base.astype(target_dtype)
    else:
        target_dtype = (
            jnp.dtype(dtype) if dtype is not None else _canonical_floating_dtype(val_arr.dtype)
        )
        grid = jnp.zeros(shape, dtype=target_dtype)
    stencil = bilinear_stencil(nx, nz, gx, gz, dtype=target_dtype)
    return bilinear_splat_stencil(grid, stencil, val_arr, inv_cell_weights=inv_cell_weights)


__all__ = [
    "BilinearStencil",
    "bilinear_gather",
    "bilinear_gather_stencil",
    "bilinear_splat",
    "bilinear_splat_stencil",
    "bilinear_stencil",
    "scale_bilinear_stencil",
]
