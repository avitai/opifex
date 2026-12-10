"""Real spherical harmonic transform (SHT) in JAX.

This module provides the orthonormalized real-valued spherical harmonic
transform used inside the Spherical Fourier Neural Operator (SFNO; Bonev et al.
2023, arXiv:2306.03838).

The transform pair is:

* **forward (analysis)** -- a real FFT over longitude ``phi`` followed, for each
  azimuthal order ``m``, by a latitude quadrature ``sum_j w_j P_l^m(cos theta_j) ...``
  yielding complex coefficients over ``(l, m)``;
* **inverse (synthesis)** -- a contraction of the coefficients with the associated
  Legendre table over ``l`` followed by an inverse real FFT over ``phi``.

The associated Legendre table ``P_l^m(cos theta_j)`` and the quadrature weights
are precomputed once with NumPy/SciPy at construction time (static) by the
three-term recurrence in the degree ``l``. The forward/inverse transforms
themselves are pure ``jnp.einsum`` + ``jnp.fft.rfft``/``jnp.fft.irfft`` and are
therefore ``jit`` / ``grad`` / ``vmap`` compatible.

Normalization is orthonormal (``c_l^m = sqrt((2l + 1)/(4 pi) (l - m)!/(l + m)!)``)
with the Condon-Shortley phase ``(-1)^m``.

Note on ``"healpix"``:
    The ``"healpix"`` grid implements the Górski et al. (2005) isolatitude ring
    colatitudes and equal-area ring weights on a rectangular ``(nlat, nlon)``
    tensor grid (an isolatitude-ring rectangular approximation rather than a
    staggered-longitude native HEALPix pixelization).

References:
----------
- Bonev et al. 2023, "Spherical Fourier Neural Operators: Learning Stable
  Dynamics on the Sphere" (arXiv:2306.03838).
- Driscoll & Healy 1994, "Computing Fourier Transforms and Convolutions on the
  2-Sphere" (*Adv. Appl. Math.* 15(2), 202-250).
- Waldvogel 2006, "Fast Construction of the Fejér and Clenshaw-Curtis
  Quadrature Rules" (*BIT Numer. Math.* 46(1), 195-202).
- Górski et al. 2005, "HEALPix: A Framework for High-Resolution Discretization
  and Fast Analysis of Data Distributed on the Sphere" (*ApJ* 622, 759-771).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float  # noqa: TC002 — kept eager per opifex convention
from scipy.special import roots_legendre


# Supported latitude quadrature grids.
_GRID_LEGENDRE_GAUSS = "legendre-gauss"
_GRID_EQUIANGULAR = "equiangular"
_GRID_CLENSHAW_CURTIS = "clenshaw-curtis"
_GRID_EQUIANGULAR_POLES = "equiangular-poles"
_GRID_DRISCOLL_HEALY = "driscoll-healy"
_GRID_HEALPIX = "healpix"
_SUPPORTED_GRIDS = (
    _GRID_LEGENDRE_GAUSS,
    _GRID_EQUIANGULAR,
    _GRID_CLENSHAW_CURTIS,
    _GRID_EQUIANGULAR_POLES,
    _GRID_DRISCOLL_HEALY,
    _GRID_HEALPIX,
)


def _fejer1_nodes_and_weights(nlat: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute Fejér Type-1 (cell-centered equiangular) nodes and weights on ``[-1, 1]``.

    Colatitudes are ``theta_j = (j + 0.5) * pi / nlat`` for ``j = 0, ..., nlat - 1``;
    quadrature weights integrate ``cos(k * theta) * sin(theta)`` exactly for every
    degree ``k < nlat`` (Waldvogel 2006, BIT Numer. Math. 46(1), 195-202).
    """
    theta = (np.arange(nlat, dtype=np.float64) + 0.5) * (math.pi / nlat)
    k = np.arange(1, (nlat + 1) // 2, dtype=np.float64)
    if k.size == 0:
        weights = np.full(nlat, 2.0 / nlat, dtype=np.float64)
    else:
        cos_terms = np.cos(2.0 * np.outer(theta, k)) / (4.0 * k**2 - 1.0)
        weights = (2.0 / nlat) * (1.0 - 2.0 * np.sum(cos_terms, axis=1))
    return np.cos(theta), weights


def _clenshaw_curtis_nodes_and_weights(nlat: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute Clenshaw-Curtis (pole-inclusive equiangular) nodes and weights on ``[-1, 1]``.

    Colatitudes are ``theta_j = j * pi / (nlat - 1)`` for ``j = 0, ..., nlat - 1``;
    quadrature weights are exact for polynomials up to degree ``nlat - 1``
    (Clenshaw & Curtis 1960; Waldvogel 2006).
    """
    if nlat < 2:
        msg = f"clenshaw-curtis / equiangular-poles grid requires nlat >= 2, got {nlat}"
        raise ValueError(msg)
    n_intervals = nlat - 1
    theta = np.linspace(0.0, math.pi, nlat, dtype=np.float64)
    half = n_intervals // 2
    k = np.arange(1, half + 1, dtype=np.float64)
    b_k = np.where(2 * k == n_intervals, 1.0, 2.0)
    c_j = np.full(nlat, 2.0, dtype=np.float64)
    c_j[0] = 1.0
    c_j[-1] = 1.0
    if k.size == 0:
        weights = c_j / n_intervals
    else:
        cos_terms = np.cos(2.0 * np.outer(theta, k)) * (b_k / (4.0 * k**2 - 1.0))
        weights = (c_j / n_intervals) * (1.0 - np.sum(cos_terms, axis=1))
    return np.cos(theta), weights


def _driscoll_healy_nodes_and_weights(nlat: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute Driscoll-Healy latitude nodes and weights on ``[-1, 1]``.

    Colatitudes are ``theta_j = j * pi / nlat`` for even ``nlat >= 2``; quadrature
    weights are exact for band-limited harmonics of degree ``l < nlat / 2``
    (Driscoll & Healy 1994, Adv. Appl. Math. 15(2), Theorem 3).
    """
    if nlat < 2 or nlat % 2 != 0:
        msg = f"driscoll-healy grid requires even nlat >= 2, got {nlat}"
        raise ValueError(msg)
    theta = np.arange(nlat, dtype=np.float64) * (math.pi / nlat)
    odd = 2.0 * np.arange(nlat // 2, dtype=np.float64) + 1.0
    sin_sum = np.sum(np.sin(np.outer(theta, odd)) / odd, axis=1)
    weights = (4.0 / nlat) * np.sin(theta) * sin_sum
    return np.cos(theta), weights


def _healpix_ring_nodes_and_weights(nlat: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute HEALPix isolatitude ring nodes ``cos(theta)`` and equal-area weights.

    Follows Górski et al. (2005, ApJ 622, 759-771) for ``nlat = 4 * nside - 1`` rings
    sorted from north pole to south pole, with equal-area ring weights summing to ``2``.
    Used as a rectangular isolatitude-ring approximation on ``(nlat, nlon)`` grids.
    """
    if (nlat + 1) % 4 != 0 or nlat < 3:
        msg = f"healpix grid requires nlat = 4 * nside - 1 (nside >= 1), got {nlat}"
        raise ValueError(msg)
    nside = (nlat + 1) // 4
    ring_idx = np.arange(1, nlat + 1, dtype=np.int64)
    north = ring_idx < nside
    south = ring_idx > 3 * nside
    equatorial = ~(north | south)

    cost = np.empty(nlat, dtype=np.float64)
    npix_ring = np.empty(nlat, dtype=np.float64)

    n_i = ring_idx[north].astype(np.float64)
    cost[north] = 1.0 - (n_i**2) / (3.0 * nside**2)
    npix_ring[north] = 4.0 * n_i

    e_i = ring_idx[equatorial].astype(np.float64)
    cost[equatorial] = (4.0 / 3.0) - (2.0 * e_i) / (3.0 * nside)
    npix_ring[equatorial] = 4.0 * nside

    s_i = (4 * nside - ring_idx[south]).astype(np.float64)
    cost[south] = -(1.0 - (s_i**2) / (3.0 * nside**2))
    npix_ring[south] = 4.0 * s_i

    weights = npix_ring / (6.0 * nside**2)
    return cost, weights


def _default_lmax_for_grid(nlat: int, grid: str) -> int:
    """Return exact-quadrature default ``lmax`` for ``grid``."""
    if grid == _GRID_LEGENDRE_GAUSS:
        return nlat
    if grid in (_GRID_EQUIANGULAR, _GRID_CLENSHAW_CURTIS, _GRID_EQUIANGULAR_POLES):
        return (nlat + 1) // 2
    return max(1, nlat // 2)


def quadrature_nodes_and_weights(nlat: int, grid: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cos(theta), weights)`` sorted by ascending colatitude ``theta in [0, pi]``.

    Args:
        nlat: Number of latitude grid points.
        grid: Quadrature grid identifier (``"legendre-gauss"``, ``"equiangular"``,
            ``"clenshaw-curtis"``, ``"equiangular-poles"``, ``"driscoll-healy"``,
            or ``"healpix"``).

    Returns:
        Tuple ``(cost, weights)`` of ``float64`` arrays of shape ``(nlat,)`` whose
        weights integrate ``1`` on ``[-1, 1]`` to ``2.0``.

    Raises:
        ValueError: If ``nlat <= 0`` or ``grid`` is unsupported or incompatible with ``nlat``.
    """
    if nlat <= 0:
        msg = f"nlat must be positive, got {nlat}"
        raise ValueError(msg)
    if grid == _GRID_LEGENDRE_GAUSS:
        cost, weights = roots_legendre(nlat)
        order = np.argsort(np.arccos(cost))
        return np.asarray(cost[order], dtype=np.float64), np.asarray(
            weights[order], dtype=np.float64
        )
    if grid == _GRID_EQUIANGULAR:
        return _fejer1_nodes_and_weights(nlat)
    if grid in (_GRID_CLENSHAW_CURTIS, _GRID_EQUIANGULAR_POLES):
        return _clenshaw_curtis_nodes_and_weights(nlat)
    if grid == _GRID_DRISCOLL_HEALY:
        return _driscoll_healy_nodes_and_weights(nlat)
    if grid == _GRID_HEALPIX:
        return _healpix_ring_nodes_and_weights(nlat)
    msg = f"Unsupported SHT grid {grid!r}; supported grids: {_SUPPORTED_GRIDS}"
    raise ValueError(msg)


def _legpoly(mmax: int, lmax: int, x: np.ndarray) -> np.ndarray:
    r"""Compute ``(-1)^m c_l^m P_l^m(x)`` for orthonormal real spherical harmonics.

    NumPy evaluation with orthonormal normalization and the Condon-Shortley phase
    enabled. The returned tensor has shape ``(mmax, lmax, len(x))``.

    Args:
        mmax: Maximum azimuthal order ``m`` (non-inclusive).
        lmax: Maximum spherical harmonic degree ``l`` (non-inclusive).
        x: Sample positions ``cos(theta)`` of shape ``(nlat,)``.

    Returns:
        Associated Legendre table of shape ``(mmax, lmax, nlat)``.
    """
    n_modes = max(mmax, lmax)
    vandermonde = np.zeros((n_modes, n_modes, len(x)), dtype=np.float64)

    # Orthonormal normalization: P_0^0 = 1 / sqrt(4 pi).
    vandermonde[0, 0, :] = 1.0 / math.sqrt(4 * math.pi)

    # Diagonal and sub-diagonal seeds: sequential in l but only O(n_modes) ops.
    for degree in range(1, n_modes):
        vandermonde[degree - 1, degree, :] = (
            math.sqrt(2 * degree + 1) * x * vandermonde[degree - 1, degree - 1, :]
        )
        vandermonde[degree, degree, :] = (
            np.sqrt((2 * degree + 1) * np.maximum((1 + x) * (1 - x), 0.0) / 2 / degree)
            * vandermonde[degree - 1, degree - 1, :]
        )

    # Three-term recurrence, vectorized across m for each fixed l.
    for degree in range(2, n_modes):
        orders = np.arange(0, degree - 1, dtype=np.float64)
        a_lm = np.sqrt((2 * degree - 1) / (degree - orders) * (2 * degree + 1) / (degree + orders))
        b_lm = np.sqrt(
            (degree + orders - 1)
            / (degree - orders)
            * (2 * degree + 1)
            / (2 * degree - 3)
            * (degree - orders - 1)
            / (degree + orders)
        )
        vandermonde[: degree - 1, degree, :] = (
            a_lm[:, None] * x[None, :] * vandermonde[: degree - 1, degree - 1, :]
            - b_lm[:, None] * vandermonde[: degree - 1, degree - 2, :]
        )

    vandermonde = vandermonde[:mmax, :lmax]

    # Condon-Shortley phase (-1)^m.
    vandermonde[1::2] *= -1

    return vandermonde


@dataclass(frozen=True, slots=True)
class RealSphericalHarmonicTransform:
    """Precomputed real spherical harmonic transform on a fixed lat/lon grid.

    Construction precomputes the associated Legendre table and quadrature weights
    with NumPy/SciPy (static). :meth:`forward` and :meth:`inverse` are pure JAX
    and are safe under ``jit`` / ``grad`` / ``vmap``.

    The coefficient layout is ``(..., lmax, mmax)`` with non-negative orders ``m``
    only (the negative orders are redundant for a real field and are recovered by
    the real FFT). Low-precision inputs (e.g. ``bfloat16``) are promoted to
    ``float32`` around the FFT/quadrature contractions while ``float64`` inputs
    under ``jax.enable_x64(True)`` retain full ``float64`` precision.

    Args:
        nlat: Number of latitude (colatitude) grid points.
        nlon: Number of longitude grid points.
        lmax: Maximum spherical harmonic degree ``+ 1`` (non-inclusive). If
            ``None``, defaults to the exact-quadrature degree limit for ``grid``.
        mmax: Maximum azimuthal order ``+ 1`` (non-inclusive). Clamped to
            ``min(mmax, lmax, nlon // 2 + 1)`` so rectangular truncations
            ``mmax < lmax`` are preserved and Nyquist limits are never exceeded.
        grid: Latitude quadrature grid (``"legendre-gauss"``, ``"equiangular"``,
            ``"clenshaw-curtis"``, ``"equiangular-poles"``, ``"driscoll-healy"``,
            or ``"healpix"``).

    Raises:
        ValueError: If ``nlon < 1``, ``lmax``/``mmax`` is non-positive, or
            ``grid`` is not a supported quadrature grid.
    """

    nlat: int
    nlon: int
    lmax: int
    mmax: int
    # Forward weights P_l^m(cos theta_j) * w_j, shape (mmax, lmax, nlat). Stored as
    # a concrete NumPy float64 constant (trace-agnostic across jit caches).
    _forward_weights: Float[np.ndarray, "mmax lmax nlat"]
    # Inverse Legendre table P_l^m(cos theta_j), shape (mmax, lmax, nlat).
    _legendre: Float[np.ndarray, "mmax lmax nlat"]

    def __init__(
        self,
        nlat: int,
        nlon: int,
        lmax: int | None = None,
        mmax: int | None = None,
        grid: str = _GRID_LEGENDRE_GAUSS,
    ) -> None:
        if grid not in _SUPPORTED_GRIDS:
            raise ValueError(f"Unsupported SHT grid {grid!r}; supported grids: {_SUPPORTED_GRIDS}")
        if nlon < 1:
            raise ValueError(f"nlon must be positive, got {nlon}")
        if lmax is not None and lmax < 1:
            raise ValueError(f"lmax must be positive, got {lmax}")
        if mmax is not None and mmax < 1:
            raise ValueError(f"mmax must be positive, got {mmax}")

        default_lmax = _default_lmax_for_grid(nlat, grid)
        resolved_lmax = min(lmax if lmax is not None else default_lmax, nlat)
        nyquist_mmax = nlon // 2 + 1
        resolved_mmax = min(
            mmax if mmax is not None else resolved_lmax,
            resolved_lmax,
            nyquist_mmax,
        )

        cost, weights = quadrature_nodes_and_weights(nlat, grid)

        legendre = _legpoly(resolved_mmax, resolved_lmax, cost)  # (m, l, nlat)
        forward_weights = np.einsum("mlk,k->mlk", legendre, weights)

        object.__setattr__(self, "nlat", nlat)
        object.__setattr__(self, "nlon", nlon)
        object.__setattr__(self, "lmax", resolved_lmax)
        object.__setattr__(self, "mmax", resolved_mmax)
        object.__setattr__(self, "_forward_weights", np.asarray(forward_weights, dtype=np.float64))
        object.__setattr__(self, "_legendre", np.asarray(legendre, dtype=np.float64))

    def forward(
        self, field: Float[Array, "*batch nlat nlon"]
    ) -> Complex[Array, "*batch lmax mmax"]:
        """Forward (analysis) real SHT applied to the last two axes.

        Promotes sub-float32 inputs (e.g. ``bfloat16`` / ``float16``) to
        ``float32`` for FFT/quadrature stability while preserving ``float64``
        under ``jax.enable_x64(True)``.

        Args:
            field: Real spherical field with trailing shape ``(nlat, nlon)``.

        Returns:
            Complex spherical harmonic coefficients with trailing shape
            ``(lmax, mmax)``.
        """
        fft_dtype = jnp.float64 if field.dtype == jnp.float64 else jnp.float32
        field_work = field.astype(fft_dtype)
        spectrum = 2.0 * math.pi * jnp.fft.rfft(field_work, axis=-1, norm="forward")
        spectrum = spectrum[..., : self.mmax]  # keep orders 0..mmax-1

        weights = self._forward_weights.astype(spectrum.real.dtype)
        # Stack real and imaginary parts into a single batched contraction (1 GEMM).
        spec_ri = jnp.stack([spectrum.real, spectrum.imag], axis=0)
        coeff_ri = jnp.einsum(
            "r...km,mlk->r...lm", spec_ri, weights, precision=jax.lax.Precision.HIGHEST
        )
        return jax.lax.complex(coeff_ri[0], coeff_ri[1])

    def inverse(
        self,
        coeffs: Complex[Array, "*batch lmax mmax"],
        *,
        out_dtype: jnp.dtype | None = None,
    ) -> Float[Array, "*batch nlat nlon"]:
        """Inverse (synthesis) real SHT producing a field on the last two axes.

        Args:
            coeffs: Complex spherical harmonic coefficients with trailing shape
                ``(lmax, mmax)``.
            out_dtype: Optional real output dtype (e.g. to cast back to
                ``bfloat16`` after float32 synthesis).

        Returns:
            Real spherical field with trailing shape ``(nlat, nlon)``.
        """
        legendre = self._legendre.astype(coeffs.real.dtype)
        coeff_ri = jnp.stack([coeffs.real, coeffs.imag], axis=0)
        field_ri = jnp.einsum(
            "r...lm,mlk->r...km", coeff_ri, legendre, precision=jax.lax.Precision.HIGHEST
        )
        spectrum = jax.lax.complex(field_ri[0], field_ri[1])
        spatial = jnp.fft.irfft(spectrum, n=self.nlon, axis=-1, norm="forward")
        return spatial.astype(out_dtype) if out_dtype is not None else spatial


__all__ = ["RealSphericalHarmonicTransform", "quadrature_nodes_and_weights"]
