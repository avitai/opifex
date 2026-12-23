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

References:
----------
- Bonev et al. 2023, "Spherical Fourier Neural Operators: Learning Stable
  Dynamics on the Sphere" (arXiv:2306.03838).
- Driscoll & Healy 1994, "Computing Fourier Transforms and Convolutions on the
  2-Sphere" (*Adv. Appl. Math.* 15(2), 202-250).
- Waldvogel 2006, "Fast Construction of the Fejér and Clenshaw-Curtis
  Quadrature Rules" (*BIT Numer. Math.* 46(1), 195-202).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jaxtyping import Array, Complex, Float  # noqa: TC002 — kept eager per opifex convention
from scipy.special import roots_legendre


if TYPE_CHECKING:
    from jax.typing import DTypeLike

SHTCollectiveStrategy = Literal["auto", "reduce_scatter", "all_to_all"]
_VALID_STRATEGIES = ("auto", "reduce_scatter", "all_to_all")
_HIGHEST = jax.lax.Precision.HIGHEST


# Supported exact rectangular-grid latitude quadrature rules.
_GRID_LEGENDRE_GAUSS = "legendre-gauss"
_GRID_EQUIANGULAR = "equiangular"
_GRID_CLENSHAW_CURTIS = "clenshaw-curtis"
_GRID_EQUIANGULAR_POLES = "equiangular-poles"
_GRID_DRISCOLL_HEALY = "driscoll-healy"
_SUPPORTED_GRIDS = (
    _GRID_LEGENDRE_GAUSS,
    _GRID_EQUIANGULAR,
    _GRID_CLENSHAW_CURTIS,
    _GRID_EQUIANGULAR_POLES,
    _GRID_DRISCOLL_HEALY,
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


def _default_lmax_for_grid(nlat: int, grid: str) -> int:
    """Return exact-quadrature degree limit ``lmax`` (non-inclusive) for ``grid``."""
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
            ``"clenshaw-curtis"``, ``"equiangular-poles"``, or ``"driscoll-healy"``).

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


def _place_table_on_mesh(
    table: np.ndarray,
    sharding: NamedSharding,
    dtype: jnp.dtype,
) -> Array:
    """Materialize a static NumPy table per local shard across Auto and Explicit meshes."""
    target_dtype = np.dtype(dtype)
    return jax.make_array_from_callback(
        table.shape,
        sharding,
        lambda index: np.asarray(table[index], dtype=target_dtype),
        dtype=dtype,
    )


def validate_mesh_axes(
    *,
    mesh: Mesh | None,
    lat_axis: str | None,
    lon_axis: str | None,
    batch_axis: str | None,
    nlat: int | None = None,
    nlon: int | None = None,
    strategy: SHTCollectiveStrategy = "reduce_scatter",
) -> tuple[int, int, int]:
    """Validate optional mesh and axis names and return ``(p_lat, p_lon, p_batch)``."""
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"Unknown SHT strategy {strategy!r}; expected one of {_VALID_STRATEGIES}")
    if mesh is None:
        if any(ax is not None for ax in (lat_axis, lon_axis, batch_axis)):
            raise ValueError("lat_axis, lon_axis, and batch_axis require mesh to be provided")
        return 1, 1, 1

    named = [ax for ax in (lat_axis, lon_axis, batch_axis) if ax is not None]
    if len(set(named)) != len(named):
        raise ValueError(
            f"lat_axis, lon_axis, and batch_axis must be distinct; got "
            f"lat_axis={lat_axis!r}, lon_axis={lon_axis!r}, batch_axis={batch_axis!r}"
        )
    for ax in named:
        if ax not in mesh.shape:
            raise ValueError(f"Mesh axis {ax!r} not in mesh.axis_names {mesh.axis_names!r}")

    p_lat = int(mesh.shape[lat_axis]) if lat_axis is not None else 1
    p_lon = int(mesh.shape[lon_axis]) if lon_axis is not None else 1
    p_batch = int(mesh.shape[batch_axis]) if batch_axis is not None else 1
    if nlat is not None and nlat % p_lat != 0:
        raise ValueError(f"nlat={nlat} must be divisible by lat_axis size ({p_lat})")
    if nlon is not None and nlon % p_lon != 0:
        raise ValueError(f"nlon={nlon} must be divisible by lon_axis size ({p_lon})")
    return p_lat, p_lon, p_batch


@dataclass(frozen=True, slots=True)
class RealSphericalHarmonicTransform:
    """Precomputed real spherical harmonic transform on a fixed lat/lon grid.

    Supports single-device execution (``mesh=None``), 1D latitude-slab sharding
    (``lat_axis`` set; 1 collective per transform via ``reduce_scatter`` or 2
    via ``all_to_all``), and 2D lat/lon pencil sharding (both ``lat_axis`` and
    ``lon_axis`` set; 3 collectives per transform with zero-redundancy
    ``all_to_all`` longitudinal FFTs and Legendre tables sharded across both
    axes).

    Construction precomputes the associated Legendre table and quadrature weights
    with NumPy/SciPy (static). :meth:`forward` and :meth:`inverse` are pure JAX
    and are safe under ``jit`` / ``grad`` / ``vmap``.

    Equality and hashing key on ``(nlat, nlon, lmax, mmax, grid, mesh, lat_axis,
    lon_axis, batch_axis, pad_to_mesh, strategy)`` (excluding the precomputed
    NumPy tables via ``compare=False, hash=False``) so instances can be passed
    directly as static arguments to ``jax.jit`` without collisions across
    quadrature grids or sharding topologies.

    The coefficient layout is ``(..., lmax_effective, mmax_effective)`` with
    non-negative orders ``m`` only (the negative orders are redundant for a real
    field and are recovered by the real FFT). Low-precision inputs (e.g.
    ``bfloat16``) are promoted to ``float32`` around the FFT/quadrature
    contractions while ``float64`` inputs under ``jax.enable_x64(True)`` retain
    full ``float64`` precision.

    Args:
        nlat: Number of latitude (colatitude) grid points.
        nlon: Number of longitude grid points.
        lmax: Maximum spherical harmonic degree ``+ 1`` (non-inclusive). If
            ``None``, defaults to the exact-quadrature degree limit for ``grid``.
        mmax: Maximum azimuthal order ``+ 1`` (non-inclusive). Clamped to
            ``min(mmax, lmax, nlon // 2 + 1)`` so rectangular truncations
            ``mmax < lmax`` are preserved and Nyquist limits are never exceeded.
        grid: Latitude quadrature grid (``"legendre-gauss"``, ``"equiangular"``,
            ``"clenshaw-curtis"``, ``"equiangular-poles"``, or ``"driscoll-healy"``).
        mesh: Optional JAX device mesh for distributed Shardy/SPMD execution.
        lat_axis: Mesh axis name partitioning latitude ``nlat`` (and spectral degree
            ``l`` when divisible or ``pad_to_mesh=True``).
        lon_axis: Optional mesh axis name partitioning longitude ``nlon`` (and
            spectral order ``m`` when divisible or ``pad_to_mesh=True``).
        batch_axis: Optional mesh axis name partitioning the leading batch axis.
        pad_to_mesh: When ``True``, zero-pad ``lmax`` / ``mmax`` up to multiples of
            the latitude / longitude mesh axes so spectral dimensions stay sharded.
        strategy: Collective strategy for 1D latitude-slab transforms
            (``"reduce_scatter"``, ``"all_to_all"``, or ``"auto"``).

    Raises:
        ValueError: If ``nlon < 1``, ``lmax``/``mmax`` is non-positive, ``lmax``
            exceeds the exact-quadrature degree limit of ``grid`` at ``nlat``,
            ``grid`` or ``strategy`` is unsupported, or mesh axes are invalid /
            do not divide ``nlat`` or ``nlon``.
    """

    nlat: int
    nlon: int
    lmax: int
    mmax: int
    grid: str
    mesh: Mesh | None = None
    lat_axis: str | None = None
    lon_axis: str | None = None
    batch_axis: str | None = None
    pad_to_mesh: bool = False
    strategy: SHTCollectiveStrategy = "reduce_scatter"
    lmax_effective: int = field(init=False, compare=False, hash=False)
    mmax_effective: int = field(init=False, compare=False, hash=False)
    degree_sharded: bool = field(init=False, compare=False, hash=False)
    order_sharded: bool = field(init=False, compare=False, hash=False)
    # Forward weights P_l^m(cos theta_j) * w_j, shape (mmax_effective, lmax_effective, nlat).
    # Stored as a concrete NumPy float64 constant (trace-agnostic across jit caches).
    _forward_weights: Float[np.ndarray, "mmax lmax nlat"] = field(
        init=False, compare=False, hash=False
    )
    # Inverse Legendre table P_l^m(cos theta_j), shape (mmax_effective, lmax_effective, nlat).
    _legendre: Float[np.ndarray, "mmax lmax nlat"] = field(init=False, compare=False, hash=False)

    def __init__(  # noqa: PLR0913
        self,
        nlat: int,
        nlon: int,
        lmax: int | None = None,
        mmax: int | None = None,
        grid: str = _GRID_LEGENDRE_GAUSS,
        *,
        mesh: Mesh | None = None,
        lat_axis: str | None = None,
        lon_axis: str | None = None,
        batch_axis: str | None = None,
        pad_to_mesh: bool = False,
        strategy: SHTCollectiveStrategy = "reduce_scatter",
    ) -> None:
        if grid not in _SUPPORTED_GRIDS:
            raise ValueError(f"Unsupported SHT grid {grid!r}; supported grids: {_SUPPORTED_GRIDS}")
        if nlon < 1:
            raise ValueError(f"nlon must be positive, got {nlon}")
        if lmax is not None and lmax < 1:
            raise ValueError(f"lmax must be positive, got {lmax}")
        if mmax is not None and mmax < 1:
            raise ValueError(f"mmax must be positive, got {mmax}")

        p_lat, p_lon, _ = validate_mesh_axes(
            mesh=mesh,
            lat_axis=lat_axis,
            lon_axis=lon_axis,
            batch_axis=batch_axis,
            nlat=nlat,
            nlon=nlon,
            strategy=strategy,
        )

        cost, weights = quadrature_nodes_and_weights(nlat, grid)
        exact_lmax = _default_lmax_for_grid(nlat, grid)
        if lmax is not None and lmax > exact_lmax:
            raise ValueError(
                f"lmax={lmax} exceeds the exact quadrature degree limit {exact_lmax} "
                f"for grid={grid!r} with nlat={nlat}"
            )
        resolved_lmax = lmax if lmax is not None else exact_lmax
        nyquist_mmax = nlon // 2 + 1
        resolved_mmax = min(
            mmax if mmax is not None else resolved_lmax,
            resolved_lmax,
            nyquist_mmax,
        )

        lmax_eff = math.ceil(resolved_lmax / p_lat) * p_lat if pad_to_mesh else resolved_lmax
        mmax_eff = math.ceil(resolved_mmax / p_lon) * p_lon if pad_to_mesh else resolved_mmax
        deg_sharded = (lat_axis is not None) and (p_lat > 1) and (lmax_eff % p_lat == 0)
        ord_sharded = (lon_axis is not None) and (p_lon > 1) and (mmax_eff % p_lon == 0)

        legendre = _legpoly(resolved_mmax, resolved_lmax, cost)  # (m, l, nlat)
        forward_weights = np.einsum("mlk,k->mlk", legendre, weights)

        pad_m = mmax_eff - resolved_mmax
        pad_l = lmax_eff - resolved_lmax
        if pad_m > 0 or pad_l > 0:
            forward_weights = np.pad(
                forward_weights, ((0, pad_m), (0, pad_l), (0, 0)), mode="constant"
            )
            legendre = np.pad(legendre, ((0, pad_m), (0, pad_l), (0, 0)), mode="constant")

        forward_weights_arr = np.asarray(forward_weights, dtype=np.float64)
        legendre_arr = np.asarray(legendre, dtype=np.float64)
        forward_weights_arr.setflags(write=False)
        legendre_arr.setflags(write=False)

        object.__setattr__(self, "nlat", nlat)
        object.__setattr__(self, "nlon", nlon)
        object.__setattr__(self, "lmax", resolved_lmax)
        object.__setattr__(self, "mmax", resolved_mmax)
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "lat_axis", lat_axis)
        object.__setattr__(self, "lon_axis", lon_axis)
        object.__setattr__(self, "batch_axis", batch_axis)
        object.__setattr__(self, "pad_to_mesh", pad_to_mesh)
        object.__setattr__(self, "strategy", strategy)
        object.__setattr__(self, "lmax_effective", lmax_eff)
        object.__setattr__(self, "mmax_effective", mmax_eff)
        object.__setattr__(self, "degree_sharded", deg_sharded)
        object.__setattr__(self, "order_sharded", ord_sharded)
        object.__setattr__(self, "_forward_weights", forward_weights_arr)
        object.__setattr__(self, "_legendre", legendre_arr)

    @property
    def forward_weights(self) -> Float[np.ndarray, "mmax lmax nlat"]:
        """Precomputed forward quadrature weights ``P_l^m(cos theta_j) * w_j``."""
        return self._forward_weights

    @property
    def legendre(self) -> Float[np.ndarray, "mmax lmax nlat"]:
        """Precomputed inverse associated Legendre table ``P_l^m(cos theta_j)``."""
        return self._legendre

    def resolve_specs(
        self,
        rank: int,
        first_dim: int,
        *,
        shard_batch: bool | None = None,
    ) -> tuple[PartitionSpec, PartitionSpec]:
        """Build spatial and spectral ``PartitionSpec`` objects for ``rank``-D tensors.

        Args:
            rank: Tensor rank (must be ``>= 2``).
            first_dim: Leading dimension size (used to validate ``batch_axis`` divisibility).
            shard_batch: Explicit override for sharding axis 0 on ``batch_axis``; when
                ``None``, shards axis 0 whenever ``batch_axis`` is configured, ``rank >= 4``
                (matching batched channel-first ``(B, C, nlat, nlon)`` conventions so unbatched
                3D ``(C, nlat, nlon)`` channel tensors are not split on ``batch_axis``), and
                ``first_dim`` divides the batch mesh axis. Pass ``shard_batch=True`` explicitly
                for batched 2D ``(B, nlat, nlon)`` rank-3 inputs.

        Returns:
            Tuple ``(spatial_spec, spectral_spec)``.

        Raises:
            ValueError: If ``rank < 2``, ``mesh is None``, or ``shard_batch=True`` on a
                non-divisible leading axis.
        """
        if self.mesh is None:
            raise ValueError("resolve_specs requires a configured mesh")
        if rank < 2:
            raise ValueError(f"Expected rank >= 2 for spherical tensor, got {rank}")

        lead: list[str | None]
        if rank == 2:
            lead = []
        else:
            p_batch = int(self.mesh.shape[self.batch_axis]) if self.batch_axis is not None else 1
            if self.batch_axis is None or p_batch <= 1:
                use_batch = False
            elif shard_batch is None:
                use_batch = rank >= 4 and first_dim % p_batch == 0
            else:
                use_batch = shard_batch
            if use_batch and first_dim % p_batch != 0:
                raise ValueError(
                    f"Leading axis {first_dim} does not divide evenly across {p_batch} "
                    f"{self.batch_axis!r} shards"
                )
            lead = [self.batch_axis if use_batch else None] + [None] * (rank - 3)

        spatial_spec = PartitionSpec(*lead, self.lat_axis, self.lon_axis)
        deg_axis = self.lat_axis if self.degree_sharded else None
        ord_axis = self.lon_axis if self.order_sharded else None
        spectral_spec = PartitionSpec(*lead, deg_axis, ord_axis)
        return spatial_spec, spectral_spec

    def _uses_slab_all_to_all(
        self,
        batch_shape: tuple[int, ...],
        *,
        shard_batch: bool | None = None,
    ) -> bool:
        """Whether 1D latitude-slab transforms should use ``all_to_all`` channel transposes."""
        if self.mesh is None or self.lat_axis is None or not self.degree_sharded:
            return False
        p_lon = int(self.mesh.shape[self.lon_axis]) if self.lon_axis is not None else 1
        p_lat = int(self.mesh.shape[self.lat_axis])
        if p_lon > 1 or p_lat <= 1 or not batch_shape:
            return False
        if self.strategy == "all_to_all":
            return True
        if self.strategy == "reduce_scatter":
            return False
        p_batch = int(self.mesh.shape[self.batch_axis]) if self.batch_axis is not None else 1
        use_batch = (
            (
                self.batch_axis is not None
                and p_batch > 1
                and len(batch_shape) >= 2
                and batch_shape[0] % p_batch == 0
            )
            if shard_batch is None
            else (shard_batch and self.batch_axis is not None and p_batch > 1)
        )
        total_lead = math.prod(batch_shape)
        n_flat = total_lead // p_batch if use_batch else total_lead
        return n_flat >= p_lat >= 4

    def _is_distributed(self) -> bool:
        """Return ``True`` when at least one spatial or batch mesh axis has size > 1."""
        if self.mesh is None:
            return False
        axes = (self.lat_axis, self.lon_axis, self.batch_axis)
        return any(ax is not None and int(self.mesh.shape[ax]) > 1 for ax in axes)

    def _forward_single(self, field: Array, fft_dtype: jnp.dtype) -> Array:
        """Single-device forward real SHT."""
        field_work = field.astype(fft_dtype)
        two_pi = jnp.asarray(2.0 * math.pi, dtype=fft_dtype)
        spectrum = jnp.fft.rfft(field_work, axis=-1, norm="forward")[..., : self.mmax]
        weights = self._forward_weights[: self.mmax, : self.lmax, :].astype(fft_dtype)
        spec_ri = two_pi * jnp.stack([spectrum.real, spectrum.imag], axis=0)
        coeff_ri = jnp.einsum("r...km,mlk->r...lm", spec_ri, weights, precision=_HIGHEST)
        return jax.lax.complex(coeff_ri[0], coeff_ri[1])

    def _forward_slab_all_to_all(
        self,
        arr: Array,
        fft_dtype: jnp.dtype,
        spatial_spec: PartitionSpec,
        spectral_spec: PartitionSpec,
    ) -> Array:
        """1D latitude-slab forward SHT via ``all_to_all`` batch/latitude transposes."""
        assert self.mesh is not None and self.lat_axis is not None
        lat_axis = self.lat_axis
        p_lat = int(self.mesh.shape[lat_axis])
        rep_spec = PartitionSpec()
        fw_full = _place_table_on_mesh(
            self._forward_weights,
            NamedSharding(self.mesh, rep_spec),
            fft_dtype,
        )
        two_pi = jnp.asarray(2.0 * math.pi, dtype=fft_dtype)

        @jax.shard_map(
            mesh=self.mesh,
            in_specs=(spatial_spec, rep_spec),
            out_specs=spectral_spec,
            check_vma=True,
        )
        def _mapped(local_f: Array, local_fw: Array) -> Array:
            lead_shape = local_f.shape[:-2]
            n_loc = math.prod(lead_shape)
            n_pad = math.ceil(n_loc / p_lat) * p_lat
            flat = local_f.astype(fft_dtype).reshape((n_loc, local_f.shape[-2], self.nlon))
            if n_pad > n_loc:
                flat = jnp.pad(flat, ((0, n_pad - n_loc), (0, 0), (0, 0)))
            spec = jnp.fft.rfft(flat, axis=-1, norm="forward")[..., : self.mmax]
            spec_ri = two_pi * jnp.stack([spec.real, spec.imag], axis=0)
            spec_h = jax.lax.all_to_all(spec_ri, lat_axis, split_axis=1, concat_axis=2, tiled=True)
            coeff_full = jnp.einsum("rnkm,mlk->rnlm", spec_h, local_fw, precision=_HIGHEST)
            coeff_l = jax.lax.all_to_all(
                coeff_full, lat_axis, split_axis=2, concat_axis=1, tiled=True
            )
            trimmed = coeff_l[:, :n_loc].reshape(
                (2, *lead_shape, self.lmax_effective // p_lat, self.mmax_effective)
            )
            return jax.lax.complex(trimmed[0], trimmed[1])

        return _mapped(arr, fw_full)

    def _sharded_lon_rfft(
        self,
        f_work: Array,
        fft_dtype: jnp.dtype,
        lon_axis: str | None,
        p_lon: int,
    ) -> Array:
        """Compute longitudinal rFFT and return real/imag spectral stack on local shard."""
        two_pi = jnp.asarray(2.0 * math.pi, dtype=fft_dtype)
        pad_m = self.mmax_effective - self.mmax
        if lon_axis is not None and p_lon > 1:
            if self.order_sharded:
                local_nlat = f_work.shape[-2]
                lat_pad = math.ceil(local_nlat / p_lon) * p_lon - local_nlat
                if lat_pad > 0:
                    pad_lat = [(0, 0)] * (f_work.ndim - 2) + [(0, lat_pad), (0, 0)]
                    f_work = jnp.pad(f_work, pad_lat)
                # Transpose (lat_loc, lon_loc) -> (lat_loc / p_lon, nlon) so each lon shard
                # runs rfft on only 1/p_lon of latitudes with monotonic row-major layout.
                f_lon = jax.lax.all_to_all(
                    f_work, lon_axis, split_axis=-2, concat_axis=-1, tiled=True
                )
                spec = jnp.fft.rfft(f_lon, axis=-1, norm="forward")[..., : self.mmax]
                if pad_m > 0:
                    spec = jnp.pad(spec, [(0, 0)] * (spec.ndim - 1) + [(0, pad_m)])
                spec_ri = two_pi * jnp.stack([spec.real, spec.imag], axis=0)
                spec_ri = jax.lax.all_to_all(
                    spec_ri, lon_axis, split_axis=-1, concat_axis=-2, tiled=True
                )
                return spec_ri[..., :local_nlat, :] if lat_pad > 0 else spec_ri
            # Gather along axis=-2 via swapaxes to preserve monotonic minor-axis layout
            # for XLA CPU's FFT thunk under reverse-mode AD, marking lon_axis invariant.
            f_swapped = jax.lax.all_gather(
                jnp.swapaxes(f_work, -2, -1),
                lon_axis,
                axis=-2,
                tiled=True,
                to="invarying",
            )
            f_work = jnp.swapaxes(f_swapped, -2, -1)
        spec = jnp.fft.rfft(f_work, axis=-1, norm="forward")[..., : self.mmax]
        if pad_m > 0:
            spec = jnp.pad(spec, [(0, 0)] * (spec.ndim - 1) + [(0, pad_m)])
        return two_pi * jnp.stack([spec.real, spec.imag], axis=0)

    def _forward_sharded(
        self,
        arr: Array,
        fft_dtype: jnp.dtype,
        spatial_spec: PartitionSpec,
        spectral_spec: PartitionSpec,
    ) -> Array:
        """1D latitude-slab or 2D lat/lon pencil forward SHT with sharded Legendre tables."""
        assert self.mesh is not None
        lat_axis = self.lat_axis
        lon_axis = self.lon_axis
        p_lat = int(self.mesh.shape[lat_axis]) if lat_axis is not None else 1
        p_lon = int(self.mesh.shape[lon_axis]) if lon_axis is not None else 1
        w_spec = PartitionSpec(
            lon_axis if self.order_sharded else None,
            None,
            lat_axis if p_lat > 1 else None,
        )
        fw_sharded = _place_table_on_mesh(
            self._forward_weights,
            NamedSharding(self.mesh, w_spec),
            fft_dtype,
        )

        @jax.shard_map(
            mesh=self.mesh,
            in_specs=(spatial_spec, w_spec),
            out_specs=spectral_spec,
            check_vma=True,
        )
        def _mapped(local_f: Array, local_fw: Array) -> Array:
            spec_ri = self._sharded_lon_rfft(local_f.astype(fft_dtype), fft_dtype, lon_axis, p_lon)
            partial_ri = jnp.einsum("r...km,mlk->r...lm", spec_ri, local_fw, precision=_HIGHEST)
            if lat_axis is not None and p_lat > 1:
                if self.degree_sharded:
                    reduced_ri = jax.lax.psum_scatter(
                        partial_ri, lat_axis, scatter_dimension=-2, tiled=True
                    )
                else:
                    reduced_ri = jax.lax.psum(partial_ri, lat_axis)
            else:
                reduced_ri = partial_ri
            return jax.lax.complex(reduced_ri[0], reduced_ri[1])

        return _mapped(arr, fw_sharded)

    def forward(
        self,
        field: Float[Array, "*batch nlat nlon"],
        *,
        shard_batch: bool | None = None,
    ) -> Complex[Array, "*batch lmax mmax"]:
        """Forward (analysis) real SHT applied to the last two axes.

        Promotes sub-float32 inputs (e.g. ``bfloat16`` / ``float16``) to
        ``float32`` for FFT/quadrature stability while preserving ``float64``
        under ``jax.enable_x64(True)``.

        Args:
            field: Real spherical field with trailing shape ``(nlat, nlon)``.
            shard_batch: Optional override for sharding axis 0 across ``batch_axis``
                when ``mesh`` is configured.

        Returns:
            Complex spherical harmonic coefficients with trailing shape
            ``(lmax_effective, mmax_effective)``.

        Raises:
            ValueError: If ``field`` has rank < 2 or trailing shape != ``(nlat, nlon)``.
        """
        arr = jnp.asarray(field)
        if arr.ndim < 2 or arr.shape[-2:] != (self.nlat, self.nlon):
            raise ValueError(
                f"Expected trailing spatial shape ({self.nlat}, {self.nlon}) with rank >= 2; "
                f"got {arr.shape}"
            )
        fft_dtype = jnp.dtype(jnp.float64 if arr.dtype == jnp.float64 else jnp.float32)
        if not self._is_distributed():
            return self._forward_single(arr, fft_dtype)

        spatial_spec, spectral_spec = self.resolve_specs(
            arr.ndim, arr.shape[0], shard_batch=shard_batch
        )
        if self._uses_slab_all_to_all(arr.shape[:-2], shard_batch=shard_batch):
            return self._forward_slab_all_to_all(arr, fft_dtype, spatial_spec, spectral_spec)
        return self._forward_sharded(arr, fft_dtype, spatial_spec, spectral_spec)

    def _inverse_single(self, coeffs: Array, *, out_dtype: DTypeLike | None) -> Array:
        """Single-device inverse real SHT."""
        legendre = self._legendre[: self.mmax, : self.lmax, :].astype(coeffs.real.dtype)
        coeff_ri = jnp.stack([coeffs.real, coeffs.imag], axis=0)
        field_ri = jnp.einsum("r...lm,mlk->r...km", coeff_ri, legendre, precision=_HIGHEST)
        spectrum = jax.lax.complex(field_ri[0], field_ri[1])
        spatial = jnp.fft.irfft(spectrum, n=self.nlon, axis=-1, norm="forward")
        return spatial.astype(out_dtype) if out_dtype is not None else spatial

    def _inverse_slab_all_to_all(
        self,
        arr: Array,
        real_dtype: jnp.dtype,
        spatial_spec: PartitionSpec,
        spectral_spec: PartitionSpec,
        *,
        out_dtype: DTypeLike | None,
    ) -> Array:
        """1D latitude-slab inverse SHT via ``all_to_all`` batch/latitude transposes."""
        assert self.mesh is not None and self.lat_axis is not None
        lat_axis = self.lat_axis
        p_lat = int(self.mesh.shape[lat_axis])
        rep_spec = PartitionSpec()
        leg_full = _place_table_on_mesh(
            self._legendre,
            NamedSharding(self.mesh, rep_spec),
            real_dtype,
        )

        @jax.shard_map(
            mesh=self.mesh,
            in_specs=(spectral_spec, rep_spec),
            out_specs=spatial_spec,
            check_vma=True,
        )
        def _mapped(local_c: Array, local_leg: Array) -> Array:
            lead_shape = local_c.shape[:-2]
            n_loc = math.prod(lead_shape)
            n_pad = math.ceil(n_loc / p_lat) * p_lat
            flat_c = local_c.reshape((n_loc, local_c.shape[-2], self.mmax_effective))
            if n_pad > n_loc:
                flat_c = jnp.pad(flat_c, ((0, n_pad - n_loc), (0, 0), (0, 0)))
            c_ri = jnp.stack([flat_c.real, flat_c.imag], axis=0)
            c_l_full = jax.lax.all_to_all(c_ri, lat_axis, split_axis=1, concat_axis=2, tiled=True)
            f_h_full = jnp.einsum("rnlm,mlk->rnkm", c_l_full, local_leg, precision=_HIGHEST)
            f_h_loc = jax.lax.all_to_all(
                f_h_full, lat_axis, split_axis=2, concat_axis=1, tiled=True
            )
            trimmed = f_h_loc[:, :n_loc].reshape(
                (2, *lead_shape, self.nlat // p_lat, self.mmax_effective)
            )
            spectrum = jax.lax.complex(trimmed[0], trimmed[1])[..., : self.mmax]
            spatial = jnp.fft.irfft(spectrum, n=self.nlon, axis=-1, norm="forward")
            return spatial.astype(out_dtype) if out_dtype is not None else spatial

        return _mapped(arr, leg_full)

    def _inverse_sharded(
        self,
        arr: Array,
        real_dtype: jnp.dtype,
        spatial_spec: PartitionSpec,
        spectral_spec: PartitionSpec,
        *,
        out_dtype: DTypeLike | None,
    ) -> Array:
        """1D latitude-slab or 2D lat/lon pencil inverse SHT with sharded Legendre tables."""
        assert self.mesh is not None
        lat_axis = self.lat_axis
        lon_axis = self.lon_axis
        p_lat = int(self.mesh.shape[lat_axis]) if lat_axis is not None else 1
        p_lon = int(self.mesh.shape[lon_axis]) if lon_axis is not None else 1
        w_spec = PartitionSpec(
            lon_axis if self.order_sharded else None,
            None,
            lat_axis if p_lat > 1 else None,
        )
        leg_sharded = _place_table_on_mesh(
            self._legendre,
            NamedSharding(self.mesh, w_spec),
            real_dtype,
        )
        local_nlon = self.nlon // p_lon

        @jax.shard_map(
            mesh=self.mesh,
            in_specs=(spectral_spec, w_spec),
            out_specs=spatial_spec,
            check_vma=True,
        )
        def _mapped(local_c: Array, local_leg: Array) -> Array:
            c_ri = jnp.stack([local_c.real, local_c.imag], axis=0)
            if self.degree_sharded and lat_axis is not None:
                c_ri = jax.lax.all_gather(c_ri, lat_axis, axis=-2, tiled=True)
            f_ri = jnp.einsum("r...lm,mlk->r...km", c_ri, local_leg, precision=_HIGHEST)
            if lon_axis is not None and p_lon > 1:
                if self.order_sharded:
                    local_nlat = f_ri.shape[-2]
                    lat_pad = math.ceil(local_nlat / p_lon) * p_lon - local_nlat
                    if lat_pad > 0:
                        pad_lat = [(0, 0)] * (f_ri.ndim - 2) + [(0, lat_pad), (0, 0)]
                        f_ri = jnp.pad(f_ri, pad_lat)
                    f_ri = jax.lax.all_to_all(
                        f_ri, lon_axis, split_axis=-2, concat_axis=-1, tiled=True
                    )
                    spectrum = jax.lax.complex(f_ri[0], f_ri[1])[..., : self.mmax]
                    spatial = jnp.fft.irfft(spectrum, n=self.nlon, axis=-1, norm="forward")
                    spatial = jax.lax.all_to_all(
                        spatial, lon_axis, split_axis=-1, concat_axis=-2, tiled=True
                    )
                    if lat_pad > 0:
                        spatial = spatial[..., :local_nlat, :]
                else:
                    spectrum = jax.lax.complex(f_ri[0], f_ri[1])[..., : self.mmax]
                    spatial = jnp.fft.irfft(spectrum, n=self.nlon, axis=-1, norm="forward")
                    lon_start = jax.lax.axis_index(lon_axis) * local_nlon
                    spatial = jax.lax.dynamic_slice_in_dim(spatial, lon_start, local_nlon, axis=-1)
            else:
                spectrum = jax.lax.complex(f_ri[0], f_ri[1])[..., : self.mmax]
                spatial = jnp.fft.irfft(spectrum, n=self.nlon, axis=-1, norm="forward")
            return spatial.astype(out_dtype) if out_dtype is not None else spatial

        return _mapped(arr, leg_sharded)

    def inverse(
        self,
        coeffs: Complex[Array, "*batch lmax mmax"],
        *,
        out_dtype: DTypeLike | None = None,
        shard_batch: bool | None = None,
    ) -> Float[Array, "*batch nlat nlon"]:
        """Inverse (synthesis) real SHT producing a field on the last two axes.

        Args:
            coeffs: Complex spherical harmonic coefficients with trailing shape
                ``(lmax_effective, mmax_effective)``.
            out_dtype: Optional real output dtype (e.g. to cast back to
                ``bfloat16`` after float32 synthesis).
            shard_batch: Optional override for sharding axis 0 across ``batch_axis``
                when ``mesh`` is configured.

        Returns:
            Real spherical field with trailing shape ``(nlat, nlon)``.

        Raises:
            ValueError: If ``coeffs`` has rank < 2 or mismatched trailing spectral shape.
        """
        arr = jnp.asarray(coeffs)
        if arr.ndim < 2 or arr.shape[-2:] != (self.lmax_effective, self.mmax_effective):
            raise ValueError(
                f"Expected trailing spectral shape ({self.lmax_effective}, {self.mmax_effective}) "
                f"with rank >= 2; got {arr.shape}"
            )
        if not self._is_distributed():
            return self._inverse_single(arr, out_dtype=out_dtype)

        real_dtype = jnp.dtype(arr.real.dtype)
        spatial_spec, spectral_spec = self.resolve_specs(
            arr.ndim, arr.shape[0], shard_batch=shard_batch
        )
        if self._uses_slab_all_to_all(arr.shape[:-2], shard_batch=shard_batch):
            return self._inverse_slab_all_to_all(
                arr, real_dtype, spatial_spec, spectral_spec, out_dtype=out_dtype
            )
        return self._inverse_sharded(
            arr, real_dtype, spatial_spec, spectral_spec, out_dtype=out_dtype
        )


__all__ = [
    "RealSphericalHarmonicTransform",
    "SHTCollectiveStrategy",
    "quadrature_nodes_and_weights",
    "validate_mesh_axes",
]
