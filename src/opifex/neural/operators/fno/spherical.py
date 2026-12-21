"""Spherical Fourier Neural Operator (SFNO) implementation.

This module provides FNO variants for data naturally defined on spherical
domains using spherical harmonic decompositions. Ideal for global climate
modeling, atmospheric science, and planetary-scale phenomena.

The spectral transform is a genuine orthonormalized real spherical harmonic
transform (SHT) provided by :mod:`opifex.neural.operators.fno._sht_quadrature`
-- replacing the earlier 2D-FFT approximation. The operator follows the Spherical
Fourier Neural Operator of Bonev et al. 2023 (arXiv:2306.03838); the spectral
convolution applies a learnable complex channel weight per ``(l, m)`` mode.
"""

import math
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any

import jax
import jax.numpy as jnp
from beartype import beartype
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from jax.typing import DTypeLike
from jaxtyping import Array
from substrax.spmd import replicate_module_on_mesh

from opifex.neural.operators.fno._sht_quadrature import (
    _validate_mesh_axes,
    quadrature_nodes_and_weights,
    RealSphericalHarmonicTransform,
    SHTCollectiveStrategy,
)


@cache
def _get_spherical_basis(
    nlat: int,
    nlon: int,
    lmax: int,
    mmax: int,
    grid: str,
    mesh: Mesh | None = None,
    lat_axis: str | None = None,
    lon_axis: str | None = None,
    batch_axis: str | None = None,
    pad_to_mesh: bool = False,
    strategy: SHTCollectiveStrategy = "reduce_scatter",
) -> RealSphericalHarmonicTransform:
    """Return a cached real SHT transform for a fixed grid, truncation, and mesh topology.

    The transform holds only static NumPy float64 constants (trace-agnostic across
    JIT traces), so caching it by concrete grid/truncation/mesh keeps the forward
    and inverse transforms ``jit`` / ``grad`` / ``vmap`` compatible while
    avoiding repeated Legendre precompute.

    Args:
        nlat: Number of latitude grid points.
        nlon: Number of longitude grid points.
        lmax: Maximum spherical harmonic degree ``+ 1`` (non-inclusive).
        mmax: Maximum azimuthal order ``+ 1`` (non-inclusive).
        grid: Latitude quadrature grid identifier.
        mesh: Optional JAX device mesh for distributed execution.
        lat_axis: Optional mesh axis partitioning latitude / degree.
        lon_axis: Optional mesh axis partitioning longitude / order.
        batch_axis: Optional mesh axis partitioning the leading batch axis.
        pad_to_mesh: Whether to zero-pad spectral dimensions to mesh multiples.
        strategy: Collective strategy for 1D latitude-slab transforms.

    Returns:
        Cached :class:`RealSphericalHarmonicTransform` for the requested configuration.
    """
    return RealSphericalHarmonicTransform(
        nlat=nlat,
        nlon=nlon,
        lmax=lmax,
        mmax=mmax,
        grid=grid,
        mesh=mesh,
        lat_axis=lat_axis,
        lon_axis=lon_axis,
        batch_axis=batch_axis,
        pad_to_mesh=pad_to_mesh,
        strategy=strategy,
    )


def _sharded_param(
    value: Array,
    *,
    mesh: Mesh | None,
    spec: PartitionSpec,
) -> nnx.Param[Array]:
    """Wrap ``value`` in an ``nnx.Param``, placing it on ``mesh`` when distributed."""
    if mesh is None:
        return nnx.Param(value)
    placed = jax.device_put(value, NamedSharding(mesh, spec))
    return nnx.Param(placed, out_sharding=spec, mesh=mesh)


class SphericalHarmonicConvolution(nnx.Module):
    """Spherical harmonic convolution for spherical domains.

    Operates in spherical harmonic space analogous to how standard FNO operates
    in Fourier space, but adapted for spherical geometry. The coefficient layout
    is ``(batch, channels, lmax, mmax)`` with non-negative orders ``m`` only,
    matching the real SHT of :class:`RealSphericalHarmonicTransform`.

    When ``so3_equivariant=True`` (Bonev et al. 2023, Section 3.3), the spectral
    weights are real-valued and indexed only by degree ``l`` (shared across all
    azimuthal orders ``m``), which by Schur's lemma commutes with every 3D
    rotation ``R in SO(3)`` while preserving real-field conjugate symmetry.

    When ``mesh`` is supplied, spectral weights are partitioned along ``lat_axis``
    (degree ``l``) and optionally ``lon_axis`` (order ``m``, when
    ``so3_equivariant=False``) using ``nnx.Param(..., out_sharding=..., mesh=...)``.
    """

    @beartype
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        lmax: int,  # Maximum spherical harmonic degree (non-inclusive)
        mmax: int | None = None,  # Maximum azimuthal order (non-inclusive)
        *,
        so3_equivariant: bool = False,
        mesh: Mesh | None = None,
        lat_axis: str | None = None,
        lon_axis: str | None = None,
        batch_axis: str | None = None,
        pad_to_mesh: bool = False,
        param_dtype: DTypeLike = jnp.float32,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize spherical harmonic convolution.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            lmax: Maximum spherical harmonic degree (controls resolution).
            mmax: Maximum azimuthal order (if ``None``, uses ``lmax``).
            so3_equivariant: When ``True``, use real degree-only weights
                ``(in_channels, out_channels, lmax)`` shared across orders ``m``
                for exact ``SO(3)`` equivariance.
            mesh: Optional JAX device mesh for degree/order parameter sharding.
            lat_axis: Mesh axis name partitioning spherical degree ``l``.
            lon_axis: Optional mesh axis name partitioning azimuthal order ``m``.
            batch_axis: Optional mesh axis name partitioning the leading batch axis.
            pad_to_mesh: When ``True``, zero-pad ``lmax`` / ``mmax`` to multiples of
                the mesh axes so spectral parameters stay evenly sharded.
            param_dtype: Floating-point dtype for spectral convolution weights.
            rngs: Random number generator state.

        Raises:
            ValueError: If ``lmax < 1``, ``mmax < 1``, or mesh axes are invalid.
        """
        if lmax < 1:
            raise ValueError(f"lmax must be positive, got {lmax}")
        if mmax is not None and mmax < 1:
            raise ValueError(f"mmax must be positive, got {mmax}")
        p_lat, p_lon, _ = _validate_mesh_axes(
            mesh=mesh,
            lat_axis=lat_axis,
            lon_axis=lon_axis,
            batch_axis=batch_axis,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lmax = lmax
        self.mmax = min(mmax, lmax) if mmax is not None else lmax
        self.so3_equivariant = so3_equivariant
        self.mesh = mesh
        self.lat_axis = lat_axis
        self.lon_axis = lon_axis
        self.batch_axis = batch_axis
        self.pad_to_mesh = pad_to_mesh

        self.lmax_effective = math.ceil(lmax / p_lat) * p_lat if pad_to_mesh else lmax
        self.mmax_effective = math.ceil(self.mmax / p_lon) * p_lon if pad_to_mesh else self.mmax
        self.degree_sharded = (
            (mesh is not None)
            and (lat_axis is not None)
            and (p_lat > 1)
            and (self.lmax_effective % p_lat == 0)
        )
        self.order_sharded = (
            (mesh is not None)
            and (lon_axis is not None)
            and (p_lon > 1)
            and (self.mmax_effective % p_lon == 0)
        )

        scale = (2 / (in_channels + out_channels)) ** 0.5
        deg_axis = lat_axis if self.degree_sharded else None
        ord_axis = lon_axis if self.order_sharded else None

        if so3_equivariant:
            wr = (
                jax.random.normal(
                    rngs.params(), (in_channels, out_channels, lmax), dtype=param_dtype
                )
                * scale
            )
            if self.lmax_effective > lmax:
                wr = jnp.pad(wr, ((0, 0), (0, 0), (0, self.lmax_effective - lmax)))
            w_spec = PartitionSpec(None, None, deg_axis)
            self.weight_real = _sharded_param(wr, mesh=mesh, spec=w_spec)
            self.weight_imag: nnx.Param[Array] | None = None
        else:
            wr = (
                jax.random.normal(
                    rngs.params(), (in_channels, out_channels, lmax, self.mmax), dtype=param_dtype
                )
                * scale
            )
            wi = (
                jax.random.normal(
                    rngs.params(), (in_channels, out_channels, lmax, self.mmax), dtype=param_dtype
                )
                * scale
            )
            if self.lmax_effective > lmax or self.mmax_effective > self.mmax:
                pad = (
                    (0, 0),
                    (0, 0),
                    (0, self.lmax_effective - lmax),
                    (0, self.mmax_effective - self.mmax),
                )
                wr = jnp.pad(wr, pad)
                wi = jnp.pad(wi, pad)
            w_spec = PartitionSpec(None, None, deg_axis, ord_axis)
            self.weight_real = _sharded_param(wr, mesh=mesh, spec=w_spec)
            self.weight_imag = _sharded_param(wi, mesh=mesh, spec=w_spec)

    def _spectral_spec(self, x_sht: Array, *, ord_axis: str | None) -> PartitionSpec:
        """Resolve the sharding ``PartitionSpec`` of ``x_sht`` on ``self.mesh``."""
        assert self.mesh is not None
        p_batch = int(self.mesh.shape[self.batch_axis]) if self.batch_axis is not None else 1
        use_batch = (
            self.batch_axis is not None
            and p_batch > 1
            and x_sht.ndim >= 4
            and x_sht.shape[0] % p_batch == 0
        )
        lead: list[str | None] = [self.batch_axis if use_batch else None] + [None] * (
            x_sht.ndim - 3
        )
        deg_axis = self.lat_axis if self.degree_sharded else None
        return PartitionSpec(*lead, deg_axis, ord_axis)

    def _apply_local(self, x_modes: Array, wr: Array, wi: Array | None) -> Array:
        """Contract local spectral modes with real (SO(3)) or complex channel weights."""
        real_dtype = x_modes.real.dtype
        if self.so3_equivariant:
            w_r = wr.astype(real_dtype)
            x_ri = jnp.stack([x_modes.real, x_modes.imag], axis=0)
            out_ri = jnp.einsum(
                "r...ilm,iol->r...olm", x_ri, w_r, precision=jax.lax.Precision.HIGHEST
            )
            return jax.lax.complex(out_ri[0], out_ri[1])
        assert wi is not None
        weight = jax.lax.complex(wr.astype(real_dtype), wi.astype(real_dtype))
        return jnp.einsum(
            "...ilm,iolm->...olm", x_modes, weight, precision=jax.lax.Precision.HIGHEST
        )

    def __call__(self, x_sht: Array) -> Array:
        """Apply spherical harmonic convolution.

        Args:
            x_sht: Spherical harmonic coefficients ``(batch, channels, lmax, mmax)``.

        Returns:
            Transformed coefficients ``(batch, out_channels, lmax, mmax)``.

        Raises:
            ValueError: If sharded degree or order dimensions on ``x_sht`` do not match
                ``lmax_effective`` or ``mmax_effective``.
        """
        if self.mesh is not None and (self.degree_sharded or self.order_sharded):
            if self.degree_sharded and x_sht.shape[-2] != self.lmax_effective:
                raise ValueError(
                    f"Sharded degree dimension mismatch: got {x_sht.shape[-2]}, "
                    f"expected {self.lmax_effective}"
                )
            p_lon = int(self.mesh.shape[self.lon_axis]) if self.lon_axis is not None else 1
            x_ord_axis = (
                self.lon_axis
                if (self.lon_axis is not None and p_lon > 1 and x_sht.shape[-1] % p_lon == 0)
                else None
            )
            deg_axis = self.lat_axis if self.degree_sharded else None
            c_spec = self._spectral_spec(x_sht, ord_axis=x_ord_axis)
            if self.so3_equivariant:
                w_spec = PartitionSpec(None, None, deg_axis)

                @jax.shard_map(
                    mesh=self.mesh,
                    in_specs=(c_spec, w_spec),
                    out_specs=c_spec,
                    check_vma=True,
                )
                def _mapped_so3(c_loc: Array, wr_loc: Array) -> Array:
                    l_end = min(wr_loc.shape[-1], c_loc.shape[-2])
                    return self._apply_local(c_loc[..., :l_end, :], wr_loc[:, :, :l_end], None)

                return _mapped_so3(x_sht, self.weight_real[...])

            assert self.weight_imag is not None
            m_end = min(self.mmax_effective, x_sht.shape[-1])
            wr_src = self.weight_real[...]
            wi_src = self.weight_imag[...]
            if m_end < self.mmax_effective:
                wr_src = wr_src[:, :, :, :m_end]
                wi_src = wi_src[:, :, :, :m_end]
            w_ord_axis = (
                self.lon_axis
                if (self.lon_axis is not None and p_lon > 1 and m_end % p_lon == 0)
                else None
            )
            if x_sht.shape[-1] > self.mmax_effective and x_ord_axis is not None:
                raise ValueError(
                    f"Sharded order dimension {x_sht.shape[-1]} exceeds conv "
                    f"mmax_effective={self.mmax_effective}"
                )
            w_spec = PartitionSpec(None, None, deg_axis, w_ord_axis)
            out_spec = self._spectral_spec(x_sht, ord_axis=w_ord_axis)

            @jax.shard_map(
                mesh=self.mesh,
                in_specs=(c_spec, w_spec, w_spec),
                out_specs=out_spec,
                check_vma=True,
            )
            def _mapped_complex(c_loc: Array, wr_loc: Array, wi_loc: Array) -> Array:
                l_end = min(wr_loc.shape[-2], c_loc.shape[-2])
                m_loc_end = min(wr_loc.shape[-1], c_loc.shape[-1])
                return self._apply_local(
                    c_loc[..., :l_end, :m_loc_end],
                    wr_loc[:, :, :l_end, :m_loc_end],
                    wi_loc[:, :, :l_end, :m_loc_end],
                )

            return _mapped_complex(x_sht, wr_src, wi_src)

        l_end = min(self.lmax_effective, x_sht.shape[-2])
        m_end = min(self.mmax_effective, x_sht.shape[-1])
        x_modes = x_sht[..., :l_end, :m_end]
        if self.so3_equivariant:
            return self._apply_local(x_modes, self.weight_real[:, :, :l_end], None)
        assert self.weight_imag is not None
        return self._apply_local(
            x_modes,
            self.weight_real[:, :, :l_end, :m_end],
            self.weight_imag[:, :, :l_end, :m_end],
        )


class SphericalFourierNeuralOperator(nnx.Module):
    """
    Spherical Fourier Neural Operator for data on spherical domains.

    Uses spherical harmonic transforms instead of regular FFTs,
    making it ideal for:
    - Global atmospheric modeling
    - Ocean circulation
    - Planetary science
    - Any data naturally defined on spheres

    Supports optional ``SO(3)``-equivariant degree-only spectral weights
    (``so3_equivariant=True``) and unified single-device / 1D-slab / 2D-pencil
    Shardy SPMD execution via ``mesh``, ``lat_axis``, ``lon_axis``, and
    ``batch_axis``.
    """

    @beartype
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int | None = None,
        num_layers: int = 4,
        activation: Callable = nnx.gelu,
        grid: str = "legendre-gauss",  # Latitude quadrature grid for the SHT
        *,
        so3_equivariant: bool = False,
        mesh: Mesh | None = None,
        lat_axis: str | None = None,
        lon_axis: str | None = None,
        batch_axis: str | None = None,
        pad_to_mesh: bool = False,
        strategy: SHTCollectiveStrategy = "reduce_scatter",
        param_dtype: DTypeLike = jnp.float32,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize Spherical FNO.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            hidden_channels: Hidden layer width.
            lmax: Maximum spherical harmonic degree (controls spectral resolution).
            mmax: Maximum azimuthal order (if ``None``, uses ``lmax``).
            num_layers: Number of SFNO layers.
            activation: Activation function.
            grid: Latitude quadrature grid for the real SHT
                (``"legendre-gauss"``, ``"equiangular"``, ``"clenshaw-curtis"``,
                ``"equiangular-poles"``, or ``"driscoll-healy"``).
            so3_equivariant: When ``True``, constrain every spectral convolution to
                real degree-only weights for exact ``SO(3)`` equivariance.
            mesh: Optional JAX device mesh for distributed execution.
            lat_axis: Mesh axis name partitioning latitude / spherical degree.
            lon_axis: Optional mesh axis name partitioning longitude / azimuthal order.
            batch_axis: Optional mesh axis name partitioning the leading batch axis.
            pad_to_mesh: Whether to zero-pad spectral dimensions to mesh multiples.
            strategy: Collective strategy for 1D latitude-slab transforms.
            param_dtype: Floating-point dtype for all learnable parameters.
            rngs: Random number generator state.

        Raises:
            ValueError: If ``lmax < 1``, ``mmax < 1``, or mesh / strategy options are invalid.
        """
        if lmax < 1:
            raise ValueError(f"lmax must be positive, got {lmax}")
        if mmax is not None and mmax < 1:
            raise ValueError(f"mmax must be positive, got {mmax}")
        _validate_mesh_axes(
            mesh=mesh,
            lat_axis=lat_axis,
            lon_axis=lon_axis,
            batch_axis=batch_axis,
            strategy=strategy,
        )
        self.lmax = lmax
        self.mmax = min(mmax, lmax) if mmax is not None else lmax
        self.num_layers = num_layers
        self.activation = activation
        self.grid = grid
        self.so3_equivariant = so3_equivariant
        self.mesh = mesh
        self.lat_axis = lat_axis
        self.lon_axis = lon_axis
        self.batch_axis = batch_axis
        self.pad_to_mesh = pad_to_mesh
        self.strategy = strategy

        # Lifting layer
        self.lifting = nnx.Linear(in_channels, hidden_channels, param_dtype=param_dtype, rngs=rngs)

        # Spherical convolution and pointwise skip layers stored in nnx.List.
        self.convs = nnx.List(
            [
                SphericalHarmonicConvolution(
                    hidden_channels,
                    hidden_channels,
                    lmax,
                    mmax,
                    so3_equivariant=so3_equivariant,
                    mesh=mesh,
                    lat_axis=lat_axis,
                    lon_axis=lon_axis,
                    batch_axis=batch_axis,
                    pad_to_mesh=pad_to_mesh,
                    param_dtype=param_dtype,
                    rngs=rngs,
                )
                for _ in range(num_layers)
            ]
        )
        self.skips = nnx.List(
            [
                nnx.Linear(hidden_channels, hidden_channels, param_dtype=param_dtype, rngs=rngs)
                for _ in range(num_layers)
            ]
        )

        # Projection layer
        self.projection = nnx.Linear(
            hidden_channels, out_channels, param_dtype=param_dtype, rngs=rngs
        )

        if mesh is not None:
            replicate_module_on_mesh(self.lifting, mesh)
            replicate_module_on_mesh(self.projection, mesh)
            for skip in self.skips:
                replicate_module_on_mesh(skip, mesh)

    def _basis_for(self, nlat: int, nlon: int) -> RealSphericalHarmonicTransform:
        """Return the cached real SHT transform for the given spatial grid.

        Args:
            nlat: Number of latitude grid points.
            nlon: Number of longitude grid points.

        Returns:
            The :class:`RealSphericalHarmonicTransform` for ``(nlat, nlon)`` truncated to
            this operator's ``(lmax, mmax)`` and mesh topology.
        """
        return _get_spherical_basis(
            nlat,
            nlon,
            self.lmax,
            self.mmax,
            self.grid,
            self.mesh,
            self.lat_axis,
            self.lon_axis,
            self.batch_axis,
            self.pad_to_mesh,
            self.strategy,
        )

    def _spherical_harmonic_transform(self, x: Array) -> Array:
        """Compute the forward real spherical harmonic transform.

        Uses the orthonormalized real SHT (forward/analysis): a real FFT over
        longitude followed by the configured latitude quadrature against the
        associated Legendre polynomials.

        Args:
            x: Input on sphere ``(batch, channels, nlat, nlon)``.

        Returns:
            Complex SHT coefficients ``(batch, channels, lmax, mmax)``.
        """
        nlat, nlon = x.shape[-2:]
        return self._basis_for(nlat, nlon).forward(x)

    def _inverse_spherical_harmonic_transform(
        self,
        x_sht: Array,
        target_shape: Sequence[int],
        *,
        out_dtype: jnp.dtype | None = None,
    ) -> Array:
        """Compute the inverse real spherical harmonic transform (synthesis).

        Args:
            x_sht: SHT coefficients ``(batch, channels, lmax, mmax)``.
            target_shape: Target spatial shape ``(nlat, nlon)``.
            out_dtype: Optional real output dtype to cast synthesized values to.

        Returns:
            Real spatial field on sphere ``(batch, channels, nlat, nlon)``.
        """
        nlat, nlon = target_shape
        return self._basis_for(nlat, nlon).inverse(x_sht, out_dtype=out_dtype)

    @staticmethod
    def _embed_coefficients(coeffs: Array, full_shape: Sequence[int]) -> Array:
        """Zero-pad convolved coefficients back to the full SHT grid.

        The spherical convolution may act on a truncated ``(l, m)`` band; the
        inverse transform requires coefficients on the basis's full grid, so the
        convolved band is re-embedded with zero padding for the dropped modes.

        Args:
            coeffs: Convolved coefficients ``(batch, channels, l_band, m_band)``.
            full_shape: Target coefficient shape from the forward transform.

        Returns:
            Coefficients zero-padded to ``full_shape``.
        """
        pad_l = full_shape[-2] - coeffs.shape[-2]
        pad_m = full_shape[-1] - coeffs.shape[-1]
        if pad_l == 0 and pad_m == 0:
            return coeffs
        return jnp.pad(coeffs, ((0, 0), (0, 0), (0, pad_l), (0, pad_m)))

    def __call__(self, x: Array) -> Array:
        """
        Forward pass through SFNO.

        Args:
            x: Input tensor on sphere (batch, in_channels, nlat, nlon)
               nlat: number of latitude points
               nlon: number of longitude points

        Returns:
            Output tensor (batch, out_channels, nlat, nlon)
        """
        spatial_shape = x.shape[-2:]

        # Lifting
        x = jnp.moveaxis(x, 1, -1)  # Move channels to last: (batch, *spatial, channels)
        x = self.lifting(x)  # Apply linear layer
        x = jnp.moveaxis(x, -1, 1)  # Move channels back: (batch, channels, *spatial)

        # SFNO layers
        for conv, skip in zip(self.convs, self.skips, strict=True):
            # Spherical harmonic transform (forward / analysis)
            x_sht = self._spherical_harmonic_transform(x)

            # Spherical convolution in (l, m) coefficient space
            x_conv = conv(x_sht)

            # Re-embed the (possibly truncated) convolved band into the full SHT
            # coefficient grid before synthesis.
            x_conv = self._embed_coefficients(x_conv, x_sht.shape)

            # Inverse spherical harmonic transform (synthesis), preserving x.dtype.
            x_conv = self._inverse_spherical_harmonic_transform(
                x_conv, spatial_shape, out_dtype=x.dtype
            )

            # Skip connection and activation - FIXED: Handle channel dimensions properly
            x_skip_input = jnp.moveaxis(x, 1, -1)  # Move channels to last
            x_skip = skip(x_skip_input)
            x_skip = jnp.moveaxis(x_skip, -1, 1)  # Move channels back to second position

            x = self.activation(x_conv + x_skip)

        # Projection - FIXED: Handle channel dimensions properly
        x_proj_input = jnp.moveaxis(x, 1, -1)  # Move channels to last
        x_proj = self.projection(x_proj_input)
        return jnp.moveaxis(x_proj, -1, 1)  # Move channels back to second position

    def get_spherical_modes(self, x: Array) -> Array:
        """
        Get spherical harmonic coefficients for analysis.

        Args:
            x: Input tensor on sphere

        Returns:
            Spherical harmonic coefficients
        """
        x = jnp.moveaxis(x, 1, -1)  # Move channels to last: (batch, *spatial, channels)
        x = self.lifting(x)  # Apply linear layer
        x = jnp.moveaxis(x, -1, 1)  # Move channels back: (batch, channels, *spatial)
        return self._spherical_harmonic_transform(x)

    def compute_power_spectrum(self, x: Array) -> Array:
        """Compute the spherical harmonic power spectrum per degree ``l``.

        The real SHT stores only non-negative orders ``m``; the negative orders of
        a real field are their conjugates (except ``m = 0`` and, for even ``nlon``,
        the real-valued Nyquist order ``m = nlon // 2``), so the angular power at
        degree ``l`` weights unpaired modes by ``1`` and paired ``m > 0`` modes by ``2``.

        Args:
            x: Input tensor on sphere ``(batch, channels, nlat, nlon)``.

        Returns:
            Power spectrum ``(batch, channels, lmax)`` as a function of degree.
        """
        nlon = x.shape[-1]
        x_sht = self.get_spherical_modes(x)[..., : self.lmax, : self.mmax]
        squared = jnp.abs(x_sht) ** 2  # (batch, channels, lmax, mmax)
        mmax = squared.shape[-1]

        # Weight m = 0 (and Nyquist m = nlon // 2 for even nlon) by 1.0, others by 2.0.
        order_weights = jnp.full((mmax,), 2.0, dtype=squared.dtype).at[0].set(1.0)
        if nlon % 2 == 0 and mmax > nlon // 2:
            order_weights = order_weights.at[nlon // 2].set(1.0)
        return jnp.sum(squared * order_weights, axis=-1)


# Utility functions for climate/atmospheric applications
def create_climate_sfno(
    in_channels: int = 5,  # T, P, humidity, u_wind, v_wind
    out_channels: int = 5,  # Next state
    lmax: int = 32,
    **kwargs: Any,
) -> SphericalFourierNeuralOperator:
    """Create SFNO optimized for global climate modeling."""
    return SphericalFourierNeuralOperator(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=128,
        lmax=lmax,
        mmax=lmax,
        num_layers=6,
        **kwargs,
    )


def create_weather_sfno(
    in_channels: int = 7,  # Extended meteorological variables
    out_channels: int = 7,
    lmax: int = 64,  # Higher resolution for weather
    **kwargs: Any,
) -> SphericalFourierNeuralOperator:
    """Create SFNO for high-resolution weather prediction."""
    return SphericalFourierNeuralOperator(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=256,
        lmax=lmax,
        mmax=lmax,
        num_layers=8,
        **kwargs,
    )


def create_ocean_sfno(
    in_channels: int = 4,  # Temperature, salinity, u_current, v_current
    out_channels: int = 4,
    lmax: int = 48,
    **kwargs: Any,
) -> SphericalFourierNeuralOperator:
    """Create SFNO for global ocean circulation modeling."""
    return SphericalFourierNeuralOperator(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=160,
        lmax=lmax,
        mmax=lmax,
        num_layers=6,
        **kwargs,
    )


def create_planetary_sfno(
    in_channels: int = 3,  # Generic planetary variables
    out_channels: int = 3,
    lmax: int = 16,  # Lower resolution for planetary scale
    **kwargs: Any,
) -> SphericalFourierNeuralOperator:
    """Create SFNO for planetary-scale phenomena."""
    return SphericalFourierNeuralOperator(
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_channels=96,
        lmax=lmax,
        mmax=lmax,
        num_layers=4,
        **kwargs,
    )


__all__ = [
    "RealSphericalHarmonicTransform",
    "SHTCollectiveStrategy",
    "SphericalFourierNeuralOperator",
    "SphericalHarmonicConvolution",
    "create_climate_sfno",
    "create_ocean_sfno",
    "create_planetary_sfno",
    "create_weather_sfno",
    "quadrature_nodes_and_weights",
]
