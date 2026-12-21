"""Multi-Scale Fourier Neural Operator implementation.

Implements a hierarchical Fourier operator architecture combining dyadically
downsampled spectral convolution branches (extending single-grid FNO,
Li et al., ICLR 2021, arXiv:2010.08895) with per-position softmax scale-attention
weights (*Attention to Scale*, Chen et al., CVPR 2016, arXiv:1511.03339, Eq. 2;
*Learning Spatial Fusion for Single-Shot Object Detection* / ASFF, Liu et al.,
2019, arXiv:1911.09516, §3.2) modulating each upsampled branch prior to learned
multi-scale channel fusion.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from artifex.generative_models.core.gradient_checkpointing import apply_remat
from flax import nnx

from opifex.neural.operators.fno.base import FourierLayer


class ScaleAttentionGate(nnx.Module):
    """Per-position softmax scale-attention gate (Chen et al., CVPR 2016, Eq. 2).

    Maps the ``S`` upsampled multi-scale feature maps ``{f^s}_{s=1}^S`` at each spatial
    position ``i`` through a two-layer pointwise bottleneck network into scale logits
    ``h_i^s`` and softmax weights ``w_i^s = exp(h_i^s) / sum_t exp(h_i^t)`` shared across
    channels (Chen et al., CVPR 2016, arXiv:1511.03339, Eq. 2; Liu et al., 2019,
    arXiv:1911.09516, §3.2). The first layer is factored per scale as
    ``sum_s W_1^{(s)} f_i^s + b_1`` — algebraically identical to a ``1x1`` projection on
    ``[f_i^1; ...; f_i^S]`` without materializing an ``(B, *spatial, S * C)`` buffer.
    Unlike Chen et al. Eq. 1's parameter-free branch sum ``sum_s w_i^s f_i^s``, each scale
    branch is modulated by ``S * w_i^s`` before concatenation into ``scale_fusion`` so
    distinct per-scale linear fusion blocks are retained and uniform weights
    ``w_i^s = 1 / S`` preserve unit scale (reducing to ``S`` times the weighted sum when
    ``scale_fusion``'s per-scale blocks are equal).
    """

    def __init__(
        self,
        hidden_channels: int,
        num_scales: int,
        *,
        activation: Callable[[jax.Array], jax.Array] = nnx.gelu,
        dropout_rate: float = 0.0,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize per-position scale-attention gate.

        Args:
            hidden_channels: Per-scale feature channel dimension ``C``.
            num_scales: Number of spatial resolution branches ``S``.
            activation: Bottleneck activation function.
            dropout_rate: Optional dropout rate on bottleneck features.
            rngs: Random number generators.
        """
        self.hidden_channels = hidden_channels
        self.num_scales = num_scales
        bottleneck = max(hidden_channels // 4, num_scales)
        self.scale_projs = nnx.List(
            [
                nnx.Linear(
                    in_features=hidden_channels,
                    out_features=bottleneck,
                    use_bias=(scale_idx == 0),
                    rngs=rngs,
                )
                for scale_idx in range(num_scales)
            ]
        )
        self.score_proj = nnx.Linear(
            in_features=bottleneck,
            out_features=num_scales,
            kernel_init=nnx.initializers.normal(0.01),
            rngs=rngs,
        )
        self.activation = activation
        self.dropout: nnx.Dropout | None = (
            nnx.Dropout(rate=dropout_rate, rngs=rngs) if dropout_rate > 0.0 else None
        )

    def weights(
        self,
        scale_outputs: list[jax.Array],
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Compute per-position softmax scale weights ``(batch, *spatial, num_scales)``."""
        acc = self.scale_projs[0](jnp.moveaxis(scale_outputs[0], 1, -1))
        for scale_idx in range(1, self.num_scales):
            acc = acc + self.scale_projs[scale_idx](jnp.moveaxis(scale_outputs[scale_idx], 1, -1))
        hidden = self.activation(acc)
        if self.dropout is not None:
            hidden = self.dropout(hidden, rngs=rngs)
        return jax.nn.softmax(self.score_proj(hidden), axis=-1)

    def __call__(
        self,
        scale_outputs: list[jax.Array],
        *,
        rngs: nnx.Rngs | None = None,
    ) -> list[jax.Array]:
        """Modulate ``scale_outputs`` by ``S * w_i^s`` at every spatial location."""
        scale_weights = self.weights(scale_outputs, rngs=rngs)
        scale_factor = float(self.num_scales)
        return [
            scale_outputs[scale_idx] * (scale_factor * scale_weights[..., scale_idx][:, None, ...])
            for scale_idx in range(self.num_scales)
        ]


class MultiScaleFourierNeuralOperator(nnx.Module):
    """Multi-Scale Fourier Neural Operator for hierarchical resolution handling.

    Evaluates parallel spectral convolution branches across dyadically pooled
    spatial scales (extending Li et al., ICLR 2021), upsamples each branch back
    to the input grid, and when ``use_cross_scale_attention=True`` modulates each
    scale's feature map at every spatial position by ``S * w_i^s`` using softmax
    scale-attention weights ``w_i^s`` (Chen et al., CVPR 2016, arXiv:1511.03339,
    Eq. 2; Liu et al., 2019, arXiv:1911.09516, §3.2) prior to learned pointwise
    ``scale_fusion`` (departing from Chen et al. Eq. 1's parameter-free sum so
    per-scale linear fusion blocks remain distinct while uniform weights ``1 / S``
    act as identity scaling).

    Compiled ``float32`` XLA CPU temporary memory (``use_gradient_checkpointing=True``,
    ``modes_per_scale=[16, 8, 4]``, ``num_layers_per_scale=[2, 2, 2]``):

    - 2D ``256x256``, batch 4, 64 channels: forward ``387 MiB`` (``448 MiB`` attention
      off), ``value_and_grad`` ``978 MiB`` (``610 MiB`` attention off).
    - 2D ``128x128``, batch 1, 32 channels: forward ``17.2 MiB`` (``17.2 MiB`` attention
      off), ``value_and_grad`` ``30.2 MiB`` (``22.8 MiB`` attention off).
    - 1D ``4096`` points, batch 8, 64 channels: forward ``92.8 MiB`` (``89.6 MiB``
      attention off), ``value_and_grad`` ``179 MiB`` (``132 MiB`` attention off).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        modes_per_scale: Sequence[int],
        num_layers_per_scale: Sequence[int],
        *,
        spatial_dims: int = 2,
        activation: Callable[[jax.Array], jax.Array] = nnx.gelu,
        use_cross_scale_attention: bool = True,
        dropout_rate: float = 0.0,
        use_gradient_checkpointing: bool = True,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize Multi-Scale FNO.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            hidden_channels: Hidden channel dimension
            modes_per_scale: List of Fourier modes for each scale
            num_layers_per_scale: List of layer counts for each scale
            spatial_dims: Number of spatial dimensions (1 or 2)
            activation: Activation function
            use_cross_scale_attention: Whether to modulate scale branches with
                per-position softmax scale weights (Chen et al., CVPR 2016, Eq. 2)
                prior to ``scale_fusion``
            dropout_rate: Dropout rate for Fourier layers and scale-attention bottleneck
            use_gradient_checkpointing: Whether to rematerialize scale Fourier layers
            rngs: Random number generators

        Raises:
            ValueError: If ``spatial_dims`` is not 1 or 2, or ``modes_per_scale`` is
                empty or differs in length from ``num_layers_per_scale``.
        """
        if spatial_dims not in (1, 2):
            raise ValueError(f"spatial_dims must be 1 or 2; got {spatial_dims}.")
        if not modes_per_scale:
            raise ValueError("modes_per_scale must contain at least one scale.")
        if len(modes_per_scale) != len(num_layers_per_scale):
            raise ValueError(
                f"modes_per_scale ({len(modes_per_scale)}) and num_layers_per_scale "
                f"({len(num_layers_per_scale)}) must have equal length."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.modes_per_scale = tuple(modes_per_scale)
        self.num_layers_per_scale = tuple(num_layers_per_scale)
        self.num_scales = len(self.modes_per_scale)
        self.activation = activation
        self.use_cross_scale_attention = use_cross_scale_attention
        self.dropout_rate = dropout_rate
        self.spatial_dims = spatial_dims
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # Input projection
        self.input_proj = nnx.Linear(
            in_features=in_channels,
            out_features=hidden_channels,
            rngs=rngs,
        )

        # Multi-scale Fourier layers
        scale_layers_temp = []
        for _scale_idx, (modes, num_layers) in enumerate(
            zip(modes_per_scale, num_layers_per_scale, strict=True)
        ):
            scale_layers = []
            for _layer_idx in range(num_layers):
                layer = FourierLayer(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    modes=modes,
                    activation=activation,
                    spatial_dims=spatial_dims,
                    rngs=rngs,
                )
                scale_layers.append(layer)
            scale_layers_temp.append(nnx.List(scale_layers))

        self.scale_layers = nnx.List(scale_layers_temp)

        # Scale fusion layers
        self.scale_fusion = nnx.Linear(
            in_features=hidden_channels * self.num_scales,
            out_features=hidden_channels,
            rngs=rngs,
        )

        # Output projection
        self.output_proj = nnx.Linear(
            in_features=hidden_channels,
            out_features=out_channels,
            rngs=rngs,
        )

        # Dropout for regularization
        self.dropout: nnx.Dropout | None
        if dropout_rate > 0.0:
            self.dropout = nnx.Dropout(rate=dropout_rate, rngs=rngs)
        else:
            self.dropout = None

        # Per-position softmax scale-attention gate (Chen et al., CVPR 2016, Eq. 2).
        # Initialized after the shared projections so backbone and fusion weights match
        # identically for a given rngs seed whether scale attention is enabled or disabled.
        self.cross_scale_attention: ScaleAttentionGate | None
        if use_cross_scale_attention:
            self.cross_scale_attention = ScaleAttentionGate(
                hidden_channels=hidden_channels,
                num_scales=self.num_scales,
                activation=activation,
                dropout_rate=dropout_rate,
                rngs=rngs,
            )
        else:
            self.cross_scale_attention = None

    def _apply_scale_layers(
        self,
        x: jax.Array,
        scale_idx: int,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply Fourier layers for a specific scale."""
        for layer in self.scale_layers[scale_idx]:
            x = apply_remat(layer)(x) if self.use_gradient_checkpointing else layer(x)
            if self.dropout is not None:
                x = self.dropout(x, rngs=rngs)

        return x

    def _downsample(self, x: jax.Array, factor: int) -> jax.Array:
        """Downsample input for coarser scales."""
        if factor == 1:
            return x

        # Use average pooling for downsampling
        if len(x.shape) == 3:  # 1D case
            return jnp.mean(x.reshape(x.shape[0], x.shape[1], -1, factor), axis=-1)
        if len(x.shape) == 4:  # 2D case
            return jnp.mean(
                jnp.mean(x.reshape(x.shape[0], x.shape[1], -1, factor, x.shape[3]), axis=3).reshape(
                    x.shape[0], x.shape[1], x.shape[2] // factor, -1, factor
                ),
                axis=4,
            )
        raise ValueError(f"Unsupported input shape: {x.shape}")

    def _upsample(self, x: jax.Array, target_shape: tuple[int, ...]) -> jax.Array:
        """Upsample output to target resolution."""
        if x.shape == target_shape:
            return x

        # Use linear interpolation for upsampling
        if len(target_shape) == 3:  # 1D case
            return jax.image.resize(x, target_shape, method="linear", antialias=True)
        if len(target_shape) == 4:  # 2D case
            return jax.image.resize(x, target_shape, method="bilinear", antialias=True)
        raise ValueError(f"Unsupported target shape: {target_shape}")

    @staticmethod
    def _apply_pointwise_linear(x: jax.Array, linear: nnx.Linear) -> jax.Array:
        """Apply a channel-wise linear projection across channels-first spatial fields."""
        return jnp.moveaxis(linear(jnp.moveaxis(x, 1, -1)), -1, 1)

    def _apply_input_projection(self, x: jax.Array) -> jax.Array:
        """Apply input projection handling 1D and 2D spatial fields."""
        if x.ndim not in (3, 4):
            raise ValueError(f"Unsupported input shape: {x.shape}; expected 3D or 4D")
        return self._apply_pointwise_linear(x, self.input_proj)

    def _process_multiple_scales(
        self,
        x: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> list[jax.Array]:
        """Process input at multiple scales."""
        scale_outputs = []
        for scale_idx in range(self.num_scales):
            # Downsample for coarser scales
            downsample_factor = 2**scale_idx
            x_scale = self._downsample(x, downsample_factor)

            # Apply scale-specific Fourier layers
            x_scale = self._apply_scale_layers(x_scale, scale_idx, rngs=rngs)

            # Upsample back to original resolution
            x_scale = self._upsample(x_scale, x.shape)
            scale_outputs.append(x_scale)

        return scale_outputs

    def _apply_cross_scale_attention(
        self,
        scale_outputs: list[jax.Array],
        *,
        rngs: nnx.Rngs | None = None,
    ) -> list[jax.Array]:
        """Modulate upsampled scale representations via per-position softmax scale attention."""
        if self.cross_scale_attention is None:
            return scale_outputs
        return self.cross_scale_attention(scale_outputs, rngs=rngs)

    def __call__(self, x: jax.Array, *, rngs: nnx.Rngs | None = None) -> jax.Array:
        """Apply Multi-Scale FNO.

        Args:
            x: Input tensor (batch, in_channels, *spatial_dims)
            rngs: Optional call-time random number generators for dropout layers

        Returns:
            Output tensor (batch, out_channels, *spatial_dims)

        Raises:
            ValueError: If ``x`` does not have rank ``spatial_dims + 2`` or any spatial
                dimension is not divisible by ``2 ** (num_scales - 1)``.
        """
        expected_ndim = self.spatial_dims + 2
        if x.ndim != expected_ndim:
            raise ValueError(
                f"Unsupported input shape: {x.shape}; expected {expected_ndim}D "
                f"(batch, channels, *{self.spatial_dims}D spatial) tensor."
            )
        max_downsample = 2 ** (self.num_scales - 1)
        if any(extent % max_downsample != 0 for extent in x.shape[2:]):
            raise ValueError(
                f"Spatial extents {x.shape[2:]} must each be divisible by "
                f"2**(num_scales - 1) = {max_downsample} for num_scales={self.num_scales}."
            )

        # Apply input projection
        x = self._apply_input_projection(x)

        # Process at multiple scales and exchange cross-scale context
        scale_outputs = self._process_multiple_scales(x, rngs=rngs)
        scale_outputs = self._apply_cross_scale_attention(scale_outputs, rngs=rngs)

        # Fuse scale representations and project to output channels
        combined = jnp.concatenate(scale_outputs, axis=1)
        fused = self._apply_pointwise_linear(combined, self.scale_fusion)
        return self._apply_pointwise_linear(fused, self.output_proj)
