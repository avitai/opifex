"""Physics-aware attention mechanisms for neural operators.

This module implements attention mechanisms that incorporate physics constraints
and conservation laws for enhanced neural operator learning.
"""

import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx.nn.attention import (
    dot_product_attention_weights,
    PromoteDtypeFn,
)
from flax.nnx.nn.dtypes import promote_dtype as _default_promote_dtype
from flax.typing import PrecisionLike

from opifex.core.physics.continuity import conservation_residual_loss


def precision_preserving_dot_product_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    bias: jax.Array | None = None,
    mask: jax.Array | None = None,
    broadcast_dropout: bool = True,
    dropout_rng: jax.Array | None = None,
    dropout_rate: float = 0.0,
    *,
    deterministic: bool,
    dtype: jnp.dtype | None = None,
    precision: PrecisionLike = None,
    module: nnx.Module | None = None,
    promote_dtype: PromoteDtypeFn = _default_promote_dtype,
    is_causal: bool = False,
) -> jax.Array:
    """Dot-product attention keeping ``float64`` softmax accumulators under ``x64``.

    ``flax.nnx.dot_product_attention`` delegates to ``jax.nn.dot_product_attention`` when
    ``dropout_rate == 0.0 and module is None``, whose XLA lowering accumulates softmax in
    ``float32``. Routing ``float64`` queries through ``dot_product_attention_weights``
    preserves full ``float64`` precision (including grouped-query attention when
    ``query.shape[-2]`` is a multiple of ``key.shape[-2]`` and ``value.shape[-2]``) while
    retaining the fused kernel for ``float32`` and ``bfloat16``.

    Args:
        query: Query tensor of shape ``(..., q_length, q_heads, head_dim)``.
        key: Key tensor of shape ``(..., kv_length, kv_heads, head_dim)``.
        value: Value tensor of shape ``(..., kv_length, v_heads, v_dim)``.
        bias: Optional additive attention-logit bias.
        mask: Optional boolean attention mask.
        broadcast_dropout: Whether to broadcast dropout masks across batch/head axes.
        dropout_rng: Optional PRNG key for attention-weight dropout when ``not deterministic``.
        dropout_rate: Attention-weight dropout probability in ``[0, 1)``.
        deterministic: If ``True``, disable attention-weight dropout.
        dtype: Optional computation dtype override.
        precision: Optional XLA matmul precision specification.
        module: Optional module for storing intermediate attention weights.
        promote_dtype: Dtype promotion callable applied to ``(query, key, value)``.
        is_causal: If ``True``, apply a causal autoregressive attention mask.

    Returns:
        Attended value tensor of shape ``(..., q_length, q_heads, v_dim)``.

    Raises:
        ValueError: If ``key`` and ``value`` sequence lengths differ or query head count is not
            a multiple of key or value head count.
    """
    query_p, key_p, value_p = promote_dtype((query, key, value), dtype=dtype)
    if key_p.shape[-3] != value_p.shape[-3]:
        raise ValueError(
            f"k, v lengths must match, but got {key_p.shape[-3]} and {value_p.shape[-3]}."
        )
    resolved_dtype = query_p.dtype
    if resolved_dtype != jnp.float64:
        return nnx.dot_product_attention(
            query_p,
            key_p,
            value_p,
            bias=bias,
            mask=mask,
            broadcast_dropout=broadcast_dropout,
            dropout_rng=dropout_rng,
            dropout_rate=dropout_rate,
            deterministic=deterministic,
            dtype=resolved_dtype,
            precision=precision,
            module=module,
            promote_dtype=promote_dtype,
            is_causal=is_causal,
        )
    weights = dot_product_attention_weights(
        query_p,
        key_p,
        bias=bias,
        mask=mask,
        broadcast_dropout=broadcast_dropout,
        dropout_rng=dropout_rng,
        dropout_rate=dropout_rate,
        deterministic=deterministic,
        dtype=resolved_dtype,
        precision=precision,
        module=module,
        promote_dtype=promote_dtype,
        is_causal=is_causal,
    )
    if weights.shape[-3] != value_p.shape[-2]:
        q_heads = weights.shape[-3]
        v_heads = value_p.shape[-2]
        if q_heads % v_heads != 0:
            raise ValueError(
                f"Query heads ({q_heads}) must be multiple of Value heads ({v_heads})."
            )
        n_rep = q_heads // v_heads
        grouped_weights = weights.reshape(
            (*weights.shape[:-3], v_heads, n_rep, *weights.shape[-2:])
        )
        expanded_value = jnp.expand_dims(value_p, axis=-2)
        grouped_out = jnp.einsum(
            "...hgqk,...kh1d->...qhgd", grouped_weights, expanded_value, precision=precision
        )
        return grouped_out.reshape((*grouped_out.shape[:-3], q_heads, grouped_out.shape[-1]))
    return jnp.einsum("...hqk,...khd->...qhd", weights, value_p, precision=precision)


class PhysicsAwareAttention(nnx.Module):
    """Physics-aware attention mechanism with constraint enforcement.

    Integrates physics constraints into the attention mechanism to ensure
    physically meaningful attention patterns.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        *,
        physics_constraints: list[str] | None = None,
        dropout_rate: float = 0.0,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize Physics-Aware Attention mechanism.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            physics_constraints: List of physics constraints to enforce
            dropout_rate: Dropout rate for attention weights
            rngs: Random number generators

        Raises:
            ValueError: If ``embed_dim`` is not divisible by ``num_heads``.
        """
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.physics_constraints = physics_constraints or []
        self.dropout_rate = dropout_rate

        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")

        # Core multi-head attention layer; a fresh block defaults to training mode,
        # matching nnx.Dropout while remaining overridable by .train(), .eval(), and nnx.view.
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            out_features=embed_dim,
            dropout_rate=dropout_rate,
            deterministic=False,
            decode=False,
            attention_fn=precision_preserving_dot_product_attention,
            rngs=rngs,
        )

        # Physics constraint projection (only if constraints are provided)
        self.physics_projection: nnx.Linear | None
        self.constraint_weights: nnx.Param[jax.Array] | None
        if self.physics_constraints:
            self.physics_projection = nnx.Linear(
                in_features=embed_dim,
                out_features=len(self.physics_constraints),
                rngs=rngs,
            )
            self.constraint_weights = nnx.Param(jnp.ones((len(self.physics_constraints),)))
        else:
            self.physics_projection = None
            self.constraint_weights = None

    def __call__(
        self,
        x: jax.Array,
        *,
        physics_info: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply physics-aware attention.

        Args:
            x: Input tensor (batch, seq_len, embed_dim)
            physics_info: Physics constraint information
            rngs: Optional call-time random number generators for attention dropout

        Returns:
            Output tensor with physics-aware attention applied
        """
        # Apply multi-head attention
        attention_output = self.attention(x, rngs=rngs)

        # Apply physics constraints if available
        if self.physics_projection is not None and physics_info is not None:
            # Project attention output to physics constraint space
            physics_weights = self.physics_projection(attention_output)

            # Apply soft constraints based on physics information
            # This is a simplified implementation - in practice, this would
            # incorporate specific physics constraint functions
            constraint_mask = jax.nn.sigmoid(physics_weights)

            # Modulate attention output based on physics constraints
            attention_output = attention_output * constraint_mask.mean(axis=-1, keepdims=True)

        return attention_output


class PhysicsCrossAttention(nnx.Module):
    """Physics-Cross-Attention mechanism for enhanced multi-physics coupling.

    Implements cross-attention between different physics systems with conservation
    law enforcement and adaptive weighting based on physics constraints.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        physics_constraints: list[str],
        num_physics_systems: int,
        *,
        conservation_weight: float = 0.1,
        adaptive_weighting: bool = True,
        cross_system_coupling: bool = True,
        dropout_rate: float = 0.0,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize Physics-Cross-Attention mechanism.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            physics_constraints: List of physics constraints to enforce
            num_physics_systems: Number of different physics systems
            conservation_weight: Weight for conservation law enforcement
            adaptive_weighting: Whether to use adaptive constraint weighting
            cross_system_coupling: Whether to enable cross-system coupling
            dropout_rate: Dropout rate for attention weights
            rngs: Random number generators

        Raises:
            ValueError: If ``embed_dim`` is not divisible by ``num_heads``.
        """
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.physics_constraints = physics_constraints
        self.num_physics_systems = num_physics_systems
        self.conservation_weight = conservation_weight
        self.adaptive_weighting = adaptive_weighting
        self.cross_system_coupling = cross_system_coupling
        self.dropout_rate = dropout_rate

        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")

        # Multi-head cross-attention for each physics system
        cross_attention_layers_temp = []
        for _ in range(num_physics_systems):
            attention_layer = nnx.MultiHeadAttention(
                num_heads=num_heads,
                in_features=embed_dim,
                out_features=embed_dim,
                dropout_rate=dropout_rate,
                deterministic=False,
                decode=False,
                attention_fn=precision_preserving_dot_product_attention,
                rngs=rngs,
            )
            cross_attention_layers_temp.append(attention_layer)
        self.cross_attention_layers = nnx.List(cross_attention_layers_temp)

        # Shared physics constraint projection layer  handling
        self.physics_projection = nnx.Linear(
            in_features=embed_dim,
            out_features=len(physics_constraints),
            rngs=rngs,
        )

        # Conservation law enforcement layer  handling
        self.conservation_projection = nnx.Linear(
            in_features=embed_dim,
            out_features=embed_dim,
            rngs=rngs,
        )

        # Adaptive weighting parameters (if enabled)  handling
        if self.adaptive_weighting:
            self.adaptive_weights = nnx.Param(jnp.ones((num_physics_systems,)))

        # Cross-system coupling parameters (if enabled)  handling
        if self.cross_system_coupling:
            self.coupling_matrix = nnx.Param(jnp.eye(num_physics_systems))

    def __call__(
        self,
        x: jax.Array,
        *,
        physics_info: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply Physics-Cross-Attention mechanism.

        Args:
            x: Input tensor for single system: (batch, seq_len, embed_dim)
                     or multi-system: (batch, num_systems, seq_len, embed_dim)
            physics_info: Physics constraint information
            rngs: Optional call-time random number generators for attention dropout

        Returns:
            Output tensor with physics-aware cross-attention applied

        Raises:
            ValueError: If ``x`` is not 3D or 4D.
        """
        # Detect input format
        if x.ndim == 3:
            # Single system: (batch, seq_len, embed_dim)
            return self._apply_single_system_attention(x, physics_info, rngs=rngs)
        if x.ndim == 4:
            # Multi-system: (batch, num_systems, seq_len, embed_dim)
            return self._apply_multi_system_attention(x, physics_info, rngs=rngs)
        raise ValueError(f"Input must be 3D or 4D, got {x.ndim}D")

    def _apply_single_system_attention(
        self,
        x: jax.Array,
        physics_info: jax.Array | None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply attention for single physics system."""
        # Apply cross-attention
        attention_output = self.cross_attention_layers[0](x, rngs=rngs)

        # Apply physics constraints
        if physics_info is not None:
            # Project to physics constraint space
            physics_weights = self.physics_projection(attention_output)

            # Apply physics bias to attention scores
            physics_bias = self._apply_physics_bias(physics_weights, physics_info)
            attention_output = attention_output + physics_bias

        # Apply conservation enforcement
        return self.conservation_projection(attention_output)

    def _apply_multi_system_attention(
        self,
        x: jax.Array,
        physics_info: jax.Array | None,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply attention for multiple physics systems.

        Args:
            x: Input (batch, num_systems, seq_len, embed_dim)
            physics_info: Physics constraint information
            rngs: Optional call-time random number generators for attention dropout

        Returns:
            Output (batch, num_systems, seq_len, embed_dim)
        """
        _batch_size, num_systems, _seq_len, _embed_dim = x.shape

        # Process each system separately
        system_outputs = []
        for system_idx in range(num_systems):
            # Get data for this system: (batch, seq_len, embed_dim)
            system_input = x[:, system_idx, :, :]

            # Apply attention for this system
            attention_layer = self.cross_attention_layers[
                min(system_idx, len(self.cross_attention_layers) - 1)
            ]
            system_output = attention_layer(system_input, rngs=rngs)

            # Apply physics constraints for this system
            if physics_info is not None:
                # Extract physics info for this system
                if physics_info.ndim >= 3:
                    system_physics_info = physics_info[:, system_idx, :]
                else:
                    system_physics_info = physics_info

                physics_weights = self.physics_projection(system_output)
                physics_bias = self._apply_physics_bias(physics_weights, system_physics_info)
                system_output = system_output + physics_bias

            # Apply conservation enforcement
            system_output = self.conservation_projection(system_output)
            system_outputs.append(system_output)

        # Stack outputs: (batch, num_systems, seq_len, embed_dim)
        stacked_outputs = jnp.stack(system_outputs, axis=1)

        # Apply cross-system coupling if enabled
        if self.cross_system_coupling and num_systems > 1:
            # For multi-system, apply coupling but maintain the multi-system structure
            return self._apply_cross_system_coupling_multi(stacked_outputs, physics_info)

        return stacked_outputs

    def _apply_cross_system_coupling_multi(
        self,
        system_outputs: jax.Array,
        physics_info: jax.Array | None,  # noqa: ARG002 - coupling interface receives physics metadata
    ) -> jax.Array:
        """Apply cross-system coupling while maintaining multi-system output structure.

        Args:
            system_outputs: (batch, num_systems, seq_len, embed_dim)
            physics_info: Physics constraint information

        Returns:
            Coupled output (batch, num_systems, seq_len, embed_dim)
        """
        _batch_size, _num_systems, _seq_len, _embed_dim = system_outputs.shape

        # Apply system coupling weights if available
        if hasattr(self, "coupling_matrix"):
            # Apply coupling weights: (num_systems, num_systems) @ (batch, num_systems, seq_len, embed_dim)  # noqa: E501
            coupled_outputs = jnp.einsum("ij,bjkl->bikl", self.coupling_matrix[...], system_outputs)
        else:
            coupled_outputs = system_outputs

        return coupled_outputs

    def _apply_physics_bias(
        self,
        scores: jax.Array,
        physics_info: jax.Array,
    ) -> jax.Array:
        """Apply physics bias to attention scores based on physics information.

        Args:
            scores: Physics constraint scores from projection
            physics_info: Physics constraint values

        Returns:
            Physics bias to add to attention output
        """
        # Ensure physics_info matches the number of constraints
        if physics_info.shape[-1] != len(self.physics_constraints):
            # If physics_info has different shape, broadcast or truncate
            if physics_info.shape[-1] > len(self.physics_constraints):
                physics_info = physics_info[..., : len(self.physics_constraints)]
            else:
                # Pad with ones if physics_info is shorter
                pad_width = [(0, 0)] * (physics_info.ndim - 1) + [
                    (0, len(self.physics_constraints) - physics_info.shape[-1])
                ]
                physics_info = jnp.pad(physics_info, pad_width, constant_values=1.0)

        # Apply adaptive weighting based on physics constraint strengths
        if self.adaptive_weighting:
            # Use learned adaptive weights modulated by physics info
            constraint_weights = self.adaptive_weights[...] * physics_info
        else:
            # Use physics info directly with fixed weights
            constraint_weights = self.adaptive_weights[...] * physics_info

        # Compute physics-aware bias
        # scores shape: (batch, seq_len, num_constraints)
        # constraint_weights shape: (batch, num_constraints) or broadcastable

        # Add sequence dimension to constraint_weights for proper broadcasting
        # constraint_weights: (batch, num_constraints) -> (batch, 1, num_constraints)
        if constraint_weights.ndim == 2:
            constraint_weights = jnp.expand_dims(constraint_weights, axis=1)

        physics_weighted_scores = scores * constraint_weights

        # Apply conservation weight and reduce over constraints
        physics_bias = physics_weighted_scores * self.conservation_weight

        # Return bias with proper broadcasting: (batch, seq_len, embed_dim)
        return physics_bias.mean(axis=-1, keepdims=True)

    def forward_with_conservation(
        self,
        x: jax.Array,
        *,
        physics_info: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Forward pass returning the output and its conservation-law residual.

        The conservation loss is the squared flux divergence of the predicted
        field (see :meth:`_compute_conservation_loss`); it is always computed
        from the output, independent of ``physics_info``.

        Args:
            x: Input tensor.
            physics_info: Optional physics constraint information passed to the
                forward pass.

        Returns:
            Tuple of ``(output, conservation_loss)``.
        """
        output = self.__call__(x, physics_info=physics_info)
        conservation_loss = self._compute_conservation_loss(output)
        return output, conservation_loss

    def _compute_conservation_loss(self, output: jax.Array) -> jax.Array:
        """Compute the local conservation-law residual of the output field.

        Enforces the continuity / conservation law in flux form ``∇·F = 0``
        (Landau & Lifshitz, *Fluid Mechanics*, §1) by treating the embedding
        channels of the attention output as components of a conserved flux
        ``F`` and the sequence axis as the spatial grid. The loss penalises the
        squared discrete divergence ``mean((∇·F)²)`` computed with second-order
        central finite differences with periodic wrapping, scaled by
        ``conservation_weight``.

        A divergence-free (constant along the sequence) field yields ~0 loss; a
        field with non-zero divergence yields the corresponding positive value.

        Args:
            output: Attention output, ``(batch, seq_len, embed_dim)`` for a
                single system or ``(batch, num_systems, seq_len, embed_dim)``
                for the multi-system case (averaged over systems).

        Returns:
            Scalar mean-squared conservation residual scaled by the
            conservation weight.
        """
        # Reduce the multi-system case to (batch, seq_len, embed_dim).
        field = output.mean(axis=1) if output.ndim == 4 else output

        # Sequence axis (1) is the spatial grid; embedding channels are the
        # flux components. Unit spacing: the sequence index is the grid index.
        residual = conservation_residual_loss(field, spatial_axis=1, spacing=1.0)
        return residual * self.conservation_weight
