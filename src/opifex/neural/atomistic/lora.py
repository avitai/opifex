r"""Low-rank (LoRA) adapter helper for ``nnx.Linear`` layers in atomistic models.

Delegates directly to Flax's :class:`flax.nnx.LoRALinear` (which tags adapter
factors with :class:`flax.nnx.LoRAParam` and applies ``x @ W + (x @ A) @ B``
without materializing a dense ``in_features x out_features`` product).
"""

from __future__ import annotations

from flax import nnx


_DEFAULT_RANK = 4


def apply_lora(
    base: nnx.Linear,
    *,
    rank: int = _DEFAULT_RANK,
    rngs: nnx.Rngs,
) -> nnx.LoRALinear:
    """Wrap an existing ``nnx.Linear`` in a :class:`flax.nnx.LoRALinear` adapter.

    Copies ``base.kernel`` (and ``base.bias`` when present) into a new
    :class:`flax.nnx.LoRALinear` initialized with zero ``lora_b`` so the adapted
    layer matches ``base`` identically at initialization.

    Args:
        base: Pre-trained ``nnx.Linear`` layer whose weights are copied.
        rank: Positive low-rank bottleneck width.
        rngs: Random number generators for initializing the ``lora_a`` factor.

    Returns:
        An :class:`flax.nnx.LoRALinear` holding ``base``'s weights plus LoRA
        factors tagged with :class:`flax.nnx.LoRAParam`.

    Raises:
        ValueError: If ``rank`` is not a positive integer.
    """
    if rank <= 0:
        raise ValueError(f"LoRA rank must be a positive integer, got {rank}.")
    adapted = nnx.LoRALinear(
        in_features=base.in_features,
        out_features=base.out_features,
        lora_rank=rank,
        use_bias=base.bias is not None,
        dtype=base.dtype,
        param_dtype=base.param_dtype,
        lora_dtype=base.dtype,
        lora_param_dtype=base.param_dtype,
        rngs=rngs,
    )
    adapted.kernel.set_value(base.kernel[...])
    if base.bias is not None and adapted.bias is not None:
        adapted.bias.set_value(base.bias[...])
    return adapted


__all__ = ["apply_lora"]
