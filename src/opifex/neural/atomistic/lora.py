r"""Low-rank (LoRA) adapter for ``nnx.Linear`` layers in atomistic models.

Wraps an existing :class:`flax.nnx.Linear` by reference (without copying its weights)
and pairs it with :class:`flax.nnx.LoRA` (tagging adapter factors with
:class:`flax.nnx.LoRAParam`) scaled by :math:`\alpha / r` per Hu et al. (2021, §4.1):

.. math::

    y = \text{base}(x) + \frac{\alpha}{r} (x A) B.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from opifex.neural.atomistic.foundation import FineTuneConfig


_DEFAULT_CONFIG = FineTuneConfig()


class ScaledLoRA(nnx.Module):
    r"""Scaled LoRA wrapper sharing a base ``nnx.Linear`` layer by reference.

    Computes ``base_module(x) + (alpha / rank) * lora(x)`` using Flax's
    :class:`flax.nnx.LoRA` (whose factors are tagged with :class:`flax.nnx.LoRAParam`)
    without copying ``base_module.kernel`` or materializing a dense effective kernel.

    Attributes:
        base_module: Shared pre-trained ``nnx.Linear`` layer.
        lora: Inner :class:`flax.nnx.LoRA` module holding ``lora_a`` and ``lora_b``.
        rank: Positive low-rank bottleneck width :math:`r`.
        alpha: LoRA scaling numerator :math:`\alpha`.
    """

    def __init__(
        self,
        base: nnx.Linear,
        *,
        rank: int = _DEFAULT_CONFIG.lora_rank,
        alpha: float = _DEFAULT_CONFIG.lora_alpha,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize a scaled LoRA adapter around ``base``.

        Args:
            base: Pre-trained ``nnx.Linear`` shared by reference.
            rank: Positive low-rank bottleneck width.
            alpha: Scaling numerator so the low-rank branch is scaled by ``alpha / rank``.
            rngs: Random number generators for initializing ``lora_a``.

        Raises:
            ValueError: If ``rank <= 0`` or ``alpha <= 0``.
        """
        if rank <= 0:
            raise ValueError(f"LoRA rank must be a positive integer, got {rank}.")
        if alpha <= 0.0:
            raise ValueError(f"LoRA alpha must be positive, got {alpha}.")
        self.base_module = base
        self.rank = rank
        self.alpha = float(alpha)
        self.lora = nnx.LoRA(
            in_features=base.in_features,
            lora_rank=rank,
            out_features=base.out_features,
            base_module=None,
            dtype=base.dtype,
            param_dtype=base.param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Evaluate ``base_module(x) + (alpha / rank) * (x @ lora_a @ lora_b)``."""
        base_out = self.base_module(x)
        delta = self.lora(x)
        scale = jnp.asarray(self.alpha / self.rank, dtype=delta.dtype)
        return base_out + scale * delta


def apply_lora(
    base: nnx.Linear,
    *,
    rank: int | None = None,
    alpha: float | None = None,
    config: FineTuneConfig | None = None,
    rngs: nnx.Rngs,
) -> ScaledLoRA:
    r"""Wrap an existing ``nnx.Linear`` in a scaled :class:`ScaledLoRA` adapter.

    Shares ``base`` directly (no kernel copy) and applies the canonical
    :math:`\alpha / r` scaling of Hu et al. (2021, §4.1). When ``config`` is
    provided, ``config.lora_rank`` and ``config.lora_alpha`` supply defaults for
    ``rank`` and ``alpha`` unless explicitly overridden.

    Args:
        base: Pre-trained ``nnx.Linear`` layer wrapped by reference.
        rank: Optional override for the low-rank bottleneck width (defaults to
            ``config.lora_rank`` or :class:`FineTuneConfig` default).
        alpha: Optional override for the LoRA scaling numerator (defaults to
            ``config.lora_alpha`` or :class:`FineTuneConfig` default).
        config: Optional :class:`~opifex.neural.atomistic.foundation.FineTuneConfig`
            supplying ``lora_rank`` and ``lora_alpha``.
        rngs: Random number generators for initializing ``lora_a``.

    Returns:
        A :class:`ScaledLoRA` sharing ``base`` and holding :class:`flax.nnx.LoRAParam`
        adapter factors.
    """
    resolved = _DEFAULT_CONFIG if config is None else config
    eff_rank = resolved.lora_rank if rank is None else rank
    eff_alpha = resolved.lora_alpha if alpha is None else alpha
    return ScaledLoRA(base, rank=eff_rank, alpha=eff_alpha, rngs=rngs)


__all__ = ["ScaledLoRA", "apply_lora"]
