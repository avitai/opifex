r"""Tests for scaled LoRA adapters in ``opifex.neural.atomistic.lora``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from opifex.neural.atomistic.foundation import FineTuneConfig, freeze_backbone
from opifex.neural.atomistic.lora import apply_lora, ScaledLoRA


def _base_linear(in_features: int = 4, out_features: int = 3) -> nnx.Linear:
    """A small deterministic ``nnx.Linear`` for adapter tests."""
    return nnx.Linear(in_features, out_features, rngs=nnx.Rngs(0))


class TestApplyLoRA:
    def test_rejects_nonpositive_rank_or_alpha(self) -> None:
        """Non-positive rank or alpha fails fast."""
        with pytest.raises(ValueError, match="LoRA rank must be a positive integer"):
            apply_lora(_base_linear(), config=FineTuneConfig(lora_rank=0), rngs=nnx.Rngs(1))
        with pytest.raises(ValueError, match="LoRA alpha must be positive"):
            apply_lora(
                _base_linear(), config=FineTuneConfig(lora_rank=2, lora_alpha=0.0), rngs=nnx.Rngs(1)
            )
        with pytest.raises(ValueError, match="LoRA rank must be a positive integer"):
            ScaledLoRA(_base_linear(), rank=0, rngs=nnx.Rngs(1))

    def test_output_equals_base_at_init_and_shares_base_module(self) -> None:
        """With zero ``lora_b`` the adapter reproduces ``base`` and shares it without copying."""
        base = _base_linear()
        adapter = apply_lora(
            base, config=FineTuneConfig(lora_rank=2, lora_alpha=4.0), rngs=nnx.Rngs(1)
        )
        assert isinstance(adapter, ScaledLoRA)
        assert adapter.base_module is base
        x = jax.random.normal(jax.random.PRNGKey(1), (5, base.in_features))
        assert jnp.allclose(adapter(x), base(x), atol=1e-6)

    def test_lora_factors_use_flax_lora_param_type_and_finetune_config(self) -> None:
        """LoRA factors use ``nnx.LoRAParam``, honor ``FineTuneConfig``, and freeze base."""
        cfg = FineTuneConfig(lora_rank=2, lora_alpha=4.0)
        base = _base_linear()
        adapter = apply_lora(base, config=cfg, rngs=nnx.Rngs(1))
        assert adapter.rank == 2
        assert adapter.alpha == 4.0
        lora_state = nnx.state(adapter, nnx.LoRAParam)
        assert len(jax.tree.leaves(lora_state)) == 2
        assert jnp.all(adapter.lora.lora_b[...] == 0.0)
        assert jnp.any(adapter.lora.lora_a[...] != 0.0)
        _, trainable, frozen = freeze_backbone(adapter, config=cfg)
        assert len(jax.tree.leaves(trainable)) == 2
        assert len(jax.tree.leaves(frozen)) == 2

    def test_output_matches_scaled_low_rank_formula(self) -> None:
        """After setting ``lora_b``, output matches ``x @ (W + (alpha / r) A @ B) + b``."""
        base = _base_linear(in_features=4, out_features=3)
        rank = 2
        alpha = 4.0
        adapter = apply_lora(
            base, config=FineTuneConfig(lora_rank=rank, lora_alpha=alpha), rngs=nnx.Rngs(1)
        )
        new_b = jnp.arange(rank * base.out_features, dtype=jnp.float32).reshape(
            rank, base.out_features
        )
        adapter.lora.lora_b.set_value(new_b)
        x = jax.random.normal(jax.random.PRNGKey(2), (6, base.in_features))
        w_eff = base.kernel[...] + (alpha / rank) * (adapter.lora.lora_a[...] @ new_b)
        expected = x @ w_eff + (base.bias[...] if base.bias is not None else 0.0)
        assert jnp.allclose(adapter(x), expected, atol=1e-5)

    def test_per_output_channel_independence(self) -> None:
        """A correction on output channel ``j`` only affects channel ``j``."""
        base = _base_linear(in_features=4, out_features=3)
        adapter = apply_lora(
            base, config=FineTuneConfig(lora_rank=2, lora_alpha=2.0), rngs=nnx.Rngs(1)
        )
        b = jnp.zeros_like(adapter.lora.lora_b[...]).at[:, 0].set(1.0)
        adapter.lora.lora_b.set_value(b)
        x = jax.random.normal(jax.random.PRNGKey(3), (5, base.in_features))
        delta = adapter(x) - base(x)
        assert jnp.any(jnp.abs(delta[:, 0]) > 0)
        assert jnp.allclose(delta[:, 1:], 0.0, atol=1e-6)

    def test_jit_grad_vmap_smoke(self) -> None:
        """The adapted layer is ``jit`` / ``grad`` / ``vmap`` clean."""
        base = _base_linear(in_features=4, out_features=3)
        adapter = apply_lora(
            base, config=FineTuneConfig(lora_rank=2, lora_alpha=4.0), rngs=nnx.Rngs(1)
        )
        adapter.lora.lora_b.set_value(0.1 * jnp.ones_like(adapter.lora.lora_b[...]))
        graphdef, state = nnx.split(adapter)

        def forward(st: nnx.State, x: jax.Array) -> jax.Array:
            model = nnx.merge(graphdef, st)
            return jnp.sum(model(x))

        x = jax.random.normal(jax.random.PRNGKey(4), (5, base.in_features))
        assert jnp.isfinite(jax.jit(forward)(state, x))
        grads = jax.grad(forward)(state, x)
        lora_grads = nnx.state(nnx.merge(graphdef, grads), nnx.LoRAParam)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(lora_grads))
        batched = jax.vmap(lambda row: forward(state, row[None, :]))(x)
        assert batched.shape == (5,)
        assert jnp.all(jnp.isfinite(batched))
