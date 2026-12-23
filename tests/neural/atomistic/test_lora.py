r"""Tests for the equivariant-safe LoRA adapter helper ``apply_lora`` over ``flax.nnx.LoRALinear``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from opifex.neural.atomistic.lora import apply_lora


def _base_linear(in_features: int = 4, out_features: int = 3) -> nnx.Linear:
    """A small deterministic ``nnx.Linear`` for adapter tests."""
    return nnx.Linear(in_features, out_features, rngs=nnx.Rngs(0))


class TestApplyLoRA:
    def test_rejects_nonpositive_rank(self) -> None:
        """Non-positive rank fails fast."""
        with pytest.raises(ValueError, match="LoRA rank must be a positive integer"):
            apply_lora(_base_linear(), rank=0, rngs=nnx.Rngs(1))

    def test_output_equals_base_at_init(self) -> None:
        """With zero-initialized ``lora_b`` the adapted layer reproduces the base linear."""
        base = _base_linear()
        adapter = apply_lora(base, rank=2, rngs=nnx.Rngs(1))
        assert isinstance(adapter, nnx.LoRALinear)
        x = jax.random.normal(jax.random.PRNGKey(1), (5, base.in_features))
        assert jnp.allclose(adapter(x), base(x), atol=1e-6)

    def test_lora_factors_use_flax_lora_param_type(self) -> None:
        """LoRA factors are tagged with ``nnx.LoRAParam`` for clean frozen-backbone filters."""
        adapter = apply_lora(_base_linear(), rank=2, rngs=nnx.Rngs(1))
        lora_state = nnx.state(adapter, nnx.LoRAParam)
        assert len(jax.tree.leaves(lora_state)) == 2
        assert jnp.all(adapter.lora.lora_b[...] == 0.0)
        assert jnp.any(adapter.lora.lora_a[...] != 0.0)

    def test_output_matches_low_rank_formula(self) -> None:
        """After setting ``lora_b``, output matches ``base(x) + (x @ A) @ B``."""
        base = _base_linear(in_features=4, out_features=3)
        rank = 2
        adapter = apply_lora(base, rank=rank, rngs=nnx.Rngs(1))
        new_b = jnp.arange(rank * base.out_features, dtype=jnp.float32).reshape(
            rank, base.out_features
        )
        adapter.lora.lora_b.set_value(new_b)
        x = jax.random.normal(jax.random.PRNGKey(2), (6, base.in_features))
        expected = base(x) + (x @ adapter.lora.lora_a[...]) @ new_b
        assert jnp.allclose(adapter(x), expected, atol=1e-5)

    def test_per_output_channel_independence(self) -> None:
        """A correction on output channel ``j`` only affects channel ``j``."""
        base = _base_linear(in_features=4, out_features=3)
        adapter = apply_lora(base, rank=2, rngs=nnx.Rngs(1))
        b = jnp.zeros_like(adapter.lora.lora_b[...]).at[:, 0].set(1.0)
        adapter.lora.lora_b.set_value(b)
        x = jax.random.normal(jax.random.PRNGKey(3), (5, base.in_features))
        delta = adapter(x) - base(x)
        assert jnp.any(jnp.abs(delta[:, 0]) > 0)
        assert jnp.allclose(delta[:, 1:], 0.0, atol=1e-6)

    def test_jit_grad_vmap_smoke(self) -> None:
        """The adapted layer is ``jit`` / ``grad`` / ``vmap`` clean."""
        base = _base_linear(in_features=4, out_features=3)
        adapter = apply_lora(base, rank=2, rngs=nnx.Rngs(1))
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
