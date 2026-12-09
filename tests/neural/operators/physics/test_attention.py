"""Test Physics-Aware Attention Mechanisms.

Test suite for physics-informed attention components that incorporate
physical constraints and conservation laws.
"""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from opifex.neural.operators.physics.attention import (
    PhysicsAwareAttention,
    PhysicsCrossAttention,
    precision_preserving_dot_product_attention,
)
from opifex.neural.operators.specialized.gino import GeometryAttention


class TestPhysicsAwareAttention:
    """Test physics-aware attention mechanism."""

    def setup_method(self):
        """Setup for each test method with GPU/CPU backend detection."""
        self.backend = jax.default_backend()
        print(f"Running PhysicsAwareAttention tests on {self.backend}")

    @pytest.fixture
    def rng_key(self):
        """Provide a JAX random key for testing."""
        return jax.random.PRNGKey(42)

    @pytest.fixture
    def rngs(self, rng_key):
        """Provide FLAX NNX rngs for operator initialization."""
        return nnx.Rngs(rng_key)

    def test_physics_attention_initialization(self, rngs):
        """Test physics attention initialization."""
        embed_dim = 128
        num_heads = 8
        physics_constraints = ["mass_conservation", "energy_conservation"]

        attention = PhysicsAwareAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            physics_constraints=physics_constraints,
            rngs=rngs,
        )

        assert attention.embed_dim == embed_dim
        assert attention.num_heads == num_heads
        assert attention.head_dim == embed_dim // num_heads
        assert attention.physics_constraints == physics_constraints
        assert isinstance(attention.attention, nnx.MultiHeadAttention)
        assert isinstance(attention.physics_projection, nnx.Linear)
        assert attention.constraint_weights is not None

    def test_physics_attention_forward(self, rngs):
        """Test physics attention forward pass."""
        batch_size = 4
        seq_len = 32
        embed_dim = 128
        num_heads = 8
        num_constraints = 3

        attention = PhysicsAwareAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            physics_constraints=["constraint1", "constraint2", "constraint3"],
            rngs=rngs,
        )

        x = jnp.ones((batch_size, seq_len, embed_dim))
        physics_info = jnp.ones((batch_size, num_constraints))

        output = attention(x, physics_info=physics_info)

        assert output.shape == (batch_size, seq_len, embed_dim)
        assert jnp.all(jnp.isfinite(output))

    def test_physics_attention_without_constraints(self, rngs):
        """Test physics attention without physics constraints."""
        batch_size = 2
        seq_len = 16
        embed_dim = 64

        attention = PhysicsAwareAttention(
            embed_dim=embed_dim,
            num_heads=4,
            rngs=rngs,
        )

        x = jnp.ones((batch_size, seq_len, embed_dim))
        attention.eval()
        output = attention(x)

        assert output.shape == (batch_size, seq_len, embed_dim)
        assert jnp.all(jnp.isfinite(output))
        # Should not allocate physics projection when no constraints are specified
        assert attention.physics_projection is None
        assert attention.constraint_weights is None

    def test_physics_attention_differentiability(self, rngs):
        """Test physics attention differentiability across active projections."""
        attention = PhysicsAwareAttention(
            embed_dim=64,
            num_heads=4,
            physics_constraints=["test_constraint"],
            rngs=rngs,
        )

        def loss_fn(model, x, physics_info):
            return jnp.sum(model(x, physics_info=physics_info) ** 2)

        x = jax.random.normal(jax.random.key(7), (2, 8, 64))
        physics_info = jnp.ones((2, 1))

        grads = nnx.grad(loss_fn)(attention, x, physics_info)
        assert float(jnp.linalg.norm(grads.attention.query.kernel[...])) > 1e-8
        assert float(jnp.linalg.norm(grads.attention.key.kernel[...])) > 1e-8
        assert float(jnp.linalg.norm(grads.attention.value.kernel[...])) > 1e-8
        assert float(jnp.linalg.norm(grads.attention.out.kernel[...])) > 1e-8
        assert grads.physics_projection is not None
        assert float(jnp.linalg.norm(grads.physics_projection.kernel[...])) > 1e-8

    def test_physics_attention_different_head_counts(self, rngs):
        """Test physics attention with different numbers of heads."""
        embed_dim = 96  # Divisible by various head counts
        batch_size = 2
        seq_len = 8

        for num_heads in [1, 2, 3, 4, 6, 8]:
            attention = PhysicsAwareAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                physics_constraints=["test"],
                rngs=rngs,
            )

            x = jnp.ones((batch_size, seq_len, embed_dim))
            physics_info = jnp.ones((batch_size, 1))

            output = attention(x, physics_info=physics_info)
            assert output.shape == (batch_size, seq_len, embed_dim)
            assert jnp.all(jnp.isfinite(output))

    def test_float64_softmax_precision_when_dropout_is_zero(self) -> None:
        """PhysicsAwareAttention, PhysicsCrossAttention, and GeometryAttention keep float64 softmax."""

        def manual_mha_64(mha: nnx.MultiHeadAttention, tokens: jax.Array) -> jax.Array:
            q = mha.query(tokens)
            k = mha.key(tokens)
            v = mha.value(tokens)
            scale = jnp.sqrt(jnp.asarray(q.shape[-1], dtype=jnp.float64))
            weights = jax.nn.softmax(
                jnp.einsum("...qhd,...khd->...hqk", q, k) / scale,
                axis=-1,
            )
            return mha.out(jnp.einsum("...hqk,...khd->...qhd", weights, v))

        with jax.enable_x64(True):
            # Scaled tokens keep ||ref|| <= 0.2 so 30 * u_64 * ||ref|| <= 3.0 * eps_64 < 16 * eps_64.
            tokens = 0.2 * jax.random.normal(jax.random.key(0), (2, 7, 16), dtype=jnp.float64)
            geom = 0.2 * jax.random.normal(jax.random.key(1), (2, 7, 8), dtype=jnp.float64)
            coords = 0.2 * jax.random.normal(jax.random.key(2), (2, 7, 3), dtype=jnp.float64)

            pa = PhysicsAwareAttention(
                embed_dim=16, num_heads=4, dropout_rate=0.0, rngs=nnx.Rngs(3)
            )
            pa_64 = nnx.merge(
                nnx.graphdef(pa),
                jax.tree.map(
                    lambda a: a.astype(jnp.float64) if jnp.issubdtype(a.dtype, jnp.floating) else a,
                    nnx.state(pa),
                ),
            )
            out_pa = pa_64(tokens)
            assert out_pa.dtype == jnp.float64
            assert_forward_error(
                out_pa,
                manual_mha_64(pa_64.attention, tokens),
                condition=1.0,
                what="PhysicsAwareAttention float64 softmax",
            )

            pca = PhysicsCrossAttention(
                embed_dim=16,
                num_heads=4,
                physics_constraints=["mass"],
                num_physics_systems=1,
                dropout_rate=0.0,
                rngs=nnx.Rngs(4),
            )
            pca_64 = nnx.merge(
                nnx.graphdef(pca),
                jax.tree.map(
                    lambda a: a.astype(jnp.float64) if jnp.issubdtype(a.dtype, jnp.floating) else a,
                    nnx.state(pca),
                ),
            )
            out_pca_mha = pca_64.cross_attention_layers[0](tokens)
            assert out_pca_mha.dtype == jnp.float64
            assert_forward_error(
                out_pca_mha,
                manual_mha_64(pca_64.cross_attention_layers[0], tokens),
                condition=1.0,
                what="PhysicsCrossAttention float64 softmax",
            )

            ga = GeometryAttention(
                feature_dim=16,
                geometry_dim=8,
                num_heads=4,
                use_distance_attention=False,
                rngs=nnx.Rngs(5),
            )
            ga_64 = nnx.merge(
                nnx.graphdef(ga),
                jax.tree.map(
                    lambda a: a.astype(jnp.float64) if jnp.issubdtype(a.dtype, jnp.floating) else a,
                    nnx.state(ga),
                ),
            )
            out_ga_mha = ga_64.feature_attention(
                inputs_q=tokens, inputs_k=tokens, inputs_v=tokens, decode=False
            )
            assert out_ga_mha.dtype == jnp.float64
            assert_forward_error(
                out_ga_mha,
                manual_mha_64(ga_64.feature_attention, tokens),
                condition=1.0,
                what="GeometryAttention float64 softmax",
            )
            out_ga = ga_64(tokens, geom, coords)
            assert out_ga.dtype == jnp.float64

    def test_fresh_construction_with_dropout_works_before_mode_switch(self) -> None:
        """Fresh PhysicsAwareAttention and PhysicsCrossAttention default to train mode like Dropout."""
        x = jax.random.normal(jax.random.key(10), (2, 6, 16))
        pa_fresh = PhysicsAwareAttention(
            embed_dim=16,
            num_heads=4,
            dropout_rate=0.25,
            rngs=nnx.Rngs(params=jax.random.key(1), dropout=jax.random.key(2)),
        )
        # Fresh call works without .train()/.eval(), with and without call-time rngs, under jit/grad.
        out_default_rng = pa_fresh(x)
        assert out_default_rng.shape == x.shape
        out_fresh_k = pa_fresh(x, rngs=nnx.Rngs(dropout=jax.random.key(99)))
        pa_det_view = nnx.view(pa_fresh, deterministic=True)
        out_view = pa_det_view(x)

        gdef, st = nnx.split(pa_fresh)
        pa_merged = nnx.merge(gdef, st)
        assert jnp.array_equal(
            pa_merged(x, rngs=nnx.Rngs(dropout=jax.random.key(99))),
            out_fresh_k,
        )
        loss_val, grads = nnx.jit(
            nnx.value_and_grad(
                lambda m, z: jnp.mean(m(z, rngs=nnx.Rngs(dropout=jax.random.key(77))) ** 2)
            )
        )(pa_fresh, x)
        assert jnp.isfinite(loss_val)
        assert float(jnp.linalg.norm(grads.attention.query.kernel[...])) > 0.0

        pa_fresh.train()
        assert jnp.array_equal(
            pa_fresh(x, rngs=nnx.Rngs(dropout=jax.random.key(99))),
            out_fresh_k,
        )
        pa_fresh.eval()
        assert jnp.array_equal(pa_fresh(x), out_view)

        pca_fresh = PhysicsCrossAttention(
            embed_dim=16,
            num_heads=4,
            physics_constraints=["mass"],
            num_physics_systems=2,
            dropout_rate=0.25,
            rngs=nnx.Rngs(params=jax.random.key(3), dropout=jax.random.key(4)),
        )
        out_pca_3d = pca_fresh(x, rngs=nnx.Rngs(dropout=jax.random.key(55)))
        x_4d = jnp.stack([x, x * 0.5], axis=1)
        out_pca_4d = pca_fresh(x_4d, rngs=nnx.Rngs(dropout=jax.random.key(56)))
        pca_view = nnx.view(pca_fresh, deterministic=True)(x)
        pca_fresh.train()
        assert jnp.array_equal(
            pca_fresh(x, rngs=nnx.Rngs(dropout=jax.random.key(55))),
            out_pca_3d,
        )
        assert out_pca_4d.shape == x_4d.shape
        pca_fresh.eval()
        assert jnp.array_equal(pca_fresh(x), pca_view)

    def test_grouped_query_attention_float64_and_invalid_head_refusals(self) -> None:
        """precision_preserving_dot_product_attention supports GQA in float64 and refuses invalid heads."""
        with jax.enable_x64(True):
            q = 0.2 * jax.random.normal(jax.random.key(20), (2, 5, 4, 8), dtype=jnp.float64)
            k = 0.2 * jax.random.normal(jax.random.key(21), (2, 7, 2, 8), dtype=jnp.float64)
            v = 0.2 * jax.random.normal(jax.random.key(22), (2, 7, 2, 8), dtype=jnp.float64)
            got = precision_preserving_dot_product_attention(q, k, v, deterministic=True)
            assert got.dtype == jnp.float64
            assert got.shape == (2, 5, 4, 8)

            k_rep = jnp.repeat(k, repeats=2, axis=-2)
            v_rep = jnp.repeat(v, repeats=2, axis=-2)
            scale = jnp.sqrt(jnp.asarray(8.0, dtype=jnp.float64))
            w_ref = jax.nn.softmax(jnp.einsum("...qhd,...khd->...hqk", q, k_rep) / scale, axis=-1)
            ref = jnp.einsum("...hqk,...khd->...qhd", w_ref, v_rep)
            assert_forward_error(got, ref, condition=1.0, what="GQA float64 dot-product attention")

            v_bad_heads = jnp.ones((2, 7, 3, 8), dtype=jnp.float64)
            with pytest.raises(ValueError, match="Value heads"):
                precision_preserving_dot_product_attention(q, k, v_bad_heads, deterministic=True)

            v_bad_len = jnp.ones((2, 6, 2, 8), dtype=jnp.float64)
            with pytest.raises(ValueError, match="lengths must match"):
                precision_preserving_dot_product_attention(q, k, v_bad_len, deterministic=True)
