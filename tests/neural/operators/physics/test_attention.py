"""Test Physics-Aware Attention Mechanisms.

Test suite for physics-informed attention components that incorporate
physical constraints and conservation laws.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from opifex.neural.operators.common.spectral_normalization import SpectralMultiHeadAttention
from opifex.neural.operators.physics.attention import (
    PhysicsAwareAttention,
    PhysicsCrossAttention,
)
from opifex.neural.operators.specialized.gino import GeometryAttention
from opifex.neural.operators.specialized.transolver import PhysicsAttention
from opifex.neural.quantum.neural_xc import NeuralXCFunctional
from opifex.neural.quantum.vmc.wavefunctions.psiformer import PsiFormer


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

    def test_migrated_attention_paths_preserve_explicit_highest_precision_in_hlo(self) -> None:
        """All migrated attention call paths honor precision=HIGHEST in float32 HLO."""
        # Positive control: plain jnp.matmul with HIGHEST must emit dot_general with HIGHEST
        # so an MLIR syntax change cannot make this check vacuous.
        ctrl_a = jnp.ones((4, 8), dtype=jnp.float32)
        ctrl_b = jnp.ones((8, 4), dtype=jnp.float32)
        ctrl_hlo = (
            jax.jit(lambda a, b: jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST))
            .lower(ctrl_a, ctrl_b)
            .as_text()
        )
        ctrl_dots = re.findall(r"stablehlo\.dot_general[^\n]*", ctrl_hlo)
        assert len(ctrl_dots) >= 1
        assert all("HIGHEST" in line for line in ctrl_dots)

        rngs = nnx.Rngs(0)
        q = jnp.ones((2, 6, 4, 8), dtype=jnp.float32)
        k = jnp.ones((2, 6, 4, 8), dtype=jnp.float32)
        v = jnp.ones((2, 6, 4, 8), dtype=jnp.float32)

        aware = PhysicsAwareAttention(embed_dim=32, num_heads=4, rngs=rngs)
        cross = PhysicsCrossAttention(
            embed_dim=32,
            num_heads=4,
            physics_constraints=["mass_conservation"],
            num_physics_systems=1,
            rngs=rngs,
        )
        geom = GeometryAttention(feature_dim=32, geometry_dim=3, num_heads=4, rngs=rngs)
        psi = PsiFormer(
            nspins=(2, 2),
            atoms=jnp.zeros((1, 3), dtype=jnp.float32),
            charges=jnp.ones((1,), dtype=jnp.float32),
            num_layers=1,
            num_heads=4,
            head_dim=8,
            mlp_hidden=(16,),
            determinants=1,
            rngs=rngs,
        )
        nxc = NeuralXCFunctional(
            hidden_sizes=(32, 32),
            use_attention=True,
            num_attention_heads=4,
            use_advanced_features=False,
            rngs=rngs,
        )

        migrated_fns = {
            "PhysicsAwareAttention": aware.attention.attention_fn,
            "PhysicsCrossAttention": cross.cross_attention_layers[0].attention_fn,
            "GeometryAttention": geom.feature_attention.attention_fn,
            "PsiFormer": psi.layers[0].attention.attention_fn,
            "NeuralXCFunctional": nxc.attention.attention_fn,
        }
        for name, fn in migrated_fns.items():
            hlo = (
                jax.jit(
                    lambda qq, kk, vv, att=fn: att(
                        qq, kk, vv, deterministic=True, precision=jax.lax.Precision.HIGHEST
                    )
                )
                .lower(q, k, v)
                .as_text()
            )
            dots = re.findall(r"stablehlo\.dot_general[^\n]*", hlo)
            assert len(dots) >= 2, f"{name} lowered fewer than 2 dot_general ops"
            assert all("HIGHEST" in line for line in dots), (
                f"{name} dropped precision=HIGHEST in float32 HLO: {dots}"
            )
            assert fn is flash_dot_product_attention, f"{name} must use flash_dot_product_attention"

    def test_quantum_and_operator_attention_float64_accuracy_and_transforms(self) -> None:
        """Migrated quantum and operator attention paths keep float64 accuracy and compose under transforms."""

        def _ref_attention_f64(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
            scale = jnp.sqrt(jnp.asarray(q.shape[-1], dtype=jnp.float64))
            logits = jnp.einsum("...qhd,...khd->...hqk", q, k) / scale
            weights = jax.nn.softmax(logits, axis=-1)
            return jnp.einsum("...hqk,...khd->...qhd", weights, v)

        with jax.enable_x64(True):
            rng = np.random.default_rng(165)
            # Check Psiformer (1, 4, 4, 8), NeuralXC (2, 16, 4, 8), and Transolver (2, 16, 4, 8) shapes.
            for label, shape in (
                ("psiformer", (1, 4, 4, 8)),
                ("neural_xc", (2, 16, 4, 8)),
                ("transolver", (2, 16, 4, 8)),
            ):
                q64 = jnp.asarray(rng.normal(scale=0.3, size=shape), dtype=jnp.float64)
                k64 = jnp.asarray(rng.normal(scale=0.3, size=shape), dtype=jnp.float64)
                v64 = jnp.asarray(rng.normal(scale=0.3, size=shape), dtype=jnp.float64)
                ref = np.asarray(_ref_attention_f64(q64, k64, v64), dtype=np.float64)
                cond = float(mixed_condition_number(_ref_attention_f64, q64, k64, v64))
                got = flash_dot_product_attention(q64, k64, v64, deterministic=True)
                assert got.dtype == jnp.float64
                assert_forward_error(
                    got, ref, condition=cond, what=f"flash_dot_product_attention {label} float64"
                )

            # Verify migrated modules end-to-end under jit, vmap, grad, nnx.jit, and nnx.grad.
            rngs = nnx.Rngs(11)
            sn_attn = SpectralMultiHeadAttention(
                num_heads=4, in_features=16, qkv_features=16, out_features=16, rngs=rngs
            )
            transolver_attn = PhysicsAttention(
                dim=16, num_heads=4, dim_head=4, slice_num=8, rngs=rngs
            )
            x_seq = jnp.asarray(rng.normal(scale=0.2, size=(2, 8, 16)), dtype=jnp.float32)

            @nnx.jit
            def _eval_sn(m: SpectralMultiHeadAttention, inp: jax.Array) -> jax.Array:
                return m(inp)

            @nnx.jit
            def _eval_tr(m: PhysicsAttention, inp: jax.Array) -> jax.Array:
                return m(inp)

            sn_out = _eval_sn(sn_attn, x_seq)
            tr_out = _eval_tr(transolver_attn, x_seq)
            assert sn_out.shape == x_seq.shape and bool(jnp.all(jnp.isfinite(sn_out)))
            assert tr_out.shape == x_seq.shape and bool(jnp.all(jnp.isfinite(tr_out)))

            sn_g = nnx.grad(lambda m, inp: jnp.sum(m(inp)))(sn_attn, x_seq)
            tr_g = nnx.grad(lambda m, inp: jnp.sum(m(inp)))(transolver_attn, x_seq)
            assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(sn_g))
            assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(tr_g))

            vmapped_tr = jax.vmap(lambda single: transolver_attn(single[None, ...])[0])(x_seq)
            assert vmapped_tr.shape == x_seq.shape and bool(jnp.all(jnp.isfinite(vmapped_tr)))
