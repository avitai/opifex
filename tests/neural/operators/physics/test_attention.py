"""Test Physics-Aware Attention Mechanisms.

Test suite for physics-informed attention components that incorporate
physical constraints and conservation laws.
"""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.nnx_conformance import (
    Case,
    check_eval_deterministic,
    check_gradient_matches_finite_differences,
    check_jit_matches_eager,
    check_rows_independent,
    check_train_dropout_varies,
    check_view_matches_modes,
)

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

    @pytest.mark.parametrize(
        "module_name",
        [
            "PhysicsAwareAttention",
            "PhysicsCrossAttention",
            "GeometryAttention",
            "SpectralMultiHeadAttention",
            "PhysicsAttention",
            "NeuralXCFunctional",
            "PsiFormer",
        ],
    )
    def test_migrated_attention_modules_pass_nnx_conformance(self, module_name: str) -> None:
        """All seven migrated attention modules pass jit, vmap-rowwise, and float64 FD grad checks."""

        def _physics_attention_case(dtype: jnp.dtype) -> Case:
            return Case(
                build=lambda rngs: PhysicsAttention(
                    dim=16,
                    num_heads=4,
                    dim_head=4,
                    slice_num=6,
                    dropout_rate=0.0,
                    compute_dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                ),
                inputs=lambda k: (jax.random.normal(k, (2, 8, 16), dtype=dtype),),
            )

        cases: dict[str, Case] = {
            "PhysicsAwareAttention": Case(
                build=lambda rngs: PhysicsAwareAttention(
                    embed_dim=16, num_heads=4, physics_constraints=["mass"], rngs=rngs
                ),
                inputs=lambda k: (jax.random.normal(k, (2, 6, 16)), jnp.ones((2, 1))),
                call=lambda m, x, p: m(x, physics_info=p),
            ),
            "PhysicsCrossAttention": Case(
                build=lambda rngs: PhysicsCrossAttention(
                    embed_dim=16,
                    num_heads=4,
                    physics_constraints=["mass"],
                    num_physics_systems=2,
                    rngs=rngs,
                ),
                inputs=lambda k: (jax.random.normal(k, (2, 2, 6, 16)), jnp.ones((2, 1))),
                call=lambda m, x, p: m(x, physics_info=p),
            ),
            "GeometryAttention": Case(
                build=lambda rngs: GeometryAttention(
                    feature_dim=16,
                    geometry_dim=8,
                    num_heads=4,
                    use_distance_attention=True,
                    rngs=rngs,
                ),
                inputs=lambda k: (
                    jax.random.normal(jax.random.fold_in(k, 0), (2, 5, 16)),
                    jax.random.normal(jax.random.fold_in(k, 1), (2, 5, 8)),
                    jax.random.normal(jax.random.fold_in(k, 2), (2, 5, 3)),
                ),
            ),
            "SpectralMultiHeadAttention": Case(
                build=lambda rngs: SpectralMultiHeadAttention(
                    num_heads=4,
                    in_features=16,
                    qkv_features=16,
                    out_features=16,
                    rngs=rngs,
                ),
                inputs=lambda k: (jax.random.normal(k, (2, 6, 16)),),
            ),
            "PhysicsAttention": _physics_attention_case(jnp.dtype(jnp.float32)),
            "NeuralXCFunctional": Case(
                build=lambda rngs: NeuralXCFunctional(
                    hidden_sizes=(16, 16),
                    use_attention=True,
                    num_attention_heads=4,
                    use_advanced_features=True,
                    rngs=rngs,
                ),
                inputs=lambda k: (
                    jnp.abs(jax.random.normal(jax.random.fold_in(k, 0), (2, 6))) + 0.5,
                    jax.random.normal(jax.random.fold_in(k, 1), (2, 6, 3)) + 0.2,
                ),
            ),
            "PsiFormer": Case(
                build=lambda rngs: PsiFormer(
                    nspins=(2, 1),
                    atoms=jnp.array([[0.0, 0.0, 0.0]], dtype=jnp.float32),
                    charges=jnp.array([3.0], dtype=jnp.float32),
                    num_layers=1,
                    num_heads=2,
                    head_dim=4,
                    mlp_hidden=(8,),
                    determinants=1,
                    rngs=rngs,
                ),
                inputs=lambda k: (jax.random.normal(k, (2, 3, 3)) + 0.5,),
                call=lambda m, pos: jax.vmap(m)(pos)[1],
            ),
        }

        case = cases[module_name]
        check_jit_matches_eager(case)
        check_rows_independent(case)
        if module_name == "PhysicsAttention":
            # PhysicsAttention defaults compute_dtype=float32; build in float64 for FD grad check.
            with jax.enable_x64(True):
                check_gradient_matches_finite_differences(
                    _physics_attention_case(jnp.dtype(jnp.float64))
                )
        else:
            check_gradient_matches_finite_differences(case)

    def test_physics_attention_dropout_conformance_held_and_call_time_rngs(self) -> None:
        """PhysicsAttention preserves eval/train/view switching with held and call-time RNGs."""
        held_case = Case(
            build=lambda rngs: PhysicsAttention(
                dim=16, num_heads=4, dim_head=4, slice_num=6, dropout_rate=0.25, rngs=rngs
            ),
            inputs=lambda k: (jax.random.normal(k, (2, 8, 16)),),
            has_dropout=True,
        )
        check_eval_deterministic(held_case)
        check_train_dropout_varies(held_case)
        check_view_matches_modes(held_case)

        call_time_case = Case(
            build=lambda rngs: PhysicsAttention(
                dim=16, num_heads=4, dim_head=4, slice_num=6, dropout_rate=0.25, rngs=rngs
            ),
            inputs=lambda k: (jax.random.normal(k, (2, 8, 16)),),
            call=lambda m, x, *, rngs: m(x, rngs=rngs),
            has_dropout=True,
            rng_streams=("dropout",),
        )
        check_eval_deterministic(call_time_case)
        check_train_dropout_varies(call_time_case)
        check_view_matches_modes(call_time_case)
