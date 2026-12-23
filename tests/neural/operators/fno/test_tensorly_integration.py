"""Unit tests for TensorLy-backed initialization and pure-JAX low-rank contractions."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from opifex.neural.operators.fno.tensorly_integration import (
    create_tensorly_enhanced_tucker,
    MemoryOptimalContractions,
    TENSORLY_AVAILABLE,
    TensorLyCPInitializer,
    TensorLyEnhancedDecomposition,
    TensorLyTuckerInitializer,
)


def _dense_contract(x: jax.Array, weight: jax.Array) -> jax.Array:
    """Contract ``(batch, in, *modes)`` against ``(out, in, *modes)``."""
    symbols = "abcdefghijklmnopqrstuvwxyz"
    x_syms = symbols[: x.ndim]
    out_sym = symbols[x.ndim]
    weight_syms = out_sym + x_syms[1] + x_syms[2:]
    out_syms = x_syms[0] + out_sym + x_syms[2:]
    return jnp.einsum(f"{x_syms},{weight_syms}->{out_syms}", x, weight)


class TestMemoryOptimalContractions:
    """Memory estimation helper for factorized vs reconstructed Tucker weights."""

    def test_estimate_memory_usage_returns_positive_bytes(self) -> None:
        """Memory estimator reports positive byte counts for both strategies."""
        usage = MemoryOptimalContractions.estimate_memory_usage(
            input_shape=(2, 4, 8),
            core_shape=(2, 3, 4),
            factor_shapes=[(4, 2), (3, 3), (8, 4)],
        )
        assert usage["reconstruction"] > 0
        assert usage["factorized"] > 0


class TestEnhancedDecompositions:
    """Tucker, CP, and TT all delegate to the shared low-rank core in pure JAX."""

    def _module(self, decomposition_type: str, rank: float) -> TensorLyEnhancedDecomposition:
        return TensorLyEnhancedDecomposition(
            tensor_shape=(4, 3, 8, 8),
            rank=rank,
            decomposition_type=decomposition_type,
            rngs=nnx.Rngs(0),
            use_tensorly_init=False,
            use_complex=True,
        )

    @pytest.mark.parametrize(
        ("decomposition_type", "rank"),
        [("tucker", 0.5), ("cp", 3), ("tt", 3)],
    )
    def test_compression_ratio_is_real(self, decomposition_type: str, rank: float) -> None:
        """get_compression_ratio reports genuine compression (> 1) for Tucker, CP, and TT."""
        module = self._module(decomposition_type, rank)
        assert module.get_compression_ratio() > 1.0

    @pytest.mark.parametrize(
        ("decomposition_type", "rank"),
        [("tucker", 0.5), ("cp", 3), ("tt", 3)],
    )
    def test_multiply_factorized_matches_reconstruct(
        self, decomposition_type: str, rank: float
    ) -> None:
        """Tucker/CP/TT multiply_factorized equals contracting x with reconstruct()."""
        module = self._module(decomposition_type, rank)
        x = 0.3 * jax.random.normal(jax.random.key(0), (2, 3, 8, 8))
        x = x + 1j * 0.3 * jax.random.normal(jax.random.key(1), (2, 3, 8, 8))

        factorized = module.multiply_factorized(x)
        dense = _dense_contract(x, module.reconstruct())

        assert factorized.shape == (2, 4, 8, 8)
        assert jnp.allclose(factorized, dense, rtol=1e-3, atol=1e-4)

    def test_create_tensorly_enhanced_tucker_factory(self) -> None:
        """Factory creates a working Tucker decomposition module."""
        module = create_tensorly_enhanced_tucker(
            tensor_shape=(4, 3, 6, 6),
            rank=0.5,
            rngs=nnx.Rngs(0),
            use_tensorly_init=False,
        )
        x = jax.random.normal(jax.random.key(2), (2, 3, 6, 6)) + 1j * jax.random.normal(
            jax.random.key(3), (2, 3, 6, 6)
        )
        out = module.multiply_factorized(x)
        assert out.shape == (2, 4, 6, 6)
        assert jnp.all(jnp.isfinite(out))

    @pytest.mark.parametrize("rank_spec", [0.5, [2, 2, 4, 4], (2, 2, 3, 3)])
    def test_tucker_rank_specs_and_default_tensorly_init_path(
        self, rank_spec: float | list[int] | tuple[int, ...]
    ) -> None:
        """Tucker decomposition supports float, list, and tuple rank specs and default init."""
        module = TensorLyEnhancedDecomposition(
            tensor_shape=(4, 3, 6, 6),
            rank=rank_spec,
            decomposition_type="tucker",
            rngs=nnx.Rngs(3),
            use_tensorly_init=True,
            use_complex=True,
        )
        rebuilt = module.reconstruct()
        assert rebuilt.shape == (4, 3, 6, 6)
        assert jnp.iscomplexobj(rebuilt)
        assert bool(jnp.all(jnp.isfinite(rebuilt)))


@pytest.mark.skipif(not TENSORLY_AVAILABLE, reason="optional tensorly extra not installed")
class TestOptionalTensorLyInitializers:
    """Optional TensorLy decomposition initializers when tensorly is installed."""

    def test_decompose_tensor_basic(self) -> None:
        """Tucker initializer returns JAX arrays matching requested ranks."""
        tensor_shape = (8, 12, 16)
        test_tensor = jax.random.normal(jax.random.key(42), tensor_shape)
        ranks = [4, 6, 8]

        core, factors = TensorLyTuckerInitializer.decompose_tensor(
            test_tensor, ranks, max_iter=10, tolerance=1e-6, key=jax.random.key(0)
        )
        assert core.shape == tuple(ranks)
        assert len(factors) == len(tensor_shape)
        for dim, rk, factor in zip(tensor_shape, ranks, factors, strict=True):
            assert factor.shape == (dim, rk)

    def test_cp_and_tucker_random_init_follow_the_key(self) -> None:
        """Random draws inside TensorLy CP/Tucker initialization are seeded by key."""
        tensor = jax.random.normal(jax.random.key(0), (3, 4, 5))
        _, f1 = TensorLyCPInitializer.decompose_tensor(tensor, 6, max_iter=1, key=jax.random.key(1))
        _, f1b = TensorLyCPInitializer.decompose_tensor(
            tensor, 6, max_iter=1, key=jax.random.key(1)
        )
        _, f2 = TensorLyCPInitializer.decompose_tensor(tensor, 6, max_iter=1, key=jax.random.key(2))
        assert jnp.array_equal(f1[0], f1b[0])
        assert not jnp.array_equal(f1[0], f2[0])
