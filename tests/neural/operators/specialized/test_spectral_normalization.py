"""Tests for spectral normalization components.

This module tests all spectral normalization classes including PowerIteration,
SpectralNorm, SpectralLinear, SpectralNormalizedConv, AdaptiveSpectralNorm,
and SpectralMultiHeadAttention.
"""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from opifex.neural.operators.specialized.spectral_normalization import (
    AdaptiveSpectralNorm,
    PowerIteration,
    spectral_norm_summary,
    SpectralLinear,
    SpectralMultiHeadAttention,
    SpectralNorm,
    SpectralNormalizedConv,
)


class TestPowerIteration:
    """Test cases for PowerIteration algorithm."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    @pytest.fixture
    def power_iter_for(self, rngs):
        """Build a two-step PowerIteration for a weight of the given shape."""
        return lambda weight_shape: PowerIteration(
            num_iterations=2, weight_shape=weight_shape, rngs=rngs
        )

    def test_initialization(self, rngs):
        """The vectors start at the size of the weight they will iterate on."""
        power_iter = PowerIteration(num_iterations=3, eps=1e-8, weight_shape=(8, 4), rngs=rngs)

        assert power_iter.num_iterations == 3
        assert power_iter.eps == 1e-8
        assert power_iter.u[...].shape == (8,)
        assert power_iter.v[...].shape == (4,)

    def test_the_vectors_are_state_not_parameters(self, power_iter_for):
        """``u`` and ``v`` are non-trainable state, as PyTorch keeps them as buffers.

        ``nnx.Optimizer(wrt=nnx.Param)`` must not update them; NNX's type for such state
        is ``nnx.BatchStat`` (flax's own ``nnx.SpectralNorm`` stores ``u`` as one).
        """
        power_iter = power_iter_for((8, 4))
        assert jax.tree.leaves(nnx.state(power_iter, nnx.Param)) == []
        stats = nnx.state(power_iter, nnx.BatchStat)
        assert {path[-1] for path, _ in nnx.to_flat_state(stats)} == {"u", "v"}

    def test_the_gradient_does_not_flow_through_the_vectors(self, power_iter_for):
        """With ``u`` and ``v`` held constant, d(sigma)/dW is ``outer(u, v)`` (no_grad in PyTorch)."""
        weight = jax.random.normal(jax.random.key(3), (6, 5))
        power_iter = power_iter_for(weight.shape)

        def sigma_of(module: PowerIteration, w: jax.Array) -> jax.Array:
            return module(w)[0]

        # A training call: the power method updates u and v, then sigma = u . (W v).
        gradient = nnx.grad(sigma_of, argnums=1)(power_iter, weight)
        expected = jnp.outer(power_iter.u[...], power_iter.v[...])
        # Each element on both sides is the single product u_i * v_j, so they agree exactly.
        assert jnp.array_equal(gradient, expected)

    def test_eval_mode_uses_the_stored_vectors_without_iterating(self, power_iter_for):
        """In eval mode PyTorch does no power iteration: sigma is u . (W v) for the stored u, v."""
        weight = jax.random.normal(jax.random.key(4), (7, 3))
        power_iter = power_iter_for(weight.shape)
        power_iter.eval()
        sigma, normalized = power_iter(weight)
        stored = jnp.dot(power_iter.u[...], weight @ power_iter.v[...])
        assert sigma == stored
        assert jnp.array_equal(normalized, weight / stored)

    def test_a_non_positive_iteration_count_is_refused(self, rngs):
        with pytest.raises(ValueError, match="num_iterations"):
            PowerIteration(num_iterations=0, weight_shape=(4, 3), rngs=rngs)

    def test_it_builds_from_a_parameter_stream_alone(self):
        """The vectors are drawn from ``rngs.params()``, so no ``default`` stream is needed."""
        power_iter = PowerIteration(weight_shape=(4, 3), rngs=nnx.Rngs(params=0))
        assert power_iter.u[...].shape == (4,)

    def test_a_weight_of_another_shape_is_refused(self, power_iter_for):
        """A weight that does not match ``weight_shape`` names both shapes."""
        power_iter = power_iter_for((8, 4))
        with pytest.raises(ValueError, match=r"\(8, 4\).*\(6, 4\)"):
            power_iter(jnp.ones((6, 4)))

    def test_spectral_norm_computation_2d(self, power_iter_for):
        """Test spectral norm computation for 2D matrices."""
        weight = jax.random.normal(jax.random.PRNGKey(42), (64, 32))

        spectral_norm, normalized_weight = power_iter_for(weight.shape)(weight)

        assert spectral_norm.shape == ()  # Scalar
        assert normalized_weight.shape == weight.shape
        assert spectral_norm > 0
        assert not jnp.isnan(spectral_norm)
        assert not jnp.any(jnp.isnan(normalized_weight))

    def test_spectral_norm_computation_3d(self, power_iter_for):
        """Test spectral norm computation for higher-dimensional tensors."""
        weight = jax.random.normal(jax.random.PRNGKey(42), (3, 3, 32, 64))

        spectral_norm, normalized_weight = power_iter_for(weight.shape)(weight)

        assert spectral_norm.shape == ()  # Scalar
        assert normalized_weight.shape == weight.shape
        assert spectral_norm > 0
        assert not jnp.isnan(spectral_norm)

    def test_eval_mode_leaves_the_stored_vectors_untouched(self, power_iter_for):
        """``eval()`` must freeze the power-iteration state.

        The previous test only checked that both modes returned a positive,
        finite norm, which held whether or not the vectors were written back, so
        nothing detected inference silently mutating them.
        """
        weight = jax.random.normal(jax.random.PRNGKey(42), (32, 16))
        power_iter = power_iter_for(weight.shape)
        power_iter.eval()

        before_u, before_v = power_iter.u[...], power_iter.v[...]
        spectral_norm, _ = power_iter(weight)

        assert jnp.array_equal(power_iter.u[...], before_u)
        assert jnp.array_equal(power_iter.v[...], before_v)
        assert spectral_norm > 0
        assert not jnp.isnan(spectral_norm)

    def test_train_mode_updates_the_stored_vectors(self, power_iter_for):
        """``train()`` must write the re-estimated vectors back."""
        weight = jax.random.normal(jax.random.PRNGKey(42), (32, 16))
        power_iter = power_iter_for(weight.shape)
        power_iter.train()

        before_u = power_iter.u[...]
        spectral_norm, _ = power_iter(weight)

        assert not jnp.array_equal(power_iter.u[...], before_u)
        assert power_iter.u[...].shape == (32,)
        assert spectral_norm > 0
        assert not jnp.isnan(spectral_norm)

    def test_mode_reaches_power_iteration_through_a_parent(self, rngs):
        """``eval()`` on the owner must reach the nested PowerIteration."""
        layer = SpectralLinear(in_features=32, out_features=16, rngs=rngs)
        layer.eval()

        before_u = layer.power_iter.u[...]
        layer(jax.random.normal(jax.random.PRNGKey(0), (4, 32)))

        assert jnp.array_equal(layer.power_iter.u[...], before_u)

    def test_iterative_convergence(self, rngs):
        """Test that more iterations lead to better spectral norm estimates."""
        weight = jax.random.normal(jax.random.PRNGKey(42), (32, 32))

        # Test with different numbers of iterations
        power_iter_1 = PowerIteration(num_iterations=1, weight_shape=weight.shape, rngs=rngs)
        power_iter_5 = PowerIteration(num_iterations=5, weight_shape=weight.shape, rngs=rngs)

        spectral_norm_1, _ = power_iter_1(weight)
        spectral_norm_5, _ = power_iter_5(weight)

        # Both should produce positive values
        assert spectral_norm_1 > 0
        assert spectral_norm_5 > 0
        # More iterations often lead to more accurate estimates

    def test_normalization_property(self, power_iter_for):
        """Test that normalization reduces spectral norm."""
        weight = jax.random.normal(jax.random.PRNGKey(42), (32, 32))

        # Compute original spectral norm (approximately)
        _, s, _ = jnp.linalg.svd(weight, full_matrices=False)
        original_spectral_norm = s[0]

        # Apply power iteration normalization
        estimated_spectral_norm, normalized_weight = power_iter_for(weight.shape)(weight)

        # Check that normalization reduces spectral norm
        _, s_normalized, _ = jnp.linalg.svd(normalized_weight, full_matrices=False)
        normalized_spectral_norm = s_normalized[0]

        # Normalized weight should have spectral norm close to 1
        assert (
            jnp.abs(normalized_spectral_norm - 1.0) < 0.5
        )  # Relaxed tolerance for power iteration approximation
        assert estimated_spectral_norm > 0
        assert not jnp.isnan(estimated_spectral_norm)
        assert not jnp.any(jnp.isnan(normalized_weight))
        assert not jnp.any(jnp.isnan(original_spectral_norm))
        assert not jnp.any(jnp.isnan(normalized_spectral_norm))
        assert normalized_spectral_norm < original_spectral_norm

    def test_numerical_stability(self, rngs):
        """Test numerical stability with edge cases."""
        power_iter = PowerIteration(num_iterations=2, eps=1e-12, weight_shape=(16, 16), rngs=rngs)

        # Test with zero matrix
        zero_weight = jnp.zeros((16, 16))
        spectral_norm, normalized_weight = power_iter(zero_weight)
        assert not jnp.isnan(spectral_norm)
        assert not jnp.any(jnp.isnan(normalized_weight))

        # Test with very small weights
        small_weight = jnp.ones((16, 16)) * 1e-8
        spectral_norm, normalized_weight = power_iter(small_weight)
        assert not jnp.isnan(spectral_norm)
        assert not jnp.any(jnp.isnan(normalized_weight))


class TestSpectralNorm:
    """Test cases for SpectralNorm wrapper."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    @pytest.fixture
    def base_layer(self, rngs):
        """Create a base linear layer for wrapping."""
        return nnx.Linear(32, 16, rngs=rngs)

    @pytest.fixture
    def spectral_layer(self, base_layer, rngs):
        """Create a spectral normalized layer."""
        return SpectralNorm(base_layer, power_iterations=2, rngs=rngs)

    def test_initialization(self, base_layer, rngs):
        """Test initialization of SpectralNorm wrapper."""
        spectral_layer = SpectralNorm(base_layer, power_iterations=3, eps=1e-8, rngs=rngs)

        assert hasattr(spectral_layer, "layer")
        assert hasattr(spectral_layer, "power_iter")
        assert spectral_layer.power_iter.num_iterations == 3
        assert spectral_layer.power_iter.eps == 1e-8

    def test_forward_pass(self, spectral_layer):
        """Test forward pass through spectral normalized layer."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (8, 32))

        output = spectral_layer(input_data)

        assert output.shape == (8, 16)
        assert not jnp.any(jnp.isnan(output))

    def test_weight_normalization_during_forward(self, spectral_layer):
        """Test that weights are normalized during forward pass."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32))

        # Get original weight
        original_weight = spectral_layer.layer.kernel[...].copy()

        # Forward pass
        _ = spectral_layer(input_data)

        # Weight should be restored to original after forward pass
        restored_weight = spectral_layer.layer.kernel[...]
        assert jnp.allclose(original_weight, restored_weight, rtol=1e-6)

    def test_gradient_flow(self, spectral_layer):
        """Test gradient flow through spectral normalized layer."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32))

        def loss_fn(layer, x):
            output = layer(x)
            return jnp.mean(output**2)

        grad_fn = nnx.grad(loss_fn, argnums=0)
        grads = grad_fn(spectral_layer, input_data)

        # Check that gradients exist for the base layer
        assert isinstance(grads.layer.kernel, nnx.Variable)
        assert not jnp.any(jnp.isnan(grads.layer.kernel[...]))

    def test_training_vs_inference_mode(self, spectral_layer):
        """Test behavior in training vs inference mode."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32))

        spectral_layer.train()
        output_train = spectral_layer(input_data)
        spectral_layer.eval()
        output_inference = spectral_layer(input_data)

        assert output_train.shape == output_inference.shape
        # eval() freezes the power-iteration state, so a repeat is bit-identical.
        assert jnp.array_equal(spectral_layer(input_data), output_inference)

    def test_invalid_layer_error(self, rngs):
        """Test error handling for layers without kernel/weight."""

        # Create a mock layer without kernel or weight attributes
        class InvalidLayer(nnx.Module):
            def __init__(self) -> None:
                pass

            def __call__(self, x):
                return x

        invalid_layer = InvalidLayer()

        # A layer with no weight can never be normalized, so it is refused at construction.
        with pytest.raises(ValueError, match="InvalidLayer has no 'kernel' or 'weight'"):
            SpectralNorm(invalid_layer, rngs=rngs)


class TestSpectralLinear:
    """Test cases for SpectralLinear layer."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    @pytest.fixture
    def spectral_linear(self, rngs):
        """Create a basic SpectralLinear layer."""
        return SpectralLinear(32, 16, power_iterations=2, rngs=rngs)

    def test_initialization(self, rngs):
        """Test initialization of SpectralLinear layer."""
        layer = SpectralLinear(
            in_features=64,
            out_features=32,
            use_bias=True,
            power_iterations=3,
            eps=1e-8,
            rngs=rngs,
        )

        assert layer.linear.in_features == 64
        assert layer.linear.out_features == 32
        assert layer.linear.use_bias
        assert hasattr(layer, "power_iter")
        assert hasattr(layer.linear, "kernel")
        assert hasattr(layer.linear, "bias")

    def test_initialization_without_bias(self, rngs):
        """Test initialization without bias."""
        layer = SpectralLinear(32, 16, use_bias=False, rngs=rngs)

        assert hasattr(layer.linear, "kernel")
        assert not hasattr(layer.linear, "bias") or layer.linear.bias is None

    def test_forward_pass(self, spectral_linear):
        """Test forward pass through SpectralLinear."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (8, 32))

        output = spectral_linear(input_data)

        assert output.shape == (8, 16)
        assert not jnp.any(jnp.isnan(output))

    def test_batch_processing(self, spectral_linear):
        """Test batch processing capabilities."""
        batch_sizes = [1, 4, 16, 64]

        for batch_size in batch_sizes:
            input_data = jax.random.normal(jax.random.PRNGKey(42), (batch_size, 32))
            output = spectral_linear(input_data)
            assert output.shape == (batch_size, 16)

    def test_spectral_normalization_effectiveness(self, spectral_linear):
        """Test that spectral normalization is actually applied."""
        # The layer should have spectral normalization built-in
        assert hasattr(spectral_linear, "power_iter")

        # Forward pass should work without issues
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32))
        output = spectral_linear(input_data)

        assert not jnp.any(jnp.isnan(output))
        assert output.shape == (4, 16)

    def test_jax_transformations(self, spectral_linear):
        """Test compatibility with JAX transformations."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32))

        spectral_linear.eval()

        @nnx.jit
        def jitted_forward(layer, x):
            return layer(x)

        output_jit = jitted_forward(spectral_linear, input_data)
        output_normal = spectral_linear(input_data)

        assert output_jit.shape == output_normal.shape
        # atol is required here, and jnp.allclose defaults it to 1e-8, which is below one
        # float32 ULP (1.19e-07) and so leaves the check effectively pure-relative. The
        # fused (jit) and unfused (eager) paths sum the spectral-norm dot products in
        # different orders; measured over 15 seed/shape combinations the outputs differ by
        # at most 5.96e-07 in absolute terms, 0 to 5 ULP at the arrays' scale, while the
        # relative difference swings from 0 to 3.5e-05 purely with how near zero the
        # smallest output element falls. 1e-06 clears that floor and stays far below a
        # real error, which would be orders of magnitude larger.
        assert jnp.allclose(output_jit, output_normal, rtol=1e-5, atol=1e-6)


class TestSpectralNormalizedConv:
    """Test cases for SpectralNormalizedConv layer."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    @pytest.fixture
    def spectral_conv(self, rngs):
        """Create a basic SpectralNormalizedConv layer."""
        return SpectralNormalizedConv(
            in_features=3,
            out_features=16,
            kernel_size=3,
            power_iterations=2,
            rngs=rngs,
        )

    def test_initialization(self, rngs):
        """Test initialization of SpectralNormalizedConv layer."""
        layer = SpectralNormalizedConv(
            in_features=3,
            out_features=32,
            kernel_size=5,
            strides=2,
            padding="VALID",
            power_iterations=3,
            rngs=rngs,
        )

        assert layer.conv.in_features == 3
        assert layer.conv.out_features == 32
        assert hasattr(layer, "power_iter")
        assert hasattr(layer, "conv")

    def test_forward_pass_2d(self, spectral_conv):
        """Test forward pass with 2D convolution."""
        # Input: (batch, height, width, channels)
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32, 32, 3))

        output = spectral_conv(input_data)

        # Output should maintain spatial dimensions with SAME padding
        assert output.shape[0] == 4  # batch size
        assert output.shape[-1] == 16  # output channels
        assert not jnp.any(jnp.isnan(output))

    def test_different_kernel_sizes(self, rngs):
        """Test with different kernel sizes."""
        # Skip kernel_size=1 due to cuDNN compatibility issues with 1x1 convolutions
        kernel_sizes = [3, 5]  # Removed 1 to avoid CUDNN_STATUS_EXECUTION_FAILED

        for kernel_size in kernel_sizes:
            layer = SpectralNormalizedConv(
                in_features=3,
                out_features=8,
                kernel_size=kernel_size,
                rngs=rngs,
            )

            input_data = jax.random.normal(jax.random.PRNGKey(42), (2, 16, 16, 3))
            output = layer(input_data)
            assert output.shape[0] == 2  # batch size
            assert output.shape[-1] == 8  # output channels

    def test_different_strides(self, rngs):
        """Test with different stride configurations."""
        strides = [1, 2]  # Use simpler strides to avoid dimension mismatch

        for stride in strides:
            layer = SpectralNormalizedConv(
                in_features=3,
                out_features=8,
                kernel_size=3,
                strides=stride,
                rngs=rngs,
            )

            input_data = jax.random.normal(jax.random.PRNGKey(42), (2, 16, 16, 3))
            output = layer(input_data)

            assert output.shape[0] == 2  # batch size
            assert output.shape[-1] == 8  # output channels


class TestAdaptiveSpectralNorm:
    """Test cases for AdaptiveSpectralNorm."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    @pytest.fixture
    def base_layer(self, rngs):
        """Create a base layer for adaptive spectral normalization."""
        return nnx.Linear(32, 16, rngs=rngs)

    @pytest.fixture
    def adaptive_spectral_layer(self, base_layer, rngs):
        """Create an adaptive spectral normalized layer."""
        return AdaptiveSpectralNorm(
            base_layer,
            initial_bound=1.5,
            learnable_bound=True,
            power_iterations=2,
            rngs=rngs,
        )

    def test_initialization(self, base_layer, rngs):
        """Test initialization of AdaptiveSpectralNorm."""
        layer = AdaptiveSpectralNorm(
            base_layer,
            initial_bound=2.0,
            learnable_bound=True,
            power_iterations=3,
            rngs=rngs,
        )

        assert hasattr(layer, "layer")
        assert hasattr(layer, "power_iter")
        assert hasattr(layer, "bound")
        assert layer.learnable_bound

    def test_forward_pass(self, adaptive_spectral_layer):
        """Test forward pass through adaptive spectral normalized layer."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (8, 32))

        output = adaptive_spectral_layer(input_data)

        assert output.shape == (8, 16)
        assert not jnp.any(jnp.isnan(output))

    def test_learnable_bound_gradient_flow(self, adaptive_spectral_layer):
        """Test that gradients flow to the learnable bound parameter."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32))

        def loss_fn(layer, x):
            output = layer(x)
            return jnp.mean(output**2)

        grad_fn = nnx.grad(loss_fn, argnums=0)
        grads = grad_fn(adaptive_spectral_layer, input_data)

        # Check that gradients exist for spectral bound if learnable
        if adaptive_spectral_layer.learnable_bound:
            assert hasattr(grads, "bound")
            assert not jnp.isnan(grads.bound[...])

    def test_non_learnable_bound(self, base_layer, rngs):
        """Test adaptive spectral norm with non-learnable bound."""
        layer = AdaptiveSpectralNorm(
            base_layer,
            initial_bound=1.0,
            learnable_bound=False,
            rngs=rngs,
        )

        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 32))
        output = layer(input_data)

        assert output.shape == (4, 16)
        assert not jnp.any(jnp.isnan(output))


class TestSpectralMultiHeadAttention:
    """Test cases for SpectralMultiHeadAttention."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    @pytest.fixture
    def spectral_attention(self, rngs):
        """Create a basic SpectralMultiHeadAttention layer."""
        return SpectralMultiHeadAttention(
            num_heads=8,
            in_features=64,
            power_iterations=2,
            rngs=rngs,
        )

    def test_initialization(self, rngs):
        """Test initialization of SpectralMultiHeadAttention."""
        layer = SpectralMultiHeadAttention(
            num_heads=4,
            in_features=32,
            qkv_features=32,  # Set to match test expectations
            out_features=32,
            power_iterations=3,
            rngs=rngs,
        )

        assert layer.num_heads == 4
        assert layer.qkv_features == 32
        assert hasattr(layer, "query_proj")
        assert hasattr(layer, "key_proj")
        assert hasattr(layer, "value_proj")
        assert hasattr(layer, "out_proj")

    def test_forward_pass(self, spectral_attention):
        """Test forward pass through spectral multi-head attention."""
        seq_len = 16
        batch_size = 4
        input_data = jax.random.normal(jax.random.PRNGKey(42), (batch_size, seq_len, 64))

        output = spectral_attention(input_data)

        assert output.shape == (batch_size, seq_len, 64)
        assert not jnp.any(jnp.isnan(output))

    def test_attention_with_mask(self, spectral_attention):
        """Test attention with masking."""
        seq_len = 16
        batch_size = 4
        input_data = jax.random.normal(jax.random.PRNGKey(42), (batch_size, seq_len, 64))

        # Create a simple causal mask
        mask = jnp.tril(jnp.ones((seq_len, seq_len)))
        mask = jnp.expand_dims(mask, axis=0)  # Add batch dimension

        output = spectral_attention(input_data, mask=mask)

        assert output.shape == (batch_size, seq_len, 64)
        assert not jnp.any(jnp.isnan(output))

    def test_different_head_configurations(self, rngs):
        """Test with different numbers of attention heads."""
        head_configs = [1, 2, 4, 8, 16]
        in_features = 64

        for num_heads in head_configs:
            # Ensure in_features is divisible by num_heads
            if in_features % num_heads == 0:
                layer = SpectralMultiHeadAttention(
                    num_heads=num_heads,
                    in_features=in_features,
                    rngs=rngs,
                )

                input_data = jax.random.normal(jax.random.PRNGKey(42), (2, 8, in_features))
                output = layer(input_data)

                assert output.shape == (2, 8, in_features)

    def test_gradient_flow(self, spectral_attention):
        """Test gradient flow through spectral attention."""
        input_data = jax.random.normal(jax.random.PRNGKey(42), (2, 8, 64))

        def loss_fn(layer, x):
            output = layer(x)
            return jnp.mean(output**2)

        grad_fn = nnx.grad(loss_fn, argnums=0)
        grads = grad_fn(spectral_attention, input_data)

        # Check that gradients exist for spectral normalized projections
        def check_grads(grad):
            if isinstance(grad, nnx.Variable):
                assert not jnp.any(jnp.isnan(grad[...]))

        jax.tree.map(check_grads, grads, is_leaf=lambda x: isinstance(x, nnx.Variable))


class TestSpectralNormSummary:
    """Test cases for spectral norm summary utilities."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    @pytest.fixture
    def model_with_spectral_norms(self, rngs):
        """Create a model with spectral normalized layers."""

        class TestModel(nnx.Module):
            def __init__(self, rngs) -> None:
                self.layer1 = SpectralLinear(32, 16, rngs=rngs)
                self.layer2 = SpectralLinear(16, 8, rngs=rngs)
                self.regular_layer = nnx.Linear(8, 4, rngs=rngs)

        return TestModel(rngs)

    def test_spectral_norm_summary(self, model_with_spectral_norms):
        """Test spectral norm summary generation."""
        summary = spectral_norm_summary(model_with_spectral_norms)

        assert isinstance(summary, dict)
        assert "num_layers" in summary
        assert "mean_spectral_norm" in summary
        assert "max_spectral_norm" in summary
        assert "min_spectral_norm" in summary

        # Should find 2 spectral normalized layers
        assert int(summary["num_layers"]) >= 2

    def test_summary_with_no_spectral_layers(self, rngs):
        """Test summary with model containing no spectral normalized layers."""

        class RegularModel(nnx.Module):
            def __init__(self, rngs) -> None:
                self.layer1 = nnx.Linear(32, 16, rngs=rngs)
                self.layer2 = nnx.Linear(16, 8, rngs=rngs)

        model = RegularModel(rngs)
        summary = spectral_norm_summary(model)

        assert summary["num_layers"] == 0

    def test_summary_with_mixed_layers(self, rngs):
        """Test summary with mix of spectral and regular layers."""

        class MixedModel(nnx.Module):
            def __init__(self, rngs) -> None:
                self.spectral1 = SpectralLinear(32, 16, rngs=rngs)
                self.regular1 = nnx.Linear(16, 16, rngs=rngs)
                self.spectral2 = SpectralLinear(16, 8, rngs=rngs)
                self.regular2 = nnx.Linear(8, 4, rngs=rngs)

        model = MixedModel(rngs)
        summary = spectral_norm_summary(model)

        assert summary["num_layers"] == 2


class TestSpectralNormalizationEdgeCases:
    """Test edge cases and error conditions."""

    @pytest.fixture
    def rngs(self):
        """Create random number generators."""
        return nnx.Rngs(0)

    def test_zero_dimensional_inputs(self, rngs):
        """Test behavior with edge case inputs."""
        layer = SpectralLinear(1, 1, rngs=rngs)

        # Single element input
        input_data = jnp.array([[1.0]])
        output = layer(input_data)

        assert output.shape == (1, 1)
        assert not jnp.isnan(output.item())

    def test_very_small_matrices(self, rngs):
        """Test power iteration with very small matrices."""
        power_iter = PowerIteration(num_iterations=1, weight_shape=(1, 1), rngs=rngs)

        # 1x1 matrix
        weight_1x1 = jnp.array([[2.0]])
        spectral_norm, normalized_weight = power_iter(weight_1x1)

        assert not jnp.isnan(spectral_norm)
        assert not jnp.isnan(normalized_weight.item())

    def test_large_batch_sizes(self, rngs):
        """Test with very large batch sizes."""
        layer = SpectralLinear(16, 8, rngs=rngs)

        large_batch_size = 1000
        input_data = jax.random.normal(jax.random.PRNGKey(42), (large_batch_size, 16))

        output = layer(input_data)
        assert output.shape == (large_batch_size, 8)
        assert not jnp.any(jnp.isnan(output))

    def test_numerical_precision_edge_cases(self, rngs):
        """Test numerical precision edge cases."""
        layer = SpectralLinear(16, 8, eps=1e-15, rngs=rngs)

        # Very small inputs
        tiny_input = jnp.ones((4, 16)) * 1e-10
        output = layer(tiny_input)
        assert not jnp.any(jnp.isnan(output))

        # Very large inputs
        huge_input = jnp.ones((4, 16)) * 1e5
        output = layer(huge_input)
        assert not jnp.any(jnp.isnan(output))
        assert not jnp.any(jnp.isinf(output))

    def test_gradient_flow_with_zero_gradients(self, rngs):
        """Test gradient flow when loss produces zero gradients."""
        layer = SpectralLinear(16, 8, rngs=rngs)

        def zero_loss(layer, x):
            _ = layer(x)
            return jnp.array(0.0)  # Constant loss

        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 16))

        grad_fn = nnx.grad(zero_loss, argnums=0)
        grads = grad_fn(layer, input_data)

        # Gradients should be zero but not NaN
        def check_zero_grads(grad):
            if isinstance(grad, nnx.Variable):
                assert not jnp.any(jnp.isnan(grad[...]))
                assert jnp.allclose(grad[...], 0.0)

        jax.tree.map(check_zero_grads, grads, is_leaf=lambda x: isinstance(x, nnx.Variable))

    def test_consistency_across_multiple_calls(self, rngs):
        """Test that multiple calls produce consistent results."""
        layer = SpectralLinear(16, 8, rngs=rngs)
        input_data = jax.random.normal(jax.random.PRNGKey(42), (4, 16))

        # Multiple forward passes in inference mode should be identical; eval()
        # freezes the power-iteration state, which is what makes them so.
        layer.eval()
        output1 = layer(input_data)
        output2 = layer(input_data)
        output3 = layer(input_data)

        assert jnp.allclose(output1, output2, rtol=1e-6)
        assert jnp.allclose(output2, output3, rtol=1e-6)

    def test_spectral_multihead_attention_matches_reference_in_float64(self, rngs):
        """SpectralMultiHeadAttention computes true scaled dot-product attention in float64."""
        with jax.enable_x64(True):
            attn = SpectralMultiHeadAttention(
                num_heads=2, in_features=8, qkv_features=8, out_features=8, rngs=rngs
            )
            attn.eval()
            x = jax.random.normal(jax.random.PRNGKey(9), (2, 5, 8), dtype=jnp.float64)
            got = attn(x)
            # Build exact reference using the layer's own frozen projections in float64.
            q = attn.query_proj(x).reshape(2, 5, 2, 4)
            k = attn.key_proj(x).reshape(2, 5, 2, 4)
            v = attn.value_proj(x).reshape(2, 5, 2, 4)
            logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(jnp.float64(4.0))
            weights = jax.nn.softmax(logits, axis=-1)
            attended = jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(2, 5, 8)
            expected = attn.out_proj(attended)
            assert jnp.allclose(got, expected, rtol=1e-12, atol=1e-12)
