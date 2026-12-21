"""Test Multi-Scale Fourier Neural Operator.

Test suite for Multi-Scale FNO implementation with cross-scale attention
and gradient checkpointing.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from opifex.neural.operators.fno.base import FourierNeuralOperator
from opifex.neural.operators.foundations import MultiScaleFourierNeuralOperator


class TestMultiScaleFourierNeuralOperator:
    """Test Multi-Scale Fourier Neural Operator."""

    def setup_method(self):
        """Setup for each test method with GPU/CPU backend detection."""
        self.backend = jax.default_backend()
        print(f"Running MultiScaleFourierNeuralOperator tests on {self.backend}")

    def test_multi_scale_fno_initialization(self):
        """Test Multi-Scale FNO initialization with GPU/CPU compatibility."""
        rngs = nnx.Rngs(42)

        operator = MultiScaleFourierNeuralOperator(
            in_channels=3,
            out_channels=1,
            hidden_channels=64,
            modes_per_scale=[16, 8, 4],
            num_layers_per_scale=[2, 2, 2],
            rngs=rngs,
        )

        assert operator.in_channels == 3
        assert operator.out_channels == 1
        assert operator.hidden_channels == 64
        assert operator.num_scales == 3
        assert operator.modes_per_scale == (16, 8, 4)
        assert operator.num_layers_per_scale == (2, 2, 2)
        assert hash(nnx.split(operator)[0]) is not None
        assert len(operator.scale_layers) == 3
        assert len(operator.scale_layers[0]) == 2  # 2 layers for first scale

    def test_multi_scale_fno_forward_1d(self):
        """Test Multi-Scale FNO forward pass for 1D input with GPU/CPU compatibility."""
        rngs = nnx.Rngs(42)
        batch_size = 4
        in_channels = 2
        out_channels = 1
        grid_size = 128

        operator = MultiScaleFourierNeuralOperator(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=32,
            modes_per_scale=[16, 8, 4],
            num_layers_per_scale=[1, 1, 1],
            spatial_dims=1,
            use_cross_scale_attention=True,
            rngs=rngs,
        )

        x = jnp.ones((batch_size, in_channels, grid_size))
        output = operator(x)

        expected_shape = (batch_size, out_channels, grid_size)
        assert output.shape == expected_shape
        assert jnp.all(jnp.isfinite(output))

    def test_multi_scale_fno_forward_2d(self):
        """Test Multi-Scale FNO forward pass for 2D input with GPU/CPU compatibility."""
        rngs = nnx.Rngs(42)
        batch_size = 2
        in_channels = 1
        out_channels = 1
        grid_size = 64

        operator = MultiScaleFourierNeuralOperator(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=32,
            modes_per_scale=[8, 4],
            num_layers_per_scale=[1, 1],
            use_cross_scale_attention=False,  # Test without attention
            rngs=rngs,
        )

        x = jnp.ones((batch_size, in_channels, grid_size, grid_size))
        output = operator(x)

        expected_shape = (batch_size, out_channels, grid_size, grid_size)
        assert output.shape == expected_shape
        assert jnp.all(jnp.isfinite(output))

    def test_multi_scale_fno_rejects_unsupported_input_rank(self):
        """A non-3D/4D input must fail fast rather than return an unbound output."""
        operator = MultiScaleFourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=16,
            modes_per_scale=[8, 4],
            num_layers_per_scale=[1, 1],
            spatial_dims=1,
            use_cross_scale_attention=False,
            rngs=nnx.Rngs(0),
        )

        # 5D input (batch, channels, d, h, w) is unsupported.
        x = jnp.ones((2, 1, 8, 8, 8))
        with pytest.raises(ValueError, match="Unsupported input shape"):
            operator(x)

    def test_multi_scale_fno_gradient_checkpointing(self):
        """Test Multi-Scale FNO with gradient checkpointing and GPU/CPU compatibility."""
        rngs = nnx.Rngs(42)

        operator = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=32,
            modes_per_scale=[8, 4],
            num_layers_per_scale=[2, 2],
            spatial_dims=1,
            use_gradient_checkpointing=True,
            rngs=rngs,
        )

        x = jnp.ones((2, 2, 64))

        def loss_fn(model, x):
            return jnp.sum(model(x) ** 2)

        # Should not raise error with gradient checkpointing
        grads = nnx.grad(loss_fn)(operator, x)
        assert hasattr(grads, "input_proj")

    def test_multi_scale_fno_differentiability(self):
        """Test Multi-Scale FNO differentiability with GPU/CPU compatibility."""
        rngs = nnx.Rngs(42)

        operator = MultiScaleFourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=16,
            modes_per_scale=[4, 2],
            num_layers_per_scale=[1, 1],
            spatial_dims=1,
            rngs=rngs,
        )

        def loss_fn(model, x):
            return jnp.sum(model(x) ** 2)

        x = jnp.ones((2, 1, 32))
        grads = nnx.grad(loss_fn)(operator, x)

        assert hasattr(grads, "input_proj")
        assert hasattr(grads, "output_proj")

        # Verify output properties
        output = operator(x)
        assert output.shape == (2, 1, 32)
        assert jnp.all(jnp.isfinite(output))

    def test_multi_scale_fno_vs_regular_fno_performance(self):
        """Test performance comparison between multi-scale and regular FNO (migrated from original test suite)."""
        # Original missing test: test_multi_scale_fno_vs_regular_fno_performance
        rngs_ms = nnx.Rngs(42)
        rngs_regular = nnx.Rngs(42)

        # Create multi-scale FNO
        ms_fno = MultiScaleFourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=32,
            modes_per_scale=[16, 8, 4],  # Multiple scales
            num_layers_per_scale=[2, 2, 2],
            spatial_dims=1,
            rngs=rngs_ms,
        )

        # Create regular FNO for comparison
        regular_fno = FourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=32,
            modes=16,  # Single scale
            num_layers=4,
            spatial_dims=1,
            rngs=rngs_regular,
        )

        # Test on same input
        batch_size = 4
        grid_size = 64
        x = jax.random.normal(
            jax.random.PRNGKey(0),
            (batch_size, 1, grid_size),
        )

        # Forward pass timing and accuracy comparison
        ms_output = ms_fno(x)
        regular_output = regular_fno(x)

        # Both should produce valid outputs
        assert ms_output.shape == (batch_size, 1, grid_size)
        assert regular_output.shape == (batch_size, 1, grid_size)
        assert jnp.isfinite(ms_output).all()
        assert jnp.isfinite(regular_output).all()

        # Multi-scale should capture different frequency components
        # (In practice, this would be validated against known multi-scale problems)
        ms_spectrum = jnp.abs(jnp.fft.fft(ms_output[0, 0, :]))
        regular_spectrum = jnp.abs(jnp.fft.fft(regular_output[0, 0, :]))

        # Spectra should be different due to different frequency handling
        assert not jnp.allclose(ms_spectrum, regular_spectrum, atol=1e-6)

    def test_multi_scale_fno_forward(self):
        """Test MultiScaleFourierNeuralOperator forward pass."""
        rngs = nnx.Rngs(42)

        ms_fno = MultiScaleFourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=64,
            modes_per_scale=[16, 8, 4],
            num_layers_per_scale=[2, 2, 2],
            spatial_dims=1,
            rngs=rngs,
        )

        batch_size = 4
        grid_size = 128
        x = jax.random.normal(jax.random.PRNGKey(0), (batch_size, 1, grid_size))

        output = ms_fno(x)

        assert output.shape == (batch_size, 1, grid_size)
        assert jnp.isfinite(output).all()

    def test_multi_scale_fno_different_scales(self):
        """Test MultiScaleFourierNeuralOperator with different scale configurations."""
        rngs = nnx.Rngs(42)

        # Test with three scales
        ms_fno_3scale = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=32,
            modes_per_scale=[32, 16, 8],
            num_layers_per_scale=[2, 2, 2],
            spatial_dims=1,
            rngs=rngs,
        )

        # Test with two scales
        ms_fno_2scale = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=32,
            modes_per_scale=[16, 8],
            num_layers_per_scale=[2, 2],
            spatial_dims=1,
            rngs=rngs,
        )

        batch_size = 2
        grid_size = 64
        x = jax.random.normal(jax.random.PRNGKey(0), (batch_size, 2, grid_size))

        output_3scale = ms_fno_3scale(x)
        output_2scale = ms_fno_2scale(x)

        assert output_3scale.shape == (batch_size, 1, grid_size)
        assert output_2scale.shape == (batch_size, 1, grid_size)
        assert jnp.isfinite(output_3scale).all()
        assert jnp.isfinite(output_2scale).all()

    def test_multi_scale_fno_gradient_computation(self):
        """Test MultiScaleFourierNeuralOperator gradient computation."""
        rngs = nnx.Rngs(42)

        ms_fno = MultiScaleFourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=16,
            modes_per_scale=[8, 4],
            num_layers_per_scale=[1, 1],
            spatial_dims=1,
            rngs=rngs,
        )

        def loss_fn(model, x):
            return jnp.mean(model(x) ** 2)

        x = jax.random.normal(jax.random.PRNGKey(0), (2, 1, 32))

        # Should not raise error
        grads = nnx.grad(loss_fn)(ms_fno, x)
        assert grads is not None

    def test_multi_scale_fno_rejects_mismatched_scale_lists(self) -> None:
        """Mismatched modes_per_scale and num_layers_per_scale fail fast at init."""
        with pytest.raises(ValueError, match="num_layers_per_scale"):
            MultiScaleFourierNeuralOperator(
                in_channels=2,
                out_channels=1,
                hidden_channels=16,
                modes_per_scale=[8, 4, 2],
                num_layers_per_scale=[1, 1],
                spatial_dims=1,
                rngs=nnx.Rngs(0),
            )

        with pytest.raises(ValueError, match="modes_per_scale"):
            MultiScaleFourierNeuralOperator(
                in_channels=2,
                out_channels=1,
                hidden_channels=16,
                modes_per_scale=[],
                num_layers_per_scale=[],
                spatial_dims=1,
                rngs=nnx.Rngs(0),
            )

        with pytest.raises(ValueError, match="spatial_dims"):
            MultiScaleFourierNeuralOperator(
                in_channels=2,
                out_channels=1,
                hidden_channels=16,
                modes_per_scale=[4, 2],
                num_layers_per_scale=[1, 1],
                spatial_dims=3,
                rngs=nnx.Rngs(0),
            )

    def test_multi_scale_fno_rejects_indivisible_spatial_extents(self) -> None:
        """Spatial grid extents not divisible by 2**(num_scales - 1) fail with a clear message."""
        op_1d = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=16,
            modes_per_scale=[8, 4, 2],
            num_layers_per_scale=[1, 1, 1],
            spatial_dims=1,
            rngs=nnx.Rngs(0),
        )
        with pytest.raises(ValueError, match="divisible"):
            op_1d(jnp.ones((2, 2, 30)))

        op_2d = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=16,
            modes_per_scale=[8, 4, 2],
            num_layers_per_scale=[1, 1, 1],
            spatial_dims=2,
            rngs=nnx.Rngs(0),
        )
        with pytest.raises(ValueError, match="divisible"):
            op_2d(jnp.ones((2, 2, 16, 14)))

    @pytest.mark.parametrize(
        ("spatial_dims", "input_shape"),
        [
            (1, (2, 2, 32)),
            (2, (2, 2, 16, 16)),
        ],
        ids=["1d", "2d"],
    )
    def test_multi_scale_fno_cross_scale_attention_is_active(
        self,
        spatial_dims: int,
        input_shape: tuple[int, ...],
    ) -> None:
        """Per-position softmax scale attention participates in forward pass and receives gradients."""
        operator = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=16,
            modes_per_scale=[4, 2],
            num_layers_per_scale=[1, 1],
            spatial_dims=spatial_dims,
            use_cross_scale_attention=True,
            use_gradient_checkpointing=False,
            rngs=nnx.Rngs(7),
        )
        assert operator.cross_scale_attention is not None

        x = jax.random.normal(jax.random.key(11), input_shape)

        def loss_fn(model: MultiScaleFourierNeuralOperator) -> jax.Array:
            return jnp.mean(model(x) ** 2)

        _, grads = nnx.value_and_grad(loss_fn)(operator)
        gate_grads = grads.cross_scale_attention
        assert float(jnp.linalg.norm(gate_grads.score_proj.kernel[...])) > 0.0
        for proj_grad in gate_grads.scale_projs.values():
            assert float(jnp.linalg.norm(proj_grad.kernel[...])) > 0.0

        # Every nnx.Param leaf in the model receives a strictly positive gradient norm.
        param_grads = nnx.state(grads, nnx.Param)
        for leaf in jax.tree.leaves(param_grads):
            assert float(jnp.linalg.norm(leaf)) > 0.0

        # Zeroing the gate's score projection reverts scale weights to uniform 1 / S,
        # changing predictions whenever scale logits were non-uniform.
        baseline = operator(x)
        score_proj = operator.cross_scale_attention.score_proj
        score_proj.kernel[...] = jnp.zeros_like(score_proj.kernel[...])
        if score_proj.bias is not None:
            score_proj.bias[...] = jnp.zeros_like(score_proj.bias[...])
        ablated = operator(x)
        assert float(jnp.max(jnp.abs(baseline - ablated))) > 0.0

    @pytest.mark.parametrize(
        ("spatial_dims", "input_shape"),
        [
            (1, (2, 2, 32)),
            (2, (2, 2, 16, 16)),
        ],
        ids=["1d", "2d"],
    )
    def test_multi_scale_fno_call_time_rngs_and_eval_mode(
        self,
        spatial_dims: int,
        input_shape: tuple[int, ...],
    ) -> None:
        """Fresh dropout model trains immediately, matches .train(), and becomes deterministic in .eval()."""
        operator = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=16,
            modes_per_scale=[4, 2],
            num_layers_per_scale=[1, 1],
            spatial_dims=spatial_dims,
            use_cross_scale_attention=True,
            dropout_rate=0.25,
            use_gradient_checkpointing=False,
            rngs=nnx.Rngs(params=jax.random.key(3), dropout=jax.random.key(4)),
        )
        x = jax.random.normal(jax.random.key(5), input_shape)

        # Freshly constructed model works before .train() or .eval(), with and without rngs.
        fresh_no_rng = operator(x)
        assert fresh_no_rng.shape == (input_shape[0], 1, *input_shape[2:])
        fresh_a = operator(x, rngs=nnx.Rngs(dropout=jax.random.key(10)))
        fresh_b = operator(x, rngs=nnx.Rngs(dropout=jax.random.key(20)))
        assert float(jnp.max(jnp.abs(fresh_a - fresh_b))) > 0.0

        fresh_det_view = nnx.view(operator, deterministic=True)(x)
        gdef, st = nnx.split(operator)
        merged = nnx.merge(gdef, st)
        assert jnp.array_equal(
            merged(x, rngs=nnx.Rngs(dropout=jax.random.key(10))),
            fresh_a,
        )
        loss_j, _ = nnx.jit(
            nnx.value_and_grad(
                lambda m, z: jnp.mean(m(z, rngs=nnx.Rngs(dropout=jax.random.key(30))) ** 2)
            )
        )(operator, x)
        assert jnp.isfinite(loss_j)

        operator.train()
        train_a = operator(x, rngs=nnx.Rngs(dropout=jax.random.key(10)))
        assert jnp.array_equal(train_a, fresh_a)

        operator.eval()
        eval_a = operator(x)
        eval_b = operator(x)
        assert jnp.array_equal(eval_a, eval_b)
        assert jnp.array_equal(eval_a, fresh_det_view)

    def test_multi_scale_fno_float32_matches_float64_reference(self) -> None:
        """Eval-mode float32 forward pass stays within 30 * kappa * u of float64."""
        x_32 = jax.random.normal(jax.random.key(19), (2, 2, 16, 16), dtype=jnp.float32)
        op_32 = MultiScaleFourierNeuralOperator(
            in_channels=2,
            out_channels=1,
            hidden_channels=8,
            modes_per_scale=[4, 2],
            num_layers_per_scale=[1, 1],
            spatial_dims=2,
            use_cross_scale_attention=True,
            use_gradient_checkpointing=False,
            rngs=nnx.Rngs(23),
        )
        op_32.eval()
        # Score IEEE binary32 (u = 2^-24) rather than GPU TF32 tensor-core matmuls (u = 2^-11).
        with jax.default_matmul_precision("float32"):
            out_32 = np.asarray(op_32(x_32))

        graphdef, state_32 = nnx.split(op_32)
        with jax.enable_x64(True):
            state_64 = jax.tree.map(
                lambda leaf: (
                    leaf.astype(jnp.float64)
                    if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
                    else leaf
                ),
                state_32,
            )
            x_64 = jnp.asarray(np.asarray(x_32), dtype=jnp.float64)

            def eval_fn(inp: jax.Array, params: nnx.State) -> jax.Array:
                model = nnx.merge(graphdef, params)
                return model(inp).reshape(-1)

            ref_64 = eval_fn(x_64, state_64)

            # Verify production ScaleAttentionGate computes float64 softmax weights under x64
            # matching an explicit concatenated float64 softmax reference.
            prod_model_64 = nnx.merge(graphdef, state_64)
            gate_64 = prod_model_64.cross_scale_attention
            assert gate_64 is not None
            rng_np = np.random.default_rng(29)
            s0 = jnp.asarray(0.2 * rng_np.standard_normal((2, 8, 8, 8)), dtype=jnp.float64)
            s1 = jnp.asarray(0.2 * rng_np.standard_normal((2, 8, 8, 8)), dtype=jnp.float64)
            got_w64 = gate_64.weights([s0, s1])
            assert got_w64.dtype == jnp.float64
            h_ref = gate_64.activation(
                gate_64.scale_projs[0](jnp.moveaxis(s0, 1, -1))
                + gate_64.scale_projs[1](jnp.moveaxis(s1, 1, -1))
            )
            ref_w64 = jax.nn.softmax(gate_64.score_proj(h_ref), axis=-1)
            assert_forward_error(
                got_w64,
                ref_w64,
                condition=1.0,
                what="ScaleAttentionGate float64 softmax weights",
            )

            jac_x, jac_p = jax.jacrev(eval_fn, argnums=(0, 1))(x_64, state_64)
            mixed_vec = jnp.abs(jac_x.reshape(ref_64.size, -1)) @ jnp.abs(x_64.reshape(-1))
            for p_leaf, j_leaf in zip(
                jax.tree.leaves(state_64),
                jax.tree.leaves(jac_p),
                strict=True,
            ):
                if isinstance(p_leaf, jax.Array) and jnp.issubdtype(p_leaf.dtype, jnp.floating):
                    mixed_vec = mixed_vec + (
                        jnp.abs(j_leaf.reshape(ref_64.size, -1)) @ jnp.abs(p_leaf.reshape(-1))
                    )
            ref_norm = float(jnp.sum(jnp.abs(ref_64)))
            kappa = max(1.0, float(jnp.sum(mixed_vec)) / max(ref_norm, 1e-30))
            out_64 = np.asarray(ref_64).reshape(out_32.shape)

        assert_forward_error(
            out_32,
            out_64,
            condition=kappa,
            what="MultiScaleFourierNeuralOperator 2D forward",
        )

    def test_multi_scale_fno_scale_attention_improves_multiscale_regime_fit(self) -> None:
        """A/B training: per-position softmax scale attention beats attention-off across paired seeds."""

        def make_regime_batch(
            seed: int, n_samples: int = 32, grid: int = 64
        ) -> tuple[jax.Array, jax.Array]:
            rng = np.random.default_rng(seed)
            x_grid = np.linspace(0.0, 2.0 * np.pi, grid, endpoint=False)[None, :]
            a_low = rng.uniform(0.5, 1.5, (n_samples, 1))
            a_high = rng.uniform(0.5, 1.5, (n_samples, 1))
            phi_low = rng.uniform(0.0, 2.0 * np.pi, (n_samples, 1))
            phi_high = rng.uniform(0.0, 2.0 * np.pi, (n_samples, 1))
            center = rng.uniform(0.5 * np.pi, 1.5 * np.pi, (n_samples, 1))
            regime = 1.0 / (1.0 + np.exp(-6.0 * (x_grid - center)))
            low_mode = a_low * np.sin(2.0 * x_grid + phi_low)
            high_mode = a_high * np.sin(12.0 * x_grid + phi_high)
            inp = np.stack([low_mode + high_mode, regime], axis=1).astype(np.float32)
            tgt = ((1.0 - regime) * low_mode + regime * high_mode)[:, None, :].astype(np.float32)
            return jnp.asarray(inp), jnp.asarray(tgt)

        x_train, y_train = make_regime_batch(100)
        x_val, y_val = make_regime_batch(200)

        @nnx.jit
        def train_step(
            m: MultiScaleFourierNeuralOperator,
            opt: nnx.Optimizer,
            xb: jax.Array,
            yb: jax.Array,
        ) -> jax.Array:
            loss, grads = nnx.value_and_grad(lambda net: jnp.mean((net(xb) - yb) ** 2))(m)
            opt.update(m, grads)
            return loss

        def train_and_eval(*, use_attention: bool, seed: int) -> float:
            model = MultiScaleFourierNeuralOperator(
                in_channels=2,
                out_channels=1,
                hidden_channels=16,
                modes_per_scale=[16, 4, 2],
                num_layers_per_scale=[1, 1, 1],
                spatial_dims=1,
                use_cross_scale_attention=use_attention,
                use_gradient_checkpointing=False,
                rngs=nnx.Rngs(seed),
            )
            optimizer = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
            for _ in range(100):
                _ = train_step(model, optimizer, x_train, y_train)
            model.eval()
            return float(jnp.mean((model(x_val) - y_val) ** 2))

        mse_off = [train_and_eval(use_attention=False, seed=s) for s in range(5)]
        mse_on = [train_and_eval(use_attention=True, seed=s) for s in range(5)]
        for s, (off_val, on_val) in enumerate(zip(mse_off, mse_on, strict=True)):
            assert on_val < off_val, f"seed {s}: mse_on={on_val:.6f} >= mse_off={off_val:.6f}"

    def test_multi_scale_fno_2d_variable_coefficient_elliptic_pde_without_regime_channel(
        self,
    ) -> None:
        """2D elliptic PDE -div(a grad u) + u = f ((log a, f) -> u, no regime indicator) wins 5/5 at 100 and 400 steps."""

        def make_elliptic_batch(
            seed: int, n_samples: int = 32, grid: int = 16
        ) -> tuple[jax.Array, jax.Array]:
            rng = np.random.default_rng(seed)
            coords = np.linspace(0.0, 2.0 * np.pi, grid, endpoint=False)
            xx, yy = np.meshgrid(coords, coords, indexing="ij")
            dx = 2.0 * np.pi / grid
            n_dof = grid * grid
            idx = np.arange(n_dof).reshape(grid, grid)
            inps = []
            tgts = []
            for _ in range(n_samples):
                p1, p2 = rng.uniform(0.0, 2.0 * np.pi, 2)
                log_a = 1.6 * np.sin(xx + p1) * np.cos(yy + p2)
                a_field = np.exp(log_a)
                rhs_f = rng.uniform(0.6, 1.4) * np.sin(xx + rng.uniform(0.0, 2.0 * np.pi)) * np.cos(
                    yy + rng.uniform(0.0, 2.0 * np.pi)
                ) + rng.uniform(0.8, 1.6) * np.sin(
                    5.0 * xx + rng.uniform(0.0, 2.0 * np.pi)
                ) * np.sin(5.0 * yy + rng.uniform(0.0, 2.0 * np.pi))
                ax_p = 0.5 * (a_field + np.roll(a_field, -1, axis=0))
                ax_m = np.roll(ax_p, 1, axis=0)
                ay_p = 0.5 * (a_field + np.roll(a_field, -1, axis=1))
                ay_m = np.roll(ay_p, 1, axis=1)
                mat = np.zeros((n_dof, n_dof), dtype=np.float64)
                mat[idx, idx] = 1.0 + (ax_p + ax_m + ay_p + ay_m) / (dx * dx)
                mat[idx, np.roll(idx, -1, axis=0)] -= ax_p / (dx * dx)
                mat[idx, np.roll(idx, 1, axis=0)] -= ax_m / (dx * dx)
                mat[idx, np.roll(idx, -1, axis=1)] -= ay_p / (dx * dx)
                mat[idx, np.roll(idx, 1, axis=1)] -= ay_m / (dx * dx)
                u_field = np.linalg.solve(mat, rhs_f.reshape(-1)).reshape(grid, grid)
                inps.append(np.stack([log_a, rhs_f], axis=0))
                tgts.append(u_field[None, :, :])
            return (
                jnp.asarray(np.stack(inps, dtype=np.float32)),
                jnp.asarray(np.stack(tgts, dtype=np.float32)),
            )

        x_train, y_train = make_elliptic_batch(101, n_samples=48, grid=16)
        x_val, y_val = make_elliptic_batch(202, n_samples=32, grid=16)

        @nnx.jit
        def step_2d(
            m: MultiScaleFourierNeuralOperator,
            opt: nnx.Optimizer,
            xb: jax.Array,
            yb: jax.Array,
        ) -> jax.Array:
            loss, grads = nnx.value_and_grad(lambda net: jnp.mean((net(xb) - yb) ** 2))(m)
            opt.update(m, grads)
            return loss

        def fit_2d_checkpoints(*, use_attention: bool, seed: int) -> tuple[float, float]:
            model = MultiScaleFourierNeuralOperator(
                in_channels=2,
                out_channels=1,
                hidden_channels=16,
                modes_per_scale=[8, 3, 1],
                num_layers_per_scale=[1, 1, 1],
                spatial_dims=2,
                use_cross_scale_attention=use_attention,
                use_gradient_checkpointing=False,
                rngs=nnx.Rngs(seed),
            )
            optimizer = nnx.Optimizer(model, optax.adam(2e-3), wrt=nnx.Param)
            for _ in range(100):
                _ = step_2d(model, optimizer, x_train, y_train)
            model.eval()
            mse_100 = float(jnp.mean((model(x_val) - y_val) ** 2))
            model.train()
            for _ in range(300):
                _ = step_2d(model, optimizer, x_train, y_train)
            model.eval()
            mse_400 = float(jnp.mean((model(x_val) - y_val) ** 2))
            return mse_100, mse_400

        zero_baseline = float(jnp.mean(y_val**2))
        results_off = [fit_2d_checkpoints(use_attention=False, seed=s) for s in range(5)]
        results_on = [fit_2d_checkpoints(use_attention=True, seed=s) for s in range(5)]
        for s, ((off_100, off_400), (on_100, on_400)) in enumerate(
            zip(results_off, results_on, strict=True)
        ):
            assert on_100 < off_100, f"seed {s} @100: mse_on={on_100:.6f} >= mse_off={off_100:.6f}"
            assert on_400 < off_400, f"seed {s} @400: mse_on={on_400:.6f} >= mse_off={off_400:.6f}"
            assert on_400 < 0.05 * zero_baseline
