"""Tests for the integrated MetaOptimizer system."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from opifex.core.training.config import MetaOptimizerConfig
from opifex.optimization.meta_optimization.meta_optimizer import MetaOptimizer


@pytest.fixture
def default_config():
    """Standard MetaOptimizerConfig for testing."""
    return MetaOptimizerConfig(
        meta_algorithm="adaptive_lr",
        base_optimizer="adam",
        meta_learning_rate=1e-3,
        performance_tracking=False,
    )


@pytest.fixture
def l2o_config():
    """L2O-enabled MetaOptimizerConfig."""
    return MetaOptimizerConfig(
        meta_algorithm="l2o",
        base_optimizer="adam",
        meta_learning_rate=1e-3,
        performance_tracking=True,
    )


class TestMetaOptimizerInit:
    """Tests for MetaOptimizer initialization."""

    def test_creates_with_default_config(self, default_config):
        """Initializes without errors and matches base cosine annealing schedule."""
        opt = MetaOptimizer(default_config, rngs=nnx.Rngs(0))
        assert opt.current_step == 0
        assert opt.l2o_engine is None
        assert opt.base_optimizer is not None
        assert_forward_error(
            jnp.asarray(opt.learning_rate_schedule(0)),
            np.float64(1e-3),
            condition=1.0,
            what="cosine schedule step 0",
        )
        assert_forward_error(
            jnp.asarray(opt.learning_rate_schedule(50)),
            np.float64(0.5 * (1e-3 + 1e-6)),
            condition=2.0,
            what="cosine schedule midpoint",
        )
        assert_forward_error(
            jnp.asarray(opt.learning_rate_schedule(100)),
            np.float64(1e-6),
            condition=1.0,
            what="cosine schedule step 100",
        )

        # Sub-1e-6 initial learning rate stays flat (alpha = min(1e-6 / lr, 1.0) = 1.0).
        small_cfg = MetaOptimizerConfig(
            meta_algorithm="adaptive_lr",
            base_optimizer="adam",
            meta_learning_rate=1e-8,
            performance_tracking=False,
        )
        small_opt = MetaOptimizer(small_cfg, rngs=nnx.Rngs(1))
        lr_0 = jnp.asarray(small_opt.learning_rate_schedule(0))
        lr_50 = jnp.asarray(small_opt.learning_rate_schedule(50))
        lr_100 = jnp.asarray(small_opt.learning_rate_schedule(100))
        assert_forward_error(lr_0, np.float64(1e-8), condition=1.0, what="flat sub-1e-6 step 0")
        assert bool(jnp.array_equal(lr_50, lr_0))
        assert bool(jnp.array_equal(lr_100, lr_0))

    def test_creates_with_l2o(self, l2o_config):
        """Initializes L2O engine when algorithm is 'l2o'."""
        opt = MetaOptimizer(l2o_config, rngs=nnx.Rngs(0))
        assert opt.l2o_engine is not None
        assert opt.performance_monitor is not None


class TestMetaOptimizerStep:
    """Tests for optimization step."""

    def test_standard_step_updates_params(self, default_config):
        """Standard step produces updated parameters."""
        opt = MetaOptimizer(default_config, rngs=nnx.Rngs(0))
        params = jnp.ones(4)
        opt_state = opt.init_optimizer_state(params)

        loss_fn = lambda p: jnp.sum(p**2)
        new_params, _new_state, info = opt.step(loss_fn, params, opt_state, step=0)

        assert new_params.shape == params.shape
        assert "loss" in info
        assert "gradient_norm" in info
        assert "learning_rate" in info

    def test_l2o_step_updates_params(self, l2o_config):
        """L2O step produces updated parameters."""
        opt = MetaOptimizer(l2o_config, rngs=nnx.Rngs(0))
        params = jnp.ones(4)
        opt_state = opt.init_optimizer_state(params)

        loss_fn = lambda p: jnp.sum(p**2)
        new_params, _new_state, info = opt.step(loss_fn, params, opt_state, step=0)

        assert new_params.shape == params.shape
        assert "meta_gradient_norm" in info

    def test_step_reduces_loss(self, default_config):
        """Multiple steps reduce loss on a simple quadratic."""
        opt = MetaOptimizer(default_config, rngs=nnx.Rngs(0))
        params = jnp.array([5.0, -3.0, 2.0])
        opt_state = opt.init_optimizer_state(params)

        loss_fn = lambda p: jnp.sum(p**2)
        initial_loss = float(loss_fn(params))

        for step_i in range(10):
            params, opt_state, _ = opt.step(loss_fn, params, opt_state, step=step_i)

        final_loss = float(loss_fn(params))
        assert final_loss < initial_loss


class TestWarmStarting:
    """Tests for warm-start parameter retrieval."""

    def test_store_and_retrieve(self, default_config):
        """Stored optimization results can be retrieved."""
        opt = MetaOptimizer(default_config, rngs=nnx.Rngs(0))
        params = jnp.array([1.0, 2.0, 3.0])
        features = jnp.array([0.5, 0.5])

        opt.store_optimization_result(params, features)
        warm_params = opt.get_warm_start_params(features, target_shape=(3,), key=jax.random.key(0))

        assert warm_params.shape == (3,)

    def test_no_history_returns_random(self, default_config):
        """Without stored results, returns random initialization."""
        opt = MetaOptimizer(default_config, rngs=nnx.Rngs(0))
        warm_params = opt.get_warm_start_params(
            jnp.array([1.0]),
            target_shape=(4,),
            key=jax.random.key(0),
        )
        assert warm_params.shape == (4,)


class TestBaseOptimizer:
    """Tests for base optimizer creation."""

    def test_adam_optimizer(self):
        """Adam optimizer is created by default."""
        config = MetaOptimizerConfig(base_optimizer="adam", meta_learning_rate=1e-3)
        opt = MetaOptimizer(config, rngs=nnx.Rngs(0))
        params = jnp.ones(2)
        state = opt.init_optimizer_state(params)
        assert state is not None

    def test_sgd_optimizer(self):
        """SGD optimizer variant works."""
        config = MetaOptimizerConfig(base_optimizer="sgd", meta_learning_rate=0.01)
        opt = MetaOptimizer(config, rngs=nnx.Rngs(0))
        params = jnp.ones(2)
        state = opt.init_optimizer_state(params)
        assert state is not None


class TestQuantumStepScfAcceleration:
    """Tests that scf_acceleration reflects whether the quantum branch ran."""

    def test_scf_acceleration_reflects_quantum_branch(self):
        """``scf_acceleration`` must equal whether the quantum L2O branch ran.

        It reflects ``l2o_engine is not None and l2o_engine.quantum_aware``.
        """
        config = MetaOptimizerConfig(
            meta_algorithm="l2o",
            base_optimizer="adam",
            meta_learning_rate=1e-3,
            quantum_aware=True,
            performance_tracking=False,
        )
        opt = MetaOptimizer(config, rngs=nnx.Rngs(0))

        def energy_fn(x):
            return jnp.sum(x**2)

        coeffs = jnp.ones(3)
        state = opt.init_optimizer_state(coeffs)
        scf_context = {"iteration": 2, "energy_history": jnp.array([1.0, 0.5])}

        _, _, info = opt.quantum_step(energy_fn, coeffs, state, scf_context, step=0)

        expected = bool(opt.l2o_engine is not None and opt.l2o_engine.quantum_aware)
        assert info["scf_acceleration"] == expected
        assert info["scf_acceleration"] is True  # quantum_aware=True -> branch ran
