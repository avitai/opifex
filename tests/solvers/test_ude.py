"""Tests for Universal Differential Equation (UDE) Solver.

TDD tests for the UDE framework that combines known physics with
neural network residual terms, integrated via diffrax.

Reference: Rackauckas et al. 2020 — "Universal Differential Equations
for Scientific Machine Learning"
Diffrax API: ODETerm, diffeqsolve, PIDController, Tsit5/Dopri5
"""

import dataclasses
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.analysis import scaling_fit
from flax import nnx

import opifex.solvers.ude as ude_mod
from opifex.core.solver import (
    DirectAdjoint,
    ForwardMode,
    RecursiveCheckpointAdjoint,
)
from opifex.core.solver.status import is_successful, Status
from opifex.solvers.ude import (
    create_ude,
    NeuralODE,
    tsit5_solve,
    UDEConfig,
    UDESolver,
)


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


def _assert_tsit5_butcher_order_conditions() -> None:
    """Verify Tsitouras (2011) 7-stage 5(4) Butcher tableau order conditions to stages*||A||_inf*u."""
    a_mat = np.zeros((7, 7), dtype=np.float64)
    rows = (
        ude_mod._TSIT5_A2,
        ude_mod._TSIT5_A3,
        ude_mod._TSIT5_A4,
        ude_mod._TSIT5_A5,
        ude_mod._TSIT5_A6,
        ude_mod._TSIT5_B_SOL,
    )
    for idx, row in enumerate(rows, start=1):
        a_mat[idx, : len(row)] = np.asarray(row, dtype=np.float64)
    b_sol = np.zeros(7, dtype=np.float64)
    b_sol[:6] = np.asarray(ude_mod._TSIT5_B_SOL, dtype=np.float64)
    b_err = np.asarray(ude_mod._TSIT5_B_ERR, dtype=np.float64)
    c_vec = np.array([0.0, *ude_mod._TSIT5_C], dtype=np.float64)

    u_64 = 0.5 * float(np.finfo(np.float64).eps)
    # Reynolds et al. (2023, ACM Trans. Math. Softw. 49(3)) Butcher order-condition ceiling:
    # stages * ||A||_inf * u.
    bound = 7.0 * float(np.linalg.norm(a_mat, np.inf)) * u_64
    assert float(np.max(np.abs(a_mat.sum(axis=1) - c_vec))) <= bound

    ac = a_mat @ c_vec
    ac2 = a_mat @ (c_vec**2)
    ac3 = a_mat @ (c_vec**3)
    aac = a_mat @ ac
    aac2 = a_mat @ ac2
    aaac = a_mat @ aac
    ac_c_ac = a_mat @ (c_vec * ac)
    fifth_order_residuals = (
        float(b_sol.sum() - 1.0),
        float(b_sol @ c_vec - 1.0 / 2.0),
        float(b_sol @ (c_vec**2) - 1.0 / 3.0),
        float(b_sol @ ac - 1.0 / 6.0),
        float(b_sol @ (c_vec**3) - 1.0 / 4.0),
        float(b_sol @ (c_vec * ac) - 1.0 / 8.0),
        float(b_sol @ ac2 - 1.0 / 12.0),
        float(b_sol @ aac - 1.0 / 24.0),
        float(b_sol @ (c_vec**4) - 1.0 / 5.0),
        float(b_sol @ ((c_vec**2) * ac) - 1.0 / 10.0),
        float(b_sol @ (ac**2) - 1.0 / 20.0),
        float(b_sol @ (c_vec * ac2) - 1.0 / 15.0),
        float(b_sol @ ac3 - 1.0 / 20.0),
        float(b_sol @ (c_vec * aac) - 1.0 / 30.0),
        float(b_sol @ ac_c_ac - 1.0 / 40.0),
        float(b_sol @ aac2 - 1.0 / 60.0),
        float(b_sol @ aaac - 1.0 / 120.0),
    )
    assert max(abs(r) for r in fifth_order_residuals) <= bound

    embedded_fourth_order_residuals = (
        float(b_err.sum()),
        float(b_err @ c_vec),
        float(b_err @ (c_vec**2)),
        float(b_err @ ac),
        float(b_err @ (c_vec**3)),
        float(b_err @ (c_vec * ac)),
        float(b_err @ ac2),
        float(b_err @ aac),
    )
    assert max(abs(r) for r in embedded_fourth_order_residuals) <= bound
    assert abs(float(b_err @ (c_vec**4))) > 1e-4


def _tsit5_accepted_steps_64(
    rhs_fn_64: Callable[[jax.Array, jax.Array], jax.Array],
    y0_64: jax.Array | np.ndarray,
    t0: float,
    t1: float,
    cfg: UDEConfig,
) -> np.ndarray:
    """Record the exact accepted time grid of a float64 adaptive Tsit5 integration."""
    with jax.enable_x64(True):
        t_c = jnp.float64(t0)
        t_end = jnp.float64(t1)
        y_c = jnp.asarray(y0_64, dtype=jnp.float64)
        f_c = rhs_fn_64(t_c, y_c)
        dt_c = jnp.float64(cfg.dt0)
        at_dtmin = jnp.asarray(False)
        accepted = [float(t0)]
        for _ in range(cfg.max_steps):
            rem = t_end - t_c
            hitting_end = bool(dt_c >= rem * (1.0 - 10.0 * float(jnp.finfo(jnp.float64).eps)))
            step_dt = rem if hitting_end else dt_c
            t_cand = t_end if hitting_end else t_c + step_dt
            y_cand, f7, y_err, _ = ude_mod._tsit5_single_step(
                rhs_fn_64,
                t_c,
                y_c,
                f_c,
                step_dt,
            )
            accept, factor = ude_mod._i_controller_adapt_step(
                y_c, y_cand, y_err, at_dtmin, rtol=cfg.rtol, atol=cfg.atol
            )
            if bool(accept):
                t_c, y_c, f_c = t_cand, y_cand, f7
                accepted.append(float(t_c))
                if hitting_end:
                    break
            dt_c = jnp.abs(step_dt) * factor
        return np.asarray(accepted, dtype=np.float64)


def _tsit5_propagated_defect_and_control(
    rhs_fn_32: Callable[[jax.Array, jax.Array], jax.Array],
    rhs_fn_64: Callable[[jax.Array, jax.Array], jax.Array],
    y0_32: jax.Array,
    y0_64: jax.Array | np.ndarray,
    t_steps_64: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Propagate per-step float32 Tsit5 defects via float64 JVP tangent maps + positive control."""
    n_steps = len(t_steps_64) - 1
    dim = int(y0_64.shape[0])
    t0_np = t_steps_64[:-1]
    dt_np = np.diff(t_steps_64)

    with jax.enable_x64(True):
        eye_64 = jnp.eye(dim, dtype=jnp.float64)
        t0_64 = jnp.asarray(t0_np, dtype=jnp.float64)
        dt_64 = jnp.asarray(dt_np, dtype=jnp.float64)
        y_init_64 = jnp.asarray(y0_64, dtype=jnp.float64)

        def step_64(t_s: jax.Array, dt_s: jax.Array, y_s: jax.Array) -> jax.Array:
            f1 = rhs_fn_64(t_s, y_s)
            return ude_mod._tsit5_single_step(rhs_fn_64, t_s, y_s, f1, dt_s)[0]

        def rollout_64() -> tuple[jax.Array, jax.Array]:
            _, ys_next = jax.lax.scan(
                lambda y_c, pair: (step_64(pair[0], pair[1], y_c), step_64(pair[0], pair[1], y_c)),
                y_init_64,
                (t0_64, dt_64),
            )
            ys_prev = jnp.concatenate([y_init_64[None, :], ys_next[:-1]], axis=0)
            jacs = jax.vmap(
                lambda t_s, dt_s, y_s: jax.vmap(
                    lambda e: jax.jvp(lambda z: step_64(t_s, dt_s, z), (y_s,), (e,))[1],
                    out_axes=1,
                )(eye_64)
            )(t0_64, dt_64, ys_prev)
            return ys_prev, jnp.concatenate([ys_next, jacs.reshape(n_steps, -1)], axis=-1)

        ys_prev_64, packed_64 = jax.jit(rollout_64)()
        ys_next_64 = np.asarray(packed_64[:, :dim])
        j_mats = np.asarray(packed_64[:, dim:]).reshape(n_steps, dim, dim)

    with jax.enable_x64(False):
        t0_32 = jnp.asarray(t0_np, dtype=jnp.float32)
        dt_32 = jnp.asarray(dt_np, dtype=jnp.float32)
        ys_prev_32 = jnp.asarray(np.asarray(ys_prev_64), dtype=jnp.float32)
        y_init_32 = jnp.asarray(y0_32, dtype=jnp.float32)

        def step_32(t_s: jax.Array, dt_s: jax.Array, y_s: jax.Array) -> jax.Array:
            f1 = rhs_fn_32(t_s, y_s)
            return ude_mod._tsit5_single_step(rhs_fn_32, t_s, y_s, f1, dt_s)[0]

        next_32 = np.asarray(jax.jit(jax.vmap(step_32))(t0_32, dt_32, ys_prev_32), dtype=np.float64)

        def pert_rollout_32() -> jax.Array:
            def body(
                y_c: jax.Array, item: tuple[jax.Array, jax.Array, jax.Array]
            ) -> tuple[jax.Array, None]:
                idx, t_s, dt_s = item
                nxt = step_32(t_s, dt_s, y_c)
                nxt = jnp.where(idx == n_steps // 2, nxt + jnp.full_like(nxt, 5e-2), nxt)
                return nxt, None

            fin, _ = jax.lax.scan(body, y_init_32, (jnp.arange(n_steps), t0_32, dt_32))
            return fin

        perturbed_end_32 = np.asarray(jax.jit(pert_rollout_32)(), dtype=np.float64)

    defects = next_32 - ys_next_64
    g_mat = np.eye(dim, dtype=np.float64)
    bound = 0.0
    for idx in range(n_steps - 1, -1, -1):
        bound += float(np.linalg.norm(g_mat, 1)) * float(np.linalg.norm(defects[idx], 1))
        g_mat = g_mat @ j_mats[idx]
    delta_0 = np.asarray(y0_32, dtype=np.float64) - np.asarray(y0_64, dtype=np.float64)
    bound += float(np.linalg.norm(g_mat, 1)) * float(np.linalg.norm(delta_0, 1))
    return ys_next_64[-1], bound, perturbed_end_32


@pytest.fixture
def rngs():
    return nnx.Rngs(0)


# =========================================================================
# UDEConfig Tests
# =========================================================================


class TestUDEConfig:
    """Test UDE configuration."""

    def test_default_config(self):
        """Default config should have sensible values."""
        config = UDEConfig()
        assert config.dt0 == 0.01
        assert config.rtol == 1e-5
        assert config.atol == 1e-5
        assert config.max_steps == 4096

    def test_config_frozen(self):
        """Config should be immutable."""
        config = UDEConfig()
        with pytest.raises(AttributeError):
            config.dt0 = 0.1  # type: ignore[misc]

    def test_custom_config(self):
        """Custom values should be accepted."""
        config = UDEConfig(dt0=0.001, rtol=1e-8, atol=1e-8, max_steps=16384)
        assert config.dt0 == 0.001
        assert config.rtol == 1e-8


# =========================================================================
# NeuralODE Tests
# =========================================================================


class TestNeuralODE:
    """Test NeuralODE wrapper that uses diffrax.diffeqsolve."""

    def test_init(self, rngs):
        """NeuralODE should initialize with a neural network."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        assert node.state_dim == 2

    def test_vector_field_signature(self, rngs):
        """vector_field(t, y, args) should return same shape as y."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y = jnp.ones(2)
        dy = node.vector_field(0.0, y, None)
        assert dy.shape == y.shape

    def test_solve_shape(self, rngs):
        """solve should return trajectory of correct shape."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 10)
        trajectory = node.solve(y0, ts)
        assert trajectory.shape == (10, 2)

    def test_solve_finite(self, rngs):
        """Solve output should be finite."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 5)
        trajectory = node.solve(y0, ts)
        assert jnp.all(jnp.isfinite(trajectory))

    def test_jit_compatible(self, rngs):
        """NeuralODE solve should be JIT-compatible."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 5)

        @nnx.jit
        def solve_fn(model, y0, ts):
            return model.solve(y0, ts)

        result = solve_fn(node, y0, ts)
        assert result.shape == (5, 2)
        assert jnp.all(jnp.isfinite(result))

    def test_gradient_flow(self, rngs):
        """Gradients should flow through diffrax solve."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 5)

        @nnx.jit
        def loss_fn(model):
            traj = model.solve(y0, ts)
            return jnp.mean(traj**2)

        grad_fn = nnx.grad(loss_fn)
        grads = grad_fn(node)
        # Check that at least some gradients are nonzero
        grad_leaves = jax.tree.leaves(grads)
        has_nonzero = any(jnp.any(g != 0) for g in grad_leaves if hasattr(g, "__len__"))
        assert has_nonzero


# =========================================================================
# UDESolver Tests
# =========================================================================


class TestUDESolver:
    """Test the UDE solver combining known dynamics + neural residual."""

    def test_init(self, rngs):
        """UDESolver should initialize with known dynamics and neural net."""

        def known_dynamics(t, y):
            return -y  # Simple decay

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        assert solver.state_dim == 2

    def test_vector_field_combines(self, rngs):
        """vector_field should return known(t,y) + neural(y)."""

        def known_dynamics(t, y):
            return jnp.ones_like(y)  # Constant drift

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        y = jnp.ones(2)
        dy = solver.vector_field(0.0, y, None)
        assert dy.shape == (2,)

        # It should be known + neural, not just one of them
        known_part = known_dynamics(0.0, y)
        neural_part = net(y[None, :])[0]
        expected = known_part + neural_part
        assert jnp.allclose(dy, expected, atol=1e-6)

    def test_solve_shape(self, rngs):
        """UDE solve should return trajectory."""

        def known_dynamics(t, y):
            return -0.1 * y

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 0.5])
        ts = jnp.linspace(0.0, 1.0, 10)
        traj = solver.solve(y0, ts)
        assert traj.shape == (10, 2)

    def test_zero_neural_matches_known(self, rngs):
        """With zero neural weights, UDE should approximate known ODE.

        Reference: This is the key UDE correctness check — when NN = 0,
        the solution should match the pure known dynamics.
        """

        def exponential_decay(t, y):
            return -y  # Exact solution: y(t) = y0 * exp(-t)

        # Create a network with zero output
        net = nnx.Linear(2, 2, rngs=rngs)
        # Zero out the weights and bias
        net.kernel = nnx.Param(jnp.zeros_like(net.kernel[...]))
        assert net.bias is not None  # nnx.Linear has a bias by default
        net.bias = nnx.Param(jnp.zeros_like(net.bias[...]))

        solver = UDESolver(
            known_dynamics_fn=exponential_decay,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 2.0])
        ts = jnp.linspace(0.0, 1.0, 20)
        traj = solver.solve(y0, ts)

        # Compare with exact solution
        exact = y0[None, :] * jnp.exp(-ts[:, None])
        assert jnp.allclose(traj, exact, atol=1e-3), f"Max error: {jnp.max(jnp.abs(traj - exact))}"

    def test_trajectory_loss_scalar(self, rngs):
        """trajectory_loss should return scalar MSE."""

        def known_dynamics(t, y):
            return -y

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 0.5])
        t_obs = jnp.linspace(0.0, 1.0, 5)
        y_obs = jnp.ones((5, 2))  # Target observations
        loss = solver.trajectory_loss(y0, t_obs, y_obs)
        assert loss.shape == ()
        assert jnp.isfinite(loss)

    def test_trajectory_loss_gradient(self, rngs):
        """Gradients should flow through trajectory_loss."""

        def known_dynamics(t, y):
            return -y

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 0.5])
        t_obs = jnp.linspace(0.0, 1.0, 5)
        y_obs = jnp.ones((5, 2))

        @nnx.jit
        def loss_fn(model):
            return model.trajectory_loss(y0, t_obs, y_obs)

        grad_fn = nnx.grad(loss_fn)
        grads = grad_fn(solver)
        grad_leaves = jax.tree.leaves(grads)
        has_nonzero = any(jnp.any(g != 0) for g in grad_leaves if hasattr(g, "__len__"))
        assert has_nonzero

    def test_jit_compatible(self, rngs):
        """UDESolver.solve should be JIT compatible."""

        def known_dynamics(t, y):
            return -y

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )

        @nnx.jit
        def solve_jit(model, y0, ts):
            return model.solve(y0, ts)

        y0 = jnp.array([1.0, 0.5])
        ts = jnp.linspace(0.0, 1.0, 5)
        result = solve_jit(solver, y0, ts)
        assert result.shape == (5, 2)

    def test_deterministic(self, rngs):
        """Same inputs should give same outputs."""

        def known_dynamics(t, y):
            return -y

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 0.5])
        ts = jnp.linspace(0.0, 1.0, 5)

        traj1 = solver.solve(y0, ts)
        traj2 = solver.solve(y0, ts)
        assert jnp.allclose(traj1, traj2)

    def test_custom_config(self, rngs):
        """UDESolver should accept custom config."""

        def known_dynamics(t, y):
            return -y

        config = UDEConfig(dt0=0.005, rtol=1e-8, atol=1e-8)
        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            config=config,
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 0.5])
        ts = jnp.linspace(0.0, 1.0, 5)
        traj = solver.solve(y0, ts)
        assert jnp.all(jnp.isfinite(traj))

    def test_higher_dim(self, rngs):
        """UDE should work with higher-dimensional state."""

        def lorenz(t, y):
            sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
            return jnp.array(
                [
                    sigma * (y[1] - y[0]),
                    y[0] * (rho - y[2]) - y[1],
                    y[0] * y[1] - beta * y[2],
                ]
            )

        net = nnx.Linear(3, 3, rngs=rngs)
        net.kernel = nnx.Param(jnp.zeros_like(net.kernel[...]))
        assert net.bias is not None  # nnx.Linear has a bias by default
        net.bias = nnx.Param(jnp.zeros_like(net.bias[...]))

        solver = UDESolver(
            known_dynamics_fn=lorenz,
            neural_residual=net,
            state_dim=3,
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 1.0, 1.0])
        ts = jnp.linspace(0.0, 0.1, 5)
        traj = solver.solve(y0, ts)
        assert traj.shape == (5, 3)
        assert jnp.all(jnp.isfinite(traj))


# =========================================================================
# Factory Function Tests
# =========================================================================


class TestCreateUDE:
    """Test the create_ude factory function."""

    def test_factory_creates_solver(self, rngs):
        """Factory should create a working UDESolver."""

        def known_dynamics(t, y):
            return -y

        solver = create_ude(
            known_dynamics_fn=known_dynamics,
            state_dim=2,
            hidden_dims=[16, 16],
            rngs=rngs,
        )
        assert isinstance(solver, UDESolver)

    def test_factory_solve(self, rngs):
        """Factory-created UDE should solve."""

        def known_dynamics(t, y):
            return -y

        solver = create_ude(
            known_dynamics_fn=known_dynamics,
            state_dim=2,
            hidden_dims=[16, 16],
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 0.5])
        ts = jnp.linspace(0.0, 1.0, 5)
        traj = solver.solve(y0, ts)
        assert traj.shape == (5, 2)

    def test_factory_custom_config(self, rngs):
        """Factory should accept custom config."""

        def known_dynamics(t, y):
            return -y

        config = UDEConfig(dt0=0.005)
        solver = create_ude(
            known_dynamics_fn=known_dynamics,
            state_dim=2,
            hidden_dims=[16],
            config=config,
            rngs=rngs,
        )
        assert solver.config.dt0 == 0.005


"""Tests for Universal Differential Equation (UDE) Solver."""


# The loop primitives a solve can lower to: scans for DirectAdjoint, while loops otherwise.
_LOOP_PRIMITIVES = frozenset({"scan", "while"})


def _ntimes_shapes(vars_seq: object, n_times: int) -> set[tuple[int, ...]]:
    """Shapes of the variables whose leading axis has length ``n_times``."""
    return {
        shape
        for var in vars_seq  # type: ignore[attr-defined]
        if (shape := getattr(getattr(var, "aval", None), "shape", ())) and shape[0] == n_times
    }


def _loop_ntimes_shapes(
    closed_jaxpr: object, n_times: int, in_loop: bool = False
) -> tuple[set[tuple[int, ...]], set[tuple[int, ...]]]:
    """``n_times``-leading shapes in loop carries, and in any equation inside a loop body."""
    carry_shapes: set[tuple[int, ...]] = set()
    eqn_shapes: set[tuple[int, ...]] = set()
    core = getattr(closed_jaxpr, "jaxpr", closed_jaxpr)
    for eqn in getattr(core, "eqns", ()):
        is_loop = eqn.primitive.name in _LOOP_PRIMITIVES
        if is_loop:
            carry_shapes |= _ntimes_shapes(eqn.outvars, n_times)
        if in_loop:
            eqn_shapes |= _ntimes_shapes([*eqn.invars, *eqn.outvars], n_times)
        for val in eqn.params.values():
            for item in val if isinstance(val, tuple | list) else (val,):
                if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
                    c_sub, e_sub = _loop_ntimes_shapes(item, n_times, in_loop or is_loop)
                    carry_shapes |= c_sub
                    eqn_shapes |= e_sub
    return carry_shapes, eqn_shapes


class TestStepLoopControlsAndAnalyticalBounds:
    """Verify vmapped early exit, dense-save jaxpr structure, step controls, and convergence."""

    @pytest.mark.parametrize(
        "adjoint",
        [RecursiveCheckpointAdjoint(), DirectAdjoint(), ForwardMode()],
        ids=["recursive_checkpoint", "direct", "forward"],
    )
    def test_saved_outputs_carry_y0_derivative_once(
        self, adjoint: RecursiveCheckpointAdjoint | DirectAdjoint | ForwardMode
    ) -> None:
        """d/dy0 of sum(W * ys) for y' = -k y is sum_i W_i exp(-k t_i), the saves at t0 included.

        Each save the loop writes carries y0's derivative once: a save slot holds a value for
        differentiation only from its write, never also from the buffer it overwrote.
        """
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            rates = jnp.array([0.5, 1.5], dtype=jnp.float64)
            ts = jnp.array([0.0, 0.4, 0.9, 1.3], dtype=jnp.float64)
            weights = jnp.array(
                [[0.4, -0.3], [-0.5, 0.7], [0.8, -0.6], [1.1, 0.5]], dtype=jnp.float64
            )
            y0 = jnp.array([1.1, -0.6], dtype=jnp.float64)
            cfg = UDEConfig(
                dt0=0.005, rtol=4.0 * u_64, atol=4.0 * u_64, max_steps=4096, adjoint=adjoint
            )

            def loss(y_init: jax.Array) -> jax.Array:
                sol = tsit5_solve(lambda _t, y, _a: -rates * y, y_init, ts, config=cfg)
                return jnp.sum(sol.fields["y"] * weights)

            exact = np.asarray(jnp.sum(weights * jnp.exp(-jnp.outer(ts, rates)), axis=0))
            if isinstance(adjoint, ForwardMode):
                got = np.asarray(jax.jit(jax.jacfwd(loss))(y0))
            else:
                got = np.asarray(jax.jit(jax.grad(loss))(y0))
            # LAPACK dget04: contractive linear ODE sensitivity forward error (1-norm, kappa_1 = 1).
            assert (
                float(np.linalg.norm(got - exact, 1)) / (float(np.linalg.norm(exact, 1)) * u_64)
                < _LAPACK_C
            )

    def test_vmap_early_exit_and_every_adjoint_under_transforms(self) -> None:
        """vmap halts at the slowest lane (<600 RHS calls vs 24577 for max_steps=4096) and
        preserves unbatched values, gradients, and jvp(grad) within ULP rounding."""
        with jax.enable_x64(True):
            ts = jnp.array([0.0, 1.0], dtype=jnp.float64)
            y0 = jnp.array([1.0], dtype=jnp.float64)
            cfg = UDEConfig(dt0=0.01, rtol=1e-8, atol=1e-8, max_steps=4096)
            rates = jnp.array([1.0, 4.0, 16.0, 64.0], dtype=jnp.float64)

            call_box = [0]

            def counted_rhs(_t: jax.Array, y: jax.Array, k: jax.Array) -> jax.Array:
                jax.debug.callback(lambda: call_box.__setitem__(0, call_box[0] + 1))
                return -k * y

            sol_batch = jax.jit(
                jax.vmap(lambda k: tsit5_solve(counted_rhs, y0, ts, config=cfg, args=k))
            )(rates)
            jax.block_until_ready(sol_batch.fields["y"])
            assert bool(jnp.all(is_successful(sol_batch.status)))
            batched_calls = call_box[0]

            call_box[0] = 0
            sol_slowest = jax.jit(lambda k: tsit5_solve(counted_rhs, y0, ts, config=cfg, args=k))(
                rates[-1]
            )
            jax.block_until_ready(sol_slowest.fields["y"])
            slowest_calls = call_box[0]
            # One loop iteration evaluates the body once for the whole batch, and the loop ends
            # when its last lane ends, which is when the slowest lane's own solve ends:
            assert batched_calls == slowest_calls

            def final_y(k: jax.Array) -> jax.Array:
                return tsit5_solve(
                    lambda _t, y, rate: -rate * y,
                    y0,
                    ts,
                    config=cfg,
                    args=k,
                ).fields["y"][-1, 0]

            # The default adjoint's loop is a while loop, which exits early under vmap:
            jaxpr_vmap = jax.make_jaxpr(jax.vmap(final_y))(rates)
            assert "while[" in str(jaxpr_vmap)

            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            cfg_acc = UDEConfig(dt0=0.005, rtol=4.0 * u_64, atol=4.0 * u_64, max_steps=4096)
            rates_acc = jnp.array([0.5, 1.0, 1.5, 2.0], dtype=jnp.float64)

            def final_y_acc(k: jax.Array, config: UDEConfig = cfg_acc) -> jax.Array:
                return tsit5_solve(
                    lambda _t, y, rate: -rate * y,
                    y0,
                    ts,
                    config=config,
                    args=k,
                ).fields["y"][-1, 0]

            forward = dataclasses.replace(cfg_acc, adjoint=ForwardMode())
            direct = dataclasses.replace(cfg_acc, adjoint=DirectAdjoint())

            def final_y_forward(k: jax.Array) -> jax.Array:
                return final_y_acc(k, forward)

            def final_y_direct(k: jax.Array) -> jax.Array:
                return final_y_acc(k, direct)

            exact_vals = np.asarray(jnp.exp(-rates_acc))
            val_norm_1 = float(np.linalg.norm(exact_vals, 1))
            for got_vals in (
                jnp.stack([jax.jit(final_y_acc)(r) for r in rates_acc]),
                jax.jit(jax.vmap(final_y_acc))(rates_acc),
                jax.jit(jax.vmap(jax.vmap(final_y_acc)))(rates_acc.reshape(2, 2)),
            ):
                # LAPACK dget04: contractive scalar ODE forward error (1-norm, kappa_1 = 1).
                assert (
                    float(np.linalg.norm(np.ravel(np.asarray(got_vals)) - exact_vals, 1))
                    / (1.0 * val_norm_1 * u_64)
                    < _LAPACK_C
                )

            exact_grads = np.asarray(-jnp.exp(-rates_acc))
            grad_norm_1 = float(np.linalg.norm(exact_grads, 1))
            for got_grads in (
                jnp.stack([jax.jit(jax.grad(final_y_acc))(r) for r in rates_acc]),
                jax.jit(jax.vmap(jax.grad(final_y_acc)))(rates_acc),
                jax.jit(jax.grad(lambda ks: jnp.sum(jax.vmap(final_y_acc)(ks))))(rates_acc),
                jax.jit(jax.vmap(jax.grad(final_y_direct)))(rates_acc),
                jax.jit(jax.vmap(lambda k: jax.jvp(final_y_forward, (k,), (jnp.ones_like(k),))[1]))(
                    rates_acc
                ),
            ):
                # LAPACK dget04: contractive scalar ODE sensitivity forward error (1-norm, kappa_1 = 1).
                assert (
                    float(np.linalg.norm(np.ravel(np.asarray(got_grads)) - exact_grads, 1))
                    / (1.0 * grad_norm_1 * u_64)
                    < _LAPACK_C
                )

            # Second-order AD needs both modes, so DirectAdjoint; unbatched and vmap(jvp(grad))
            # are each checked against exact e^{-k}:
            pair_rates = jnp.array([0.5, 1.5], dtype=jnp.float64)
            exact_d2 = np.asarray(jnp.exp(-pair_rates))
            d2_norm_1 = float(np.linalg.norm(exact_d2, 1))
            d2_unbatched = jnp.stack(
                [
                    jax.jvp(jax.grad(final_y_direct), (r,), (jnp.float64(1.0),))[1]
                    for r in pair_rates
                ]
            )
            d2_batch = jax.jit(
                jax.vmap(lambda k: jax.jvp(jax.grad(final_y_direct), (k,), (jnp.ones_like(k),))[1])
            )(pair_rates)
            # LAPACK dget04: contractive 2nd-order ODE sensitivity forward error (1-norm, kappa_1 = 1).
            assert (
                float(np.linalg.norm(np.asarray(d2_unbatched) - exact_d2, 1))
                / (1.0 * d2_norm_1 * u_64)
                < _LAPACK_C
            )
            assert (
                float(np.linalg.norm(np.asarray(d2_batch) - exact_d2, 1)) / (1.0 * d2_norm_1 * u_64)
                < _LAPACK_C
            )

    def test_the_loop_instrument_flags_an_ntimes_carry(self) -> None:
        """Positive controls: a scan and a while loop each carrying an (n_times, 7) tensor."""
        n_times = 1024
        buf = jnp.zeros((n_times, 7), dtype=jnp.float32)
        scan_jaxpr = jax.make_jaxpr(
            lambda b: jax.lax.scan(lambda c, _: (c + 1.0, None), b, xs=None, length=4)[0]
        )(buf)
        while_jaxpr = jax.make_jaxpr(
            lambda b: jax.lax.while_loop(
                lambda c: c[1] < 4, lambda c: (c[0] + 1.0, c[1] + 1), (b, 0)
            )[0]
        )(buf)
        for jaxpr in (scan_jaxpr, while_jaxpr):
            carry, eqns = _loop_ntimes_shapes(jaxpr, n_times)
            assert (n_times, 7) in carry
            assert (n_times, 7) in eqns

    def test_in_step_save_cursor_avoids_per_step_ntimes_interpolation_tensors(self) -> None:
        """At n_times=1024, dim=64, no loop carry holds a 1024-leading tensor except
        ys (1024, 64), and loop bodies materialize no (1024, 7) or (1024, 1) tensors."""
        n_times = 1024
        dim = 64
        y0 = jnp.ones(dim, dtype=jnp.float32)
        ts = jnp.linspace(0.0, 1.0, n_times, dtype=jnp.float32)
        cfg = UDEConfig(dt0=0.05, rtol=1e-4, atol=1e-5, max_steps=256)

        fwd_fn = lambda y_in, t_in: tsit5_solve(lambda _t, y, _a: -0.5 * y, y_in, t_in, config=cfg)
        grad_fn = jax.grad(lambda y_in, t_in: jnp.sum(fwd_fn(y_in, t_in).fields["y"]))
        fwd_jaxpr = jax.make_jaxpr(fwd_fn)(y0, ts)
        grad_jaxpr = jax.make_jaxpr(grad_fn)(y0, ts)

        fwd_carry, fwd_eqns = _loop_ntimes_shapes(fwd_jaxpr, n_times)
        grad_carry, grad_eqns = _loop_ntimes_shapes(grad_jaxpr, n_times)
        assert fwd_carry == {(n_times, dim)}
        assert grad_carry == {(n_times, dim)}
        assert fwd_eqns <= {(n_times,), (n_times, dim)}
        assert grad_eqns <= {(n_times,), (n_times, dim)}

        y_shape = jax.ShapeDtypeStruct((dim,), jnp.float32)
        t_shape = jax.ShapeDtypeStruct((n_times,), jnp.float32)
        mem_fwd = jax.jit(fwd_fn).lower(y_shape, t_shape).compile().memory_analysis()
        mem_grad = jax.jit(grad_fn).lower(y_shape, t_shape).compile().memory_analysis()
        assert mem_fwd is not None and mem_fwd.temp_size_in_bytes > 0
        assert mem_grad is not None and mem_grad.temp_size_in_bytes > 0

        # Under vmap, write-once _LoopBuffer pushes select inside single-row scatter so
        # optimized HLO contains zero whole-buffer f32[8,1024,64] select instructions:
        batch_sz = 8
        buf_prefix = f"f32[{batch_sz},{n_times},{dim}]"
        pos_ctrl_hlo = (
            jax.jit(lambda m, a, b: jnp.where(m[:, None, None], a, b))
            .lower(
                jax.ShapeDtypeStruct((batch_sz,), jnp.bool_),
                jax.ShapeDtypeStruct((batch_sz, n_times, dim), jnp.float32),
                jax.ShapeDtypeStruct((batch_sz, n_times, dim), jnp.float32),
            )
            .compile()
            .as_text()
        )
        assert pos_ctrl_hlo is not None
        assert any(
            buf_prefix in ln and "= f32[" in ln and "select(" in ln
            for ln in pos_ctrl_hlo.splitlines()
        )
        vmap_hlo = (
            jax.jit(jax.vmap(lambda y_b: fwd_fn(y_b, ts).fields["y"]))
            .lower(jax.ShapeDtypeStruct((batch_sz, dim), jnp.float32))
            .compile()
            .as_text()
        )
        assert vmap_hlo is not None
        whole_buf_selects = [
            ln for ln in vmap_hlo.splitlines() if f"= {buf_prefix}" in ln and "select(" in ln
        ]
        assert not whole_buf_selects

    def test_step_size_controls_dtmin_and_ulp_spacing_guard(self) -> None:
        """Both dtmin (force_dtmin=False) and 10 * spacing(t) return Status.STEP_TOO_SMALL;
        force_dtmin=True clamps to dtmin and succeeds."""
        with pytest.raises(ValueError, match="dtmin"):
            tsit5_solve(
                lambda _t, y, _a: -y,
                jnp.ones(1),
                jnp.array([0.0, 1.0]),
                config=UDEConfig(dtmin=0.0),
            )
        with pytest.raises(TypeError, match="force_dtmin"):
            tsit5_solve(
                lambda _t, y, _a: -y,
                jnp.ones(1),
                jnp.array([0.0, 1.0]),
                config=UDEConfig(force_dtmin=1),  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="adaptive"):
            tsit5_solve(
                lambda _t, y, _a: -y,
                jnp.ones(1),
                jnp.array([0.0, 1.0]),
                config=UDEConfig(adaptive=1),  # type: ignore[arg-type]
            )

        # 1. dtmin hit with force_dtmin=False -> Status.STEP_TOO_SMALL
        sol_dtmin_halt = tsit5_solve(
            lambda _t, y, _a: -80.0 * y,
            jnp.array([1.0], dtype=jnp.float32),
            jnp.array([0.0, 1.0], dtype=jnp.float32),
            config=UDEConfig(
                dt0=0.1,
                rtol=1e-7,
                atol=1e-9,
                dtmin=0.05,
                force_dtmin=False,
                max_steps=4096,
            ),
        )
        assert int(sol_dtmin_halt.status) == int(Status.STEP_TOO_SMALL)

        # 2. dtmin hit with force_dtmin=True -> clamps step to dtmin and finishes with SUCCESS
        sol_dtmin_force = tsit5_solve(
            lambda _t, y, _a: -10.0 * y,
            jnp.array([1.0], dtype=jnp.float32),
            jnp.array([0.0, 0.5], dtype=jnp.float32),
            config=UDEConfig(
                dt0=0.1,
                rtol=1e-7,
                atol=1e-7,
                dtmin=0.05,
                force_dtmin=True,
                max_steps=4096,
            ),
        )
        assert int(sol_dtmin_force.status) == int(Status.SUCCESS)
        # Span 0.5 with clamped dtmin=0.05 takes ceil(0.5 / 0.05) = 10 clamped steps (+ <= 1 initial):
        assert 1 <= int(sol_dtmin_force.stats["num_steps"]) <= 11

        # Crossing t = 0.125 in float32 raises min_step(t) from 7.45e-8 (< dtmin=1e-7) to
        # 1.49e-7 (> dtmin=1e-7); force_dtmin=True must clear at_dtmin and report STEP_TOO_SMALL.
        cfg_cross = UDEConfig(
            dt0=1e-7, rtol=1e-6, atol=1e-6, dtmin=1e-7, force_dtmin=True, max_steps=500
        )
        sol_cross = tsit5_solve(
            lambda t, _y, _a: jnp.array([1e9 * jnp.cos(1e9 * t)], dtype=jnp.float32),
            jnp.array([0.0], dtype=jnp.float32),
            jnp.array([0.124999, 0.125020], dtype=jnp.float32),
            config=cfg_cross,
        )
        assert int(sol_cross.status) == int(Status.STEP_TOO_SMALL)

        # 3. Finite-time blow-up y' = y^2 over [0, 2] (pole at t = 1) shrinks (1 - t)
        # geometrically by at least safety = 0.9 per accepted step near t -> 1-, reaching
        # min_step = 10 * spacing(1) = 10 * eps in <= ceil(log(1 / (10 * eps)) / log(1 / 0.95)) steps:
        for dtype in (jnp.float32, jnp.float64):
            with jax.enable_x64(dtype == jnp.float64):
                sol_blowup = tsit5_solve(
                    lambda _t, y, _a: y * y,
                    jnp.array([1.0], dtype=dtype),
                    jnp.array([0.0, 2.0], dtype=dtype),
                    config=UDEConfig(dt0=0.1, rtol=1e-6, atol=1e-6, max_steps=4096, dtmin=None),
                )
                eps_dt = float(jnp.finfo(dtype).eps)
                blowup_step_ceil = math.ceil(math.log(1.0 / (10.0 * eps_dt)) / math.log(1.0 / 0.95))
                assert int(sol_blowup.status) == int(Status.STEP_TOO_SMALL)
                assert int(sol_blowup.stats["num_steps"]) < blowup_step_ceil

    def test_tsit5_fixed_step_fifth_order_convergence(self) -> None:
        """Verify Tsit5 Butcher order conditions, Roy (2005) admission, and 5th-order convergence."""
        _assert_tsit5_butcher_order_conditions()
        with jax.enable_x64(True):
            a_mat = jnp.array([[-0.3, -1.2], [1.2, -0.3]], dtype=jnp.float64)
            y0_rot = jnp.array([1.2, -0.5], dtype=jnp.float64)
            w_rot = jnp.array([0.6, -0.9], dtype=jnp.float64)
            ts_query = jnp.linspace(0.0, 1.0, 101, dtype=jnp.float64)
            exact_traj = jax.vmap(lambda t: jax.scipy.linalg.expm(t * a_mat) @ y0_rot)(ts_query)
            exact_grad_a = jax.grad(
                lambda mat: jnp.dot(jax.scipy.linalg.expm(1.0 * mat) @ y0_rot, w_rot)
            )(a_mat)

            def _measure_at_steps(n_steps: int) -> tuple[float, float, float, float]:
                dt = 1.0 / n_steps
                cfg_fixed = UDEConfig(dt0=dt, adaptive=False, max_steps=n_steps + 4)
                sol = tsit5_solve(
                    lambda _t, y, m: m @ y, y0_rot, ts_query, config=cfg_fixed, args=a_mat
                )
                assert int(sol.status) == int(Status.SUCCESS)
                assert int(sol.stats["num_steps"]) == n_steps
                pt_norms = jnp.linalg.norm(sol.fields["y"] - exact_traj, axis=-1)
                grad_a = jax.grad(
                    lambda mat, c=cfg_fixed: jnp.dot(
                        tsit5_solve(
                            lambda _t, y, m: m @ y, y0_rot, ts_query, config=c, args=mat
                        ).fields["y"][-1],
                        w_rot,
                    )
                )(a_mat)
                return (
                    float(jnp.linalg.norm(sol.fields["y"][-1] - exact_traj[-1])),
                    float(jnp.sqrt(jnp.mean(pt_norms * pt_norms))),
                    float(jnp.max(pt_norms)),
                    float(jnp.linalg.norm(grad_a - exact_grad_a)),
                )

            ns_fixed = [8, 16, 32, 64]
            rows = [_measure_at_steps(n) for n in ns_fixed]
            floors = _measure_at_steps(4 * ns_fixed[-1])
            ns_float = [float(n) for n in ns_fixed]
            for metric_idx in range(4):
                errs = [row[metric_idx] for row in rows]
                f_floor = floors[metric_idx]
                # Roy (2005, p. 136) admission: F = e(4 * N_finest) < 0.01 * e(N) at every N used.
                for err_n in errs:
                    assert 100 * f_floor < err_n
                bars = [
                    f"r_{k}={math.log2(errs[k] / errs[k + 1]):.4f}+-"
                    f"{(f_floor / errs[k] + f_floor / errs[k + 1]) / math.log(2.0):.4f}"
                    for k in range(len(errs) - 1)
                ]
                # Empirical acceptance band |slope - 5| < 0.2 has no derived truncation basis
                # (field practice surveyed across Rackauckas & Nie 2017; Kidger 2022; Ranocha et al.
                # 2022; Permann et al. 2020; Balay et al. 2024; Ham et al. 2023; Celik et al. 2008;
                # Rider et al. 2016):
                assert abs((-scaling_fit(ns_float, errs).exponent) - 5.0) < 0.2, ", ".join(bars)

    def test_tsit5_adaptive_tolerance_proportionality_and_float32_contractive_bound(
        self,
    ) -> None:
        """Verify strict monotone adaptive error reduction, work growth, and float32
        propagated per-step defect bound along the float64 accepted step sequence.
        """
        with jax.enable_x64(True):
            a_mat = jnp.array([[-0.3, -1.2], [1.2, -0.3]], dtype=jnp.float64)
            y0_rot = jnp.array([1.2, -0.5], dtype=jnp.float64)
            w_rot = jnp.array([0.6, -0.9], dtype=jnp.float64)
            grid_levels = [1e-4, 1e-6, 1e-8, 1e-10]
            ts_adapt = jnp.linspace(0.0, 5.0, 21, dtype=jnp.float64)
            exact_adapt = jax.vmap(lambda t: jax.scipy.linalg.expm(t * a_mat) @ y0_rot)(ts_adapt)
            exact_grad_adapt = jax.grad(
                lambda mat: jnp.dot(jax.scipy.linalg.expm(5.0 * mat) @ y0_rot, w_rot)
            )(a_mat)
            adapt_val_errs: list[float] = []
            adapt_grad_errs: list[float] = []
            work_counts: list[int] = []

            for lvl in grid_levels:
                cfg_lvl = UDEConfig(dt0=0.05, rtol=lvl, atol=lvl, max_steps=4096)
                sol_lvl = tsit5_solve(
                    lambda _t, y, m: m @ y, y0_rot, ts_adapt, config=cfg_lvl, args=a_mat
                )
                assert int(sol_lvl.status) == int(Status.SUCCESS)
                work_counts.append(max(int(sol_lvl.stats["num_steps"]), 1))
                val_err = float(
                    jnp.max(jnp.linalg.norm(sol_lvl.fields["y"] - exact_adapt, axis=-1))
                )
                adapt_val_errs.append(val_err)
                g_lvl = jax.grad(
                    lambda mat, c=cfg_lvl: jnp.dot(
                        tsit5_solve(
                            lambda _t, y, m: m @ y, y0_rot, ts_adapt, config=c, args=mat
                        ).fields["y"][-1],
                        w_rot,
                    )
                )(a_mat)
                adapt_grad_errs.append(float(jnp.linalg.norm(g_lvl - exact_grad_adapt)))

            for idx in range(len(grid_levels) - 1):
                assert work_counts[idx + 1] > work_counts[idx]
                assert adapt_val_errs[idx + 1] < adapt_val_errs[idx]
                assert adapt_grad_errs[idx + 1] < adapt_grad_errs[idx]

        # Float32 run stepped along the float64 adaptive run's accepted step sequence:
        y0_32 = jnp.array([1.4, -0.9], dtype=jnp.float32)
        t_steps_adapt_64 = _tsit5_accepted_steps_64(
            lambda _t, y: -0.7 * y,
            np.asarray(y0_32, dtype=np.float64),
            0.0,
            5.0,
            UDEConfig(dt0=0.05, rtol=1e-5, atol=1e-5, max_steps=4096),
        )
        cfg_replay = UDEConfig(dt0=10.0, adaptive=False, max_steps=2)

        @jax.jit
        def _replay_steps_32(t0_vec: jax.Array, t1_vec: jax.Array) -> jax.Array:
            def step_fn(
                y_in: jax.Array, pair: tuple[jax.Array, jax.Array]
            ) -> tuple[jax.Array, None]:
                y_nxt = tsit5_solve(
                    lambda _t, y, rate: -rate * y,
                    y_in,
                    jnp.stack([pair[0], pair[1]]),
                    config=cfg_replay,
                    args=jnp.float32(0.7),
                ).fields["y"][-1]
                return y_nxt, None

            return jax.lax.scan(step_fn, y0_32, (t0_vec, t1_vec))[0]

        y_curr_32 = _replay_steps_32(
            jnp.asarray(t_steps_adapt_64[:-1], dtype=jnp.float32),
            jnp.asarray(t_steps_adapt_64[1:], dtype=jnp.float32),
        )
        ref_end_64, adapt_defect, adapt_pert = _tsit5_propagated_defect_and_control(
            lambda _t, y: -jnp.float32(0.7) * y,
            lambda _t, y: -0.7 * y,
            y0_32,
            np.asarray(y0_32, dtype=np.float64),
            t_steps_adapt_64,
        )
        assert (
            float(np.linalg.norm(np.asarray(y_curr_32, dtype=np.float64) - ref_end_64, 1))
            <= _LAPACK_C * adapt_defect
        )
        assert float(np.linalg.norm(adapt_pert - ref_end_64, 1)) > _LAPACK_C * adapt_defect
