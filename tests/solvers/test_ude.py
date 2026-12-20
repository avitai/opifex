"""Tests for Universal Differential Equation (UDE) and pure-JAX Tsit5 ODE solver.

TDD tests for the UDE framework that combines known physics with neural network
residual terms, integrated via pure-JAX adaptive 7-stage FSAL Tsitouras (2011)
Runge-Kutta with 4th-degree continuous-extension dense output and ``jax.checkpoint``.

Reference: Rackauckas et al. 2020 — "Universal Differential Equations
for Scientific Machine Learning"
"""

import dataclasses
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.analysis import scaling_fit
from flax import nnx
from substrax.solver import is_successful, Status
from substrax.testing import TraceCounter
from substrax.testing.gradients import check_input_gradients, check_parameter_gradients
from substrax.testing.nnx_conformance import Case, CHECKS, module_classes
from tests.core.solver._import_isolation import assert_allowed_imports
from tests.fields.staggered_support import gradient_versus_central_difference

import opifex.solvers as solvers_pkg
import opifex.solvers.ude as ude_mod
from opifex.capabilities import UQ_CAPABILITIES
from opifex.core.solver import (
    DirectAdjoint,
    ForwardMode,
    RecursiveCheckpointAdjoint,
)
from opifex.core.solver.solution import Solution
from opifex.solvers import SOLVER_CAPABILITIES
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
        """Default config exposes standard step-control tolerances and step limit."""
        config = UDEConfig()
        assert config.dt0 == 0.01
        assert config.rtol == 1e-5
        assert config.atol == 1e-5
        assert config.max_steps == 4096
        assert config.dtmin is None
        assert config.force_dtmin is True
        assert config.adaptive is True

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
    """Test NeuralODE wrapper integrated with pure-JAX adaptive Tsit5."""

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
        """solve should return a Solution carrying trajectory of correct shape."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        assert not hasattr(node, "solve_with_status")
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 10)
        sol = node.solve(y0, ts)
        assert isinstance(sol, Solution)
        assert bool(is_successful(sol.status))
        assert sol.fields["y"].shape == (10, 2)

    def test_solve_finite(self, rngs):
        """Solve output should be finite."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 5)
        sol = node.solve(y0, ts)
        assert jnp.all(jnp.isfinite(sol.fields["y"]))

    def test_jit_compatible(self, rngs):
        """NeuralODE solve should be JIT-compatible and return Solution PyTree."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 5)

        @nnx.jit
        def solve_fn(model, y0, ts):
            return model.solve(y0, ts)

        result = solve_fn(node, y0, ts)
        assert isinstance(result, Solution)
        assert result.fields["y"].shape == (5, 2)
        assert jnp.all(jnp.isfinite(result.fields["y"]))

    def test_gradient_flow(self, rngs):
        """Gradients should flow through pure-JAX Tsit5 solve."""
        net = nnx.Linear(2, 2, rngs=rngs)
        node = NeuralODE(net=net, state_dim=2, rngs=rngs)
        y0 = jnp.array([1.0, 0.0])
        ts = jnp.linspace(0.0, 1.0, 5)

        @nnx.jit
        def loss_fn(model):
            traj = model.solve(y0, ts).fields["y"]
            return jnp.mean(traj**2)

        grad_fn = nnx.grad(loss_fn)
        grads = grad_fn(node)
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
        """UDE solve should return Solution carrying trajectory."""

        def known_dynamics(t, y):
            return -0.1 * y

        net = nnx.Linear(2, 2, rngs=rngs)
        solver = UDESolver(
            known_dynamics_fn=known_dynamics,
            neural_residual=net,
            state_dim=2,
            rngs=rngs,
        )
        assert not hasattr(solver, "solve_with_status")
        y0 = jnp.array([1.0, 0.5])
        ts = jnp.linspace(0.0, 1.0, 10)
        sol = solver.solve(y0, ts)
        assert isinstance(sol, Solution)
        assert bool(is_successful(sol.status))
        assert sol.fields["y"].shape == (10, 2)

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

        dt_fixed = 0.025
        solver = UDESolver(
            known_dynamics_fn=exponential_decay,
            neural_residual=net,
            state_dim=2,
            config=UDEConfig(dt0=dt_fixed, adaptive=False, max_steps=512),
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 2.0], dtype=jnp.float32)
        ts = jnp.linspace(0.0, 1.0, 21, dtype=jnp.float32)
        sol = solver.solve(y0, ts)
        traj = sol.fields["y"]

        t_steps_64 = np.linspace(0.0, 1.0, 41, dtype=np.float64)
        ref_end_64, defect_bound, perturbed_end_32 = _tsit5_propagated_defect_and_control(
            lambda _t, y: -y,
            lambda _t, y: -y,
            y0,
            np.asarray(y0, dtype=np.float64),
            t_steps_64,
        )
        # Propagated per-step defect bound: ||y32_N - y64_N||_1 <= 30 * sum_n ||G_(N<-n)||_1 ||delta_n||_1.
        assert (
            float(np.linalg.norm(np.asarray(traj[-1], dtype=np.float64) - ref_end_64, 1))
            <= _LAPACK_C * defect_bound
        )
        assert float(np.linalg.norm(perturbed_end_32 - ref_end_64, 1)) > _LAPACK_C * defect_bound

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
        assert isinstance(result, Solution)
        assert result.fields["y"].shape == (5, 2)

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

        traj1 = solver.solve(y0, ts).fields["y"]
        traj2 = solver.solve(y0, ts).fields["y"]
        # Calling the same deterministic UDESolver instance (fixed Linear weights, no stochastic
        # layers) twice eagerly on identical (y0, ts) runs the identical compiled step sequence.
        assert jnp.array_equal(traj1, traj2)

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
        traj = solver.solve(y0, ts).fields["y"]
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
        traj = solver.solve(y0, ts).fields["y"]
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
        traj = solver.solve(y0, ts).fields["y"]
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


class TestPureJaxTsit5Contracts:
    """Pure-JAX Tsit5 accuracy, transform, capability, and 3-group FD parity tests."""

    def test_solver_module_import_isolation_and_exports(self) -> None:
        """Module imports only declared JAX/Flax/Opifex foundations and exports unified symbols."""
        allowed_roots = {
            "__future__",
            "collections",
            "dataclasses",
            "flax",
            "jax",
            "jaxtyping",
            "math",
            "opifex",
            "substrax",
            "typing",
        }
        assert_allowed_imports(ude_mod, allowed_roots)
        for key in ("solver:NeuralODE", "solver:UDESolver"):
            assert key in SOLVER_CAPABILITIES
            assert key in UQ_CAPABILITIES
        for symbol in (
            "InitialValueProblem",
            "Kvaerno3",
            "LevenbergMarquardt",
            "NeuralODE",
            "NonlinearLeastSquaresProblem",
            "Rodas4",
            "Ros34PW2",
            "UDEConfig",
            "UDESolver",
            "create_ude",
            "levenberg_marquardt",
            "solve_stiff_ode",
            "tsit5_solve",
        ):
            assert hasattr(solvers_pkg, symbol)

    def test_validation_status_mode_guard_and_vector_field_dispatch(self, rngs: nnx.Rngs) -> None:
        """Invalid configs/modes fail fast, budget exhaustion surfaces MAX_ITERS/NaN,
        and subclass vector_field overrides are dispatched."""
        with pytest.raises(ValueError, match="max_steps"):
            tsit5_solve(
                lambda _t, y, _a: -y,
                jnp.ones(2),
                jnp.linspace(0.0, 1.0, 3),
                config=UDEConfig(max_steps=0),
            )
        with pytest.raises(ValueError, match="strictly positive"):
            tsit5_solve(
                lambda _t, y, _a: -y,
                jnp.ones(2),
                jnp.linspace(0.0, 1.0, 3),
                config=UDEConfig(dt0=0.0),
            )
        with pytest.raises(ValueError, match="non-empty 1-D"):
            tsit5_solve(lambda _t, y, _a: -y, jnp.ones(2), jnp.zeros((2, 2)))

        solver = create_ude(
            known_dynamics_fn=lambda _t, y: -y,
            state_dim=2,
            hidden_dims=[8],
            rngs=rngs,
        )
        y0 = jnp.array([1.0, 0.5], dtype=jnp.float32)
        ts = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float32)
        sol_ok = solver.solve(y0, ts)
        assert int(sol_ok.status) == int(Status.SUCCESS)
        assert bool(sol_ok.is_converged)
        assert int(sol_ok.stats["num_steps"]) > 0

        # max_steps=8 on y' = -y over [0, 5] with dt0=0.01 exhausts budget -> MAX_ITERS & NaN loss
        decay_net = nnx.Linear(2, 2, use_bias=False, rngs=rngs)
        decay_net.kernel = nnx.Param(-jnp.eye(2, dtype=jnp.float32))
        zero_net = nnx.Linear(2, 2, rngs=rngs)
        zero_net.kernel = nnx.Param(jnp.zeros_like(zero_net.kernel[...]))
        assert zero_net.bias is not None  # nnx.Linear has a bias by default
        zero_net.bias = nnx.Param(jnp.zeros_like(zero_net.bias[...]))
        starved_node = NeuralODE(
            net=decay_net, state_dim=2, config=UDEConfig(dt0=0.01, max_steps=8), rngs=rngs
        )
        starved_ude = UDESolver(
            known_dynamics_fn=lambda _t, y: -y,
            neural_residual=zero_net,
            state_dim=2,
            config=UDEConfig(dt0=0.01, max_steps=8),
            rngs=rngs,
        )
        ts_long = jnp.linspace(0.0, 5.0, 6, dtype=jnp.float32)
        sol_starved = starved_ude.solve(y0, ts_long)
        assert not bool(is_successful(sol_starved.status))
        assert int(sol_starved.status) == int(Status.MAX_ITERS)
        assert not bool(is_successful(starved_node.solve(y0, ts_long).status))
        loss_starved = starved_ude.trajectory_loss(
            y0, ts_long, jnp.zeros((6, 2), dtype=jnp.float32)
        )
        assert bool(jnp.isnan(loss_starved))

        sol_nan = tsit5_solve(
            lambda _t, y, _a: -y,
            jnp.array([jnp.nan, 1.0]),
            ts,
        )
        assert int(sol_nan.status) == int(Status.NONFINITE)

        with pytest.raises(ValueError, match="1-D state vector"):
            tsit5_solve(lambda _t, y, _a: -y, jnp.ones((3, 2)), ts)
        with pytest.raises(ValueError, match="monotonically"):
            tsit5_solve(lambda _t, y, _a: -y, y0, jnp.array([0.0, 1.0, 0.5]))

    def test_traced_nonmonotone_ts_initial_failure_and_zero_span_grad(self) -> None:
        """Traced non-monotone ts returns Status.INITIAL_FAILURE and NaN under jit/jit(vmap)."""
        y0 = jnp.array([1.0, 0.5], dtype=jnp.float32)
        jitted_ts = jax.jit(lambda t_grid: tsit5_solve(lambda _t, y, _a: -y, y0, t_grid))
        bad_traced = jitted_ts(jnp.array([0.0, 1.0, 0.5], dtype=jnp.float32))
        assert int(bad_traced.status) == int(Status.INITIAL_FAILURE)
        assert not bool(is_successful(bad_traced.status))
        assert bool(jnp.all(jnp.isnan(bad_traced.fields["y"])))
        assert int(bad_traced.stats["num_steps"]) == 0

        batch_ts = jnp.array([[0.0, 0.5, 1.0], [0.0, 1.0, 0.5], [1.0, 0.5, 0.0]], dtype=jnp.float32)
        batched_ts_sol = jax.jit(
            jax.vmap(lambda t_grid: tsit5_solve(lambda _t, y, _a: -y, y0, t_grid))
        )(batch_ts)
        assert int(batched_ts_sol.status[0]) == int(Status.SUCCESS)
        assert int(batched_ts_sol.status[1]) == int(Status.INITIAL_FAILURE)
        assert int(batched_ts_sol.status[2]) == int(Status.SUCCESS)
        assert bool(jnp.all(jnp.isfinite(batched_ts_sol.fields["y"][0])))
        assert bool(jnp.all(jnp.isnan(batched_ts_sol.fields["y"][1])))
        assert bool(jnp.all(jnp.isfinite(batched_ts_sol.fields["y"][2])))

        # Zero-span t1 == t0 preserves dy(t1)/dt1 |_{t1=t0} = f(t0, y0)
        grad_t1 = jax.grad(
            lambda t_end: jnp.sum(
                tsit5_solve(
                    lambda _t, y, _a: -2.0 * y,
                    jnp.array([1.5, -0.5], dtype=jnp.float32),
                    jnp.stack([jnp.float32(0.5), t_end]),
                ).fields["y"][-1]
            )
        )(jnp.float32(0.5))
        # Zero-span t1 == t0 preserves dy(t1)/dt1 |_{t1=t0} = f(t0, y0) = -2.0. Mixed condition of
        # the exact quantity g(y0, t0, t1) = sum_j -2 y0_j exp(-2 (t1 - t0)) at t1 = t0 = 0.5: its
        # parts are 4 (y0), 2 (t0) and 2 (t1) against |g| = 2, so kappa = 4 (Gohberg & Koltracht
        # 1993, Eq. 2.7). The Tsit5 weights b_i are constants of the method, not inputs: kappa
        # depends on the problem, not on the algorithm (Beltrán, Noferini & Vannieuwenhoven 2024,
        # Theorem 5.11).
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        with jax.enable_x64(True):
            z_in = (jnp.array([1.5, -0.5], dtype=jnp.float64), jnp.float64(0.5), jnp.float64(0.5))
            z_grads = jax.grad(
                lambda y_init, t_a, t_b: jnp.sum(-2.0 * y_init * jnp.exp(-2.0 * (t_b - t_a))),
                argnums=(0, 1, 2),
            )(*z_in)
            kappa_zero_span = max(
                1.0,
                sum(
                    float(jnp.sum(jnp.abs(g) * jnp.abs(x)))
                    for g, x in zip(z_grads, z_in, strict=True)
                )
                / 2.0,
            )
        zero_span_ratio = abs(float(np.asarray(grad_t1, dtype=np.float64)) - (-2.0)) / (
            kappa_zero_span * 2.0 * u_32
        )
        assert zero_span_ratio < _LAPACK_C

        sol_piecewise = tsit5_solve(
            lambda t, y, _a: jnp.where(t < 0.2, jnp.ones_like(y), -y),
            jnp.array([0.5, -0.25], dtype=jnp.float32),
            jnp.linspace(0.0, 1.0, 6, dtype=jnp.float32),
        )
        assert int(sol_piecewise.status) == int(Status.SUCCESS)

    def test_dropout_and_batchnorm_mode_validation_and_subclass_dispatch(
        self, rngs: nnx.Rngs
    ) -> None:
        """Dropout(0.2) and BatchNorm in .train() raise ValueError; .eval() and
        subclass vector_field overrides succeed and differentiate cleanly."""
        y0 = jnp.array([1.0, 0.5], dtype=jnp.float32)
        t_short = jnp.linspace(0.0, 0.2, 4, dtype=jnp.float32)

        class _DropoutVecField(nnx.Module):
            def __init__(self, r: nnx.Rngs) -> None:
                self.lin = nnx.Linear(2, 2, rngs=r)
                self.drop = nnx.Dropout(0.2, rngs=r)

            def __call__(self, x: jax.Array) -> jax.Array:
                return self.lin(self.drop(x))

        drop_node = NeuralODE(
            net=_DropoutVecField(nnx.Rngs(params=3, dropout=4)), state_dim=2, rngs=rngs
        )
        drop_node.train()
        with pytest.raises(ValueError, match="deterministic"):
            drop_node.solve(y0, t_short)
        drop_node.eval()
        sol_drop = drop_node.solve(y0, t_short)
        assert bool(is_successful(sol_drop.status))
        drop_grads = nnx.grad(lambda m: jnp.sum(m.solve(y0, t_short).fields["y"] ** 2))(drop_node)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(drop_grads))

        class _BatchNormVecField(nnx.Module):
            def __init__(self, r: nnx.Rngs) -> None:
                self.lin = nnx.Linear(2, 2, rngs=r)
                self.bn = nnx.BatchNorm(2, rngs=r)

            def __call__(self, x: jax.Array) -> jax.Array:
                return self.lin(self.bn(x))

        bn_ude = UDESolver(
            known_dynamics_fn=lambda _t, y: -0.2 * y,
            neural_residual=_BatchNormVecField(nnx.Rngs(params=5)),
            state_dim=2,
            rngs=rngs,
        )
        bn_ude.train()
        with pytest.raises(ValueError, match="use_running_average"):
            bn_ude.solve(y0, t_short)
        bn_ude.eval()
        assert bool(is_successful(bn_ude.solve(y0, t_short).status))

        # Subclass overriding vector_field is dispatched by solve()
        class _ScaledNeuralODE(NeuralODE):
            def vector_field(
                self, t: float | jax.Array, y: jax.Array, args: object = None
            ) -> jax.Array:
                return 3.0 * super().vector_field(t, y, args)

        base_lin = nnx.Linear(2, 2, rngs=nnx.Rngs(9))
        sub_node = _ScaledNeuralODE(
            net=base_lin, state_dim=2, config=UDEConfig(dt0=0.01, adaptive=False), rngs=rngs
        )
        plain_node = NeuralODE(
            net=base_lin, state_dim=2, config=UDEConfig(dt0=0.03, adaptive=False), rngs=rngs
        )
        sol_sub = sub_node.solve(y0, jnp.array([0.0, 0.2], dtype=jnp.float32))
        sol_plain_3x = plain_node.solve(y0, jnp.array([0.0, 0.6], dtype=jnp.float32))
        k32 = base_lin.kernel[...]
        b32 = base_lin.bias[...] if base_lin.bias is not None else jnp.zeros(2, dtype=jnp.float32)
        with jax.enable_x64(True):
            y0_64 = y0.astype(jnp.float64)
            k64 = k32.astype(jnp.float64)
            b64 = b32.astype(jnp.float64)
        ref_sub_64, sub_defect, sub_pert = _tsit5_propagated_defect_and_control(
            lambda _t, y: jnp.float32(3.0) * (y @ k32 + b32),
            lambda _t, y: 3.0 * (y @ k64 + b64),
            y0,
            y0_64,
            np.linspace(0.0, 0.2, 21, dtype=np.float64),
        )
        ref_plain_64, plain_defect, plain_pert = _tsit5_propagated_defect_and_control(
            lambda _t, y: y @ k32 + b32,
            lambda _t, y: y @ k64 + b64,
            y0,
            y0_64,
            np.linspace(0.0, 0.6, 21, dtype=np.float64),
        )
        # Propagated per-step defect bound + perturbed-step positive controls:
        assert (
            float(
                np.linalg.norm(
                    np.asarray(sol_sub.fields["y"][-1], dtype=np.float64) - ref_sub_64, 1
                )
            )
            <= _LAPACK_C * sub_defect
        )
        assert float(np.linalg.norm(sub_pert - ref_sub_64, 1)) > _LAPACK_C * sub_defect
        assert (
            float(
                np.linalg.norm(
                    np.asarray(sol_plain_3x.fields["y"][-1], dtype=np.float64) - ref_plain_64, 1
                )
            )
            <= _LAPACK_C * plain_defect
        )
        assert float(np.linalg.norm(plain_pert - ref_plain_64, 1)) > _LAPACK_C * plain_defect

    def test_single_trace_jit_and_vmap_over_initial_states(self) -> None:
        """tsit5_solve compiles in a single trace under jit(vmap)."""
        ts = jnp.linspace(0.0, 1.0, 8, dtype=jnp.float32)
        cfg = UDEConfig(dt0=0.05, rtol=1e-5, atol=1e-6, max_steps=256)

        def run_one(y0: jax.Array) -> jax.Array:
            return tsit5_solve(
                lambda t, y, _a: -y * (1.0 + 0.1 * jnp.sin(t)), y0, ts, config=cfg
            ).fields["y"]

        counter = TraceCounter()
        batched_fn = jax.jit(counter.wrap(jax.vmap(run_one)))
        batch_a = jnp.stack([jnp.array([1.0, 0.5]), jnp.array([0.2, -0.8]), jnp.array([2.0, 1.5])])
        batch_b = batch_a * 0.75

        with counter.expect(new_traces=1):
            out_a = batched_fn(batch_a)
        with counter.expect(new_traces=0):
            out_b = batched_fn(batch_b)
        assert out_a.shape == (3, 8, 2)
        assert out_b.shape == (3, 8, 2)
        assert bool(jnp.all(jnp.isfinite(out_b)))

    def test_float64_fifth_order_accuracy_and_backward_integration(self) -> None:
        """Float64 integration preserves dtype and reaches working-precision forward error."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            y0 = jnp.array([1.25, -0.75], dtype=jnp.float64)
            ts_fwd = jnp.linspace(0.0, 1.5, 16, dtype=jnp.float64)
            cfg = UDEConfig(dt0=0.005, rtol=4.0 * u_64, atol=4.0 * u_64, max_steps=4096)
            sol_fwd = tsit5_solve(lambda _t, y, _a: -y, y0, ts_fwd, config=cfg)
            exact_fwd = np.ravel(np.asarray(y0[None, :] * jnp.exp(-ts_fwd[:, None])))
            assert sol_fwd.fields["y"].dtype == jnp.float64
            # LAPACK dget04: contractive flow forward error (1-norm, kappa_1 = 1, no size factor).
            fwd_ratio = float(
                np.linalg.norm(np.ravel(np.asarray(sol_fwd.fields["y"])) - exact_fwd, 1)
            ) / (float(np.linalg.norm(exact_fwd, 1)) * u_64)
            assert fwd_ratio < _LAPACK_C

            # Backward integration of y' = -y over [1, 0] has condition factor kappa_1 = e^1.
            ts_bwd = jnp.linspace(1.0, 0.0, 11, dtype=jnp.float64)
            sol_bwd = tsit5_solve(lambda _t, y, _a: -y, y0, ts_bwd, config=cfg)
            exact_bwd = np.ravel(np.asarray(y0[None, :] * jnp.exp(-(ts_bwd[:, None] - 1.0))))
            # LAPACK dget04: backward-flow forward error (1-norm, kappa_1 = e, no size factor).
            bwd_ratio = float(
                np.linalg.norm(np.ravel(np.asarray(sol_bwd.fields["y"])) - exact_bwd, 1)
            ) / (math.e * float(np.linalg.norm(exact_bwd, 1)) * u_64)
            assert bwd_ratio < _LAPACK_C

            # Non-uniform ts & multiple save points inside the initial accepted RK step [0, 0.005]
            # on pure quadrature y' = [cos(t), -sin(t)] (unit state-transition condition kappa_1 = 1).
            cfg_cos = UDEConfig(dt0=0.005, rtol=4.0 * u_64, atol=4.0 * u_64, max_steps=4096)
            ts_multi_in_step = jnp.array(
                [0.0, 0.0005, 0.001, 0.002, 0.003, 0.004, 0.0045, 0.55, 1.10],
                dtype=jnp.float64,
            )
            sol_cos = tsit5_solve(
                lambda t, _y, _a: jnp.array([jnp.cos(t), -jnp.sin(t)], dtype=jnp.float64),
                jnp.array([0.0, 1.0], dtype=jnp.float64),
                ts_multi_in_step,
                config=cfg_cos,
            )
            exact_cos = np.ravel(
                np.asarray(
                    jnp.stack([jnp.sin(ts_multi_in_step), jnp.cos(ts_multi_in_step)], axis=-1)
                )
            )
            # LAPACK dget04: quadrature forward error (1-norm, kappa_1 = 1, no size factor).
            cos_ratio = float(
                np.linalg.norm(np.ravel(np.asarray(sol_cos.fields["y"])) - exact_cos, 1)
            ) / (float(np.linalg.norm(exact_cos, 1)) * u_64)
            assert cos_ratio < _LAPACK_C

    def test_three_group_y0_params_teval_central_finite_difference_parity(self) -> None:
        """3-group (y0, params, t_eval) float64 AD exhibits order-2 central-difference convergence."""
        with jax.enable_x64(True):
            y0 = jnp.array([1.1, -0.6], dtype=jnp.float64)
            w1 = jnp.array([[0.25, -0.15, 0.1], [-0.2, 0.3, -0.1]], dtype=jnp.float64)
            b1 = jnp.array([0.05, -0.04, 0.03], dtype=jnp.float64)
            w2 = jnp.array([[0.2, -0.1], [-0.15, 0.25], [0.1, 0.12]], dtype=jnp.float64)
            b2 = jnp.array([0.02, -0.03], dtype=jnp.float64)
            t_eval = jnp.array([0.25, 0.55, 0.90, 1.25], dtype=jnp.float64)
            obs_weights = jnp.array(
                [[0.4, -0.3], [-0.5, 0.7], [0.8, -0.6], [1.1, 0.5]],
                dtype=jnp.float64,
            )
            cfg = UDEConfig(dt0=0.01, rtol=1e-13, atol=1e-15, max_steps=4096)

            def ude_rhs(
                t: jax.Array,
                y: jax.Array,
                net_params: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> jax.Array:
                p_w1, p_b1, p_w2, p_b2 = net_params
                known = jnp.stack(
                    [
                        -0.6 * y[0] * (1.0 + 0.2 * jnp.sin(t)) + 0.15 * y[1],
                        -0.4 * y[1] + 0.1 * jnp.cos(t) * y[0],
                    ]
                )
                residual = jnp.tanh(y @ p_w1 + p_b1) @ p_w2 + p_b2
                return known + 0.2 * residual

            def loss_three_groups(inputs: tuple[jax.Array, ...]) -> jax.Array:
                y_in, p_w1, p_b1, p_w2, p_b2, ts_in = inputs
                sol = tsit5_solve(
                    ude_rhs,
                    y_in,
                    ts_in,
                    config=cfg,
                    args=(p_w1, p_b1, p_w2, p_b2),
                )
                return jnp.sum(sol.fields["y"] * obs_weights)

            all_inputs = (y0, w1, b1, w2, b2, t_eval)
            grads = jax.grad(loss_three_groups)(all_inputs)
            assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

            # Roy (2005, p. 136) admission: for p = 2 central FD, (1/4)^2 = 1/16 > 0.01 whereas
            # h_finest / 16 gives (1/16)^2 = 1/256 < 0.01 while subtraction rounding O(u/h) is
            # nondecreasing in 1/h; empirical Richardson band 1.9 <= r <= 2.15 has no derived
            # truncation basis (field practice surveyed across Rackauckas & Nie 2017; Kidger 2022;
            # Ranocha et al. 2022; Permann et al. 2020; Balay et al. 2024; Ham et al. 2023;
            # Celik et al. 2008; Rider et al. 2016).
            hs_all = [1.6e-2, 8e-3]
            gaps_all = [
                gradient_versus_central_difference(loss_three_groups, all_inputs, step=h, seed=37)
                for h in hs_all
            ]
            f_all = gradient_versus_central_difference(
                loss_three_groups, all_inputs, step=hs_all[-1] / 16.0, seed=37
            )
            for gap_h in gaps_all:
                assert 100 * f_all < gap_h
            r_all = math.log2(gaps_all[0] / gaps_all[1])
            bar_all = (f_all / gaps_all[0] + f_all / gaps_all[1]) / math.log(2.0)
            assert 1.9 <= r_all <= 2.15, f"r_all={r_all:.4f}+-{bar_all:.4f}"

            def _central_teval(delta_t: float) -> jax.Array:
                return jnp.stack(
                    [
                        (
                            loss_three_groups((y0, w1, b1, w2, b2, t_eval.at[idx].add(delta_t)))
                            - loss_three_groups((y0, w1, b1, w2, b2, t_eval.at[idx].add(-delta_t)))
                        )
                        / (2.0 * delta_t)
                        for idx in range(t_eval.shape[0])
                    ]
                )

            errs_teval = [float(jnp.max(jnp.abs(grads[-1] - _central_teval(h)))) for h in hs_all]
            f_teval = float(jnp.max(jnp.abs(grads[-1] - _central_teval(hs_all[-1] / 16.0))))
            for err_h in errs_teval:
                assert 100 * f_teval < err_h
            r_teval = math.log2(errs_teval[0] / errs_teval[1])
            bar_teval = (f_teval / errs_teval[0] + f_teval / errs_teval[1]) / math.log(2.0)
            assert 1.9 <= r_teval <= 2.15, f"r_teval={r_teval:.4f}+-{bar_teval:.4f}"


class TestSubstraxNnxConformanceAndGradients:
    """Verify every concrete nnx.Module in opifex.solvers.ude against substrax contracts."""

    @staticmethod
    def _build_cases() -> dict[str, Case]:
        cfg = UDEConfig(dt0=0.025, rtol=1e-8, atol=1e-10, max_steps=128)

        def _solve_batched(module: NeuralODE | UDESolver, y0_batch: jax.Array) -> jax.Array:
            ts = jnp.linspace(0.0, 0.25, 4, dtype=y0_batch.dtype)
            return jax.vmap(lambda y0: module.solve(y0, ts).fields["y"])(y0_batch)

        return {
            "opifex.solvers.ude._ResidualMLP": Case(
                build=lambda r: ude_mod._ResidualMLP(
                    [nnx.Linear(2, 6, rngs=r), nnx.Linear(6, 2, rngs=r)],
                    jnp.tanh,
                ),
                inputs=lambda k: (jax.random.normal(k, (4, 2)),),
            ),
            "opifex.solvers.ude.NeuralODE": Case(
                build=lambda r: NeuralODE(
                    net=nnx.Linear(2, 2, rngs=r),
                    state_dim=2,
                    config=cfg,
                    rngs=r,
                ),
                inputs=lambda k: (jax.random.normal(k, (3, 2)),),
                call=_solve_batched,
            ),
            "opifex.solvers.ude.UDESolver": Case(
                build=lambda r: create_ude(
                    known_dynamics_fn=lambda t, y: -0.5 * y * (1.0 + 0.1 * jnp.sin(t)),
                    state_dim=2,
                    hidden_dims=[6],
                    config=cfg,
                    activation=jnp.tanh,
                    rngs=r,
                ),
                inputs=lambda k: (jax.random.normal(k, (3, 2)),),
                call=_solve_batched,
            ),
        }

    def test_every_concrete_ude_module_satisfies_all_nnx_conformance_checks(self) -> None:
        """All concrete nnx.Module classes in opifex.solvers.ude satisfy substrax CHECKS."""
        cases = self._build_cases()
        assert set(cases) == set(module_classes(ude_mod))
        for qualname, case in cases.items():
            for check_name, (check_fn, applies) in CHECKS.items():
                if applies(case):
                    check_fn(case)
                else:
                    # No UDE module applies dropout, keeps BatchStat or draws samples, so these
                    # are the only checks a case may not owe; a sampling case would owe
                    # output_follows_key in place of eval_deterministic.
                    assert check_name in {
                        "train_dropout_varies",
                        "batch_stats",
                        "output_follows_key",
                    }, qualname

    @pytest.mark.parametrize(
        ("adjoint", "modes"),
        [
            (DirectAdjoint(), ("fwd", "rev")),
            (RecursiveCheckpointAdjoint(), ("rev",)),
            (ForwardMode(), ("fwd",)),
        ],
        ids=["direct", "recursive_checkpoint", "forward"],
    )
    def test_fwd_and_rev_directional_fd_gradients_including_float32_closures(
        self,
        rngs: nnx.Rngs,
        adjoint: RecursiveCheckpointAdjoint | DirectAdjoint | ForwardMode,
        modes: tuple[str, ...],
    ) -> None:
        """Parameter and input gradients match 1e-6 float64 FD in each mode the adjoint supports."""
        cfg = UDEConfig(dt0=0.025, rtol=1e-9, atol=1e-11, max_steps=128, adjoint=adjoint)
        y0_f32 = jnp.array([1.0, -0.5], dtype=jnp.float32)
        t_obs_f32 = jnp.linspace(0.0, 0.25, 4, dtype=jnp.float32)
        y_obs_f32 = jnp.array(
            [[1.0, -0.5], [0.9, -0.4], [0.8, -0.35], [0.7, -0.3]],
            dtype=jnp.float32,
        )

        node = NeuralODE(net=nnx.Linear(2, 2, rngs=rngs), state_dim=2, config=cfg, rngs=rngs)
        ude = create_ude(
            known_dynamics_fn=lambda t, y: -0.4 * y + 0.1 * jnp.cos(t),
            state_dim=2,
            hidden_dims=[6],
            config=cfg,
            activation=jnp.tanh,
            rngs=rngs,
        )

        check_parameter_gradients(
            node,
            lambda m: jnp.mean((m.solve(y0_f32, t_obs_f32).fields["y"] - y_obs_f32) ** 2),
            modes=modes,
        )
        check_input_gradients(
            node,
            lambda m, y0: jnp.sum(jnp.sin(m.solve(y0, t_obs_f32).fields["y"])),
            y0_f32,
            modes=modes,
        )

        check_parameter_gradients(
            ude,
            lambda m: m.trajectory_loss(y0_f32, t_obs_f32, y_obs_f32),
            modes=modes,
        )
        check_input_gradients(
            ude,
            lambda m, y0: m.trajectory_loss(y0, t_obs_f32, y_obs_f32),
            y0_f32,
            modes=modes,
        )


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


def _while_body_whole_buf_selects(hlo_text: str, buf_prefix: str) -> list[str]:
    """Return whole-buffer ``select`` lines reachable from any ``while`` loop body."""
    comps: dict[str, list[str]] = {}
    cur: str | None = None
    for ln in hlo_text.splitlines():
        if ln.startswith(("%", "ENTRY ")) and "(" in ln and "{" in ln:
            cur = ln.split("(")[0].removeprefix("ENTRY ").strip()
            comps[cur] = []
        elif cur is not None:
            comps[cur].append(ln)
    worklist: list[str] = []
    for body_lines in comps.values():
        for ln in body_lines:
            if "while(" in ln and "body=" in ln:
                worklist.append(ln.split("body=", 1)[1].split(",", 1)[0].split("}", 1)[0].strip())
    visited: set[str] = set()
    matches: list[str] = []
    while worklist:
        name = worklist.pop()
        if name in visited or name not in comps:
            continue
        visited.add(name)
        for ln in comps[name]:
            if f"= {buf_prefix}" in ln and "select(" in ln:
                matches.append(ln)
            for marker in ("calls=", "body=", "to_apply="):
                if marker in ln:
                    worklist.append(
                        ln.split(marker, 1)[1].split(",", 1)[0].split("}", 1)[0].strip()
                    )
    return matches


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
            if isinstance(adjoint, DirectAdjoint):
                got_eager = np.asarray(jax.grad(loss)(y0))
                assert (
                    float(np.linalg.norm(got_eager - exact, 1))
                    / (float(np.linalg.norm(exact, 1)) * u_64)
                    < _LAPACK_C
                )
            elif isinstance(adjoint, RecursiveCheckpointAdjoint):
                # Tight checkpoint budget forces multi-level recomputation; recorded step
                # decisions keep the recomputed trajectory on the exact forward grid.
                cfg_tight = dataclasses.replace(
                    cfg, adjoint=RecursiveCheckpointAdjoint(checkpoints=10)
                )

                def loss_tight(y_init: jax.Array) -> jax.Array:
                    sol = tsit5_solve(lambda _t, y, _a: -rates * y, y_init, ts, config=cfg_tight)
                    return jnp.sum(sol.fields["y"] * weights)

                got_tight = np.asarray(jax.jit(jax.grad(loss_tight))(y0))
                assert (
                    float(np.linalg.norm(got_tight - exact, 1))
                    / (float(np.linalg.norm(exact, 1)) * u_64)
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
        # optimized HLO inside any while-loop body (including callees) contains zero
        # whole-buffer f32[8,1024,64] select instructions (pre/post-loop ENTRY guards
        # on hoisted closed-over ts are outside the loop):
        batch_sz = 8
        buf_prefix = f"f32[{batch_sz},{n_times},{dim}]"

        def _pos_ctrl_loop(mask: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
            return jax.lax.while_loop(
                lambda s: s[0] < 2,
                lambda s: (s[0] + 1, jnp.where(mask[:, None, None], s[1], b)),
                (jnp.int32(0), a),
            )[1]

        pos_ctrl_hlo = (
            jax.jit(_pos_ctrl_loop)
            .lower(
                jax.ShapeDtypeStruct((batch_sz,), jnp.bool_),
                jax.ShapeDtypeStruct((batch_sz, n_times, dim), jnp.float32),
                jax.ShapeDtypeStruct((batch_sz, n_times, dim), jnp.float32),
            )
            .compile()
            .as_text()
        )
        assert pos_ctrl_hlo is not None
        assert _while_body_whole_buf_selects(pos_ctrl_hlo, buf_prefix)
        vmap_hlo = (
            jax.jit(jax.vmap(lambda y_b: fwd_fn(y_b, ts).fields["y"]))
            .lower(jax.ShapeDtypeStruct((batch_sz, dim), jnp.float32))
            .compile()
            .as_text()
        )
        assert vmap_hlo is not None
        assert not _while_body_whole_buf_selects(vmap_hlo, buf_prefix)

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

    def test_ude_nnx_tree_mode_forward_and_grad_compatibility(self) -> None:
        """NeuralODE and UDESolver execute @nnx.jit, nnx.value_and_grad, and nnx.vmap
        cleanly when NNX_GRAPH_MODE=false and NNX_GRAPH_UPDATES=false."""
        script = (
            "import flax, jax, jax.numpy as jnp\n"
            "from flax import nnx\n"
            "from substrax.solver import is_successful\n"
            "from opifex.solvers.ude import create_ude, NeuralODE, UDEConfig\n"
            "assert flax.config.nnx_graph_mode is False\n"
            "assert flax.config.nnx_graph_updates is False\n"
            "cfg = UDEConfig(dt0=0.05, rtol=1e-5, atol=1e-6, max_steps=128)\n"
            "rngs = nnx.Rngs(0)\n"
            "node = NeuralODE(net=nnx.Linear(2, 2, rngs=rngs), state_dim=2, config=cfg, rngs=rngs)\n"
            "ude = create_ude(lambda _t, y: -0.5 * y, state_dim=2, hidden_dims=[6], config=cfg, rngs=rngs)\n"
            "y0 = jnp.array([1.0, -0.5], dtype=jnp.float32)\n"
            "ts = jnp.linspace(0.0, 0.4, 5, dtype=jnp.float32)\n"
            "y_obs = jnp.zeros((5, 2), dtype=jnp.float32)\n"
            "@nnx.jit\n"
            "def loss_step(m1, m2):\n"
            "    s1 = m1.solve(y0, ts)\n"
            "    return jnp.mean(s1.fields['y'] ** 2) + m2.trajectory_loss(y0, ts, y_obs), s1.status\n"
            "(val, st), (g1, g2) = nnx.value_and_grad(loss_step, argnums=(0, 1), has_aux=True)(node, ude)\n"
            "assert bool(is_successful(st)) and bool(jnp.isfinite(val))\n"
            "assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves((g1, g2)))\n"
            "@nnx.vmap(in_axes=(None, 0))\n"
            "def batch_solve(m, y_b):\n"
            "    return m.solve(y_b, ts).fields['y']\n"
            "batched_y = batch_solve(node, jnp.stack([y0, -y0]))\n"
            "assert batched_y.shape == (2, 5, 2) and bool(jnp.all(jnp.isfinite(batched_y)))\n"
        )
        src_root = str(Path(ude_mod.__file__).resolve().parents[2])
        existing_pypath = os.environ.get("PYTHONPATH", "")
        env = {
            **os.environ,
            "PYTHONPATH": f"{src_root}{os.pathsep}{existing_pypath}"
            if existing_pypath
            else src_root,
            "NNX_GRAPH_MODE": "false",
            "NNX_GRAPH_UPDATES": "false",
        }
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"Tree-mode subprocess failed:\n{proc.stderr}"
