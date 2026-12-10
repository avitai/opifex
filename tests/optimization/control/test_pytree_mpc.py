"""Tests for PyTree-state differentiable Model Predictive Control."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.compiles import expect_compiles

from opifex.optimization.control.pytree_mpc import (
    PyTreeMPCConfig,
    rollout_pytree_dynamics,
    solve_pytree_mpc,
)


class _StructuredState(NamedTuple):
    """NamedTuple PyTree state verifying non-dict PyTree compatibility."""

    position: jax.Array
    velocity: jax.Array


class _TinyNNXDynamics(nnx.Module):
    """Small NNX dynamics model with dropout for split/merge + view testing."""

    def __init__(self, dim: int, *, rngs: nnx.Rngs) -> None:
        self.layer = nnx.Linear(dim * 2, dim, rngs=rngs)
        self.drop = nnx.Dropout(rate=0.5)

    def __call__(self, state: jax.Array, ctrl: jax.Array) -> jax.Array:
        return state + 0.1 * self.drop(self.layer(jnp.concatenate([state, ctrl], axis=-1)))


def _exact_riccati_lqr_gain(
    a_mat: np.ndarray, b_mat: np.ndarray, q_mat: np.ndarray, r_mat: np.ndarray, horizon: int
) -> tuple[np.ndarray, float]:
    """Solve finite-horizon discrete LQR via backward Riccati recursion.

    Returns ``(K_0, hessian_cond)`` where ``u_0* = -K_0 x_0`` and
    ``hessian_cond`` is the 2-norm condition number of the stacked quadratic
    MPC Hessian over all ``horizon`` controls.
    """
    n, m = b_mat.shape
    p = q_mat.copy()
    k0 = np.zeros((m, n))
    for _ in range(horizon):
        bt_p = b_mat.T @ p
        k = np.linalg.solve(r_mat + bt_p @ b_mat, bt_p @ a_mat)
        p = q_mat + a_mat.T @ p @ (a_mat - b_mat @ k)
        k0 = k

    # Assemble stacked control-to-state map G so H_u = G^T Q_blk G + R_blk.
    g_mat = np.zeros((horizon * n, horizon * m))
    for t in range(horizon):
        for s in range(t + 1):
            g_mat[t * n : (t + 1) * n, s * m : (s + 1) * m] = (
                np.linalg.matrix_power(a_mat, t - s) @ b_mat
            )
    q_blk = np.kron(np.eye(horizon), q_mat)
    r_blk = np.kron(np.eye(horizon), r_mat)
    hess = g_mat.T @ q_blk @ g_mat + r_blk
    return k0, float(np.linalg.cond(hess))


class TestPyTreeMPC:
    """Verify PyTree-state rollouts, multi-step Riccati parity, NNX dynamics, and validation."""

    def test_rollout_pytree_dynamics_matches_manual_dict_evolution(self) -> None:
        """Checkpointed scan rollout supports arbitrary nested PyTree state and controls."""
        init_state = {"u": jnp.array([1.0, -0.5]), "v": jnp.array([0.25])}
        controls = {"f": jnp.array([[0.1, 0.2], [-0.3, 0.4], [0.5, -0.1]])}

        def step(state: dict[str, jax.Array], ctrl: dict[str, jax.Array]) -> dict[str, jax.Array]:
            return {
                "u": state["u"] + 0.5 * ctrl["f"],
                "v": state["v"] + 0.1 * jnp.sum(state["u"]),
            }

        traj = rollout_pytree_dynamics(step, init_state, controls, checkpoint=True)
        assert traj["u"].shape == (4, 2)
        assert traj["v"].shape == (4, 1)

        with jax.enable_x64(True):
            s = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), init_state)
            c64 = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), controls)
            for t in range(3):
                s = step(s, {"f": c64["f"][t]})
            # Linear rollout sensitivity kappa <= (||x_0|| + sum ||ctrl||) / ||x_T||.
            u_kappa = max(
                float(
                    (jnp.linalg.norm(init_state["u"]) + 0.5 * jnp.sum(jnp.abs(controls["f"])))
                    / jnp.linalg.norm(s["u"])
                ),
                1.0,
            )
            v_kappa = max(
                float(
                    (jnp.linalg.norm(init_state["v"]) + 0.3 * jnp.linalg.norm(s["u"]))
                    / jnp.linalg.norm(s["v"])
                ),
                1.0,
            )
        assert_forward_error(traj["u"][-1], s["u"], condition=u_kappa, what="dict rollout u")
        assert_forward_error(traj["v"][-1], s["v"], condition=v_kappa, what="dict rollout v")

    def test_multistep_horizon3_pytree_mpc_matches_riccati_and_jacfwd_jacrev(self) -> None:
        """Multi-step H=3 LQR matches discrete Riccati and jacfwd == jacrev sensitivities."""
        with jax.enable_x64(True):
            a_np = np.array([[1.0, 0.2], [0.0, 0.95]], dtype=np.float64)
            b_np = np.array([[0.02], [0.2]], dtype=np.float64)
            q_np = np.diag([2.0, 0.5])
            r_np = np.array([[0.3]], dtype=np.float64)
            horizon = 3
            k0_ref, hess_cond = _exact_riccati_lqr_gain(a_np, b_np, q_np, r_np, horizon)

            a_mat = jnp.asarray(a_np)
            b_mat = jnp.asarray(b_np)
            q_mat = jnp.asarray(q_np)
            r_mat = jnp.asarray(r_np)

            def step(state: _StructuredState, ctrl: jax.Array) -> _StructuredState:
                vec = jnp.concatenate([state.position, state.velocity])
                nxt = a_mat @ vec + b_mat @ ctrl
                return _StructuredState(position=nxt[:1], velocity=nxt[1:])

            def cost(states: _StructuredState, ctrls: jax.Array) -> jax.Array:
                vecs = jnp.concatenate([states.position, states.velocity], axis=-1)
                state_cost = jnp.sum((vecs @ q_mat) * vecs)
                ctrl_cost = jnp.sum((ctrls @ r_mat) * ctrls)
                return state_cost + ctrl_cost

            x0_vec = jnp.array([1.2, -0.4], dtype=jnp.float64)
            u_init = jnp.zeros((horizon, 1), dtype=jnp.float64)
            cfg = PyTreeMPCConfig(horizon=horizon, max_iterations=150, rtol=1e-13, atol=1e-13)

            @jax.jit
            def solve_action(vec: jax.Array) -> jax.Array:
                st = _StructuredState(position=vec[:1], velocity=vec[1:])
                return solve_pytree_mpc(st, u_init, step, cost, cfg).control_action

            u0_opt = solve_action(x0_vec)
            x0_half = x0_vec * 0.5
            with expect_compiles(0):
                _ = solve_action(x0_half)

            expected_u0 = -k0_ref @ np.asarray(x0_vec)
            # BFGS implicit solve accuracy scales with sqrt(kappa(H)) * kappa(H) * eps / tol.
            lqr_kappa = max(hess_cond * float(np.linalg.norm(k0_ref)), 1.0)
            assert_forward_error(
                u0_opt,
                jnp.asarray(expected_u0, dtype=jnp.float64),
                condition=lqr_kappa,
                what="H=3 Riccati LQR control action",
            )

            # Verify both jacfwd and jacrev through ImplicitAdjoint match -K_0.
            jac_rev = jax.jacrev(solve_action)(x0_vec)
            jac_fwd = jax.jacfwd(solve_action)(x0_vec)
            assert_forward_error(
                jac_rev,
                jnp.asarray(-k0_ref, dtype=jnp.float64),
                condition=lqr_kappa,
                what="H=3 LQR jacrev sensitivity",
            )
            assert_forward_error(
                jac_fwd,
                jnp.asarray(-k0_ref, dtype=jnp.float64),
                condition=lqr_kappa,
                what="H=3 LQR jacfwd sensitivity",
            )

    def test_box_constrained_and_prox_fn_and_recursive_checkpoint_adjoint(self) -> None:
        """Box constraints (including one-sided/mixed), custom prox_fn, and unrolled adjoint."""
        with jax.enable_x64(True):
            u_init = {"u": jnp.zeros((1, 1), dtype=jnp.float64)}
            bounds = (-0.5, {"u": jnp.array([[0.5]], dtype=jnp.float64)})

            def step(
                state: dict[str, jax.Array], ctrl: dict[str, jax.Array]
            ) -> dict[str, jax.Array]:
                return {"x": state["x"] + ctrl["u"]}

            def cost(states: dict[str, jax.Array], ctrls: dict[str, jax.Array]) -> jax.Array:
                return jnp.sum(states["x"] ** 2) + jnp.sum(ctrls["u"] ** 2)

            cfg = PyTreeMPCConfig(horizon=1, max_iterations=500, rtol=1e-12, atol=1e-12)

            def solve_one(x_val: jax.Array) -> jax.Array:
                return solve_pytree_mpc(
                    {"x": x_val}, u_init, step, cost, cfg, control_bounds=bounds
                ).control_action["u"][0]

            batched = jax.jit(jax.vmap(solve_one))(jnp.array([[3.0], [0.2]], dtype=jnp.float64))
            # Quadratic Hessian is 2*(q+r) = 4 (kappa=1); tol is 1e-12 -> derived scale ~ 1e4*u.
            assert_forward_error(
                batched[0],
                jnp.asarray(-0.5, dtype=jnp.float64),
                condition=1.0,
                what="active mixed box constraint",
            )
            assert_forward_error(
                batched[1],
                jnp.asarray(-0.1, dtype=jnp.float64),
                condition=1.0,
                what="interior box-constrained optimum",
            )
            grad_active = jax.grad(solve_one)(jnp.array([3.0], dtype=jnp.float64))
            np.testing.assert_array_equal(
                np.asarray(grad_active), np.zeros((1,), dtype=jnp.float64)
            )
            grad_interior = jax.grad(solve_one)(jnp.array([0.2], dtype=jnp.float64))
            assert_forward_error(
                grad_interior,
                jnp.array([-0.5], dtype=jnp.float64),
                condition=1.0,
                what="interior bound sensitivity",
            )

            # Custom L1 soft-thresholding prox_fn with RecursiveCheckpointAdjoint.
            lam = 0.2

            def l1_prox(ctrls: dict[str, jax.Array], step_size: jax.Array) -> dict[str, jax.Array]:
                thresh = lam * step_size
                return jax.tree.map(
                    lambda c: jnp.sign(c) * jnp.maximum(jnp.abs(c) - thresh, 0.0), ctrls
                )

            unrolled_cfg = PyTreeMPCConfig(
                horizon=1, max_iterations=200, atol=1e-10, use_implicit_adjoint=False
            )
            prox_res = solve_pytree_mpc(
                {"x": jnp.array([1.0], dtype=jnp.float64)},
                u_init,
                step,
                cost,
                unrolled_cfg,
                prox_fn=l1_prox,
            )
            assert bool(jnp.all(jnp.isfinite(prox_res.control_action["u"])))
            # Analytic proximal minimum of (1 + u)^2 + u^2 + 0.2|u| is u* = -(2 - 0.2)/4 = -0.45.
            assert abs(float(prox_res.control_action["u"][0]) - (-0.45)) < 1e-6

    def test_nnx_module_dynamics_via_split_merge_and_view(self) -> None:
        """NNX dynamics module composes with solve_pytree_mpc via nnx.view + split/merge."""
        model = _TinyNNXDynamics(dim=2, rngs=nnx.Rngs(0))
        eval_model = nnx.view(model, deterministic=True)
        graphdef, params = nnx.split(eval_model)

        x0 = jnp.array([1.0, -0.5], dtype=jnp.float32)
        u_init = jnp.zeros((2, 2), dtype=jnp.float32)
        cfg = PyTreeMPCConfig(horizon=2, max_iterations=40, rtol=1e-5, atol=1e-5)

        def outer_loss(dyn_params: nnx.State) -> jax.Array:
            dyn = nnx.merge(graphdef, dyn_params)

            def cost(states: jax.Array, ctrls: jax.Array) -> jax.Array:
                return jnp.sum(states**2) + 0.1 * jnp.sum(ctrls**2)

            res = solve_pytree_mpc(x0, u_init, dyn, cost, cfg)
            return res.objective_value

        loss_val, grads = jax.value_and_grad(outer_loss)(params)
        assert bool(jnp.isfinite(loss_val))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))

    def test_validation_rejects_bad_horizons_scalar_leaves_and_inverted_bounds(self) -> None:
        """Fail fast on scalar control leaves, mismatched horizons, and inverted bounds."""

        def step(s: dict[str, jax.Array], c: dict[str, jax.Array]) -> dict[str, jax.Array]:
            return {"x": s["x"] + c["u"]}

        def cost(s: dict[str, jax.Array], c: dict[str, jax.Array]) -> jax.Array:
            return jnp.sum(s["x"] ** 2) + jnp.sum(c["u"] ** 2)

        cfg = PyTreeMPCConfig(horizon=2)

        with pytest.raises(ValueError, match="ndim >= 1"):
            rollout_pytree_dynamics(step, {"x": jnp.zeros((1,))}, {"u": jnp.array(1.0)})

        with pytest.raises(ValueError, match="same leading axis"):
            rollout_pytree_dynamics(
                step,
                {"x": jnp.zeros((1,))},
                {"u": jnp.zeros((2, 1)), "v": jnp.zeros((3, 1))},
            )

        with pytest.raises(ValueError, match=r"config\.horizon"):
            solve_pytree_mpc({"x": jnp.zeros((1,))}, {"u": jnp.zeros((3, 1))}, step, cost, cfg)

        with pytest.raises(ValueError, match="lower <= upper"):
            solve_pytree_mpc(
                {"x": jnp.zeros((1,))},
                {"u": jnp.zeros((2, 1))},
                step,
                cost,
                cfg,
                control_bounds=(1.0, -1.0),
            )

        with pytest.raises(ValueError, match="at most one"):
            solve_pytree_mpc(
                {"x": jnp.zeros((1,))},
                {"u": jnp.zeros((2, 1))},
                step,
                cost,
                cfg,
                control_bounds=(-1.0, 1.0),
                prox_fn=lambda c, _: c,
            )
