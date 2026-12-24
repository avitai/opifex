"""Tests for PyTree-state differentiable Model Predictive Control."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.solver import select_converged_or_fallback
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.compiles import expect_compiles

from opifex.optimization.control.pytree_mpc import (
    project_cbf_action,
    PyTreeMPCConfig,
    PyTreeMPCResult,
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

    def test_nonlinear_inequality_and_equality_constrained_mpc_with_implicit_ad(self) -> None:
        """Constrained solve_pytree_mpc enforces state/terminal constraints with exact jacfwd/jacrev."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # 1D double-step integrator x_{t+1} = x_t + u_t, H=2.
            # Cost: u_0^2 + u_1^2 + (x_1 - 0)^2 + (x_2 - 0)^2.
            # Terminal equality constraint: x_2 == target_x2 (i.e. x_0 + u_0 + u_1 == target_x2).
            # State inequality constraint: x_1 <= x1_max.
            def step(state: dict[str, jax.Array], ctrl: jax.Array) -> dict[str, jax.Array]:
                return {"x": state["x"] + ctrl}

            def cost(states: dict[str, jax.Array], ctrls: jax.Array) -> jax.Array:
                return jnp.sum(states["x"] ** 2) + jnp.sum(ctrls**2)

            cfg = PyTreeMPCConfig(
                horizon=2,
                max_iterations=200,
                max_outer_iterations=40,
                rtol=1e-14,
                atol=1e-14,
                constraint_tol=1e-14,
                initial_penalty=10.0,
            )

            @jax.jit
            def solve_constrained(x0: jax.Array, x1_max: jax.Array, target_x2: jax.Array):
                return solve_pytree_mpc(
                    {"x": x0},
                    jnp.zeros((2, 1), dtype=jnp.float64),
                    step,
                    cost,
                    cfg,
                    inequality_constraint_fn=lambda states, _u: states["x"][0] - x1_max,
                    equality_constraint_fn=lambda states, _u: states["x"][1] - target_x2,
                )

            x0_in = jnp.array([2.0], dtype=jnp.float64)
            x1_cap = jnp.array([0.8], dtype=jnp.float64)
            x2_goal = jnp.array([1.2], dtype=jnp.float64)
            res = solve_constrained(x0_in, x1_cap, x2_goal)
            assert bool(res.converged)
            assert res.constraint_violation is not None
            assert float(res.constraint_violation) <= 1e-9
            assert res.dual_variables is not None

            # Analytic solution when both x_1 = x1_cap = 0.8 (active) and x_2 = x2_goal = 1.2 hold:
            # u_0* = x1_cap - x0 = -1.2, u_1* = x2_goal - x1_cap = 0.4.
            # Constraint Jacobian A = [[1, 0], [1, 1]], Hessian H = [[6, 2], [2, 4]].
            kkt_mpc = np.array(
                [
                    [6.0, 2.0, 1.0, 1.0],
                    [2.0, 4.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0, 0.0],
                ]
            )
            cond_mpc = float(np.linalg.cond(kkt_mpc, 1))
            assert_forward_error(
                res.control_action,
                jnp.array([-1.2], dtype=jnp.float64),
                condition=cond_mpc,
                what="constrained MPC u_0*",
            )
            assert_forward_error(
                res.control_sequence[1],
                jnp.array([0.4], dtype=jnp.float64),
                condition=cond_mpc,
                what="constrained MPC u_1*",
            )

            j_rev = jax.jacrev(lambda x0: solve_constrained(x0, x1_cap, x2_goal).control_action)(
                x0_in
            )
            j_fwd = jax.jacfwd(lambda x0: solve_constrained(x0, x1_cap, x2_goal).control_action)(
                x0_in
            )
            assert_forward_error(
                j_rev,
                jnp.array([[-1.0]], dtype=jnp.float64),
                condition=cond_mpc,
                what="MPC ALM jacrev",
            )
            assert_forward_error(
                j_fwd,
                jnp.array([[-1.0]], dtype=jnp.float64),
                condition=cond_mpc,
                what="MPC ALM jacfwd",
            )

    def test_fallback_controls_zero_nan_gradients_and_cbf_safety_filter(self) -> None:
        """Unconverged fallback yields zero-NaN fallback gradients; CBF QP enforces barrier."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):

            def step(state: jax.Array, ctrl: jax.Array) -> jax.Array:
                return state + ctrl

            def cost(states: jax.Array, ctrls: jax.Array) -> jax.Array:
                return jnp.sum(jnp.array([1.0, 50.0], dtype=ctrls.dtype) * states**2) + jnp.sum(
                    ctrls**2
                )

            # Force non-convergence with max_iterations=1 and tight tol; fallback depends on x0.
            tight_cfg = PyTreeMPCConfig(
                horizon=1, max_iterations=1, rtol=1e-15, atol=1e-15, max_outer_iterations=1
            )

            @jax.jit
            def solve_with_fallback_full(x0: jax.Array) -> PyTreeMPCResult:
                fb = (-jnp.asarray(0.25, dtype=x0.dtype) * x0)[None, :]
                return solve_pytree_mpc(
                    x0,
                    jnp.zeros((1, 2), dtype=jnp.float64),
                    step,
                    cost,
                    tight_cfg,
                    control_bounds=(-10.0, 10.0),
                    fallback_controls=fb,
                )

            def solve_with_fallback(x0: jax.Array) -> jax.Array:
                return solve_with_fallback_full(x0).control_action

            x0_in = jnp.array([2.0, -4.0], dtype=jnp.float64)
            res_fb_jit = solve_with_fallback_full(x0_in)
            assert not bool(res_fb_jit.converged)
            act = res_fb_jit.control_action
            assert_forward_error(
                act,
                jnp.array([-0.5, 1.0], dtype=jnp.float64),
                condition=2.0,
                what="unconverged fallback action",
            )
            # vmap over full PyTreeMPCResult with fallback_controls must not leak tracers.
            x0_batch = jnp.stack([x0_in, -x0_in])
            res_fb_batch = jax.vmap(solve_with_fallback_full)(x0_batch)
            assert res_fb_batch.control_action.shape == (2, 2)
            assert not bool(jnp.any(res_fb_batch.converged))
            # Reverse-mode Jacobian must equal -0.25 * I with ZERO NaNs despite solver NaN guard.
            jac_fb = jax.jacrev(solve_with_fallback)(x0_in)
            assert_forward_error(
                jac_fb,
                -0.25 * jnp.eye(2, dtype=jnp.float64),
                condition=2.0,
                what="unconverged fallback jacrev",
            )

            # Constrained MPC fallback also composes under jit + vmap with zero NaN dual gradients.
            @jax.jit
            def solve_constrained_fallback(x0: jax.Array) -> PyTreeMPCResult:
                fb = (-jnp.asarray(0.25, dtype=x0.dtype) * x0)[None, :]
                return solve_pytree_mpc(
                    x0,
                    jnp.zeros((1, 2), dtype=jnp.float64),
                    step,
                    cost,
                    tight_cfg,
                    inequality_constraint_fn=lambda states, _u: (
                        states[0] - jnp.ones_like(states[0])
                    ),
                    fallback_controls=fb,
                )

            res_cfb = jax.vmap(solve_constrained_fallback)(x0_batch)
            assert res_cfb.dual_variables is not None
            assert res_cfb.dual_variables.shape == (2, 2)
            assert bool(jnp.all(jnp.isfinite(res_cfb.dual_variables)))
            jac_cfb = jax.jacrev(lambda x0: solve_constrained_fallback(x0).control_action)(x0_in)
            assert_forward_error(
                jac_cfb,
                -0.25 * jnp.eye(2, dtype=jnp.float64),
                condition=2.0,
                what="constrained unconverged fallback jacrev",
            )

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # CBF QP safety filter: min 0.5 ||u - u_nom||^2 s.t. [1, 1] u <= 1, -2 <= u <= 2.
            # For u_nom = [2.0, 0.0], exact projection onto u_0 + u_1 <= 1 is [1.5, -0.5].
            a_cbf = jnp.array([[1.0, 1.0]], dtype=jnp.float64)
            b_cbf = jnp.array([1.0], dtype=jnp.float64)

            def filter_fn(_state: jax.Array, u0: jax.Array) -> tuple[jax.Array, jax.Array]:
                return project_cbf_action(u0, a_cbf, b_cbf, lower=-2.0, upper=2.0)

            safe_u, cbf_ok = project_cbf_action(
                jnp.array([2.0, 0.0], dtype=jnp.float64), a_cbf, b_cbf, lower=-2.0, upper=2.0
            )
            assert bool(cbf_ok)
            assert_forward_error(
                safe_u,
                jnp.array([1.5, -0.5], dtype=jnp.float64),
                condition=10.0,
                what="CBF QP hard projection",
            )
            jac_cbf = jax.jacrev(
                lambda u: project_cbf_action(u, a_cbf, b_cbf, lower=-2.0, upper=2.0)[0]
            )(jnp.array([2.0, 0.0], dtype=jnp.float64))
            expected_jcbf = jnp.array([[0.5, -0.5], [-0.5, 0.5]], dtype=jnp.float64)
            assert_forward_error(
                jac_cbf, expected_jcbf, condition=10.0, what="CBF QP implicit jacrev"
            )

            # Wire cbf_filter into solve_pytree_mpc and verify barrier satisfaction and converged.
            mpc_cfg = PyTreeMPCConfig(horizon=1, max_iterations=100, rtol=1e-12, atol=1e-12)
            res_cbf = solve_pytree_mpc(
                jnp.array([-4.0, -4.0], dtype=jnp.float64),
                jnp.zeros((1, 2), dtype=jnp.float64),
                step,
                lambda states, ctrls: jnp.sum(states**2) + jnp.sum(ctrls**2),
                mpc_cfg,
                cbf_filter=filter_fn,
            )
            assert bool(res_cbf.converged)
            assert float(jnp.dot(a_cbf[0], res_cbf.control_action)) <= 1.0 + 1e-7

            # Soft-slack CBF remains feasible when hard barrier conflicts with box bounds.
            soft_u, soft_ok = project_cbf_action(
                jnp.array([1.0, 1.0], dtype=jnp.float64),
                a_cbf,
                jnp.array([-10.0], dtype=jnp.float64),
                lower=0.0,
                upper=2.0,
                slack_linear_weight=10.0,
                slack_quadratic_weight=100.0,
            )
            assert bool(soft_ok)
            assert bool(jnp.all(jnp.isfinite(soft_u)))
            assert bool(jnp.all(soft_u >= -1e-7))

        # Infeasible hard CBF (u >= 0 and u_0 + u_1 <= -10) reports converged=False.
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            _infeas_u, infeas_ok = project_cbf_action(
                jnp.array([1.0, 1.0], dtype=jnp.float64),
                jnp.array([[1.0, 1.0]], dtype=jnp.float64),
                jnp.array([-10.0], dtype=jnp.float64),
                lower=0.0,
                upper=2.0,
            )
            assert not bool(infeas_ok)

    def test_cbf_exact_linear_slack_and_select_converged_or_fallback_ad(self) -> None:
        """Linear slack matches hard CBF when feasible; fallback AD stays finite under debug_nans."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            u_nom = jnp.array([2.0], dtype=jnp.float64)
            a_mat = jnp.array([[1.0]], dtype=jnp.float64)
            b_feas = jnp.array([1.0], dtype=jnp.float64)
            b_infeas = jnp.array([-1.0], dtype=jnp.float64)

            u_hard, ok_hard = project_cbf_action(u_nom, a_mat, b_feas)
            u_lin, ok_lin = project_cbf_action(u_nom, a_mat, b_feas, slack_linear_weight=10.0)
            u_both, ok_both = project_cbf_action(
                u_nom, a_mat, b_feas, slack_linear_weight=10.0, slack_quadratic_weight=2.0
            )
            u_quad, ok_quad = project_cbf_action(u_nom, a_mat, b_feas, slack_quadratic_weight=10.0)
            assert bool(ok_hard) and bool(ok_lin) and bool(ok_both) and bool(ok_quad)
            # Exact-penalty linear weight z=10 > active multiplier lambda*=1 gives exact u*=1.0.
            assert_forward_error(u_lin, u_hard, condition=10.0, what="exact linear slack vs hard")
            assert_forward_error(
                u_both, u_hard, condition=10.0, what="exact lin+quad slack vs hard"
            )
            # Pure quadratic Z=10 gives analytical optimum 1 + 1/(10 + 1) = 12/11.
            assert_forward_error(
                u_quad,
                jnp.array([12.0 / 11.0], dtype=jnp.float64),
                condition=10.0,
                what="pure quadratic slack analytical optimum",
            )

            # Primal infeasible hard barrier + select_converged_or_fallback stays NaN-free
            # under jax.debug_nans(True) because project_cbf_action no longer masks to NaN.
            def _safe_or_fallback(u_in: jax.Array) -> tuple[jax.Array, jax.Array]:
                fallback = jnp.asarray(0.5, dtype=u_in.dtype) * u_in
                return select_converged_or_fallback(
                    lambda x: project_cbf_action(x, a_mat, b_infeas, lower=0.0),
                    u_in,
                    fallback,
                )

            u_fb, ok_fb = jax.jit(_safe_or_fallback)(u_nom)
            assert not bool(ok_fb)
            assert_forward_error(
                u_fb,
                jnp.array([1.0], dtype=jnp.float64),
                condition=2.0,
                what="infeasible CBF fallback primal",
            )

            # solve_pytree_mpc folds cbf_converged into converged.
            mpc_cfg = PyTreeMPCConfig(horizon=1, max_iterations=80, rtol=1e-12, atol=1e-12)
            res_infeas_cbf = solve_pytree_mpc(
                jnp.array([1.0], dtype=jnp.float64),
                jnp.zeros((1, 1), dtype=jnp.float64),
                lambda s, u: s + u,
                lambda states, ctrls: jnp.sum(states**2) + jnp.sum(ctrls**2),
                mpc_cfg,
                cbf_filter=lambda _s, u0: project_cbf_action(u0, a_mat, b_infeas, lower=0.0),
            )
            assert not bool(res_infeas_cbf.converged)

            # Per-barrier vector weights validate and solve cleanly.
            a2 = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
            b2 = jnp.array([1.0, 1.0], dtype=jnp.float64)
            u2, ok2 = project_cbf_action(
                jnp.array([2.0, 2.0], dtype=jnp.float64),
                a2,
                b2,
                slack_linear_weight=jnp.array([10.0, 20.0], dtype=jnp.float64),
            )
            assert bool(ok2)
            assert_forward_error(
                u2, jnp.array([1.0, 1.0], dtype=jnp.float64), condition=10.0, what="vector slack z"
            )

        # Differentiating through select_converged_or_fallback on an infeasible lane runs
        # guard_unconverged_tangents (intentional 0/0 during jax.linearize before masking),
        # so debug_nans stays off here while verifying exact finite grad/jvp/vmap(grad).
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            grad_fb = jax.grad(lambda x: jnp.sum(_safe_or_fallback(x)[0]))(u_nom)
            assert_forward_error(
                grad_fb,
                jnp.array([0.5], dtype=jnp.float64),
                condition=2.0,
                what="infeasible CBF fallback grad",
            )
            _, jvp_fb = jax.jvp(
                lambda x: jnp.sum(_safe_or_fallback(x)[0]),
                (u_nom,),
                (jnp.array([1.0], dtype=jnp.float64),),
            )
            assert_forward_error(
                jvp_fb,
                jnp.asarray(0.5, dtype=jnp.float64),
                condition=2.0,
                what="infeasible CBF fallback jvp",
            )
            rhs_batch = jnp.array([[1.0], [-1.0]], dtype=jnp.float64)

            def _batched_one(b_row: jax.Array) -> tuple[jax.Array, jax.Array]:
                return select_converged_or_fallback(
                    lambda b_val: project_cbf_action(u_nom, a_mat, b_val, lower=0.0),
                    b_row,
                    jnp.asarray(0.5, dtype=u_nom.dtype) * u_nom,
                )

            u_batch, ok_batch = jax.jit(jax.vmap(_batched_one))(rhs_batch)
            assert bool(ok_batch[0]) and not bool(ok_batch[1])
            assert_forward_error(
                u_batch,
                jnp.array([[1.0], [1.0]], dtype=jnp.float64),
                condition=10.0,
                what="vmap mixed feasible/infeasible CBF fallback",
            )
            g_batch = jax.jit(jax.vmap(jax.grad(lambda b_row: jnp.sum(_batched_one(b_row)[0]))))(
                rhs_batch
            )
            assert_forward_error(
                g_batch,
                jnp.array([[1.0], [0.0]], dtype=jnp.float64),
                condition=10.0,
                what="vmap mixed feasible/infeasible CBF fallback grad",
            )

        with pytest.raises(ValueError, match="non-negative"):
            project_cbf_action(
                jnp.array([1.0]), jnp.array([[1.0]]), jnp.array([0.0]), slack_linear_weight=-1.0
            )
        with pytest.raises(ValueError, match="strictly positive"):
            project_cbf_action(
                jnp.array([1.0]),
                jnp.array([[1.0]]),
                jnp.array([0.0]),
                slack_linear_weight=0.0,
                slack_quadratic_weight=0.0,
            )

    def test_solve_pytree_mpc_infeasible_cbf_selects_fallback_and_finite_grad(self) -> None:
        """Failed hard CBF filter with fallback_controls selects fallback_controls[0] and finite AD."""
        mpc_cfg = PyTreeMPCConfig(horizon=1, max_iterations=80, rtol=1e-12, atol=1e-12)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            a_mat = jnp.array([[1.0]], dtype=jnp.float64)
            b_infeas = jnp.array([-1.0], dtype=jnp.float64)
            x0_in = jnp.array([2.0], dtype=jnp.float64)

            def _run_infeas(x0: jax.Array) -> PyTreeMPCResult:
                fb = (-jnp.asarray(0.25, dtype=x0.dtype) * x0)[None, :]
                return solve_pytree_mpc(
                    x0,
                    jnp.zeros((1, 1), dtype=jnp.float64),
                    lambda s, u: s + u,
                    lambda states, ctrls: jnp.sum(states**2) + jnp.sum(ctrls**2),
                    mpc_cfg,
                    fallback_controls=fb,
                    cbf_filter=lambda _s, u0: project_cbf_action(u0, a_mat, b_infeas, lower=0.0),
                )

            res = jax.jit(_run_infeas)(x0_in)
            assert not bool(res.converged)
            assert_forward_error(
                res.control_action,
                jnp.array([-0.5], dtype=jnp.float64),
                condition=2.0,
                what="solve_pytree_mpc infeasible CBF selects fallback_controls[0]",
            )

            def _run_feas(x0: jax.Array) -> jax.Array:
                fb = (-jnp.asarray(0.25, dtype=x0.dtype) * x0)[None, :]
                out = solve_pytree_mpc(
                    x0,
                    jnp.zeros((1, 1), dtype=jnp.float64),
                    lambda s, u: s + u,
                    lambda states, ctrls: jnp.sum(states**2) + jnp.sum(ctrls**2),
                    mpc_cfg,
                    fallback_controls=fb,
                    cbf_filter=lambda _s, u0: project_cbf_action(
                        u0, a_mat, jnp.array([1.0], dtype=jnp.float64), lower=-5.0
                    ),
                )
                return jnp.sum(out.control_action)

            assert_forward_error(
                jax.grad(_run_feas)(x0_in),
                jnp.array([-0.5], dtype=jnp.float64),
                condition=4.0,
                what="solve_pytree_mpc converged CBF with fallback_controls grad",
            )

        # Differentiating an unconverged lane runs guard_unconverged_tangents (0/0 during
        # jax.linearize before select_converged_or_fallback masks it out), so debug_nans stays
        # off while asserting exact finite reverse- and forward-mode fallback derivatives.
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            grad_fb = jax.grad(lambda x: jnp.sum(_run_infeas(x).control_action))(x0_in)
            assert_forward_error(
                grad_fb,
                jnp.array([-0.25], dtype=jnp.float64),
                condition=2.0,
                what="solve_pytree_mpc infeasible CBF fallback grad",
            )
            _, jvp_fb = jax.jvp(
                lambda x: jnp.sum(_run_infeas(x).control_action),
                (x0_in,),
                (jnp.array([1.0], dtype=jnp.float64),),
            )
            assert_forward_error(
                jvp_fb,
                jnp.asarray(-0.25, dtype=jnp.float64),
                condition=2.0,
                what="solve_pytree_mpc infeasible CBF fallback jvp",
            )

    def test_matrix_free_lbfgs_solver_backend_and_implicit_ad(self) -> None:
        """solver='lbfgs' matches closed-form LQR primal and implicit Jacobian under strict mode."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            cfg = PyTreeMPCConfig(
                horizon=1,
                max_iterations=80,
                rtol=1e-12,
                atol=1e-12,
                lbfgs_memory=5,
                solver="lbfgs",
            )

            def solve_u0(x0: jax.Array) -> jax.Array:
                res = solve_pytree_mpc(
                    x0,
                    jnp.zeros((1, 2), dtype=jnp.float64),
                    lambda s, u: s + u,
                    lambda states, ctrls: jnp.sum(states**2) + jnp.sum(ctrls**2),
                    cfg,
                )
                return res.control_action

            x0_in = jnp.array([2.0, -4.0], dtype=jnp.float64)
            assert_forward_error(
                solve_u0(x0_in),
                jnp.array([-1.0, 2.0], dtype=jnp.float64),
                condition=4.0,
                what="L-BFGS MPC LQR primal",
            )
            assert_forward_error(
                jax.jacrev(solve_u0)(x0_in),
                -0.5 * jnp.eye(2, dtype=jnp.float64),
                condition=4.0,
                what="L-BFGS MPC LQR implicit jacrev",
            )

    def test_box_constrained_16var_mpc_uses_panoc_krylov_and_converges_tightly(self) -> None:
        """16-var active box-constrained MPC converges via PANOC+ + LSMR with exact implicit AD."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Coupled horizon-8, 2-DOF LQR with active bounds on the first two steps.
            # Run at the float64 working-precision floor so stopping error stays
            # below the true Hessian condition number kappa_1(H) = 135.54.
            cfg = PyTreeMPCConfig(
                horizon=8,
                max_iterations=250,
                rtol=1e-14,
                atol=1e-14,
                lbfgs_memory=10,
                solver="lbfgs",
            )
            a_diag = jnp.array([0.9, 1.05], dtype=jnp.float64)

            def step(s: jax.Array, u: jax.Array) -> jax.Array:
                return a_diag * s + u

            def cost(states: jax.Array, ctrls: jax.Array) -> jax.Array:
                return jnp.sum(states**2) + jnp.asarray(0.2, dtype=states.dtype) * jnp.sum(ctrls**2)

            def solve_u0(x0: jax.Array) -> tuple[jax.Array, jax.Array]:
                res = solve_pytree_mpc(
                    x0,
                    jnp.zeros((8, 2), dtype=jnp.float64),
                    step,
                    cost,
                    cfg,
                    control_bounds=(-0.5, 0.5),
                )
                return res.control_action, res.converged

            x0_in = jnp.array([2.0, -0.1], dtype=jnp.float64)
            u0, conv = jax.jit(solve_u0)(x0_in)
            assert bool(conv)

            # Exact 8-step scalar Riccati feedback gain for the decoupled interior coordinate
            # (a=1.05, q=1.0, r=0.2): M_8 = 1.0, M_t = 1 + r*a^2*M_{t+1} / (M_{t+1} + r).
            a_int, r_cost = 1.05, 0.2
            m_riccati = 1.0
            for _ in range(7):
                m_riccati = 1.0 + (r_cost * (a_int**2) * m_riccati) / (m_riccati + r_cost)
            k0_exact = -(a_int * m_riccati) / (m_riccati + r_cost)
            u0_ref = jnp.array([-0.5, k0_exact * float(x0_in[1])], dtype=jnp.float64)
            jac_ref = jnp.array([[0.0, 0.0], [0.0, k0_exact]], dtype=jnp.float64)

            assert float(u0[0]) == -0.5
            # Exact Hessian 1-norm condition number of the 8-step a=1.05, q=1.0, r=0.2 LQR is 135.54.
            assert_forward_error(
                u0,
                u0_ref,
                condition=136.0,
                what="16-var active box-constrained PANOC+ MPC control action",
            )
            jac_rev = jax.jacrev(lambda x: solve_u0(x)[0])(x0_in)
            jac_fwd = jax.jacfwd(lambda x: solve_u0(x)[0])(x0_in)
            assert bool(jnp.all(jnp.isfinite(jac_rev)))
            assert_forward_error(
                jac_rev,
                jac_ref,
                condition=136.0,
                what="16-var active box-constrained PANOC+ MPC implicit jacrev",
            )
            assert_forward_error(
                jac_fwd,
                jac_ref,
                condition=136.0,
                what="16-var active box-constrained PANOC+ MPC implicit jacfwd",
            )

    def test_l1_proximal_mpc_converges_with_and_without_nonsmooth_fn(self) -> None:
        """Non-indicator l1 prox_fn converges via ProximalGradient alone and PANOC+ with g(u)."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            lam = 1.0
            # Run at the float64 working-precision floor; true Hessian kappa_1(H) = 12.09.
            cfg = PyTreeMPCConfig(
                horizon=4,
                max_iterations=250,
                rtol=1e-14,
                atol=1e-14,
            )

            def step(s: jax.Array, u: jax.Array) -> jax.Array:
                return jnp.asarray(0.9, dtype=s.dtype) * s + u

            def cost(states: jax.Array, ctrls: jax.Array) -> jax.Array:
                return jnp.sum(states**2) + jnp.asarray(0.5, dtype=states.dtype) * jnp.sum(ctrls**2)

            def l1_prox(u: jax.Array, gamma: jax.Array) -> jax.Array:
                thresh = jnp.asarray(lam, dtype=u.dtype) * gamma
                return jnp.sign(u) * jnp.maximum(jnp.abs(u) - thresh, jnp.zeros((), dtype=u.dtype))

            def l1_nonsmooth(u: jax.Array) -> jax.Array:
                return jnp.asarray(lam, dtype=u.dtype) * jnp.sum(jnp.abs(u))

            x0_in = jnp.array([2.5, -1.5], dtype=jnp.float64)
            u_init = jnp.zeros((4, 2), dtype=jnp.float64)

            res_pg = solve_pytree_mpc(x0_in, u_init, step, cost, cfg, prox_fn=l1_prox)
            res_panoc = solve_pytree_mpc(
                x0_in,
                u_init,
                step,
                cost,
                cfg,
                prox_fn=l1_prox,
                nonsmooth_fn=l1_nonsmooth,
            )
            assert bool(res_pg.converged)
            assert bool(res_panoc.converged)
            assert int(res_panoc.iterations) < int(res_pg.iterations)
            assert_forward_error(
                res_panoc.control_sequence,
                res_pg.control_sequence,
                condition=13.0,
                what="l1 PANOC+ with nonsmooth_fn vs ProximalGradient MPC solution",
            )
            with pytest.raises(ValueError, match="nonsmooth_fn requires prox_fn"):
                solve_pytree_mpc(x0_in, u_init, step, cost, cfg, nonsmooth_fn=l1_nonsmooth)
