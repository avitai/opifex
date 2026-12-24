"""Tests for ``opifex.solvers.proximal_gradient`` and shared proximal operators.

Validates:
- Exact proximal operator values and kink/zero-threshold derivatives (``prox_l1``,
  ``prox_elastic_net``, ``prox_l0``, and ``SR3._prox`` factor-of-2 reconciliation).
- ``CompositeOptimizationProblem`` / ``ProximalGradient`` / ``solve`` protocol,
  ``DirectAdjoint`` / ``ForwardMode`` refusal, PyTree flattening, fixed-step vs
  backtracking parity, and correlated stress convergence.
- ``fit_fractional_logit`` LAPACK-conditioned (``C = 30``) KKT backward error and
  forward parity against an independent cyclic coordinate descent oracle on both
  continuous fractional and binary boundary targets ``y in {0, 1}``.
- ``ImplicitAdjoint`` active-set implicit derivatives (``jacfwd`` and ``jacrev``,
  warm-start, inactive-coord zeros, backtracking invariance), ``RecursiveCheckpointAdjoint``,
  first- and second-order unconverged ``NaN`` tangent poisoning, ``float32`` dtype
  preservation under ``jax.enable_x64(True)``, ``float32`` vs ``float64`` oracle accuracy,
  single-trace ``jit`` compilation, ``vmap`` batching, and ``SOLVER_CAPABILITIES``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import is_successful, Status
from substrax.testing import accuracy
from substrax.testing.traces import TraceCounter

from opifex.core.solver import (
    DirectAdjoint,
    ForwardMode,
    ImplicitAdjoint,
    IncompatibleProblemError,
    Problem,
    RecursiveCheckpointAdjoint,
    solve,
)
from opifex.discovery.sindy.optimizers import SR3
from opifex.solvers import (
    CompositeOptimizationProblem,
    fit_fractional_logit,
    fractional_logit_smooth_loss,
    prox_elastic_net,
    prox_l0,
    prox_l1,
    proximal_gradient,
    ProximalGradient,
    SOLVER_CAPABILITIES,
)


class _DummyProblem(Problem):
    """Unrelated Problem subclass used to test ``IncompatibleProblemError``."""

    x: jax.Array


def _cyclic_cd_fractional_logit(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    l1_strength: float,
    l2_strength: float = 0.0,
    n_sweeps: int = 800,
) -> tuple[np.ndarray, float]:
    """Independent cyclic coordinate descent oracle (Friedman et al. 2010 majorization)."""
    n_obs, n_feat = x_mat.shape
    w = np.zeros(n_feat, dtype=np.float64)
    y_bar = float(np.clip(np.mean(y_vec), 1e-6, 1.0 - 1e-6))
    b = float(np.log(y_bar / (1.0 - y_bar)))
    col_lip = np.sum(x_mat * x_mat, axis=0) / (4.0 * n_obs) + 1e-15
    for _ in range(n_sweeps):
        for j in range(n_feat):
            u = x_mat @ w + b
            p = 1.0 / (1.0 + np.exp(-u))
            gj = float(np.dot(x_mat[:, j], p - y_vec) / n_obs)
            lj = float(col_lip[j])
            v = w[j] - gj / lj
            shrunk = np.sign(v) * max(abs(v) - l1_strength / lj, 0.0)
            w[j] = shrunk / (1.0 + l2_strength / lj)
        u = x_mat @ w + b
        p = 1.0 / (1.0 + np.exp(-u))
        b -= float(np.mean(p - y_vec)) / 0.25
    return w, b


def _fractional_logit_kkt_ratios(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    w: np.ndarray,
    b: float,
    *,
    l1_strength: float,
    l2_strength: float = 0.0,
) -> tuple[float, float, float]:
    """Return ``(stat_ratio, cond1_active, max_kkt)`` using LAPACK backward-error scaling."""
    n_obs = x_mat.shape[0]
    u = x_mat @ w + b
    p = 1.0 / (1.0 + np.exp(-u))
    gw = (x_mat.T @ (p - y_vec)) / n_obs + l2_strength * w
    gb = float(np.mean(p - y_vec))
    active = np.abs(w) > 0.0
    kkt_w = np.where(
        active,
        np.abs(gw + l1_strength * np.sign(w)),
        np.maximum(np.abs(gw) - l1_strength, 0.0),
    )
    max_kkt = float(max(np.max(kkt_w), abs(gb)))

    # Active-set Hessian H_AA for problem-conditioned backward-error normalization.
    w_diag = p * (1.0 - p)
    x_act = x_mat[:, active]
    z_act = np.concatenate([x_act, np.ones((n_obs, 1), dtype=np.float64)], axis=1)
    h_act = (z_act.T * (w_diag / n_obs)) @ z_act
    if l2_strength > 0.0 and x_act.shape[1] > 0:
        h_act[: x_act.shape[1], : x_act.shape[1]] += l2_strength * np.eye(x_act.shape[1])
    norm_h1 = float(np.linalg.norm(h_act, ord=1))
    cond1 = float(np.linalg.cond(h_act, p=1))
    wb_act = np.concatenate([w[active], np.array([b], dtype=np.float64)])
    norm_wb1 = float(np.sum(np.abs(wb_act)))
    kkt_l1 = float(np.sum(kkt_w) + abs(gb))
    u_roundoff = accuracy.unit_roundoff(np.float64)
    scale = max(norm_h1 * norm_wb1 + l1_strength * max(1, int(np.sum(active))), 1.0)
    stat_ratio = kkt_l1 / (scale * u_roundoff)
    return stat_ratio, cond1, max_kkt


def test_prox_l1_kink_and_zero_threshold_derivatives() -> None:
    """``prox_l1`` has clean 0 kink derivative at ``|u|==lam>0`` and 1 at ``(0, 0)``."""
    with jax.enable_x64(True):
        cases = [
            (0.0, 0.0, 0.0, 1.0, 0.0),
            (0.0, 0.2, 0.2, 1.0, -1.0),
            (0.0, -0.1, -0.1, 1.0, 1.0),
            (0.1, 0.1, 0.0, 0.0, 0.0),
            (0.1, -0.1, 0.0, 0.0, 0.0),
            (0.1, 0.2, 0.1, 1.0, -1.0),
        ]
        for lam, u_val, exp_val, exp_du, exp_dlam in cases:
            ua = jnp.asarray(u_val, dtype=jnp.float64)
            la = jnp.asarray(lam, dtype=jnp.float64)
            got = jnp.asarray(
                [
                    prox_l1(ua, la),
                    jax.grad(prox_l1, argnums=0)(ua, la),
                    jax.jacfwd(prox_l1, argnums=0)(ua, la),
                    jax.grad(prox_l1, argnums=1)(ua, la),
                    jax.jacfwd(prox_l1, argnums=1)(ua, la),
                ],
                dtype=jnp.float64,
            )
            exp = jnp.asarray([exp_val, exp_du, exp_du, exp_dlam, exp_dlam], dtype=jnp.float64)
            if float(jnp.max(jnp.abs(exp))) == 0.0:
                # Exact IEEE-754 zero (0.0 * finite) at the inactive kink |u| == lam > 0.
                np.testing.assert_array_equal(np.asarray(got), np.asarray(exp))
            else:
                accuracy.assert_forward_error(
                    got, exp, condition=1.0, what=f"prox_l1 value/grads at lam={lam}, u={u_val}"
                )


def test_prox_operators_and_sr3_l2_factor_reconciliation() -> None:
    """``prox_elastic_net``, ``prox_l0``, and ``SR3._prox`` match exact analytical formulas."""
    with jax.enable_x64(True):
        w = jnp.array([-2.0, -0.3, 0.0, 0.4, 1.5], dtype=jnp.float64)
        en = prox_elastic_net({"w": w}, 0.5, 0.25)
        expected_en = jnp.array([-1.5, 0.0, 0.0, 0.0, 1.0], dtype=jnp.float64) / 1.25
        accuracy.assert_forward_error(
            en["w"], expected_en, condition=1.0, what="prox_elastic_net pytree"
        )

        hard = prox_l0(w, 0.5)
        expected_hard = jnp.array([-2.0, 0.0, 0.0, 0.0, 1.5], dtype=jnp.float64)
        np.testing.assert_array_equal(np.asarray(hard), np.asarray(expected_hard))

        # SR3 uses lam * ||w||_2^2 -> prox w / (1 + 2 * lam).
        sr3_l2 = SR3(regularization="l2")
        got_l2 = sr3_l2._prox(w, 0.3)
        accuracy.assert_forward_error(
            got_l2, w / 1.6, condition=1.0, what="SR3 l2 proximal shrinkage"
        )
        sr3_l1 = SR3(regularization="l1")
        accuracy.assert_forward_error(
            sr3_l1._prox(w, 0.5),
            prox_l1(w, 0.5),
            condition=1.0,
            what="SR3 l1 proximal shrinkage",
        )
        sr3_l0 = SR3(regularization="l0")
        np.testing.assert_array_equal(np.asarray(sr3_l0._prox(w, 0.5)), np.asarray(hard))


def test_solver_capability_registration_and_validation() -> None:
    """``ProximalGradient`` is registered in ``SOLVER_CAPABILITIES`` and validates options."""
    assert "solver:ProximalGradient" in SOLVER_CAPABILITIES

    with pytest.raises(IncompatibleProblemError):
        solve(_DummyProblem(x=jnp.zeros(2)), ProximalGradient())  # type: ignore[arg-type]

    dummy_prob = CompositeOptimizationProblem(
        smooth_fn=lambda x: 0.5 * jnp.sum(x * x),
        prox_fn=lambda x, step: prox_l1(x, 0.1 * step),
        initial_params=jnp.ones(2),
    )
    for bad_adjoint in (DirectAdjoint(), ForwardMode()):
        with pytest.raises(TypeError, match="ImplicitAdjoint or RecursiveCheckpointAdjoint"):
            solve(dummy_prob, ProximalGradient(adjoint=bad_adjoint))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_iterations"):
        solve(dummy_prob, ProximalGradient(max_iterations=0))
    with pytest.raises(ValueError, match="tol"):
        solve(dummy_prob, ProximalGradient(tol=-1e-3))
    with pytest.raises(ValueError, match="initial_step"):
        solve(dummy_prob, ProximalGradient(initial_step=0.0))
    with pytest.raises(ValueError, match="backtrack_factor"):
        solve(dummy_prob, ProximalGradient(backtrack_factor=1.0))
    with pytest.raises(ValueError, match="max_backtrack_steps"):
        solve(dummy_prob, ProximalGradient(max_backtrack_steps=0))


def test_fractional_logit_validation_and_complete_separation_guard() -> None:
    """``fit_fractional_logit`` rejects bad shapes, <2 samples, and unpenalized separation."""
    x_ok = jnp.ones((4, 3))
    y_ok = jnp.array([0.2, 0.4, 0.6, 0.8])
    with pytest.raises(ValueError, match="2-D"):
        fit_fractional_logit(jnp.ones((4,)), y_ok)
    with pytest.raises(ValueError, match="1-D"):
        fit_fractional_logit(x_ok, jnp.ones((4, 1)))
    with pytest.raises(ValueError, match="same sample count"):
        fit_fractional_logit(x_ok, jnp.ones((3,)))
    with pytest.raises(ValueError, match="at least 2 samples"):
        fit_fractional_logit(jnp.ones((1, 3)), jnp.array([0.5]))
    with pytest.raises(ValueError, match="l1_strength"):
        fit_fractional_logit(x_ok, y_ok, l1_strength=-0.1)
    with pytest.raises(ValueError, match="l2_strength"):
        fit_fractional_logit(x_ok, y_ok, l2_strength=-0.1)
    with pytest.raises(ValueError, match="complete-separation"):
        fit_fractional_logit(x_ok, y_ok, l1_strength=0.0, l2_strength=0.0)


@pytest.mark.parametrize(
    ("targets_mode", "l1", "l2"),
    [
        ("fractional", 0.08, 0.0),
        ("fractional", 0.05, 0.05),
        ("fractional", 0.0, 0.1),
        ("binary", 0.08, 0.0),
    ],
)
def test_fractional_logit_matches_cyclic_cd_oracle_and_kkt(
    targets_mode: str, l1: float, l2: float
) -> None:
    """Fractional-logit FISTA matches cyclic CD and KKT within LAPACK ``C = 30``."""
    rng = np.random.default_rng(42)
    x_raw = rng.normal(size=(16, 10))
    x_np = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    logits_true = 1.6 * x_np[:, 1] - 0.9 * x_np[:, 4] + 0.25
    probs = 1.0 / (1.0 + np.exp(-logits_true))
    y_np = (probs >= 0.5).astype(np.float64) if targets_mode == "binary" else probs

    w_cd, b_cd = _cyclic_cd_fractional_logit(x_np, y_np, l1_strength=l1, l2_strength=l2)

    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        y_j = jnp.asarray(y_np, dtype=jnp.float64)
        sol = fit_fractional_logit(
            x_j,
            y_j,
            l1_strength=l1,
            l2_strength=l2,
            tol=0.0,
            rtol=16.0 * u_64,
            max_iterations=2000,
        )
        assert bool(is_successful(sol.status))
        assert int(sol.stats["num_iterations"]) >= 2

        w_sol, b_sol = sol.fields["params"]
        w_np = np.asarray(w_sol)
        b_f = float(b_sol)

        # Strict objective decrease from the initial intercept-only point.
        y_bar = float(np.clip(np.mean(y_np), 1e-6, 1.0 - 1e-6))
        init_b = float(np.log(y_bar / (1.0 - y_bar)))
        init_obj = float(
            fractional_logit_smooth_loss(
                (jnp.zeros(x_np.shape[1], dtype=jnp.float64), jnp.asarray(init_b)),
                (x_j, y_j),
            )
        )
        final_obj = (
            float(sol.metrics["smooth_loss"])
            + l1 * float(np.sum(np.abs(w_np)))
            + 0.5 * l2 * float(np.dot(w_np, w_np))
        )
        assert final_obj < init_obj

        stat_ratio, cond1, _ = _fractional_logit_kkt_ratios(
            x_np, y_np, w_np, b_f, l1_strength=l1, l2_strength=l2
        )
        assert stat_ratio < 30.0, f"KKT backward ratio {stat_ratio:.2f} >= 30"

        wb_got = jnp.concatenate([w_sol, jnp.asarray([b_sol])])
        wb_ref = jnp.asarray(np.concatenate([w_cd, np.array([b_cd])]), dtype=jnp.float64)
        accuracy.assert_forward_error(
            wb_got,
            wb_ref,
            condition=cond1,
            what=f"fractional-logit ({targets_mode}, l1={l1}, l2={l2}) vs cyclic CD",
        )


def test_backtracking_and_pytree_params_match_fixed_lipschitz() -> None:
    """``lipschitz=None`` backtracking matches fixed-step FISTA on nested PyTree params."""
    rng = np.random.default_rng(7)
    x_raw = rng.normal(size=(24, 6))
    x_np = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    y_np = 1.0 / (1.0 + np.exp(-(1.2 * x_np[:, 0] - 0.8 * x_np[:, 3])))

    with jax.enable_x64(True):
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        y_j = jnp.asarray(y_np, dtype=jnp.float64)
        l1 = jnp.asarray(0.05, dtype=jnp.float64)

        def smooth(params: dict[str, jax.Array], data: tuple[jax.Array, jax.Array]) -> jax.Array:
            return fractional_logit_smooth_loss((params["w"], params["b"]), data)

        def prox(params: dict[str, jax.Array], step: jax.Array) -> dict[str, jax.Array]:
            return {"w": prox_l1(params["w"], step * l1), "b": params["b"]}

        init = {"w": jnp.zeros(6, dtype=jnp.float64), "b": jnp.zeros((), dtype=jnp.float64)}
        x_aug = jnp.concatenate([x_j, jnp.ones((24, 1), dtype=jnp.float64)], axis=1)
        lip = (jnp.linalg.norm(x_aug, ord=2) ** 2) / (4.0 * 24.0)

        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        sol_fixed = proximal_gradient(
            smooth,
            prox,
            init,
            args=(x_j, y_j),
            lipschitz=lip,
            method=ProximalGradient(tol=0.0, rtol=16.0 * u_64, max_iterations=1500),
        )
        sol_bt = proximal_gradient(
            smooth,
            prox,
            init,
            args=(x_j, y_j),
            lipschitz=None,
            method=ProximalGradient(
                tol=0.0, rtol=16.0 * u_64, eps_f=2.0 * u_64, max_iterations=1500
            ),
        )
        assert bool(is_successful(sol_fixed.status))
        assert bool(is_successful(sol_bt.status))
        assert int(sol_bt.stats["num_iterations"]) >= 2

        _, cond1, _ = _fractional_logit_kkt_ratios(
            x_np,
            y_np,
            np.asarray(sol_fixed.fields["params"]["w"]),
            float(sol_fixed.fields["params"]["b"]),
            l1_strength=0.05,
        )
        wb_fixed = jnp.concatenate(
            [sol_fixed.fields["params"]["w"], jnp.asarray([sol_fixed.fields["params"]["b"]])]
        )
        wb_bt = jnp.concatenate(
            [sol_bt.fields["params"]["w"], jnp.asarray([sol_bt.fields["params"]["b"]])]
        )
        accuracy.assert_forward_error(
            wb_bt, wb_fixed, condition=cond1, what="backtracking vs fixed Lipschitz FISTA"
        )


def test_correlated_stress_problem_converges_within_default_budget() -> None:
    """High-correlation ``rho=0.95`` problem converges within default ``max_iterations=2000``."""
    rng = np.random.default_rng(123)
    n_obs, n_feat = 50, 22
    idx = np.arange(n_feat)
    cov = 0.95 ** np.abs(idx[:, None] - idx[None, :])
    x_raw = rng.multivariate_normal(np.zeros(n_feat), cov, size=n_obs)
    x_np = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    y_np = 1.0 / (1.0 + np.exp(-(1.5 * x_np[:, 0] - 1.0 * x_np[:, 5] + 0.3)))

    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        sol = fit_fractional_logit(
            jnp.asarray(x_np, dtype=jnp.float64),
            jnp.asarray(y_np, dtype=jnp.float64),
            l1_strength=0.02,
            tol=0.0,
            rtol=16.0 * u_64,
        )
        assert bool(is_successful(sol.status))
        w_sol, b_sol = sol.fields["params"]
        stat_ratio, _, _ = _fractional_logit_kkt_ratios(
            x_np, y_np, np.asarray(w_sol), float(b_sol), l1_strength=0.02
        )
        assert stat_ratio < 30.0, f"correlated stress KKT ratio {stat_ratio:.2f} >= 30"


def test_implicit_adjoint_matches_closed_form_active_set_kkt_derivatives() -> None:
    """``jacfwd`` & ``jacrev`` match exact ``-H_AA^{-1} d_theta grad_A`` (incl. warm start & BT)."""
    rng = np.random.default_rng(11)
    n_obs, n_feat = 14, 8
    x_raw = rng.normal(size=(n_obs, n_feat))
    x_np = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    y_np = 1.0 / (1.0 + np.exp(-(1.8 * x_np[:, 2] - 1.1 * x_np[:, 6] + 0.2)))
    alpha = 0.08

    with jax.enable_x64(True):
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        y_j = jnp.asarray(y_np, dtype=jnp.float64)
        a_j = jnp.asarray(alpha, dtype=jnp.float64)

        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)

        def solve_vec(y_in: jax.Array, a_in: jax.Array) -> jax.Array:
            sol = fit_fractional_logit(
                x_j, y_in, l1_strength=a_in, tol=0.0, rtol=16.0 * u_64, max_iterations=2000
            )
            w_s, b_s = sol.fields["params"]
            return jnp.concatenate([w_s, jnp.asarray([b_s])])

        wb_star = solve_vec(y_j, a_j)
        w_np = np.asarray(wb_star[:-1])
        b_f = float(wb_star[-1])
        active = np.abs(w_np) > 0.0
        assert 1 <= int(np.sum(active)) < n_feat

        # Exact closed-form active-set KKT implicit derivatives:
        #   H_AA * d(wb_A)/dy = (1/n) * Z_A^T
        #   H_AA * d(wb_A)/dalpha = -[sign(w_A); 0]
        p = 1.0 / (1.0 + np.exp(-(x_np @ w_np + b_f)))
        z_act = np.concatenate([x_np[:, active], np.ones((n_obs, 1), dtype=np.float64)], axis=1)
        h_act = (z_act.T * ((p * (1.0 - p)) / n_obs)) @ z_act
        cond_h = float(np.linalg.cond(h_act, p=1))

        dwb_dy_act = np.linalg.solve(h_act, z_act.T / n_obs)
        dwb_dy_ref = np.zeros((n_feat + 1, n_obs), dtype=np.float64)
        act_idx = np.concatenate([active, np.array([True])])
        dwb_dy_ref[act_idx, :] = dwb_dy_act

        rhs_alpha = np.concatenate([-np.sign(w_np[active]), np.array([0.0])])
        dwb_da_ref = np.zeros(n_feat + 1, dtype=np.float64)
        dwb_da_ref[act_idx] = np.linalg.solve(h_act, rhs_alpha)

        j_dy_fwd = jax.jacfwd(solve_vec, argnums=0)(y_j, a_j)
        j_dy_rev = jax.jacrev(solve_vec, argnums=0)(y_j, a_j)
        j_da_fwd = jax.jacfwd(solve_vec, argnums=1)(y_j, a_j)
        j_da_rev = jax.jacrev(solve_vec, argnums=1)(y_j, a_j)

        accuracy.assert_forward_error(
            j_dy_fwd, jnp.asarray(dwb_dy_ref), condition=cond_h, what="jacfwd d(wb*)/dy"
        )
        accuracy.assert_forward_error(
            j_dy_rev, jnp.asarray(dwb_dy_ref), condition=cond_h, what="jacrev d(wb*)/dy"
        )
        accuracy.assert_forward_error(
            j_da_fwd, jnp.asarray(dwb_da_ref), condition=cond_h, what="jacfwd d(wb*)/dalpha"
        )
        accuracy.assert_forward_error(
            j_da_rev, jnp.asarray(dwb_da_ref), condition=cond_h, what="jacrev d(wb*)/dalpha"
        )

        # Inactive coordinates must carry exact zero derivatives in both modes.
        inactive = ~act_idx
        np.testing.assert_array_equal(np.asarray(j_dy_fwd[inactive, :]), 0.0)
        np.testing.assert_array_equal(np.asarray(j_dy_rev[inactive, :]), 0.0)
        np.testing.assert_array_equal(np.asarray(j_da_fwd[inactive]), 0.0)
        np.testing.assert_array_equal(np.asarray(j_da_rev[inactive]), 0.0)

        # Warm start x0 = x* and backtracking lipschitz=None must yield identical IFT derivatives.
        def solve_bt_warm(y_in: jax.Array) -> jax.Array:
            sol = proximal_gradient(
                fractional_logit_smooth_loss,
                lambda wb, step: (prox_l1(wb[0], step * a_j), wb[1]),
                (wb_star[:-1], wb_star[-1]),
                args=(x_j, y_in),
                lipschitz=None,
                method=ProximalGradient(
                    tol=0.0, rtol=16.0 * u_64, eps_f=2.0 * u_64, max_iterations=2000
                ),
            )
            w_s, b_s = sol.fields["params"]
            return jnp.concatenate([w_s, jnp.asarray([b_s])])

        accuracy.assert_forward_error(
            jax.jacfwd(solve_bt_warm)(y_j),
            jnp.asarray(dwb_dy_ref),
            condition=cond_h,
            what="warm-start backtracking jacfwd d(wb*)/dy",
        )
        accuracy.assert_forward_error(
            jax.jacrev(solve_bt_warm)(y_j),
            jnp.asarray(dwb_dy_ref),
            condition=cond_h,
            what="warm-start backtracking jacrev d(wb*)/dy",
        )


def test_recursive_checkpoint_adjoint_matches_implicit_adjoint() -> None:
    """``RecursiveCheckpointAdjoint`` reverse-mode gradient matches ``ImplicitAdjoint``."""
    rng = np.random.default_rng(19)
    x_raw = rng.normal(size=(12, 5))
    x_np = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    y_np = 1.0 / (1.0 + np.exp(-(1.4 * x_np[:, 1] - 0.7 * x_np[:, 3])))

    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        y_j = jnp.asarray(y_np, dtype=jnp.float64)

        def scalar_loss(
            y_in: jax.Array, adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint
        ) -> jax.Array:
            sol = fit_fractional_logit(
                x_j,
                y_in,
                l1_strength=0.08,
                tol=0.0,
                rtol=16.0 * u_64,
                max_iterations=1000,
                adjoint=adjoint,
            )
            w_s, b_s = sol.fields["params"]
            return jnp.sum(w_s * w_s) + b_s * b_s

        sol_ref = fit_fractional_logit(
            x_j, y_j, l1_strength=0.08, tol=0.0, rtol=16.0 * u_64, max_iterations=1000
        )
        w_ref, b_ref = sol_ref.fields["params"]
        _, cond_h, _ = _fractional_logit_kkt_ratios(
            x_np, y_np, np.asarray(w_ref), float(b_ref), l1_strength=0.08
        )
        g_imp = jax.grad(scalar_loss, argnums=0)(y_j, ImplicitAdjoint())
        g_chk = jax.grad(scalar_loss, argnums=0)(y_j, RecursiveCheckpointAdjoint())
        accuracy.assert_forward_error(
            g_chk, g_imp, condition=cond_h, what="RecursiveCheckpointAdjoint vs ImplicitAdjoint"
        )


def test_unconverged_solve_poisons_first_and_second_order_tangents() -> None:
    """Unconverged ``ImplicitAdjoint`` solve poisons 1st & 2nd order derivatives to ``NaN``."""
    rng = np.random.default_rng(5)
    x_np = rng.normal(size=(10, 4))
    y_np = 1.0 / (1.0 + np.exp(-x_np[:, 0]))

    with jax.enable_x64(True):
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        y_j = jnp.asarray(y_np, dtype=jnp.float64)

        def solve_unconverged(y_in: jax.Array) -> jax.Array:
            sol = fit_fractional_logit(x_j, y_in, l1_strength=0.05, tol=0.0, max_iterations=1)
            w_s, b_s = sol.fields["params"]
            return jnp.concatenate([w_s, jnp.asarray([b_s])])

        sol_1 = fit_fractional_logit(x_j, y_j, l1_strength=0.05, tol=0.0, max_iterations=1)
        assert int(sol_1.status) == int(Status.MAX_ITERS)
        assert bool(jnp.all(jnp.isfinite(solve_unconverged(y_j))))

        assert bool(jnp.all(jnp.isnan(jax.jacfwd(solve_unconverged)(y_j))))
        assert bool(jnp.all(jnp.isnan(jax.jacrev(solve_unconverged)(y_j))))

        def loss_unconverged(y_in: jax.Array) -> jax.Array:
            return jnp.sum(solve_unconverged(y_in) ** 2)

        _, hess = jax.jacfwd(jax.value_and_grad(loss_unconverged))(y_j)
        assert bool(jnp.all(jnp.isnan(hess)))


def test_float32_dtype_preservation_under_x64_and_oracle_accuracy() -> None:
    """``float32`` inputs stay ``float32`` under ``jax.enable_x64(True)`` and match ``f64``."""
    rng = np.random.default_rng(29)
    x_raw = rng.normal(size=(14, 6))
    x_np = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    y_np = 1.0 / (1.0 + np.exp(-(1.5 * x_np[:, 0] - 0.9 * x_np[:, 4])))

    with jax.enable_x64(True):
        x32 = jnp.asarray(x_np, dtype=jnp.float32)
        y32 = jnp.asarray(y_np, dtype=jnp.float32)
        x64 = jnp.asarray(x_np, dtype=jnp.float64)
        y64 = jnp.asarray(y_np, dtype=jnp.float64)

        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        sol32 = fit_fractional_logit(
            x32, y32, l1_strength=0.08, tol=0.0, rtol=16.0 * u_32, max_iterations=1000
        )
        sol64 = fit_fractional_logit(
            x64, y64, l1_strength=0.08, tol=0.0, rtol=16.0 * u_64, max_iterations=1000
        )
        w32, b32 = sol32.fields["params"]
        w64, b64 = sol64.fields["params"]

        assert w32.dtype == jnp.float32
        assert b32.dtype == jnp.float32
        assert sol32.metrics["smooth_loss"].dtype == jnp.float32
        assert bool(is_successful(sol32.status))

        _, cond1, _ = _fractional_logit_kkt_ratios(
            x_np, y_np, np.asarray(w64), float(b64), l1_strength=0.08
        )
        wb32 = jnp.concatenate([w32, jnp.asarray([b32])])
        wb64 = jnp.concatenate([w64, jnp.asarray([b64])])
        accuracy.assert_forward_error(
            wb32, wb64, condition=cond1, what="float32 vs float64 fractional-logit solution"
        )

        # Gradient dtype & accuracy against float64 oracle.
        def grad_y(x_in: jax.Array, y_in: jax.Array, rtol_val: float) -> jax.Array:
            def scalar(yi: jax.Array) -> jax.Array:
                s = fit_fractional_logit(
                    x_in, yi, l1_strength=0.08, tol=0.0, rtol=rtol_val, max_iterations=1000
                )
                ws, bs = s.fields["params"]
                return jnp.sum(ws * ws) + bs * bs

            return jax.grad(scalar)(y_in)

        g32 = grad_y(x32, y32, 16.0 * u_32)
        g64 = grad_y(x64, y64, 16.0 * u_64)
        assert g32.dtype == jnp.float32
        accuracy.assert_forward_error(
            g32, g64, condition=cond1 * cond1, what="float32 vs float64 implicit gradient"
        )


def test_jit_single_trace_and_vmap_batching() -> None:
    """``ProximalGradient`` compiles once under ``jit`` and batches cleanly under ``vmap``."""
    rng = np.random.default_rng(99)
    x_batch = jnp.asarray(rng.normal(size=(4, 10, 5)), dtype=jnp.float32)
    y_batch = jnp.asarray(1.0 / (1.0 + np.exp(-np.asarray(x_batch[:, :, 0]))), dtype=jnp.float32)

    counter = TraceCounter()

    u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)

    @jax.jit
    @counter.wrap
    def batched_solve(xb: jax.Array, yb: jax.Array) -> tuple[jax.Array, jax.Array]:
        sol = jax.vmap(
            lambda xi, yi: fit_fractional_logit(xi, yi, l1_strength=0.08, rtol=16.0 * u_32)
        )(xb, yb)
        w_b, _ = sol.fields["params"]
        return w_b, sol.status

    w1, st1 = batched_solve(x_batch, y_batch)
    w2, st2 = batched_solve(x_batch * 1.1, y_batch)
    assert counter.count == 1
    assert w1.shape == (4, 5)
    assert w2.shape == (4, 5)
    assert bool(jnp.all(is_successful(st1)))
    assert bool(jnp.all(is_successful(st2)))


@pytest.mark.parametrize("accelerated", [True, False])
def test_single_gradient_per_iteration_and_exact_kkt_stopping(accelerated: bool) -> None:
    """Loop evaluates ``value_and_grad`` once per step and certifies exact KKT at exit."""
    rng = np.random.default_rng(77)
    x_raw = rng.normal(size=(20, 8))
    x_np = (x_raw - x_raw.mean(axis=0)) / x_raw.std(axis=0)
    y_np = 1.0 / (1.0 + np.exp(-(1.4 * x_np[:, 0] - 0.8 * x_np[:, 3] + 0.15)))

    with jax.enable_x64(True):
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        y_j = jnp.asarray(y_np, dtype=jnp.float64)
        x_aug = jnp.concatenate([x_j, jnp.ones((20, 1), dtype=jnp.float64)], axis=1)
        lip = (jnp.linalg.norm(x_aug, ord=2) ** 2) / (4.0 * 20.0) + jnp.finfo(jnp.float64).eps
        l1 = jnp.asarray(0.06, dtype=jnp.float64)
        tol = 1e-10

        eval_counter = [0]

        def _inc() -> None:
            eval_counter[0] += 1

        def counted_smooth(params: tuple[jax.Array, jax.Array]) -> jax.Array:
            jax.debug.callback(_inc)
            return fractional_logit_smooth_loss(params, (x_j, y_j))

        def prox(
            params: tuple[jax.Array, jax.Array], step: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            w, b = params
            return prox_l1(w, step * l1), b

        init = (jnp.zeros(8, dtype=jnp.float64), jnp.zeros((), dtype=jnp.float64))
        sol = jax.jit(
            lambda p0: proximal_gradient(
                counted_smooth,
                prox,
                p0,
                lipschitz=lip,
                method=ProximalGradient(tol=tol, max_iterations=1500, accelerated=accelerated),
            )
        )(init)
        jax.effects_barrier()

        iters = int(sol.stats["num_iterations"])
        assert bool(is_successful(sol.status))
        assert iters >= 5
        assert float(sol.metrics["kkt_inf_norm"]) <= tol
        # 1 grad per update step + 1 certifying loop step + 1 final Solution.metrics value_and_grad.
        assert eval_counter[0] == iters + 2

        # Warm start at the certified optimum must take 0 update steps and 2 total evals.
        eval_counter[0] = 0
        sol_warm = jax.jit(
            lambda p0: proximal_gradient(
                counted_smooth,
                prox,
                p0,
                lipschitz=lip,
                method=ProximalGradient(tol=tol, max_iterations=1500, accelerated=accelerated),
            )
        )(sol.fields["params"])
        jax.effects_barrier()
        assert bool(is_successful(sol_warm.status))
        assert int(sol_warm.stats["num_iterations"]) == 0
        assert eval_counter[0] == 2


def test_float32_high_lipschitz_succeeds_via_rtol_and_never_fakes_stalled_success() -> None:
    """High-Lipschitz ``float32`` solves reach ``SUCCESS`` via ``rtol`` and never fake ``STALLED_SUCCESS``."""
    rng = np.random.default_rng(101)
    # 1. float32 Lasso with L ~ 50 and float32-achievable rtol.
    a_np = rng.normal(size=(30, 10)).astype(np.float32) * 1.3
    x_true = np.array([1.5, -1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    b_np = a_np @ x_true + 0.05 * rng.normal(size=30).astype(np.float32)
    a32 = jnp.asarray(a_np, dtype=jnp.float32)
    b32 = jnp.asarray(b_np, dtype=jnp.float32)
    lip32 = float(np.linalg.norm(a_np, ord=2) ** 2)

    def lasso_sol(b_in: jax.Array) -> jax.Array:
        sol = proximal_gradient(
            lambda w, d: 0.5 * jnp.sum((a32 @ w - d) ** 2),
            lambda w, step, _d: prox_l1(w, step * 0.5),
            jnp.zeros(10, dtype=jnp.float32),
            args=b_in,
            lipschitz=lip32,
            method=ProximalGradient(tol=1e-10, rtol=1e-5, max_iterations=2000),
        )
        return sol.fields["params"]

    sol_lasso = proximal_gradient(
        lambda w, d: 0.5 * jnp.sum((a32 @ w - d) ** 2),
        lambda w, step, _d: prox_l1(w, step * 0.5),
        jnp.zeros(10, dtype=jnp.float32),
        args=b32,
        lipschitz=lip32,
        method=ProximalGradient(tol=1e-10, rtol=1e-5, max_iterations=2000),
    )
    assert int(sol_lasso.status) == int(Status.SUCCESS)
    assert int(sol_lasso.stats["num_iterations"]) < 2000
    assert bool(jnp.all(jnp.isfinite(jax.jacrev(lasso_sol)(b32))))

    # Without rtol, unreachable float32 tol=1e-10 never claims STALLED_SUCCESS.
    sol_lasso_no_rtol = proximal_gradient(
        lambda w, d: 0.5 * jnp.sum((a32 @ w - d) ** 2),
        lambda w, step, _d: prox_l1(w, step * 0.5),
        jnp.zeros(10, dtype=jnp.float32),
        args=b32,
        lipschitz=lip32,
        method=ProximalGradient(tol=1e-10, rtol=None, max_iterations=2000),
    )
    assert not bool(is_successful(sol_lasso_no_rtol.status))

    # 2. float32 fractional logit with scaled features (L ~ 300) and rtol=1e-5.
    x_fl = (rng.normal(size=(30, 12)) * 25.0).astype(np.float32)
    y_fl = (1.0 / (1.0 + np.exp(-0.04 * x_fl[:, 0]))).astype(np.float32)
    sol_fl = fit_fractional_logit(
        jnp.asarray(x_fl, dtype=jnp.float32),
        jnp.asarray(y_fl, dtype=jnp.float32),
        l1_strength=0.1,
        rtol=1e-5,
    )
    assert int(sol_fl.status) == int(Status.SUCCESS)
    assert int(sol_fl.stats["num_iterations"]) < 2000


def test_backtracking_implicit_adjoint_uses_adapted_step_and_second_order() -> None:
    """Backtracking ``ImplicitAdjoint`` uses adapted ``final_eta`` for stiff Hessians & Hessian AD."""
    # Stiff float32 diagonal quadratic H = 1e7 * I: lipschitz=None must match lipschitz=1e7.
    h_scale = jnp.asarray(1e7, dtype=jnp.float32)
    c32 = jnp.array([2.0, -3.0, 1.5, -2.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

    u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)

    def solve_stiff(c_in: jax.Array, lip: float | None) -> jax.Array:
        return proximal_gradient(
            lambda x, d: 0.5 * h_scale * jnp.sum((x - d) ** 2),
            lambda x, step, _d: prox_l1(x, step * jnp.asarray(1e5, dtype=jnp.float32)),
            jnp.zeros(10, dtype=jnp.float32),
            args=c_in,
            lipschitz=lip,
            method=ProximalGradient(tol=1e-4, rtol=16.0 * u_32, max_iterations=500),
        ).fields["params"]

    g_bt_rev = jax.jacrev(lambda d: solve_stiff(d, None))(c32)
    g_bt_fwd = jax.jacfwd(lambda d: solve_stiff(d, None))(c32)
    g_lip_rev = jax.jacrev(lambda d: solve_stiff(d, 1e7))(c32)
    assert bool(jnp.all(jnp.isfinite(g_bt_rev)))
    assert bool(jnp.all(jnp.isfinite(g_bt_fwd)))
    accuracy.assert_forward_error(
        g_bt_rev, g_lip_rev, condition=1.0, what="backtracking stiff H=1e7 jacrev"
    )
    accuracy.assert_forward_error(
        g_bt_fwd, g_lip_rev, condition=1.0, what="backtracking stiff H=1e7 jacfwd"
    )

    # 2nd-order AD (Hessian) on backtracking ImplicitAdjoint in float64.
    with jax.enable_x64(True):
        q_diag = jnp.array([2.0, 4.0], dtype=jnp.float64)
        c64 = jnp.array([1.5, -2.0], dtype=jnp.float64)

        def loss_bt(c_in: jax.Array) -> jax.Array:
            x = proximal_gradient(
                lambda x_v, d: 0.5 * jnp.sum(q_diag * x_v * x_v) - jnp.dot(d, x_v),
                lambda x_v, _step, _d: x_v,
                jnp.zeros(2, dtype=jnp.float64),
                args=c_in,
                lipschitz=None,
                method=ProximalGradient(
                    tol=1e-12, eps_f=float(jnp.finfo(jnp.float64).eps), max_iterations=500
                ),
            ).fields["params"]
            return 0.5 * jnp.sum(x * x)

        # x* = c / q_diag => 0.5 * sum((c / q_diag)^2) => Hessian = diag(1 / q_diag^2).
        hess_bt = jax.hessian(loss_bt)(c64)
        expected_hess = jnp.diag(1.0 / (q_diag * q_diag))
        accuracy.assert_forward_error(
            hess_bt, expected_hess, condition=4.0, what="backtracking 2nd-order Hessian"
        )


def test_fractional_logit_boundary_targets_nan_knobs_and_repeated_sv_grads() -> None:
    """Reject all-0/all-1 targets & NaN knobs, allow interior constants, guard SVD grads."""
    rng = np.random.default_rng(17)
    x_np = rng.normal(size=(8, 4))
    y_ok = np.linspace(0.2, 0.8, 8)

    # 1. NaN hyperparameters fail fast with ValueError.
    dummy_prob = CompositeOptimizationProblem(
        smooth_fn=lambda x: 0.5 * jnp.sum(x * x),
        prox_fn=lambda x, step: prox_l1(x, 0.1 * step),
        initial_params=jnp.ones(2),
    )
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            solve(dummy_prob, ProximalGradient(tol=bad))
        with pytest.raises(ValueError, match="initial_step"):
            solve(dummy_prob, ProximalGradient(initial_step=bad))
        with pytest.raises(ValueError, match="l1_strength"):
            fit_fractional_logit(jnp.asarray(x_np), jnp.asarray(y_ok), l1_strength=bad)
        with pytest.raises(ValueError, match="l2_strength"):
            fit_fractional_logit(jnp.asarray(x_np), jnp.asarray(y_ok), l2_strength=bad)

    # 2. Concrete all-0 and all-1 targets fail fast (Albert & Anderson 1984 intercept separation).
    with pytest.raises(ValueError, match="constant boundary"):
        fit_fractional_logit(jnp.asarray(x_np), jnp.zeros(8), l1_strength=0.1)
    with pytest.raises(ValueError, match="constant boundary"):
        fit_fractional_logit(jnp.asarray(x_np), jnp.ones(8), l1_strength=0.1)

    with jax.enable_x64(True):
        x64 = jnp.asarray(x_np, dtype=jnp.float64)
        # 3. Traced (jitted) all-0 targets short-circuit cleanly to INITIAL_FAILURE + NaN grads.
        jitted_fl = jax.jit(
            lambda y_in: fit_fractional_logit(x64, y_in, l1_strength=0.1, max_iterations=200)
        )
        sol_zero = jitted_fl(jnp.zeros(8, dtype=jnp.float64))
        assert int(sol_zero.status) == int(Status.INITIAL_FAILURE)
        assert int(sol_zero.stats["num_iterations"]) == 0
        g_zero = jax.jit(
            jax.grad(
                lambda y_in: jnp.sum(
                    fit_fractional_logit(x64, y_in, l1_strength=0.1).fields["params"][0]
                )
            )
        )(jnp.zeros(8, dtype=jnp.float64))
        assert bool(jnp.all(jnp.isnan(g_zero)))

        # 4. Strictly interior constant target y = 0.25 has exact finite optimum w*=0, b*=logit(0.25).
        sol_const = fit_fractional_logit(
            x64, jnp.full((8,), 0.25, dtype=jnp.float64), l1_strength=0.1
        )
        assert bool(is_successful(sol_const.status))
        w_c, b_c = sol_const.fields["params"]
        accuracy.assert_forward_error(
            jnp.concatenate([w_c, jnp.asarray([b_c])]),
            jnp.array([0.0, 0.0, 0.0, 0.0, np.log(0.25 / 0.75)], dtype=jnp.float64),
            condition=1.0,
            what="interior constant target fractional logit",
        )

        # 5. Orthonormal columns (repeated singular values) -> finite grad wrt features.
        x_orth = jnp.eye(6, 4, dtype=jnp.float64)
        y_orth = jnp.linspace(0.2, 0.8, 6, dtype=jnp.float64)
        g_x = jax.grad(
            lambda xm: jnp.sum(
                fit_fractional_logit(xm, y_orth, l1_strength=0.05, l2_strength=0.1).fields[
                    "params"
                ][0]
            )
        )(x_orth)
        assert bool(jnp.all(jnp.isfinite(g_x)))


def test_unconverged_prox_l1_poisons_inactive_coords_and_checkpoint_adjoint() -> None:
    """``ImplicitAdjoint`` poisons all coords (including inactive); checkpoint poisons active."""
    with jax.enable_x64(True):
        c64 = jnp.array([2.0, -3.0, 0.05], dtype=jnp.float64)  # coord 2 inactive under lam=0.5

        def solve_bad(
            c_in: jax.Array, adj: ImplicitAdjoint | RecursiveCheckpointAdjoint
        ) -> jax.Array:
            return proximal_gradient(
                lambda x, d: 0.5 * jnp.sum((x - d) ** 2),
                lambda x, step, _d: prox_l1(x, step * 0.5),
                jnp.zeros(3, dtype=jnp.float64),
                args=c_in,
                lipschitz=1.0,
                method=ProximalGradient(tol=0.0, max_iterations=1, adjoint=adj),
            ).fields["params"]

        # ImplicitAdjoint propagates NaN across ALL coordinates (including inactive coord 2).
        g_imp = jax.grad(lambda d: jnp.sum(solve_bad(d, ImplicitAdjoint())))(c64)
        assert bool(jnp.all(jnp.isnan(g_imp))), f"expected all-NaN for ImplicitAdjoint, got {g_imp}"

        # RecursiveCheckpointAdjoint poisons active coordinates participating in the executed step.
        g_ckpt = jax.grad(lambda d: jnp.sum(solve_bad(d, RecursiveCheckpointAdjoint())))(c64)
        assert bool(jnp.all(jnp.isnan(g_ckpt[:2]))), (
            f"expected NaN on active coords for RecursiveCheckpointAdjoint, got {g_ckpt}"
        )
