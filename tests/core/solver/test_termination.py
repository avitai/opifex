"""Tests for shared solver termination criteria, noise cushion, and ECNoise."""

from __future__ import annotations

import decimal
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import is_successful, Status
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error

from opifex.core.solver import (
    DEFAULT_MAX_NO_PROGRESS,
    ecnoise,
    ImplicitAdjoint,
    is_no_progress_stalled,
    is_stationary,
    solve,
    stationarity_threshold,
    sufficient_decrease_cushion,
    termination_status,
    update_no_progress_count,
)
from opifex.optimization.control import PyTreeMPCConfig, solve_pytree_mpc
from opifex.optimization.second_order import BFGSSolver, LBFGSSolver, OptimizationProblem
from opifex.optimization.variational import three_dvar, VarConfig
from opifex.solvers import CompositeOptimizationProblem, PANOCPlus, ProximalGradient


def _decimal_cushion(f_curr: float, f_cand: float, eps_f: float) -> float:
    """Evaluate Hamaguchi-Marumo-Takeda (2026) signed Eq. (3) cushion at 60-digit precision."""
    with decimal.localcontext(prec=60):
        fc = Decimal.from_float(float(f_curr))
        fn = Decimal.from_float(float(f_cand))
        ef = Decimal.from_float(float(eps_f))
        scale = max(Decimal(1), fc, -fn)
        return float((Decimal(2) * ef * scale) / (Decimal(1) - ef))


def test_stationarity_threshold_and_is_stationary_traced_zero_retrace() -> None:
    """``stationarity_threshold`` follows RegularizedOptimization.jl with zero retracing."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        counter = TraceCounter()

        @jax.jit
        @counter.wrap
        def eval_thresh(
            res: jax.Array, atol: jax.Array, rtol: jax.Array, init_res: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            th = stationarity_threshold(atol=atol, initial_residual=init_res, rtol=rtol)
            ok = is_stationary(res, atol=atol, initial_residual=init_res, rtol=rtol)
            return th, ok

        init_r = jnp.asarray(500.0, dtype=jnp.float64)
        with counter.expect(new_traces=1):
            th1, ok1 = eval_thresh(
                jnp.asarray(1e-4, dtype=jnp.float64),
                jnp.asarray(1e-8, dtype=jnp.float64),
                jnp.asarray(1e-6, dtype=jnp.float64),
                init_r,
            )
        with counter.expect(new_traces=0):
            th2, ok2 = eval_thresh(
                jnp.asarray(1e-2, dtype=jnp.float64),
                jnp.asarray(1e-7, dtype=jnp.float64),
                jnp.asarray(1e-5, dtype=jnp.float64),
                init_r,
            )

        assert_forward_error(
            th1, jnp.asarray(1e-8 + 1e-6 * 500.0, dtype=jnp.float64), condition=2.0, what="th1"
        )
        assert_forward_error(
            th2, jnp.asarray(1e-7 + 1e-5 * 500.0, dtype=jnp.float64), condition=2.0, what="th2"
        )
        assert bool(ok1)
        assert not bool(ok2)

        # rtol=None uses pure absolute threshold.
        th_abs = stationarity_threshold(atol=1e-6, initial_residual=init_r, rtol=None)
        assert float(th_abs) == 1e-6

    with jax.enable_x64(True):
        init_r_nan = jnp.asarray(500.0, dtype=jnp.float64)
        assert not bool(
            is_stationary(
                jnp.asarray(jnp.nan, dtype=jnp.float64),
                atol=1e-6,
                initial_residual=init_r_nan,
                rtol=1e-3,
            )
        )


def test_no_progress_counter_and_termination_status() -> None:
    """Bitwise-unchanged iterate counter triggers ``Status.STALLED`` after ``max_no_progress``."""
    assert DEFAULT_MAX_NO_PROGRESS == 10
    x = jnp.array([1.0, -2.0], dtype=jnp.float32)
    x_moved = jnp.array([1.0, -2.0 + 1e-6], dtype=jnp.float32)
    count = jnp.int32(0)

    for step in range(1, DEFAULT_MAX_NO_PROGRESS + 1):
        count = update_no_progress_count(x, x, count, active=jnp.bool_(True))
        assert int(count) == step
        assert not bool(is_no_progress_stalled(count))

    # Exceeding max_no_progress triggers STALLED (never STALLED_SUCCESS).
    count_exceeded = update_no_progress_count(x, x, count, active=jnp.bool_(True))
    assert int(count_exceeded) == DEFAULT_MAX_NO_PROGRESS + 1
    assert bool(is_no_progress_stalled(count_exceeded))
    st = termination_status(
        has_nonfinite=jnp.bool_(False),
        converged=jnp.bool_(False),
        stalled=is_no_progress_stalled(count_exceeded),
    )
    assert int(st) == int(Status.STALLED)
    assert not bool(is_successful(st))

    # Any progress resets count to zero.
    reset_count = update_no_progress_count(x, x_moved, count_exceeded, active=jnp.bool_(True))
    assert int(reset_count) == 0

    # Inactive lane freezes counter.
    frozen = update_no_progress_count(x, x, jnp.int32(3), active=jnp.bool_(False))
    assert int(frozen) == 3


def test_sufficient_decrease_cushion_formula_and_transforms() -> None:
    """``sufficient_decrease_cushion`` matches Hamaguchi-Marumo-Takeda (2026) under jit/vmap/grad."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        f_curr = jnp.asarray(-12.5, dtype=jnp.float64)
        f_cand = jnp.asarray(-14.25, dtype=jnp.float64)
        # Default eps_f=None yields exact zero cushion.
        zero_c = sufficient_decrease_cushion(f_curr, f_cand, eps_f=None)
        assert float(zero_c) == 0.0
        assert zero_c.dtype == jnp.float64

        counter = TraceCounter()

        @jax.jit
        @counter.wrap
        def eval_cushion(fc: jax.Array, fn: jax.Array, ef: jax.Array) -> jax.Array:
            return sufficient_decrease_cushion(fc, fn, eps_f=ef)

        with counter.expect(new_traces=1):
            c1 = eval_cushion(f_curr, f_cand, jnp.asarray(1e-4, dtype=jnp.float64))
        with counter.expect(new_traces=0):
            c2 = eval_cushion(f_curr, f_cand, jnp.asarray(1e-2, dtype=jnp.float64))

        ref1 = _decimal_cushion(-12.5, -14.25, 1e-4)
        ref2 = _decimal_cushion(-12.5, -14.25, 1e-2)
        assert_forward_error(c1, jnp.asarray(ref1, dtype=jnp.float64), condition=4.0, what="c1")
        assert_forward_error(c2, jnp.asarray(ref2, dtype=jnp.float64), condition=4.0, what="c2")

        # Scale floors at 1.0 for small |f|.
        c_small = eval_cushion(
            jnp.asarray(0.1, dtype=jnp.float64),
            jnp.asarray(-0.2, dtype=jnp.float64),
            jnp.asarray(0.2, dtype=jnp.float64),
        )
        # 2 * 0.2 * 1.0 / (1 - 0.2) = 0.5 exactly.
        assert_forward_error(
            c_small, jnp.asarray(0.5, dtype=jnp.float64), condition=2.0, what="small-f floor"
        )

        # Signed Eq. (3) regression rows (HirokiHamaguchi/qnlab qn_ntrqn.py:110):
        # an increase in f_cand must not enlarge the relaxation.
        for fc_val, fn_val in ((100.0, 1000.0), (-100.0, -90.0), (100.0, 102.05)):
            got_row = eval_cushion(
                jnp.asarray(fc_val, dtype=jnp.float64),
                jnp.asarray(fn_val, dtype=jnp.float64),
                jnp.asarray(1e-2, dtype=jnp.float64),
            )
            ref_row = _decimal_cushion(fc_val, fn_val, 1e-2)
            assert_forward_error(
                got_row,
                jnp.asarray(ref_row, dtype=jnp.float64),
                condition=4.0,
                what=f"signed Eq.(3) ({fc_val}, {fn_val})",
            )
        # Third row: trial 102.05 must be rejected against 100 + Delta_k (2.0202...) at ~0 slope.
        c_third = eval_cushion(
            jnp.asarray(100.0, dtype=jnp.float64),
            jnp.asarray(102.05, dtype=jnp.float64),
            jnp.asarray(1e-2, dtype=jnp.float64),
        )
        assert not bool(jnp.asarray(102.05, dtype=jnp.float64) <= 100.0 + c_third)

        # vmap + grad w.r.t. eps_f: d/deps [2 eps S / (1 - eps)] = 2 S / (1 - eps)^2.
        efs = jnp.array([1e-5, 1e-3, 1e-1], dtype=jnp.float64)
        grads = jax.jit(
            jax.vmap(jax.grad(lambda e: sufficient_decrease_cushion(f_curr, f_cand, e)))
        )(efs)
        expected_grads = 2.0 * 14.25 / ((1.0 - efs) ** 2)
        assert_forward_error(grads, expected_grads, condition=8.0, what="cushion grad")


def test_ecnoise_more_wild_reference_and_vmap_jit() -> None:
    """``ecnoise`` matches Moré & Wild (2011) / POptUS CNoise across inform codes 1, 2, 3."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        # inform=3: spread too large (> 0.1 relative variation).
        eps_spread, inf_spread = jax.jit(ecnoise)(jnp.linspace(1.0, 2.0, 7, dtype=jnp.float64))
        assert int(inf_spread) == 3
        assert float(eps_spread) == 0.0

        # inform=2: constant values (all first differences zero).
        eps_const, inf_const = jax.jit(ecnoise)(jnp.full((7,), 3.0, dtype=jnp.float64))
        assert int(inf_const) == 2
        assert float(eps_const) == 0.0

        # inform=1: alternating values [1.0, 1.01, ...], exact level[0] = 0.01 / sqrt(2).
        alt = jnp.array([1.0, 1.01, 1.0, 1.01, 1.0, 1.01, 1.0], dtype=jnp.float64)
        eps_alt, inf_alt = jax.jit(ecnoise)(alt)
        assert int(inf_alt) == 1
        with decimal.localcontext(prec=60):
            exact_alt = float(Decimal("0.01") / Decimal(2).sqrt())
        assert_forward_error(
            eps_alt, jnp.asarray(exact_alt, dtype=jnp.float64), condition=4.0, what="ecnoise alt"
        )

        # Synthetic smooth function + known noise levels under vmap(jit(ecnoise)).
        rng = np.random.default_rng(7)
        sigmas = np.array([1e-6, 1e-4, 1e-2], dtype=np.float64)
        ts = np.linspace(-3e-5, 3e-5, 7, dtype=np.float64)
        base = 2.5 + 0.1 * ts + 0.05 * ts**2
        # Deterministic zero-mean alternating-plus-jitter noise with exact RMS sigma.
        raw_pat = np.array([1.0, -1.2, 0.9, -0.8, 1.1, -1.0, 0.7], dtype=np.float64)
        raw_pat -= raw_pat.mean()
        raw_pat /= np.sqrt(np.mean(raw_pat**2))
        batch = jnp.asarray(base[None, :] + sigmas[:, None] * raw_pat[None, :], dtype=jnp.float64)
        est_batch, inf_batch = jax.jit(jax.vmap(ecnoise))(batch)
        assert np.all(np.asarray(inf_batch) == 1)
        # Moré & Wild (2011) order-of-magnitude noise consistency (factor of 4 band).
        ratios = np.asarray(est_batch) / sigmas
        assert np.all((ratios >= 0.25) & (ratios <= 4.0)), f"unexpected noise ratios: {ratios}"
        _ = rng

    # Non-finite input returns (0.0, 3).
    with jax.enable_x64(True):
        bad = jnp.array([1.0, 1.01, jnp.nan, 1.01, 1.0, 1.01, 1.0], dtype=jnp.float64)
        eps_bad, inf_bad = jax.jit(ecnoise)(bad)
        assert int(inf_bad) == 3
        assert float(eps_bad) == 0.0


def test_float32_quadratic_l500_succeeds_via_rtol_on_panoc_and_proximal_gradient() -> None:
    """Float32 convex quadratic with ``L = 500`` reaches ``Status.SUCCESS`` via ``rtol``."""
    target = jnp.array([1.3, -2.7, 0.3, -1.1], dtype=jnp.float32)
    x0 = jnp.zeros((4,), dtype=jnp.float32)
    h = jnp.array([500.0, 200.0, 50.0, 10.0], dtype=jnp.float32)
    lip = jnp.float32(500.0)

    def smooth(x: jax.Array, tgt: jax.Array) -> jax.Array:
        d = x - tgt
        return jnp.float32(0.5) * jnp.sum(h * (d * d))

    def prox_id(x: jax.Array, _step: jax.Array) -> jax.Array:
        return x

    # Both PANOCPlus and ProximalGradient succeed with float32-appropriate rtol.
    panoc_method = PANOCPlus(max_iterations=100, tol=1e-6, rtol=1e-5, lbfgs_memory=5)
    pg_method = ProximalGradient(max_iterations=400, tol=1e-6, rtol=1e-5)

    for name, method in (("PANOCPlus", panoc_method), ("ProximalGradient", pg_method)):
        prob = CompositeOptimizationProblem(
            smooth_fn=smooth,
            prox_fn=prox_id,
            initial_params=x0,
            args=target,
            lipschitz=lip if name == "ProximalGradient" else None,
        )
        sol = solve(prob, method)
        assert int(sol.status) == int(Status.SUCCESS), f"{name} got status={int(sol.status)}"
        # Condition number of diag(500, 200, 50, 10) is 50; rtol=1e-5 => forward error <= 50 * rtol.
        assert_forward_error(sol.fields["params"], target, condition=500.0, what=f"{name} L=500")
        jac = jax.jacrev(
            lambda t, m=method, use_lip=(name == "ProximalGradient"): solve(
                CompositeOptimizationProblem(
                    smooth_fn=smooth,
                    prox_fn=prox_id,
                    initial_params=x0,
                    args=t,
                    lipschitz=lip if use_lip else None,
                ),
                m,
            ).fields["params"]
        )(target)
        assert_forward_error(
            jac, jnp.eye(4, dtype=jnp.float32), condition=50.0, what=f"{name} IFT jac"
        )


def test_unreachable_atol_with_rtol_none_reports_stalled_never_success() -> None:
    """Unreachable ``atol`` with ``rtol=None`` reports ``Status.STALLED`` on all three solvers."""
    target = jnp.array([1.3, -2.7, 0.3, -1.1], dtype=jnp.float32)
    x0 = jnp.zeros((4,), dtype=jnp.float32)
    h = jnp.array([500.0, 200.0, 50.0, 10.0], dtype=jnp.float32)
    lip = jnp.float32(500.0)

    def smooth(x: jax.Array, tgt: jax.Array) -> jax.Array:
        d = x - tgt
        return jnp.float32(0.5) * jnp.sum(h * (d * d))

    def prox_id(x: jax.Array, _step: jax.Array) -> jax.Array:
        return x

    comp_prob_panoc = CompositeOptimizationProblem(
        smooth_fn=smooth, prox_fn=prox_id, initial_params=x0, args=target
    )
    comp_prob_pg = CompositeOptimizationProblem(
        smooth_fn=smooth, prox_fn=prox_id, initial_params=x0, args=target, lipschitz=lip
    )
    # Use anisotropic quartic for L-BFGS where exact float32 minimum leaves nonzero residual.
    aniso_x0 = jnp.array([5e-6, 100.0], dtype=jnp.float32)
    aniso_c = jnp.zeros((2,), dtype=jnp.float32)

    def aniso_obj(x: jax.Array, c: jax.Array) -> jax.Array:
        return (
            jnp.float32(0.5e7) * (x[0] - c[0]) ** 2
            + jnp.float32(0.5) * (x[1] - c[1]) ** 2
            + jnp.float32(0.25) * (x[1] - c[1]) ** 4
        )

    sol_panoc = solve(comp_prob_panoc, PANOCPlus(max_iterations=200, tol=1e-10, rtol=None))
    sol_pg = solve(comp_prob_pg, ProximalGradient(max_iterations=200, tol=1e-10, rtol=None))
    aniso_prob = OptimizationProblem(objective_fn=aniso_obj, initial_params=aniso_x0, args=aniso_c)
    sol_lbfgs = solve(
        aniso_prob,
        LBFGSSolver(memory_size=5, max_iterations=80, atol=1e-12, rtol=None),
    )
    sol_bfgs = solve(
        aniso_prob,
        BFGSSolver(max_iterations=80, atol=1e-12, rtol=None),
    )

    for name, sol in (
        ("PANOCPlus", sol_panoc),
        ("ProximalGradient", sol_pg),
        ("LBFGSSolver", sol_lbfgs),
        ("BFGSSolver", sol_bfgs),
    ):
        assert int(sol.status) == int(Status.STALLED), f"{name} returned status={int(sol.status)}"
        assert not bool(is_successful(sol.status))

    # Stalled solves must poison implicit tangents to NaN.
    jac_pg = jax.jacrev(
        lambda t: solve(
            CompositeOptimizationProblem(
                smooth_fn=smooth, prox_fn=prox_id, initial_params=x0, args=t, lipschitz=lip
            ),
            ProximalGradient(max_iterations=200, tol=1e-10, rtol=None),
        ).fields["params"]
    )(target)
    assert bool(jnp.all(jnp.isnan(jac_pg)))


def test_traced_tolerances_and_eps_f_do_not_retrace_solvers() -> None:
    """Changing traced tolerances (and quasi-Newton ``eps_f``) compiles once across all solvers."""
    with jax.enable_x64(True):
        target = jnp.array([1.2, -0.8, 0.5], dtype=jnp.float64)
        x0 = jnp.zeros((3,), dtype=jnp.float64)

        def smooth(x: jax.Array) -> jax.Array:
            return jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - target) ** 2)

        def prox_id(x: jax.Array, _step: jax.Array) -> jax.Array:
            return x

        comp_prob = CompositeOptimizationProblem(
            smooth_fn=smooth, prox_fn=prox_id, initial_params=x0
        )
        opt_prob = OptimizationProblem(objective_fn=smooth, initial_params=x0)

        for name, make_prox_solver in (
            (
                "ProximalGradient",
                lambda a, r: solve(
                    comp_prob, ProximalGradient(max_iterations=50, tol=a, rtol=r)
                ).fields["params"],
            ),
            (
                "PANOCPlus",
                lambda a, r: solve(comp_prob, PANOCPlus(max_iterations=50, tol=a, rtol=r)).fields[
                    "params"
                ],
            ),
        ):
            counter = TraceCounter()
            jitted = jax.jit(counter.wrap(make_prox_solver))
            with counter.expect(new_traces=1):
                out1 = jitted(
                    jnp.asarray(1e-8, dtype=jnp.float64),
                    jnp.asarray(1e-8, dtype=jnp.float64),
                )
            with counter.expect(new_traces=0):
                out2 = jitted(
                    jnp.asarray(1e-10, dtype=jnp.float64),
                    jnp.asarray(1e-9, dtype=jnp.float64),
                )
            assert_forward_error(out1, target, condition=16.0, what=f"{name} trace1")
            assert_forward_error(out2, target, condition=16.0, what=f"{name} trace2")

        for name, make_qn_solver in (
            (
                "LBFGSSolver",
                lambda a, r, e: solve(
                    opt_prob, LBFGSSolver(memory_size=5, max_iterations=50, atol=a, rtol=r, eps_f=e)
                ).fields["params"],
            ),
            (
                "BFGSSolver",
                lambda a, r, e: solve(
                    opt_prob, BFGSSolver(max_iterations=50, atol=a, rtol=r, eps_f=e)
                ).fields["params"],
            ),
        ):
            counter = TraceCounter()
            jitted = jax.jit(counter.wrap(make_qn_solver))
            with counter.expect(new_traces=1):
                out1 = jitted(
                    jnp.asarray(1e-8, dtype=jnp.float64),
                    jnp.asarray(1e-8, dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                )
            with counter.expect(new_traces=0):
                out2 = jitted(
                    jnp.asarray(1e-10, dtype=jnp.float64),
                    jnp.asarray(1e-9, dtype=jnp.float64),
                    jnp.asarray(1e-12, dtype=jnp.float64),
                )
            assert_forward_error(out1, target, condition=16.0, what=f"{name} trace1")
            assert_forward_error(out2, target, condition=16.0, what=f"{name} trace2")


def test_ecnoise_composition_with_cushion_and_quasi_newton_solvers() -> None:
    """``ecnoise`` ``noise_level`` feeds ``sufficient_decrease_cushion`` and L-BFGS/BFGS ``eps_f``."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        target = jnp.array([1.5, -0.75, 0.25], dtype=jnp.float64)
        noise_amp = jnp.asarray(1e-5, dtype=jnp.float64)
        # Step h = 1e-5 along offsets: freq * h = 2.9 rad/step produces sign-alternating
        # high-frequency deterministic ripple so ECNoise identifies inform == 1.
        freq = jnp.asarray(2.9e5, dtype=jnp.float64)

        def noisy_obj(x: jax.Array) -> jax.Array:
            clean = jnp.asarray(0.5, dtype=x.dtype) * jnp.sum((x - target) ** 2)
            # High-frequency deterministic ripple bounded by noise_amp with zero gradient impact
            # via stop_gradient so only objective evaluations carry noise (Eq. 2).
            ripple = noise_amp * jnp.sin(freq * jnp.sum(x))
            return clean + jax.lax.stop_gradient(ripple)

        x0 = jnp.zeros((3,), dtype=jnp.float64)
        direction = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        offsets = jnp.linspace(-3e-5, 3e-5, 7, dtype=jnp.float64)
        samples = jax.vmap(lambda t: noisy_obj(x0 + t * direction))(offsets)
        noise_level, inform = jax.jit(ecnoise)(samples)
        assert int(inform) == 1
        assert 0.0 < float(noise_level) < 1.0

        # Since noise_level < 1, eps_f = noise_level satisfies Eq. (2) conservatively for |f| > 1.
        cushion = sufficient_decrease_cushion(noisy_obj(x0), noisy_obj(target), eps_f=noise_level)
        assert float(cushion) > 0.0

        prob = OptimizationProblem(objective_fn=noisy_obj, initial_params=x0)
        for name, solver in (
            ("LBFGSSolver", LBFGSSolver(max_iterations=80, atol=1e-7, eps_f=noise_level)),
            ("BFGSSolver", BFGSSolver(max_iterations=80, atol=1e-7, eps_f=noise_level)),
        ):
            sol = jax.jit(lambda s=solver: solve(prob, s))()
            assert int(sol.status) == int(Status.SUCCESS), f"{name} got status={int(sol.status)}"
            # For H = I and stop_gradient ripple, ||grad(x*)||_inf == ||x* - target||_inf <= atol.
            assert float(jnp.max(jnp.abs(sol.fields["params"] - target))) <= 1e-7


def test_variational_adam_uses_shared_stationarity_without_stall_as_success() -> None:
    """Variational Adam inner loop uses shared ``is_stationary`` and never fakes stall-as-success."""
    with jax.enable_x64(True):
        bg = jnp.array([2.0, -1.5], dtype=jnp.float64)
        obs = jnp.array([0.0, 0.0], dtype=jnp.float64)
        # Tiny learning rate makes last_step ~ 1e-16 while gradient norm stays O(1):
        # shared stationarity must mark unconverged and poison ImplicitAdjoint tangents to NaN.
        cfg_tiny_lr = VarConfig(
            num_steps=3,
            learning_rate=1e-16,
            solver="adam",
            adjoint=ImplicitAdjoint(),
            atol=1e-8,
            rtol=None,
        )
        grad_unconv = jax.grad(
            lambda x_b: jnp.sum(three_dvar(x_b, obs, lambda x: x, config=cfg_tiny_lr))
        )(bg)
        assert bool(jnp.all(jnp.isnan(grad_unconv)))

        # Converged Adam solve under shared is_stationary keeps finite accurate IFT gradient (0.5).
        cfg_conv = VarConfig(
            num_steps=400,
            learning_rate=0.1,
            solver="adam",
            adjoint=ImplicitAdjoint(),
            atol=1e-6,
            rtol=None,
        )
        grad_conv = jax.grad(
            lambda x_b: jnp.sum(three_dvar(x_b, obs, lambda x: x, config=cfg_conv))
        )(bg)
        assert bool(jnp.all(jnp.isfinite(grad_conv)))
        assert_forward_error(
            grad_conv,
            jnp.full((2,), 0.5, dtype=jnp.float64),
            condition=2.0,
            what="variational Adam converged IFT grad",
        )


def test_pytree_mpc_forwards_rtol_on_panoc_branch_in_float32() -> None:
    """``solve_pytree_mpc`` forwards ``config.rtol`` to ``PANOCPlus`` for float32 box MPC."""
    x0 = jnp.array([2.0], dtype=jnp.float32)
    u0 = jnp.zeros((2, 1), dtype=jnp.float32)
    bounds = (jnp.full((2, 1), -10.0, dtype=jnp.float32), jnp.full((2, 1), 10.0, dtype=jnp.float32))

    def step(s: jax.Array, u: jax.Array) -> jax.Array:
        return s + u

    def stage_cost(states: jax.Array, ctrls: jax.Array) -> jax.Array:
        return jnp.float32(250.0) * jnp.sum((states - jnp.float32(0.5)) ** 2) + jnp.float32(
            250.0
        ) * jnp.sum(ctrls**2)

    cfg = PyTreeMPCConfig(
        horizon=2,
        max_iterations=100,
        atol=1e-6,
        rtol=1e-5,
        solver="lbfgs",
    )
    res = solve_pytree_mpc(
        x0,
        u0,
        step,
        stage_cost,
        cfg,
        control_bounds=bounds,
    )
    assert bool(res.converged)


def test_validation_rejects_invalid_rtol_eps_f_and_max_no_progress() -> None:
    """Invalid tolerance, noise level, and stall budgets raise ``ValueError`` eagerly."""
    prob = CompositeOptimizationProblem(
        smooth_fn=lambda x: jnp.sum(x**2),
        prox_fn=lambda x, _s: x,
        initial_params=jnp.zeros((2,), dtype=jnp.float32),
    )
    opt_prob = OptimizationProblem(
        objective_fn=lambda x: jnp.sum(x**2),
        initial_params=jnp.zeros((2,), dtype=jnp.float32),
    )
    with pytest.raises(ValueError, match="rtol"):
        solve(prob, ProximalGradient(rtol=-1e-3))
    with pytest.raises(ValueError, match="max_no_progress"):
        solve(prob, PANOCPlus(max_no_progress=0))
    with pytest.raises(ValueError, match="eps_f"):
        solve(opt_prob, LBFGSSolver(eps_f=1.0))
    with pytest.raises(ValueError, match="max_no_progress"):
        solve(opt_prob, LBFGSSolver(max_no_progress=0))
    with pytest.raises(ValueError, match="eps_f"):
        solve(opt_prob, BFGSSolver(eps_f=1.0))
    with pytest.raises(ValueError, match="max_no_progress"):
        solve(opt_prob, BFGSSolver(max_no_progress=0))
