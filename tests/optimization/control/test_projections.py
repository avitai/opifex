"""Tests for differentiable Euclidean projection onto coupled box and slew-rate bounds."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error

from opifex.optimization.control import (
    is_box_and_slew_feasible,
    project_box_and_slew,
    tighten_slew_reachability_tube,
)


class TestSlewReachabilityAndFeasibility:
    """Tests for reachability-tube tightening and feasibility certification."""

    def test_tightens_tube_and_detects_infeasibility(self) -> None:
        with jax.enable_x64(True):
            lo = jnp.array([[0.0], [0.0], [5.0]], dtype=jnp.float64)
            hi = jnp.array([[1.0], [6.0], [6.0]], dtype=jnp.float64)
            tube_lo, tube_hi, feas = tighten_slew_reachability_tube(
                lo, hi, jnp.asarray(2.5, dtype=jnp.float64)
            )
            assert bool(feas)
            # Step 2 requires >= 5.0, so step 1 must be >= 2.5 and step 0 >= 0.0.
            assert_forward_error(
                tube_lo[:, 0],
                jnp.array([0.0, 2.5, 5.0], dtype=jnp.float64),
                condition=10.0,
                what="tightened lower tube",
            )
            assert_forward_error(
                tube_hi[:, 0],
                jnp.array([1.0, 3.5, 6.0], dtype=jnp.float64),
                condition=10.0,
                what="tightened upper tube",
            )

            # With delta = 1.0, step 0 <= 1.0 cannot reach step 2 >= 5.0 in two steps.
            _, _, infeas = tighten_slew_reachability_tube(
                lo, hi, jnp.asarray(1.0, dtype=jnp.float64)
            )
            assert not bool(infeas)

    def test_is_box_and_slew_feasible_checks_anchored_step(self) -> None:
        prev = jnp.array([0.0], dtype=jnp.float32)
        assert bool(
            is_box_and_slew_feasible((4, 1), jnp.float32, prev, bounds=(-1.0, 1.0), slew_bound=0.5)
        )
        # Anchor prev=0.0 with slew=0.2 cannot reach box [0.5, 1.0] at t=0.
        assert not bool(
            is_box_and_slew_feasible((4, 1), jnp.float32, prev, bounds=(0.5, 1.0), slew_bound=0.2)
        )
        # Slew-free path checks box validity only.
        assert bool(
            is_box_and_slew_feasible(
                (3, 2), jnp.float32, jnp.zeros((2,)), bounds=(-2.0, 2.0), slew_bound=None
            )
        )
        assert not bool(
            is_box_and_slew_feasible(
                (3, 2), jnp.float32, jnp.zeros((2,)), bounds=(2.0, 1.0), slew_bound=None
            )
        )


class TestProjectBoxAndSlew:
    """Primal optimality, dual-mode AD, vmap, and JIT tests for project_box_and_slew."""

    def test_satisfies_box_slew_and_anchor_constraints_in_float64(self) -> None:
        with jax.enable_x64(True):
            y = jnp.array([0.0, 2.5, -1.8, 3.2, 0.4, -2.1], dtype=jnp.float64)
            prev = jnp.asarray(0.2, dtype=jnp.float64)
            delta = 0.6
            proj = project_box_and_slew(y, prev, bounds=(-1.5, 1.5), slew_bound=delta)

            assert proj.dtype == jnp.float64
            assert proj.shape == y.shape
            assert float(jnp.min(proj)) >= -1.5 - 1e-11
            assert float(jnp.max(proj)) <= 1.5 + 1e-11
            assert float(jnp.abs(proj[0] - prev)) <= delta + 1e-11
            assert float(jnp.max(jnp.abs(jnp.diff(proj)))) <= delta + 1e-11
            # Idempotence: projecting an already-feasible point is an exact identity.
            reproj = project_box_and_slew(proj, prev, bounds=(-1.5, 1.5), slew_bound=delta)
            assert_forward_error(reproj, proj, condition=10.0, what="projection idempotence")

    def test_matches_analytical_projection_on_coupled_slew_chain(self) -> None:
        """Two-point slew-active projection ``|a_1 - a_0| <= delta`` has closed-form midpoint."""
        with jax.enable_x64(True):
            y = jnp.array([0.0, 4.0], dtype=jnp.float64)
            prev = jnp.asarray(1.5, dtype=jnp.float64)
            delta = 1.0
            # Unconstrained midpoint is [1.5, 2.5] (since |1.5 - 1.5| = 0 <= 1.0).
            proj = project_box_and_slew(y, prev, bounds=None, slew_bound=delta)
            expected = jnp.array([1.5, 2.5], dtype=jnp.float64)
            assert_forward_error(
                proj, expected, condition=10.0, what="two-point analytical slew projection"
            )

    def test_jvp_grad_and_vmap_match_central_finite_differences(self) -> None:
        with jax.enable_x64(True):
            y = jnp.array([[0.1, -0.2], [2.4, 1.6], [-1.3, 0.9], [1.9, -2.2]], dtype=jnp.float64)
            prev = jnp.array([0.0, 0.0], dtype=jnp.float64)
            delta = 0.7

            def objective(seq: jax.Array) -> jax.Array:
                proj = project_box_and_slew(seq, prev, bounds=(-1.2, 1.2), slew_bound=delta)
                weights = jnp.arange(1, seq.size + 1, dtype=jnp.float64).reshape(seq.shape)
                return jnp.sum(weights * proj**2)

            grad_ad = np.asarray(jax.grad(objective)(y))
            tangent = jnp.ones_like(y) * 0.1
            _, jvp_val = jax.jvp(objective, (y,), (tangent,))
            assert float(jvp_val) == pytest.approx(
                float(np.sum(grad_ad * np.asarray(tangent))), rel=1e-9, abs=1e-9
            )

            # On the interior of an active polyhedral face, projection is affine so the
            # quadratic objective has zero O(eps^2) central-FD truncation error; eps=1e-4
            # stays inside the face while keeping FD cancellation error O(u / eps) ~ 1e-12.
            eps = 1e-4
            fd = np.zeros_like(grad_ad)
            for i in range(y.shape[0]):
                for j in range(y.shape[1]):
                    e = jnp.zeros_like(y).at[i, j].set(eps)
                    fd[i, j] = (float(objective(y + e)) - float(objective(y - e))) / (2.0 * eps)
            assert_forward_error(
                jnp.asarray(grad_ad),
                jnp.asarray(fd),
                condition=1e5,
                what="active-face polyhedral gradient vs central FD",
            )

            # vmap(grad) == grad(vmap) consistency.
            y_batch = jnp.stack([y, -0.7 * y])
            g_vmap = jax.vmap(jax.grad(objective))(y_batch)
            g_sum = jax.grad(lambda batch: jnp.sum(jax.vmap(objective)(batch)))(y_batch)
            assert_forward_error(g_vmap, g_sum, condition=10.0, what="vmap(grad) vs grad(vmap)")

    def test_horizon_one_slew_none_infeasible_nan_tangent_and_jit_single_trace(self) -> None:
        # Horizon 1 and slew_bound=None edge cases.
        y1 = jnp.array([[3.0, -3.0]], dtype=jnp.float32)
        p1 = project_box_and_slew(
            y1, jnp.zeros((2,), dtype=jnp.float32), bounds=(-1.0, 1.0), slew_bound=0.5
        )
        np.testing.assert_allclose(np.asarray(p1), np.array([[0.5, -0.5]], dtype=np.float32))

        p_noslew = project_box_and_slew(
            y1, jnp.zeros((2,), dtype=jnp.float32), bounds=(-1.0, 1.0), slew_bound=None
        )
        np.testing.assert_allclose(np.asarray(p_noslew), np.array([[1.0, -1.0]], dtype=np.float32))

        # Infeasible constraints must fail-closed by poisoning tangents with NaN.
        g_infeas = jax.grad(
            lambda seq: jnp.sum(
                project_box_and_slew(
                    seq,
                    jnp.asarray(0.0, dtype=jnp.float32),
                    bounds=(2.0, 3.0),
                    slew_bound=0.5,
                )
            )
        )(jnp.array([2.5, 2.5], dtype=jnp.float32))
        assert bool(jnp.all(jnp.isnan(g_infeas)))

        # Single-trace JIT invariance.
        counter = TraceCounter()
        jitted = jax.jit(
            counter.wrap(
                lambda seq, prev: project_box_and_slew(
                    seq, prev, bounds=(-1.5, 1.5), slew_bound=0.4
                )
            )
        )
        with counter.expect(new_traces=1):
            jitted(jnp.linspace(-2.0, 2.0, 6), jnp.asarray(0.0))
        with counter.expect(new_traces=0):
            jitted(jnp.linspace(2.0, -2.0, 6), jnp.asarray(0.1))

    def test_rejects_negative_slew_bound_or_empty_horizon(self) -> None:
        with pytest.raises(ValueError, match="slew_bound"):
            project_box_and_slew(jnp.ones((3,)), jnp.asarray(0.0), bounds=None, slew_bound=-0.1)
        with pytest.raises(ValueError, match="horizon"):
            project_box_and_slew(jnp.ones((0,)), jnp.asarray(0.0), bounds=None, slew_bound=0.5)

    def test_traced_slew_bound_under_jit_does_not_concretize(self) -> None:
        """Both feasibility check and projection accept traced slew_bound inside jax.jit."""
        y = jnp.linspace(-2.0, 2.0, 6, dtype=jnp.float32)
        prev = jnp.asarray(0.0, dtype=jnp.float32)

        feas_fn = jax.jit(
            lambda delta: is_box_and_slew_feasible(
                y.shape, y.dtype, prev, bounds=(-1.5, 1.5), slew_bound=delta
            )
        )
        proj_fn = jax.jit(
            lambda seq, delta: project_box_and_slew(seq, prev, bounds=(-1.5, 1.5), slew_bound=delta)
        )

        assert bool(feas_fn(jnp.asarray(0.4, dtype=jnp.float32)))
        assert not bool(feas_fn(jnp.asarray(-0.1, dtype=jnp.float32)))
        # Tiny negative or NaN traced delta must remain infeasible even when prev ± delta rounds.
        assert not bool(
            jax.jit(
                lambda d: is_box_and_slew_feasible(
                    (1,), jnp.float32, jnp.asarray(100.0, dtype=jnp.float32), (0.0, 200.0), d
                )
            )(jnp.asarray(-1e-7, dtype=jnp.float32))
        )
        assert not bool(
            jax.jit(
                lambda d: is_box_and_slew_feasible(
                    (6,), jnp.float32, jnp.asarray(100.0, dtype=jnp.float32), (0.0, 200.0), d
                )
            )(jnp.asarray(-1e-7, dtype=jnp.float32))
        )
        assert not bool(
            jax.jit(
                lambda d: is_box_and_slew_feasible(
                    (4,), jnp.float32, jnp.asarray(0.0, dtype=jnp.float32), (-1.0, 1.0), d
                )
            )(jnp.asarray(jnp.nan, dtype=jnp.float32))
        )

        proj_traced = proj_fn(y, jnp.asarray(0.4, dtype=jnp.float32))
        with jax.enable_x64(True):
            proj_ref = project_box_and_slew(
                y.astype(jnp.float64),
                prev.astype(jnp.float64),
                bounds=(-1.5, 1.5),
                slew_bound=0.4,
            )
        # Metric projection onto a closed convex set is 1-Lipschitz (non-expansive).
        assert_forward_error(
            proj_traced,
            proj_ref,
            condition=1.0,
            what="project_box_and_slew(traced slew_bound)",
        )

    def test_slew_bound_ad_and_multidim_action_shape(self) -> None:
        """AD w.r.t. slew_bound matches exact chain sensitivities and supports multi-dim bounds."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            # Unpinned active slew chain: y=[0, 4], prev=1.5, delta=1 -> a=[2-delta/2, 2+delta/2].
            jac_unpinned = jax.jacfwd(
                lambda d: project_box_and_slew(
                    jnp.array([0.0, 4.0], dtype=jnp.float64),
                    jnp.asarray(1.5, dtype=jnp.float64),
                    bounds=None,
                    slew_bound=d,
                )
            )(jnp.asarray(1.0, dtype=jnp.float64))
            assert_forward_error(
                jac_unpinned,
                jnp.array([-0.5, 0.5], dtype=jnp.float64),
                condition=10.0,
                what="jacfwd wrt slew_bound (unpinned chain)",
            )

            # Anchor-pinned active chain: y=[2, 4, 6], prev=0, delta=0.5 -> a=[delta, 2*delta, 3*delta].
            jac_anchor = jax.jacfwd(
                lambda d: project_box_and_slew(
                    jnp.array([2.0, 4.0, 6.0], dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    bounds=(-10.0, 10.0),
                    slew_bound=d,
                )
            )(jnp.asarray(0.5, dtype=jnp.float64))
            assert_forward_error(
                jac_anchor,
                jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64),
                condition=10.0,
                what="jacfwd wrt slew_bound (anchor-pinned chain)",
            )

            # End-pinned active chain: y=[0, 0, 10], hi_2=2 -> a=[2-2*delta, 2-delta, 2].
            jac_end_pin = jax.jacfwd(
                lambda d: project_box_and_slew(
                    jnp.array([0.0, 0.0, 10.0], dtype=jnp.float64),
                    jnp.asarray(1.0, dtype=jnp.float64),
                    bounds=(-10.0, 2.0),
                    slew_bound=d,
                )
            )(jnp.asarray(0.5, dtype=jnp.float64))
            assert_forward_error(
                jac_end_pin,
                jnp.array([-2.0, -1.0, 0.0], dtype=jnp.float64),
                condition=10.0,
                what="jacfwd wrt slew_bound (end-pinned chain)",
            )

            # Reverse-mode grad matches jacfwd on multi-dim action_shape with per-channel slew_bound.
            y_nd = jnp.arange(24, dtype=jnp.float64).reshape(4, 2, 3) * 0.5
            prev_nd = jnp.zeros((2, 3), dtype=jnp.float64)
            delta_nd = jnp.array([[0.3, 0.5, 0.7], [0.4, 0.6, 0.8]], dtype=jnp.float64)
            assert bool(
                is_box_and_slew_feasible(y_nd.shape, jnp.float64, prev_nd, (-5.0, 5.0), delta_nd)
            )
            proj_nd = project_box_and_slew(y_nd, prev_nd, bounds=(-5.0, 5.0), slew_bound=delta_nd)
            assert proj_nd.shape == (4, 2, 3)
            grad_delta = jax.grad(
                lambda d: jnp.sum(
                    project_box_and_slew(y_nd, prev_nd, bounds=(-5.0, 5.0), slew_bound=d)
                )
            )(delta_nd)
            # Every channel is anchor-pinned ascending: sum_{t=0}^3 (t+1)*delta_c = 10*delta_c -> grad = 10.
            assert_forward_error(
                grad_delta,
                jnp.full((2, 3), 10.0, dtype=jnp.float64),
                condition=10.0,
                what="grad wrt multi-dim slew_bound",
            )
