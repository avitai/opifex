"""Tests for dtype-strict, scale-safe canonical convex set projections.

Verifies KKT optimality conditions, float64 accuracy via
``substrax.testing.accuracy.assert_forward_error``, overflow/underflow immunity
at ``1e20`` and ``1e-20``, zero-scale / zero-radius / zero-normal edge cases,
infeasible ``NaN`` signaling via ``nan_when_false``, ``jax.numpy_dtype_promotion("strict")``,
``jax.debug_nans(True)``, arbitrary ``axis``, and ``jit`` / ``vmap`` / ``grad``.
"""

from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

import opifex.core.solver.projections as core_projections
import opifex.solvers as solvers_pkg
from opifex.solvers import (
    projection_box,
    projection_halfspace,
    projection_hyperplane,
    projection_l1_ball,
    projection_l2_ball,
    projection_metric_simplex,
    projection_simplex,
    projection_weighted_mean,
    projection_weighted_simplex,
)


def _assert_variational_inequality(
    x: np.ndarray,
    w: np.ndarray,
    feasible_samples: list[np.ndarray],
    *,
    tol: float = 1e-11,
) -> None:
    """Verify the convex projection variational inequality ``<w - x, z - w> >= 0``."""
    for z in feasible_samples:
        inner = float(np.dot(w - x, z - w))
        assert inner >= -tol * (1.0 + np.linalg.norm(w - x) * np.linalg.norm(z - w)), (
            f"Variational inequality violated: <w - x, z - w> = {inner}"
        )


class TestSimplexAndWeightedSimplex:
    """KKT optimality, scale-safety, and AD checks for simplex projections."""

    def test_simplex_kkt_and_variational_inequality_in_float64(self) -> None:
        """Simplex projection satisfies exact KKT optimality, sum=s, and w>=0 in float64."""
        rng = np.random.default_rng(1)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = jnp.asarray(rng.standard_normal(12) * 3.0 + 0.5, dtype=jnp.float64)
            scale = 2.5
            w = projection_simplex(x, scale=scale)
            assert w.dtype == jnp.float64
            assert bool(jnp.all(w >= 0.0))

            assert_forward_error(
                jnp.sum(w),
                jnp.asarray(scale, dtype=jnp.float64),
                condition=max(float(jnp.sum(jnp.abs(x))) / scale, 1.0),
                what="simplex sum constraint",
            )
            # KKT: for all active i (w_i > 0), w_i - x_i == constant -tau;
            # for inactive i (w_i == 0), -x_i >= -tau.
            w_np, x_np = np.asarray(w), np.asarray(x)
            active = w_np > 0.0
            assert active.any()
            diffs = w_np[active] - x_np[active]
            tau_est = -float(np.mean(diffs))
            assert_forward_error(
                jnp.asarray(diffs, dtype=jnp.float64),
                jnp.full_like(jnp.asarray(diffs), -tau_est),
                condition=max(float(np.linalg.norm(x_np)), 1.0),
                what="simplex active KKT multiplier",
            )
            if (~active).any():
                assert float(np.min(-x_np[~active] + tau_est)) >= -1e-12

            # Variational inequality against vertices and random interior points.
            n = x_np.size
            samples = [np.eye(n)[k] * scale for k in range(n)]
            samples.append(np.full(n, scale / n))
            _assert_variational_inequality(x_np, w_np, samples)

    def test_weighted_simplex_kkt_and_extreme_scales(self) -> None:
        """Weighted simplex projection satisfies KKT conditions and resists 1e20 / 1e-20 scaling."""
        rng = np.random.default_rng(7)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = jnp.asarray(rng.standard_normal(10) * 2.0, dtype=jnp.float64)
            weights = jnp.asarray(rng.uniform(0.2, 5.0, size=10), dtype=jnp.float64)
            scale = 3.2
            w = projection_weighted_simplex(x, weights, scale=scale)
            assert w.dtype == jnp.float64
            assert bool(jnp.all(w >= 0.0))

            assert_forward_error(
                jnp.sum(weights * w),
                jnp.asarray(scale, dtype=jnp.float64),
                condition=max(float(jnp.sum(weights * jnp.abs(x))) / scale, 1.0),
                what="weighted simplex sum constraint",
            )
            w_np, x_np, a_np = np.asarray(w), np.asarray(x), np.asarray(weights)
            active = w_np > 0.0
            assert active.any()
            multipliers = (x_np[active] - w_np[active]) / a_np[active]
            tau_est = float(np.mean(multipliers))
            assert_forward_error(
                jnp.asarray(multipliers, dtype=jnp.float64),
                jnp.full_like(jnp.asarray(multipliers), tau_est),
                condition=max(float(np.linalg.norm(x_np)) / float(np.min(a_np)), 1.0),
                what="weighted simplex active KKT multiplier",
            )
            if (~active).any():
                assert float(np.max(x_np[~active] / a_np[~active] - tau_est)) <= 1e-12

            # Extreme weight scaling: 1e20 and 1e-20 in float32 must neither overflow nor underflow.
            for factor in (1e20, 1e-20):
                x32 = jnp.asarray([1.0, 2.0, -0.5, 0.25], dtype=jnp.float32)
                a32 = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32) * jnp.float32(factor)
                s32 = jnp.float32(5.0 * factor)
                p32 = projection_weighted_simplex(x32, a32, scale=s32)
                ref32 = projection_weighted_simplex(
                    x32,
                    jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32),
                    scale=jnp.float32(5.0),
                )
                assert bool(jnp.all(jnp.isfinite(p32)))
                assert_forward_error(
                    p32, ref32, condition=10.0, what=f"weighted simplex scale factor={factor}"
                )

    def test_simplex_extreme_magnitudes_zero_scale_and_infeasible(self) -> None:
        """Simplex handles 1e20 shift, scale=0 with finite grad, and negative scale -> NaN."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            big = jnp.asarray([1e20, 1e20 - 1.0, -1e20], dtype=jnp.float32)
            p_big = projection_simplex(big, scale=1.0)
            assert bool(jnp.all(jnp.isfinite(p_big)))
            assert_forward_error(
                jnp.sum(p_big), jnp.asarray(1.0, dtype=jnp.float32), condition=4.0, what="big sum"
            )

            # scale == 0 produces exact zeros and finite gradients under debug_nans(True).
            x = jnp.asarray([1.0, -2.0, 3.0], dtype=jnp.float32)
            p_zero = projection_simplex(x, scale=0.0)
            assert bool(jnp.array_equal(p_zero, jnp.zeros_like(x)))
            g_zero = jax.grad(lambda z: jnp.sum(projection_simplex(z, scale=0.0)))(x)
            assert bool(jnp.all(jnp.isfinite(g_zero)))

            gw_zero = jax.grad(
                lambda z: jnp.sum(
                    projection_weighted_simplex(
                        z, jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float32), scale=0.0
                    )
                )
            )(x)
            assert bool(jnp.all(jnp.isfinite(gw_zero)))

        # Infeasible specifications return NaN (checked outside debug_nans).
        with jax.numpy_dtype_promotion("strict"):
            assert bool(jnp.all(jnp.isnan(projection_simplex(x, scale=-1.0))))
            assert bool(
                jnp.all(
                    jnp.isnan(
                        projection_weighted_simplex(
                            x, jnp.asarray([1.0, 0.0, 2.0], dtype=jnp.float32), scale=1.0
                        )
                    )
                )
            )


class TestNormBallsAndAffineSets:
    """KKT optimality, scale-safety, and AD checks for L1/L2 balls and affine projections."""

    def test_l1_and_l2_ball_accuracy_extreme_scales_and_zero_grad(self) -> None:
        """L1/L2 ball projections match exact geometry and stay finite at 1e20, 1e-20, 0."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x_in = jnp.asarray([0.2, -0.3, 0.1], dtype=jnp.float64)
            assert bool(jnp.array_equal(projection_l1_ball(x_in, radius=1.0), x_in))
            assert bool(jnp.array_equal(projection_l2_ball(x_in, radius=1.0), x_in))

            x_out = jnp.asarray([3.0, -4.0, 0.0], dtype=jnp.float64)
            p_l2 = projection_l2_ball(x_out, radius=2.0)
            assert_forward_error(
                p_l2,
                jnp.asarray([1.2, -1.6, 0.0], dtype=jnp.float64),
                condition=2.0,
                what="L2 ball exact projection",
            )

            p_l1 = projection_l1_ball(x_out, radius=2.0)
            assert_forward_error(
                jnp.sum(jnp.abs(p_l1)),
                jnp.asarray(2.0, dtype=jnp.float64),
                condition=4.0,
                what="L1 ball boundary norm",
            )
            _assert_variational_inequality(
                np.asarray(x_out),
                np.asarray(p_l1),
                [
                    np.array([2.0, 0.0, 0.0]),
                    np.array([-2.0, 0.0, 0.0]),
                    np.array([0.0, -2.0, 0.0]),
                    np.array([0.0, 0.0, 0.0]),
                ],
            )

            # Overflow/underflow immunity at 1e20 and 1e-20 in float32.
            for mag in (1e20, 1e-20):
                v = jnp.asarray([3.0, -4.0], dtype=jnp.float32) * jnp.float32(mag)
                r = jnp.float32(2.0 * mag)
                p2 = projection_l2_ball(v, radius=r)
                p1 = projection_l1_ball(v, radius=r)
                assert bool(jnp.all(jnp.isfinite(p2)))
                assert bool(jnp.all(jnp.isfinite(p1)))
                assert_forward_error(
                    p2,
                    jnp.asarray([1.2, -1.6], dtype=jnp.float32) * jnp.float32(mag),
                    condition=4.0,
                    what=f"L2 ball scale mag={mag}",
                )

            # Zero input and zero radius must have finite gradients under debug_nans(True).
            z0 = jnp.zeros((4,), dtype=jnp.float32)
            for fn in (projection_l1_ball, projection_l2_ball):
                g_x0 = jax.grad(lambda z, f=fn: jnp.sum(f(z, radius=1.0) ** 2))(z0)
                g_r0 = jax.grad(lambda z, f=fn: jnp.sum(f(z, radius=0.0) ** 2))(
                    jnp.asarray([1.0, -2.0, 3.0, -4.0], dtype=jnp.float32)
                )
                assert bool(jnp.all(jnp.isfinite(g_x0)))
                assert bool(jnp.all(jnp.isfinite(g_r0)))

        with jax.numpy_dtype_promotion("strict"):
            x32 = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
            assert bool(jnp.all(jnp.isnan(projection_l1_ball(x32, radius=-0.1))))
            assert bool(jnp.all(jnp.isnan(projection_l2_ball(x32, radius=-0.1))))

    def test_hyperplane_halfspace_and_box_accuracy_extreme_normals_and_zero_normal(self) -> None:
        """Hyperplane/halfspace match closed-form geometry at 1e20/1e-20 and guard a=0."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = jnp.asarray([2.0, 3.0, -1.0], dtype=jnp.float64)
            a = jnp.asarray([1.0, 2.0, 2.0], dtype=jnp.float64)  # ||a||_2 = 3, <a, x> = 6
            # Hyperplane <a, w> = 0 -> x - (6 / 9) * a = [4/3, 5/3, -7/3].
            p_hp = projection_hyperplane(x, a, offset=0.0)
            expected_hp = x - (6.0 / 9.0) * a
            assert_forward_error(p_hp, expected_hp, condition=4.0, what="hyperplane projection")

            # Halfspace <a, w> <= 0 (violated) matches hyperplane; <a, w> <= 10 (satisfied) is x.
            p_hs_viol = projection_halfspace(x, a, offset=0.0)
            p_hs_sat = projection_halfspace(x, a, offset=10.0)
            assert_forward_error(p_hs_viol, expected_hp, condition=4.0, what="halfspace active")
            assert bool(jnp.array_equal(p_hs_sat, x))

            # Extreme normal scaling (1e20 and 1e-20) in float32.
            for mag in (1e20, 1e-20):
                x32 = jnp.asarray([2.0, 3.0, -1.0], dtype=jnp.float32)
                a32 = jnp.asarray([1.0, 2.0, 2.0], dtype=jnp.float32) * jnp.float32(mag)
                b32 = jnp.float32(3.0 * mag)  # <a, x> - b = 3 * mag -> step = (3/9) * a_base
                p32 = projection_hyperplane(x32, a32, offset=b32)
                exp32 = x32 - (1.0 / 3.0) * jnp.asarray([1.0, 2.0, 2.0], dtype=jnp.float32)
                assert bool(jnp.all(jnp.isfinite(p32)))
                assert_forward_error(p32, exp32, condition=6.0, what=f"hyperplane mag={mag}")

            # Zero normal with feasible offset returns x with finite grad under debug_nans(True).
            a0 = jnp.zeros((3,), dtype=jnp.float32)
            x32 = jnp.asarray([1.0, -2.0, 0.5], dtype=jnp.float32)
            assert bool(jnp.array_equal(projection_hyperplane(x32, a0, offset=0.0), x32))
            assert bool(jnp.array_equal(projection_halfspace(x32, a0, offset=1.0), x32))
            g_a0 = jax.grad(lambda z: jnp.sum(projection_halfspace(z, a0, offset=0.0) ** 2))(x32)
            assert bool(jnp.all(jnp.isfinite(g_a0)))

            # Re-exported optax projection_box works cleanly under strict + x64.
            pb = projection_box(x, -0.5, 2.5)
            assert bool(jnp.array_equal(pb, jnp.asarray([2.0, 2.5, -0.5], dtype=jnp.float64)))

        # Zero normal with infeasible offset returns NaN.
        with jax.numpy_dtype_promotion("strict"):
            assert bool(jnp.all(jnp.isnan(projection_hyperplane(x32, a0, offset=1.0))))
            assert bool(jnp.all(jnp.isnan(projection_halfspace(x32, a0, offset=-1.0))))

    def test_jit_vmap_and_non_last_axis_composition(self) -> None:
        """All projections compose with jax.jit, jax.vmap, and non-last axis arguments."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            batch = jax.random.normal(jax.random.key(5), (4, 5, 3), dtype=jnp.float32)
            # Project along axis=1 (length 5) vs vmap over axis=0 after transposing.
            p_axis = jax.jit(lambda z: projection_simplex(z, scale=1.0, axis=1))(batch)
            assert p_axis.shape == batch.shape
            assert_forward_error(
                jnp.sum(p_axis, axis=1),
                jnp.ones((4, 3), dtype=jnp.float32),
                condition=5.0,
                what="axis=1 simplex sum",
            )
            p_vmap = jax.vmap(lambda row: projection_l2_ball(row, radius=0.5))(batch[:, 0, :])
            assert p_vmap.shape == (4, 3)
            assert bool(jnp.all(jnp.linalg.norm(p_vmap, axis=-1) <= 0.5 + 1e-6))

        with pytest.raises(ValueError, match="ndim >= 1"):
            projection_simplex(jnp.asarray(1.0))
        with pytest.raises(ValueError, match="out of bounds"):
            projection_l2_ball(jnp.ones((3,)), axis=2)

    def test_broadcasting_overflow_wide_weights_integer_strict_and_exact_jacobians(self) -> None:
        """Regression tests for batch broadcasting, cumsum overflow, wide weights, ints, and AD."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # 1. Batch-aligned broadcasting (4, 1) against (4, 4, 5) and (4, 3, 5).
            s_batch = jnp.array([[1.0], [2.0], [3.0], [4.0]], dtype=jnp.float32)
            for b2 in (4, 3):
                x_b = jnp.ones((4, b2, 5), dtype=jnp.float32)
                sums = jnp.sum(projection_simplex(x_b, scale=s_batch), axis=-1)
                expected_sums = jnp.broadcast_to(s_batch, (4, b2))
                assert_forward_error(
                    sums, expected_sums, condition=4.0, what=f"batch scale b2={b2}"
                )

            # 2. Extreme negative entries that would overflow raw cumsum in float16 / float32.
            x_f16 = jnp.array([1e4, -1e4, -1e4, -1e4, -1e4], dtype=jnp.float16)
            p_f16 = projection_simplex(x_f16, scale=1.0)
            assert_forward_error(
                p_f16,
                jnp.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float16),
                condition=2.0,
                what="float16 simplex overflow guard",
            )
            p_l1_f16 = projection_l1_ball(
                jnp.array([1e4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float16), radius=1.0
            )
            assert_forward_error(
                jnp.sum(jnp.abs(p_l1_f16)),
                jnp.asarray(1.0, dtype=jnp.float16),
                condition=2.0,
                what="float16 l1 ball overflow guard",
            )
            p_f32_ext = projection_simplex(
                jnp.array([1e38, -1e38, -1e38], dtype=jnp.float32), scale=1.0
            )
            assert_forward_error(
                p_f32_ext,
                jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
                condition=2.0,
                what="float32 1e38 simplex overflow guard",
            )

            # 3. Wide-range weights in projection_weighted_simplex under debug_nans(True).
            pw_1 = projection_weighted_simplex(
                jnp.array([1.0, 1.0], dtype=jnp.float32),
                jnp.array([1.0, 1e-20], dtype=jnp.float32),
                scale=1.0,
            )
            assert_forward_error(
                pw_1,
                jnp.array([1.0, 1.0], dtype=jnp.float32),
                condition=4.0,
                what="wide weights [1, 1e-20]",
            )
            pw_2 = projection_weighted_simplex(
                jnp.array([1.0, 1.0], dtype=jnp.float32),
                jnp.array([1e20, 1e-20], dtype=jnp.float32),
                scale=1.0,
            )
            assert bool(jnp.all(jnp.isfinite(pw_2)))
            assert_forward_error(
                pw_2,
                jnp.array([1e-20, 1.0], dtype=jnp.float32),
                condition=4.0,
                what="wide weights [1e20, 1e-20]",
            )

            # 4. Integer inputs under strict promotion promote cleanly without TypePromotionError.
            p_int = projection_simplex(jnp.array([1, 2, 3], dtype=jnp.int32), scale=1.0)
            assert jnp.issubdtype(p_int.dtype, jnp.floating)
            assert_forward_error(
                jnp.sum(p_int), jnp.asarray(1.0, dtype=p_int.dtype), condition=4.0, what="int32"
            )

            # 5. Strictly feasible extreme halfspace has exact zero gradient w.r.t. normal.
            x_hs = jnp.array([1.0, 2.0], dtype=jnp.float32)
            a_hs = jnp.array([1e-20, 0.0], dtype=jnp.float32)
            b_hs = jnp.float32(1e20)
            g_rev = jax.grad(lambda a_in: jnp.sum(projection_halfspace(x_hs, a_in, offset=b_hs)))(
                a_hs
            )
            g_fwd = jax.jacfwd(lambda a_in: projection_halfspace(x_hs, a_in, offset=b_hs))(a_hs)
            assert bool(jnp.array_equal(g_rev, jnp.zeros_like(a_hs)))
            assert bool(jnp.array_equal(g_fwd, jnp.zeros((2, 2), dtype=jnp.float32)))

        # 6. Non-degenerate active-set exact Jacobian checks in float64 (jacrev & jacfwd).
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Simplex on x = [2.0, 1.0, -5.0] with scale=2.0 has active set {0, 1} (w=[1.5, 0.5, 0]).
            x_s = jnp.array([2.0, 1.0, -5.0], dtype=jnp.float64)
            expected_js = jnp.array(
                [[0.5, -0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64
            )
            assert_forward_error(
                jax.jacrev(lambda z: projection_simplex(z, scale=2.0))(x_s),
                expected_js,
                condition=4.0,
                what="simplex active jacrev",
            )
            assert_forward_error(
                jax.jacfwd(lambda z: projection_simplex(z, scale=2.0))(x_s),
                expected_js,
                condition=4.0,
                what="simplex active jacfwd",
            )

            # Weighted simplex on active set A: J_A = I_A - (a_A a_A^T) / ||a_A||^2.
            a_ws = jnp.array([1.0, 2.0, 1.0], dtype=jnp.float64)
            x_ws = jnp.array([2.0, 4.0, -10.0], dtype=jnp.float64)
            a_act = jnp.array([1.0, 2.0, 0.0], dtype=jnp.float64)
            expected_jws = (
                jnp.diag(jnp.array([1.0, 1.0, 0.0], dtype=jnp.float64))
                - jnp.outer(a_act, a_act) / 5.0
            )
            assert_forward_error(
                jax.jacrev(lambda z: projection_weighted_simplex(z, a_ws, scale=3.0))(x_ws),
                expected_jws,
                condition=4.0,
                what="weighted simplex active jacrev",
            )
            assert_forward_error(
                jax.jacfwd(lambda z: projection_weighted_simplex(z, a_ws, scale=3.0))(x_ws),
                expected_jws,
                condition=4.0,
                what="weighted simplex active jacfwd",
            )

            # L2 ball outside point x = [3, 4] with r = 2: J = (r/||x||)(I - x x^T / ||x||^2).
            x_l2 = jnp.array([3.0, 4.0], dtype=jnp.float64)
            expected_jl2 = (2.0 / 5.0) * (
                jnp.eye(2, dtype=jnp.float64) - jnp.outer(x_l2, x_l2) / 25.0
            )
            assert_forward_error(
                jax.jacrev(lambda z: projection_l2_ball(z, radius=2.0))(x_l2),
                expected_jl2,
                condition=4.0,
                what="l2 ball active jacrev",
            )
            assert_forward_error(
                jax.jacfwd(lambda z: projection_l2_ball(z, radius=2.0))(x_l2),
                expected_jl2,
                condition=4.0,
                what="l2 ball active jacfwd",
            )

            # Hyperplane J = I - a_hat a_hat^T.
            a_hp = jnp.array([3.0, 4.0], dtype=jnp.float64)
            expected_jhp = jnp.eye(2, dtype=jnp.float64) - jnp.outer(a_hp, a_hp) / 25.0
            assert_forward_error(
                jax.jacrev(lambda z: projection_hyperplane(z, a_hp, offset=1.0))(x_l2),
                expected_jhp,
                condition=4.0,
                what="hyperplane active jacrev",
            )

    def test_extreme_ratio_weighted_simplex_and_simplex_scale_grad(self) -> None:
        """Overflowing x/w ratios, consecutive tiny weights, and simplex scale grad stay exact."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Overflowing x/w = 1e20 / 1e-20 = 1e40 > f32.max (must never inf - inf = NaN).
            p_ext = projection_weighted_simplex(
                jnp.array([1e20, 2e20, 1.0, 1.0], dtype=jnp.float32),
                jnp.array([1e-20, 1e-20, 1.0, 1.0], dtype=jnp.float32),
                scale=1.0,
            )
            assert_forward_error(
                p_ext,
                jnp.array([0.0, 1e20, 0.0, 0.0], dtype=jnp.float32),
                condition=4.0,
                what="weighted simplex overflowing x/w ratio",
            )

            p_unit = projection_weighted_simplex(
                jnp.array([1e20, 2e20], dtype=jnp.float32),
                jnp.array([1e-20, 1e-20], dtype=jnp.float32),
                scale=1e-20,
            )
            assert_forward_error(
                p_unit,
                jnp.array([0.0, 1.0], dtype=jnp.float32),
                condition=4.0,
                what="weighted simplex overflowing ratio with tiny scale",
            )

            # Consecutive tiny weights ahead of a unit weight must retain exact KKT active set.
            p_tiny = projection_weighted_simplex(
                jnp.array([10.0, 5.0, -1.0], dtype=jnp.float32),
                jnp.array([1e-20, 1e-20, 1.0], dtype=jnp.float32),
                scale=7e-20,
            )
            assert_forward_error(
                p_tiny,
                jnp.array([6.0, 1.0, 0.0], dtype=jnp.float32),
                condition=4.0,
                what="weighted simplex consecutive tiny weights KKT",
            )

            # Reverse-mode grad w.r.t. x and weights on extreme mixed-scale inactive lanes.
            x_mix = jnp.array([1e20, 2e20, 3.0], dtype=jnp.float32)
            w_mix = jnp.array([1e-20, 1e-20, 1e20], dtype=jnp.float32)
            gx_mix = jax.grad(
                lambda xx: jnp.sum(projection_weighted_simplex(xx, w_mix, scale=1.0))
            )(x_mix)
            assert bool(jnp.array_equal(gx_mix, jnp.zeros((3,), dtype=jnp.float32)))

            # Reverse-mode grad w.r.t. tiny scale on large x must match jacfwd without NaN.
            x_big = jnp.array([1e20, 0.0, -1e20], dtype=jnp.float32)
            s_tiny = jnp.float32(1e-20)
            g_rev = jax.grad(lambda sc: jnp.sum(projection_simplex(x_big, scale=sc)))(s_tiny)
            assert_forward_error(
                g_rev,
                jnp.float32(1.0),
                condition=2.0,
                what="simplex reverse-mode grad w.r.t. tiny scale",
            )


class TestMetricSimplexAndWeightedMean:
    """Verify weighted-L2 metric simplex and 2-pass cancellation-free weighted mean projections."""

    def test_metric_simplex_kkt_multi_axis_masked_nans_and_exact_jacobians(self) -> None:
        """Metric-L2 simplex gives uniform shifts, handles zero-weight NaN masks, and exact AD."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Contrast with unweighted Euclidean projection_weighted_simplex:
            # for constant x=[1,1,1] and non-uniform weights w=[0.1, 0.5, 1.0], s=0.8,
            # metric-L2 shifts uniformly to [0.5, 0.5, 0.5].
            x_u = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float64)
            w_u = jnp.array([0.1, 0.5, 1.0], dtype=jnp.float64)
            q_metric = projection_metric_simplex(x_u, w_u, scale=0.8)
            assert_forward_error(
                q_metric,
                jnp.array([0.5, 0.5, 0.5], dtype=jnp.float64),
                condition=4.0,
                what="metric simplex uniform shift",
            )

            # Multi-axis 3D conservation (B=2, H=3, W=4) with zero-weight cells and exact KKT.
            rng = np.random.default_rng(19)
            x_3d = jnp.asarray(rng.standard_normal((2, 3, 4)) * 2.0, dtype=jnp.float64)
            w_3d = jnp.asarray(rng.uniform(0.1, 3.0, size=(2, 3, 4)), dtype=jnp.float64)
            w_3d = w_3d.at[:, 0, 0].set(0.0)
            targets = jnp.array([5.0, 2.5], dtype=jnp.float64)
            q_3d = projection_metric_simplex(x_3d, w_3d, scale=targets, axis=(1, 2))
            assert q_3d.shape == (2, 3, 4)
            assert bool(jnp.all(q_3d >= 0.0))
            assert bool(jnp.array_equal(q_3d[:, 0, 0], jnp.zeros((2,), dtype=jnp.float64)))
            assert_forward_error(
                jnp.sum(w_3d * q_3d, axis=(1, 2)),
                targets,
                condition=20.0,
                what="multi-axis metric simplex integral",
            )

            # Exact active-set Jacobian: J_{ij} = delta_{ij} - w_j / sum_{k in A} w_k on active A.
            x_a = jnp.array([3.0, 2.0, -5.0, 1.0], dtype=jnp.float64)
            w_a = jnp.array([1.0, 2.0, 1.5, 0.0], dtype=jnp.float64)
            # Active set is {0, 1} with w_A = [1, 2], sum(w_A) = 3.
            q_a = projection_metric_simplex(x_a, w_a, scale=4.0)
            assert bool(q_a[0] > 0.0 and q_a[1] > 0.0 and q_a[2] == 0.0 and q_a[3] == 0.0)
            w_act = jnp.array([1.0, 2.0, 0.0, 0.0], dtype=jnp.float64)
            m_act = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float64)
            expected_jm = jnp.diag(m_act) - jnp.outer(m_act, w_act) / 3.0
            assert_forward_error(
                jax.jacrev(lambda z: projection_metric_simplex(z, w_a, scale=4.0))(x_a),
                expected_jm,
                condition=4.0,
                what="metric simplex active jacrev",
            )
            assert_forward_error(
                jax.jacfwd(lambda z: projection_metric_simplex(z, w_a, scale=4.0))(x_a),
                expected_jm,
                condition=4.0,
                what="metric simplex active jacfwd",
            )

            # Extreme scale & float32 compensated residual refinement.
            # Note: in float32, 1e20 - 1.0 rounds to 1e20, so test both tie [1e20, 1e20, -1e20]
            # (exact [0.5, 0.5, 0.0]) and distinct [1e20, 1e20 - 1e14, -1e20] (exact [1, 0, 0]).
            w_one = jnp.ones((3,), dtype=jnp.float32)
            p_tie = projection_metric_simplex(
                jnp.array([1e20, 1e20, -1e20], dtype=jnp.float32), w_one, scale=1.0
            )
            assert_forward_error(
                p_tie,
                jnp.array([0.5, 0.5, 0.0], dtype=jnp.float32),
                condition=4.0,
                what="metric simplex 1e20 tie shift invariance",
            )
            p_big = projection_metric_simplex(
                jnp.array([1e20, 1e20 - 1e14, -1e20], dtype=jnp.float32), w_one, scale=1.0
            )
            assert_forward_error(
                p_big,
                jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
                condition=4.0,
                what="metric simplex 1e20 distinct shift invariance",
            )

        # Masked zero-weight NaN in x must not poison output or reverse-mode gradients.
        with jax.numpy_dtype_promotion("strict"):
            x_nan = jnp.array([jnp.nan, 2.0, 1.0], dtype=jnp.float32)
            w_mask = jnp.array([0.0, 1.0, 2.0], dtype=jnp.float32)
            q_clean = projection_metric_simplex(x_nan, w_mask, scale=3.0)
            assert bool(jnp.all(jnp.isfinite(q_clean)))
            assert float(q_clean[0]) == 0.0
            g_nan = jax.grad(
                lambda z: jnp.sum(projection_metric_simplex(z, w_mask, scale=3.0) ** 2)
            )(x_nan)
            assert bool(jnp.all(jnp.isfinite(g_nan)))
            assert float(g_nan[0]) == 0.0

            # Infeasible: negative weight, negative scale, or positive scale with all-zero weights.
            assert bool(
                jnp.all(
                    jnp.isnan(
                        projection_metric_simplex(jnp.ones((3,)), jnp.array([1.0, -1.0, 1.0]))
                    )
                )
            )
            assert bool(
                jnp.all(
                    jnp.isnan(projection_metric_simplex(jnp.ones((3,)), jnp.zeros((3,)), scale=1.0))
                )
            )
            assert bool(
                jnp.array_equal(
                    projection_metric_simplex(jnp.ones((3,)), jnp.zeros((3,)), scale=0.0),
                    jnp.zeros((3,)),
                )
            )

    def test_weighted_mean_two_pass_cancellation_free_multi_axis_and_ad(self) -> None:
        """Two-pass weighted mean preserves integral at 1e5 background scale in float32."""
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            # Large 1e5 background with small perturbations in float32 across (B=2, 8, 8).
            rng = np.random.default_rng(23)
            ref = jnp.asarray(1e5 + rng.standard_normal((2, 8, 8)) * 5.0, dtype=jnp.float32)
            pred = ref + jnp.asarray(rng.standard_normal((2, 8, 8)) * 2.0 + 0.75, dtype=jnp.float32)
            w = jnp.asarray(rng.uniform(0.2, 2.0, size=(8, 8)), dtype=jnp.float32)
            proj = projection_weighted_mean(pred, ref, weights=w, axis=(1, 2))
            assert proj.dtype == jnp.float32
            assert proj.shape == pred.shape

            w_sum = jnp.sum(w)
            err = jnp.abs(jnp.sum((proj - ref) * w[None, ...], axis=(1, 2))) / w_sum
            assert bool(jnp.all(err < 1e-2))

            # Scalar / batch-shaped target mean works seamlessly.
            targets = jnp.array([10.0, -5.0], dtype=jnp.float32)
            proj_scalar = projection_weighted_mean(pred, targets, weights=w, axis=(1, 2))
            means = jnp.sum(proj_scalar * w[None, ...], axis=(1, 2)) / w_sum
            assert_forward_error(means, targets, condition=20.0, what="batch target weighted mean")

            # Reduced-axis broadcastable reference (shape (4,) into (2, 3, 4), axis=(1, 2)).
            x_bcast = jnp.ones((2, 3, 4), dtype=jnp.float32)
            ref_last = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
            proj_bcast = projection_weighted_mean(x_bcast, ref_last, axis=(1, 2))
            assert_forward_error(
                jnp.mean(proj_bcast, axis=(1, 2)),
                jnp.array([2.5, 2.5], dtype=jnp.float32),
                condition=4.0,
                what="weighted mean reduced-axis broadcast reference",
            )

        # Exact Jacobian in float64: J = I - 1 w^T / sum(w).
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x64 = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)
            r64 = jnp.array([0.0, 0.0, 0.0], dtype=jnp.float64)
            w64 = jnp.array([1.0, 2.0, 1.0], dtype=jnp.float64)
            expected_j = (
                jnp.eye(3, dtype=jnp.float64)
                - jnp.outer(jnp.ones((3,), dtype=jnp.float64), w64) / 4.0
            )
            assert_forward_error(
                jax.jacrev(lambda z: projection_weighted_mean(z, r64, weights=w64))(x64),
                expected_j,
                condition=4.0,
                what="weighted mean jacrev",
            )
            assert_forward_error(
                jax.jacfwd(lambda z: projection_weighted_mean(z, r64, weights=w64))(x64),
                expected_j,
                condition=4.0,
                what="weighted mean jacfwd",
            )

        with jax.numpy_dtype_promotion("strict"):
            assert bool(
                jnp.all(
                    jnp.isnan(
                        projection_weighted_mean(jnp.ones((3,)), 0.0, weights=jnp.zeros((3,)))
                    )
                )
            )
            assert bool(
                jnp.all(
                    jnp.isnan(
                        projection_weighted_mean(
                            jnp.ones((3,)), 0.0, weights=jnp.array([1.0, -1.0, 1.0])
                        )
                    )
                )
            )

        # Zero-weight cells zero masked NaNs cleanly and carry exact 0.0 gradient
        # under strict dtype promotion and jax.debug_nans(True) (both jit and eager).
        with jax.enable_x64(True):
            x_masked = jnp.array([1.0, jnp.nan, 3.0], dtype=jnp.float64)
            r_masked = jnp.array([0.0, jnp.nan, 0.0], dtype=jnp.float64)
            w_masked = jnp.array([1.0, 0.0, 1.0], dtype=jnp.float64)

            def _masked_loss(z: jax.Array) -> jax.Array:
                return jnp.sum(projection_weighted_mean(z, r_masked, weights=w_masked) ** 2)

            with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
                out_masked = projection_weighted_mean(x_masked, r_masked, weights=w_masked)
                assert bool(jnp.all(jnp.isfinite(out_masked)))
                assert float(out_masked[1]) == 0.0
                assert_forward_error(
                    out_masked,
                    jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float64),
                    condition=4.0,
                    what="weighted mean masked NaN at zero weight",
                )
                for grad_fn in (
                    jax.grad(_masked_loss),
                    jax.jit(jax.grad(_masked_loss)),
                    jax.jacrev(_masked_loss),
                    jax.jacfwd(_masked_loss),
                ):
                    grad_masked = grad_fn(x_masked)
                    assert bool(jnp.all(jnp.isfinite(grad_masked)))
                    assert float(grad_masked[1]) == 0.0


def test_projections_canonical_module_has_no_solvers_alias() -> None:
    """``opifex.solvers`` exports ``opifex.core.solver.projections`` without an alias module."""
    assert solvers_pkg.projection_simplex is core_projections.projection_simplex
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("opifex.solvers.projections")
