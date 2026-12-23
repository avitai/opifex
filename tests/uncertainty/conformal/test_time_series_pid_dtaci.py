"""Tests for Conformal PID Control, DtACI, and underflow-safe ESS."""

from __future__ import annotations

import dataclasses as dc
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, unit_roundoff

from opifex.uncertainty.conformal.scores import effective_sample_size
from opifex.uncertainty.conformal.time_series import (
    conformal_pid_init,
    conformal_pid_predict,
    conformal_pid_update,
    dtaci_init,
    dtaci_update,
)


def _reference_pid_float64(
    scores: np.ndarray,
    *,
    init_q: float,
    alpha: float,
    lr: float,
    k_i: float,
    c_sat: float,
) -> np.ndarray:
    """Float64 NumPy oracle matching Angelopoulos, Candès & Tibshirani (2023)."""
    q = float(init_q)
    last_thresh = q
    err_count = 0
    out = np.empty(len(scores), dtype=np.float64)
    for t_idx, s in enumerate(scores, start=1):
        covered = last_thresh >= float(s)
        err = 0.0 if covered else 1.0
        err_count += int(not covered)
        q = q + lr * (err - alpha)
        err_sum = err_count - t_idx * alpha
        if k_i == 0.0:
            i_term = 0.0
        elif c_sat > 0.0:
            arg = err_sum * math.log(t_idx + 1) / (c_sat * (t_idx + 1))
            if arg >= 0.5 * math.pi:
                i_term = math.inf
            elif arg <= -0.5 * math.pi:
                i_term = -math.inf
            else:
                i_term = k_i * math.tan(arg)
        else:
            i_term = k_i * err_sum
        last_thresh = q + i_term
        out[t_idx - 1] = last_thresh
    return out


def _reference_dtaci_float64(
    betas: np.ndarray,
    *,
    alpha: float,
    gammas: tuple[float, ...],
    eta: float,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 NumPy oracle matching Gibbs & Candès (2024) DtACI weighted-mean recursion."""
    k = len(gammas)
    g_arr = np.asarray(gammas, dtype=np.float64)
    expert_alphas = np.full((k,), alpha, dtype=np.float64)
    weights = np.full((k,), 1.0 / k, dtype=np.float64)
    agg_hist = np.empty(len(betas), dtype=np.float64)
    expert_hist = np.empty((len(betas), k), dtype=np.float64)
    for idx, beta in enumerate(betas):
        diff = float(beta) - expert_alphas
        losses = alpha * diff - np.minimum(0.0, diff)
        bar_w = weights * np.exp(-eta * losses)
        bar_w /= np.sum(bar_w)
        weights = (1.0 - sigma) * bar_w + sigma / k
        weights /= np.sum(weights)
        err_k = (expert_alphas > float(beta)).astype(np.float64)
        expert_alphas = expert_alphas + g_arr * (alpha - err_k)
        agg_hist[idx] = float(np.sum(weights * expert_alphas))
        expert_hist[idx] = expert_alphas
    return agg_hist, expert_hist


def test_conformal_pid_matches_published_float64_oracle_and_long_horizon_precision() -> None:
    """Conformal PID matches Angelopoulos et al. (2023) saturation_fn_log and avoids float32 drift."""
    rng = np.random.default_rng(7)
    scores_np = rng.exponential(1.0, size=1000)
    ref = _reference_pid_float64(scores_np, init_q=1.0, alpha=0.1, lr=0.05, k_i=200.0, c_sat=1.0)

    with jax.enable_x64(True):
        init64 = conformal_pid_init(
            init_quantile=jnp.float64(1.0),
            target_alpha=0.1,
            learning_rate=0.05,
            integral_scale=200.0,
            saturation_const=1.0,
            dtype=jnp.float64,
        )

        def step(state, score):
            next_state, thresh = conformal_pid_update(state=state, score=score)
            return next_state, thresh

        final64, thresh64 = jax.jit(lambda s, xs: jax.lax.scan(step, s, xs))(
            init64, jnp.asarray(scores_np, dtype=jnp.float64)
        )
        assert_forward_error(
            thresh64,
            ref,
            condition=1.0,
            what="ConformalPID float64 oracle trajectory",
        )
        # Angelopoulos et al. (2023) Theorem 1: tangent-saturation coverage bound
        # |err_count / T - alpha| < (pi / 2) * C_sat * ((T + 1) / T) / log(T + 1),
        # and P-term telescoping q_T = q_0 + lr * (err_count - T * alpha) within
        # Higham's recursive-summation bound (sum_t |q_t| * u64).
        t_horizon = len(scores_np)
        err_sum_exact = int(final64.err_count) - t_horizon * 0.1
        sat_coverage_bound = (
            (0.5 * math.pi) * 1.0 * ((t_horizon + 1) / t_horizon) / math.log(t_horizon + 1)
        )
        assert abs(int(final64.err_count) / t_horizon - 0.1) < sat_coverage_bound
        q_exact = 1.0 + 0.05 * err_sum_exact
        # Worst-case rounding over T sequential additions of magnitude <= max(|q_0|, |q_T|) + 0.05*T*0.9.
        q_sum_bound = (t_horizon * max(1.0, abs(q_exact)) + 0.05 * t_horizon * 0.9) * unit_roundoff(
            jnp.float64
        )
        assert abs(float(final64.quantile) - q_exact) <= q_sum_bound

        # conformal_pid_predict returns the exact issued last_threshold.
        preds = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)
        interval = conformal_pid_predict(state=final64, predictions=preds)
        assert_forward_error(
            interval.upper - preds,
            np.full((3,), float(final64.last_threshold), dtype=np.float64),
            condition=1.0,
            what="conformal_pid_predict half-width",
        )

    # Integer error counter eliminates float32 cumulative drift over long horizons
    # compared to iterative float32 accumulation S += (err_t - alpha).
    n_long = 20_000
    alpha_val = 0.1
    # Exact 10% miscoverage pattern: 1 miss every 10 steps -> exact S_T == 0.0.
    pattern = jnp.where(jnp.arange(n_long) % 10 == 0, jnp.float32(10.0), jnp.float32(0.0))
    init32 = conformal_pid_init(
        init_quantile=jnp.float32(1.0),
        target_alpha=alpha_val,
        learning_rate=0.0,
        integral_scale=1.0,
        saturation_const=0.0,
        dtype=jnp.float32,
    )
    final32, thresh32 = jax.jit(
        lambda s, xs: jax.lax.scan(lambda st, sc: conformal_pid_update(state=st, score=sc), s, xs)
    )(init32, pattern)
    # Naive float32 iterative sum drifts noticeably over 20_000 steps; integer counter stays exact.
    naive_sum = np.float32(0.0)
    a32 = np.float32(alpha_val)
    for idx in range(n_long):
        naive_sum = np.float32(naive_sum + np.float32((1.0 if idx % 10 == 0 else 0.0) - a32))
    assert abs(float(naive_sum)) > 1e-4
    assert int(final32.err_count) == n_long // 10
    # Derived single-shot rounding bound: |float32(0.1) - 0.1| * n_long + 4 * u32.
    u32 = unit_roundoff(jnp.float32)
    derived_bound = n_long * abs(float(np.float32(alpha_val)) - alpha_val) + 4.0 * u32
    err_int_count = abs(float(thresh32[-1]) - 1.0)
    assert err_int_count < abs(float(naive_sum))
    assert err_int_count <= derived_bound


def test_conformal_pid_handles_infinite_scores_nan_saturation_and_promotes_bfloat16() -> None:
    """Direct score comparison handles +/-inf, preserves NaN in saturation, and promotes bfloat16."""
    init_bf16 = conformal_pid_init(
        init_quantile=jnp.bfloat16(1.0),
        target_alpha=0.1,
        learning_rate=0.05,
        integral_scale=10.0,
        saturation_const=1.0,
    )
    assert init_bf16.quantile.dtype == jnp.float32

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        s_inf, t_inf = conformal_pid_update(state=init_bf16, score=jnp.float32(jnp.inf))
        assert int(s_inf.err_count) == 1
        assert bool(jnp.isfinite(s_inf.quantile))
        assert bool(jnp.isfinite(t_inf))

        s_ninf, t_ninf = conformal_pid_update(state=s_inf, score=jnp.float32(-jnp.inf))
        assert int(s_ninf.err_count) == 1
        assert bool(jnp.isfinite(s_ninf.quantile))
        assert bool(jnp.isfinite(t_ninf))

        # Proportional lr_scale scales the P-term step size; lr_scale == 0 is valid.
        s_scaled, _ = conformal_pid_update(
            state=init_bf16, score=jnp.float32(2.0), lr_scale=jnp.float32(4.0)
        )
        assert_forward_error(
            s_scaled.quantile,
            np.float64(1.0 + 0.05 * 4.0 * 0.9),
            condition=1.0,
            what="proportional lr_scale quantile update",
        )

        s_zero, _ = conformal_pid_update(
            state=init_bf16, score=jnp.float32(2.0), lr_scale=jnp.float32(0.0)
        )
        assert int(s_zero.step) == 1
        assert int(s_zero.err_count) == 1
        assert float(s_zero.quantile) == float(init_bf16.quantile)

    # Non-finite or negative lr_scale skips the update (apply_if_finite semantics).
    for bad_scale in (jnp.float32(jnp.nan), jnp.float32(jnp.inf), jnp.float32(-1.0)):
        s_skip, t_skip = conformal_pid_update(
            state=init_bf16, score=jnp.float32(2.0), lr_scale=bad_scale
        )
        assert float(s_skip.quantile) == float(init_bf16.quantile)
        assert float(t_skip) == float(init_bf16.last_threshold)
        assert int(s_skip.step) == int(init_bf16.step)
        assert int(s_skip.err_count) == int(init_bf16.err_count)

    # Negative lr_scale also skips under jit, vmap, and lax.scan.
    scales = jnp.array([-2.0, 0.0, 1.0], dtype=jnp.float32)
    vmapped_state, vmapped_thresh = jax.jit(
        jax.vmap(
            lambda sc: conformal_pid_update(state=init_bf16, score=jnp.float32(2.0), lr_scale=sc)
        )
    )(scales)
    assert int(vmapped_state.step[0]) == 0
    assert float(vmapped_thresh[0]) == float(init_bf16.last_threshold)
    assert int(vmapped_state.step[1]) == 1
    assert int(vmapped_state.step[2]) == 1

    scanned_state, _ = jax.jit(
        lambda st, scs: jax.lax.scan(
            lambda cur, sc: conformal_pid_update(state=cur, score=jnp.float32(2.0), lr_scale=sc),
            st,
            scs,
        )
    )(init_bf16, scales)
    assert int(scanned_state.step) == 2

    # Step counter saturates safely at int32 max without wrapping to -2^31 or producing NaN.
    i32_max = jnp.int32(np.iinfo(np.int32).max)
    for c_sat in (0.0, 1.0):
        st_edge = dc.replace(
            conformal_pid_init(
                init_quantile=jnp.float32(1.0),
                target_alpha=0.1,
                learning_rate=0.05,
                integral_scale=1.0,
                saturation_const=c_sat,
            ),
            step=i32_max - jnp.int32(1),
            err_count=jnp.int32(np.iinfo(np.int32).max // 10),
        )
        st_at_max, t_at_max = conformal_pid_update(state=st_edge, score=jnp.float32(2.0))
        assert int(st_at_max.step) == int(i32_max)
        assert bool(jnp.isfinite(t_at_max))
        st_sat, t_sat = conformal_pid_update(state=st_at_max, score=jnp.float32(2.0))
        assert int(st_sat.step) == int(i32_max)
        assert bool(jnp.isfinite(t_sat))


def test_dtaci_matches_reference_oracle_and_recovers_on_zero_beta_stretch() -> None:
    """DtACI matches Gibbs & Candès (2024) unclipped recursion and recovers on beta=0."""
    rng = np.random.default_rng(11)
    # Include a 40-step stretch of beta = 0 (impossible finite coverage) where alpha must go <= 0.
    betas_np = np.concatenate(
        [rng.uniform(0.0, 1.0, size=60), np.zeros(40), rng.uniform(0.0, 1.0, size=60)]
    )
    gammas = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)
    ref_agg, ref_experts = _reference_dtaci_float64(
        betas_np, alpha=0.1, gammas=gammas, eta=2.72, sigma=1.0 / 1000.0
    )

    with jax.enable_x64(True):
        init64 = dtaci_init(target_alpha=0.1, dtype=jnp.float64)
        assert init64.gammas == gammas
        assert init64.eta == 2.72
        assert init64.sigma == 1.0 / 1000.0

        def step(state, beta):
            next_state = dtaci_update(state=state, beta_t=beta)
            return next_state, (next_state.current_alpha, next_state.expert_alphas)

        final64, (agg64, experts64) = jax.jit(lambda s, xs: jax.lax.scan(step, s, xs))(
            init64, jnp.asarray(betas_np, dtype=jnp.float64)
        )
        # Log-space softmax vs linear-space oracle: condition bounded by T * eta * max(loss) + 1.
        dtaci_cond = 1.0 + len(betas_np) * 2.72
        assert_forward_error(agg64, ref_agg, condition=dtaci_cond, what="DtACI aggregated alpha")
        assert_forward_error(
            experts64, ref_experts, condition=dtaci_cond, what="DtACI expert alphas"
        )
        # During the beta=0 stretch, unclipped alpha drops <= 0 so coverage recovers immediately.
        assert float(np.min(np.asarray(agg64[60:100]))) <= 0.0
        assert float(np.min(np.asarray(experts64[60:100]))) < 0.0
        assert bool(jnp.isfinite(final64.current_alpha))

    # Strict promotion + bfloat16 promotion + vmap compatibility.
    init_bf16 = dtaci_init(target_alpha=0.1, dtype=jnp.bfloat16)
    assert init_bf16.expert_alphas.dtype == jnp.float32
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        batched = jax.vmap(lambda b: dtaci_update(state=init_bf16, beta_t=b))(
            jnp.array([0.0, 0.1, 0.5], dtype=jnp.float32)
        )
        assert batched.current_alpha.shape == (3,)
        assert bool(jnp.all(jnp.isfinite(batched.current_alpha)))


def test_effective_sample_size_handles_tiny_large_empty_and_negative_weights() -> None:
    """Rescaled Kish ESS stays exact on tiny normal, large, empty, and uniform-sign weights."""
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        for w_val in (1e-20, 1e-35, 1e30, 3e38):
            ess = effective_sample_size(jnp.full((10,), w_val, dtype=jnp.float32))
            assert_forward_error(
                ess, np.float64(10.0), condition=1.0, what=f"ESS uniform scale {w_val}"
            )
        assert float(effective_sample_size(jnp.zeros((10,), dtype=jnp.float32))) == 0.0
        assert float(effective_sample_size(jnp.zeros((0,), dtype=jnp.float32))) == 0.0
        assert float(effective_sample_size(jnp.array([-1.0, -1.0], dtype=jnp.float32))) == 2.0
        # Reverse-mode gradients stay finite on finite positive and all-zero weights.
        for arr in (
            jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
            jnp.zeros((3,), dtype=jnp.float32),
        ):
            g = jax.jit(jax.grad(effective_sample_size))(arr)
            assert bool(jnp.all(jnp.isfinite(g)))
    assert bool(jnp.isnan(effective_sample_size(jnp.array([1.0, jnp.nan], dtype=jnp.float32))))


@pytest.mark.parametrize("dtype_name", ["float32", "float64"])
@pytest.mark.parametrize(
    "weights_list", [[1.0, jnp.inf], [1.0, jnp.inf, 1.0], [jnp.inf, jnp.inf, 1.0]]
)
def test_effective_sample_size_of_posinf_weight_is_nan(
    dtype_name: str, weights_list: list[float]
) -> None:
    """Infinite weights return NaN across dtypes and eager/jit/vmap/scan execution."""
    with jax.enable_x64(dtype_name == "float64"):
        dtype = jnp.float64 if dtype_name == "float64" else jnp.float32
        w = jnp.asarray(weights_list, dtype=dtype)
        assert bool(jnp.isnan(effective_sample_size(w)))
        assert bool(jnp.isnan(jax.jit(effective_sample_size)(w)))
        batch = jnp.stack([w, jnp.ones_like(w)], axis=0)
        vmapped = jax.jit(jax.vmap(effective_sample_size))(batch)
        assert bool(jnp.isnan(vmapped[0]))
        assert_forward_error(
            vmapped[1], np.float64(len(weights_list)), condition=1.0, what="ESS vmap finite lane"
        )
        _, scanned = jax.jit(
            lambda xs: jax.lax.scan(lambda c, x: (c, effective_sample_size(x)), jnp.int32(0), xs)
        )(batch)
        assert bool(jnp.isnan(scanned[0]))
        assert_forward_error(
            scanned[1], np.float64(len(weights_list)), condition=1.0, what="ESS scan finite lane"
        )
