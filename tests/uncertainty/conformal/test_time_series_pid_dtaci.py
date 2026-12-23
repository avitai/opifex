"""Tests for Conformal PID Control and DtACI in ``opifex.uncertainty.conformal.time_series``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from opifex.uncertainty.conformal.time_series import (
    conformal_pid_init,
    conformal_pid_predict,
    conformal_pid_update,
    dtaci_init,
    dtaci_update,
)


def test_conformal_pid_neumaier_dekker_eliminates_float32_drift() -> None:
    """Over 100k float32 steps at alpha=0.1, Neumaier + Dekker split stays drift-free."""
    n_steps = 100_000
    # Exactly 10% miscoverage pattern: 1 every 10 steps => exact cumulative sum(err - 0.1) == 0.
    scores = jnp.where(jnp.arange(n_steps) % 10 == 0, jnp.float32(2.0), jnp.float32(0.0))
    init_state = conformal_pid_init(
        init_quantile=jnp.float32(1.0),
        target_alpha=0.1,
        learning_rate=0.0,
        integral_scale=0.0,
        dtype=jnp.float32,
    )

    def body(state, score):
        next_state, _ = conformal_pid_update(state=state, score=score)
        return next_state, None

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        final_state, _ = jax.jit(lambda s, xs: jax.lax.scan(body, s, xs))(init_state, scores)

    compensated_sum = float(final_state.err_sum + final_state.err_comp)
    assert abs(compensated_sum) < 1e-6

    # Positive control: naive float32 accumulation drifts by > 1e-4 (>100x worse) over 100k steps.
    def naive_body(acc, score):
        err = jnp.where(score > jnp.float32(1.0), jnp.float32(1.0), jnp.float32(0.0))
        return acc + (err - jnp.float32(0.1)), None

    naive_sum, _ = jax.jit(lambda xs: jax.lax.scan(naive_body, jnp.float32(0.0), xs))(scores)
    assert abs(float(naive_sum)) > 1e-4


def test_conformal_pid_tracking_saturation_decay_and_predict() -> None:
    """Conformal PID tracks shifted score distributions and emits valid PredictionIntervals."""
    rng = np.random.default_rng(17)
    # Distribution shift: scores jump from scale 1.0 to 4.0 halfway through.
    scores = jnp.asarray(
        np.concatenate([rng.exponential(1.0, size=400), rng.exponential(4.0, size=400)]),
        dtype=jnp.float32,
    )
    init_state = conformal_pid_init(
        init_quantile=jnp.float32(1.0),
        target_alpha=0.1,
        learning_rate=0.1,
        integral_scale=0.5,
        saturation_const=0.05,
        decay_power=0.1,
        dtype=jnp.float32,
    )

    def step(state, score):
        covered = score <= state.last_threshold
        next_state, thresh = conformal_pid_update(state=state, score=score, scorecast=0.25)
        return next_state, (thresh, covered)

    final_state, (thresholds, covered) = jax.jit(lambda s, xs: jax.lax.scan(step, s, xs))(
        init_state, scores
    )
    assert thresholds.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(thresholds)))
    # Threshold adapts upward after the shift.
    assert float(jnp.mean(thresholds[600:])) > 2.0 * float(jnp.mean(thresholds[100:300]))
    # Empirical coverage tracks near 1 - alpha = 0.9.
    emp_cov = float(jnp.mean(covered[100:]))
    assert 0.80 <= emp_cov <= 0.98

    preds = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    interval = conformal_pid_predict(state=final_state, predictions=preds, scorecast=0.25)
    assert interval.method == "conformal_pid"
    assert bool(jnp.all(interval.upper > interval.lower))


def test_conformal_pid_closed_loop_i_d_feedback_and_nan_propagation() -> None:
    """Conformal PID feeds full P+I+D threshold back into err_t and propagates NaN scores."""
    # 1. Pure integral feedback (learning_rate=0, integral_scale=1.0) on constant score 5.0
    # must settle around the constant score instead of winding up unboundedly.
    init_i = conformal_pid_init(
        init_quantile=jnp.float32(0.0),
        target_alpha=0.1,
        learning_rate=0.0,
        integral_scale=1.0,
        dtype=jnp.float32,
    )
    const_scores = jnp.full((80,), 5.0, dtype=jnp.float32)

    def step_i(state, score):
        next_state, thresh = conformal_pid_update(state=state, score=score)
        return next_state, thresh

    final_i, thresh_i = jax.jit(lambda s, xs: jax.lax.scan(step_i, s, xs))(init_i, const_scores)
    assert abs(float(final_i.last_threshold) - 5.0) <= 1.2
    assert float(jnp.max(thresh_i)) < 7.0

    # 2. Exact scorecast (D-term = 10.0) already covers score = 10.0 -> err_t = 0, so quantile
    # decreases rather than mistaking score > q_t (= 0.0) as a miscoverage.
    init_d = conformal_pid_init(
        init_quantile=jnp.float32(0.0),
        target_alpha=0.1,
        learning_rate=0.2,
        integral_scale=0.0,
        init_scorecast=10.0,
        dtype=jnp.float32,
    )
    next_d, _ = conformal_pid_update(state=init_d, score=jnp.float32(10.0), scorecast=10.0)
    assert float(next_d.quantile) < 0.0

    # 3. NaN score propagates NaN into err_sum/quantile/threshold rather than registering covered.
    nan_state, nan_thresh = conformal_pid_update(state=init_i, score=jnp.float32(np.nan))
    assert bool(jnp.isnan(nan_thresh))
    assert bool(jnp.isnan(nan_state.err_sum))


def test_dtaci_adapts_step_size_across_regime_shift_and_transforms() -> None:
    """DtACI adapts expert weights across stationary vs shifted regimes in log space."""
    # First 200 steps: stationary beta_t around 0.1; next 200 steps: abrupt shift to 0.01.
    betas = jnp.asarray(np.concatenate([np.full(200, 0.15), np.full(200, 0.01)]), dtype=jnp.float32)
    init_state = dtaci_init(
        target_alpha=0.1,
        gammas=(0.001, 0.01, 0.05, 0.2),
        eta=2.0,
        sigma=0.02,
        dtype=jnp.float32,
    )

    def step(state, beta):
        next_state = dtaci_update(state=state, beta_t=beta)
        return next_state, (next_state.current_alpha, jnp.exp(next_state.log_weights))

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        final_state, (alphas, weights_hist) = jax.jit(lambda s, xs: jax.lax.scan(step, s, xs))(
            init_state, betas
        )

    assert alphas.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(alphas)))
    assert bool(jnp.all(jnp.isfinite(weights_hist)))
    # Probabilities sum to 1 and respect fixed-share floor sigma / K.
    np.testing.assert_allclose(np.asarray(jnp.sum(weights_hist, axis=-1)), 1.0, atol=1e-5)
    assert float(jnp.min(weights_hist)) >= 0.02 / 4.0 - 1e-4
    # After abrupt drop of beta_t to 0.01, fast experts pull aggregated current_alpha down.
    assert float(final_state.current_alpha) < 0.05
    # Batched vmap over independent beta streams works cleanly.
    batch_states = jax.vmap(lambda b: dtaci_update(state=init_state, beta_t=b))(
        jnp.array([0.05, 0.1, 0.2], dtype=jnp.float32)
    )
    assert batch_states.current_alpha.shape == (3,)
    # Experts clipped at the [0, 1] boundary reset their Neumaier compensation to 0.0.
    clipped_state = dtaci_init(
        target_alpha=0.1,
        gammas=(0.5,),
        init_alpha=0.05,
        dtype=jnp.float32,
    )
    clipped_state = dtaci_update(state=clipped_state, beta_t=0.0)
    assert float(clipped_state.expert_alphas[0]) == 0.0
    assert float(clipped_state.expert_comps[0]) == 0.0
