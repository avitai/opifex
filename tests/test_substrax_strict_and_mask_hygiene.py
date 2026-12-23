"""Regression tests for strict dtype promotion, debug_nans safety, and NaN-safe bool masks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opifex.core.physics.continuity import _floating_dtype
from opifex.core.solver.implicit import dense_tangent_solve
from opifex.fields.field import Box, CenteredGrid
from opifex.neural.dtypes import default_float_dtype
from opifex.optimization.variational.assimilation import (
    _align_window_masks,
    _precision_observation_quad,
    _resolve_obs_variance,
)
from opifex.solvers.ude import tsit5_solve, UDEConfig
from opifex.uncertainty.aggregators.ensemble import (
    compute_ensemble_predictive,
    gaussian_mixture_quantile,
)
from opifex.uncertainty.assimilation.updates import observation_matrix_from_mask
from opifex.uncertainty.conformal.advanced import feedback_covariate_shift_weights
from opifex.uncertainty.conformal.regression import _compute_censored_weights
from opifex.uncertainty.conformal.scores import conformal_quantile, ipcw_conformal_quantile
from opifex.uncertainty.conformal.selection import (
    conformal_fdr_selection,
    jomi_post_selection_lower_bound,
)
from opifex.uncertainty.conformal.time_series import conformal_pid_init, conformal_pid_update
from opifex.uncertainty.likelihoods import censored_gaussian_log_likelihood
from opifex.uncertainty.propagation import propagate_joint_samples
from opifex.uncertainty.scientific.sampling import halton_sequence
from opifex.uncertainty.statespace._gramian import exponential_and_gramian
from opifex.uncertainty.statespace.kernels import periodic_kernel


def test_nan_and_negative_masks_evaluate_false_across_mask_sites() -> None:
    """Numeric masks with NaN or <=0 entries must map to False, never True."""
    mask = jnp.array([1.0, jnp.nan, 0.0, -2.0], dtype=jnp.float32)

    # 1. Variational assimilation observation misfit, window alignment, and host variance check.
    pred = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    obs = jnp.array([0.0, jnp.nan, 99.0, -99.0], dtype=jnp.float32)
    with jax.debug_nans(True):
        misfit = _precision_observation_quad(pred, obs, obs_variance=1.0, mask=mask)
    assert bool(jnp.isfinite(misfit))
    assert float(misfit) == 0.5

    aligned = _align_window_masks(mask, jnp.zeros((1, 4), dtype=jnp.float32), window=1)
    np.testing.assert_array_equal(np.asarray(aligned[0]), np.array([True, False, False, False]))

    # Host variance check ignores invalid variance at NaN-masked entries.
    var = np.array([1.0, -5.0, -5.0, -5.0], dtype=np.float32)
    resolved = _resolve_obs_variance(var, mask=np.asarray(mask))
    assert resolved is var

    # 2. Assimilation observation matrix selection.
    h_mat = observation_matrix_from_mask(mask, state_dim=4)
    assert h_mat.shape == (1, 4)
    np.testing.assert_array_equal(np.asarray(h_mat[0]), np.array([1.0, 0.0, 0.0, 0.0]))

    # 3. Censored conformal regression event indicators.
    targets = jnp.array([1.0, 0.5, 0.5, 0.5], dtype=jnp.float32)
    active, _, _ = _compute_censored_weights(
        observed_targets=targets,
        cutoff=2.0,
        positivity_floor=1e-3,
        censoring_times=None,
        event_indicators=mask,
        censoring_survival=jnp.ones(4, dtype=jnp.float32),
    )
    np.testing.assert_array_equal(np.asarray(active), np.array([True, False, False, False]))

    # 4. Conformal FDR null mask & JOMI cohort mask.
    cal = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)
    test = jnp.array([0.5], dtype=jnp.float32)
    res_nan = conformal_fdr_selection(cal, test, q=0.2, cal_null_mask=mask)
    res_bool = conformal_fdr_selection(
        cal, test, q=0.2, cal_null_mask=jnp.array([True, False, False, False])
    )
    np.testing.assert_array_equal(np.asarray(res_nan.p_values), np.asarray(res_bool.p_values))

    jomi_nan = jomi_post_selection_lower_bound(
        cal_predictions=jnp.zeros(4, dtype=jnp.float32),
        cal_targets=jnp.array([1.0, jnp.nan, 2.0, 3.0], dtype=jnp.float32),
        cal_selected_mask=mask,
        test_predictions=jnp.array([0.0], dtype=jnp.float32),
        alpha=0.2,
    )
    assert bool(~jnp.isnan(jomi_nan[0]))

    # 5. Censored Gaussian exact_mask explicitly rejects non-bool masks and handles bool cleanly.
    with pytest.raises(ValueError, match="boolean dtype"):
        censored_gaussian_log_likelihood(
            jnp.array([0.0, -jnp.inf, -jnp.inf, -jnp.inf], dtype=jnp.float32),
            jnp.array([0.0, 1.0, 1.0, 1.0], dtype=jnp.float32),
            mean=jnp.zeros(4, dtype=jnp.float32),
            scale=jnp.ones(4, dtype=jnp.float32),
            exact_mask=mask,
        )
    ll_bool = censored_gaussian_log_likelihood(
        jnp.array([0.0, -jnp.inf, -jnp.inf, -jnp.inf], dtype=jnp.float32),
        jnp.array([0.0, 1.0, 1.0, 1.0], dtype=jnp.float32),
        mean=jnp.zeros(4, dtype=jnp.float32),
        scale=jnp.ones(4, dtype=jnp.float32),
        exact_mask=jnp.array([True, False, False, False]),
    )
    assert bool(jnp.all(jnp.isfinite(ll_bool)))


def test_strict_dtype_promotion_and_debug_nans_across_hardened_modules() -> None:
    """Valid calls must trace cleanly under strict dtype promotion and jax.debug_nans(True)."""
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        # 1. Strict dtype resolution helpers.
        assert _floating_dtype(jnp.array([1, 2], dtype=jnp.int32)) == jnp.float32
        assert _floating_dtype(jnp.array([1.0], dtype=jnp.bfloat16)) == jnp.bfloat16
        assert default_float_dtype() == jnp.float32
        grid = CenteredGrid(jnp.array([1, 2, 3], dtype=jnp.int32), Box((0.0,), (3.0,)))
        assert grid.dx.dtype == jnp.float32
        pts = halton_sequence(
            num_samples=4,
            lower=jnp.array([0, 0], dtype=jnp.int32),
            upper=jnp.array([1, 1], dtype=jnp.int32),
        )
        assert pts.dtype == jnp.float32

        # 2. Implicit dense solver & Tsit5 UDE solver under debug_nans(True).
        mat = jnp.array([[2.0, 0.5], [0.5, 3.0]], dtype=jnp.float32)
        sol = jax.jit(lambda b: dense_tangent_solve(lambda v: mat @ v, b))(
            jnp.array([1.0, -1.0], dtype=jnp.float32)
        )
        assert bool(jnp.all(jnp.isfinite(sol)))

        ode_sol = jax.jit(
            lambda y0: tsit5_solve(
                lambda _t, y, _a: -y,
                y0,
                jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32),
                config=UDEConfig(adaptive=False, dt0=0.1),
            )
        )(jnp.array([1.0], dtype=jnp.float32))
        assert bool(jnp.all(jnp.isfinite(ode_sol.fields["y"])))

        # Default adaptive RecursiveCheckpointAdjoint Tsit5 eager & grad under debug_nans(True).
        ts_grid = jnp.linspace(0.0, 0.5, 4, dtype=jnp.float32)
        adaptive_sol = tsit5_solve(
            lambda _t, y, _a: -y,
            jnp.array([1.0], dtype=jnp.float32),
            ts_grid,
            config=UDEConfig(),
        )
        assert bool(jnp.all(jnp.isfinite(adaptive_sol.fields["y"])))
        adaptive_grad = jax.grad(
            lambda y0: jnp.sum(
                tsit5_solve(lambda _t, y, _a: -y, y0, ts_grid, config=UDEConfig()).fields["y"]
            )
        )(jnp.array([1.0], dtype=jnp.float32))
        assert bool(jnp.all(jnp.isfinite(adaptive_grad)))

        # 3. Ensemble, conformal, propagation, and Gramian under debug_nans(True).
        means = jnp.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]], dtype=jnp.float32)
        scales = jnp.ones_like(means)
        q_mix = jax.jit(lambda m, s: gaussian_mixture_quantile(m, s, q=0.5))(means, scales)
        assert bool(jnp.all(jnp.isfinite(q_mix)))
        pred_dist = compute_ensemble_predictive(means, scales, quantile_levels=(0.5,))
        assert pred_dist.variance is not None and bool(jnp.all(jnp.isfinite(pred_dist.variance)))

        scores = jnp.array([1, 2, 3, 4, 5], dtype=jnp.int32)
        q_c = conformal_quantile(scores=scores, alpha=0.2)
        assert q_c.dtype == jnp.float32 and bool(jnp.isfinite(q_c))

        q_w = ipcw_conformal_quantile(
            scores=scores,
            calibration_weights=jnp.ones(5, dtype=jnp.float32),
            test_weight=1.0,
            alpha=0.2,
        )
        assert bool(jnp.isfinite(q_w))

        w_cal, w_test = feedback_covariate_shift_weights(
            log_calibration_ratios=jnp.zeros(4, dtype=jnp.float32),
            log_test_ratios=jnp.zeros(2, dtype=jnp.float32),
        )
        assert bool(jnp.all(jnp.isfinite(w_cal))) and bool(jnp.all(jnp.isfinite(w_test)))

        prop = propagate_joint_samples(
            lambda x: jnp.sum(x, axis=-1),
            parameter_samples=jnp.array([[0.0], [1.0], [2.0], [3.0]], dtype=jnp.float32),
            alpha=0.2,
            discrepancy_half_width=jnp.asarray(0.1, dtype=jnp.float32),
        )
        assert prop.discrepancy_adjusted_interval is not None
        assert bool(jnp.all(jnp.isfinite(prop.discrepancy_adjusted_interval.upper)))

        drift = jnp.array([[-1.0]], dtype=jnp.float32)
        disp = jnp.array([[1.0]], dtype=jnp.float32)
        exp_m, gram_m = exponential_and_gramian(
            drift, disp, jnp.array([0.1, 0.5], dtype=jnp.float32)
        )
        assert bool(jnp.all(jnp.isfinite(exp_m))) and bool(jnp.all(jnp.isfinite(gram_m)))

    # periodic_kernel under strict dtype promotion (outside debug_nans because upstream TFP
    # bessel_ive evaluates sin(pi * v) / (pi * v) at v=0 in an unselected branch).
    with jax.numpy_dtype_promotion("strict"):
        pk = periodic_kernel(variance=1.0, lengthscale=1.0, period=2.0, order=2)
        assert pk.feedback.dtype == jnp.float32 and pk.transition_parameters.dtype == jnp.float32

    # Direct score comparison on +/-inf keeps ConformalPID state finite under debug_nans.
    pid_init = conformal_pid_init(
        init_quantile=jnp.float32(1.0), target_alpha=0.1, learning_rate=0.05, dtype=jnp.float32
    )
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        for ext_score, expected_errs in ((jnp.float32(jnp.inf), 1), (jnp.float32(-jnp.inf), 0)):
            next_state, next_thresh = conformal_pid_update(state=pid_init, score=ext_score)
            assert int(next_state.err_count) == expected_errs
            assert bool(jnp.isfinite(next_state.quantile))
            assert bool(jnp.isfinite(next_thresh))
