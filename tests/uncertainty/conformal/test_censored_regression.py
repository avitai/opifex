"""Tests for clean-room right-censored and doubly-robust conformal regression.

Verifies the mathematical contracts in
``docs/clean_room_specs/censored_conformal_prediction.md``:

* Candès, Lei & Ren (2023, JRSS-B 85(1):24-45, arXiv:2103.09763) — cutoff filtration
  ``C_i >= c_0``, IPCW weights ``1 / G(c_0 | X_i)``, and monotonicity lifting to
  ``P(T >= L_hat(X)) >= 1 - alpha``.
* Tibshirani, Foygel Barber, Candès & Ramdas (2019, NeurIPS, Eqs. 7-8, 10) — weighted
  conformal quantile with test-point atom ``w_{n+1}(x)`` at ``+inf``.
* Farina, Tchetgen Tchetgen & Kuchibhotla (2025, arXiv:2501.04615) — deterministic
  Kaplan-Meier IPCW weights applied to ``min(T_obs, c_0)`` under general right censoring;
  Sesia & Svetnik (2025, ICML, arXiv:2412.09729) — doubly-robust minimum
  ``min(L_calibrated, L_nominal)`` (``max(q_hat_{1-alpha}, 0)``).
"""

from __future__ import annotations

import dataclasses as dc
import math
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.metrics.functional import reverse_kaplan_meier
from scipy import stats
from substrax.testing import TraceCounter

from opifex.uncertainty.conformal import (
    CensoredConformalState,
    CensoredSplitConformalRegressor,
    effective_sample_size,
    ipcw_conformal_quantile,
    minimum_calibration_size,
    signed_lower_residual_score,
)


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


class TestCensoredScoreAndQuantilePrimitives:
    """Unit invariants for signed lower scores, Kish ESS, and weighted quantiles."""

    def test_signed_lower_residual_score_truncates_targets_and_sanitizes_inf(self) -> None:
        preds = jnp.array([6.0, 8.0, 7.5])
        targets = jnp.array([5.0, 9.0, jnp.inf])
        scores = signed_lower_residual_score(predictions=preds, targets=targets, cutoff=7.0)
        # min(targets, 7.0) = [5.0, 7.0, 7.0] -> preds - min_t = [1.0, 1.0, 0.5]
        assert jnp.allclose(scores, jnp.array([1.0, 1.0, 0.5]), atol=1e-6)

        cqr_scores = signed_lower_residual_score(
            predictions=preds,
            targets=targets,
            cutoff=7.0,
            truncate_predictions=True,
        )
        # min(preds, 7.0) = [6.0, 7.0, 7.0] -> [1.0, 0.0, 0.0]
        assert jnp.allclose(cqr_scores, jnp.array([1.0, 0.0, 0.0]), atol=1e-6)

        scaled = signed_lower_residual_score(
            predictions=preds,
            targets=targets,
            cutoff=7.0,
            scales=jnp.array([2.0, 0.5, 1.0]),
        )
        assert jnp.allclose(scaled, jnp.array([0.5, 2.0, 0.5]), atol=1e-6)

    def test_effective_sample_size_satisfies_kish_identities(self) -> None:
        equal_active = jnp.array([2.5, 2.5, 0.0, 2.5, 0.0, 2.5])
        assert float(effective_sample_size(equal_active)) == pytest.approx(4.0, rel=1e-6)
        assert float(effective_sample_size(7.3 * equal_active)) == pytest.approx(4.0, rel=1e-6)
        assert float(effective_sample_size(jnp.zeros(5))) == 0.0
        assert bool(jnp.isnan(effective_sample_size(jnp.array([1.0, jnp.nan, 2.0]))))
        dominant = jnp.array([1e6, 1.0, 1.0])
        assert 1.0 <= float(effective_sample_size(dominant)) < 1.01

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            for w_arr, expected_dt in (
                (jnp.array([True, True, False, True, False, True]), jnp.float32),
                (jnp.array([2, 2, 0, 2, 0, 2], dtype=jnp.int32), jnp.float32),
                (jnp.array([2.5, 2.5, 0.0, 2.5, 0.0, 2.5], dtype=jnp.bfloat16), jnp.float32),
                (jnp.array([2.5, 2.5, 0.0, 2.5, 0.0, 2.5], dtype=jnp.float32), jnp.float32),
                (jnp.array([2.5, 2.5, 0.0, 2.5, 0.0, 2.5], dtype=jnp.float64), jnp.float64),
            ):
                ess = effective_sample_size(w_arr)
                assert ess.dtype == expected_dt
                assert float(ess) == 4.0

    def test_ipcw_quantile_matches_exact_unweighted_conformal_under_constant_survival(
        self,
    ) -> None:
        """Constant survival ``g_0`` cancels identically when ``w_{n+1} = 1 / g_0``."""
        active_scores = jnp.array([-0.8, -0.2, 0.1, 0.4, 0.7, 1.1, 1.5, 1.9, 2.3, 3.0])
        # Embed 10 active scores among 5 excluded calibration rows (weight 0, arbitrary scores)
        scores = jnp.concatenate([active_scores, jnp.array([-99.0, -50.0, 0.0, 42.0, 100.0])])
        g0 = 0.25
        weights = jnp.concatenate([jnp.full(10, 1.0 / g0), jnp.zeros(5)])

        m = int(active_scores.shape[0])
        for alpha in (0.1, 0.2, 0.35):
            q_ipcw = float(
                ipcw_conformal_quantile(
                    scores=scores,
                    calibration_weights=weights,
                    test_weight=1.0 / g0,
                    alpha=alpha,
                )
            )
            # Exact order statistic inf{s_(k) : k / (m + 1) >= 1 - alpha} = s_(ceil((m+1)(1-alpha)))
            rank_1based = math.ceil((m + 1) * (1.0 - alpha))
            q_exact = float(active_scores[rank_1based - 1])
            assert q_ipcw == pytest.approx(q_exact, abs=1e-6)

        # With only m=10 active points and alpha=0.05 (1/(10+1) > 0.05), quantile MUST be +inf
        q_unattainable = ipcw_conformal_quantile(
            scores=scores,
            calibration_weights=weights,
            test_weight=1.0 / g0,
            alpha=0.05,
        )
        assert bool(jnp.isposinf(q_unattainable))

    def test_ipcw_quantile_is_invariant_to_tie_permutations(self) -> None:
        scores = jnp.array([0.5, 0.5, -0.2, 1.0, 0.5, 1.0])
        weights = jnp.array([1.2, 0.8, 1.5, 1.0, 2.0, 0.5])
        ref = float(
            ipcw_conformal_quantile(
                scores=scores, calibration_weights=weights, test_weight=1.0, alpha=0.25
            )
        )
        rng = np.random.default_rng(123)
        for _ in range(10):
            perm = rng.permutation(scores.shape[0])
            val = float(
                ipcw_conformal_quantile(
                    scores=scores[perm],
                    calibration_weights=weights[perm],
                    test_weight=1.0,
                    alpha=0.25,
                )
            )
            assert val == pytest.approx(ref, abs=0.0)


class TestCensoredSplitConformalRegressorContracts:
    """State, refusal, warning, and JIT/vmap contracts."""

    def test_state_is_frozen_pytree_and_predict_before_fit_raises(self) -> None:
        reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=8.0)
        with pytest.raises(RuntimeError, match=r"fit"):
            reg.predict(predictions=jnp.zeros(4))

        state = reg.fit(
            predictions=jnp.linspace(5.0, 7.0, 20),
            observed_targets=jnp.linspace(5.2, 7.2, 20),
            censoring_times=jnp.full(20, 8.5),
        )
        assert isinstance(state, CensoredConformalState)
        with pytest.raises(dc.FrozenInstanceError):
            state.cutoff = 9.0  # type: ignore[misc]

        leaves, treedef = jax.tree_util.tree_flatten(state)
        assert len(leaves) == 2
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert jnp.array_equal(rebuilt.calibration_scores, state.calibration_scores)

    def test_underfilled_effective_sample_size_warns_and_returns_unbounded_interval(self) -> None:
        reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=8.0)
        # Only 4 points satisfy C_i >= 8.0 (< minimum_calibration_size(0.1) == 9)
        censoring_times = jnp.array([8.5] * 4 + [6.0] * 16)
        with pytest.warns(UserWarning, match=r"effective sample size"):
            state = reg.fit(
                predictions=jnp.full(20, 7.0),
                observed_targets=jnp.full(20, 6.0),
                censoring_times=censoring_times,
            )
        assert state.underfilled is True
        assert state.effective_n < minimum_calibration_size(alpha=0.1)
        interval = reg.with_state(state).predict(predictions=jnp.array([6.5, 7.5]))
        assert bool(jnp.all(jnp.isneginf(interval.lower)))
        assert bool(jnp.all(jnp.isposinf(interval.upper)))

    def test_predict_is_jit_and_vmap_single_compile_compatible(self) -> None:
        rng = np.random.default_rng(7)
        n_cal = 64
        preds_cal = jnp.asarray(rng.uniform(5.0, 8.0, size=n_cal), dtype=jnp.float32)
        c_cal = jnp.asarray(rng.uniform(7.0, 10.0, size=n_cal), dtype=jnp.float32)
        t_latent = preds_cal + jnp.asarray(rng.normal(0.0, 0.5, size=n_cal), dtype=jnp.float32)
        t_obs = jnp.minimum(t_latent, c_cal)
        g_cal = jnp.full(n_cal, 0.75, dtype=jnp.float32)

        reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=7.5)
        state = reg.fit(
            predictions=preds_cal,
            observed_targets=t_obs,
            censoring_times=c_cal,
            censoring_survival=g_cal,
        )
        fitted = reg.with_state(state)

        counter = TraceCounter()
        jitted = jax.jit(
            counter.wrap(lambda p, g: fitted.predict(predictions=p, censoring_survival=g))
        )
        p_test = jnp.linspace(5.5, 8.5, 16, dtype=jnp.float32)
        g_test = jnp.linspace(0.5, 0.9, 16, dtype=jnp.float32)
        with counter.expect(new_traces=1):
            iv1 = jitted(p_test, g_test)
        with counter.expect(new_traces=0):
            iv2 = jitted(p_test + 0.2, g_test)

        eager = fitted.predict(predictions=p_test, censoring_survival=g_test)
        assert jnp.allclose(iv1.lower, eager.lower, atol=1e-6)
        assert bool(jnp.all(jnp.isposinf(iv1.upper)))
        assert bool(jnp.all(iv1.lower <= 7.5))
        assert bool(jnp.all(iv2.lower <= 7.5))

    def test_regime2_km_default_test_survival_uses_km_at_cutoff_not_unity(self) -> None:
        """Regime II KM calibration sets ``default_test_survival`` to ``G_hat(c_0)``, not ``1.0``."""
        rng = np.random.default_rng(42)
        n_cal = 160
        cutoff = 7.5
        t_latent = rng.uniform(6.0, 10.0, size=n_cal)
        c_latent = rng.uniform(5.5, 9.0, size=n_cal)
        t_obs = np.minimum(t_latent, c_latent)
        events = t_latent <= c_latent
        preds_cal = jnp.full(n_cal, 8.0, dtype=jnp.float32)

        reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=cutoff)
        state = reg.fit(
            predictions=preds_cal,
            observed_targets=jnp.asarray(t_obs, dtype=jnp.float32),
            event_indicators=jnp.asarray(events),
        )
        assert state.requires_test_censoring_survival is False
        # Exact population reverse-KM survival for C ~ Uniform(5.5, 9.0) at c_0 = 7.5 is
        # G(7.5) = P(C >= 7.5) = (9.0 - 7.5) / (9.0 - 5.5) = 3 / 7 = 0.428571..., with
        # Greenwood's (1926) variance formula SE_GW = G_hat * sqrt(sum_{u_k < c_0} d_k / (Y_k * (Y_k - d_k)))
        # (3.5 * SE_GW has two-sided normal false-failure probability 2 * Phi(-3.5) = 4.65e-4).
        cens_events = ~events
        cens_before_c0 = np.unique(t_obs[cens_events & (t_obs < cutoff)])
        gw_sum = 0.0
        for u_k in cens_before_c0:
            y_k = int(np.sum(t_obs >= u_k))
            d_k = int(np.sum((t_obs == u_k) & cens_events))
            gw_sum += d_k / (y_k * (y_k - d_k))
        gw_se = state.default_test_survival * math.sqrt(gw_sum)
        assert abs(state.default_test_survival - (3.0 / 7.0)) <= 3.5 * gw_se

        fitted = reg.with_state(state)
        preds_test = jnp.array([7.8, 8.2], dtype=jnp.float32)
        iv_default = fitted.predict(predictions=preds_test)
        iv_explicit_km = fitted.predict(
            predictions=preds_test,
            censoring_survival=jnp.full_like(preds_test, state.default_test_survival),
        )
        iv_unity_surv = fitted.predict(
            predictions=preds_test,
            censoring_survival=jnp.ones_like(preds_test),
        )
        # Both predict() calls construct identical jnp.full_like(preds_test, default_test_survival)
        # arrays and dispatch to the single @jax.jit _predict_censored_lower_kernel executable
        # with identical static config tuple (zero jit-vs-eager split):
        np.testing.assert_array_equal(
            np.asarray(iv_default.lower), np.asarray(iv_explicit_km.lower)
        )
        assert bool(jnp.all(iv_default.lower <= iv_unity_surv.lower))

        # Regime II explicit-censoring_survival contract: both implicit and explicit fit() execute
        # eagerly (no @jax.jit on fit or _compute_censored_weights) through the identical
        # reverse_kaplan_meier(obs_arr, ev_arr, eval_times=minimum(obs_arr, cutoff)),
        # jnp.maximum(..., positivity_floor), and jnp.where(active, ...) operations on identical
        # float32 operands, and predict() dispatches to the same @jax.jit kernel with identical
        # static config (excluding requires_test_censoring_survival):
        obs_arr = jnp.asarray(t_obs, dtype=jnp.float32)
        ev_arr = jnp.asarray(events)
        km_at_trunc = reverse_kaplan_meier(
            obs_arr,
            ev_arr,
            eval_times=jnp.minimum(obs_arr, jnp.float32(cutoff)),
            left_continuous=True,
        )
        state_explicit_km = reg.fit(
            predictions=preds_cal,
            observed_targets=obs_arr,
            event_indicators=ev_arr,
            censoring_survival=km_at_trunc,
        )
        np.testing.assert_array_equal(
            np.asarray(state_explicit_km.calibration_weights),
            np.asarray(state.calibration_weights),
        )
        np.testing.assert_array_equal(
            np.asarray(state_explicit_km.calibration_scores),
            np.asarray(state.calibration_scores),
        )
        iv_from_explicit_fit = reg.with_state(state_explicit_km).predict(
            predictions=preds_test,
            censoring_survival=jnp.full_like(preds_test, state.default_test_survival),
        )
        np.testing.assert_array_equal(
            np.asarray(iv_from_explicit_fit.lower),
            np.asarray(iv_default.lower),
        )

    def test_predict_requires_censoring_survival_when_fit_supplied_censoring_survival(
        self,
    ) -> None:
        """When ``fit`` uses covariate-dependent ``censoring_survival``, ``predict`` requires it."""
        preds_cal = jnp.linspace(5.0, 8.0, 30, dtype=jnp.float32)
        obs_cal = jnp.linspace(5.2, 8.2, 30, dtype=jnp.float32)
        g_cal = jnp.linspace(0.5, 0.9, 30, dtype=jnp.float32)
        reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=7.5)

        state_r1 = reg.fit(
            predictions=preds_cal,
            observed_targets=obs_cal,
            censoring_times=jnp.full(30, 8.0, dtype=jnp.float32),
            censoring_survival=g_cal,
        )
        assert state_r1.requires_test_censoring_survival is True
        with pytest.raises(ValueError, match=r"censoring_survival"):
            reg.with_state(state_r1).predict(predictions=jnp.array([6.5, 7.0]))

        state_r2 = reg.fit(
            predictions=preds_cal,
            observed_targets=obs_cal,
            event_indicators=jnp.ones(30, dtype=jnp.bool_),
            censoring_survival=g_cal,
        )
        assert state_r2.requires_test_censoring_survival is True
        with pytest.raises(ValueError, match=r"censoring_survival"):
            reg.with_state(state_r2).predict(predictions=jnp.array([6.5, 7.0]))

        valid_iv = reg.with_state(state_r2).predict(
            predictions=jnp.array([6.5, 7.0], dtype=jnp.float32),
            censoring_survival=jnp.array([0.7, 0.8], dtype=jnp.float32),
        )
        assert valid_iv.lower.shape == (2,)

    def test_censored_conformal_preserves_float64_dtype(self) -> None:
        """Float64 inputs preserve float64 precision when ``jax_enable_x64`` is active."""
        with jax.enable_x64(True):
            preds_cal = jnp.linspace(5.0, 8.0, 24, dtype=jnp.float64)
            obs_cal = preds_cal - jnp.asarray(0.25, dtype=jnp.float64)
            reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=7.5)
            state = reg.fit(
                predictions=preds_cal,
                observed_targets=obs_cal,
                censoring_times=jnp.full(24, 8.5, dtype=jnp.float64),
            )
            assert state.calibration_scores.dtype == jnp.float64
            assert state.calibration_weights.dtype == jnp.float64
            iv = reg.with_state(state).predict(predictions=jnp.array([6.5, 7.2], dtype=jnp.float64))
            assert iv.lower.dtype == jnp.float64
            assert iv.upper.dtype == jnp.float64

    def test_ipcw_quantile_and_censored_validation_ulps_and_nan(self) -> None:
        """IPCW quantile validates weights, avoids float32 ULP +inf shortfalls, and propagates NaN."""
        with pytest.raises(ValueError, match="non-negative"):
            ipcw_conformal_quantile(
                scores=jnp.array([0.1, 1.0]),
                calibration_weights=jnp.array([-1.0, 1.0]),
                test_weight=1.0,
                alpha=0.1,
            )
        with pytest.raises(ValueError, match="non-negative"):
            ipcw_conformal_quantile(
                scores=jnp.array([0.1, 1.0]),
                calibration_weights=jnp.array([1.0, 1.0]),
                test_weight=-0.5,
                alpha=0.1,
            )
        with pytest.raises(ValueError, match="scalar"):
            ipcw_conformal_quantile(
                scores=jnp.array([0.1, 1.0]),
                calibration_weights=jnp.array([1.0, 1.0]),
                test_weight=jnp.array([1.0, 1.0]),
                alpha=0.1,
            )

        # Float32 power-of-2 scaling + exact comparison selects scores_41[-1] == 41.0 at test_weight=0.0
        scores_41 = jnp.arange(1.0, 42.0, dtype=jnp.float32)
        q_zero_test = ipcw_conformal_quantile(
            scores=scores_41,
            calibration_weights=jnp.ones(41, dtype=jnp.float32),
            test_weight=jnp.float32(0.0),
            alpha=1e-7,
        )
        assert float(q_zero_test) == float(scores_41[-1])

        # IEEE-754 float(1/3) = 0.3333333333333333 < 1/3, so minimum_calibration_size(1/3) == 3:
        # n == 2 returns +inf, whereas n == 3 with equal w = 0.3 in float32 returns scores[2] = 3.0.
        assert minimum_calibration_size(alpha=1.0 / 3.0) == 3
        q_under_1_3 = ipcw_conformal_quantile(
            scores=jnp.array([1.0, 2.0], dtype=jnp.float32),
            calibration_weights=jnp.array([0.3, 0.3], dtype=jnp.float32),
            test_weight=jnp.float32(0.3),
            alpha=1.0 / 3.0,
        )
        assert bool(jnp.isposinf(q_under_1_3))
        q_boundary = ipcw_conformal_quantile(
            scores=jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
            calibration_weights=jnp.array([0.3, 0.3, 0.3], dtype=jnp.float32),
            test_weight=jnp.float32(0.3),
            alpha=1.0 / 3.0,
        )
        assert float(q_boundary) == 3.0

        # Positive-weight equality with zero-weight excluded entries (e.g. Type-I censored
        # calibration without censoring_survival): n_active=74, n_zero=5, alpha=0.84 has exact
        # conformal_quantile_rank(74, 0.84) = ceil(75 * 0.16) = 12 -> score 12.0, not 13.0.
        scores_79 = jnp.concatenate(
            [
                jnp.arange(1.0, 75.0, dtype=jnp.float32),
                jnp.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=jnp.float32),
            ]
        )
        weights_79 = jnp.concatenate(
            [jnp.ones(74, dtype=jnp.float32), jnp.zeros(5, dtype=jnp.float32)]
        )
        q_mixed_zero = ipcw_conformal_quantile(
            scores=scores_79,
            calibration_weights=weights_79,
            test_weight=jnp.float32(1.0),
            alpha=0.84,
        )
        assert float(q_mixed_zero) == 12.0

        # End-to-end Regime I without censoring_survival produces exact 0/1 indicator weights:
        reg_type1 = CensoredSplitConformalRegressor(alpha=0.84, cutoff=100.0)
        st_type1 = reg_type1.fit(
            predictions=jnp.full(79, 100.0, dtype=jnp.float32),
            observed_targets=jnp.concatenate(
                [100.0 - jnp.arange(1.0, 75.0, dtype=jnp.float32), jnp.zeros(5, dtype=jnp.float32)]
            ),
            censoring_times=jnp.concatenate(
                [jnp.full(74, 150.0, dtype=jnp.float32), jnp.full(5, 50.0, dtype=jnp.float32)]
            ),
        )
        iv_type1 = reg_type1.with_state(st_type1).predict(
            predictions=jnp.array([100.0], dtype=jnp.float32)
        )
        assert float(iv_type1.lower[0]) == 88.0

        # Reject +inf calibration weights eagerly and yield NaN when traced, while
        # test_weight=+inf returns +inf (Lei & Candès 2021, Algorithm 1, Step 4):
        for bad_cal_w in (
            jnp.array([jnp.inf, 1.0, jnp.inf], dtype=jnp.float32),
            jnp.array([jnp.inf, 3.0, 1.0], dtype=jnp.float32),
        ):
            with pytest.raises(ValueError, match=r"finite|\+inf"):
                ipcw_conformal_quantile(
                    scores=jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
                    calibration_weights=bad_cal_w,
                    test_weight=1.0,
                    alpha=0.4,
                )
            traced_bad = jax.jit(
                lambda cw: ipcw_conformal_quantile(
                    scores=jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
                    calibration_weights=cw,
                    test_weight=1.0,
                    alpha=0.4,
                )
            )(bad_cal_w)
            assert bool(jnp.isnan(traced_bad))

        q_test_inf = ipcw_conformal_quantile(
            scores=jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
            calibration_weights=jnp.ones(3, dtype=jnp.float32),
            test_weight=jnp.inf,
            alpha=0.4,
        )
        assert bool(jnp.isposinf(q_test_inf))

        # NaN propagation in scores, calibration_weights, and test_weight
        assert bool(
            jnp.isnan(
                ipcw_conformal_quantile(
                    scores=jnp.array([jnp.nan, 1.0]),
                    calibration_weights=jnp.ones(2),
                    test_weight=1.0,
                    alpha=0.2,
                )
            )
        )
        assert bool(
            jnp.isnan(
                ipcw_conformal_quantile(
                    scores=jnp.array([0.5, 1.0]),
                    calibration_weights=jnp.array([jnp.nan, 1.0]),
                    test_weight=1.0,
                    alpha=0.2,
                )
            )
        )
        assert bool(
            jnp.isnan(
                ipcw_conformal_quantile(
                    scores=jnp.array([0.5, 1.0]),
                    calibration_weights=jnp.ones(2),
                    test_weight=jnp.nan,
                    alpha=0.2,
                )
            )
        )

        # CensoredSplitConformalRegressor shape and probability-bound validation
        reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=7.5)
        preds_cal = jnp.linspace(5.0, 7.0, 12, dtype=jnp.float32)
        obs_cal = jnp.linspace(5.1, 7.1, 12, dtype=jnp.float32)
        c_cal = jnp.full(12, 8.0, dtype=jnp.float32)
        for bad_surv in (
            jnp.ones((1, 12), dtype=jnp.float32),
            jnp.full(12, -0.2, dtype=jnp.float32),
            jnp.full(12, 1.5, dtype=jnp.float32),
        ):
            with pytest.raises(ValueError, match="censoring_survival"):
                reg.fit(
                    predictions=preds_cal,
                    observed_targets=obs_cal,
                    censoring_times=c_cal,
                    censoring_survival=bad_surv,
                )
        fitted = reg.with_state(
            reg.fit(predictions=preds_cal, observed_targets=obs_cal, censoring_times=c_cal)
        )
        with pytest.raises(ValueError, match="1-D"):
            fitted.predict(predictions=jnp.zeros((2, 1), dtype=jnp.float32))


class TestRightCensoredMonteCarloCoverage:
    """500-draw Monte Carlo latent-target coverage studies on Weibull and log-normal data."""

    def test_weibull_covariate_dependent_censoring_achieves_nominal_latent_coverage(self) -> None:
        """Candès, Lei & Ren (2023) Theorem 1: 500 draws under covariate-dependent censoring."""
        alpha = 0.1
        cutoff = 2.0
        n_cal = 180
        n_test = 200
        num_draws = 500

        draw_coverages: list[float] = []
        draw_mean_lowers: list[float] = []
        draw_atom_jumps: list[float] = []

        for draw in range(num_draws):
            rng = np.random.default_rng(10_000 + draw)
            x_cal = rng.uniform(-1.0, 1.0, size=n_cal)
            x_test = rng.uniform(-1.0, 1.0, size=n_test)

            # Latent Weibull outcome T | X ~ Weibull(shape=2.0, scale=1.8 + 0.6 * X)
            scale_cal = 1.8 + 0.6 * x_cal
            scale_test = 1.8 + 0.6 * x_test
            t_cal = scale_cal * rng.weibull(2.0, size=n_cal)
            t_test = scale_test * rng.weibull(2.0, size=n_test)

            # Covariate-dependent exponential censoring C | X ~ Exp(rate = 0.20 + 0.15*(X + 1))
            rate_cal = 0.20 + 0.15 * (x_cal + 1.0)
            rate_test = 0.20 + 0.15 * (x_test + 1.0)
            c_cal = rng.exponential(scale=1.0 / rate_cal, size=n_cal)
            g_cal = np.exp(-rate_cal * cutoff)
            g_test = np.exp(-rate_test * cutoff)

            t_obs_cal = np.minimum(t_cal, c_cal)
            # Imperfect base predictor (deliberately misspecified scale)
            pred_cal = 1.5 + 0.4 * x_cal
            pred_test = 1.5 + 0.4 * x_test

            reg = CensoredSplitConformalRegressor(
                alpha=alpha, cutoff=cutoff, score_type="signed_residual"
            )
            state = reg.fit(
                predictions=jnp.asarray(pred_cal, dtype=jnp.float32),
                observed_targets=jnp.asarray(t_obs_cal, dtype=jnp.float32),
                censoring_times=jnp.asarray(c_cal, dtype=jnp.float32),
                censoring_survival=jnp.asarray(g_cal, dtype=jnp.float32),
            )
            interval = reg.with_state(state).predict(
                predictions=jnp.asarray(pred_test, dtype=jnp.float32),
                censoring_survival=jnp.asarray(g_test, dtype=jnp.float32),
            )
            lower_np = np.asarray(interval.lower)
            assert bool(np.all(np.isfinite(lower_np)))
            draw_coverages.append(float(np.mean(t_test >= lower_np)))
            draw_mean_lowers.append(float(np.mean(lower_np)))
            w_cal_np = np.asarray(state.calibration_weights, dtype=np.float64)
            w_test_np = 1.0 / g_test
            draw_atom_jumps.append(
                float(
                    np.mean(
                        np.maximum(np.max(w_cal_np), w_test_np) / (np.sum(w_cal_np) + w_test_np)
                    )
                )
            )

        cov_arr = np.asarray(draw_coverages)
        empirical_coverage = float(np.mean(cov_arr))
        # Across num_draws independent replications, the draw-level empirical coverages
        # c_r = mean_{j=1..n_test}(1{T_{r,j} >= L_{r,j}}) are i.i.d.; unbiased SE of their
        # pooled mean is std(c_r, ddof=1) / sqrt(num_draws), tested with exact Student-t
        # quantile at one-sided false-failure probability Phi(-3.5) = 2.33e-4.
        pooled_se = float(np.std(cov_arr, ddof=1)) / math.sqrt(num_draws)
        t_crit = float(stats.t.ppf(stats.norm.cdf(3.5), df=num_draws - 1))
        assert empirical_coverage >= (1.0 - alpha) - t_crit * pooled_se, empirical_coverage
        # Tibshirani et al. (2019, Theorem 1) / Lei et al. (2018, Theorem 2.2) upper step-CDF
        # bound: E[cov] <= (1 - alpha) + E[max_j p_j] (since pred - q < cutoff = 2.0):
        mean_atom_jump = float(np.mean(draw_atom_jumps))
        assert empirical_coverage <= (1.0 - alpha) + mean_atom_jump + t_crit * pooled_se
        # Analytical Weibull quantile ceiling q_ceil = max_{x in [-1,1]}(f(x) - lambda(x)*sqrt(-ln(1-alpha)))
        # = 1.9 - 2.4 * sqrt(-ln(1 - alpha)) gives E[f(X) - q*] >= 1.5 - q_ceil:
        q_weibull_ceil = 1.9 - 2.4 * math.sqrt(-math.log(1.0 - alpha))
        lower_floor = 1.5 - q_weibull_ceil
        se_lower = float(np.std(draw_mean_lowers, ddof=1)) / math.sqrt(num_draws)
        assert float(np.mean(draw_mean_lowers)) >= lower_floor - t_crit * se_lower

    @staticmethod
    def _draw_ipcw_jump(state: object, w_test: np.ndarray | float) -> float:
        """Mean normalized maximum weight atom ``max_j p_j`` for one replication."""
        w_cal = np.asarray(state.calibration_weights, dtype=np.float64)  # type: ignore[attr-defined]
        return float(np.mean(np.maximum(np.max(w_cal), w_test) / (np.sum(w_cal) + w_test)))

    @staticmethod
    def _assert_coverage_band(
        covs: list[float],
        trunc_covs: list[float],
        jumps: list[float],
        alpha: float,
        t_crit: float,
    ) -> None:
        """Verify lower coverage on ``T`` and Tibshirani step-CDF upper bound on ``min(T, c_0)``."""
        c_arr = np.asarray(covs)
        se_c = float(np.std(c_arr, ddof=1)) / math.sqrt(c_arr.size)
        assert float(np.mean(c_arr)) >= (1.0 - alpha) - t_crit * se_c
        t_arr = np.asarray(trunc_covs)
        se_t = float(np.std(t_arr, ddof=1)) / math.sqrt(t_arr.size)
        assert float(np.mean(t_arr)) <= (1.0 - alpha) + float(np.mean(jumps)) + t_crit * se_t

    def test_lognormal_general_right_censoring_km_coverage(self) -> None:
        """Farina et al. (2025): 500 Regime II draws with unobserved C_i on events via KM IPCW."""
        alpha, cutoff, n_cal, n_test, num_draws = 0.1, 7.5, 200, 200, 500
        reg_km = CensoredSplitConformalRegressor(alpha=alpha, cutoff=cutoff)
        km_covs, km_trunc_covs, km_jumps = [], [], []

        for draw in range(num_draws):
            rng = np.random.default_rng(50_000 + draw)
            x_cal = rng.uniform(0.0, 1.0, size=n_cal)
            x_test = rng.uniform(0.0, 1.0, size=n_test)
            mu_cal = 6.5 + 1.0 * x_cal
            mu_test = 6.5 + 1.0 * x_test
            t_cal = mu_cal + 0.5 * rng.standard_normal(size=n_cal)
            t_test = mu_test + 0.5 * rng.standard_normal(size=n_test)
            c_cal = rng.uniform(6.2, 9.2, size=n_cal)
            t_obs = np.minimum(t_cal, c_cal)
            events = (t_cal <= c_cal).astype(np.bool_)

            state_km = reg_km.fit(
                predictions=jnp.asarray(mu_cal + 0.3, dtype=jnp.float32),
                observed_targets=jnp.asarray(t_obs, dtype=jnp.float32),
                event_indicators=jnp.asarray(events),
            )
            iv_km = reg_km.with_state(state_km).predict(
                predictions=jnp.asarray(mu_test + 0.3, dtype=jnp.float32)
            )
            lower_km = np.asarray(iv_km.lower)
            assert bool(np.all(np.isfinite(lower_km)))
            km_covs.append(float(np.mean(t_test >= lower_km)))
            km_trunc_covs.append(float(np.mean(np.minimum(t_test, cutoff) >= lower_km)))
            km_jumps.append(self._draw_ipcw_jump(state_km, 1.0 / state_km.default_test_survival))

        t_crit = float(stats.t.ppf(stats.norm.cdf(3.5), df=num_draws - 1))
        self._assert_coverage_band(km_covs, km_trunc_covs, km_jumps, alpha, t_crit)

    def test_lognormal_doubly_robust_arm1_misspecified_censoring(self) -> None:
        """Sesia & Svetnik (2025) Arm 1: consistent q_alpha + q_hat < 0 activates DR clamp."""
        alpha, cutoff, n_cal, n_test, num_draws = 0.1, 7.5, 200, 200, 500
        z_alpha = float(stats.norm.ppf(alpha))
        reg_dr = CensoredSplitConformalRegressor(
            alpha=alpha, cutoff=cutoff, score_type="cqr_lower", doubly_robust=True
        )
        reg_ndr = CensoredSplitConformalRegressor(
            alpha=alpha, cutoff=cutoff, score_type="cqr_lower", doubly_robust=False
        )
        dr_good_q_bad_g_covs, ndr_good_q_bad_g_covs = [], []
        vmap_ipcw_q = jax.jit(
            jax.vmap(
                lambda scores, weights, wt: ipcw_conformal_quantile(
                    scores=scores,
                    calibration_weights=weights,
                    test_weight=wt,
                    alpha=alpha,
                ),
                in_axes=(None, None, 0),
            )
        )

        for draw in range(num_draws):
            rng = np.random.default_rng(50_000 + draw)
            x_cal = rng.uniform(0.0, 1.0, size=n_cal)
            x_test = rng.uniform(0.0, 1.0, size=n_test)
            mu_cal = 6.5 + 1.0 * x_cal
            mu_test = 6.5 + 1.0 * x_test
            t_cal = mu_cal + 0.5 * rng.standard_normal(size=n_cal)
            t_test = mu_test + 0.5 * rng.standard_normal(size=n_test)
            c_cal = rng.uniform(6.2, 9.2, size=n_cal)
            t_obs = np.minimum(t_cal, c_cal)
            events = (t_cal <= c_cal).astype(np.bool_)

            q_cal_32 = jnp.asarray(mu_cal + 0.5 * z_alpha, dtype=jnp.float32)
            q_test_32 = jnp.asarray(mu_test + 0.5 * z_alpha, dtype=jnp.float32)
            bad_g_cal = jnp.asarray(
                np.exp(-2.5 * np.maximum(np.minimum(t_obs, cutoff) - 6.2, 0.0)),
                dtype=jnp.float32,
            )
            bad_g_test = jnp.full(n_test, math.exp(-2.5 * (cutoff - 6.2)), dtype=jnp.float32)
            state_dr1 = reg_dr.fit(
                predictions=q_cal_32,
                observed_targets=jnp.asarray(t_obs, dtype=jnp.float32),
                event_indicators=jnp.asarray(events),
                censoring_survival=bad_g_cal,
            )
            q_hat_dr1 = np.asarray(
                vmap_ipcw_q(
                    state_dr1.calibration_scores, state_dr1.calibration_weights, 1.0 / bad_g_test
                )
            )
            assert bool(np.all(q_hat_dr1 < 0.0))
            iv_dr1 = reg_dr.with_state(state_dr1).predict(
                predictions=q_test_32,
                censoring_survival=bad_g_test,
            )
            lower_dr1 = np.asarray(iv_dr1.lower)
            assert np.array_equal(lower_dr1, np.minimum(np.asarray(q_test_32), np.float32(cutoff)))
            state_ndr1 = reg_ndr.fit(
                predictions=q_cal_32,
                observed_targets=jnp.asarray(t_obs, dtype=jnp.float32),
                event_indicators=jnp.asarray(events),
                censoring_survival=bad_g_cal,
            )
            iv_ndr1 = reg_ndr.with_state(state_ndr1).predict(
                predictions=q_test_32,
                censoring_survival=bad_g_test,
            )
            dr_good_q_bad_g_covs.append(float(np.mean(t_test >= lower_dr1)))
            ndr_good_q_bad_g_covs.append(float(np.mean(t_test >= np.asarray(iv_ndr1.lower))))

        t_crit = float(stats.t.ppf(stats.norm.cdf(3.5), df=num_draws - 1))
        ndr1_arr = np.asarray(ndr_good_q_bad_g_covs)
        se_ndr1 = float(np.std(ndr1_arr, ddof=1)) / math.sqrt(num_draws)
        assert float(np.mean(ndr1_arr)) < (1.0 - alpha) - t_crit * se_ndr1
        dr1_arr = np.asarray(dr_good_q_bad_g_covs)
        se_dr1 = float(np.std(dr1_arr, ddof=1)) / math.sqrt(num_draws)
        assert abs(float(np.mean(dr1_arr)) - (1.0 - alpha)) <= t_crit * se_dr1

    def test_lognormal_doubly_robust_arm2_misspecified_quantile(self) -> None:
        """Sesia & Svetnik (2025) Arm 2: upward-biased q_alpha + 0.6 repaired by true G(min(T_obs, c_0))."""
        alpha, cutoff, n_cal, n_test, num_draws = 0.1, 7.5, 200, 200, 500
        z_alpha = float(stats.norm.ppf(alpha))
        true_g_const = (9.2 - cutoff) / (9.2 - 6.2)
        reg_dr = CensoredSplitConformalRegressor(
            alpha=alpha, cutoff=cutoff, score_type="cqr_lower", doubly_robust=True
        )
        dr_bad_q_good_g_covs, dr_bad_q_good_g_trunc_covs, dr2_jumps = [], [], []
        uncalibrated_bad_q_covs = []

        for draw in range(num_draws):
            rng = np.random.default_rng(50_000 + draw)
            x_cal = rng.uniform(0.0, 1.0, size=n_cal)
            x_test = rng.uniform(0.0, 1.0, size=n_test)
            mu_cal = 6.5 + 1.0 * x_cal
            mu_test = 6.5 + 1.0 * x_test
            t_cal = mu_cal + 0.5 * rng.standard_normal(size=n_cal)
            t_test = mu_test + 0.5 * rng.standard_normal(size=n_test)
            c_cal = rng.uniform(6.2, 9.2, size=n_cal)
            t_obs = np.minimum(t_cal, c_cal)
            events = (t_cal <= c_cal).astype(np.bool_)

            q_alpha_cal = mu_cal + 0.5 * z_alpha
            q_alpha_test = mu_test + 0.5 * z_alpha
            uncalibrated_bad_q_covs.append(float(np.mean(t_test >= (q_alpha_test + 0.6))))
            true_g_cal = (9.2 - np.clip(np.minimum(t_obs, cutoff), 6.2, 9.2)) / (9.2 - 6.2)
            state_dr2 = reg_dr.fit(
                predictions=jnp.asarray(q_alpha_cal + 0.6, dtype=jnp.float32),
                observed_targets=jnp.asarray(t_obs, dtype=jnp.float32),
                event_indicators=jnp.asarray(events),
                censoring_survival=jnp.asarray(true_g_cal, dtype=jnp.float32),
            )
            iv_dr2 = reg_dr.with_state(state_dr2).predict(
                predictions=jnp.asarray(q_alpha_test + 0.6, dtype=jnp.float32),
                censoring_survival=jnp.full(n_test, true_g_const, dtype=jnp.float32),
            )
            lower_dr2 = np.asarray(iv_dr2.lower)
            dr_bad_q_good_g_covs.append(float(np.mean(t_test >= lower_dr2)))
            dr_bad_q_good_g_trunc_covs.append(
                float(np.mean(np.minimum(t_test, cutoff) >= lower_dr2))
            )
            dr2_jumps.append(self._draw_ipcw_jump(state_dr2, 1.0 / true_g_const))

        t_crit = float(stats.t.ppf(stats.norm.cdf(3.5), df=num_draws - 1))
        p_bad = float(stats.norm.sf(z_alpha + 1.2))
        se_bad = math.sqrt(p_bad * (1.0 - p_bad) / (num_draws * n_test))
        assert abs(float(np.mean(uncalibrated_bad_q_covs)) - p_bad) <= 3.5 * se_bad
        self._assert_coverage_band(
            dr_bad_q_good_g_covs, dr_bad_q_good_g_trunc_covs, dr2_jumps, alpha, t_crit
        )

    def test_tied_event_and_censoring_times_km_survival_and_coverage(self) -> None:
        """Reverse-KM retains the full risk set ``observed_times >= u_k`` at ties
        (matching ``survival::survfit(Surv(time, 1 - status))``) and returns exact ``0.0``."""

        def _km_cens(obs: np.ndarray, cens_ev: np.ndarray, eval_q: np.ndarray) -> np.ndarray:
            with jax.enable_x64(True):
                return np.asarray(
                    reverse_kaplan_meier(
                        jnp.asarray(obs, dtype=jnp.float64),
                        jnp.asarray(~cens_ev),
                        eval_times=jnp.asarray(eval_q, dtype=jnp.float64),
                        left_continuous=True,
                    )
                )

        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            with localcontext() as ctx:
                ctx.prec = 60
                ref_two_thirds = float(Decimal(2) / Decimal(3))
                ref_five_sixths = float(Decimal(5) / Decimal(6))
                ref_five_eighteenths = float(Decimal(5) / Decimal(18))

            # Single-tie fixture: 3 observations at t=2.0 (1 censored, 2 uncensored events).
            # With the fixture's tie structure fixed, G is a product of factors (1 - d_j / n_j)
            # built from integer counts, which the rule holds fixed as discrete inputs, so
            # kappa = max(1, 0) = 1 (Gohberg & Koltracht 1993, Eq. 2.7; Beltrán, Noferini &
            # Vannieuwenhoven 2024, Theorem 5.11). A kappa over the continuous times is not
            # defined here: the evaluation points include censoring times, where G jumps (a
            # relative 1e-12 move of the censored time 2.0 changes G(2.0) from 1 to 5/6, while
            # jax.jacrev reports zeros).
            obs_tie = np.array([2.0, 2.0, 2.0])
            cens_tie = np.array([True, False, False])
            g_tie = _km_cens(obs_tie, cens_tie, np.array([2.0, 2.5]))
            assert float(g_tie[0]) == 1.0
            cond_tie = 1.0
            tie_ratio = abs(float(g_tie[1]) - ref_two_thirds) / (cond_tie * ref_two_thirds * u_64)
            assert tie_ratio < _LAPACK_C

            # Multi-tie closed-form parity with survival::survfit(Surv(time, 1 - status)):
            # u_1 = 2.0: at_risk = 6, drops = 1 -> factor 5/6
            # u_2 = 4.0: at_risk = 3, drops = 2 -> factor 1/3 -> cumulative 5/18
            obs_multi = np.array([1.0, 2.0, 2.0, 2.0, 4.0, 4.0, 5.0])
            cens_multi = np.array([False, True, False, False, True, True, False])
            eval_t = np.array([0.5, 2.0, 3.0, 4.0, 4.5, 6.0])
            g_multi = _km_cens(obs_multi, cens_multi, eval_t)
            expected_multi = np.array(
                [
                    1.0,
                    1.0,
                    ref_five_sixths,
                    ref_five_sixths,
                    ref_five_eighteenths,
                    ref_five_eighteenths,
                ],
                dtype=np.float64,
            )
            # With the fixture's tie structure fixed, G is a product of factors (1 - d_j / n_j)
            # built from integer counts, which the rule holds fixed as discrete inputs, so
            # kappa = max(1, 0) = 1 (Gohberg & Koltracht 1993, Eq. 2.7; Beltrán, Noferini &
            # Vannieuwenhoven 2024, Theorem 5.11). A kappa over the continuous times is not
            # defined here: the evaluation points include censoring times, where G jumps (a
            # relative 1e-12 move of the censored time 2.0 changes G(2.0) from 1 to 5/6, while
            # jax.jacrev reports zeros).
            cond_multi = 1.0
            multi_ratio = float(np.linalg.norm(g_multi - expected_multi, 1)) / (
                cond_multi * float(np.linalg.norm(expected_multi, 1)) * u_64
            )
            assert multi_ratio < _LAPACK_C

            # Terminal censoring of all remaining at-risk observations yields exact 0.0 (not tiny).
            obs_zero = np.array([1.0, 3.0, 3.0])
            cens_zero = np.array([False, True, True])
            g_zero = _km_cens(obs_zero, cens_zero, np.array([3.0, 3.5]))
            assert float(g_zero[0]) == 1.0
            assert float(g_zero[1]) == 0.0

        # Discrete censoring C in {5.0 (p=0.8), 10.0 (p=0.2)} under tie convention 1{T < C}
        # where censorings precede tied failures: true P(C >= 6.0) = 0.20.
        rng_km = np.random.default_rng(2026)
        n_km = 4000
        t_km = rng_km.choice([5.0, 7.0], size=n_km, p=[0.75, 0.25])
        c_km = rng_km.choice([5.0, 10.0], size=n_km, p=[0.80, 0.20])
        obs_km = np.minimum(t_km, c_km)
        cens_ev = c_km <= t_km
        est_g = float(_km_cens(obs_km, cens_ev, np.array([6.0]))[0])
        # Since min(T, C) >= 5.0 for all n_km=4000 draws and C == 5.0 with p = 0.80,
        # est_g = 1 - #{C == 5} / n_km is Binomial(n_km, 0.20) / n_km with SE = sqrt(0.16 / n_km);
        # 3.5 * SE has two-sided normal false-failure probability 2 * Phi(-3.5) = 4.65e-4.
        se_km = math.sqrt(0.20 * 0.80 / n_km)
        assert abs(est_g - 0.20) <= 3.5 * se_km

        with pytest.raises(TypeError, match="static_argnames"):
            jax.jit(
                lambda a: CensoredSplitConformalRegressor(alpha=a, cutoff=7.0).fit(  # type: ignore[arg-type]
                    predictions=jnp.ones(12, dtype=jnp.float32),
                    observed_targets=jnp.ones(12, dtype=jnp.float32),
                    event_indicators=jnp.ones(12, dtype=jnp.bool_),
                )
            )(jnp.float32(0.1))

    def test_exponential_general_right_censoring_km_coverage(self) -> None:
        """250-draw exponential censoring coverage under reverse-KM IPCW."""
        alpha = 0.1
        cutoff = 7.0
        n_cal = 240
        n_test = 200
        num_draws = 250
        draw_covs: list[float] = []
        draw_capped_covs: list[float] = []
        draw_jumps: list[float] = []

        for draw in range(num_draws):
            rng = np.random.default_rng(90_000 + draw)
            t_cal = rng.exponential(scale=8.0, size=n_cal)
            c_cal = rng.exponential(scale=10.0, size=n_cal)
            t_test = rng.exponential(scale=8.0, size=n_test)

            obs_cal = np.minimum(t_cal, c_cal)
            events_cal = t_cal <= c_cal
            reg = CensoredSplitConformalRegressor(alpha=alpha, cutoff=cutoff)
            state = reg.fit(
                predictions=jnp.full(n_cal, 5.0, dtype=jnp.float32),
                observed_targets=jnp.asarray(obs_cal, dtype=jnp.float32),
                event_indicators=jnp.asarray(events_cal),
            )
            iv = reg.with_state(state).predict(predictions=jnp.full(n_test, 5.0, dtype=jnp.float32))
            lower_np = np.asarray(iv.lower)
            assert bool(np.all(np.isfinite(lower_np)))
            draw_covs.append(float(np.mean(t_test >= lower_np)))
            draw_capped_covs.append(float(np.mean(np.minimum(t_test, cutoff) >= lower_np)))
            w_cal_np = np.asarray(state.calibration_weights, dtype=np.float64)
            wt = 1.0 / state.default_test_survival
            draw_jumps.append(
                float(max(float(np.max(w_cal_np)), wt) / (float(np.sum(w_cal_np)) + wt))
            )

        cov_arr = np.asarray(draw_covs)
        mean_cov = float(np.mean(cov_arr))
        se = float(np.std(cov_arr, ddof=1)) / math.sqrt(num_draws)
        t_crit = float(stats.t.ppf(stats.norm.cdf(3.5), df=num_draws - 1))
        assert mean_cov >= (1.0 - alpha) - t_crit * se
        capped_arr = np.asarray(draw_capped_covs)
        mean_capped = float(np.mean(capped_arr))
        se_capped = float(np.std(capped_arr, ddof=1)) / math.sqrt(num_draws)
        assert mean_capped <= (1.0 - alpha) + float(np.mean(draw_jumps)) + t_crit * se_capped
