"""Tests for conformal FDR selection, JOMI post-selection bounds, left-censored conformal, and FCS."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing import TraceCounter

from opifex.uncertainty.conformal import (
    boltzmann_log_density_ratios,
    CensoredSplitConformalRegressor,
    conformal_fdr_selection,
    ConformalSelectionResult,
    feedback_covariate_shift_intervals,
    jomi_fdr_deferred_lower_bound,
    jomi_post_selection_lower_bound,
)


def _naive_loo_jomi_deferred_lcb(
    *,
    cal_scores: np.ndarray,
    cal_preds: np.ndarray,
    cal_outcomes: np.ndarray,
    test_scores: np.ndarray,
    test_preds: np.ndarray,
    outcome_threshold: float,
    fdr_level: float,
    alpha: float,
) -> np.ndarray:
    """Brute-force leave-one-out swap oracle for Theorem 2 of Jin & Ren (JRSS-B 2025)."""
    n_cal = len(cal_scores)
    m_test = len(test_scores)
    out = np.empty(m_test, dtype=np.float64)

    for j in range(m_test):
        ref_h1 = np.zeros(n_cal, dtype=bool)
        ref_h0 = np.zeros(n_cal, dtype=bool)
        for i in range(n_cal):
            # Swapped world: swap calibration unit i with test unit j under H1 (Y_j > c) and H0 (Y_j <= c).
            swapped_cal_s = cal_scores.copy()
            swapped_cal_s[i] = test_scores[j]
            swapped_test_s = test_scores.copy()
            swapped_test_s[j] = cal_scores[i]

            for is_h0, ref_arr in ((False, ref_h1), (True, ref_h0)):
                swapped_null = cal_outcomes <= outcome_threshold
                swapped_null[i] = is_h0
                res = conformal_fdr_selection(
                    jnp.asarray(swapped_cal_s),
                    jnp.asarray(swapped_test_s),
                    q=fdr_level,
                    cal_null_mask=jnp.asarray(swapped_null),
                    null_proportion_regime="joint_iid",
                )
                # Calibration unit i sits at slot j of the swapped test array.
                ref_arr[i] = not bool(res.selected_mask[j])

        l_1 = float(
            jomi_post_selection_lower_bound(
                cal_predictions=jnp.asarray(cal_preds),
                cal_targets=jnp.asarray(cal_outcomes),
                cal_selected_mask=jnp.asarray(ref_h1),
                test_predictions=jnp.asarray([test_preds[j]]),
                alpha=alpha,
            )[0]
        )
        l_0 = float(
            jomi_post_selection_lower_bound(
                cal_predictions=jnp.asarray(cal_preds),
                cal_targets=jnp.asarray(cal_outcomes),
                cal_selected_mask=jnp.asarray(ref_h0),
                test_predictions=jnp.asarray([test_preds[j]]),
                alpha=alpha,
            )[0]
        )
        out[j] = l_0 if l_0 <= outcome_threshold else max(outcome_threshold, l_1)
    return out


class TestConformalFDRSelection:
    """Contracts for exact rational conformal FDR selection."""

    def test_marginal_null_and_joint_iid_regimes_and_decimal_boundary(self) -> None:
        cal_scores = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        test_scores = jnp.array([10.0, 5.5, 0.5])
        # p_0 = 1 / 10 = 0.1; with m = 3, BH rank-1 threshold is q / 3, so q = 0.35 rejects p_0.
        res = conformal_fdr_selection(cal_scores, test_scores, q=0.35)
        assert isinstance(res, ConformalSelectionResult)
        assert res.selected_mask.shape == (3,)
        assert bool(res.selected_mask[0]) is True
        assert bool(res.selected_mask[2]) is False
        assert float(res.p_values[0]) == pytest.approx(0.1, abs=1e-7)

        # Float32 vs Python float decimal-fraction parity at exact boundary q=0.3.
        res_f32 = conformal_fdr_selection(cal_scores, test_scores, q=np.float32(0.3))
        res_py = conformal_fdr_selection(cal_scores, test_scores, q=0.3)
        assert jnp.array_equal(res_f32.selected_mask, res_py.selected_mask)

        # Outcome-threshold mode matches explicit cal_null_mask mode identically.
        cal_outcomes = jnp.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.2, 1.4, 1.6, 1.8])
        res_out = conformal_fdr_selection(
            cal_scores,
            test_scores,
            q=0.25,
            cal_outcomes=cal_outcomes,
            outcome_threshold=1.0,
            null_proportion_regime="joint_iid",
        )
        res_mask = conformal_fdr_selection(
            cal_scores,
            test_scores,
            q=0.25,
            cal_null_mask=(cal_outcomes <= 1.0),
            null_proportion_regime="joint_iid",
        )
        assert jnp.array_equal(res_out.selected_mask, res_mask.selected_mask)
        assert jnp.allclose(res_out.p_values, res_mask.p_values)
        assert jnp.allclose(res_out.q_values, res_mask.q_values)

    def test_fail_closed_nan_zero_null_and_empty_inputs(self) -> None:
        cal = jnp.array([1.0, 2.0, 3.0, 4.0])
        test = jnp.array([5.0, 6.0])

        # Zero calibration nulls under marginal_null -> all False + NaN p/q.
        res_zero = conformal_fdr_selection(cal, test, q=0.2, cal_null_mask=jnp.zeros(4, dtype=bool))
        assert not bool(jnp.any(res_zero.selected_mask))
        assert bool(jnp.all(jnp.isnan(res_zero.p_values)))

        # NaN in test or cal -> fail closed.
        res_nan = conformal_fdr_selection(cal, jnp.array([5.0, jnp.nan]), q=0.2)
        assert not bool(jnp.any(res_nan.selected_mask))
        assert bool(jnp.all(jnp.isnan(res_nan.p_values)))

        # Empty test input.
        res_empty = conformal_fdr_selection(cal, jnp.zeros((0,)), q=0.2)
        assert res_empty.selected_mask.shape == (0,)

    def test_jit_and_vmap_single_compile(self) -> None:
        counter = TraceCounter()

        @jax.jit
        def _run(c_s: jax.Array, t_s: jax.Array) -> ConformalSelectionResult:
            return counter.wrap(lambda a, b: conformal_fdr_selection(a, b, q=0.2))(c_s, t_s)

        cal = jnp.linspace(0.0, 1.0, 20)
        t1 = jnp.array([1.5, 0.5, 0.1])
        t2 = jnp.array([2.0, 0.8, 0.2])
        r1 = _run(cal, t1)
        r2 = _run(cal, t2)
        assert counter.count == 1
        assert jnp.array_equal(
            r1.selected_mask, conformal_fdr_selection(cal, t1, q=0.2).selected_mask
        )
        assert jnp.array_equal(
            r2.selected_mask, conformal_fdr_selection(cal, t2, q=0.2).selected_mask
        )

        batched = jax.vmap(lambda t: conformal_fdr_selection(cal, t, q=0.2).selected_mask)(
            jnp.stack([t1, t2])
        )
        assert batched.shape == (2, 3)

    def test_invalid_arguments_raise(self) -> None:
        cal = jnp.array([1.0, 2.0])
        test = jnp.array([3.0])
        with pytest.raises(ValueError, match="q must be in"):
            conformal_fdr_selection(cal, test, q=1.0)
        with pytest.raises(ValueError, match="Pass either"):
            conformal_fdr_selection(
                cal,
                test,
                q=0.2,
                cal_null_mask=jnp.ones(2, dtype=bool),
                cal_outcomes=cal,
                outcome_threshold=0.0,
            )
        with pytest.raises(ValueError, match="provided together"):
            conformal_fdr_selection(cal, test, q=0.2, cal_outcomes=cal)


class TestJOMIPostSelectionBounds:
    """Tests for static and 4-world counterfactual JOMI lower bounds."""

    def test_jomi_four_world_matches_leave_one_out_swap_oracle_bit_for_bit(self) -> None:
        with jax.enable_x64(True):
            rng = np.random.default_rng(42)
            n_cal, m_test = 24, 8
            cal_outcomes = rng.normal(0.5, 1.2, size=n_cal)
            cal_preds = cal_outcomes + rng.normal(0.0, 0.4, size=n_cal)
            cal_scores = cal_preds + rng.normal(0.0, 0.1, size=n_cal)
            test_preds = rng.normal(0.4, 1.0, size=m_test)
            test_scores = test_preds + rng.normal(0.0, 0.1, size=m_test)

            oracle = _naive_loo_jomi_deferred_lcb(
                cal_scores=cal_scores,
                cal_preds=cal_preds,
                cal_outcomes=cal_outcomes,
                test_scores=test_scores,
                test_preds=test_preds,
                outcome_threshold=0.5,
                fdr_level=0.2,
                alpha=0.2,
            )
            fast = np.asarray(
                jomi_fdr_deferred_lower_bound(
                    cal_scores=jnp.asarray(cal_scores),
                    cal_predictions=jnp.asarray(cal_preds),
                    cal_outcomes=jnp.asarray(cal_outcomes),
                    test_scores=jnp.asarray(test_scores),
                    test_predictions=jnp.asarray(test_preds),
                    outcome_threshold=0.5,
                    fdr_level=0.2,
                    alpha=0.2,
                )
            )
            np.testing.assert_array_equal(fast, oracle)

    def test_jomi_static_ignores_unselected_nans_and_jits(self) -> None:
        cal_p = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, jnp.nan])
        cal_y = jnp.array([0.8, 1.7, 2.9, 3.6, 4.5, jnp.nan])
        mask = jnp.array([True, True, True, True, True, False])
        test_p = jnp.array([2.5, 3.5])

        lcb = jax.jit(
            lambda tp: jomi_post_selection_lower_bound(
                cal_predictions=cal_p,
                cal_targets=cal_y,
                cal_selected_mask=mask,
                test_predictions=tp,
                alpha=0.2,
            )
        )(test_p)
        assert bool(jnp.all(jnp.isfinite(lcb)))
        assert bool(jnp.all(lcb < test_p))


class TestLeftCensoredAndOneSidedFCS:
    """Tests for left-censored conformal upper bounds and one-sided FCS intervals."""

    def test_left_censored_conformal_exact_sign_negation_symmetry_and_coverage(self) -> None:
        with jax.enable_x64(True):
            rng = np.random.default_rng(7)
            n_cal, n_test = 400, 1000
            true_cal = rng.normal(6.0, 1.0, size=n_cal)
            lloq_cal = rng.normal(4.8, 0.5, size=n_cal)
            obs_cal = np.maximum(true_cal, lloq_cal)
            exact_cal = true_cal >= lloq_cal
            pred_cal = true_cal + rng.normal(0.0, 0.4, size=n_cal)

            true_test = rng.normal(6.0, 1.0, size=n_test)
            pred_test = true_test + rng.normal(0.0, 0.4, size=n_test)

            # Exact symmetry: left-censored regressor on (preds, obs, lloq, cutoff=5.5) equals
            # negated right-censored regressor on (-preds, -obs, -lloq, cutoff=-5.5).
            left_reg = CensoredSplitConformalRegressor(alpha=0.1, cutoff=5.5, censoring_side="left")
            left_state = left_reg.fit(
                predictions=jnp.asarray(pred_cal),
                observed_targets=jnp.asarray(obs_cal),
                censoring_times=jnp.asarray(lloq_cal),
            )
            left_iv = left_reg.with_state(left_state).predict(predictions=jnp.asarray(pred_test))

            right_reg = CensoredSplitConformalRegressor(
                alpha=0.1, cutoff=-5.5, censoring_side="right"
            )
            right_state = right_reg.fit(
                predictions=jnp.asarray(-pred_cal),
                observed_targets=jnp.asarray(-obs_cal),
                censoring_times=jnp.asarray(-lloq_cal),
            )
            right_iv = right_reg.with_state(right_state).predict(
                predictions=jnp.asarray(-pred_test)
            )

            assert bool(jnp.all(jnp.isneginf(left_iv.lower)))
            np.testing.assert_allclose(
                np.asarray(left_iv.upper), np.asarray(-right_iv.lower), rtol=0, atol=1e-13
            )
            assert bool(jnp.all(left_iv.upper >= 5.5 - 1e-12))

            # Coverage P(T <= upper) >= 1 - alpha = 0.90 (Monte Carlo SE ~ 0.0095).
            coverage = float(np.mean(true_test <= np.asarray(left_iv.upper)))
            assert coverage >= 0.87

            # Regime II (event_indicators only) also yields valid upper bounds.
            left_km = left_reg.fit(
                predictions=jnp.asarray(pred_cal),
                observed_targets=jnp.asarray(obs_cal),
                event_indicators=jnp.asarray(exact_cal),
            )
            km_iv = left_reg.with_state(left_km).predict(predictions=jnp.asarray(pred_test))
            assert float(np.mean(true_test <= np.asarray(km_iv.upper))) >= 0.86

    def test_boltzmann_ratios_and_one_sided_fcs(self) -> None:
        scores = jnp.array([0.2, 0.5, 1.0, 1.5, 2.0])
        ratios = boltzmann_log_density_ratios(scores, beta=2.0)
        assert jnp.allclose(ratios, 2.0 * scores)

        cal_signed = jnp.linspace(-0.5, 0.5, 20)
        cal_lr = boltzmann_log_density_ratios(jnp.linspace(0.0, 1.0, 20), beta=0.5)
        test_preds = jnp.array([1.0, 2.0, 3.0])
        test_lr = boltzmann_log_density_ratios(jnp.array([0.3, 0.6, 0.9]), beta=0.5)

        iv = feedback_covariate_shift_intervals(
            calibration_scores=cal_signed,
            predictions=test_preds,
            alpha=0.1,
            log_calibration_ratios=cal_lr,
            log_test_ratios=test_lr,
            one_sided_lower=True,
        )
        assert iv.method == "feedback_covariate_shift_one_sided_lower"
        assert bool(jnp.all(jnp.isposinf(iv.upper)))
        assert bool(jnp.all(jnp.isfinite(iv.lower)))
