"""Split-conformal and CQR regression contracts.

References:

* Lei et al. 2018, "Distribution-Free Predictive Inference for Regression",
  JASA — split conformal absolute-residual score and finite-sample
  ``(n + 1) / n * (1 - alpha)`` rank correction.
* Romano, Patterson, Candes 2019, "Conformalized Quantile Regression",
  arXiv:1905.03222 — CQR score ``max(lo - y, y - hi)``.

Tests pin:

* Empirical coverage of the calibrated interval lands near ``1 - alpha`` on
  exchangeable synthetic regression data.
* ``predict`` before ``fit`` raises ``RuntimeError``.
* CQR widens the input quantile bounds when miscoverage is detected.
* Per-group split conformal recovers per-group coverage.
* Fitted state is a Pattern-B frozen ``flax.struct.dataclass``.
* JAX/NNX transform compatibility for the scoring + predict kernels.
"""

from __future__ import annotations

import dataclasses as dc
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats


def _import_conformal():
    from opifex.uncertainty import conformal

    return conformal


def _import_regression_module():
    from opifex.uncertainty.conformal import regression

    return regression


def _split_dataset(
    n_calib: int = 512,
    n_test: int = 512,
    noise_std: float = 0.2,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    x_calib = rng.uniform(-1.0, 1.0, size=(n_calib,))
    y_calib = np.sin(np.pi * x_calib) + noise_std * rng.normal(size=(n_calib,))
    x_test = rng.uniform(-1.0, 1.0, size=(n_test,))
    y_test = np.sin(np.pi * x_test) + noise_std * rng.normal(size=(n_test,))
    return (
        jnp.asarray(x_calib),
        jnp.asarray(y_calib),
        jnp.asarray(x_test),
        jnp.asarray(y_test),
    )


# ---------------------------------------------------------------------------
# Score helpers
# ---------------------------------------------------------------------------


def test_absolute_residual_score_matches_definition() -> None:
    conformal = _import_conformal()
    predictions = jnp.array([0.0, 1.0, 2.0])
    targets = jnp.array([0.5, -0.5, 2.5])
    out = conformal.absolute_residual_score(predictions=predictions, targets=targets)
    assert bool(jnp.allclose(out, jnp.array([0.5, 1.5, 0.5])))


def test_cqr_score_matches_definition() -> None:
    """CQR score is ``max(lower - y, y - upper)`` per Romano et al. 2019."""
    conformal = _import_conformal()
    lower = jnp.array([0.0, 1.0, -1.0])
    upper = jnp.array([1.0, 2.0, 0.0])
    targets = jnp.array([0.5, 0.0, 1.0])
    # (0 - 0.5, 0.5 - 1) → max(-0.5, -0.5) = -0.5
    # (1 - 0, 0 - 2) → max(1, -2) = 1.0
    # (-1 - 1, 1 - 0) → max(-2, 1) = 1.0
    out = conformal.cqr_score(lower=lower, upper=upper, targets=targets)
    assert bool(jnp.allclose(out, jnp.array([-0.5, 1.0, 1.0])))


def test_conformal_quantile_applies_finite_sample_correction() -> None:
    """For n samples and target ``1 - alpha``, the exact order statistic is
    ``sorted(scores)[ceil((n + 1)(1 - alpha)) - 1]``."""
    import math

    from calibrax.statistics import decimal_fraction

    conformal = _import_conformal()
    scores = jnp.arange(1.0, 11.0)  # n=10, values 1..10
    out = float(conformal.conformal_quantile(scores=scores, alpha=0.1))
    # rank = ceil(11 * 0.9) = 10 → 10th order statistic → 10.0
    assert out == pytest.approx(10.0, abs=1e-6)

    # n=20, alpha=0.1 -> ceil(21 * 0.9) = 19 -> exact 19th element scores_20[18]
    scores_20 = jnp.linspace(0.1, 2.0, 20, dtype=jnp.float32)
    q_20 = conformal.conformal_quantile(scores=scores_20, alpha=0.1)
    assert float(q_20) == float(scores_20[18])

    for n in (9, 10, 12, 15, 19, 20, 25, 30):
        s_perm = jnp.asarray(np.random.default_rng(n).permutation(np.linspace(0.1, 3.0, n)))
        s_sorted = np.sort(np.asarray(s_perm))
        for alpha in (0.1, 0.15, 0.2, 0.3, 0.35):
            rk = math.ceil((n + 1) * (1 - decimal_fraction(alpha)))
            expected = float("inf") if rk > n else float(s_sorted[rk - 1])
            got = float(conformal.conformal_quantile(scores=s_perm, alpha=alpha))
            if math.isinf(expected):
                assert math.isinf(got) and got > 0.0
            else:
                assert got == expected, (n, alpha)

    # Exact caller decimal boundary at n=19, alpha=0.15 (ceil(20 * 0.85) == 17, NOT 18)
    scores_19 = jnp.arange(1.0, 20.0, dtype=jnp.float32)
    assert float(conformal.conformal_quantile(scores=scores_19, alpha=0.15)) == 17.0
    with pytest.raises(TypeError):
        conformal.conformal_quantile(scores=scores_19, alpha=jnp.bfloat16(0.1))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        conformal.minimum_calibration_size(alpha=jnp.bfloat16(0.1))  # type: ignore[arg-type]

    # NaN propagation in both finite-rank and +inf branches
    assert bool(
        jnp.isnan(
            conformal.conformal_quantile(
                scores=jnp.concatenate([jnp.array([jnp.nan]), jnp.ones(19)]), alpha=0.1
            )
        )
    )
    assert bool(
        jnp.isnan(conformal.conformal_quantile(scores=jnp.array([jnp.nan, 1.0]), alpha=0.1))
    )

    # Exact rational boundary for minimum_calibration_size(1/3) == 3 and bounds validation
    assert conformal.minimum_calibration_size(alpha=1.0 / 3.0) == 3
    for bad_alpha in (0.0, 1.0, -0.1, 1.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            conformal.minimum_calibration_size(alpha=bad_alpha)

    with jax.enable_x64(True):
        s32_20 = jnp.linspace(0.1, 2.0, 20, dtype=jnp.float32)
        s64_20 = jnp.linspace(0.1, 2.0, 20, dtype=jnp.float64)
        q32 = conformal.conformal_quantile(scores=s32_20, alpha=0.1)
        q64 = conformal.conformal_quantile(scores=s64_20, alpha=0.1)
        assert q32.dtype == jnp.float32
        assert q64.dtype == jnp.float64
        assert float(q32) == float(s32_20[18])
        assert float(q64) == float(s64_20[18])


# ---------------------------------------------------------------------------
# Split conformal
# ---------------------------------------------------------------------------


def test_split_conformal_state_is_frozen() -> None:
    regression = _import_regression_module()
    state = regression.SplitConformalState(quantile=jnp.asarray(0.5), alpha=0.1)
    assert float(state.quantile) == pytest.approx(0.5)
    assert state.alpha == 0.1
    # struct.dataclass frozen → cannot mutate fields
    with pytest.raises(dc.FrozenInstanceError):
        state.quantile = jnp.asarray(0.6)  # type: ignore[misc]


def test_split_conformal_fit_then_predict_lands_near_target_coverage() -> None:
    regression = _import_regression_module()
    _, y_calib, _, y_test = _split_dataset(seed=1)
    # Deterministic "model": predict zero everywhere. Residuals = |y|.
    cal_preds = jnp.zeros_like(y_calib)
    test_preds = jnp.zeros_like(y_test)
    cp = regression.SplitConformalRegressor(alpha=0.1)
    state = cp.fit(predictions=cal_preds, targets=y_calib)
    interval = cp.with_state(state).predict(predictions=test_preds)
    covered = (y_test >= interval.lower) & (y_test <= interval.upper)
    empirical_coverage = float(jnp.mean(covered.astype(jnp.float32)))
    assert empirical_coverage == pytest.approx(0.9, abs=0.05)
    assert interval.coverage == 0.9
    assert interval.method == "split_conformal"


def test_split_conformal_predict_before_fit_raises() -> None:
    regression = _import_regression_module()
    cp = regression.SplitConformalRegressor(alpha=0.1)
    with pytest.raises(RuntimeError, match=r"(?i)(fit|calibrate)"):
        cp.predict(predictions=jnp.zeros((4,)))


def test_split_conformal_state_records_metadata() -> None:
    regression = _import_regression_module()
    _, y_calib, _, _ = _split_dataset(seed=2)
    cp = regression.SplitConformalRegressor(alpha=0.1)
    state = cp.fit(predictions=jnp.zeros_like(y_calib), targets=y_calib)
    md = dict(state.metadata)
    assert md["score_type"] == "absolute_residual"
    assert md["alpha"] == pytest.approx(0.1)
    assert int(md["calibration_size"]) == int(y_calib.shape[0])


def test_split_conformal_predict_is_jit_compatible() -> None:
    regression = _import_regression_module()
    _, y_calib, _, _ = _split_dataset(n_calib=128, seed=3)
    cp = regression.SplitConformalRegressor(alpha=0.1)
    state = cp.fit(predictions=jnp.zeros_like(y_calib), targets=y_calib)
    calibrator = cp.with_state(state)

    @jax.jit
    def jitted_predict(preds: jax.Array) -> jax.Array:
        out = calibrator.predict(predictions=preds)
        return out.upper - out.lower

    widths = jitted_predict(jnp.zeros((32,)))
    assert widths.shape == (32,)
    assert bool(jnp.all(jnp.isfinite(widths)))


# ---------------------------------------------------------------------------
# CQR
# ---------------------------------------------------------------------------


def test_cqr_widens_interval_when_undercovered() -> None:
    """CQR adjusts an under-covered quantile interval upward; coverage rises."""
    regression = _import_regression_module()
    rng = np.random.default_rng(4)
    n = 1024
    y = rng.standard_normal(n)
    # Narrow input intervals → low raw coverage.
    raw_lower = jnp.asarray(np.quantile(y, 0.40))
    raw_upper = jnp.asarray(np.quantile(y, 0.60))
    cal_lower = jnp.full((n,), float(raw_lower))
    cal_upper = jnp.full((n,), float(raw_upper))
    y_cal = jnp.asarray(y)
    cqr = regression.ConformalizedQuantileRegressor(alpha=0.1)
    state = cqr.fit(lower=cal_lower, upper=cal_upper, targets=y_cal)
    interval = cqr.with_state(state).predict(lower=cal_lower, upper=cal_upper)
    # Adjusted bounds should widen the original [40%, 60%] band.
    assert float(jnp.mean(interval.lower)) < float(raw_lower)
    assert float(jnp.mean(interval.upper)) > float(raw_upper)
    covered = (y_cal >= interval.lower) & (y_cal <= interval.upper)
    empirical = float(jnp.mean(covered.astype(jnp.float32)))
    assert empirical == pytest.approx(0.9, abs=0.05)


def test_cqr_predict_before_fit_raises() -> None:
    regression = _import_regression_module()
    cqr = regression.ConformalizedQuantileRegressor(alpha=0.1)
    with pytest.raises(RuntimeError, match=r"(?i)(fit|calibrate)"):
        cqr.predict(lower=jnp.zeros((4,)), upper=jnp.ones((4,)))


# ---------------------------------------------------------------------------
# Group-conditional split conformal
# ---------------------------------------------------------------------------


def test_grouped_split_conformal_recovers_per_group_coverage() -> None:
    regression = _import_regression_module()
    rng = np.random.default_rng(5)
    n_per_group = 512
    # Two heteroscedastic groups: group 0 noise σ=0.5, group 1 noise σ=2.0
    y_group0 = 0.5 * rng.standard_normal(n_per_group)
    y_group1 = 2.0 * rng.standard_normal(n_per_group)
    y_calib = jnp.asarray(np.concatenate([y_group0, y_group1]))
    groups = jnp.asarray(
        np.concatenate([np.zeros(n_per_group), np.ones(n_per_group)]).astype(np.int32)
    )
    preds = jnp.zeros_like(y_calib)
    cp = regression.GroupedSplitConformalRegressor(alpha=0.1)
    state = cp.fit(predictions=preds, targets=y_calib, groups=groups)
    interval = cp.with_state(state).predict(predictions=preds, groups=groups)
    covered = (y_calib >= interval.lower) & (y_calib <= interval.upper)
    # Per-group coverage near 0.9.
    g0_cov = float(jnp.mean(covered[:n_per_group].astype(jnp.float32)))
    g1_cov = float(jnp.mean(covered[n_per_group:].astype(jnp.float32)))
    assert g0_cov == pytest.approx(0.9, abs=0.05)
    assert g1_cov == pytest.approx(0.9, abs=0.05)
    # Group 1 (noisier) must produce wider intervals than group 0.
    widths = interval.upper - interval.lower
    w0 = float(jnp.mean(widths[:n_per_group]))
    w1 = float(jnp.mean(widths[n_per_group:]))
    assert w1 > w0 * 2.0


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_public_conformal_surface_includes_regression_components() -> None:
    conformal = _import_conformal()
    expected = {
        "absolute_residual_score",
        "cqr_score",
        "conformal_quantile",
        "SplitConformalRegressor",
        "SplitConformalState",
        "ConformalizedQuantileRegressor",
        "CQRState",
        "GroupedConformalizedQuantileRegressor",
        "GroupedCQRState",
        "GroupedSplitConformalRegressor",
        "GroupedSplitConformalState",
    }
    missing = expected - set(dir(conformal))
    assert not missing, f"missing public conformal symbols: {sorted(missing)}"


# ---------------------------------------------------------------------------
# Unattainable finite-sample rank
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.5, 0.2, 0.1, 0.05, 0.01])
def test_minimum_calibration_size_is_the_smallest_attainable_n(alpha: float) -> None:
    """``ceil((n + 1)(1 - alpha)) <= n`` first holds at ``minimum_calibration_size``."""
    conformal = _import_conformal()
    required = conformal.minimum_calibration_size(alpha=alpha)
    assert np.ceil((required + 1) * (1.0 - alpha)) <= required
    assert np.ceil(required * (1.0 - alpha)) > required - 1


@pytest.mark.parametrize("alpha", [0.2, 0.1, 0.05])
def test_conformal_quantile_is_infinite_below_the_minimum_size(alpha: float) -> None:
    """No threshold drawn from too few scores attains ``1 - alpha``, so it is ``+inf``.

    Returning ``max(scores)`` here would be finite, indistinguishable from a valid
    threshold, and short of the requested level by construction.
    """
    conformal = _import_conformal()
    required = conformal.minimum_calibration_size(alpha=alpha)
    scores = jnp.arange(1.0, float(required) + 1.0)

    for n in range(1, required):
        out = conformal.conformal_quantile(scores=scores[:n], alpha=alpha)
        assert bool(jnp.isinf(out)) and float(out) > 0.0, (alpha, n)

    at_minimum = conformal.conformal_quantile(scores=scores[:required], alpha=alpha)
    assert bool(jnp.isfinite(at_minimum)), (alpha, required)
    assert float(at_minimum) == pytest.approx(float(scores[:required].max()), abs=1e-6)


def test_conformal_quantile_coverage_holds_at_every_calibration_size() -> None:
    """Marginal coverage must reach ``1 - alpha`` for every ``n``, small ones included.

    The clamped rank gave exactly ``n / (n + 1)`` here — 0.667 at ``n=2`` against a
    requested 0.9 — which this asserts is gone. Coverage is marginal over the
    calibration draw, so each trial draws a fresh calibration set and a fresh test
    point; a single fixed calibration set would measure noise.
    """
    conformal = _import_conformal()
    alpha = 0.1
    trials = 20_000
    key = jax.random.key(11)
    quantile_of = jax.jit(jax.vmap(lambda s: conformal.conformal_quantile(scores=s, alpha=alpha)))

    for n in (2, 4, 8, 9, 19):
        key, k_cal, k_test = jax.random.split(key, 3)
        cal = jnp.abs(jax.random.normal(k_cal, (trials, n)))
        test = jnp.abs(jax.random.normal(k_test, (trials,)))
        covered = float(jnp.mean(test <= quantile_of(cal)))
        standard_error = (max(covered * (1.0 - covered), 1e-12) / trials) ** 0.5
        assert covered + 4.0 * standard_error >= 1.0 - alpha, (n, covered)


def test_conformal_quantile_is_jit_and_vmap_compatible_in_both_branches() -> None:
    """``n`` and ``alpha`` are static, so the ``+inf`` branch traces like the other."""
    conformal = _import_conformal()
    for n, expect_finite in ((4, False), (19, True)):
        scores = jnp.arange(1.0, float(n) + 1.0)
        jitted = jax.jit(lambda s: conformal.conformal_quantile(scores=s, alpha=0.1))
        assert bool(jnp.isfinite(jitted(scores))) is expect_finite, n
        batched = jax.vmap(lambda s: conformal.conformal_quantile(scores=s, alpha=0.1))
        out = batched(jnp.stack([scores, scores + 1.0]))
        assert out.shape == (2,)
        assert bool(jnp.all(jnp.isfinite(out))) is expect_finite, n


def test_grouped_split_conformal_warns_and_names_underfilled_groups() -> None:
    """A group below the minimum size is named, recorded, and given an ``+inf`` width.

    The calibration set here holds 203 points, which looks ample until ``fit``
    partitions it: the three-point group cannot attain ``alpha=0.1`` on its own.
    """
    regression = _import_regression_module()
    conformal = _import_conformal()
    alpha = 0.1
    n_big, n_small = 200, 3
    rng = np.random.default_rng(7)
    targets = jnp.asarray(rng.standard_normal(n_big + n_small))
    groups = jnp.asarray(np.concatenate([np.zeros(n_big), np.ones(n_small)]).astype(np.int32))
    predictions = jnp.zeros_like(targets)

    cp = regression.GroupedSplitConformalRegressor(alpha=alpha)
    with pytest.warns(UserWarning, match=r"1 of 2 groups hold fewer: 1 \(n=3\)"):
        state = cp.fit(predictions=predictions, targets=targets, groups=groups)

    metadata = dict(state.metadata)
    assert metadata["min_group_size"] == conformal.minimum_calibration_size(alpha=alpha)
    assert metadata["underfilled_groups"] == ((1, 3),)
    assert bool(jnp.isfinite(state.quantiles[0]))
    assert bool(jnp.isinf(state.quantiles[1]))

    interval = cp.with_state(state).predict(
        predictions=jnp.zeros(2), groups=jnp.asarray([0, 1], dtype=jnp.int32)
    )
    widths = interval.upper - interval.lower
    assert bool(jnp.isfinite(widths[0]))
    assert bool(jnp.isinf(widths[1]))


def test_grouped_split_conformal_is_silent_when_every_group_is_large_enough() -> None:
    """The positive control: no warning and no ``+inf`` when the partition is adequate."""
    regression = _import_regression_module()
    rng = np.random.default_rng(8)
    n_per_group = 64
    targets = jnp.asarray(rng.standard_normal(2 * n_per_group))
    groups = jnp.asarray(
        np.concatenate([np.zeros(n_per_group), np.ones(n_per_group)]).astype(np.int32)
    )
    cp = regression.GroupedSplitConformalRegressor(alpha=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        state = cp.fit(predictions=jnp.zeros_like(targets), targets=targets, groups=groups)
    assert dict(state.metadata)["underfilled_groups"] == ()
    assert bool(jnp.all(jnp.isfinite(state.quantiles)))


# ---------------------------------------------------------------------------
# A test group the calibration partition never saw (issue #65)
# ---------------------------------------------------------------------------

#: A calibration partition and a test partition need not hold the same groups. In a
#: building-block-disjoint split of a DNA-encoded library the calibration blocks are a
#: subset of the test blocks, because a test row needs only one of its synthesis cycles
#: held out, so some test rows carry a block with no calibration data at all.
#:
#: Such a group has no threshold rather than a small one. The gather's one-hot row is
#: all-``False``, and a bare sum of it is ``0.0``: a zero-width interval, carrying the
#: nominal coverage of a calibrated group. ``+inf`` is what the neighbouring condition
#: already returns (a calibration set too small to carry the level, Vovk et al. 2005),
#: preserving finite-sample Mondrian coverage ``>= 1 - alpha`` when calibration count is 0.
UNCALIBRATED_GROUP = 7


def _fitted_two_group_regressor(alpha: float = 0.10):
    """A regressor calibrated on groups 0 and 1 only, with enough scores in each."""
    regression = _import_regression_module()
    rng = np.random.default_rng(0)
    n = 120
    predictions = jnp.asarray(rng.normal(size=n).astype(np.float32))
    targets = predictions + jnp.asarray(rng.normal(scale=0.3, size=n).astype(np.float32))
    groups = jnp.asarray((np.arange(n) % 2).astype(np.int32))
    cp = regression.GroupedSplitConformalRegressor(alpha=alpha)
    state = cp.fit(predictions=predictions, targets=targets, groups=groups)
    return cp.with_state(state), state


def test_an_uncalibrated_group_gets_an_unbounded_interval() -> None:
    """A group absent from calibration yields ``[-inf, +inf]``, not a zero-width interval.

    Exact rather than approximate: the bound is infinite, so there is nothing to tolerance.
    """
    fitted, state = _fitted_two_group_regressor()
    predictions = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32)
    unseen = jnp.full((3,), UNCALIBRATED_GROUP, dtype=jnp.int32)
    assert UNCALIBRATED_GROUP not in state.group_ids.tolist(), "the group must be absent"

    interval = fitted.predict(predictions=predictions, groups=unseen)
    assert bool(jnp.all(jnp.isneginf(interval.lower)))
    assert bool(jnp.all(jnp.isposinf(interval.upper)))


def test_the_zero_width_result_is_what_changed() -> None:
    """Positive control: the bare gather this replaced returns 0.0 on the same input.

    Without this the test above passes just as happily against an implementation that
    never had the defect, and says nothing about the one that did.
    """
    regression = _import_regression_module()
    _, state = _fitted_two_group_regressor()
    unseen = jnp.full((3,), UNCALIBRATED_GROUP, dtype=jnp.int32)

    matches = unseen[:, None] == state.group_ids[None, :]
    bare_sum = jnp.sum(matches * state.quantiles[None, :], axis=-1)
    assert bool(jnp.all(bare_sum == 0.0)), "the old formula no longer returns zero"

    guarded = regression._lookup_per_group_quantile(
        groups=unseen, group_ids=state.group_ids, quantiles=state.quantiles
    )
    assert bool(jnp.all(jnp.isposinf(guarded)))


def test_a_calibrated_group_is_untouched_by_the_guard() -> None:
    """The guard must not perturb a calibrated row: bit-exact against the bare gather."""
    regression = _import_regression_module()
    _, state = _fitted_two_group_regressor()
    calibrated = jnp.asarray([0, 1, 0, 1], dtype=jnp.int32)

    matches = calibrated[:, None] == state.group_ids[None, :]
    bare_sum = jnp.sum(matches * state.quantiles[None, :], axis=-1)
    guarded = regression._lookup_per_group_quantile(
        groups=calibrated, group_ids=state.group_ids, quantiles=state.quantiles
    )
    assert bool(jnp.all(guarded == bare_sum))
    assert bool(jnp.all(jnp.isfinite(guarded)))


def test_a_mixed_batch_bounds_only_the_calibrated_rows() -> None:
    """Per-sample, not per-batch: one unseen row must not widen its calibrated neighbours."""
    fitted, _ = _fitted_two_group_regressor()
    predictions = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32)
    groups = jnp.asarray([0, UNCALIBRATED_GROUP, 1], dtype=jnp.int32)

    interval = fitted.predict(predictions=predictions, groups=groups)
    widths = interval.upper - interval.lower
    assert bool(jnp.isfinite(widths[0]))
    assert bool(jnp.isposinf(widths[1]))
    assert bool(jnp.isfinite(widths[2]))


def test_the_guard_stays_traceable() -> None:
    """``jnp.where`` keeps the gather jit- and vmap-compatible, which a raise would not.

    Returning an unbounded interval rather than raising eagerly allows per-sample,
    data-dependent group membership to execute cleanly inside ``jax.jit`` and ``jax.vmap``.
    """
    regression = _import_regression_module()
    _, state = _fitted_two_group_regressor()
    groups = jnp.asarray([0, UNCALIBRATED_GROUP, 1], dtype=jnp.int32)

    def gather(g: jax.Array) -> jax.Array:
        return regression._lookup_per_group_quantile(
            groups=g, group_ids=state.group_ids, quantiles=state.quantiles
        )

    eager = gather(groups)
    assert bool(jnp.all(jax.jit(gather)(groups) == eager))
    batched = jax.vmap(gather)(groups[None, :])
    assert bool(jnp.all(batched[0] == eager))


def test_the_calibrated_groups_travel_on_the_interval() -> None:
    """A caller holding only the interval can see which groups were calibrated.

    ``num_groups`` alone cannot distinguish a sample whose group was absent from one that
    was calibrated, which is what made the zero-width result unattributable.
    """
    fitted, state = _fitted_two_group_regressor()
    interval = fitted.predict(
        predictions=jnp.asarray([0.0], dtype=jnp.float32),
        groups=jnp.asarray([UNCALIBRATED_GROUP], dtype=jnp.int32),
    )
    metadata = dict(interval.metadata)
    assert metadata["calibrated_groups"] == (0, 1)
    assert UNCALIBRATED_GROUP not in metadata["calibrated_groups"]
    assert tuple(state.group_ids.tolist()) == metadata["calibrated_groups"]


# ---------------------------------------------------------------------------
# Mondrian (group-conditional) Conformalized Quantile Regression (GroupedCQR)
# ---------------------------------------------------------------------------


def test_grouped_cqr_recovers_per_group_coverage_and_adapts_widths() -> None:
    """GroupedCQR calibrates under-covered quantile bands separately per group."""
    regression = _import_regression_module()
    rng = np.random.default_rng(19)
    n_per_group = 512
    # Group 0: tight noise (sigma=0.4); Group 1: wide noise (sigma=2.5)
    y0_cal = 0.4 * rng.standard_normal(n_per_group)
    y1_cal = 2.5 * rng.standard_normal(n_per_group)
    y_cal = jnp.asarray(np.concatenate([y0_cal, y1_cal]), dtype=jnp.float32)
    groups_cal = jnp.asarray(
        np.concatenate([np.zeros(n_per_group), np.ones(n_per_group)]).astype(np.int32)
    )
    # Intentionally narrow raw bands [-0.2, +0.2] everywhere
    lo_cal = jnp.full_like(y_cal, -0.2)
    hi_cal = jnp.full_like(y_cal, 0.2)

    gcqr = regression.GroupedConformalizedQuantileRegressor(alpha=0.1)
    state = gcqr.fit(
        lower_predictions=lo_cal,
        upper_predictions=hi_cal,
        targets=y_cal,
        groups=groups_cal,
    )
    fitted = gcqr.with_state(state)

    y0_test = 0.4 * rng.standard_normal(n_per_group)
    y1_test = 2.5 * rng.standard_normal(n_per_group)
    y_test = jnp.asarray(np.concatenate([y0_test, y1_test]), dtype=jnp.float32)
    interval = fitted.predict(
        lower_predictions=lo_cal,
        upper_predictions=hi_cal,
        groups=groups_cal,
    )
    assert interval.method == "grouped_cqr"
    covered = (y_test >= interval.lower) & (y_test <= interval.upper)
    cov_g0 = float(jnp.mean(covered[:n_per_group].astype(jnp.float32)))
    cov_g1 = float(jnp.mean(covered[n_per_group:].astype(jnp.float32)))
    # Split conformal conditional coverage C ~ Beta(k, n_cal + 1 - k) with k = ceil(513 * 0.9)
    # = 462 (Vovk 2012): marginal mean mu = k / (n_cal + 1) and exact variance over n_test=512
    # test points Var(hat_c) = mu*(1-mu)/n_test + (n_test - 1)/n_test * mu*(1-mu)/(n_cal + 2).
    # A 3.5 * SE band has two-sided normal false-failure probability 2 * Phi(-3.5) = 4.65e-4.
    k_rank = math.ceil((n_per_group + 1) * 0.9)
    mu_cov = k_rank / (n_per_group + 1)
    var_cov = (mu_cov * (1.0 - mu_cov) / n_per_group) + ((n_per_group - 1) / n_per_group) * (
        mu_cov * (1.0 - mu_cov) / (n_per_group + 2)
    )
    se_cov = math.sqrt(var_cov)
    assert abs(cov_g0 - mu_cov) <= 3.5 * se_cov
    assert abs(cov_g1 - mu_cov) <= 3.5 * se_cov

    widths = interval.upper - interval.lower
    # Base bounds lo_cal = -0.2 and hi_cal = +0.2 (:589-590) are fixed deterministic
    # constants, so base-model estimation variance is identically zero. Because the exact
    # finite-sample rank probability is p_n = k / (n + 1) = 462 / 513 = 0.900585... and
    # 2 * z_p * sigma_g in {1.32, 8.24} > 0.4, calibrated group width W_g = 0.4 + 2 * q_hat_g
    # equals 2 * Q_{p_n}(|Y_g|), centered at 2 * sigma_g * Phi^{-1}((1 + p_n) / 2) with
    # Bahadur (1966) / Serfling (1980, §2.3.3) half-normal order-statistic delta-method SE
    # sigma_g * sqrt(p_n * (1 - p_n) / n_per_group) / phi(z_p) (3.5 * SE -> 2*Phi(-3.5) = 4.65e-4).
    z_pn = float(stats.norm.ppf((1.0 + mu_cov) / 2.0))
    phi_z = float(stats.norm.pdf(z_pn))
    for grp_slice, sigma_g in ((slice(0, n_per_group), 0.4), (slice(n_per_group, None), 2.5)):
        w_pop = 2.0 * sigma_g * z_pn
        se_width = sigma_g * math.sqrt(mu_cov * (1.0 - mu_cov) / n_per_group) / phi_z
        assert abs(float(jnp.mean(widths[grp_slice])) - w_pop) <= 3.5 * se_width


def test_grouped_cqr_underfilled_unseen_and_validation_contracts() -> None:
    """Underfilled and unseen groups receive ``(-inf, +inf)``; invalid inputs raise."""
    regression = _import_regression_module()
    rng = np.random.default_rng(23)
    y_cal = jnp.asarray(rng.standard_normal(40), dtype=jnp.float32)
    lo_cal = y_cal - 0.1
    hi_cal = y_cal + 0.1
    # Group 0 has 37 samples (>= 9), Group 2 has 3 samples (< 9 for alpha=0.1)
    groups_cal = jnp.asarray(np.concatenate([np.zeros(37), np.full(3, 2)]).astype(np.int32))

    gcqr = regression.GroupedConformalizedQuantileRegressor(alpha=0.1)
    with pytest.raises(RuntimeError, match=r"(?i)(fit|calibrate)"):
        gcqr.predict(
            lower_predictions=jnp.zeros((2,)),
            upper_predictions=jnp.ones((2,)),
            groups=jnp.zeros((2,), dtype=jnp.int32),
        )

    with pytest.warns(UserWarning, match=r"1 of 2 groups hold fewer: 2 \(n=3\)"):
        state = gcqr.fit(
            lower_predictions=lo_cal,
            upper_predictions=hi_cal,
            targets=y_cal,
            groups=groups_cal,
        )
    fitted = gcqr.with_state(state)
    # Test batch: calibrated group 0, underfilled group 2, unseen group 9
    test_groups = jnp.asarray([0, 2, 9], dtype=jnp.int32)
    test_lo = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    test_hi = jnp.array([1.5, 2.5, 3.5], dtype=jnp.float32)
    iv = fitted.predict(
        lower_predictions=test_lo,
        upper_predictions=test_hi,
        groups=test_groups,
    )
    assert bool(jnp.isfinite(iv.lower[0]) and jnp.isfinite(iv.upper[0]))
    assert bool(jnp.isneginf(iv.lower[1]) and jnp.isposinf(iv.upper[1]))
    assert bool(jnp.isneginf(iv.lower[2]) and jnp.isposinf(iv.upper[2]))

    with pytest.raises(ValueError, match=r"alpha"):
        regression.GroupedConformalizedQuantileRegressor(alpha=0.0).fit(
            lower_predictions=lo_cal,
            upper_predictions=hi_cal,
            targets=y_cal,
            groups=groups_cal,
        )
    with pytest.raises(TypeError, match="static_argnames"):
        jax.jit(
            lambda a: regression.GroupedConformalizedQuantileRegressor(alpha=a).fit(  # type: ignore[arg-type]
                lower_predictions=lo_cal,
                upper_predictions=hi_cal,
                targets=y_cal,
                groups=groups_cal,
            )
        )(jnp.float32(0.1))
    with pytest.raises(ValueError, match=r"shape"):
        gcqr.fit(
            lower_predictions=lo_cal[:10],
            upper_predictions=hi_cal,
            targets=y_cal,
            groups=groups_cal,
        )
    with pytest.raises(ValueError, match=r"shape"):
        fitted.predict(
            lower_predictions=test_lo[:2],
            upper_predictions=test_hi,
            groups=test_groups,
        )


def test_grouped_cqr_jit_vmap_grad_and_float64() -> None:
    """GroupedCQR ``predict`` compiles in one trace and preserves ``grad`` and ``float64``."""
    from substrax.testing import TraceCounter

    regression = _import_regression_module()
    rng = np.random.default_rng(31)
    y_cal = jnp.asarray(rng.standard_normal(40), dtype=jnp.float32)
    groups_cal = jnp.asarray((np.arange(40) % 2).astype(np.int32))
    gcqr = regression.GroupedConformalizedQuantileRegressor(alpha=0.1)
    state = gcqr.fit(
        lower_predictions=y_cal - 0.2,
        upper_predictions=y_cal + 0.2,
        targets=y_cal,
        groups=groups_cal,
    )
    fitted = gcqr.with_state(state)

    counter = TraceCounter()
    jitted = jax.jit(
        counter.wrap(
            lambda lo, hi, g: fitted.predict(lower_predictions=lo, upper_predictions=hi, groups=g)
        )
    )
    lo = jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32)
    hi = jnp.array([-0.5, 0.5, 1.5], dtype=jnp.float32)
    g = jnp.array([0, 1, 0], dtype=jnp.int32)
    with counter.expect(new_traces=1):
        iv1 = jitted(lo, hi, g)
    with counter.expect(new_traces=0):
        _ = jitted(lo + 0.2, hi + 0.2, g)
    assert iv1.lower.shape == (3,)

    batched = jax.vmap(
        lambda lo_b, hi_b: fitted.predict(lower_predictions=lo_b, upper_predictions=hi_b, groups=g)
    )(jnp.stack([lo, lo + 1.0]), jnp.stack([hi, hi + 1.0]))
    assert batched.lower.shape == (2, 3)

    grad_lo, grad_hi = jax.grad(
        lambda lo_x, hi_x: jnp.sum(
            fitted.predict(lower_predictions=lo_x, upper_predictions=hi_x, groups=g).upper
            - fitted.predict(lower_predictions=lo_x, upper_predictions=hi_x, groups=g).lower
        ),
        argnums=(0, 1),
    )(lo, hi)
    np.testing.assert_array_equal(np.asarray(grad_lo), -np.ones_like(np.asarray(lo)))
    np.testing.assert_array_equal(np.asarray(grad_hi), np.ones_like(np.asarray(hi)))

    with jax.enable_x64(True):
        y64 = jnp.linspace(-1.0, 1.0, 24, dtype=jnp.float64)
        g64 = jnp.asarray((np.arange(24) % 2).astype(np.int32))
        s64 = gcqr.fit(
            lower_predictions=y64 - 0.1,
            upper_predictions=y64 + 0.1,
            targets=y64,
            groups=g64,
        )
        assert s64.quantiles.dtype == jnp.float64
        iv64 = gcqr.with_state(s64).predict(
            lower_predictions=jnp.zeros((3,), dtype=jnp.float64),
            upper_predictions=jnp.ones((3,), dtype=jnp.float64),
            groups=jnp.array([0, 1, 99], dtype=jnp.int32),
        )
        assert iv64.lower.dtype == jnp.float64
        assert iv64.upper.dtype == jnp.float64


def test_rational_alpha_boundary_and_integer_group_dtype_contracts() -> None:
    """Exact Fraction(alpha) aligns minimum_calibration_size with conformal_quantile,
    and non-integer group dtypes are rejected."""
    import math

    conformal = _import_conformal()
    regression = _import_regression_module()

    # IEEE-754 alpha = 1/49: 49 * alpha < 1 so min_size == 49, and n == 48 must emit +inf
    alpha_49 = 1.0 / 49.0
    assert conformal.minimum_calibration_size(alpha=alpha_49) == 49
    assert bool(
        jnp.isposinf(conformal.conformal_quantile(scores=jnp.arange(1.0, 49.0), alpha=alpha_49))
    )
    assert float(conformal.conformal_quantile(scores=jnp.arange(1.0, 50.0), alpha=alpha_49)) == 49.0

    # alpha = nextafter(0.1, 0.0) < 1/10 -> n == 9 cannot attain 1 - alpha -> +inf
    alpha_sub = math.nextafter(0.1, 0.0)
    assert conformal.minimum_calibration_size(alpha=alpha_sub) == 10
    assert bool(
        jnp.isposinf(conformal.conformal_quantile(scores=jnp.arange(1.0, 10.0), alpha=alpha_sub))
    )

    with pytest.warns(UserWarning, match=r"needs at least 49"):
        st_48 = regression.GroupedConformalizedQuantileRegressor(alpha=alpha_49).fit(
            lower_predictions=jnp.zeros(48),
            upper_predictions=jnp.ones(48),
            targets=jnp.arange(48.0),
            groups=jnp.zeros(48, dtype=jnp.int32),
        )
    assert bool(jnp.isposinf(st_48.quantiles[0]))

    float_groups = jnp.array([0.1] * 10 + [0.9] * 10, dtype=jnp.float32)
    with pytest.raises(ValueError, match="integer dtype"):
        regression.GroupedSplitConformalRegressor(alpha=0.1).fit(
            predictions=jnp.zeros(20),
            targets=jnp.ones(20),
            groups=float_groups,
        )
    with pytest.raises(ValueError, match="integer dtype"):
        regression.GroupedConformalizedQuantileRegressor(alpha=0.1).fit(
            lower_predictions=jnp.zeros(20),
            upper_predictions=jnp.ones(20),
            targets=jnp.ones(20),
            groups=float_groups,
        )
