"""Tests for conformal group guards and PyTree/NNX registration of all 8 calibrators."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from substrax.testing import TraceCounter


if TYPE_CHECKING:
    from collections.abc import Callable

from opifex.uncertainty.conformal import (
    CensoredSplitConformalRegressor,
    ConformalizedQuantileRegressor,
    CrossConformalizedQuantileRegressor,
    FieldSplitConformalRegressor,
    GroupedConformalizedQuantileRegressor,
    GroupedSplitConformalRegressor,
    GroupSizes,
    LACConformalClassifier,
    measure_group_sizes,
    require_calibratable_groups,
    require_calibrated_groups,
    SplitConformalRegressor,
    UncalibratedGroupError,
    UnderfilledGroupError,
)


def _groups(*counts: int) -> jax.Array:
    parts = [jnp.full((count,), idx, dtype=jnp.int32) for idx, count in enumerate(counts)]
    return jnp.concatenate(parts)


# ---------------------------------------------------------------------------
# Group guards
# ---------------------------------------------------------------------------


def test_measure_group_sizes_reports_counts_and_sufficiency() -> None:
    sizes = measure_group_sizes(groups=_groups(20, 5), alpha=0.1)
    assert isinstance(sizes, GroupSizes)
    assert sizes.group_ids == (0, 1)
    assert sizes.sizes == (20, 5)
    assert sizes.minimum_required == 9
    assert sizes.smallest == 5
    assert sizes.underfilled == ((1, 5),)
    assert not sizes.is_sufficient

    with pytest.raises(ValueError, match="1-D"):
        measure_group_sizes(groups=jnp.zeros((2, 2), dtype=jnp.int32), alpha=0.1)
    with pytest.raises(ValueError, match="no calibration points"):
        measure_group_sizes(groups=jnp.zeros((0,), dtype=jnp.int32), alpha=0.1)


def test_require_calibratable_groups_refuses_underfilled_and_truncates_long_lists() -> None:
    sizes = require_calibratable_groups(groups=_groups(50, 50), alpha=0.1)
    assert sizes.is_sufficient
    assert sizes.smallest == 50

    with pytest.raises(UnderfilledGroupError, match=r"1 group\(s\) hold fewer than 9"):
        require_calibratable_groups(groups=_groups(200, 3), alpha=0.1)

    with pytest.raises(UnderfilledGroupError, match=r"and 5 more"):
        require_calibratable_groups(groups=_groups(*([1] * 15)), alpha=0.1)


def test_require_calibrated_groups_refuses_unseen_test_groups() -> None:
    cal = _groups(20, 20)
    require_calibrated_groups(calibration_groups=cal, test_groups=jnp.array([0, 1, 0]))

    with pytest.raises(UncalibratedGroupError, match=r"2 test group\(s\).*2, 5"):
        require_calibrated_groups(calibration_groups=cal, test_groups=jnp.array([0, 2, 5]))

    with pytest.raises(UncalibratedGroupError, match=r"and 2 more"):
        require_calibrated_groups(
            calibration_groups=cal,
            test_groups=jnp.arange(14, dtype=jnp.int32),
        )


# ---------------------------------------------------------------------------
# All 8 conformal calibrators as JAX PyTrees + NNX data types
# ---------------------------------------------------------------------------


def _fitted_calibrators() -> list[tuple[str, Any, Callable[[Any], jax.Array]]]:
    """Build all 8 fitted calibrators paired with a pure prediction callable."""
    n = 30
    preds = jnp.linspace(0.0, 1.0, n)
    targets = preds + 0.05 * jnp.sin(jnp.arange(n, dtype=jnp.float32))
    lo = preds - 0.1
    hi = preds + 0.1
    groups = jnp.where(jnp.arange(n) < 15, 0, 1)

    split = SplitConformalRegressor(alpha=0.1)
    split_f = split.with_state(split.fit(predictions=preds, targets=targets))

    cqr = ConformalizedQuantileRegressor(alpha=0.1)
    cqr_f = cqr.with_state(cqr.fit(lower=lo, upper=hi, targets=targets))

    gsplit = GroupedSplitConformalRegressor(alpha=0.1)
    gsplit_f = gsplit.with_state(gsplit.fit(predictions=preds, targets=targets, groups=groups))

    gcqr = GroupedConformalizedQuantileRegressor(alpha=0.1)
    gcqr_f = gcqr.with_state(
        gcqr.fit(lower_predictions=lo, upper_predictions=hi, targets=targets, groups=groups)
    )

    censored = CensoredSplitConformalRegressor(alpha=0.1, cutoff=0.8)
    censored_f = censored.with_state(
        censored.fit(
            predictions=preds,
            observed_targets=targets,
            censoring_times=jnp.full((n,), 0.9),
            censoring_survival=jnp.full((n,), 0.8),
        )
    )

    probs = jnp.tile(jnp.array([[0.7, 0.2, 0.1]], dtype=jnp.float32), (n, 1))
    labels = jnp.zeros((n,), dtype=jnp.int32)
    lac = LACConformalClassifier(alpha=0.1)
    lac_f = lac.with_state(lac.fit(probabilities=probs, targets=labels))

    field_preds = jnp.ones((n, 4, 4), dtype=jnp.float32)
    field_targets = field_preds + 0.02
    fsplit = FieldSplitConformalRegressor(alpha=0.1, norm="L2", spatial_axes=(-2, -1))
    fsplit_f = fsplit.with_state(fsplit.fit(predictions=field_preds, targets=field_targets))

    fold_lo = jnp.stack([lo[:10], lo[10:20], lo[20:30]], axis=0)
    fold_hi = jnp.stack([hi[:10], hi[10:20], hi[20:30]], axis=0)
    fold_y = jnp.stack([targets[:10], targets[10:20], targets[20:30]], axis=0)
    ccqr = CrossConformalizedQuantileRegressor(alpha=0.1)
    ccqr_f = ccqr.with_state(
        ccqr.fit(fold_val_lower=fold_lo, fold_val_upper=fold_hi, fold_val_targets=fold_y)
    )

    test_x = jnp.array([0.2, 0.5], dtype=jnp.float32)
    test_lo = test_x - 0.1
    test_hi = test_x + 0.1
    test_g = jnp.array([0, 1], dtype=jnp.int32)
    test_probs = probs[:2]
    test_fields = field_preds[:2]
    test_fold_lo = jnp.tile(test_lo[None, :], (3, 1))
    test_fold_hi = jnp.tile(test_hi[None, :], (3, 1))

    return [
        ("SplitConformalRegressor", split_f, lambda c: c.predict(predictions=test_x).lower),
        (
            "ConformalizedQuantileRegressor",
            cqr_f,
            lambda c: c.predict(lower=test_lo, upper=test_hi).lower,
        ),
        (
            "GroupedSplitConformalRegressor",
            gsplit_f,
            lambda c: c.predict(predictions=test_x, groups=test_g).lower,
        ),
        (
            "GroupedConformalizedQuantileRegressor",
            gcqr_f,
            lambda c: (
                c.predict(lower_predictions=test_lo, upper_predictions=test_hi, groups=test_g).lower
            ),
        ),
        (
            "CensoredSplitConformalRegressor",
            censored_f,
            lambda c: c.predict(predictions=test_x, censoring_survival=jnp.full((2,), 0.8)).lower,
        ),
        ("LACConformalClassifier", lac_f, lambda c: c.predict(probabilities=test_probs).values),
        (
            "FieldSplitConformalRegressor",
            fsplit_f,
            lambda c: c.predict(predictions=test_fields).lower,
        ),
        (
            "CrossConformalizedQuantileRegressor",
            ccqr_f,
            lambda c: c.predict(fold_test_lower=test_fold_lo, fold_test_upper=test_fold_hi).lower,
        ),
    ]


@pytest.mark.parametrize("graph_mode", [True, False])
def test_all_eight_conformal_calibrators_trace_once_under_nnx_and_jax_jit(
    graph_mode: bool,
) -> None:
    """Every conformal calibrator is a JAX PyTree and NNX data type with 1-compile nnx.jit."""
    for name, cal, predict_fn in _fitted_calibrators():
        leaves, treedef = jax.tree_util.tree_flatten(cal)
        assert len(leaves) >= 1, f"{name} produced no array leaves"
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert type(rebuilt) is type(cal)
        # Sentinel unflatten (used by nnx.jit(graph=True) clear_non_graph_nodes) must succeed.
        cleared = jax.tree_util.tree_map(lambda _: None, cal)
        assert type(cleared) is type(cal)

        # Pure jax.jit round-trip.
        eager_out = predict_fn(cal)
        jax_out = jax.jit(predict_fn)(cal)
        assert jax_out.shape == eager_out.shape

        # nnx.jit (both graph=True and graph=False) compiles exactly once across distinct leaves.
        counter = TraceCounter()
        compiled = nnx.jit(counter.wrap(predict_fn), graph=graph_mode)
        with counter.expect(new_traces=1):
            out1 = compiled(cal)
        shifted = jax.tree_util.tree_map(
            lambda x: (
                x + jnp.asarray(0.01, dtype=x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x
            ),
            cal,
        )
        with counter.expect(new_traces=0):
            out2 = compiled(shifted)
        assert out1.shape == out2.shape == eager_out.shape
