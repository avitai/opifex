"""Cross-conformal, Jackknife+, and weighted conformal (covariate shift).

References (canonical):
* Barber, Candes, Ramdas, Tibshirani 2021 — "Predictive Inference with the
  Jackknife+" (arXiv:1905.02928). J+ guarantees coverage >= 1 - 2*alpha;
  CV+ is the K-fold variant.
* Tibshirani, Foygel Barber, Candes, Ramdas 2019 — "Conformal Prediction
  Under Covariate Shift" (arXiv:1904.06019). Weighted quantile of
  calibration scores against likelihood-ratio weights.

Returned intervals are :class:`opifex.uncertainty.types.PredictionInterval`
value objects.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from calibrax.statistics import conformal_plus_ranks

from opifex.uncertainty.conformal.scores import ipcw_conformal_quantile
from opifex.uncertainty.types import (
    MetadataItems,
    PredictionInterval,
)


# ---------------------------------------------------------------------------
# Jackknife+ / CV+
# ---------------------------------------------------------------------------


def _plus_order_statistic_bounds(
    lower_candidates: jax.Array,
    upper_candidates: jax.Array,
    *,
    alpha: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute Barber et al. (2021) finite-sample order-statistic interval bounds."""
    n = lower_candidates.shape[0]
    dtype = jnp.result_type(lower_candidates, upper_candidates, jnp.float32)
    lo_cand = jnp.asarray(lower_candidates, dtype=dtype)
    hi_cand = jnp.asarray(upper_candidates, dtype=dtype)
    out_shape = lo_cand.shape[1:]

    k_lo, k_hi = conformal_plus_ranks(n, alpha)
    k_lo = min(k_lo, n)

    lower = (
        jnp.full(out_shape, -jnp.inf, dtype=dtype)
        if k_lo < 1
        else jnp.sort(lo_cand, axis=0)[k_lo - 1]
    )
    upper = (
        jnp.full(out_shape, jnp.inf, dtype=dtype)
        if k_hi > n
        else jnp.sort(hi_cand, axis=0)[k_hi - 1]
    )
    return lower, upper


def jackknife_plus_intervals(
    *,
    loo_val_predictions: jax.Array,
    loo_val_targets: jax.Array,
    loo_test_predictions: jax.Array,
    alpha: float,
) -> PredictionInterval:
    """Jackknife+ prediction intervals per Barber et al. 2021.

    Uses exact finite-sample order statistics ``floor(alpha * (n + 1))`` and
    ``ceil((1 - alpha) * (n + 1))`` over the ``n`` leave-one-out candidate bounds
    (Barber, Candès, Ramdas & Tibshirani 2021, Annals of Statistics Eqs. 2.2 & 3.2),
    emitting ``(-inf, +inf)`` when ``n`` cannot attain ``alpha``.

    Args:
        loo_val_predictions: 1-D array of shape ``(n_calib,)``; the i-th
            entry is the prediction of the leave-one-out model trained
            without sample i, evaluated at sample i.
        loo_val_targets: 1-D array of shape ``(n_calib,)``; ground-truth
            for each LOO held-out sample.
        loo_test_predictions: 2-D array of shape ``(n_calib, n_test)``;
            entry ``[i, j]`` is the prediction of the model that left out
            sample i, evaluated at test input j.
        alpha: Miscoverage level in ``(0, 1)``.

    Returns:
        :class:`PredictionInterval` with ``method="jackknife_plus"`` and
        metadata recording ``method``, ``alpha``, ``loo_size``,
        ``coverage_guarantee="1-2*alpha"``.

    Raises:
        ValueError: When ``alpha`` is outside ``(0, 1)`` or LOO array dimensions mismatch.
    """
    if loo_val_predictions.ndim != 1 or loo_val_targets.ndim != 1 or loo_test_predictions.ndim < 2:
        raise ValueError(
            "loo_val_predictions and loo_val_targets must be 1-D and loo_test_predictions "
            f"must have ndim >= 2; got shapes {loo_val_predictions.shape}, "
            f"{loo_val_targets.shape}, {loo_test_predictions.shape}."
        )
    if loo_val_predictions.shape[0] < 1:
        raise ValueError("loo_val_predictions must contain at least 1 calibration sample.")
    if loo_val_predictions.shape[0] != loo_val_targets.shape[0]:
        raise ValueError(
            "loo_val_predictions and loo_val_targets must share leading dim; "
            f"got {loo_val_predictions.shape[0]} vs {loo_val_targets.shape[0]}."
        )
    if loo_test_predictions.shape[0] != loo_val_predictions.shape[0]:
        raise ValueError(
            "loo_test_predictions leading dim must equal n_calib; "
            f"got {loo_test_predictions.shape[0]} vs {loo_val_predictions.shape[0]}."
        )
    dtype = jnp.result_type(loo_val_predictions, loo_val_targets, loo_test_predictions, jnp.float32)
    val_preds = jnp.asarray(loo_val_predictions, dtype=dtype)
    val_targets = jnp.asarray(loo_val_targets, dtype=dtype)
    test_preds = jnp.asarray(loo_test_predictions, dtype=dtype)
    residuals = jnp.abs(val_targets - val_preds).reshape(
        (val_preds.shape[0], *([1] * (test_preds.ndim - 1)))
    )
    lower_candidates = test_preds - residuals
    upper_candidates = test_preds + residuals
    lower, upper = _plus_order_statistic_bounds(lower_candidates, upper_candidates, alpha=alpha)
    metadata: MetadataItems = (
        ("method", "jackknife_plus"),
        ("alpha", float(alpha)),
        ("loo_size", int(loo_val_predictions.shape[0])),
        ("coverage_guarantee", "1-2*alpha"),
        ("assumption_status", "exchangeable_assumed"),
    )
    return PredictionInterval(
        lower=lower,
        upper=upper,
        coverage=1.0 - alpha,
        method="jackknife_plus",
        metadata=metadata,
    )


def cv_plus_intervals(
    *,
    fold_val_predictions: jax.Array,
    fold_val_targets: jax.Array,
    fold_test_predictions: jax.Array,
    alpha: float,
) -> PredictionInterval:
    """CV+ prediction intervals per Barber et al. 2021 (K-fold extension of J+).

    Uses exact finite-sample order statistics ``floor(alpha * (n + 1))`` and
    ``ceil((1 - alpha) * (n + 1))`` across all ``n = n_folds * n_per_fold`` out-of-fold
    candidates, emitting ``(-inf, +inf)`` when ``n`` cannot attain ``alpha``.

    Args:
        fold_val_predictions: ``(n_folds, n_per_fold)`` per-fold held-out
            predictions.
        fold_val_targets: ``(n_folds, n_per_fold)`` per-fold held-out targets.
        fold_test_predictions: ``(n_folds, n_test)`` per-fold predictions
            on the test set.
        alpha: Miscoverage level in ``(0, 1)``.

    Returns:
        :class:`PredictionInterval` with ``method="cv_plus"`` and metadata
        recording ``method``, ``alpha``, ``num_folds``,
        ``calibration_size_per_fold``, ``coverage_guarantee="1-2*alpha"``.

    Raises:
        ValueError: When ``alpha`` is outside ``(0, 1)`` or fold array shapes mismatch.
    """
    if (
        fold_val_predictions.ndim != 2
        or fold_val_predictions.shape != fold_val_targets.shape
        or fold_test_predictions.ndim < 2
        or fold_val_predictions.shape[0] != fold_test_predictions.shape[0]
    ):
        raise ValueError(
            "fold shapes must match across fold_val_predictions, fold_val_targets, and "
            f"fold_test_predictions; got {fold_val_predictions.shape}, "
            f"{fold_val_targets.shape}, {fold_test_predictions.shape}."
        )
    n_folds, n_per_fold = fold_val_predictions.shape
    if n_folds * n_per_fold < 1:
        raise ValueError("fold_val_predictions must contain at least 1 calibration sample.")
    dtype = jnp.result_type(
        fold_val_predictions, fold_val_targets, fold_test_predictions, jnp.float32
    )
    val_preds = jnp.asarray(fold_val_predictions, dtype=dtype)
    val_targets = jnp.asarray(fold_val_targets, dtype=dtype)
    test_preds = jnp.asarray(fold_test_predictions, dtype=dtype)
    residuals = jnp.abs((val_targets - val_preds).reshape((-1, *([1] * (test_preds.ndim - 1)))))
    test_preds_repeated = jnp.repeat(test_preds, n_per_fold, axis=0)
    lower_candidates = test_preds_repeated - residuals
    upper_candidates = test_preds_repeated + residuals
    lower, upper = _plus_order_statistic_bounds(lower_candidates, upper_candidates, alpha=alpha)
    metadata: MetadataItems = (
        ("method", "cv_plus"),
        ("alpha", float(alpha)),
        ("num_folds", int(n_folds)),
        ("calibration_size_per_fold", int(n_per_fold)),
        ("coverage_guarantee", "1-2*alpha"),
        ("assumption_status", "exchangeable_assumed"),
    )
    return PredictionInterval(
        lower=lower,
        upper=upper,
        coverage=1.0 - alpha,
        method="cv_plus",
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Weighted conformal (covariate shift)
# ---------------------------------------------------------------------------


def weighted_conformal_quantile(
    *,
    scores: jax.Array,
    weights: jax.Array,
    test_weight: jax.Array | float,
    alpha: float,
) -> jax.Array:
    """Weighted step-CDF ``(1 - alpha)``-quantile per Tibshirani et al. 2019.

    Implements Eqs. (7)-(8) and (10) of Tibshirani, Foygel Barber, Candès & Ramdas
    (2019, NeurIPS, arXiv:1904.06019) by placing the test-point likelihood-ratio
    weight ``test_weight`` at ``+inf`` (with ``test_weight == +inf`` returning
    ``+inf`` per Lei & Candès 2021, Algorithm 1, Step 4), mapping zero-weight
    calibration entries to ``+inf``, rejecting ``+inf`` calibration weights, and
    returning ``+inf`` whenever calibration probability mass cannot reach
    ``1 - alpha``.

    Args:
        scores: 1-D array of nonconformity scores of shape ``(n,)``.
        weights: 1-D array of finite non-negative calibration likelihood-ratio
            weights of shape ``(n,)`` (``ValueError`` if concrete entries are
            negative or ``+inf``).
        test_weight: Non-negative scalar test-point likelihood-ratio weight
            ``w_{n+1}(x)`` placed at ``+inf`` (finite or ``+inf``).
        alpha: Static miscoverage level in ``(0, 1)`` (validated via
            :func:`ipcw_conformal_quantile`, raising ``ValueError`` outside
            ``(0, 1)`` and ``TypeError`` if ``bfloat16`` or traced).

    Returns:
        Scalar weighted quantile threshold (finite score, ``+inf``, or ``NaN``).
    """
    return ipcw_conformal_quantile(
        scores=scores,
        calibration_weights=weights,
        test_weight=test_weight,
        alpha=alpha,
    )


def weighted_split_conformal_intervals(
    *,
    calibration_scores: jax.Array,
    calibration_weights: jax.Array,
    predictions: jax.Array,
    test_weights: jax.Array | float,
    alpha: float,
) -> PredictionInterval:
    """Weighted split-conformal intervals using Tibshirani et al. (2019) quantiles.

    Args:
        calibration_scores: 1-D array of calibration nonconformity scores.
        calibration_weights: 1-D array of non-negative calibration weights.
        predictions: Test-point predictions of shape ``(n_test,)``.
        test_weights: Scalar test weight or 1-D per-test-point weight array of
            shape ``predictions.shape`` placed at ``+inf``.
        alpha: Miscoverage level in ``(0, 1)``.

    Returns:
        :class:`PredictionInterval` with bounds ``predictions ± threshold`` and
        metadata recording ``method="weighted_split_conformal"`` and
        ``assumption_status="weights_required"``.

    Raises:
        ValueError: When ``alpha`` lies outside ``(0, 1)`` or ``test_weights``
            cannot match ``predictions``.
    """
    if predictions.ndim != 1:
        raise ValueError(f"predictions must be a 1-D array; got shape {predictions.shape}.")
    dtype = jnp.result_type(
        calibration_scores, calibration_weights, predictions, test_weights, jnp.float32
    )
    preds = jnp.asarray(predictions, dtype=dtype)
    w_test_arr = jnp.asarray(test_weights, dtype=dtype)
    if w_test_arr.ndim == 0:
        threshold = weighted_conformal_quantile(
            scores=calibration_scores,
            weights=calibration_weights,
            alpha=alpha,
            test_weight=w_test_arr,
        )
    elif w_test_arr.ndim == 1 and w_test_arr.shape == preds.shape:
        threshold = jax.vmap(
            lambda w_t: weighted_conformal_quantile(
                scores=calibration_scores,
                weights=calibration_weights,
                alpha=alpha,
                test_weight=w_t,
            )
        )(w_test_arr)
    else:
        raise ValueError(
            f"test_weights must be a scalar or 1-D array matching predictions shape "
            f"{preds.shape}; got shape {w_test_arr.shape}."
        )
    metadata: MetadataItems = (
        ("method", "weighted_split_conformal"),
        ("score_type", "absolute_residual"),
        ("alpha", float(alpha)),
        ("calibration_size", int(calibration_scores.shape[0])),
        ("assumption_status", "weights_required"),
    )
    return PredictionInterval(
        lower=preds - threshold,
        upper=preds + threshold,
        coverage=1.0 - alpha,
        method="weighted_split_conformal",
        metadata=metadata,
    )


__all__ = [
    "cv_plus_intervals",
    "jackknife_plus_intervals",
    "weighted_conformal_quantile",
    "weighted_split_conformal_intervals",
]
