"""Conformal prediction subsystem.

* Score helpers (`scores`): :func:`absolute_residual_score`,
  :func:`cqr_score`, :func:`conformal_quantile`.
* Generic value object (`base`): :class:`ConformalScore`.
* Regression calibrators (`regression`):
  :class:`SplitConformalRegressor` / :class:`SplitConformalState`,
  :class:`ConformalizedQuantileRegressor` / :class:`CQRState`,
  :class:`GroupedSplitConformalRegressor` / :class:`GroupedSplitConformalState`.
* Classification scores and calibrator (`classification`):
  :func:`lac_score`, :func:`aps_score`, :func:`raps_score`,
  :func:`aps_prediction_set`,
  :class:`LACConformalClassifier` / :class:`LACConformalState`.
* Cross-conformal / weighted conformal (`advanced`):
  :func:`jackknife_plus_intervals`, :func:`cv_plus_intervals`,
  :func:`weighted_conformal_quantile`,
  :func:`weighted_split_conformal_intervals`.
* Time-series conformal (`time_series`):
  :class:`EnbPIState` + :func:`enbpi_update` / :func:`enbpi_predict`,
  :class:`AdaptiveConformalState` + :func:`aci_update` /
  :func:`aci_metadata`.
* Field / function-space conformal (`fields`):
  :func:`field_l2_score`, :func:`field_linf_score`, :func:`field_h1_score`,
  :class:`FieldSplitConformalRegressor` / :class:`FieldSplitConformalState`.
* Risk control (`risk_control`):
  :class:`RiskControlConfig`, :class:`RiskControllerState`,
  :func:`hoeffding_upper_bound`, :func:`select_threshold_rcps`,
  :func:`select_threshold_crc`, :func:`bootstrap_threshold_ci`.
* Group guards (`guards`):
  :class:`GroupSizes`, :class:`UnderfilledGroupError`,
  :class:`UncalibratedGroupError`, :func:`measure_group_sizes`,
  :func:`require_calibratable_groups`, :func:`require_calibrated_groups`.
* Exchangeability diagnostic (`exchangeability`):
  :class:`ExchangeabilityReport`, :func:`check_exchangeability`,
  :func:`ks_two_sample_pvalue`.

The calibrators return :class:`opifex.uncertainty.types.PredictionInterval` (regression,
fields, time series, cross-conformal) and
:class:`opifex.uncertainty.types.PredictionSet` (classification). Both are defined in
``opifex.uncertainty.types`` with the rest of the predictive value objects and re-exported
here, so a caller annotating a function that wraps a calibrator can import the return type
from the module that returns it.
"""

from __future__ import annotations

from opifex.uncertainty.conformal.advanced import (
    boltzmann_log_density_ratios,
    CrossConformalizedQuantileRegressor,
    CrossCQRState,
    cv_plus_cqr_intervals,
    cv_plus_intervals,
    feedback_covariate_shift_intervals,
    feedback_covariate_shift_weights,
    jackknife_plus_intervals,
    weighted_conformal_quantile,
    weighted_split_conformal_intervals,
)
from opifex.uncertainty.conformal.base import ConformalScore
from opifex.uncertainty.conformal.classification import (
    aps_prediction_set,
    aps_score,
    lac_score,
    LACConformalClassifier,
    LACConformalState,
    raps_score,
)
from opifex.uncertainty.conformal.exchangeability import (
    check_exchangeability,
    ExchangeabilityReport,
    ks_two_sample_pvalue,
)
from opifex.uncertainty.conformal.fields import (
    field_h1_score,
    field_l2_score,
    field_linf_score,
    FieldSplitConformalRegressor,
    FieldSplitConformalState,
)
from opifex.uncertainty.conformal.guards import (
    GroupSizes,
    measure_group_sizes,
    NAMED_GROUP_LIMIT,
    require_calibratable_groups,
    require_calibrated_groups,
    UncalibratedGroupError,
    UnderfilledGroupError,
)
from opifex.uncertainty.conformal.regression import (
    CensoredConformalState,
    CensoredSplitConformalRegressor,
    CensoringSide,
    ConformalizedQuantileRegressor,
    CQRState,
    GroupedConformalizedQuantileRegressor,
    GroupedCQRState,
    GroupedSplitConformalRegressor,
    GroupedSplitConformalState,
    SplitConformalRegressor,
    SplitConformalState,
)
from opifex.uncertainty.conformal.risk_control import (
    bootstrap_threshold_ci,
    hoeffding_upper_bound,
    RCPSBound,
    RiskControlConfig,
    RiskControllerState,
    select_threshold_crc,
    select_threshold_rcps,
)
from opifex.uncertainty.conformal.scores import (
    absolute_residual_score,
    conformal_quantile,
    cqr_score,
    effective_sample_size,
    ipcw_conformal_quantile,
    minimum_calibration_size,
    signed_lower_residual_score,
)
from opifex.uncertainty.conformal.selection import (
    conformal_fdr_selection,
    ConformalSelectionResult,
    jomi_fdr_deferred_lower_bound,
    jomi_post_selection_lower_bound,
    NullProportionRegime,
)
from opifex.uncertainty.conformal.time_series import (
    aci_metadata,
    aci_update,
    AdaptiveConformalState,
    conformal_pid_init,
    conformal_pid_predict,
    conformal_pid_update,
    ConformalPIDState,
    dtaci_init,
    dtaci_update,
    DtACIState,
    enbpi_predict,
    enbpi_update,
    EnbPIState,
)
from opifex.uncertainty.types import PredictionInterval, PredictionSet


__all__ = [
    "NAMED_GROUP_LIMIT",
    "AdaptiveConformalState",
    "CQRState",
    "CensoredConformalState",
    "CensoredSplitConformalRegressor",
    "CensoringSide",
    "ConformalPIDState",
    "ConformalScore",
    "ConformalSelectionResult",
    "ConformalizedQuantileRegressor",
    "CrossCQRState",
    "CrossConformalizedQuantileRegressor",
    "DtACIState",
    "EnbPIState",
    "ExchangeabilityReport",
    "FieldSplitConformalRegressor",
    "FieldSplitConformalState",
    "GroupSizes",
    "GroupedCQRState",
    "GroupedConformalizedQuantileRegressor",
    "GroupedSplitConformalRegressor",
    "GroupedSplitConformalState",
    "LACConformalClassifier",
    "LACConformalState",
    "NullProportionRegime",
    "PredictionInterval",
    "PredictionSet",
    "RCPSBound",
    "RiskControlConfig",
    "RiskControllerState",
    "SplitConformalRegressor",
    "SplitConformalState",
    "UncalibratedGroupError",
    "UnderfilledGroupError",
    "absolute_residual_score",
    "aci_metadata",
    "aci_update",
    "aps_prediction_set",
    "aps_score",
    "boltzmann_log_density_ratios",
    "bootstrap_threshold_ci",
    "check_exchangeability",
    "conformal_fdr_selection",
    "conformal_pid_init",
    "conformal_pid_predict",
    "conformal_pid_update",
    "conformal_quantile",
    "cqr_score",
    "cv_plus_cqr_intervals",
    "cv_plus_intervals",
    "dtaci_init",
    "dtaci_update",
    "effective_sample_size",
    "enbpi_predict",
    "enbpi_update",
    "feedback_covariate_shift_intervals",
    "feedback_covariate_shift_weights",
    "field_h1_score",
    "field_l2_score",
    "field_linf_score",
    "hoeffding_upper_bound",
    "ipcw_conformal_quantile",
    "jackknife_plus_intervals",
    "jomi_fdr_deferred_lower_bound",
    "jomi_post_selection_lower_bound",
    "ks_two_sample_pvalue",
    "lac_score",
    "measure_group_sizes",
    "minimum_calibration_size",
    "raps_score",
    "require_calibratable_groups",
    "require_calibrated_groups",
    "select_threshold_crc",
    "select_threshold_rcps",
    "signed_lower_residual_score",
    "weighted_conformal_quantile",
    "weighted_split_conformal_intervals",
]
