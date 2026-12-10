"""State-space math primitives for opifex Kalman filtering and smoothing.

Provides the math layer for :mod:`opifex.uncertainty.assimilation`. Pure JAX;
no NNX imports.

Algorithms here are JAX-native and cite the published papers listed
below.

References:
----------
* Kalman 1960 — *A New Approach to Linear Filtering and Prediction Problems*.
* Rauch, Tung, Striebel 1965 — *Maximum Likelihood Estimates of Linear
  Dynamic Systems*, AIAA J.
* Särkkä 2013 — *Bayesian Filtering and Smoothing*.
* Pförtner, Wenger, Cockayne, Hennig arXiv:2405.08971 — *Compute-Aware
  Kalman Filtering and Smoothing* (primary CAKF/CAKS reference).
"""

from __future__ import annotations

from opifex.uncertainty.statespace._uq_capabilities import STATESPACE_CAPABILITIES
from opifex.uncertainty.statespace.cakf import (
    cakf_filter,
    cakf_predict,
    cakf_smooth,
    cakf_step,
    cakf_truncate,
    cakf_update,
    LowRankDowndatedMatrix,
)
from opifex.uncertainty.statespace.diagonal_ek1 import diagonal_ek1_step
from opifex.uncertainty.statespace.ensemble import enkf_update, etkf_update
from opifex.uncertainty.statespace.kalman import (
    kalman_filter,
    kalman_log_likelihood,
    kalman_predict,
    kalman_smoother,
    kalman_update,
)
from opifex.uncertainty.statespace.kernels import (
    cosine_kernel,
    matern12_kernel,
    matern32_kernel,
    matern52_kernel,
    matern72_kernel,
    periodic_kernel,
    quasi_periodic_matern12_kernel,
    StateSpaceKernel,
)
from opifex.uncertainty.statespace.lti_sde import (
    discretize_lti_sde,
    process_noise_covariance,
    state_transition_matrix,
)
from opifex.uncertainty.statespace.parallel import (
    kalman_filter_parallel,
    kalman_smoother_parallel,
)
from opifex.uncertainty.statespace.sqrt_kalman import (
    sqrt_kalman_predict,
    sqrt_kalman_update,
)
from opifex.uncertainty.statespace.unscented import ukf_predict, ukf_update


__all__ = [
    "STATESPACE_CAPABILITIES",
    "LowRankDowndatedMatrix",
    "StateSpaceKernel",
    "cakf_filter",
    "cakf_predict",
    "cakf_smooth",
    "cakf_step",
    "cakf_truncate",
    "cakf_update",
    "cosine_kernel",
    "diagonal_ek1_step",
    "discretize_lti_sde",
    "enkf_update",
    "etkf_update",
    "kalman_filter",
    "kalman_filter_parallel",
    "kalman_log_likelihood",
    "kalman_predict",
    "kalman_smoother",
    "kalman_smoother_parallel",
    "kalman_update",
    "matern12_kernel",
    "matern32_kernel",
    "matern52_kernel",
    "matern72_kernel",
    "periodic_kernel",
    "process_noise_covariance",
    "quasi_periodic_matern12_kernel",
    "sqrt_kalman_predict",
    "sqrt_kalman_update",
    "state_transition_matrix",
    "ukf_predict",
    "ukf_update",
]
