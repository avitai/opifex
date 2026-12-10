"""Scaled Unscented Kalman Filter (UKF) primitives in pure JAX.

Implements the scaled unscented transform prediction (:func:`ukf_predict`) and
measurement update (:func:`ukf_update`) for nonlinear state-space models with
additive Gaussian process and observation noise.

Defaults to ``alpha=1.0, beta=2.0, kappa=0.0`` (strictly positive covariance
weights avoiding the ``float32`` catastrophic cancellation of ``alpha=1e-3``
while preserving exact second and fourth Gaussian moments), uses Cholesky +
``solve_triangular`` for innovation solves, and updates the posterior covariance
via the Joseph-analog positive-semidefinite form
``sum_i W_c^{(i)} (dx_i - K dy_i)(dx_i - K dy_i)^T + K R K^T``.

References:
    * Wan, E. A., & van der Merwe, R. (2000). "The unscented Kalman filter for
      nonlinear estimation." *Proc. IEEE AS-SPCC*, 153-158.
    * Särkkä, S. (2013). *Bayesian Filtering and Smoothing*, Algorithm 5.14 (Ch. 5.5).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp


if TYPE_CHECKING:
    from collections.abc import Callable


def _sigma_points_and_weights(
    mean: jax.Array,
    cov: jax.Array,
    *,
    alpha: float,
    beta: float,
    kappa: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Construct ``2n + 1`` scaled unscented sigma points and mean/covariance weights."""
    state_dim = mean.shape[0]
    if alpha <= 0.0:
        msg = f"alpha must be strictly positive, got {alpha}"
        raise ValueError(msg)
    lam = (alpha**2) * (state_dim + kappa) - state_dim
    scale_denom = state_dim + lam
    if scale_denom <= 0.0:
        msg = f"state_dim + lambda must be positive, got {scale_denom}"
        raise ValueError(msg)

    dtype = mean.dtype
    gamma = jnp.sqrt(jnp.asarray(scale_denom, dtype=dtype))
    chol = jnp.linalg.cholesky(0.5 * (cov + cov.T))
    offsets = gamma * chol.T  # rows are gamma * L_{:, i}, shape (n, n)
    sigma_points = jnp.concatenate(
        [mean[None, :], mean[None, :] + offsets, mean[None, :] - offsets],
        axis=0,
    )

    tail_weight = 0.5 / scale_denom
    w_mean = jnp.full((2 * state_dim + 1,), tail_weight, dtype=dtype)
    w_cov = jnp.full((2 * state_dim + 1,), tail_weight, dtype=dtype)
    w_mean = w_mean.at[0].set(lam / scale_denom)
    w_cov = w_cov.at[0].set(lam / scale_denom + (1.0 - alpha**2 + beta))
    return sigma_points, w_mean, w_cov


def ukf_predict(
    *,
    mean: jax.Array,
    cov: jax.Array,
    dynamics_fn: Callable[[jax.Array], jax.Array],
    process_noise: jax.Array,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Scaled Unscented Kalman Filter prediction step.

    Propagates ``2n + 1`` sigma points through ``dynamics_fn`` via ``jax.vmap`` and
    accumulates the predicted mean and symmetric covariance ``P_- + Q``.

    Args:
        mean: Prior state mean of shape ``(state_dim,)``.
        cov: Prior symmetric positive-definite covariance of shape ``(state_dim, state_dim)``.
        dynamics_fn: State transition function ``(state_dim,) -> (state_dim,)``.
        process_noise: Additive process-noise covariance ``Q`` of shape
            ``(state_dim, state_dim)`` or 1D diagonal ``(state_dim,)``.
        alpha: Sigma-point spread scaling parameter (``alpha > 0``, default ``1.0``).
        beta: Higher-order distribution parameter (``2.0`` is optimal for Gaussians).
        kappa: Secondary scaling parameter (default ``0.0``).

    Returns:
        Predicted ``(mean, cov)`` tuple.
    """
    sigma_points, w_mean, w_cov = _sigma_points_and_weights(
        mean, cov, alpha=alpha, beta=beta, kappa=kappa
    )
    propagated = jax.vmap(dynamics_fn)(sigma_points)  # (2n + 1, n)
    pred_mean = jnp.einsum("i,ij->j", w_mean, propagated)
    centered = propagated - pred_mean[None, :]
    q_mat = jnp.diag(process_noise) if process_noise.ndim == 1 else process_noise
    pred_cov = jnp.einsum("i,ij,ik->jk", w_cov, centered, centered) + q_mat
    return pred_mean, 0.5 * (pred_cov + pred_cov.T)


def ukf_update(
    *,
    mean: jax.Array,
    cov: jax.Array,
    observation: jax.Array,
    observation_fn: Callable[[jax.Array], jax.Array],
    observation_cov: jax.Array,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Scaled Unscented Kalman Filter measurement update step.

    Propagates ``2n + 1`` sigma points through ``observation_fn``, computes the
    innovation covariance ``S`` and state-observation cross-covariance ``C_xy``,
    solves for the Kalman gain ``K`` via Cholesky + ``solve_triangular``, and
    updates the posterior covariance with the Joseph-analog PSD form
    ``sum_i W_c^{(i)} (dx_i - K dy_i)(dx_i - K dy_i)^T + K R K^T``.

    Args:
        mean: Predicted state mean of shape ``(state_dim,)``.
        cov: Predicted symmetric positive-definite covariance of shape
            ``(state_dim, state_dim)``.
        observation: Observed measurement ``y`` of shape ``(obs_dim,)``.
        observation_fn: Observation function ``(state_dim,) -> (obs_dim,)``.
        observation_cov: Additive observation-noise covariance ``R`` of shape
            ``(obs_dim, obs_dim)`` or 1D positive diagonal ``(obs_dim,)``.
        alpha: Sigma-point spread scaling parameter (``alpha > 0``, default ``1.0``).
        beta: Higher-order distribution parameter (``2.0`` is optimal for Gaussians).
        kappa: Secondary scaling parameter (default ``0.0``).

    Returns:
        Posterior ``(mean, cov)`` tuple.
    """
    sigma_points, w_mean, w_cov = _sigma_points_and_weights(
        mean, cov, alpha=alpha, beta=beta, kappa=kappa
    )
    obs_sigma = jax.vmap(observation_fn)(sigma_points)  # (2n + 1, k)
    obs_mean = jnp.einsum("i,ij->j", w_mean, obs_sigma)

    dx = sigma_points - mean[None, :]  # (2n + 1, n)
    dy = obs_sigma - obs_mean[None, :]  # (2n + 1, k)
    r_mat = jnp.diag(observation_cov) if observation_cov.ndim == 1 else observation_cov
    innov_cov = jnp.einsum("i,ij,ik->jk", w_cov, dy, dy) + r_mat
    innov_cov = 0.5 * (innov_cov + innov_cov.T)
    cross_cov = jnp.einsum("i,ij,ik->jk", w_cov, dx, dy)  # (n, k)

    chol_s = jnp.linalg.cholesky(innov_cov)
    gain = jax.scipy.linalg.cho_solve((chol_s, True), cross_cov.T).T  # (n, k)
    post_mean = mean + gain @ (observation - obs_mean)

    # Joseph-analog PSD covariance update (algebraically identical to P - K S K^T
    # while preserving positive-semidefiniteness for small R in float32).
    residuals = dx - dy @ gain.T  # (2n + 1, n)
    k_r_kt = (
        (gain * observation_cov[None, :]) @ gain.T
        if observation_cov.ndim == 1
        else gain @ observation_cov @ gain.T
    )
    post_cov = jnp.einsum("i,ij,ik->jk", w_cov, residuals, residuals) + k_r_kt
    return post_mean, 0.5 * (post_cov + post_cov.T)


__all__ = ["ukf_predict", "ukf_update"]
