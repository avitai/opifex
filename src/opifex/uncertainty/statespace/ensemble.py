"""Ensemble Kalman data assimilation primitives (EnKF and ETKF) in pure JAX.

Provides stochastic perturbed-observation EnKF (:func:`enkf_update`) and
deterministic symmetric square-root Ensemble Transform Kalman Filter
(:func:`etkf_update`) operating in ``min(M, k)`` space via static Woodbury
dispatch, supporting both dense ``(k, k)`` and diagonal ``(k,)`` observation
error covariances, with division-free Daleckii-Krein custom JVP rules so
reverse- and forward-mode differentiation remain exact even on degenerate
ensemble spectra.

References:
    * Burgers, G., van Leeuwen, P. J., & Evensen, G. (1998). "Analysis scheme in the
      ensemble Kalman filter." *Mon. Wea. Rev.* 126(6), 1719-1724.
    * Bishop, C. H., Etherton, B. J., & Majumdar, S. J. (2001). "Adaptive sampling with
      the ensemble transform Kalman filter. Part I: Theoretical aspects." *Mon. Wea. Rev.*
      129(3), 420-436.
    * Hunt, B. R., Kostelich, E. J., & Szunyogh, I. (2007). "Efficient data assimilation
      for spatiotemporal chaos: A local ensemble transform Kalman filter." *Physica D*
      230(1-2), 112-126.
    * Sakov, P., & Oke, P. R. (2008). "Implications of the form of the ensemble
      transformation in the ensemble square root filters." *Mon. Wea. Rev.* 136(3), 1042-1053.
    * Daleckii, Yu. L., & Krein, S. G. (1956). "Integration and differentiation of
      functions of Hermitian operators and applications to the theory of perturbations."
      *Voronezh. Gos. Univ. Trudy Sem. Funkcional. Anal.* 1, 81-105.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import core as jax_core
from substrax.math import safe_root


_HIGHEST = jax.lax.Precision.HIGHEST


def _matmul(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """Matrix multiplication at highest available precision (no TF32 truncation)."""
    return jnp.matmul(lhs, rhs, precision=_HIGHEST)


@jax.custom_jvp
def _spd_inv_sqrt(mat: jax.Array) -> jax.Array:
    """Compute symmetric inverse square root ``mat^{-1/2}`` for SPD ``mat``."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = jnp.linalg.eigh(sym)
    inv_sqrt_w = jax.lax.rsqrt(eigvals)
    return _matmul(eigvecs * inv_sqrt_w[None, :], eigvecs.T)


def _spd_inv_sqrt_jvp(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Division-free Daleckii-Krein JVP for ``f(lambda) = lambda^{-1/2}``.

    For all ``lambda_i, lambda_j > 0`` (including ``lambda_i == lambda_j``):
    ``f[lambda_i, lambda_j] = -1 / (sqrt(lambda_i * lambda_j) * (sqrt(lambda_i) + sqrt(lambda_j)))``
    has no eigenvalue-gap denominator.
    """
    (mat,) = primals
    (dmat,) = tangents
    sym = 0.5 * (mat + mat.T)
    dsym = 0.5 * (dmat + dmat.T)
    eigvals, eigvecs = jnp.linalg.eigh(sym)
    sqrt_w = jnp.sqrt(eigvals)
    inv_sqrt_w = 1.0 / sqrt_w
    primal_out = _matmul(eigvecs * inv_sqrt_w[None, :], eigvecs.T)

    loewner = -1.0 / ((sqrt_w[:, None] * sqrt_w[None, :]) * (sqrt_w[:, None] + sqrt_w[None, :]))
    d_eig = _matmul(_matmul(eigvecs.T, dsym), eigvecs)
    tangent_out = _matmul(_matmul(eigvecs, loewner * d_eig), eigvecs.T)
    return primal_out, tangent_out


_spd_inv_sqrt.defjvp(_spd_inv_sqrt_jvp)


@jax.custom_jvp
def _sakov_oke_phi(gram: jax.Array) -> jax.Array:
    """Compute ``phi(gram)`` for PSD ``gram = C C^T`` with ``phi(s) = 1 / (r * (1 + r))``.

    Here ``r = sqrt(1 + max(s, 0))`` so ``(I + C^T C)^{-1/2} = I - C^T phi(C C^T) C``
    without ever forming or factorizing the ``M x M`` matrix when ``k < M``.
    """
    sym = 0.5 * (gram + gram.T)
    eigvals, eigvecs = jnp.linalg.eigh(sym)
    r = jnp.sqrt(1.0 + jnp.maximum(eigvals, 0.0))
    phi_w = 1.0 / (r * (1.0 + r))
    return _matmul(eigvecs * phi_w[None, :], eigvecs.T)


def _sakov_oke_phi_jvp(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Division-free Daleckii-Krein JVP for ``phi(s) = 1 / (r * (1 + r))``, ``r = sqrt(1 + s)``.

    Algebraic cancellation of ``(r_i - r_j)`` gives the smooth divided difference
    ``phi[s_i, s_j] = -(1 + r_i + r_j) / (r_i * r_j * (1 + r_i) * (1 + r_j) * (r_i + r_j))``,
    exact at ``s_i == s_j == 0`` (``phi'(0) = -3/8``) with zero division by ``s_i - s_j``.
    """
    (gram,) = primals
    (dgram,) = tangents
    sym = 0.5 * (gram + gram.T)
    dsym = 0.5 * (dgram + dgram.T)
    eigvals, eigvecs = jnp.linalg.eigh(sym)
    r = jnp.sqrt(1.0 + jnp.maximum(eigvals, 0.0))
    phi_w = 1.0 / (r * (1.0 + r))
    primal_out = _matmul(eigvecs * phi_w[None, :], eigvecs.T)

    ri = r[:, None]
    rj = r[None, :]
    loewner = -(1.0 + ri + rj) / (ri * rj * (1.0 + ri) * (1.0 + rj) * (ri + rj))
    d_eig = _matmul(_matmul(eigvecs.T, dsym), eigvecs)
    tangent_out = _matmul(_matmul(eigvecs, loewner * d_eig), eigvecs.T)
    return primal_out, tangent_out


_sakov_oke_phi.defjvp(_sakov_oke_phi_jvp)


def _apply_observation_operator(
    ensemble: jax.Array,
    *,
    observation_matrix: jax.Array | None,
    observation_fn: Callable[[jax.Array], jax.Array] | None,
) -> jax.Array:
    """Evaluate a linear matrix or nonlinear callable observation operator on ``(M, n)``."""
    if (observation_matrix is None) == (observation_fn is None):
        msg = "Exactly one of observation_matrix or observation_fn must be provided"
        raise ValueError(msg)
    if observation_matrix is not None:
        return _matmul(ensemble, observation_matrix.T)
    if observation_fn is None:
        msg = "observation_fn must be provided when observation_matrix is None"
        raise ValueError(msg)
    return jax.vmap(observation_fn)(ensemble)


def _validate_inputs(
    ensemble: jax.Array,
    observation: jax.Array,
    observation_cov: jax.Array,
    inflation: float | jax.Array,
    caller: str,
    observation_weights: jax.Array | None = None,
) -> None:
    """Validate ensemble member count, observation_cov, weights, and inflation factor."""
    num_members = ensemble.shape[0]
    if num_members < 2:
        msg = f"{caller} requires at least 2 ensemble members, got {num_members}"
        raise ValueError(msg)
    obs_dim = observation.shape[0]
    if observation_cov.ndim == 1:
        if observation_cov.shape != (obs_dim,):
            msg = (
                f"1D diagonal observation_cov must have shape ({obs_dim},), "
                f"got {observation_cov.shape}"
            )
            raise ValueError(msg)
    elif observation_cov.ndim == 2:
        if observation_cov.shape != (obs_dim, obs_dim):
            msg = (
                f"2D observation_cov must have shape ({obs_dim}, {obs_dim}), "
                f"got {observation_cov.shape}"
            )
            raise ValueError(msg)
    else:
        msg = f"observation_cov must be 1D (diagonal) or 2D (dense), got {observation_cov.ndim}D"
        raise ValueError(msg)
    if observation_weights is not None:
        if observation_weights.shape != (obs_dim,):
            msg = (
                f"observation_weights must have shape ({obs_dim},), got {observation_weights.shape}"
            )
            raise ValueError(msg)
        if not isinstance(observation_weights, jax_core.Tracer) and bool(
            jnp.any(observation_weights < 0.0)
        ):
            msg = "observation_weights must be non-negative"
            raise ValueError(msg)
    if not isinstance(inflation, jax_core.Tracer) and float(inflation) <= 0.0:
        msg = f"inflation must be strictly positive, got {inflation}"
        raise ValueError(msg)


def _inflate_ensemble(
    ensemble: jax.Array,
    inflation: float | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(prior_mean, inflated_anomalies, inflated_ensemble)`` for ``(M, n)``."""
    prior_mean = jnp.mean(ensemble, axis=0)
    scale = jnp.sqrt(jnp.asarray(inflation, dtype=ensemble.dtype))
    anomalies = scale * (ensemble - prior_mean)
    return prior_mean, anomalies, prior_mean + anomalies


def _sanitize_observation(
    observation: jax.Array,
    observation_weights: jax.Array | None,
) -> jax.Array:
    """Neutralize non-finite observations at zero-weighted slots before arithmetic."""
    if observation_weights is None:
        return observation
    drop = (observation_weights <= 0.0) & ~jnp.isfinite(observation)
    return jnp.where(drop, jnp.zeros_like(observation), observation)


def _whiten_obs(
    observation_cov: jax.Array,
    y_anomalies: jax.Array,
    rhs: jax.Array,
    *,
    observation_weights: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Apply ``L^{-1} W^{1/2}`` to ``y_anomalies.T`` ``(k, M)`` and ``rhs`` ``(k,)`` or ``(k, M)``.

    Applying ``W^{1/2}`` *before* ``L^{-1}`` yields the symmetric R-localized precision
    ``(L^{-1} W^{1/2})^T (L^{-1} W^{1/2}) = W^{1/2} R^{-1} W^{1/2}`` for both 1D diagonal
    and 2D dense SPD ``R`` (Hunt, Kostelich & Szunyogh 2007).
    """
    y_t = y_anomalies.T
    rhs_scaled = rhs
    if observation_weights is not None:
        sqrt_w = safe_root(jnp.maximum(observation_weights.astype(y_t.dtype), 0.0))
        y_t = y_t * sqrt_w[:, None]
        rhs_scaled = rhs * sqrt_w if rhs.ndim == 1 else rhs * sqrt_w[:, None]

    if observation_cov.ndim == 1:
        inv_sqrt_r = jax.lax.rsqrt(observation_cov)
        rhs_white = (
            rhs_scaled * inv_sqrt_r if rhs_scaled.ndim == 1 else rhs_scaled * inv_sqrt_r[:, None]
        )
        return y_t * inv_sqrt_r[:, None], rhs_white
    chol_r = jnp.linalg.cholesky(0.5 * (observation_cov + observation_cov.T))
    whitened_y = jax.scipy.linalg.solve_triangular(chol_r, y_t, lower=True)
    whitened_rhs = jax.scipy.linalg.solve_triangular(chol_r, rhs_scaled, lower=True)
    return whitened_y, whitened_rhs


def enkf_update(
    *,
    ensemble: jax.Array,
    observation: jax.Array,
    observation_cov: jax.Array,
    key: jax.Array,
    observation_matrix: jax.Array | None = None,
    observation_fn: Callable[[jax.Array], jax.Array] | None = None,
    observation_weights: jax.Array | None = None,
    inflation: float | jax.Array = 1.0,
) -> jax.Array:
    """Stochastic perturbed-observation Ensemble Kalman Filter analysis update.

    Implements Burgers, van Leeuwen, & Evensen (1998) with centered observation
    perturbations and unbiased ``M - 1`` sample covariance scaling. Automatically
    dispatches to ``min(M, k)`` Cholesky space via the Woodbury identity and
    supports both dense ``(k, k)`` and 1D diagonal ``(k,)`` observation error
    covariances plus optional symmetric R-localization ``observation_weights``
    ``W^{1/2} R^{-1} W^{1/2}``.

    Args:
        ensemble: Forecast ensemble of shape ``(num_members, state_dim)`` with
            ``num_members >= 2``.
        observation: Measurement vector ``y`` of shape ``(obs_dim,)``.
        observation_cov: Observation-noise covariance ``R``, either 2D dense
            SPD ``(obs_dim, obs_dim)`` or 1D positive diagonal ``(obs_dim,)``.
        key: Explicit JAX PRNG key used to sample observation perturbations.
        observation_matrix: Optional linear observation matrix ``H`` of shape
            ``(obs_dim, state_dim)``. Mutually exclusive with ``observation_fn``.
        observation_fn: Optional nonlinear observation map ``(state_dim,) -> (obs_dim,)``
            evaluated across ensemble members with ``jax.vmap``. Mutually exclusive with
            ``observation_matrix``.
        observation_weights: Optional non-negative localization or masking weights
            of shape ``(obs_dim,)`` scaling observation precision as
            ``W^{1/2} R^{-1} W^{1/2}``; zero weights exclude missing/``NaN`` slots
            safely without poisoning gradients.
        inflation: Multiplicative prior covariance inflation factor ``rho > 0``.

    Returns:
        Analysis ensemble of shape ``(num_members, state_dim)``.
    """
    _validate_inputs(
        ensemble,
        observation,
        observation_cov,
        inflation,
        "EnKF",
        observation_weights=observation_weights,
    )
    num_members = ensemble.shape[0]
    obs_dim = observation.shape[0]
    dtype = ensemble.dtype

    _, x_anomalies, inflated = _inflate_ensemble(ensemble, inflation)
    obs_pred = _apply_observation_operator(
        inflated,
        observation_matrix=observation_matrix,
        observation_fn=observation_fn,
    )
    obs_mean = jnp.mean(obs_pred, axis=0)
    y_anomalies = obs_pred - obs_mean  # (M, k)

    # Sample centered standard normal perturbations in whitened observation space:
    # R^{-1/2} (y + R^{1/2} eps - obs_pred) = R^{-1/2} (y - obs_pred) + eps_centered.
    std_noise = jax.random.normal(key, (num_members, obs_dim), dtype=dtype)
    centered_std_noise = std_noise - jnp.mean(std_noise, axis=0)

    obs_clean = _sanitize_observation(observation, observation_weights)
    raw_innov = (obs_clean[None, :] - obs_pred).T  # (k, M)
    whitened_y, whitened_raw_innov = _whiten_obs(
        observation_cov,
        y_anomalies,
        raw_innov,
        observation_weights=observation_weights,
    )
    whitened_innov = whitened_raw_innov + centered_std_noise.T  # (k, M)

    inv_sqrt_denom = jax.lax.rsqrt(jnp.asarray(num_members - 1, dtype=dtype))
    c_mat = whitened_y * inv_sqrt_denom  # (k, M)

    # Compute update in min(M, k) Cholesky space without forming (M, M) when k <= M.
    if num_members < obs_dim:
        gram_m = jnp.eye(num_members, dtype=dtype) + _matmul(c_mat.T, c_mat)
        chol_m = jnp.linalg.cholesky(0.5 * (gram_m + gram_m.T))
        solved_m = jax.scipy.linalg.cho_solve((chol_m, True), _matmul(c_mat.T, whitened_innov))
        weights = (solved_m * inv_sqrt_denom).T  # (M, M)
        return inflated + _matmul(weights, x_anomalies)

    gram_k = jnp.eye(obs_dim, dtype=dtype) + _matmul(c_mat, c_mat.T)
    chol_k = jnp.linalg.cholesky(0.5 * (gram_k + gram_k.T))
    solved_k = jax.scipy.linalg.cho_solve((chol_k, True), whitened_innov)  # (k, M)
    cross_cov_white = _matmul(c_mat * inv_sqrt_denom, x_anomalies)  # (k, n)
    return inflated + _matmul(solved_k.T, cross_cov_white)


def etkf_update(
    *,
    ensemble: jax.Array,
    observation: jax.Array,
    observation_cov: jax.Array,
    observation_matrix: jax.Array | None = None,
    observation_fn: Callable[[jax.Array], jax.Array] | None = None,
    observation_weights: jax.Array | None = None,
    inflation: float | jax.Array = 1.0,
) -> jax.Array:
    """Deterministic symmetric square-root Ensemble Transform Kalman Filter update.

    Implements Hunt, Kostelich, & Szunyogh (2007) and Sakov & Oke (2008) in
    ``min(M, k)`` space using division-free Daleckii-Krein custom JVP rules so
    both primal values and gradients remain exact even when ``k < M`` produces
    degenerate unit eigenvalues. Supports optional symmetric R-localization
    ``observation_weights`` (``W^{1/2} R^{-1} W^{1/2}``) for local LETKF updates
    and masked/missing observations under ``jax.vmap`` and ``jax.grad``.

    Args:
        ensemble: Forecast ensemble of shape ``(num_members, state_dim)`` with
            ``num_members >= 2``.
        observation: Measurement vector ``y`` of shape ``(obs_dim,)``.
        observation_cov: Observation-noise covariance ``R``, either 2D dense
            SPD ``(obs_dim, obs_dim)`` or 1D positive diagonal ``(obs_dim,)``.
        observation_matrix: Optional linear observation matrix ``H`` of shape
            ``(obs_dim, state_dim)``. Mutually exclusive with ``observation_fn``.
        observation_fn: Optional nonlinear observation map ``(state_dim,) -> (obs_dim,)``
            evaluated across ensemble members with ``jax.vmap``. Mutually exclusive with
            ``observation_matrix``.
        observation_weights: Optional non-negative localization or masking weights
            of shape ``(obs_dim,)`` scaling observation precision as
            ``W^{1/2} R^{-1} W^{1/2}``; zero weights exclude missing/``NaN`` slots
            safely without poisoning gradients.
        inflation: Multiplicative prior covariance inflation factor ``rho > 0``.

    Returns:
        Analysis ensemble of shape ``(num_members, state_dim)``.
    """
    _validate_inputs(
        ensemble,
        observation,
        observation_cov,
        inflation,
        "ETKF",
        observation_weights=observation_weights,
    )
    num_members = ensemble.shape[0]
    obs_dim = observation.shape[0]
    dtype = ensemble.dtype

    prior_mean, x_anomalies, inflated = _inflate_ensemble(ensemble, inflation)
    obs_pred = _apply_observation_operator(
        inflated,
        observation_matrix=observation_matrix,
        observation_fn=observation_fn,
    )
    obs_mean = jnp.mean(obs_pred, axis=0)
    y_anomalies = obs_pred - obs_mean  # (M, k)

    obs_clean = _sanitize_observation(observation, observation_weights)
    whitened_y, whitened_innov = _whiten_obs(
        observation_cov,
        y_anomalies,
        obs_clean - obs_mean,
        observation_weights=observation_weights,
    )
    inv_sqrt_denom = jax.lax.rsqrt(jnp.asarray(num_members - 1, dtype=dtype))
    c_mat = whitened_y * inv_sqrt_denom  # (k, M)

    if obs_dim < num_members:
        # Rank-k Sakov-Oke / Woodbury formulation: O(k^3 + k M n), never forms M x M.
        gram_k = _matmul(c_mat, c_mat.T)  # (k, k) PSD
        chol_b = jnp.linalg.cholesky(jnp.eye(obs_dim, dtype=dtype) + 0.5 * (gram_k + gram_k.T))
        solved_k = jax.scipy.linalg.cho_solve((chol_b, True), whitened_innov)  # (k,)
        mean_weights = _matmul(c_mat.T, solved_k) * inv_sqrt_denom  # (M,)
        post_mean = prior_mean + _matmul(x_anomalies.T, mean_weights)

        phi_k = _sakov_oke_phi(gram_k)  # (k, k)
        proj_x = _matmul(c_mat, x_anomalies)  # (k, n)
        post_anomalies = x_anomalies - _matmul(c_mat.T, _matmul(phi_k, proj_x))
        return post_mean[None, :] + post_anomalies

    # Ensemble-space M <= k formulation: Cholesky mean solve + Daleckii-Krein inv_sqrt.
    gram_m = jnp.eye(num_members, dtype=dtype) + _matmul(c_mat.T, c_mat)
    chol_a = jnp.linalg.cholesky(0.5 * (gram_m + gram_m.T))
    rhs_m = _matmul(c_mat.T, whitened_innov)  # (M,)
    mean_weights = jax.scipy.linalg.cho_solve((chol_a, True), rhs_m) * inv_sqrt_denom
    post_mean = prior_mean + _matmul(x_anomalies.T, mean_weights)

    transform = _spd_inv_sqrt(gram_m)
    post_anomalies = _matmul(transform, x_anomalies)
    return post_mean[None, :] + post_anomalies


__all__ = ["enkf_update", "etkf_update"]
