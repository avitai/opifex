r"""Compute-aware Kalman filter (CAKF) primitives.

The CAKF propagates a low-rank correction factor :math:`M` to the prior
marginal covariance :math:`\Sigma_k` so that the posterior covariance is
the implicit ``LowRankDowndatedMatrix`` :math:`\Sigma_k - M\,M^\top`. The
update step iteratively expands :math:`M` by one column per CG iteration
until either ``max_iter`` is reached or the residual norm falls below a
tolerance. The default search direction is the residual vector.

References:
----------
* Pförtner, Wenger, Cockayne, Hennig 2024 — *Computation-Aware Kalman
  Filtering and Smoothing*, arXiv:2405.08971 (PRIMARY — the CAKF /
  CAKS algorithm).
* Wenger, Pleiss, Pförtner, Hennig, Cunningham 2023 — *Posterior and
  Computational Uncertainty in Gaussian Processes*, arXiv:2306.07879
  (computation-aware GP / CAGP precursor that the Kalman variant of
  Pförtner+ 2024 builds on).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import jax
import jax.numpy as jnp
import numpy as np

from opifex.linalg import safe_svd
from opifex.uncertainty.statespace.kalman import kalman_smoother


class CAKFPolicy(StrEnum):
    """Search-direction policy for the CAKF update step.

    Selects one of three named search-direction strategies. Pluggable per the
    Task 6.3 design notes (``notes/04-task-6.3-expansion-design.md
    :392-394``).
    """

    CG = "cg"
    COORDINATE = "coordinate"
    RANDOM = "random"


@dataclass(frozen=True, slots=True, kw_only=True)
class LowRankDowndatedMatrix:
    """Implicit ``A - U V^T`` matrix for low-rank-corrected covariances.

    Attributes:
        dense: The base dense matrix ``A`` of shape ``(n, n)`` (typically
            the prior marginal covariance ``Σ``).
        left: Left low-rank factor ``U`` of shape ``(n, r)``.
        right: Right low-rank factor ``V`` of shape ``(n, r)``.
    """

    dense: jax.Array
    left: jax.Array
    right: jax.Array

    def __matmul__(self, vector: jax.Array) -> jax.Array:
        """Compute ``(A - U V^T) @ vector``."""
        return self.dense @ vector - self.left @ (self.right.T @ vector)


def cakf_predict(
    *,
    mean: jax.Array,
    factor: jax.Array,
    transition: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Propagate the CAKF state through a transition matrix.

    The prior marginal covariance ``Σ_{k+1}`` is determined by the Gauss-Markov
    chain externally — only the mean and the low-rank correction factor
    flow through the transition.

    Args:
        mean: Filter mean at time ``k`` with shape ``(n,)``.
        factor: Low-rank correction factor ``M`` with shape ``(n, r)``.
        transition: Transition matrix ``A_k`` with shape ``(n, n)``.

    Returns:
        Predicted ``(mean, factor)`` for time ``k + 1``.
    """
    return transition @ mean, transition @ factor


def cakf_update(
    *,
    mean: jax.Array,
    prior_cov: jax.Array,
    factor: jax.Array,
    observation: jax.Array,
    observation_matrix: jax.Array,
    observation_cov: jax.Array,
    max_iter: int,
    policy: CAKFPolicy = CAKFPolicy.CG,
    key: jax.Array | None = None,
    abstol: float = 1e-10,
    reltol: float = 1e-12,
) -> tuple[jax.Array, jax.Array]:
    """CAKF update step using the CG search-direction policy.

    Iterates up to ``min(max_iter, obs_dim)`` times and stops once the residual norm is at most
    ``max(abstol, reltol * ||y||)``, as ComputationAwareKalman.jl's ``update``
    (``src/filter/update.jl:46-49`` at ``fc6b4109``); the defaults are its own. Shapes stay
    static: an iteration after the stop contributes a zero column. Each iteration:

    1. Uses the current residual ``r`` as the search direction
       (``CGPolicy``).
    2. Conjugates ``r`` against previously selected directions via
       ``d = r - U (U^T S r)`` where ``S`` is the symmetric operator
       ``H Σ H^T - H M M^T H^T + Λ`` and ``U`` is the running
       Gram-Schmidt factor.
    3. Normalises ``d`` by ``η = r^T S d`` and appends ``sqrt(1/η) d``
       to ``U``.
    4. Updates the action ``u`` so that ``H^T u`` is the cumulative
       posterior-mean correction.

    Args:
        mean: Prior mean with shape ``(n,)``.
        prior_cov: Prior marginal covariance ``Σ`` of shape ``(n, n)``.
        factor: Existing low-rank correction factor ``M`` of shape
            ``(n, r0)``. May be empty (``r0 = 0``).
        observation: Observed value with shape ``(k,)``.
        observation_matrix: Observation matrix ``H`` of shape ``(k, n)``.
        observation_cov: Observation noise ``Λ`` of shape ``(k, k)``.
        max_iter: Maximum number of CG iterations (must be a static
            Python ``int`` so the shapes of ``U`` and ``M_new`` are known
            at trace time). Clamped to the observation dimension.
        policy: The search-direction policy.
        key: PRNG key, required by ``CAKFPolicy.RANDOM``.
        abstol: Absolute residual tolerance.
        reltol: Residual tolerance relative to ``||y||``.

    Returns:
        Posterior ``(mean, factor)``. The returned factor has shape
        ``(n, r0 + min(max_iter, k))``.

    Raises:
        ValueError: If ``CAKFPolicy.RANDOM`` is given no ``key``, or the policy is unknown.
    """
    obs_dim = observation_matrix.shape[0]
    max_iter = min(max_iter, obs_dim)
    tolerance = jnp.maximum(abstol, reltol * jnp.linalg.norm(observation))
    cov_obs_t = prior_cov @ observation_matrix.T  # (n, k)
    factor_obs = observation_matrix @ factor  # (k, r0)

    def s_apply(vector: jax.Array) -> jax.Array:
        """Apply ``S = H Σ H^T - (H M)(H M)^T + Λ`` to ``vector``."""
        return (
            observation_matrix @ (cov_obs_t @ vector)
            - factor_obs @ (factor_obs.T @ vector)
            + observation_cov @ vector
        )

    # Per-policy table of raw search directions (where computable
    # outside the scan loop). CG keeps ``raw_directions = None`` and
    # falls back to the residual inside the loop, matching the
    # legacy behaviour.
    if policy is CAKFPolicy.CG:
        precomputed_directions: jax.Array | None = None
    elif policy is CAKFPolicy.COORDINATE:
        # Cycle through coordinate vectors e_0, e_1, ..., e_{obs_dim - 1}.
        precomputed_directions = jnp.eye(obs_dim)[jnp.mod(jnp.arange(max_iter), obs_dim)]
    elif policy is CAKFPolicy.RANDOM:
        if key is None:
            raise ValueError(
                "CAKFPolicy.RANDOM requires a `key=` PRNG argument for reproducibility."
            )
        precomputed_directions = jax.random.normal(key, (max_iter, obs_dim))
    else:
        raise ValueError(f"Unknown CAKFPolicy: {policy!r}.")

    def body(
        carry: tuple[jax.Array, jax.Array], iteration_index: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        """Perform one compute-aware update iteration along a new search direction."""
        action, gram_factor = carry
        residual = observation - observation_matrix @ mean - s_apply(action)
        if precomputed_directions is None:
            raw_direction = residual
        else:
            raw_direction = precomputed_directions[iteration_index]
        direction = raw_direction - gram_factor @ (gram_factor.T @ s_apply(raw_direction))
        s_dir = s_apply(direction)
        eta = raw_direction @ s_dir
        # Avoid division by zero when the search direction is exhausted;
        # the step becomes a no-op (the residual is already in the span of
        # previously selected directions).
        safe_eta = jnp.where(eta > 0.0, eta, jnp.ones_like(eta))
        valid = (eta > 0.0) & (jnp.linalg.norm(residual) > tolerance)
        alpha = raw_direction @ residual
        scaled_alpha = jnp.where(valid, alpha / safe_eta, 0.0)
        normaliser = jnp.where(valid, jnp.sqrt(1.0 / safe_eta), 0.0)
        new_action = action + scaled_alpha * direction
        new_column = normaliser * direction
        new_gram_factor = gram_factor + jnp.outer(
            new_column, jax.nn.one_hot(iteration_index, obs_dim)
        )
        return (new_action, new_gram_factor), new_column

    if max_iter == 0:
        return mean, factor

    initial_action = jnp.zeros(obs_dim)
    initial_gram_factor = jnp.zeros((obs_dim, obs_dim))
    (final_action, _), all_columns = jax.lax.scan(
        body, (initial_action, initial_gram_factor), jnp.arange(max_iter)
    )

    # Posterior mean update: m + Σ H^T u - M (M^T H^T u)
    cov_obs_action = cov_obs_t @ final_action
    factor_correction = factor @ (factor_obs.T @ final_action)
    posterior_mean = mean + cov_obs_action - factor_correction

    # Posterior factor: append the rank-one corrections from each iteration.
    # The implicit posterior cov is Σ - M_post @ M_post.T where
    # M_post = [M, (Σ - M M^T) H^T U].
    u_matrix = all_columns.T  # (obs_dim, max_iter)
    cov_minus_low_rank_obs = cov_obs_t - factor @ factor_obs.T  # (n, k)
    new_columns = cov_minus_low_rank_obs @ u_matrix  # (n, max_iter)
    posterior_factor = jnp.concatenate([factor, new_columns], axis=1)
    return posterior_mean, posterior_factor


def cakf_step(
    *,
    mean: jax.Array,
    factor: jax.Array,
    transition: jax.Array,
    prior_cov: jax.Array,
    observation: jax.Array,
    observation_matrix: jax.Array,
    observation_cov: jax.Array,
    max_iter: int,
) -> tuple[jax.Array, jax.Array]:
    """Fused CAKF predict + update step (one full filter iteration).

    Composes :func:`cakf_predict` and :func:`cakf_update` in filter order
    (predict, then update; Pförtner et al. 2024). Useful
    in :func:`jax.lax.scan`-driven filter loops where the per-step
    operation is a single ``(mean, factor) -> (mean, factor)`` map.

    Args:
        mean: Filter mean at time ``k`` with shape ``(n,)``.
        factor: Low-rank correction factor ``M`` with shape ``(n, r0)``.
        transition: Discrete transition matrix ``A_k``, shape ``(n, n)``.
        prior_cov: Marginal prior covariance ``Σ_{k+1}`` after the
            transition (provided externally by the Gauss-Markov
            chain), shape ``(n, n)``.
        observation: Observed value at time ``k + 1``, shape ``(p,)``.
        observation_matrix: Observation operator ``H``, shape
            ``(p, n)``.
        observation_cov: Observation noise covariance ``Λ``, shape
            ``(p, p)``.
        max_iter: Maximum number of CG iterations for the update
            step (static int).

    Returns:
        Posterior ``(mean, factor)`` at time ``k + 1``.
    """
    predicted_mean, predicted_factor = cakf_predict(mean=mean, factor=factor, transition=transition)
    return cakf_update(
        mean=predicted_mean,
        prior_cov=prior_cov,
        factor=predicted_factor,
        observation=observation,
        observation_matrix=observation_matrix,
        observation_cov=observation_cov,
        max_iter=max_iter,
    )


def cakf_truncate(
    factor: jax.Array,
    *,
    max_cols: int | None = None,
    min_sval: float | None = None,
) -> jax.Array:
    """Truncate a low-rank factor ``M`` to its leading singular directions.

    The port of ComputationAwareKalman.jl's ``truncate`` (``src/truncate.jl`` at ``fc6b4109``):
    the SVD ``M = U S V^T`` keeps the singular values of at least ``min_sval``, at most
    ``max_cols`` of them, and returns ``U S``. The reference returns a variable number of
    columns; here the result always has ``max_cols`` columns, those beyond the kept ones zero,
    which leaves ``M M^T`` and so the posterior covariance ``Σ - M M^T`` the same.

    Args:
        factor: The factor ``M``, shape ``(n, r)``.
        max_cols: Columns kept; the state dimension ``n`` when ``None``, the reference's default.
        min_sval: Smallest singular value kept; ``sqrt(eps)`` of the factor's dtype when
            ``None``, the reference's default.

    Returns:
        The truncated factor, shape ``(n, max_cols)``.
    """
    state_dim = factor.shape[0]
    max_cols = state_dim if max_cols is None else max_cols
    if min_sval is None:
        min_sval = float(np.sqrt(np.finfo(factor.dtype).eps))
    left, singular_values, _ = safe_svd(factor, full_matrices=False)
    kept = jnp.where(singular_values >= min_sval, singular_values, 0.0)
    truncated = left[:, :max_cols] * kept[:max_cols]
    missing = max_cols - truncated.shape[1]
    if missing > 0:
        truncated = jnp.concatenate([truncated, jnp.zeros((state_dim, missing), factor.dtype)], 1)
    return truncated


def cakf_filter(
    *,
    transitions: jax.Array,
    process_noises: jax.Array,
    observations: jax.Array,
    observation_matrix: jax.Array,
    observation_covs: jax.Array,
    initial_mean: jax.Array,
    initial_cov: jax.Array,
    max_iter: int,
    abstol: float = 1e-10,
    reltol: float = 1e-12,
    min_sval: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run the computation-aware Kalman filter over a sequence.

    The port of ComputationAwareKalman.jl's ``filter!`` (``src/filter/loop.jl`` at
    ``fc6b4109``): each step predicts the mean and the factor through the transition
    (:func:`cakf_predict`), updates them with the observation (:func:`cakf_update`) and truncates
    the factor (:func:`cakf_truncate`), carrying both to the next step. The prior marginal
    covariance ``Σ_k = A Σ_{k-1} A^T + Q_k`` is propagated alongside, and the posterior covariance
    at step ``k`` is ``Σ_k - M_k M_k^T``. The arguments follow :func:`kalman_filter`.

    Args:
        transitions: Transition matrices, shape ``(num_steps, n, n)``.
        process_noises: Process noise covariances, shape ``(num_steps, n, n)``.
        observations: Observations, shape ``(num_steps, k)``.
        observation_matrix: Observation matrix ``H``, shape ``(k, n)``.
        observation_covs: Observation noise covariances, shape ``(num_steps, k, k)``.
        initial_mean: Prior mean at step 0, shape ``(n,)``.
        initial_cov: Prior covariance at step 0, shape ``(n, n)``.
        max_iter: CG iterations per update (static); clamped to ``k``.
        abstol: Absolute residual tolerance of each update.
        reltol: Residual tolerance of each update relative to ``||y||``.
        min_sval: Smallest singular value the truncation keeps (see :func:`cakf_truncate`).

    Returns:
        ``(means, factors, prior_covs)`` of shapes ``(num_steps, n)``, ``(num_steps, n, n)`` and
        ``(num_steps, n, n)``: the posterior mean, the truncated factor ``M`` and the prior
        marginal covariance ``Σ`` after each update.
    """
    state_dim = initial_mean.shape[0]

    def step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
        """Predict, update and truncate one step."""
        mean, factor, prior_cov = carry
        observation, transition, process_noise, observation_cov = inputs
        predicted_mean, predicted_factor = cakf_predict(
            mean=mean, factor=factor, transition=transition
        )
        predicted_prior_cov = transition @ prior_cov @ transition.T + process_noise
        updated_mean, updated_factor = cakf_update(
            mean=predicted_mean,
            prior_cov=predicted_prior_cov,
            factor=predicted_factor,
            observation=observation,
            observation_matrix=observation_matrix,
            observation_cov=observation_cov,
            max_iter=max_iter,
            abstol=abstol,
            reltol=reltol,
        )
        truncated = cakf_truncate(updated_factor, max_cols=state_dim, min_sval=min_sval)
        new_carry = (updated_mean, truncated, predicted_prior_cov)
        return new_carry, new_carry

    initial_factor = jnp.zeros((state_dim, state_dim), initial_mean.dtype)
    _, (means, factors, prior_covs) = jax.lax.scan(
        step,
        (initial_mean, initial_factor, initial_cov),
        (observations, transitions, process_noises, observation_covs),
    )
    return means, factors, prior_covs


def cakf_smooth(
    *,
    filter_means: jax.Array,
    filter_covs: jax.Array,
    transitions: jax.Array,
    process_noises: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    r"""CAKS Rauch-Tung-Striebel backward smoother (Pförtner+ 2024).

    Runs the standard RTS recursion

    .. math::

        \hat{\mu}_t &= \mu_t + G_t (\hat{\mu}_{t+1} - A_t \mu_t),\\
        \hat{\Sigma}_t &= \Sigma_t + G_t (\hat{\Sigma}_{t+1}
                                          - A_t \Sigma_t A_t^T - Q_t) G_t^T,\\
        G_t &= \Sigma_t A_t^T (A_t \Sigma_t A_t^T + Q_t)^{-1},

    over the forward CAKF-filter outputs. The CAKF filter pass produces
    posterior moments that already reflect computation-aware
    uncertainty (the implicit ``Σ_t = Σ_prior_t - M_t M_t^T`` is the
    posterior cov returned in dense form to this smoother). Future
    slices may add a low-rank smoothed-factor variant that keeps the
    cov in :class:`LowRankDowndatedMatrix` form throughout.

    Args:
        filter_means: Forward-pass posterior means, shape
            ``(num_steps, state_dim)``.
        filter_covs: Forward-pass posterior covariances, shape
            ``(num_steps, state_dim, state_dim)``.
        transitions: Per-step transition matrices, shape
            ``(num_steps, state_dim, state_dim)``.
        process_noises: Per-step process-noise covariances, shape
            ``(num_steps, state_dim, state_dim)``.

    Returns:
        ``(smoothed_means, smoothed_covs)`` matching the
        :func:`opifex.uncertainty.statespace.kalman_smoother` shape.
    """
    # The CAKS backward recursion is the standard Rauch-Tung-Striebel pass over
    # the CAKF-filtered moments (the implicit ``Sigma_t = Sigma_prior_t -
    # M_t M_t^T`` posterior covariance is returned in dense form to this
    # smoother). It is therefore byte-identical to ``kalman_smoother``; delegate
    # to the single shared implementation (Rule 1 — DRY).
    return kalman_smoother(
        filter_means=filter_means,
        filter_covs=filter_covs,
        transitions=transitions,
        process_noises=process_noises,
    )
