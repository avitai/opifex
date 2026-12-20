"""Accuracy and transform tests of the ``MeanFieldGaussian`` densities.

``log_prob`` and ``kl_divergence`` are compared with the closed forms written out in ``float64``.
Each bound is the mixed condition number of the closed form times the unit roundoff, through
:mod:`substrax.testing.accuracy`.
"""

from __future__ import annotations

from collections.abc import Callable  # noqa: TC003 — imported at runtime by design
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from opifex.neural.bayesian.variational_framework import MeanFieldGaussian


if TYPE_CHECKING:
    from jax.typing import DTypeLike


NUM_PARAMS = 6
MEAN = np.linspace(-1.5, 2.0, NUM_PARAMS)
LOG_STD = np.linspace(-2.0, 0.5, NUM_PARAMS)
SAMPLES = np.random.default_rng(0).normal(size=(4, NUM_PARAMS)) + MEAN
PRIORS = [(0.0, 1.0), (2.0, 3.0), (-0.5, 0.1)]


def _posterior(dtype: DTypeLike) -> MeanFieldGaussian:
    posterior = MeanFieldGaussian(num_params=NUM_PARAMS, rngs=nnx.Rngs(0))
    posterior.mean = nnx.Param(jnp.asarray(MEAN, dtype))
    posterior.log_std = nnx.Param(jnp.asarray(LOG_STD, dtype))
    return posterior


def _reference_log_prob(
    mean: jax.Array | np.ndarray,
    log_std: jax.Array | np.ndarray,
    samples: jax.Array | np.ndarray,
) -> jax.Array:
    """Log-density of ``N(mean, diag(exp(2 log_std)))``."""
    standardized = (samples - mean) * jnp.exp(-log_std)
    return jnp.sum(-0.5 * (standardized**2 + jnp.log(2.0 * jnp.pi)) - log_std, axis=-1)


def _reference_kl(prior_mean: float, prior_std: float) -> Callable[..., jax.Array]:
    """``KL(N(mean, diag(exp(2 log_std))) || N(prior_mean, prior_std^2))``."""

    def divergence(mean: jax.Array, log_std: jax.Array) -> jax.Array:
        variance_ratio = jnp.exp(2.0 * (log_std - jnp.log(prior_std)))
        shift = (mean - prior_mean) / prior_std
        return 0.5 * jnp.sum(variance_ratio + shift**2 - 1.0 - 2.0 * (log_std - jnp.log(prior_std)))

    return divergence


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_log_prob_is_the_diagonal_gaussian_log_density(dtype: jnp.dtype) -> None:
    """Every sample's log-density matches the closed form, in the dtype of the parameters."""
    with jax.enable_x64(True):
        reference = _reference_log_prob(MEAN, LOG_STD, SAMPLES)
        condition = mixed_condition_number(_reference_log_prob, MEAN, LOG_STD, SAMPLES)
        computed = _posterior(dtype).log_prob(jnp.asarray(SAMPLES, dtype))

        assert computed.dtype == dtype
        assert_forward_error(computed, reference, condition=condition, what="log_prob")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(("prior_mean", "prior_std"), PRIORS)
def test_kl_divergence_is_the_closed_form(
    dtype: jnp.dtype, prior_mean: float, prior_std: float
) -> None:
    """The divergence from a scalar Gaussian prior matches the closed form."""
    closed_form = _reference_kl(prior_mean, prior_std)
    with jax.enable_x64(True):
        reference = closed_form(MEAN, LOG_STD)
        condition = mixed_condition_number(closed_form, MEAN, LOG_STD)
        computed = _posterior(dtype).kl_divergence(prior_mean, prior_std)

        assert computed.shape == ()
        assert computed.dtype == dtype
        assert_forward_error(computed, reference, condition=condition, what="kl_divergence")


def test_kl_divergence_uses_the_prior_given_at_construction() -> None:
    """Without arguments the divergence is taken from the stored prior."""
    posterior = MeanFieldGaussian(
        num_params=NUM_PARAMS, rngs=nnx.Rngs(0), prior_mean=2.0, prior_std=3.0
    )

    assert posterior.kl_divergence() == posterior.kl_divergence(2.0, 3.0)
    assert posterior.kl_divergence() != posterior.kl_divergence(0.0, 1.0)


@pytest.mark.parametrize("prior_std", [0.0, -1.0])
def test_kl_divergence_refuses_a_non_positive_prior_std(prior_std: float) -> None:
    """A prior scale that defines no Gaussian raises before any value is computed."""
    posterior = MeanFieldGaussian(num_params=NUM_PARAMS, rngs=nnx.Rngs(0))

    with pytest.raises(ValueError, match="prior_std"):
        posterior.kl_divergence(0.0, prior_std)


def _negative_log_prob(posterior: MeanFieldGaussian, samples: jax.Array) -> jax.Array:
    return -jnp.mean(posterior.log_prob(samples))


def _divergence(posterior: MeanFieldGaussian, samples: jax.Array) -> jax.Array:
    del samples
    return posterior.kl_divergence(2.0, 3.0)


def _reference_negative_log_prob(mean: jax.Array, log_std: jax.Array) -> jax.Array:
    return -jnp.mean(_reference_log_prob(mean, log_std, jnp.asarray(SAMPLES)))


@pytest.mark.parametrize(
    ("objective", "reference"),
    [(_negative_log_prob, _reference_negative_log_prob), (_divergence, _reference_kl(2.0, 3.0))],
    ids=["log_prob", "kl_divergence"],
)
def test_parameter_gradients_match_the_closed_form(
    objective: Callable[..., jax.Array], reference: Callable[..., jax.Array]
) -> None:
    """``nnx.jit`` of ``nnx.grad`` returns the gradient of the closed form."""
    reference_gradient = jax.grad(reference, argnums=(0, 1))
    with jax.enable_x64(True):
        expected = reference_gradient(jnp.asarray(MEAN), jnp.asarray(LOG_STD))
        condition = mixed_condition_number(
            reference_gradient, jnp.asarray(MEAN), jnp.asarray(LOG_STD)
        )
        posterior = _posterior(jnp.float32)
        gradient = nnx.jit(nnx.grad(objective))(posterior, jnp.asarray(SAMPLES, jnp.float32))

        assert_forward_error(
            (gradient["mean"][...], gradient["log_std"][...]),
            expected,
            condition=condition,
            what="parameter gradient",
        )


def test_log_prob_maps_and_scans_over_samples() -> None:
    """``jax.vmap`` and ``jax.lax.scan`` over single samples agree with the batched call."""
    with jax.enable_x64(True):
        posterior = _posterior(jnp.float32)
        samples = jnp.asarray(SAMPLES, jnp.float32)
        reference = _reference_log_prob(MEAN, LOG_STD, SAMPLES)
        condition = mixed_condition_number(_reference_log_prob, MEAN, LOG_STD, SAMPLES)

        mapped = jax.vmap(posterior.log_prob)(samples)
        _, scanned = jax.lax.scan(
            lambda carry, sample: (carry, posterior.log_prob(sample)), None, samples
        )

        assert_forward_error(mapped, reference, condition=condition, what="vmap of log_prob")
        assert_forward_error(scanned, reference, condition=condition, what="scan of log_prob")
