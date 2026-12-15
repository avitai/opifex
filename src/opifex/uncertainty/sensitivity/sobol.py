"""Sobol global-sensitivity indices via Janon (2014) / Jansen (1999) with RQMC Sobol' sampling.

Estimates first-order indices ``S_i`` via the shift-invariant, asymptotically optimal
Janon et al. (2014) estimator and total-order indices ``T_i`` via the Jansen (1999)
estimator — the top-performing estimator pair identified in Puy et al. (2022) — for
scalar- or vector-valued models ``f: R^d -> R^{...}`` under independent uniform inputs
on ``[lower, upper]``. Defaults to a base-2 digitally shifted ``2d``-dimensional Joe & Kuo
Sobol' sequence (:func:`opifex.uncertainty.scientific.sampling.sobol_sequence`) for
low-variance QMC convergence while preserving caller ``float32`` / ``float64`` precision.

References:
    * Jansen, M. J. W. (1999). "Analysis of variance designs for model output."
      *Computer Physics Communications* 117(1-2), 35-43.
    * Janon, A., Klein, T., Lagnoux, A., Nodet, M., & Prieur, C. (2014). "Asymptotic
      normality and efficiency of two Sobol index estimators." *ESAIM: Probability and
      Statistics* 18, 342-364.
    * Puy, A., Becker, W., Lo Piano, S., & Saltelli, A. (2022). "A comprehensive
      comparison of total-order estimators for global sensitivity analysis."
      *International Journal for Uncertainty Quantification* 12(2), 1-18.
"""

from __future__ import annotations

from typing import Literal, TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import struct

from opifex.uncertainty.scientific.sampling import (
    _HALTON_PRIMES,
    halton_sequence,
    sobol_sequence,
)


if TYPE_CHECKING:
    from collections.abc import Callable


SobolSamplingKind = Literal["sobol", "halton", "uniform"]
_HALTON_RQMC_SKIP = 64


@struct.dataclass(slots=True, kw_only=True)
class SobolResult:
    """PyTree container for first-order and total-order Sobol sensitivity indices.

    Attributes:
        first_order: ``S_i = V[E[Y|X_i]] / V[Y]`` via Janon et al. (2014), shape
            ``(d, *out_shape)``.
        total_order: ``T_i = E[V[Y|X_{~i}]] / V[Y]`` via Jansen (1999), shape
            ``(d, *out_shape)``.
        variance: ``V[Y]`` estimate over the combined ``(A, B)`` sample, shape
            ``(*out_shape,)``.
        num_samples: Base sample count ``N`` (total evaluations ``= N * (d + 2)``).
        sampling: Sampling design used (``"sobol"``, ``"halton"``, or ``"uniform"``).
    """

    first_order: jax.Array
    total_order: jax.Array
    variance: jax.Array
    num_samples: int = struct.field(pytree_node=False)
    sampling: SobolSamplingKind = struct.field(pytree_node=False, default="sobol")


def _draw_sobol_ab_matrices(
    *,
    num_samples: int,
    lower: jax.Array,
    upper: jax.Array,
    rng_key: jax.Array,
    sampling: SobolSamplingKind,
) -> tuple[jax.Array, jax.Array]:
    """Generate paired ``(A, B)`` sample matrices of shape ``(N, d)`` in ``[lower, upper]``."""
    dim = int(lower.shape[0])
    dtype = lower.dtype
    scale = upper - lower

    if sampling == "sobol":
        unit = sobol_sequence(
            num_samples=num_samples,
            lower=jnp.zeros(2 * dim, dtype=dtype),
            upper=jnp.ones(2 * dim, dtype=dtype),
            rng_key=rng_key,
        )
        return unit[:, :dim] * scale + lower, unit[:, dim:] * scale + lower

    if sampling == "uniform":
        key_a, key_b = jax.random.split(rng_key)
        a = jax.random.uniform(key_a, (num_samples, dim), dtype=dtype) * scale + lower
        b = jax.random.uniform(key_b, (num_samples, dim), dtype=dtype) * scale + lower
        return a, b

    if sampling == "halton":
        if 2 * dim > len(_HALTON_PRIMES):
            raise ValueError(
                f"sampling='halton' requires 2 * d <= {len(_HALTON_PRIMES)} primes; "
                f"got d={dim}. Pass sampling='sobol' or sampling='uniform'."
            )
        base = halton_sequence(
            num_samples=num_samples,
            lower=jnp.zeros(2 * dim, dtype=dtype),
            upper=jnp.ones(2 * dim, dtype=dtype),
            skip=_HALTON_RQMC_SKIP,
        )
        shift = jax.random.uniform(rng_key, (1, 2 * dim), dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        shifted = base + shift
        unit = jnp.where(shifted >= one, shifted - one, shifted)
        return unit[:, :dim] * scale + lower, unit[:, dim:] * scale + lower

    raise ValueError(f"sampling must be 'sobol', 'halton', or 'uniform'; got {sampling!r}.")


def sobol_indices(
    model: Callable[[jax.Array], jax.Array],
    *,
    num_samples: int,
    lower: jax.Array,
    upper: jax.Array,
    rng_key: jax.Array,
    sampling: SobolSamplingKind = "sobol",
) -> SobolResult:
    """Estimate first- and total-order Sobol indices via Janon (2014) and Jansen (1999).

    Centers outputs by the combined ``(A, B)`` mean before forming product moments so
    functions with large nonzero means (``f(x) = C + g(x)``) suffer zero catastrophic
    cancellation even in ``float32``.

    Args:
        model: Callable ``f(x)`` accepting input arrays of shape ``(..., d)`` and
            returning shape ``(..., *out_shape)``. Must be JAX-traceable.
        num_samples: Base sample count ``N`` (total evaluations ``= N * (d + 2)``).
        lower: Lower box bounds, shape ``(d,)``.
        upper: Upper box bounds, shape ``(d,)``.
        rng_key: Caller-owned JAX PRNG key (base-2 digital shift for ``"sobol"``,
            Cranley-Patterson shift for ``"halton"``, or PRNG draws for ``"uniform"``).
        sampling: Quasi-Monte Carlo ``"sobol"`` (default, up to ``d = 10,600``),
            ``"halton"`` (``d <= 32``), or ``"uniform"`` Monte Carlo.

    Returns:
        :class:`SobolResult` PyTree with ``first_order`` and ``total_order`` of shape
        ``(d, *out_shape)`` and ``variance`` of shape ``(*out_shape,)``.

    Raises:
        ValueError: If bounds mismatch, ``num_samples <= 0``, or ``sampling`` is invalid.
    """
    if lower.ndim != 1 or lower.shape != upper.shape or lower.shape[0] < 1:
        raise ValueError(
            f"lower and upper must share non-empty 1-D shape; got {lower.shape} vs {upper.shape}."
        )
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive; got {num_samples}.")

    dim = int(lower.shape[0])
    dtype = jnp.result_type(lower, upper, jnp.float32)
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)

    a, b = _draw_sobol_ab_matrices(
        num_samples=num_samples,
        lower=lo,
        upper=hi,
        rng_key=rng_key,
        sampling=sampling,
    )

    y_a = jnp.asarray(model(a), dtype=dtype)
    y_b = jnp.asarray(model(b), dtype=dtype)

    selectors = jnp.eye(dim, dtype=dtype)

    def _eval_swapped(selector: jax.Array) -> jax.Array:
        """Evaluate the model on the pick-freeze matrix for one swapped dimension."""
        ab = a * (jnp.asarray(1.0, dtype=dtype) - selector) + b * selector
        return jnp.asarray(model(ab), dtype=dtype)

    y_ab = jax.vmap(_eval_swapped)(selectors)  # shape (d, N, *out_shape)

    # Chan-Golub-LeVeque (1983) shifted-origin centering: subtract anchor y_a[0] before
    # averaging so large constant offsets (e.g. f(x) = 1e6 + g(x) in float32) do not lose
    # significand bits in the N-element sum.
    anchor = y_a[0]
    za = y_a - anchor[None, ...]
    zb = y_b - anchor[None, ...]
    zab = y_ab - anchor[None, None, ...]
    grand_mean_z = jnp.mean(jnp.concatenate([za, zb], axis=0), axis=0)
    da = za - grand_mean_z[None, ...]
    db = zb - grand_mean_z[None, ...]
    dab = zab - grand_mean_z[None, None, ...]

    variance = jnp.mean(jnp.concatenate([da * da, db * db], axis=0), axis=0)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    # Janon et al. (2014) shift-invariant, asymptotically optimal first-order estimator.
    db_view = db[None, ...]
    mu_pair = half * jnp.mean(db_view + dab, axis=1)
    cov_pair = jnp.mean(db_view * dab, axis=1) - mu_pair * mu_pair
    var_pair = half * jnp.mean(db_view * db_view + dab * dab, axis=1) - mu_pair * mu_pair
    has_pair_var = var_pair > zero
    safe_pair_var = jnp.where(has_pair_var, var_pair, one)
    first_order = jnp.where(has_pair_var, cov_pair / safe_pair_var, zero)

    # Jansen (1999) shift-invariant total-order estimator.
    has_var = variance > zero
    safe_var = jnp.where(has_var, variance, one)[None, ...]
    total_order = jnp.mean((da[None, ...] - dab) ** 2, axis=1) / (
        jnp.asarray(2.0, dtype=dtype) * safe_var
    )
    total_order = jnp.where(has_var[None, ...], jnp.clip(total_order, zero), zero)

    return SobolResult(
        first_order=first_order,
        total_order=total_order,
        variance=variance,
        num_samples=num_samples,
        sampling=sampling,
    )


__all__ = ["SobolResult", "SobolSamplingKind", "sobol_indices"]
