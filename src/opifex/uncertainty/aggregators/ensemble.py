r"""Ensemble predictive aggregation and exact Gaussian-mixture CDF inversion.

Combines deep-ensemble or Monte-Carlo predictive components via the law of total
variance (Lakshminarayanan, Pritzel & Blundell, *NeurIPS* 2017) with a collapsed-member
spread guard, and optionally inverts the equal-weight Gaussian-mixture CDF

.. math::

    F(z) = \frac{1}{M} \sum_{m=1}^{M} \Phi\!\left(\frac{z - \mu_m}{\sigma_m}\right) = q

to machine precision via fixed-iteration pure-JAX bisection equipped with an exact
log-space implicit-function-theorem ``custom_jvp`` derivative.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax.core import Tracer

from opifex.uncertainty.types import MetadataItems, PredictiveDistribution


if TYPE_CHECKING:
    from collections.abc import Sequence

    from jax.typing import ArrayLike


def _validate_probability(q: float) -> float:
    """Validate a strict open-interval probability ``q in (0, 1)``."""
    if isinstance(q, bool):
        raise TypeError("quantile level must be a finite float in (0, 1); got bool.")
    q_val = float(q)
    if not (math.isfinite(q_val) and 0.0 < q_val < 1.0):
        raise ValueError(f"quantile level must lie strictly in (0, 1); got {q!r}.")
    return q_val


@functools.partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _gaussian_mixture_quantile_kernel(
    means: jax.Array,
    scales: jax.Array,
    q: float,
    num_iterations: int,
) -> jax.Array:
    """Invert equal-weight Gaussian-mixture CDF at static probability ``q``."""
    dtype = means.dtype
    z_q = jnp.asarray(jsp.stats.norm.ppf(jnp.asarray(q, dtype=dtype)), dtype=dtype)
    q_arr = jnp.asarray(q, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)

    # Exact convexity bracket: min_m (mu_m + sigma_m z_q) <= F^-1(q) <= max_m (...).
    comp_quantiles = means + scales * z_q
    lo_init = jnp.min(comp_quantiles, axis=0)
    hi_init = jnp.max(comp_quantiles, axis=0)

    def _bisect_step(_idx: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo, hi = bounds
        mid = lo + half * (hi - lo)
        cdf_mid = jnp.mean(jsp.stats.norm.cdf((mid[None, ...] - means) / scales), axis=0)
        new_lo = jnp.where(cdf_mid < q_arr, mid, lo)
        new_hi = jnp.where(cdf_mid < q_arr, hi, mid)
        return new_lo, new_hi

    lo_final, hi_final = jax.lax.fori_loop(0, num_iterations, _bisect_step, (lo_init, hi_init))
    return lo_final + half * (hi_final - lo_final)


def _gaussian_mixture_quantile_jvp(
    q: float,
    num_iterations: int,
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Exact log-space IFT derivative for equal-weight Gaussian-mixture quantiles."""
    means, scales = primals
    d_means, d_scales = tangents
    z_star = jnp.asarray(_gaussian_mixture_quantile_kernel(means, scales, q, num_iterations))
    u = (z_star[None, ...] - means) / scales
    # Log-space softmax over component densities phi(u_m) / sigma_m prevents 0 / 0 in tails.
    log_weights = -jnp.asarray(0.5, dtype=means.dtype) * (u * u) - jnp.log(scales)
    weights = jax.nn.softmax(log_weights, axis=0)
    dz = jnp.sum(weights * (d_means + u * d_scales), axis=0)
    return z_star, dz


_gaussian_mixture_quantile_kernel.defjvp(_gaussian_mixture_quantile_jvp)


def gaussian_mixture_quantile(
    member_means: ArrayLike,
    member_scales: ArrayLike,
    *,
    q: float,
    num_iterations: int = 60,
) -> jax.Array:
    r"""Exact quantile of an equal-weight Gaussian mixture along axis ``0``.

    Solves :math:`\frac{1}{M}\sum_{m=1}^M \Phi((z - \mu_m)/\sigma_m) = q` inside the
    exact analytical component-quantile bracket using ``num_iterations`` bisection steps
    (halving the bracket by :math:`2^{-60} \approx 8.7 \times 10^{-19}` by default) and
    differentiates through the root via the implicit function theorem in log-space.

    Args:
        member_means: Component means of shape ``(M, ...)`` with ``M >= 1``.
        member_scales: Strictly positive component standard deviations matching
            ``member_means`` shape.
        q: Static quantile probability strictly in ``(0, 1)``.
        num_iterations: Static bisection iteration count (must be ``>= 1``).

    Returns:
        Array of mixture quantiles of shape ``member_means.shape[1:]``.

    Raises:
        ValueError: If ``q`` is outside ``(0, 1)``, ``num_iterations < 1``, shapes
            mismatch, or concrete ``member_scales`` contain non-positive values.
    """
    q_val = _validate_probability(q)
    if isinstance(num_iterations, bool) or num_iterations < 1:
        raise ValueError(f"num_iterations must be an integer >= 1; got {num_iterations!r}.")

    means_raw = jnp.asarray(member_means)
    scales_raw = jnp.asarray(member_scales)
    if means_raw.ndim < 1 or means_raw.shape[0] < 1:
        raise ValueError(f"member_means must have leading axis M >= 1; got {means_raw.shape}.")
    if scales_raw.shape != means_raw.shape:
        raise ValueError(
            f"member_scales shape {scales_raw.shape} must match member_means {means_raw.shape}."
        )
    dtype = jnp.result_type(means_raw.dtype, scales_raw.dtype, jnp.float32)
    means = means_raw.astype(dtype)
    scales = scales_raw.astype(dtype)
    if not isinstance(scales, Tracer) and not bool(jnp.all(scales > 0.0)):
        raise ValueError("member_scales must be strictly positive.")

    has_invalid = jnp.any(~jnp.isfinite(means)) | jnp.any(~jnp.isfinite(scales) | (scales <= 0.0))
    safe_means = jnp.where(jnp.isfinite(means), means, jnp.zeros_like(means))
    safe_scales = jnp.where(jnp.isfinite(scales) & (scales > 0.0), scales, jnp.ones_like(scales))
    q_arr = jnp.asarray(
        _gaussian_mixture_quantile_kernel(safe_means, safe_scales, q_val, int(num_iterations)),
        dtype=dtype,
    )
    return jnp.where(has_invalid, jnp.asarray(jnp.nan, dtype=dtype), q_arr)


def compute_ensemble_predictive(
    member_means: ArrayLike,
    member_scales: ArrayLike | None = None,
    *,
    quantile_levels: Sequence[float] | None = None,
    min_members: int = 2,
    identical_tol: float = 1.0e-12,
    bisection_iters: int = 60,
) -> PredictiveDistribution:
    """Combine ensemble predictions via law of total variance and mixture quantiles.

    Decomposes total variance into epistemic variance ``Var_m[mu_m]`` and aleatoric
    variance ``E_m[sigma_m^2]``, enforces a minimum ensemble size and non-collapsed
    member spread guard (raising ``ValueError`` eagerly and emitting ``NaN`` variance
    under ``jax.jit`` when members collapse), and optionally computes exact
    Gaussian-mixture quantiles (when ``member_scales`` is provided) or empirical
    member quantiles (when ``member_scales`` is ``None``).

    Args:
        member_means: Array of shape ``(M, ...)`` containing per-member means.
        member_scales: Optional array of shape ``(M, ...)`` containing strictly positive
            per-member aleatoric standard deviations.
        quantile_levels: Optional sequence of static quantile probabilities in ``(0, 1)``
            to populate :attr:`PredictiveDistribution.quantiles`.
        min_members: Minimum ensemble size ``M`` (default ``2``).
        identical_tol: Minimum required cross-member spread above zero.
        bisection_iters: Static bisection iterations for exact mixture-CDF quantiles.

    Returns:
        :class:`PredictiveDistribution` with ``mean``, ``variance``, ``epistemic``,
        ``aleatoric``, ``total_uncertainty``, optional ``quantiles``, and metadata.

    Raises:
        ValueError: If ``M < min_members``, shapes mismatch, concrete ``member_scales``
            are non-positive, or eager member predictions are collapsed.
    """
    if isinstance(min_members, bool) or min_members < 1:
        raise ValueError(f"min_members must be an integer >= 1; got {min_members!r}.")
    means_raw = jnp.asarray(member_means)
    if means_raw.ndim < 2 or means_raw.shape[0] < min_members:
        raise ValueError(
            f"Ensemble requires at least min_members={min_members} members and ndim >= 2; "
            f"got shape {means_raw.shape}."
        )
    scales_raw: jax.Array | None = None
    if member_scales is not None:
        scales_raw = jnp.asarray(member_scales)
        if scales_raw.shape != means_raw.shape:
            raise ValueError(
                f"member_scales shape {scales_raw.shape} must match member_means {means_raw.shape}."
            )
    dtype = jnp.result_type(
        means_raw.dtype,
        scales_raw.dtype if scales_raw is not None else jnp.float32,
        jnp.float32,
    )
    means = means_raw.astype(dtype)
    scales = scales_raw.astype(dtype) if scales_raw is not None else None
    if scales is not None and not isinstance(scales, Tracer) and not bool(jnp.all(scales > 0.0)):
        raise ValueError("member_scales must be strictly positive.")

    max_spread = jnp.max(jnp.max(means, axis=0) - jnp.min(means, axis=0))
    non_collapsed = jnp.isfinite(max_spread) & (
        max_spread > jnp.asarray(identical_tol, dtype=dtype)
    )
    if not isinstance(means, Tracer) and not bool(non_collapsed):
        raise ValueError(
            f"Ensemble member predictions are collapsed (max_spread={float(max_spread):.3e} "
            f"<= {identical_tol:.3e}); verify distinct initialization seeds."
        )

    mean = jnp.mean(means, axis=0)
    raw_epistemic = jnp.var(means, axis=0, ddof=0)
    raw_aleatoric = (
        jnp.mean(scales * scales, axis=0) if scales is not None else jnp.zeros_like(raw_epistemic)
    )
    nan_like = jnp.full_like(raw_epistemic, jnp.nan)
    epistemic = jnp.where(non_collapsed, raw_epistemic, nan_like)
    aleatoric = jnp.where(non_collapsed, raw_aleatoric, nan_like)
    total_var = epistemic + aleatoric

    quantiles: dict[float, jax.Array] = {}
    if quantile_levels is not None:
        for raw_q in quantile_levels:
            q_val = _validate_probability(raw_q)
            if scales is not None:
                q_est = gaussian_mixture_quantile(
                    means, scales, q=q_val, num_iterations=bisection_iters
                )
            else:
                q_est = jnp.quantile(means, q_val, axis=0)
            quantiles[q_val] = jnp.where(non_collapsed, q_est, nan_like)

    metadata: MetadataItems = (
        ("method", "deep_ensemble_mixture" if scales is not None else "deep_ensemble"),
        ("num_members", int(means.shape[0])),
        ("has_aleatoric", scales is not None),
    )
    return PredictiveDistribution(
        mean=mean,
        variance=total_var,
        epistemic=epistemic,
        aleatoric=aleatoric,
        total_uncertainty=total_var,
        quantiles=quantiles,
        metadata=metadata,
    )


__all__ = [
    "compute_ensemble_predictive",
    "gaussian_mixture_quantile",
]
