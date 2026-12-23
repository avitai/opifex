r"""Conservative baseline-shifted grid remapping (Taylor 2024, *GMD* Eqs. 13-24 & App. B).

Provides pure-JAX, transformation-compatible conservative remapping operators that
simultaneously preserve constant fields (:math:`W\mathbf{1} = \mathbf{1}` bit-exact
in ``float32``), conserve true-area global integrals
(:math:`\sum_j F_{dj} f_{dj} A_{dj}^* = c \sum_i F_{si} f_{si} A_{si}^*`), and optionally
preserve global bounds :math:`[F_{\min}, F_{\max}]` without iterative matrix balancing:

* :class:`SeparableRemapper` — tensor-product grid remapping via 1D axis weight matrices
  without materializing full 2D/3D dense weight matrices.
* :class:`ELLPACKRemapper` — sparse gather-dot remapping (fixed ``k`` source neighbors
  per destination cell) optimized for fused XLA GPU/TPU execution.
* :func:`conservative_remap` — applies baseline-shifted anomaly remapping (Taylor 2024
  Eq. 13) and optional true-area mean post-correction modes (``"anomaly"``, ``"uniform"``,
  ``"multiplicative"``, ``"monotone"`` per Eqs. 15-24 & Appendix B).

References:
    * Taylor, K. E. (2024). "Truly conserving with conservative remapping methods."
      *Geoscientific Model Development* 17, 415-430.
      https://doi.org/10.5194/gmd-17-415-2024
    * Jones, P. W. (1999). "First- and second-order conservative remapping schemes for
      grids in spherical coordinates." *Mon. Wea. Rev.* 127(9), 2204-2210.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, overload

import jax
import jax.numpy as jnp
from substrax.solver import nan_when_false


RemapCorrection = Literal["anomaly", "uniform", "multiplicative", "monotone"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SeparableRemapper:
    """Separable tensor-product conservative remapping operator.

    Applies one 1D weight matrix ``w_a`` of shape ``(n_dst_a, n_src_a)`` along each
    spatial axis via ``jnp.tensordot`` at ``Precision.HIGHEST``.

    Attributes:
        axis_weights: Tuple of 2D weight matrices ``(W_0, ..., W_{d-1})``.
        src_areas: True source cell areas matching the source grid shape.
        dst_areas: True destination cell areas matching the destination grid shape.
    """

    axis_weights: tuple[jax.Array, ...]
    src_areas: jax.Array
    dst_areas: jax.Array

    def apply_raw(self, field: jax.Array) -> jax.Array:
        """Apply raw separable weight contractions along every spatial axis."""
        out = field
        ndim = len(self.axis_weights)
        if field.ndim != ndim:
            raise ValueError(f"Field rank {field.ndim} does not match remapper axis count {ndim}.")
        for axis, w_mat in enumerate(self.axis_weights):
            w_cast = w_mat.astype(out.dtype)
            out = jnp.tensordot(
                out, w_cast, axes=([axis], [1]), precision=jax.lax.Precision.HIGHEST
            )
            out = jnp.moveaxis(out, -1, axis)
        return out


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ELLPACKRemapper:
    """Sparse ELLPACK gather-dot conservative remapping operator.

    Each destination cell ``j`` gathers ``k`` source indices ``indices[j, :]`` and
    contracts with ``weights[j, :]`` at ``Precision.HIGHEST``.

    Attributes:
        indices: Integer source indices of shape ``(n_dst, k)``.
        weights: Floating weights of shape ``(n_dst, k)``.
        src_areas: True source cell areas of shape ``(n_src,)``.
        dst_areas: True destination cell areas of shape ``(n_dst,)``.
    """

    indices: jax.Array
    weights: jax.Array
    src_areas: jax.Array
    dst_areas: jax.Array

    def apply_raw(self, field: jax.Array) -> jax.Array:
        """Apply raw sparse ELLPACK gather-dot contraction on a 1D source field."""
        if field.ndim != 1:
            raise ValueError(f"ELLPACKRemapper expects a 1D field, got shape {field.shape}.")
        gathered = field[self.indices]
        return jnp.sum(
            gathered * self.weights.astype(field.dtype),
            axis=-1,
        )


def _weighted_mean(values: jax.Array, weights: jax.Array) -> jax.Array:
    """Compute weighted mean ``sum(values * weights) / sum(weights)`` safely."""
    dtype = values.dtype
    w = weights.astype(dtype)
    total_w = jnp.sum(w)
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    pos = total_w > zero
    safe_w = jnp.where(pos, total_w, one)
    return jnp.where(pos, jnp.sum(values * w) / safe_w, zero)


def _monotone_gamma_weights(
    prelim: jax.Array,
    dst_weight: jax.Array,
    delta_mean: jax.Array,
    f_min: jax.Array,
    f_max: jax.Array,
    *,
    newton_iters: int = 20,
) -> jax.Array:
    """Solve safeguarded Newton-bisection headroom weights preserving ``[f_min, f_max]`` exactly."""
    dtype = prelim.dtype
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    eps = jnp.asarray(float(jnp.finfo(dtype).eps), dtype=dtype)

    span = f_max - f_min
    active_span = span > eps
    safe_span = jnp.where(active_span, span, one)
    need_inc = delta_mean > zero
    abs_dm = jnp.abs(delta_mean)

    # Signed normalized headroom u in [0, 1] toward the binding extremum (f_max or f_min).
    u = jnp.clip(jnp.where(need_inc, f_max - prelim, prelim - f_min) / safe_span, zero, one)
    active = dst_weight > zero
    min_u_all = jnp.min(jnp.where(active, u, one))
    abs_du = abs_dm / safe_span
    uniform_ok = (abs_du <= min_u_all) | (~active_span) | (abs_dm <= zero)

    interior = active & (u > eps)
    u_min = jnp.min(jnp.where(interior, u, one))
    safe_u = jnp.where(interior, u, one)
    log_u = jnp.where(interior, jnp.log(safe_u), zero)
    log_umin = jnp.log(jnp.maximum(u_min, eps))
    w_sum = jnp.maximum(jnp.sum(jnp.where(active, dst_weight, zero)), eps)
    log_abs_du = jnp.log(jnp.maximum(abs_du, eps))

    def _wmean(val: jax.Array) -> jax.Array:
        """Compute active destination-weighted mean."""
        return jnp.sum(jnp.where(active, val * dst_weight, zero)) / w_sum

    # For mu in [0, 1], alpha(mu) = (u_min^(mu-1) / mean(u^mu)) * abs_du is strictly decreasing
    # with alpha(0) > 1 >= alpha(1) for every feasible global mean in [f_min, f_max].
    def _bracketed_newton(
        _i: jax.Array, state: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Safeguarded Newton-bisection step for monotone weight exponent mu."""
        lo, hi, mu = state
        g = jnp.where(interior, jnp.power(safe_u, mu), zero)
        g_bar = jnp.maximum(_wmean(g), eps)
        log_alpha = (mu - one) * log_umin - jnp.log(g_bar) + log_abs_du
        lo_new = jnp.where(log_alpha > zero, mu, lo)
        hi_new = jnp.where(log_alpha <= zero, mu, hi)
        slope = log_umin - _wmean(g * log_u) / g_bar
        newton_cand = mu - log_alpha / jnp.where(slope < -eps, slope, -one)
        in_bracket = (newton_cand > lo_new) & (newton_cand < hi_new)
        mu_next = jnp.where(in_bracket, newton_cand, half * (lo_new + hi_new))
        return lo_new, hi_new, mu_next

    _, hi_fin, _ = jax.lax.fori_loop(0, newton_iters, _bracketed_newton, (zero, one, half))
    gamma = jnp.where(interior, jnp.power(safe_u, hi_fin), zero)
    return jnp.where(uniform_ok, jnp.ones_like(prelim), gamma)


def _apply_post_correction(
    field: jax.Array,
    src_weight: jax.Array,
    dst_weight: jax.Array,
    baseline: jax.Array,
    target_mean: jax.Array,
    pert: jax.Array,
    *,
    correction: RemapCorrection,
    scale: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply Taylor (2024) Eqs. 13-20 post-correction, returning ``(remapped, pert_out)``."""
    dtype = field.dtype
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)

    if correction == "anomaly":
        pert_out = scale * pert
        return target_mean + pert_out, pert_out

    prelim = baseline + pert
    prelim_mean = _weighted_mean(prelim, dst_weight)
    mean_excess = prelim_mean - target_mean
    if correction == "uniform":
        pert_out = pert + (baseline - target_mean) - mean_excess
        return target_mean + pert_out, pert_out
    if correction == "multiplicative":
        safe_pm = jnp.where(jnp.abs(prelim_mean) > zero, prelim_mean, one)
        factor = jnp.where(jnp.abs(prelim_mean) > zero, target_mean / safe_pm, one)
        remapped = prelim * factor
        return remapped, remapped - target_mean

    active_src = src_weight > zero
    f_min = jnp.min(jnp.where(active_src, field, jnp.max(field)))
    f_max = jnp.max(jnp.where(active_src, field, jnp.min(field)))
    # One-sided exponent-search variant of Taylor (2024) Eq. 20; signal infeasible targets as NaN.
    tol_feas = jnp.asarray(16.0 * float(jnp.finfo(dtype).eps), dtype=dtype) * jnp.maximum(
        one, jnp.maximum(jnp.abs(f_min), jnp.abs(f_max))
    )
    feasible = (target_mean >= f_min - tol_feas) & (target_mean <= f_max + tol_feas)
    gamma = _monotone_gamma_weights(prelim, dst_weight, -mean_excess, f_min, f_max)
    gamma_bar = _weighted_mean(gamma, dst_weight)
    safe_gbar = jnp.where(gamma_bar > zero, gamma_bar, one)
    shift = jnp.where(gamma_bar > zero, (gamma / safe_gbar) * mean_excess, zero)
    remapped = nan_when_false(feasible, jnp.clip(prelim - shift, f_min, f_max))
    return remapped, remapped - target_mean


@overload
def conservative_remap(
    remapper: SeparableRemapper | ELLPACKRemapper,
    field: jax.Array,
    *,
    correction: RemapCorrection = "uniform",
    src_mask: jax.Array | None = None,
    dst_mask: jax.Array | None = None,
    area_scale: jax.Array | float = 1.0,
    return_perturbation: Literal[False] = False,
) -> jax.Array: ...


@overload
def conservative_remap(
    remapper: SeparableRemapper | ELLPACKRemapper,
    field: jax.Array,
    *,
    correction: RemapCorrection = "uniform",
    src_mask: jax.Array | None = None,
    dst_mask: jax.Array | None = None,
    area_scale: jax.Array | float = 1.0,
    return_perturbation: Literal[True],
) -> tuple[jax.Array, jax.Array]: ...


def conservative_remap(
    remapper: SeparableRemapper | ELLPACKRemapper,
    field: jax.Array,
    *,
    correction: RemapCorrection = "uniform",
    src_mask: jax.Array | None = None,
    dst_mask: jax.Array | None = None,
    area_scale: jax.Array | float = 1.0,
    return_perturbation: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    r"""Remap ``field`` conservatively with baseline shift and true-area post-correction.

    Shifts ``field`` by its true-area source mean :math:`\bar{F}_s` prior to matrix
    application (Taylor 2024 Eq. 13) so constant fields are preserved bit-exactly in
    ``float32`` and small perturbations retain full significand precision. Defaults to
    ``correction="uniform"`` so true-area global integrals are conserved even when
    true cell areas differ from overlap areas.

    Args:
        remapper: :class:`SeparableRemapper` or :class:`ELLPACKRemapper`.
        field: Source grid field matching ``remapper.src_areas.shape``.
        correction: Conservation post-correction mode: ``"uniform"`` (default, Eq. 17,
            :math:`\gamma_j = 1`, conserves true-area mean), ``"anomaly"`` (Eq. 13 baseline
            shift only; conserves true-area mean only when overlap areas match true areas),
            ``"multiplicative"`` (Eq. 19, for non-negative fields), or ``"monotone"``
            (one-sided headroom-exponent variant of Eq. 20 preserving ``[f_min, f_max]``;
            returns ``NaN`` when ``area_scale`` makes ``target_mean`` infeasible).
        src_mask: Optional unmasked source area fractions :math:`f_{si} \in [0, 1]`.
        dst_mask: Optional unmasked destination area fractions :math:`f_{dj} \in [0, 1]`.
        area_scale: Optional global-integral scaling factor :math:`c` (Eq. 21, default ``1.0``).
        return_perturbation: If ``True``, return ``(baseline, perturbation)`` so multi-step
            ``float32`` remapping stays in perturbation space without re-absorbing ``baseline``.

    Returns:
        Remapped destination field (or ``(baseline, perturbation)`` if ``return_perturbation``).

    Raises:
        ValueError: If ``correction`` is not one of the four supported modes.
    """
    if correction not in ("anomaly", "uniform", "multiplicative", "monotone"):
        raise ValueError(
            "correction must be 'anomaly', 'uniform', 'multiplicative', or 'monotone'; "
            f"got {correction!r}."
        )

    dtype = field.dtype
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    scale = jnp.asarray(area_scale, dtype=dtype)

    f_src = jnp.ones_like(field) if src_mask is None else src_mask.astype(dtype)
    src_weight = f_src * remapper.src_areas.astype(dtype)
    # Sterbenz-shifted two-pass weighted mean avoids O(baseline * u) summation cancellation.
    flat_field = field.reshape(-1)
    flat_active = src_weight.reshape(-1) > zero
    first_active_idx = jnp.argmax(flat_active)
    anchor = jnp.where(jnp.any(flat_active), flat_field[first_active_idx], zero)
    shifted = field - anchor
    mean_shift = _weighted_mean(shifted, src_weight)
    baseline = anchor + mean_shift
    anomaly = shifted - mean_shift

    if src_mask is None:
        pert = remapper.apply_raw(anomaly)
        f_dst_est = jnp.ones_like(pert)
    else:
        f_dst_est = remapper.apply_raw(f_src)
        pos_f = f_dst_est > zero
        safe_f = jnp.where(pos_f, f_dst_est, one)
        pert = jnp.where(pos_f, remapper.apply_raw(f_src * anomaly) / safe_f, zero)

    f_dst = f_dst_est if dst_mask is None else dst_mask.astype(dtype)
    dst_weight = f_dst * remapper.dst_areas.astype(dtype)
    target_mean = scale * baseline
    remapped, pert_out = _apply_post_correction(
        field,
        src_weight,
        dst_weight,
        baseline,
        target_mean,
        pert,
        correction=correction,
        scale=scale,
    )
    return (target_mean, pert_out) if return_perturbation else remapped


__all__ = [
    "ELLPACKRemapper",
    "RemapCorrection",
    "SeparableRemapper",
    "conservative_remap",
]
