r"""Local Jacobian SVD practical identifiability analysis (Brun et al. 2001).

Evaluates the dimensionless scaled sensitivity matrix

.. math::

    S_{ij} = \frac{\theta_j}{\sigma_{y,i}} \frac{\partial y_i(\theta)}{\partial \theta_j}

via forward-mode linearization (:func:`jax.linearize` paired with
:func:`substrax.jacobians.materialize_linear_map`), computes per-parameter root-mean-square
sensitivities :math:`\delta_j^{\mathrm{msqr}} = \|S_{:,j}\|_2 / \sqrt{n_{\mathrm{obs}}}`,
column-normalized singular values, and the collinearity index
:math:`\gamma_K = 1 / \sigma_{\min}(\tilde{S}_K)`.

Reference:
    Brun, R., Reichert, P., & Künsch, H. R. (2001). "Practical identifiability analysis
    of large environmental simulation models." *Water Resources Research* 37(4),
    1015-1030.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import struct
from jax.core import Tracer
from substrax.jacobians import materialize_linear_map
from substrax.math import safe_norm, working_float_dtype


if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike


@struct.dataclass(slots=True, kw_only=True)
class IdentifiabilityResult:
    """PyTree container for local Jacobian SVD practical identifiability diagnostics.

    Attributes:
        sensitivity_matrix: Scaled sensitivity matrix ``S`` of shape ``(n_obs, n_params)``.
        normalized_sensitivity: Column-unit-norm matrix ``S_tilde`` of shape
            ``(n_obs, n_params)`` (zero columns where ``column_norms == 0``).
        column_norms: Per-parameter RMS sensitivity ``||S[:, j]||_2 / sqrt(n_obs)``,
            shape ``(n_params,)``.
        singular_values: Singular values of ``normalized_sensitivity`` in descending order.
        raw_singular_values: Singular values of ``sensitivity_matrix`` in descending order.
        collinearity_index: Brun et al. (2001) collinearity index
            ``gamma_K = 1 / sigma_min(S_tilde)`` (``+inf`` when rank-deficient).
        condition_number: Ratio ``sigma_max(S) / sigma_min(S)`` (``+inf`` when singular).
        identifiable_mask: Boolean ``(n_params,)`` mask marking parameters with
            ``column_norms >= norm_threshold``.
    """

    sensitivity_matrix: jax.Array
    normalized_sensitivity: jax.Array
    column_norms: jax.Array
    singular_values: jax.Array
    raw_singular_values: jax.Array
    collinearity_index: jax.Array
    condition_number: jax.Array
    identifiable_mask: jax.Array


def collinearity_index_for_subset(
    normalized_sensitivity: jax.Array,
    subset_indices: ArrayLike,
) -> jax.Array:
    """Compute Brun et al. (2001) collinearity index ``gamma_K`` for a parameter subset.

    Args:
        normalized_sensitivity: Column-normalized sensitivity matrix ``(n_obs, n_params)``.
        subset_indices: 1-D integer indices selecting ``K >= 1`` parameter columns.

    Returns:
        Scalar collinearity index ``1 / sigma_min(S_tilde[:, K])`` (``+inf`` when
        rank-deficient or ``n_obs < K``).

    Raises:
        ValueError: If ``normalized_sensitivity`` is not 2-D or ``subset_indices`` is empty.
    """
    if normalized_sensitivity.ndim != 2:
        raise ValueError(
            "normalized_sensitivity must be 2-D (n_obs, n_params); "
            f"got shape {normalized_sensitivity.shape}."
        )
    idx = jnp.asarray(subset_indices, dtype=jnp.int32)
    if idx.ndim != 1 or idx.shape[0] < 1:
        raise ValueError(
            f"subset_indices must be a non-empty 1-D integer array; got shape {idx.shape}."
        )
    sub = normalized_sensitivity[:, idx]
    dtype = sub.dtype
    if sub.shape[0] < sub.shape[1]:
        return jnp.asarray(jnp.inf, dtype=dtype)
    svals = jnp.linalg.svd(sub, full_matrices=False, compute_uv=False)
    min_sv = svals[-1]
    one = jnp.asarray(1.0, dtype=dtype)
    inf_val = jnp.asarray(jnp.inf, dtype=dtype)
    pos = min_sv > jnp.asarray(0.0, dtype=dtype)
    safe_min = jnp.where(pos, min_sv, one)
    return jnp.where(pos, one / safe_min, inf_val)


def _resolve_identifiability_scales(
    params: jax.Array,
    *,
    n_obs: int,
    param_scales: ArrayLike | None,
    output_scales: ArrayLike | None,
) -> tuple[jax.Array, jax.Array]:
    """Validate and resolve parameter and output scaling vectors."""
    dtype = params.dtype
    n_params = int(params.shape[0])
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    if param_scales is None:
        p_scale = jnp.where(params != zero, jnp.abs(params), one)
    else:
        p_scale = jnp.asarray(param_scales, dtype=dtype)
        if p_scale.shape != (n_params,):
            raise ValueError(f"param_scales must have shape {(n_params,)}; got {p_scale.shape}.")

    if output_scales is None:
        o_scale = jnp.ones((n_obs,), dtype=dtype)
    else:
        o_scale = jnp.asarray(output_scales, dtype=dtype).ravel()
        if o_scale.shape != (n_obs,):
            raise ValueError(
                f"output_scales must have {n_obs} entries matching flattened model output; "
                f"got shape {o_scale.shape}."
            )
        if not isinstance(o_scale, Tracer) and not bool(jnp.all(o_scale > 0.0)):
            raise ValueError("output_scales must be strictly positive.")
    return p_scale, o_scale


def jacobian_identifiability(
    model: Callable[[jax.Array], jax.Array],
    params: ArrayLike,
    *,
    param_scales: ArrayLike | None = None,
    output_scales: ArrayLike | None = None,
    norm_threshold: float = 1e-3,
    batch_size: int | None = None,
) -> IdentifiabilityResult:
    """Evaluate local Jacobian SVD practical identifiability at ``params``.

    Builds the Jacobian ``J = d model / d params`` using forward-mode linearization
    (:func:`jax.linearize` + :func:`substrax.jacobians.materialize_linear_map`), applies
    optional parameter/output scaling ``S_ij = (param_scale_j / output_scale_i) J_ij``,
    and returns column RMS sensitivities, SVD spectra, Brun et al. (2001) collinearity
    index ``gamma_K``, and an identifiability freeze mask.

    Args:
        model: Pure-JAX callable mapping 1-D parameter vector ``(n_params,)`` to model
            predictions (flattened to ``(n_obs,)``).
        params: 1-D nominal parameter vector ``(n_params,)``.
        param_scales: Optional 1-D parameter scaling vector ``(n_params,)``; defaults to
            ``params`` (dimensionless relative parameter scaling ``theta_j``) with zero
            entries replaced by ``1.0`` so zero-valued parameters retain unscaled columns.
        output_scales: Optional positive output scaling vector matching flattened outputs
            (e.g., observation standard deviations ``sigma_y``); defaults to ones.
        norm_threshold: Non-negative threshold on ``column_norms`` defining
            ``identifiable_mask``.
        batch_size: Optional column-chunk size forwarded to
            :func:`substrax.jacobians.materialize_linear_map` to bound peak memory.

    Returns:
        :class:`IdentifiabilityResult` PyTree.

    Raises:
        ValueError: If ``params`` is not non-empty 1-D, scales mismatch, or
            ``norm_threshold < 0``.
    """
    if isinstance(norm_threshold, bool) or not (
        math.isfinite(norm_threshold) and norm_threshold >= 0.0
    ):
        raise ValueError(f"norm_threshold must be finite and >= 0; got {norm_threshold!r}.")

    p_raw = jnp.asarray(params)
    if p_raw.ndim != 1 or p_raw.shape[0] < 1:
        raise ValueError(f"params must be a non-empty 1-D array; got shape {p_raw.shape}.")
    dtype = working_float_dtype(p_raw.dtype)
    p = p_raw.astype(dtype)
    n_params = int(p.shape[0])

    def _flat_model(theta: jax.Array) -> jax.Array:
        return jnp.asarray(model(theta), dtype=dtype).ravel()

    y0, jvp_fn = jax.linearize(_flat_model, p)
    n_obs = int(y0.shape[0])
    if n_obs < 1:
        raise ValueError("model(params) must produce at least one scalar observation.")

    jac = materialize_linear_map(jvp_fn, n_params, dtype, batch_size=batch_size)
    p_scale, o_scale = _resolve_identifiability_scales(
        p, n_obs=n_obs, param_scales=param_scales, output_scales=output_scales
    )
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    sens = (jac * p_scale[None, :]) / o_scale[:, None]
    col_l2 = jax.vmap(safe_norm, in_axes=1)(sens)
    col_norms = col_l2 / jnp.sqrt(jnp.asarray(float(n_obs), dtype=dtype))
    norm_sens = jnp.where(
        (col_l2 > zero)[None, :], sens / jnp.where(col_l2 > zero, col_l2, one)[None, :], zero
    )

    raw_sv = jnp.linalg.svd(sens, full_matrices=False, compute_uv=False)
    norm_sv = jnp.linalg.svd(norm_sens, full_matrices=False, compute_uv=False)

    inf_val = jnp.asarray(jnp.inf, dtype=dtype)
    if n_obs < n_params:
        collinearity, cond = inf_val, inf_val
    else:
        pos_norm = norm_sv[-1] > zero
        collinearity = jnp.where(pos_norm, one / jnp.where(pos_norm, norm_sv[-1], one), inf_val)
        pos_raw = raw_sv[-1] > zero
        cond = jnp.where(pos_raw, raw_sv[0] / jnp.where(pos_raw, raw_sv[-1], one), inf_val)

    return IdentifiabilityResult(
        sensitivity_matrix=sens,
        normalized_sensitivity=norm_sens,
        column_norms=col_norms,
        singular_values=norm_sv,
        raw_singular_values=raw_sv,
        collinearity_index=collinearity,
        condition_number=cond,
        identifiable_mask=col_norms >= jnp.asarray(norm_threshold, dtype=dtype),
    )


__all__ = [
    "IdentifiabilityResult",
    "collinearity_index_for_subset",
    "jacobian_identifiability",
]
