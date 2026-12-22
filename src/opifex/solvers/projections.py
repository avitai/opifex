r"""Dtype-strict, scale-safe Euclidean projections onto canonical convex sets.

Provides pure-JAX Euclidean and metric-weighted projections onto the probability
simplex, unweighted-Euclidean weighted simplex, metric-weighted :math:`L^2_w`
simplex, 2-pass cancellation-free weighted mean affine manifold,
:math:`\ell_1` ball, :math:`\ell_2` ball, affine hyperplane, affine
halfspace, and box constraints (directly re-exporting
:func:`optax.projections.projection_box`).

Every custom projection implemented in this module (all projections other than
the direct :func:`optax.projections.projection_box` re-export) is designed to:

* preserve floating-point input dtypes (and promote real integer inputs via
  JAX canonical floating dtypes) under ``jax.numpy_dtype_promotion("strict")``
  and ``jax.enable_x64(True)``,
* avoid overflow, underflow, and catastrophic cancellation at extreme magnitudes
  (e.g. ``1e20``, ``1e-20``, or ``float16`` extremes) via max-magnitude
  rescaling and shift invariance,
* remain free of ``0 / 0`` or ``inf - inf`` NaNs under ``jax.debug_nans(True)``
  and forward/reverse differentiation (including at ``scale = 0``,
  ``radius = 0``, ``x = 0``, ``normal = 0``, and strictly feasible extreme
  halfspaces), and
* signal infeasible constraint specifications (e.g. negative radius/scale,
  non-positive simplex weights, or ``0^T x = b`` with ``b != 0``) via
  :func:`substrax.solver.nan_when_false`.

References:
    * Duchi, J., Shalev-Shwartz, S., Singer, Y., & Chandra, T. (2008). "Efficient
      Projections onto the l1-Ball for Learning in High Dimensions." *ICML 2008*.
    * Condat, L. (2016). "Fast Projection onto the Simplex and the l1 Ball."
      *Math. Program.* 158, 575-585.
    * Perez, G., Barlaud, M., Fillatre, L., & Régin, J.-C. (2020). "A Filtered
      Bucket-Clustering Method for Projection onto the Simplex." *Math. Program.*
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from optax.projections import projection_box
from substrax.solver import nan_when_false


if TYPE_CHECKING:
    from jax import Array
    from jax.typing import ArrayLike


def _as_floating_array(x: ArrayLike) -> Array:
    """Convert real ``x`` to a floating JAX array safely under strict dtype promotion."""
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"Euclidean projections require real-valued inputs, got {arr.dtype}.")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        return arr.astype(jax.dtypes.canonicalize_dtype(jnp.float_))
    return arr


def _normalize_axes(axis: int | tuple[int, ...], ndim: int) -> tuple[int, ...]:
    """Validate and normalize one or more reduction axes into sorted unique ``[0, ndim)``."""
    if ndim < 1:
        raise ValueError(f"Expected array with ndim >= 1, got shape with ndim={ndim}")
    raw = (axis,) if isinstance(axis, int) else axis
    if not raw:
        raise ValueError("axis tuple must be non-empty.")
    normed: list[int] = []
    for ax in raw:
        n_ax = ax + ndim if ax < 0 else ax
        if n_ax < 0 or n_ax >= ndim:
            raise ValueError(f"axis={ax} is out of bounds for array with ndim={ndim}")
        normed.append(n_ax)
    if len(set(normed)) != len(normed):
        raise ValueError(f"Duplicate entries in axis={axis!r}.")
    return tuple(sorted(normed))


def _flatten_reduction_axes(
    arr: Array,
    red_axes: tuple[int, ...],
) -> tuple[Array, tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Permute and flatten ``red_axes`` into the trailing dimension."""
    keep_axes = tuple(i for i in range(arr.ndim) if i not in red_axes)
    perm = keep_axes + red_axes
    inv_perm = tuple(sorted(range(len(perm)), key=perm.__getitem__))
    batch_shape = tuple(arr.shape[i] for i in keep_axes)
    red_shape = tuple(arr.shape[i] for i in red_axes)
    k_len = 1
    for dim in red_shape:
        k_len *= dim
    flat = jnp.transpose(arr, perm).reshape((*batch_shape, k_len))
    return flat, batch_shape, red_shape, inv_perm


def _broadcast_batch_param(
    param: ArrayLike,
    orig_shape: tuple[int, ...],
    red_axes: tuple[int, ...],
    batch_shape: tuple[int, ...],
    dtype: jnp.dtype,
) -> Array:
    """Broadcast scalar, batch-shaped, or keepdim parameter to ``(*batch_shape, 1)``."""
    arr = jnp.asarray(param, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (*batch_shape, 1))
    if arr.ndim == len(orig_shape):
        keep_axes = tuple(i for i in range(len(orig_shape)) if i not in red_axes)
        if any(arr.shape[ax] != 1 for ax in red_axes):
            raise ValueError(
                f"Keepdim parameter shape {arr.shape} must have size 1 on reduced axes {red_axes}."
            )
        squeezed = jnp.transpose(arr, keep_axes + red_axes).reshape(
            tuple(arr.shape[i] for i in keep_axes)
        )
        return jnp.broadcast_to(squeezed, batch_shape)[..., None]
    if arr.ndim <= len(batch_shape):
        return jnp.broadcast_to(arr, batch_shape)[..., None]
    raise ValueError(
        f"Parameter shape {arr.shape} is not broadcastable to batch shape {batch_shape}"
    )


def _normalize_axis(axis: int, ndim: int) -> int:
    """Validate and normalize ``axis`` into ``[0, ndim)``."""
    if ndim < 1:
        raise ValueError(f"Expected array with ndim >= 1, got shape with ndim={ndim}")
    norm = axis + ndim if axis < 0 else axis
    if norm < 0 or norm >= ndim:
        raise ValueError(f"axis={axis} is out of bounds for array with ndim={ndim}")
    return norm


def _safe_norm_parts(
    x: Array,
    *,
    axis: int = -1,
    keepdims: bool = True,
) -> tuple[Array, Array, Array]:
    """Return ``(scale, unit_norm, nonzero)`` with ``||x||_2 = scale * unit_norm``.

    Computes the Euclidean norm without squaring unscaled entries, preventing
    overflow at ``1e20`` and underflow at ``1e-20`` while keeping reverse-mode
    tangents finite at ``x = 0`` under ``jax.debug_nans(True)``.
    """
    dtype = x.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    scale = jnp.max(jnp.abs(x), axis=axis, keepdims=keepdims)
    nonzero = scale > zero
    safe_scale = jnp.where(nonzero, scale, one)
    scaled = jnp.where(nonzero, x / safe_scale, zero)
    norm_sq = jnp.sum(scaled * scaled, axis=axis, keepdims=keepdims)
    unit_norm = jnp.sqrt(jnp.where(nonzero, norm_sq, one))
    return safe_scale, unit_norm, nonzero


def _move_last(x: Array, axis: int) -> tuple[Array, int]:
    """Move ``axis`` to ``-1`` and return ``(moved, normalized_axis)``."""
    norm_axis = _normalize_axis(axis, x.ndim)
    if norm_axis == x.ndim - 1:
        return x, norm_axis
    return jnp.moveaxis(x, norm_axis, -1), norm_axis


def _restore_axis(x: Array, norm_axis: int) -> Array:
    """Restore the last axis back to ``norm_axis``."""
    if norm_axis == x.ndim - 1:
        return x
    return jnp.moveaxis(x, -1, norm_axis)


def _broadcast_scalar_param(
    param: ArrayLike,
    orig_shape: tuple[int, ...],
    norm_axis: int,
    dtype: jnp.dtype,
) -> Array:
    """Broadcast scalar or batch-shaped constraint parameter to ``(*batch_shape, 1)``."""
    arr = jnp.asarray(param, dtype=dtype)
    batch_shape = orig_shape[:norm_axis] + orig_shape[norm_axis + 1 :]
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (*batch_shape, 1))
    if arr.ndim == len(orig_shape):
        moved = arr if norm_axis == arr.ndim - 1 else jnp.moveaxis(arr, norm_axis, -1)
        return jnp.broadcast_to(moved, (*batch_shape, 1))
    if arr.ndim <= len(batch_shape):
        return jnp.broadcast_to(arr, batch_shape)[..., None]
    raise ValueError(
        f"Parameter shape {arr.shape} is not broadcastable to batch shape {batch_shape}"
    )


def projection_simplex(
    x: ArrayLike,
    scale: ArrayLike = 1.0,
    *,
    axis: int = -1,
) -> Array:
    r"""Euclidean projection onto the scaled probability simplex.

    Computes

    .. math::

        \arg\min_{w \ge 0,\; \sum_i w_i = s} \frac{1}{2} \|w - x\|_2^2

    along ``axis`` using the exact :math:`O(n \log n)` sort-and-threshold
    algorithm (Duchi et al. 2008). Input coordinates are shifted by
    :math:`\max(x)` and scaled by :math:`s` prior to sorting, and coordinates
    strictly below ``-1`` in normalized shifted space (provably inactive) are
    masked before cumulative summation so ``cumsum`` can never overflow.

    Args:
        x: Input array of rank ``>= 1``.
        scale: Non-negative simplex sum ``s >= 0`` (scalar or broadcastable to
            the batch shape of ``x``).
        axis: Axis along which simplex coordinates lie.

    Returns:
        Projected array with the same shape and floating dtype as ``x``
        (``NaN`` along slices with invalid ``scale < 0`` or non-finite ``scale``).
    """
    arr = _as_floating_array(x)
    x_m, norm_axis = _move_last(arr, axis)
    dtype = x_m.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    neg_one = -one
    neg_two = jnp.asarray(-2.0, dtype=dtype)
    s = _broadcast_scalar_param(scale, arr.shape, norm_axis, dtype)
    valid = (s >= zero) & jnp.isfinite(s)
    s_pos = valid & (s > zero)
    s_safe = jnp.where(s_pos, s, one)

    # Shift & scale invariance: w* = s * proj_{Delta_1}((x - max(x)) / s).
    # Every coordinate with x - max(x) <= -s is provably inactive (w_i = 0).
    # Divide by stop_gradient(s_safe) and track s via s_norm = s_safe / divisor so
    # reverse-mode AD w.r.t. scale never forms x_shift / s_safe^2 on inactive entries.
    x_shift = x_m - jnp.max(x_m, axis=-1, keepdims=True)
    divisor = jax.lax.stop_gradient(s_safe)
    cand_active = x_shift > -s_safe
    safe_x_shift = jnp.where(cand_active, x_shift, zero)
    x_norm_safe = jnp.where(cand_active, safe_x_shift / divisor, neg_two)
    s_norm = s_safe / divisor

    u = jnp.sort(x_norm_safe, axis=-1)[..., ::-1]
    u_in_range = u > neg_one
    u_for_sum = jnp.where(u_in_range, u, zero)
    cssv = jnp.cumsum(u_for_sum, axis=-1) - s_norm
    ind = jnp.arange(1, x_m.shape[-1] + 1, dtype=dtype)
    raw_cond = u_in_range & ((u - cssv / ind) > zero)
    cond = jax.lax.associative_scan(jnp.logical_and, raw_cond, axis=-1)

    rho = jnp.sum(cond, axis=-1, keepdims=True, dtype=jnp.int32)
    rho_idx = jnp.maximum(rho - jnp.int32(1), jnp.int32(0))
    theta_norm = jnp.take_along_axis(cssv, rho_idx, axis=-1) / jnp.maximum(
        rho, jnp.int32(1)
    ).astype(dtype)
    proj = jnp.maximum(x_norm_safe - theta_norm, zero) * divisor
    proj = jnp.where(s_pos, proj, zero)
    out = nan_when_false(valid, proj)
    return _restore_axis(out, norm_axis)


def _weighted_simplex_ratio_order(
    xk: Array,
    ak: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute exact descending sort order for ``r_i = x_i / a_i`` via ``frexp``."""
    key_dtype = xk.dtype
    zero_k = jnp.zeros((), dtype=key_dtype)
    one_k = jnp.ones((), dtype=key_dtype)
    half_k = jnp.asarray(0.5, dtype=key_dtype)

    abs_x = jnp.abs(xk)
    nz_x = abs_x > zero_k
    mx, ex = jnp.frexp(jnp.where(nz_x, abs_x, one_k))
    ma, ea = jnp.frexp(ak)
    q_raw = mx / ma
    ge_one = q_raw >= one_k
    r_mant = jnp.where(nz_x, jnp.where(ge_one, q_raw * half_k, q_raw), zero_k)
    r_exp = jnp.where(nz_x, (ex - ea) + jnp.where(ge_one, jnp.int32(1), jnp.int32(0)), jnp.int32(0))
    r_sign = jnp.where(
        xk > zero_k, jnp.int32(1), jnp.where(xk < zero_k, jnp.int32(-1), jnp.int32(0))
    )

    sign_key = -r_sign
    exp_key = -r_sign * r_exp
    mant_key = -r_sign.astype(key_dtype) * r_mant
    order = jnp.lexsort((mant_key, exp_key, sign_key), axis=-1)
    return order, r_mant, r_exp, r_sign, nz_x


def _combine_scaled_sq(
    left: tuple[Array, Array], right: tuple[Array, Array]
) -> tuple[Array, Array]:
    """Associative combine for scaled prefix sum of squares ``M^2 * sigma``."""
    m1, s1 = left
    m2, s2 = right
    m = jnp.maximum(m1, m2)
    r1 = m1 / m
    r2 = m2 / m
    return m, s1 * (r1 * r1) + s2 * (r2 * r2)


def _weighted_simplex_active_set(
    x_m: Array,
    w_safe: Array,
    s_safe: Array,
) -> tuple[Array, Array]:
    """Find descending ratio order and exact active-set size ``rho`` without overflow."""
    dtype = x_m.dtype
    key_dtype = dtype if dtype.itemsize >= 4 else jnp.dtype(jnp.float32)
    zero_k = jnp.zeros((), dtype=key_dtype)
    one_k = jnp.ones((), dtype=key_dtype)
    two_k = jnp.asarray(2.0, dtype=key_dtype)
    n_dim = x_m.shape[-1]

    xk = jax.lax.stop_gradient(x_m).astype(key_dtype)
    ak = jax.lax.stop_gradient(w_safe).astype(key_dtype)
    sk = jax.lax.stop_gradient(s_safe).astype(key_dtype)

    order, r_mant, r_exp, r_sign, nz_x = _weighted_simplex_ratio_order(xk, ak)
    if n_dim == 1:
        return order, jnp.ones((*x_m.shape[:-1], 1), dtype=jnp.int32)

    ak_s = jnp.take_along_axis(ak, order, axis=-1)
    rm_s = jnp.take_along_axis(r_mant, order, axis=-1)
    re_s = jnp.take_along_axis(r_exp, order, axis=-1)
    rs_s = jnp.take_along_axis(r_sign, order, axis=-1)
    nz_s = jnp.take_along_axis(nz_x, order, axis=-1)

    m_pref, sig_pref = jax.lax.associative_scan(
        _combine_scaled_sq, (ak_s, jnp.ones_like(ak_s)), axis=-1
    )

    # Exact clamped telescoping gap ratios u_j = min(S_j * (r_j - r_{j+1}) / s, 2).
    nz_l, nz_r = nz_s[..., :-1], nz_s[..., 1:]
    re_l, re_r = re_s[..., :-1], re_s[..., 1:]
    e_hi = jnp.where(nz_l & nz_r, jnp.maximum(re_l, re_r), jnp.where(nz_l, re_l, re_r))
    sh_l = jnp.clip(re_l - e_hi, jnp.int32(-120), jnp.int32(0))
    sh_r = jnp.clip(re_r - e_hi, jnp.int32(-120), jnp.int32(0))
    val_l = jnp.where(
        nz_l, rs_s[..., :-1].astype(key_dtype) * jnp.ldexp(rm_s[..., :-1], sh_l), zero_k
    )
    val_r = jnp.where(
        nz_r, rs_s[..., 1:].astype(key_dtype) * jnp.ldexp(rm_s[..., 1:], sh_r), zero_k
    )
    diff_m = jnp.maximum(val_l - val_r, zero_k)
    pos_diff = (nz_l | nz_r) & (diff_m > zero_k)
    dm, de = jnp.frexp(jnp.where(pos_diff, diff_m, one_k))

    mm, em = jnp.frexp(m_pref[..., :-1])
    ms, es = jnp.frexp(sig_pref[..., :-1])
    msc, esc = jnp.frexp(sk)
    ratio_mant = (ms * (mm * mm) * dm) / msc
    ratio_exp = (es + jnp.int32(2) * em + e_hi + de) - esc
    clamped_exp = jnp.clip(ratio_exp, jnp.int32(-100), jnp.int32(10))
    u_j = jnp.where(
        ~pos_diff,
        zero_k,
        jnp.where(
            ratio_exp > jnp.int32(10),
            two_k,
            jnp.where(
                ratio_exp < jnp.int32(-100),
                zero_k,
                jnp.minimum(jnp.ldexp(ratio_mant, clamped_exp), two_k),
            ),
        ),
    )
    phi_tail = jnp.cumsum(u_j, axis=-1)
    phi_over_s = jnp.concatenate([jnp.zeros_like(phi_tail[..., :1]), phi_tail], axis=-1)
    cond = jax.lax.associative_scan(jnp.logical_and, phi_over_s < one_k, axis=-1)
    rho = jnp.maximum(jnp.sum(cond, axis=-1, keepdims=True, dtype=jnp.int32), jnp.int32(1))
    return order, rho


def _solve_weighted_simplex_active(
    x_s: Array,
    a_s: Array,
    rho: Array,
    s_safe: Array,
    active: Array,
) -> Array:
    """Solve active-set Euclidean weighted simplex with active-set max-weight scaling."""
    dtype = x_s.dtype
    key_dtype = dtype if dtype.itemsize >= 4 else jnp.dtype(jnp.float32)
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    zero_k = jnp.zeros((), dtype=key_dtype)
    one_k = jnp.ones((), dtype=key_dtype)
    a_act_max = jnp.max(jnp.where(active, a_s, zero), axis=-1, keepdims=True)
    a_act_safe = jax.lax.stop_gradient(jnp.where(a_act_max > zero, a_act_max, one))
    u_a = jnp.where(active, a_s / a_act_safe, zero)
    u_sq_sum = jnp.sum(u_a * u_a, axis=-1, keepdims=True)

    rho_idx = rho - jnp.int32(1)
    a_rho = jnp.take_along_axis(a_s, rho_idx, axis=-1)
    x_rho = jnp.take_along_axis(x_s, rho_idx, axis=-1)

    # Guard shift-by-r_rho via frexp exponent bounds before forming (a_s / a_rho) * x_rho
    # so inf * 0 or inf - inf can never occur under jax.debug_nans(True).
    _, ea_s = jnp.frexp(jax.lax.stop_gradient(a_s).astype(key_dtype))
    _, ea_rho = jnp.frexp(jax.lax.stop_gradient(a_rho).astype(key_dtype))
    x_rho_abs = jnp.abs(jax.lax.stop_gradient(x_rho).astype(key_dtype))
    _, ex_rho = jnp.frexp(jnp.where(x_rho_abs > zero_k, x_rho_abs, one_k))
    max_exp = jnp.int32(jnp.finfo(dtype).maxexp - 4)
    ratio_exp = ea_s - ea_rho
    term_safe = (~active) | (
        (ratio_exp < max_exp) & ((x_rho_abs == zero_k) | ((ratio_exp + ex_rho) < max_exp))
    )
    can_shift = jnp.all(term_safe, axis=-1, keepdims=True)
    shift_mask = active & can_shift
    safe_a_s = jnp.where(shift_mask, a_s, zero)
    safe_a_rho = jnp.where(shift_mask, a_rho, one)
    safe_x_rho = jnp.where(shift_mask, x_rho, zero)
    delta_s = jnp.where(shift_mask, x_s - (safe_a_s / safe_a_rho) * safe_x_rho, zero)
    safe_x_act = jnp.where(active, x_s, zero)

    num_shifted = (s_safe / a_act_safe) - jnp.sum(u_a * delta_s, axis=-1, keepdims=True)
    w_shifted = jnp.where(active, delta_s + (num_shifted / u_sq_sum) * u_a, zero)
    num_direct = (s_safe / a_act_safe) - jnp.sum(u_a * safe_x_act, axis=-1, keepdims=True)
    w_direct = jnp.where(active, safe_x_act + (num_direct / u_sq_sum) * u_a, zero)
    return jnp.maximum(jnp.where(can_shift, w_shifted, w_direct), zero)


def _solve_metric_simplex_active(
    u_s: Array,
    w_s: Array,
    rho: Array,
    s_safe: Array,
    active_s: Array,
) -> Array:
    """Solve active-set weighted-L2 metric simplex with 1-step compensated refinement."""
    dtype = u_s.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    w_act_max = jnp.max(jnp.where(active_s, w_s, zero), axis=-1, keepdims=True)
    w_act_safe = jnp.where(w_act_max > zero, w_act_max, one)
    u_w = jnp.where(active_s, w_s / w_act_safe, zero)
    w_sum = jnp.sum(u_w, axis=-1, keepdims=True)
    safe_w_sum = jnp.where(w_sum > zero, w_sum, one)

    rho_idx = rho - jnp.int32(1)
    u_rho = jnp.take_along_axis(u_s, rho_idx, axis=-1)
    d_q = jnp.where(active_s, u_s - u_rho, zero)
    target_act = s_safe / w_act_safe
    delta_tau = (target_act - jnp.sum(u_w * d_q, axis=-1, keepdims=True)) / safe_w_sum
    q_first = jnp.where(active_s, jnp.maximum(d_q + delta_tau, zero), zero)

    # Single compensated residual refinement eliminates float32 weighted-sum drift.
    res_tau = (target_act - jnp.sum(u_w * q_first, axis=-1, keepdims=True)) / safe_w_sum
    return jnp.where(active_s, jnp.maximum(q_first + res_tau, zero), zero)


def projection_weighted_simplex(
    x: ArrayLike,
    weights: ArrayLike,
    scale: ArrayLike = 1.0,
    *,
    axis: int = -1,
) -> Array:
    r"""Euclidean projection onto a positively weighted simplex.

    Computes

    .. math::

        \arg\min_{w \ge 0,\; \sum_i a_i w_i = s} \frac{1}{2} \|w - x\|_2^2

    along ``axis`` for strictly positive weights :math:`a_i > 0` and
    :math:`s \ge 0`. Uses exact monotonic breakpoint accumulation over sorted
    ratios :math:`r_i = x_i / a_i` with active-set max-weight rescaling so
    extreme weights (``1e20``, ``1e-20``, or mixed ``[1e20, 1e-20]``) never
    overflow, underflow, or cancel catastrophically.

    Args:
        x: Input array of rank ``>= 1``.
        weights: Strictly positive weights ``a > 0`` broadcastable to ``x.shape``.
        scale: Non-negative target weighted sum ``s >= 0``.
        axis: Axis along which simplex coordinates lie.

    Returns:
        Projected array with the same shape and floating dtype as ``x``
        (``NaN`` along slices with non-positive/non-finite weights or invalid ``scale``).
    """
    arr = _as_floating_array(x)
    x_m, norm_axis = _move_last(arr, axis)
    dtype = x_m.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    n_dim = x_m.shape[-1]

    w_raw = jnp.broadcast_to(jnp.asarray(weights, dtype=dtype), arr.shape)
    w_m = w_raw if norm_axis == arr.ndim - 1 else jnp.moveaxis(w_raw, norm_axis, -1)
    s = _broadcast_scalar_param(scale, arr.shape, norm_axis, dtype)

    weights_valid = jnp.all((w_m > zero) & jnp.isfinite(w_m), axis=-1, keepdims=True)
    valid = weights_valid & (s >= zero) & jnp.isfinite(s)
    s_pos = valid & (s > zero)
    w_safe = jnp.where(valid, w_m, one)
    s_safe = jnp.where(s_pos, s, one)

    order, rho = _weighted_simplex_active_set(x_m, w_safe, s_safe)
    a_s = jnp.take_along_axis(w_safe, order, axis=-1)
    x_s = jnp.take_along_axis(x_m, order, axis=-1)
    active = jnp.arange(n_dim, dtype=jnp.int32) < rho

    # Solve for the active-set projection using active-set max-weight scaling so
    # sum(u_i^2) >= 1 ALWAYS (never divides by 0 and never overflows).
    w_s = _solve_weighted_simplex_active(x_s, a_s, rho, s_safe, active)
    inv_order = jnp.argsort(order, axis=-1)
    proj = jnp.take_along_axis(w_s, inv_order, axis=-1)
    proj = jnp.where(s_pos, proj, zero)
    out = nan_when_false(valid, proj)
    return _restore_axis(out, norm_axis)


def projection_metric_simplex(
    x: ArrayLike,
    weights: ArrayLike,
    scale: ArrayLike = 1.0,
    *,
    axis: int | tuple[int, ...] = -1,
) -> Array:
    r"""Weighted-:math:`L^2` metric projection onto the non-negative weighted simplex.

    Computes

    .. math::

        \arg\min_{q \ge 0,\; \sum_i w_i q_i = s} \frac{1}{2} \sum_i w_i (q_i - x_i)^2

    over ``axis`` for non-negative quadrature or area weights :math:`w_i \ge 0`
    and target integral :math:`s \ge 0`. Unlike :func:`projection_weighted_simplex`
    (which minimizes the unweighted Euclidean norm and shifts coordinates
    proportionally to :math:`a_i`), minimizing the metric-weighted :math:`L^2_w`
    norm produces a **uniform shift** :math:`q_i = \max(x_i + \tau^\star, 0)` on
    active positive-weight coordinates (:math:`w_i > 0`).

    Zero-weight entries (:math:`w_i = 0`) are masked cleanly out of the active set
    with ``stop_gradient`` double-where protection (so masked-cell ``NaN`` values
    never poison reverse-mode gradients), and a single compensated residual
    refinement pass eliminates ``float32`` weighted-sum drift.

    Args:
        x: Input array of rank ``>= 1``.
        weights: Non-negative weights ``w >= 0`` broadcastable to ``x.shape``.
        scale: Non-negative target weighted integral ``s >= 0`` (scalar or
            broadcastable to the unreduced batch shape).
        axis: Single axis or tuple of axes over which the weighted simplex is formed.

    Returns:
        Projected array with the same shape and floating dtype as ``x``
        (``NaN`` along slices with negative/non-finite weights, negative/non-finite
        ``scale``, or ``scale > 0`` when all weights are zero).
    """
    arr = _as_floating_array(x)
    dtype = arr.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    red_axes = _normalize_axes(axis, arr.ndim)

    w_arr = jnp.broadcast_to(jnp.asarray(weights, dtype=dtype), arr.shape)
    q_flat, batch_shape, red_shape, inv_perm = _flatten_reduction_axes(arr, red_axes)
    w_flat, _, _, _ = _flatten_reduction_axes(w_arr, red_axes)
    k_len = q_flat.shape[-1]
    s = _broadcast_batch_param(scale, arr.shape, red_axes, batch_shape, dtype)

    weights_nonneg = jnp.all((w_flat >= zero) & jnp.isfinite(w_flat), axis=-1, keepdims=True)
    has_w = (w_flat > zero) & jnp.isfinite(w_flat)
    any_w = jnp.any(has_w, axis=-1, keepdims=True)
    s_valid = (s >= zero) & jnp.isfinite(s)
    valid = weights_nonneg & s_valid & ((s == zero) | any_w)
    s_pos = valid & (s > zero) & any_w

    safe_q = jnp.where(has_w, q_flat, jax.lax.stop_gradient(jnp.zeros_like(q_flat)))
    safe_w = jnp.where(has_w, w_flat, zero)
    s_safe = jnp.where(s_pos, s, one)

    w_max = jnp.max(safe_w, axis=-1, keepdims=True)
    w_max_safe = jnp.where(any_w & (w_max > zero), w_max, one)
    w_norm = safe_w / w_max_safe
    s_tilde = s_safe / w_max_safe

    # Push zero-weight entries strictly to the tail so masked values never enter the active set.
    sort_key = jnp.where(has_w, -safe_q, jnp.asarray(jnp.inf, dtype=dtype))
    order = jax.lax.stop_gradient(jnp.argsort(sort_key, axis=-1))
    u_s = jnp.take_along_axis(safe_q, order, axis=-1)
    w_s = jnp.take_along_axis(safe_w, order, axis=-1)
    wn_s = jnp.take_along_axis(w_norm, order, axis=-1)
    hw_s = jnp.take_along_axis(has_w, order, axis=-1)

    # Monotonic non-negative KKT breakpoint sum: Phi(u_k) = sum_{j < k} W_j (u_j - u_{j+1}).
    cum_wn = jnp.cumsum(wn_s, axis=-1)
    if k_len > 1:
        both_hw = hw_s[..., :-1] & hw_s[..., 1:]
        du = jnp.where(both_hw, jnp.maximum(u_s[..., :-1] - u_s[..., 1:], zero), zero)
        phi_tail = jnp.cumsum(cum_wn[..., :-1] * du, axis=-1)
        phi_tilde = jnp.concatenate([jnp.zeros_like(phi_tail[..., :1]), phi_tail], axis=-1)
    else:
        phi_tilde = jnp.zeros_like(wn_s)

    raw_cond = hw_s & (phi_tilde < s_tilde)
    cond = jax.lax.stop_gradient(jax.lax.associative_scan(jnp.logical_and, raw_cond, axis=-1))
    rho = jnp.maximum(jnp.sum(cond, axis=-1, keepdims=True, dtype=jnp.int32), jnp.int32(1))
    active_s = jax.lax.stop_gradient((jnp.arange(k_len, dtype=jnp.int32) < rho) & hw_s)

    q_s = _solve_metric_simplex_active(u_s, w_s, rho, s_safe, active_s)
    inv_order = jax.lax.stop_gradient(jnp.argsort(order, axis=-1))
    proj_flat = jnp.take_along_axis(q_s, inv_order, axis=-1)
    proj_flat = jnp.where(s_pos, proj_flat, zero)
    out_flat = nan_when_false(valid, proj_flat)
    return jnp.transpose(out_flat.reshape((*batch_shape, *red_shape)), inv_perm)


def projection_weighted_mean(
    x: ArrayLike,
    reference: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    axis: int | tuple[int, ...] = -1,
) -> Array:
    r"""Two-pass cancellation-free weighted-:math:`L^2` affine mean projection.

    Computes

    .. math::

        \arg\min_{q} \frac{1}{2} \sum_i w_i (q_i - x_i)^2
        \quad \text{s.t.} \quad \sum_i w_i q_i = \sum_i w_i r_i

    over ``axis`` by applying two compensated uniform-offset passes
    :math:`\delta^{(k)} = \sum_i w_i (r_i - q_i^{(k-1)}) / \sum_i w_i`. Subtracting
    ``reference - x`` prior to reduction and refining the residual eliminates
    catastrophic background cancellation (e.g., ``1e5`` offset fields in ``float32``).

    Zero-weight entries (:math:`w_i = 0`) are excluded from the weighted mean with
    ``stop_gradient`` double-where NaN protection and zeroed in the output.

    Args:
        x: Input array of rank ``>= 1``.
        reference: Reference field broadcastable to ``x.shape`` (or a target scalar /
            batch-shaped weighted mean broadcastable to the unreduced batch shape).
        weights: Optional non-negative weights ``w >= 0`` broadcastable to ``x.shape``.
            ``None`` uses uniform weights ``1``.
        axis: Single axis or tuple of axes over which the weighted mean is matched.

    Returns:
        Projected array with the same shape and floating dtype as ``x``
        (``NaN`` along slices with negative/non-finite weights or zero total weight).
    """
    arr = _as_floating_array(x)
    dtype = arr.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    red_axes = _normalize_axes(axis, arr.ndim)

    x_flat, batch_shape, red_shape, inv_perm = _flatten_reduction_axes(arr, red_axes)
    k_len = x_flat.shape[-1]

    ref_raw = (
        reference
        if isinstance(reference, jax.Array) and reference.dtype == dtype
        else jnp.asarray(reference, dtype=dtype)
    )
    if ref_raw.ndim == 0:
        ref_flat = jnp.broadcast_to(ref_raw, (*batch_shape, k_len))
    elif ref_raw.ndim <= len(batch_shape) and all(
        s in (1, d)
        for s, d in zip(
            ref_raw.shape,
            batch_shape[len(batch_shape) - ref_raw.ndim :],
            strict=True,
        )
    ):
        ref_flat = jnp.broadcast_to(
            jnp.broadcast_to(ref_raw, batch_shape)[..., None], (*batch_shape, k_len)
        )
    else:
        ref_b = jnp.broadcast_to(ref_raw, arr.shape)
        ref_flat, _, _, _ = _flatten_reduction_axes(ref_b, red_axes)

    if weights is None:
        w_flat = jnp.ones_like(x_flat)
    else:
        w_b = jnp.broadcast_to(jnp.asarray(weights, dtype=dtype), arr.shape)
        w_flat, _, _, _ = _flatten_reduction_axes(w_b, red_axes)

    weights_nonneg = jnp.all((w_flat >= zero) & jnp.isfinite(w_flat), axis=-1, keepdims=True)
    has_w = (w_flat > zero) & jnp.isfinite(w_flat)
    any_w = jnp.any(has_w, axis=-1, keepdims=True)
    valid = weights_nonneg & any_w

    safe_x = jnp.where(has_w, x_flat, jax.lax.stop_gradient(jnp.zeros_like(x_flat)))
    safe_ref = jnp.where(has_w, ref_flat, jax.lax.stop_gradient(jnp.zeros_like(ref_flat)))
    w_max = jnp.max(jnp.where(has_w, w_flat, zero), axis=-1, keepdims=True)
    w_max_safe = jnp.where(any_w & (w_max > zero), w_max, one)
    w_norm = jnp.where(has_w, w_flat / w_max_safe, zero)
    w_sum = jnp.sum(w_norm, axis=-1, keepdims=True)
    safe_w_sum = jnp.where(w_sum > zero, w_sum, one)

    delta1 = jnp.sum((safe_ref - safe_x) * w_norm, axis=-1, keepdims=True) / safe_w_sum
    x_mid_active = safe_x + delta1
    delta2 = jnp.sum((safe_ref - x_mid_active) * w_norm, axis=-1, keepdims=True) / safe_w_sum
    proj_flat = jnp.where(has_w, x_mid_active + delta2, zero)
    out_flat = nan_when_false(valid, proj_flat)
    return jnp.transpose(out_flat.reshape((*batch_shape, *red_shape)), inv_perm)


def projection_l1_ball(
    x: ArrayLike,
    radius: ArrayLike = 1.0,
    *,
    axis: int = -1,
) -> Array:
    r"""Euclidean projection onto the :math:`\ell_1` ball ``{w : ||w||_1 <= radius}``.

    Computes

    .. math::

        \arg\min_{\|w\|_1 \le r} \frac{1}{2} \|w - x\|_2^2

    along ``axis`` via Duchi et al. (2008), checking interior membership with
    max-magnitude rescaling so large inputs never overflow.

    Args:
        x: Input array of rank ``>= 1``.
        radius: Non-negative ball radius ``r >= 0``.
        axis: Axis along which vector coordinates lie.

    Returns:
        Projected array with the same shape and floating dtype as ``x``
        (``NaN`` along slices with ``radius < 0`` or non-finite ``radius``).
    """
    arr = _as_floating_array(x)
    x_m, norm_axis = _move_last(arr, axis)
    dtype = x_m.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    r = _broadcast_scalar_param(radius, arr.shape, norm_axis, dtype)
    valid = (r >= zero) & jnp.isfinite(r)
    r_pos = valid & (r > zero)

    abs_x = jnp.abs(x_m)
    scale = jnp.max(abs_x, axis=-1, keepdims=True)
    nonzero = scale > zero
    safe_scale = jnp.where(nonzero, scale, one)
    scaled_l1 = jnp.sum(jnp.where(nonzero, abs_x / safe_scale, zero), axis=-1, keepdims=True)
    inside = (~nonzero) | (scaled_l1 <= r / safe_scale)

    simplex_abs = projection_simplex(abs_x, scale=jnp.where(r_pos, r, one), axis=-1)
    projected = jnp.sign(x_m) * simplex_abs
    res = jnp.where(r_pos, jnp.where(inside, x_m, projected), zero)
    out = nan_when_false(valid, res)
    return _restore_axis(out, norm_axis)


def projection_l2_ball(
    x: ArrayLike,
    radius: ArrayLike = 1.0,
    *,
    axis: int = -1,
) -> Array:
    r"""Euclidean projection onto the :math:`\ell_2` ball ``{w : ||w||_2 <= radius}``.

    Computes

    .. math::

        \arg\min_{\|w\|_2 \le r} \frac{1}{2} \|w - x\|_2^2

    along ``axis`` using max-magnitude rescaling so ``1e20`` and ``1e-20`` inputs
    neither overflow nor underflow and ``x = 0`` / ``radius = 0`` maintain finite
    gradients under ``jax.debug_nans(True)``.

    Args:
        x: Input array of rank ``>= 1``.
        radius: Non-negative ball radius ``r >= 0``.
        axis: Axis along which vector coordinates lie.

    Returns:
        Projected array with the same shape and floating dtype as ``x``
        (``NaN`` along slices with ``radius < 0`` or non-finite ``radius``).
    """
    arr = _as_floating_array(x)
    x_m, norm_axis = _move_last(arr, axis)
    dtype = x_m.dtype
    zero = jnp.zeros((), dtype=dtype)
    r = _broadcast_scalar_param(radius, arr.shape, norm_axis, dtype)
    valid = (r >= zero) & jnp.isfinite(r)
    r_pos = valid & (r > zero)

    safe_scale, unit_norm, nonzero = _safe_norm_parts(x_m, axis=-1, keepdims=True)
    outside = nonzero & (unit_norm > r / safe_scale)
    unit_vec = jnp.where(nonzero, x_m / safe_scale, zero) / unit_norm
    projected = unit_vec * r
    res = jnp.where(r_pos, jnp.where(outside, projected, x_m), zero)
    out = nan_when_false(valid, res)
    return _restore_axis(out, norm_axis)


def _project_affine(
    x: ArrayLike,
    normal: ArrayLike,
    offset: ArrayLike,
    *,
    axis: int,
    halfspace: bool,
) -> Array:
    """Project ``x`` onto ``<a, w> = b`` (or ``<= b`` when ``halfspace=True``)."""
    arr = _as_floating_array(x)
    x_m, norm_axis = _move_last(arr, axis)
    dtype = x_m.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)

    a_raw = jnp.broadcast_to(jnp.asarray(normal, dtype=dtype), arr.shape)
    a_m = a_raw if norm_axis == arr.ndim - 1 else jnp.moveaxis(a_raw, norm_axis, -1)
    b = _broadcast_scalar_param(offset, arr.shape, norm_axis, dtype)

    safe_scale, unit_norm, nonzero = _safe_norm_parts(a_m, axis=-1, keepdims=True)

    # Determine halfspace violation in jointly scaled coordinates s_ab = max(max|a|, |b|)
    # so b / max(|a|) never overflows on strictly satisfied halfspaces (e.g. a=1e-20, b=1e20).
    if halfspace:
        s_ab = jnp.maximum(jnp.max(jnp.abs(a_m), axis=-1, keepdims=True), jnp.abs(b))
        ab_nz = s_ab > zero
        safe_sab = jnp.where(ab_nz, s_ab, one)
        a_joint = jnp.where(ab_nz, a_m / safe_sab, zero)
        b_joint = jnp.where(ab_nz, b / safe_sab, zero)
        active = nonzero & (jnp.sum(a_joint * x_m, axis=-1, keepdims=True) > b_joint)
    else:
        active = nonzero

    # Double-where guard on active prevents 0 * inf = NaN tangents when inactive b / safe_scale
    # would overflow.
    safe_a = jnp.where(active, a_m, zero)
    safe_b = jnp.where(active, b, zero)
    a_hat = jnp.where(active, (safe_a / safe_scale) / unit_norm, zero)
    b_hat = jnp.where(active, (safe_b / safe_scale) / unit_norm, zero)

    gap = jnp.sum(a_hat * x_m, axis=-1, keepdims=True) - b_hat
    step = jnp.where(active, jnp.maximum(gap, zero) if halfspace else gap, zero)
    proj = jnp.where(active, x_m - step * a_hat, x_m)

    deg_feasible = (b >= zero) if halfspace else (b == zero)
    feasible = nonzero | deg_feasible
    finite = jnp.all(jnp.isfinite(a_m), axis=-1, keepdims=True) & jnp.isfinite(b)
    out = nan_when_false(feasible & finite, proj)
    return _restore_axis(out, norm_axis)


def projection_hyperplane(
    x: ArrayLike,
    normal: ArrayLike,
    offset: ArrayLike = 0.0,
    *,
    axis: int = -1,
) -> Array:
    r"""Euclidean projection onto the affine hyperplane ``{w : <normal, w> = offset}``.

    Normalizes ``normal`` via max-magnitude rescaling before forming the inner
    product so extreme normal magnitudes (``1e20`` / ``1e-20``) never overflow
    or underflow ``||normal||_2^2``. When ``normal == 0`` and ``offset == 0``,
    the constraint holds everywhere and ``x`` is returned; when ``normal == 0``
    and ``offset != 0``, the hyperplane is empty and ``NaN`` is returned via
    :func:`substrax.solver.nan_when_false`.

    Args:
        x: Input array of rank ``>= 1``.
        normal: Hyperplane normal vector broadcastable to ``x.shape``.
        offset: Scalar or per-batch right-hand side ``b``.
        axis: Axis along which vector coordinates lie.

    Returns:
        Projected array with the same shape and floating dtype as ``x``.
    """
    return _project_affine(x, normal, offset, axis=axis, halfspace=False)


def projection_halfspace(
    x: ArrayLike,
    normal: ArrayLike,
    offset: ArrayLike = 0.0,
    *,
    axis: int = -1,
) -> Array:
    r"""Euclidean projection onto the affine halfspace ``{w : <normal, w> <= offset}``.

    Normalizes ``normal`` via max-magnitude rescaling before forming the inner
    product so extreme normal magnitudes (``1e20`` / ``1e-20``) never overflow
    or underflow ``||normal||_2^2``. When ``normal == 0`` and ``offset >= 0``,
    the constraint holds everywhere and ``x`` is returned; when ``normal == 0``
    and ``offset < 0``, the halfspace is empty and ``NaN`` is returned via
    :func:`substrax.solver.nan_when_false`.

    Args:
        x: Input array of rank ``>= 1``.
        normal: Halfspace outward normal vector broadcastable to ``x.shape``.
        offset: Scalar or per-batch upper bound ``b``.
        axis: Axis along which vector coordinates lie.

    Returns:
        Projected array with the same shape and floating dtype as ``x``.
    """
    return _project_affine(x, normal, offset, axis=axis, halfspace=True)


__all__ = [
    "projection_box",
    "projection_halfspace",
    "projection_hyperplane",
    "projection_l1_ball",
    "projection_l2_ball",
    "projection_metric_simplex",
    "projection_simplex",
    "projection_weighted_mean",
    "projection_weighted_simplex",
]
