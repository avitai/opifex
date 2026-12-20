"""Differentiable Euclidean projection onto coupled box and slew-rate polytopes.

Projects an arbitrary horizon sequence ``y`` of shape ``(H, ...)`` onto the
convex polytope

    {a : lo <= a <= hi, |a_0 - prev_action| <= delta, |a_{t+1} - a_t| <= delta}

using adaptive-restart FISTA on the ``C^{1,1} + l_1`` Fenchel dual (Beck &
Teboulle 2009; Condat 2013) with tight forward-backward reachability-tube
preprocessing and exact active-face polyhedral sensitivities via
``@jax.custom_jvp`` (Blondel et al. 2022).
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike
from substrax.control_flow import while_loop


ActionBoundValue = float | ArrayLike | None

#: Maximum adaptive-restart dual FISTA iterations before termination.
_MAX_DUAL_PROJECTION_STEPS: Final[int] = 4096


def _clip_box(
    seq: Array,
    bounds: tuple[ActionBoundValue, ActionBoundValue] | None,
) -> Array:
    """Clip ``seq`` to optional ``(lower, upper)`` amplitude box bounds."""
    if bounds is None:
        return seq
    lo, hi = bounds
    out = seq if lo is None else jnp.maximum(seq, jnp.asarray(lo, dtype=seq.dtype))
    return out if hi is None else jnp.minimum(out, jnp.asarray(hi, dtype=seq.dtype))


def _expand_anchored_box(
    seq_shape: tuple[int, ...],
    dtype: DTypeLike,
    prev_action: Array,
    bounds: tuple[ActionBoundValue, ActionBoundValue] | None,
    slew_bound: float | None,
) -> tuple[Array, Array]:
    """Build ``(H, M)`` box bounds absorbing ``|a_0 - prev_action| <= slew_bound`` at ``t = 0``."""
    horizon = seq_shape[0]
    n_act = int(np.prod(seq_shape[1:])) if len(seq_shape) > 1 else 1
    lo_raw, hi_raw = (None, None) if bounds is None else bounds
    lo = (
        jnp.full(seq_shape, -jnp.inf, dtype=dtype)
        if lo_raw is None
        else jnp.broadcast_to(jnp.asarray(lo_raw, dtype=dtype), seq_shape)
    ).reshape(horizon, n_act)
    hi = (
        jnp.full(seq_shape, jnp.inf, dtype=dtype)
        if hi_raw is None
        else jnp.broadcast_to(jnp.asarray(hi_raw, dtype=dtype), seq_shape)
    ).reshape(horizon, n_act)
    if slew_bound is not None:
        delta = jnp.asarray(slew_bound, dtype=dtype)
        prev_flat = jnp.broadcast_to(prev_action.astype(dtype), seq_shape[1:]).reshape(n_act)
        lo = lo.at[0].set(jnp.maximum(lo[0], prev_flat - delta))
        hi = hi.at[0].set(jnp.minimum(hi[0], prev_flat + delta))
    return lo, hi


def tighten_slew_reachability_tube(
    lo: Array,
    hi: Array,
    delta: Array,
) -> tuple[Array, Array, Array]:
    """Compute forward-backward slew reachability tube ``[L_t, U_t]`` and feasibility flag.

    Args:
        lo: Lower bounds of shape ``(horizon, num_channels)``.
        hi: Upper bounds of shape ``(horizon, num_channels)``.
        delta: Non-negative scalar per-step slew limit.

    Returns:
        Tuple ``(tube_lo, tube_hi, feasible)`` where ``feasible`` is a scalar
        boolean array certifying ``tube_lo <= tube_hi`` everywhere.
    """
    if lo.shape[0] == 1:
        return lo, hi, jnp.all(lo <= hi)

    def fwd_step(
        carry: tuple[Array, Array], lh: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        """Intersect ``[l_t, u_t]`` with forward reachable interval from ``t - 1``."""
        lp, hp = carry
        lt, ht = lh
        nl = jnp.maximum(lt, lp - delta)
        nh = jnp.minimum(ht, hp + delta)
        return (nl, nh), (nl, nh)

    _, (lf, hf) = jax.lax.scan(fwd_step, (lo[0], hi[0]), (lo[1:], hi[1:]))
    lo_f = jnp.concatenate([lo[:1], lf], axis=0)
    hi_f = jnp.concatenate([hi[:1], hf], axis=0)

    def bwd_step(
        carry: tuple[Array, Array], lh: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        """Intersect forward tube with backward reachable interval from ``t + 1``."""
        ln, hn = carry
        lt, ht = lh
        nl = jnp.maximum(lt, ln - delta)
        nh = jnp.minimum(ht, hn + delta)
        return (nl, nh), (nl, nh)

    _, (lb, hb) = jax.lax.scan(bwd_step, (lo_f[-1], hi_f[-1]), (lo_f[:-1], hi_f[:-1]), reverse=True)
    tube_lo = jnp.concatenate([lb, lo_f[-1:]], axis=0)
    tube_hi = jnp.concatenate([hb, hi_f[-1:]], axis=0)
    return tube_lo, tube_hi, jnp.all(tube_lo <= tube_hi)


def is_box_and_slew_feasible(
    seq_shape: tuple[int, ...],
    dtype: DTypeLike,
    prev_action: ArrayLike,
    bounds: tuple[ActionBoundValue, ActionBoundValue] | None,
    slew_bound: float | None,
) -> Array:
    """Certify whether the intersection of anchored box and slew-rate bounds is non-empty.

    Args:
        seq_shape: Sequence shape ``(horizon, *action_shape)`` with ``horizon >= 1``.
        dtype: Working floating-point dtype.
        prev_action: Previous action anchoring ``|a_0 - prev_action| <= slew_bound``.
        bounds: Optional ``(lower, upper)`` amplitude bounds (each scalar, array, or ``None``).
        slew_bound: Optional non-negative per-step rate bound ``delta``.

    Returns:
        Scalar boolean JAX array, ``True`` iff the constraint polytope is non-empty.

    Raises:
        ValueError: If ``seq_shape`` has empty horizon or ``slew_bound`` is negative.
    """
    if not seq_shape or seq_shape[0] < 1:
        raise ValueError(f"seq_shape must have horizon >= 1, got {seq_shape}")
    if slew_bound is not None and slew_bound < 0.0:
        raise ValueError(f"slew_bound must be non-negative, got {slew_bound}")
    lo, hi = _expand_anchored_box(
        seq_shape, dtype, jnp.asarray(prev_action, dtype=dtype), bounds, slew_bound
    )
    if slew_bound is None:
        return jnp.all(lo <= hi)
    _, _, feasible = tighten_slew_reachability_tube(lo, hi, jnp.asarray(slew_bound, dtype=dtype))
    return feasible


def _diff_forward(seq_2d: Array) -> Array:
    """Apply first-difference operator ``(D a)_t = a_{t+1} - a_t`` along axis 0."""
    return seq_2d[1:] - seq_2d[:-1]


def _diff_transpose(nu_2d: Array) -> Array:
    """Apply adjoint ``(D^T nu)_t`` along axis 0."""
    return jnp.concatenate([-nu_2d[:1], nu_2d[:-1] - nu_2d[1:], nu_2d[-1:]], axis=0)


def _dual_fista_box_slew_2d(
    y: Array,
    lo: Array,
    hi: Array,
    delta: Array,
) -> tuple[Array, Array]:
    """Solve Euclidean projection onto ``{L <= a <= U, |D a| <= delta}`` via dual FISTA."""
    horizon, n_cols = y.shape
    dtype = y.dtype
    tube_lo, tube_hi, feasible = tighten_slew_reachability_tube(lo, hi, delta)
    if horizon == 1:
        safe_clip = jnp.where(feasible, jnp.clip(y, tube_lo, tube_hi), y)
        return safe_clip, jnp.zeros((0, n_cols), dtype=dtype)

    eps = float(jnp.finfo(dtype).eps)
    lip = 4.0 * (math.cos(math.pi / (2.0 * horizon)) ** 2)
    eta = jnp.asarray(1.0 / lip, dtype=dtype)
    lam = delta * eta
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    nu0 = jnp.zeros((horizon - 1, n_cols), dtype=dtype)
    t0 = jnp.ones((1, n_cols), dtype=dtype)

    def cond(carry: tuple[Array, Array, Array, Array, Array]) -> Array:
        """Continue dual FISTA while feasible, above working roundoff, and within budget."""
        _nu, _z, _t, step_idx, done = carry
        return feasible & (~done) & (step_idx < _MAX_DUAL_PROJECTION_STEPS)

    def body(
        carry: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Take one adaptive-restart FISTA update on the ``C^{1,1} + l_1`` Fenchel dual."""
        nu, z, t_val, step_idx, _done = carry
        a_z = jnp.clip(y - _diff_transpose(z), tube_lo, tube_hi)
        u_trial = z + eta * _diff_forward(a_z)
        cand = jnp.sign(u_trial) * jnp.maximum(jnp.abs(u_trial) - lam, zero)

        restart = jnp.sum((z - cand) * (cand - nu), axis=0, keepdims=True) > zero
        t_cand = 0.5 * (one + jnp.sqrt(one + 4.0 * t_val * t_val))
        t_next = jnp.where(restart, one, t_cand)
        beta = jnp.where(restart, zero, (t_val - one) / t_next)
        z_next = cand + beta * (cand - nu)

        a_nu = jnp.clip(y - _diff_transpose(cand), tube_lo, tube_hi)
        feas_viol = jnp.max(jnp.maximum(jnp.abs(_diff_forward(a_nu)) - delta, zero))
        step_move = jnp.max(jnp.abs(cand - nu))
        a_scale = jnp.max(jnp.abs(a_nu)) + one
        nu_scale = jnp.max(jnp.abs(cand)) + one
        done_next = (feas_viol <= 2.0 * eps * a_scale) & (step_move <= 2.0 * eps * nu_scale)
        return cand, z_next, t_next, step_idx + jnp.int32(1), done_next

    nu_star, _zf, _tf, _kf, _df = while_loop(
        cond,
        body,
        (nu0, nu0, t0, jnp.int32(0), jnp.bool_(False)),
        max_steps=_MAX_DUAL_PROJECTION_STEPS,
        kind="lax",
    )
    safe_fallback = jnp.where(jnp.isfinite(lo), lo, jnp.where(jnp.isfinite(hi), hi, y))
    a_star = jnp.where(
        feasible, jnp.clip(y - _diff_transpose(nu_star), tube_lo, tube_hi), safe_fallback
    )
    return a_star, nu_star


def _polyhedral_tangent_2d(
    primals: tuple[Array, Array, Array, Array],
    solution: tuple[Array, Array],
    tangents: tuple[Array, Array, Array],
) -> Array:
    """Propagate exact active-face polyhedral tangents across coupled slew segments."""
    y, lo, hi, delta = primals
    a_star, nu_star = solution
    dy, dlo, dhi = tangents
    horizon, n_cols = y.shape
    dtype = y.dtype
    one = jnp.ones((), dtype=dtype)
    _, _, feasible = tighten_slew_reachability_tube(lo, hi, delta)
    feas_scale = jnp.where(feasible, one, jnp.asarray(jnp.nan, dtype=dtype))
    eps = float(jnp.finfo(dtype).eps)
    tau = 32.0 * eps * (jnp.max(jnp.abs(a_star)) + delta + 1.0)
    safe_dlo = jnp.where(jnp.isfinite(lo), dlo, jnp.zeros_like(dy))
    safe_dhi = jnp.where(jnp.isfinite(hi), dhi, jnp.zeros_like(dy))
    if horizon == 1:
        at_lo1 = (jnp.isfinite(lo) & (a_star <= lo + tau)).astype(dtype)
        at_hi1 = ((at_lo1 == 0.0) & jnp.isfinite(hi) & (a_star >= hi - tau)).astype(dtype)
        free1 = one - at_lo1 - at_hi1
        return feas_scale * (at_lo1 * safe_dlo + at_hi1 * safe_dhi + free1 * dy)

    w_pull = y - _diff_transpose(nu_star)
    at_lo = jnp.isfinite(lo) & (a_star <= lo + tau) & (w_pull <= lo + tau)
    at_hi = (~at_lo) & jnp.isfinite(hi) & (a_star >= hi - tau) & (w_pull >= hi - tau)
    nu_tol = 16.0 * eps * (jnp.max(jnp.abs(nu_star)) + 1.0)
    link_act = (jnp.abs(nu_star) > nu_tol) | (jnp.abs(_diff_forward(a_star)) >= delta - tau)

    pin_mask = at_lo | at_hi
    at_lo_f = at_lo.astype(dtype)
    at_hi_f = at_hi.astype(dtype)
    pin_val = at_lo_f * safe_dlo + at_hi_f * safe_dhi

    def fwd_segment(
        carry: tuple[Array, Array, Array, Array],
        inputs: tuple[Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array, Array, Array]]:
        """Accumulate ``(sum_dy, count, has_pin, pin_tangent)`` along active slew chains."""
        sum_dy, cnt, has_pin, p_val = carry
        link_prev, dy_t, pin_t, pv_t = inputs
        lp_f = link_prev.astype(dtype)
        s_dy = lp_f * (sum_dy + dy_t) + (one - lp_f) * dy_t
        c_n = jnp.where(link_prev, cnt + 1.0, jnp.ones_like(cnt))
        hp = jnp.where(link_prev, has_pin | pin_t, pin_t)
        keep_old_pin = (link_prev & has_pin).astype(dtype)
        pv = keep_old_pin * p_val + (one - keep_old_pin) * pv_t
        return (s_dy, c_n, hp, pv), (s_dy, c_n, hp, pv)

    init_seg = (dy[0], jnp.ones((n_cols,), dtype=dtype), pin_mask[0], pin_val[0])
    _, (s_hist, c_hist, hp_hist, pv_hist) = jax.lax.scan(
        fwd_segment, init_seg, (link_act, dy[1:], pin_mask[1:], pin_val[1:])
    )
    s_all = jnp.concatenate([dy[:1], s_hist], axis=0)
    c_all = jnp.concatenate([jnp.ones((1, n_cols), dtype=dtype), c_hist], axis=0)
    hp_f = jnp.concatenate([pin_mask[:1], hp_hist], axis=0).astype(dtype)
    pv_all = jnp.concatenate([pin_val[:1], pv_hist], axis=0)
    # Multiplicative float masks preserve 0.0 * finite == 0.0 and 0.0 * NaN == NaN.
    seg_end = feas_scale * (hp_f * pv_all + (one - hp_f) * (s_all / c_all))

    def bwd_broadcast(next_da: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        """Broadcast segment tangent backward across every active slew link."""
        link_next, end_val = inputs
        ln_f = link_next.astype(dtype)
        cur_da = ln_f * next_da + (one - ln_f) * end_val
        return cur_da, cur_da

    _, da_rev = jax.lax.scan(bwd_broadcast, seg_end[-1], (link_act, seg_end[:-1]), reverse=True)
    return jnp.concatenate([da_rev, seg_end[-1:]], axis=0)


@jax.custom_jvp
def _project_anchored_2d(y: Array, lo: Array, hi: Array, delta: Array) -> Array:
    """Differentiable Euclidean projection onto ``{lo <= a <= hi, |D a| <= delta}``."""
    a_star, _nu = _dual_fista_box_slew_2d(y, lo, hi, delta)
    return a_star


def _project_anchored_2d_jvp(
    primals: tuple[Array, Array, Array, Array],
    tangents: tuple[Array, Array, Array, Array],
) -> tuple[Array, Array]:
    """Evaluate primal projection and exact polyhedral active-face tangent."""
    y, lo, hi, delta = primals
    dy, dlo, dhi, _ddelta = tangents
    a_out = _project_anchored_2d(y, lo, hi, delta)
    a_det, nu_det = jax.lax.stop_gradient(_dual_fista_box_slew_2d(y, lo, hi, delta))
    da = _polyhedral_tangent_2d((y, lo, hi, delta), (a_det, nu_det), (dy, dlo, dhi))
    return a_out, da


_project_anchored_2d.defjvp(_project_anchored_2d_jvp)


def project_box_and_slew(
    seq: ArrayLike,
    prev_action: ArrayLike,
    bounds: tuple[ActionBoundValue, ActionBoundValue] | None = None,
    slew_bound: float | None = None,
) -> Array:
    """Project ``(horizon, *action_shape)`` onto the intersection of box and slew bounds.

    Solves the exact Euclidean projection onto ``{lo <= a <= hi,
    |a_0 - prev_action| <= slew_bound, |a_{t+1} - a_t| <= slew_bound}`` via
    adaptive-restart dual FISTA with exact active-face polyhedral differentiation.
    When constraints are infeasible, reverse-mode and forward-mode tangents fail
    closed with ``NaN``.

    Args:
        seq: Unconstrained action sequence of shape ``(horizon, *action_shape)``
            with ``horizon >= 1``.
        prev_action: Previous action anchoring ``t = 0`` (broadcastable to ``action_shape``).
        bounds: Optional ``(lower, upper)`` amplitude bounds.
        slew_bound: Optional non-negative per-step rate bound ``delta``. When ``None``,
            reduces to elementwise box clipping.

    Returns:
        Projected action sequence with the same shape and floating dtype as ``seq``.

    Raises:
        ValueError: If ``seq`` has empty horizon (``ndim < 1`` or ``shape[0] < 1``)
            or ``slew_bound`` is negative.
    """
    seq_arr = jnp.asarray(seq)
    if seq_arr.ndim < 1 or seq_arr.shape[0] < 1:
        raise ValueError(f"seq must have horizon >= 1 along axis 0, got shape {seq_arr.shape}")
    if slew_bound is not None and slew_bound < 0.0:
        raise ValueError(f"slew_bound must be non-negative, got {slew_bound}")
    if slew_bound is None:
        return _clip_box(seq_arr, bounds)
    prev_arr = jnp.asarray(prev_action, dtype=seq_arr.dtype)
    lo, hi = _expand_anchored_box(seq_arr.shape, seq_arr.dtype, prev_arr, bounds, slew_bound)
    y_2d = seq_arr.reshape(seq_arr.shape[0], -1)
    proj_2d = _project_anchored_2d(y_2d, lo, hi, jnp.asarray(slew_bound, dtype=seq_arr.dtype))
    return proj_2d.reshape(seq_arr.shape)


__all__ = [
    "ActionBoundValue",
    "is_box_and_slew_feasible",
    "project_box_and_slew",
    "tighten_slew_reachability_tube",
]
