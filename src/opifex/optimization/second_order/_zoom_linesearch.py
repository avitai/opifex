r"""Differentiable Strong Wolfe zoom line search for pure-JAX quasi-Newton solvers.

Implements the two-phase Strong Wolfe bracketing and zoom line search of Nocedal &
Wright (2006, 2nd ed., §3.5, Algorithms 3.5 & 3.6, pp. 60-61) augmented with the
approximate Wolfe condition near stationary points of Hager & Zhang (2006, §4,
Eqs. 23, 26-27):

* The search is an early-exiting loop nested in each step of the solver that calls it, run as
  that solver's adjoint chooses (:meth:`~opifex.core.solver.AbstractAdjoint.inner_while_loop`):
  :func:`jax.lax.while_loop` under :class:`~opifex.core.solver.ImplicitAdjoint`, or the
  checkpointed loop under :class:`~opifex.core.solver.RecursiveCheckpointAdjoint`.
* Cubic and quadratic safeguarded interpolation is zero-safe (double ``where``), so degenerate
  or inactive branches (such as coincident reference abscissae on the first zoom step or
  vanishing cubic coefficients on quadratic objectives) never generate ``0 * inf -> NaN``
  cotangents when the executed search is differentiated.

References:
    * Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer,
      §3.5, Algorithms 3.5 & 3.6, pp. 60-61.
    * Hager, W. W., & Zhang, H. (2006). "Algorithm 851: CG_DESCENT, a conjugate gradient
      method with guaranteed descent." *ACM Trans. Math. Softw.* 32(1), 113-137.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import struct

from opifex.core.solver.adjoint import DirectAdjoint, ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.termination import sufficient_decrease_cushion


class _ZoomSearchCarry(struct.PyTreeNode):
    """Strongly typed single-loop state for Strong Wolfe bracketing and zoom phases."""

    count: jax.Array
    stepsize: jax.Array
    value: jax.Array
    grad: jax.Array
    slope: jax.Array
    decrease_error: jax.Array
    curvature_error: jax.Array
    interval_found: jax.Array
    done: jax.Array
    failed: jax.Array
    low: jax.Array
    value_low: jax.Array
    slope_low: jax.Array
    high: jax.Array
    value_high: jax.Array
    slope_high: jax.Array
    cubic_ref: jax.Array
    value_cubic_ref: jax.Array
    safe_stepsize: jax.Array
    safe_value: jax.Array
    safe_grad: jax.Array


def _safe_cubicmin(
    a: jax.Array,
    fa: jax.Array,
    fpa: jax.Array,
    b: jax.Array,
    fb: jax.Array,
    c: jax.Array,
    fc: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Minimizer of the Hermite-Lagrange cubic through ``(a, fa, fpa), (b, fb), (c, fc)``.

    Uses double-``where`` finite-input, denominator, and radical guards so reverse-mode
    cotangents stay finite even when ``c == a`` on the initial zoom step or ``A == 0``
    on quadratic objectives.
    """
    dtype = a.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    inputs_ok = (
        jnp.isfinite(a)
        & jnp.isfinite(fa)
        & jnp.isfinite(fpa)
        & jnp.isfinite(b)
        & jnp.isfinite(fb)
        & jnp.isfinite(c)
        & jnp.isfinite(fc)
    )
    sa = jnp.where(inputs_ok, a, zero)
    sfa = jnp.where(inputs_ok, fa, zero)
    sfpa = jnp.where(inputs_ok, fpa, zero)
    sb = jnp.where(inputs_ok, b, one)
    sfb = jnp.where(inputs_ok, fb, zero)
    sc = jnp.where(inputs_ok, c, -one)
    sfc = jnp.where(inputs_ok, fc, zero)

    db = sb - sa
    dc = sc - sa
    denom = (db * dc) ** 2 * (db - dc)
    denom_ok = inputs_ok & jnp.isfinite(denom) & (jnp.abs(denom) > zero)
    safe_denom = jnp.where(denom_ok, denom, one)

    d1 = jnp.stack([jnp.stack([dc * dc, -(db * db)]), jnp.stack([-(dc * dc * dc), db * db * db])])
    rhs = jnp.stack([sfb - sfa - sfpa * db, sfc - sfa - sfpa * dc])
    ab = jnp.dot(d1, rhs, precision=jax.lax.Precision.HIGHEST) / safe_denom
    a_cub, b_cub = ab[0], ab[1]

    radical = b_cub * b_cub - 3.0 * a_cub * sfpa
    rad_ok = denom_ok & jnp.isfinite(radical) & (radical > zero) & (jnp.abs(a_cub) > zero)
    safe_rad = jnp.where(rad_ok, radical, one)
    safe_3a = jnp.where(rad_ok, 3.0 * a_cub, one)
    xmin = sa + (-b_cub + jnp.where(rad_ok, jnp.sqrt(safe_rad), zero)) / safe_3a
    valid = rad_ok & jnp.isfinite(xmin)
    return jnp.where(valid, xmin, sa), valid


def _safe_quadmin(
    a: jax.Array,
    fa: jax.Array,
    fpa: jax.Array,
    b: jax.Array,
    fb: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Minimizer of the quadratic interpolant through ``(a, fa, fpa)`` and ``(b, fb)``."""
    dtype = a.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    inputs_ok = (
        jnp.isfinite(a) & jnp.isfinite(fa) & jnp.isfinite(fpa) & jnp.isfinite(b) & jnp.isfinite(fb)
    )
    sa = jnp.where(inputs_ok, a, zero)
    sfa = jnp.where(inputs_ok, fa, zero)
    sfpa = jnp.where(inputs_ok, fpa, zero)
    sb = jnp.where(inputs_ok, b, one)
    sfb = jnp.where(inputs_ok, fb, zero)

    db = sb - sa
    db_sq = db * db
    db_ok = inputs_ok & jnp.isfinite(db_sq) & (db_sq > zero)
    b_quad = (sfb - sfa - sfpa * db) / jnp.where(db_ok, db_sq, one)
    quad_ok = db_ok & jnp.isfinite(b_quad) & (jnp.abs(b_quad) > zero)
    xmin = sa - sfpa / jnp.where(quad_ok, 2.0 * b_quad, one)
    valid = quad_ok & jnp.isfinite(xmin)
    return jnp.where(valid, xmin, sa), valid


_SLOPE_RTOL: float = 1e-4
_CURV_RTOL: float = 0.9
_APPROX_DEC_RTOL: float = 1e-6
_INTERVAL_THRESHOLD: float = 1e-5
_INCREASE_FACTOR: float = 2.0


def _wolfe_errors(
    alpha: jax.Array,
    val_s: jax.Array,
    slope_s: jax.Array,
    value_init: jax.Array,
    slope_init: jax.Array,
    eps_f: float | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute non-negative Strong/approximate Wolfe decrease and curvature violations."""
    dtype = alpha.dtype
    zero = jnp.zeros((), dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    cushion = sufficient_decrease_cushion(value_init, val_s, eps_f)
    armijo = val_s - value_init - _SLOPE_RTOL * alpha * slope_init - cushion
    approx_dec = jnp.maximum(
        slope_s - (2.0 * _SLOPE_RTOL - 1.0) * slope_init,
        val_s - value_init - _APPROX_DEC_RTOL * jnp.abs(value_init) - cushion,
    )
    dec = jnp.maximum(jnp.minimum(approx_dec, armijo), zero)
    dec = jnp.where(jnp.isnan(dec), inf, dec)
    curv = jnp.maximum(jnp.abs(slope_s) - _CURV_RTOL * jnp.abs(slope_init), zero)
    curv = jnp.where(jnp.isnan(curv), inf, curv)
    return dec, curv


def _try_safe_step(st: _ZoomSearchCarry) -> _ZoomSearchCarry:
    """Fall back to the best Armijo-satisfying trial step when zoom terminates early."""
    zero = jnp.zeros((), dtype=st.stepsize.dtype)
    use_safe = (st.safe_stepsize > zero) | jnp.isinf(st.decrease_error)
    return st.replace(
        stepsize=jnp.where(use_safe, st.safe_stepsize, st.stepsize),
        value=jnp.where(use_safe, st.safe_value, st.value),
        grad=jnp.where(use_safe, st.safe_grad, st.grad),
    )


def _search_interval_step(
    st: _ZoomSearchCarry,
    eval_line: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    value_init: jax.Array,
    slope_init: jax.Array,
    max_linesearch_steps: int,
    eps_f: float | jax.Array | None = None,
) -> _ZoomSearchCarry:
    """Expand trial step from ``alpha = 1`` until a Strong Wolfe bracket or point is found."""
    dtype = st.stepsize.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    new_step = jnp.where(st.count == 0, one, _INCREASE_FACTOR * st.stepsize)
    val_s, grad_s, slope_s = eval_line(new_step)
    dec_err, curv_err = _wolfe_errors(new_step, val_s, slope_s, value_init, slope_init, eps_f)
    err = jnp.maximum(dec_err, curv_err)

    safe_ok = dec_err <= zero
    next_safe_step = jnp.where(safe_ok, new_step, st.safe_stepsize)
    next_safe_val = jnp.where(safe_ok, val_s, st.safe_value)
    next_safe_grad = jnp.where(safe_ok, grad_s, st.safe_grad)

    set_high = (dec_err > zero) | ((val_s >= st.value) & (st.count > 0))
    set_low = (slope_s >= zero) & (~set_high)
    low = jnp.where(set_low, new_step, st.stepsize)
    val_low = jnp.where(set_low, val_s, st.value)
    slope_low = jnp.where(set_low, slope_s, st.slope)
    high = jnp.where(set_low, st.stepsize, new_step)
    val_high = jnp.where(set_low, st.value, val_s)
    slope_high = jnp.where(set_low, st.slope, slope_s)

    found = set_high | set_low | (err <= zero)
    done = err <= zero
    failed = ((st.count + jnp.int32(1)) >= max_linesearch_steps) & (~done)
    return _ZoomSearchCarry(
        count=st.count + jnp.int32(1),
        stepsize=new_step,
        value=val_s,
        grad=grad_s,
        slope=slope_s,
        decrease_error=dec_err,
        curvature_error=curv_err,
        interval_found=found,
        done=done,
        failed=failed,
        low=low,
        value_low=val_low,
        slope_low=slope_low,
        high=high,
        value_high=val_high,
        slope_high=slope_high,
        cubic_ref=low,
        value_cubic_ref=val_low,
        safe_stepsize=next_safe_step,
        safe_value=next_safe_val,
        safe_grad=next_safe_grad,
    )


def _zoom_interval_step(
    st: _ZoomSearchCarry,
    eval_line: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    value_init: jax.Array,
    slope_init: jax.Array,
    max_linesearch_steps: int,
    eps_f: float | jax.Array | None = None,
) -> _ZoomSearchCarry:
    """Contract the bracket ``[low, high]`` via safeguarded cubic/quadratic/bisection step."""
    dtype = st.stepsize.dtype
    zero = jnp.zeros((), dtype=dtype)
    delta = jnp.abs(st.high - st.low)
    left = jnp.minimum(st.high, st.low)
    right = jnp.maximum(st.high, st.low)
    cubic_chk = 0.2 * delta
    quad_chk = 0.1 * delta
    too_small = delta <= jnp.asarray(_INTERVAL_THRESHOLD, dtype=dtype)

    mid_cub, cub_ok = _safe_cubicmin(
        st.low,
        st.value_low,
        st.slope_low,
        st.high,
        st.value_high,
        st.cubic_ref,
        st.value_cubic_ref,
    )
    use_cub = cub_ok & (mid_cub > left + cubic_chk) & (mid_cub < right - cubic_chk)
    mid_quad, quad_ok = _safe_quadmin(st.low, st.value_low, st.slope_low, st.high, st.value_high)
    use_quad = (~use_cub) & quad_ok & (mid_quad > left + quad_chk) & (mid_quad < right - quad_chk)
    mid_bis = 0.5 * (st.low + st.high)
    mid = jnp.where(use_cub, mid_cub, jnp.where(use_quad, mid_quad, mid_bis))

    val_m, grad_m, slope_m = eval_line(mid)
    dec_err, curv_err = _wolfe_errors(mid, val_m, slope_m, value_init, slope_init, eps_f)
    err = jnp.maximum(dec_err, curv_err)

    upd_safe = (dec_err <= zero) & (val_m < st.safe_value)
    next_safe_step = jnp.where(upd_safe, mid, st.safe_stepsize)
    next_safe_val = jnp.where(upd_safe, val_m, st.safe_value)
    next_safe_grad = jnp.where(upd_safe, grad_m, st.safe_grad)

    done = err <= zero
    set_high_mid = (dec_err > zero) | (val_m >= st.value_low)
    set_high_low = (slope_m * (st.high - st.low) >= zero) & (~set_high_mid)
    set_low_mid = ~set_high_mid

    high_1 = jnp.where(set_high_mid, mid, st.high)
    vhigh_1 = jnp.where(set_high_mid, val_m, st.value_high)
    shigh_1 = jnp.where(set_high_mid, slope_m, st.slope_high)
    new_high = jnp.where(set_high_low, st.low, high_1)
    new_vhigh = jnp.where(set_high_low, st.value_low, vhigh_1)
    new_shigh = jnp.where(set_high_low, st.slope_low, shigh_1)

    new_low = jnp.where(set_low_mid, mid, st.low)
    new_vlow = jnp.where(set_low_mid, val_m, st.value_low)
    new_slow = jnp.where(set_low_mid, slope_m, st.slope_low)

    ref_high = set_high_mid | set_high_low
    new_cref = jnp.where(ref_high, st.high, st.low)
    new_vcref = jnp.where(ref_high, st.value_high, st.value_low)

    max_reached = (st.count + jnp.int32(1)) >= max_linesearch_steps
    failed = (max_reached | (too_small & (next_safe_step > zero))) & (~done)
    return _ZoomSearchCarry(
        count=st.count + jnp.int32(1),
        stepsize=mid,
        value=val_m,
        grad=grad_m,
        slope=slope_m,
        decrease_error=dec_err,
        curvature_error=curv_err,
        interval_found=st.interval_found,
        done=done,
        failed=failed,
        low=new_low,
        value_low=new_vlow,
        slope_low=new_slow,
        high=new_high,
        value_high=new_vhigh,
        slope_high=new_shigh,
        cubic_ref=new_cref,
        value_cubic_ref=new_vcref,
        safe_stepsize=next_safe_step,
        safe_value=next_safe_val,
        safe_grad=next_safe_grad,
    )


def run_zoom_linesearch(
    value_and_grad_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    params: jax.Array,
    direction: jax.Array,
    value_init: jax.Array,
    grad_init: jax.Array,
    *,
    max_linesearch_steps: int,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | DirectAdjoint,
    eps_f: float | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Find a Strong Wolfe step length starting from unit quasi-Newton step ``alpha = 1``.

    Args:
        value_and_grad_fn: Callable ``x -> (f(x), grad f(x))``.
        params: Current iterate ``x_k`` of shape ``(dim,)``.
        direction: Search direction ``p_k`` of shape ``(dim,)``.
        value_init: Scalar objective ``f(x_k)``.
        grad_init: Gradient ``grad f(x_k)`` of shape ``(dim,)``.
        max_linesearch_steps: Static upper bound ``>= 1`` on line-search evaluations.
        adjoint: The calling solver's adjoint; the search runs as its inner loop.
        eps_f: Optional traced objective noise bound in ``[0, 1)`` for the
            Hamaguchi-Marumo-Takeda (2026) sufficient-decrease cushion.

    Returns:
        Tuple ``(stepsize, value, grad, decrease_error)`` at the selected trial point.
    """
    dtype = params.dtype
    zero = jnp.zeros((), dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    slope_init = jnp.dot(direction, grad_init, precision=jax.lax.Precision.HIGHEST)

    def eval_line(alpha: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Evaluate value, gradient, and directional derivative at step size ``alpha``."""
        val_s, grad_s = value_and_grad_fn(params + alpha * direction)
        val_typed = jnp.asarray(val_s, dtype=dtype)
        grad_typed = jnp.asarray(grad_s, dtype=dtype)
        return (
            val_typed,
            grad_typed,
            jnp.dot(grad_typed, direction, precision=jax.lax.Precision.HIGHEST),
        )

    def cond_fn(st: _ZoomSearchCarry) -> jax.Array:
        """Continue line search until strong Wolfe conditions hold or bracketing fails."""
        return ~(st.done | st.failed)

    def body_fn(st: _ZoomSearchCarry) -> _ZoomSearchCarry:
        """Advance either interval bracketing or zoom refinement and guard failure fallback."""
        nxt = jax.lax.cond(
            st.interval_found,
            lambda s: _zoom_interval_step(
                s, eval_line, value_init, slope_init, max_linesearch_steps, eps_f
            ),
            lambda s: _search_interval_step(
                s, eval_line, value_init, slope_init, max_linesearch_steps, eps_f
            ),
            st,
        )
        return jax.lax.cond(nxt.failed, _try_safe_step, lambda x: x, nxt)

    init_carry = _ZoomSearchCarry(
        count=jnp.int32(0),
        stepsize=zero,
        value=value_init,
        grad=grad_init,
        slope=slope_init,
        decrease_error=inf,
        curvature_error=inf,
        interval_found=jnp.bool_(False),
        done=jnp.bool_(False),
        failed=jnp.bool_(False),
        low=zero,
        value_low=value_init,
        slope_low=slope_init,
        high=zero,
        value_high=value_init,
        slope_high=slope_init,
        cubic_ref=zero,
        value_cubic_ref=value_init,
        safe_stepsize=zero,
        safe_value=value_init,
        safe_grad=grad_init,
    )
    final = adjoint.inner_while_loop(cond_fn, body_fn, init_carry, max_steps=max_linesearch_steps)
    return final.stepsize, final.value, final.grad, final.decrease_error
