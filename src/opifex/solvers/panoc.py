r"""Clean-room matrix-free PANOC+ and Safeguarded Augmented Lagrangian solvers in JAX.

Implements two composable optimization methods on the :mod:`opifex.core.solver`
protocol with zero :math:`O(n^2)` dense matrices:

* :class:`PANOCPlus` — Proximal Averaged Newton-type method for Optimal Control
  with adaptive local Lipschitz step sizing, cautious L-BFGS two-loop directions,
  and monotone Forward-Backward Envelope (FBE) line search (De Marchi & Themelis
  2022, *J. Optim. Theory Appl.* 194, 771-794, Algorithm 1). Solves
  :class:`~opifex.solvers.proximal_gradient.CompositeOptimizationProblem`.
* :class:`AugmentedLagrangian` — Safeguarded Augmented Lagrangian Method (ALM)
  wrapping :class:`PANOCPlus` for nonlinearly constrained composite optimization
  :class:`ConstrainedOptimizationProblem`:

  .. math::

      \min_{x} \; f(x, d) + g(x) \quad \text{s.t.} \quad h(x, d) \in D,

  using the Moreau-envelope smooth penalty
  :math:`\frac{\rho}{2}\operatorname{dist}_D^2(h(x) + \hat{y}/\rho)` and
  safeguarded dual updates (De Marchi, Jia, Kanzow & Mehlitz 2023,
  *Math. Program.* 201, 863-896).

Both solvers support:

* **Matrix-free implicit differentiation** via
  :class:`~opifex.core.solver.ImplicitAdjoint` (defaulting to
  :func:`~opifex.core.solver.lsmr_tangent_solve`) through
  :func:`~opifex.core.solver.solve_custom_root_with_aux` on the exact KKT
  fixed-point residual (Blondel et al. 2022, Theorem 1), with automatic
  unconverged ``NaN`` tangent poisoning via
  :func:`substrax.solver.guard_unconverged_tangents`.
* **Unrolled reverse-mode differentiation** via
  :class:`~opifex.core.solver.RecursiveCheckpointAdjoint`.

References:
    * De Marchi, A., & Themelis, A. (2022). "Proximal Gradient Algorithms under
      Local Lipschitz Gradient Continuity: A Convergence and Robustness Analysis
      of PANOC." *J. Optim. Theory Appl.* 194, 771-794.
    * De Marchi, A., Jia, X., Kanzow, C., & Mehlitz, P. (2023). "Constrained
      Composite Optimization and Augmented Lagrangian Methods."
      *Math. Program.* 201, 863-896.
    * Blondel, M., et al. (2022). "Efficient and Modular Implicit
      Differentiation." *NeurIPS* 35, 5230-5242.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable  # noqa: TC003
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from jax.flatten_util import ravel_pytree
from jax.typing import DTypeLike  # noqa: TC002
from substrax.math import safe_sqrt
from substrax.solver import guard_unconverged_tangents, is_successful, Status

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    cast_inexact_pytree,
    infer_inexact_dtype,
    loop_status,
    lsmr_tangent_solve,
    solve_custom_root_with_aux,
)
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution
from opifex.core.solver.termination import (
    DEFAULT_MAX_NO_PROGRESS,
    is_no_progress_stalled,
    is_stationary,
    sufficient_decrease_cushion,
    termination_status,
    update_no_progress_count,
    validate_max_no_progress,
    validate_traced_tolerance,
)
from opifex.solvers.proximal_gradient import _call_prox, CompositeOptimizationProblem


_MAX_GAMMA_BACKTRACKS: int = 30
_MAX_LS_STEPS: int = 10


class ConstrainedOptimizationProblem(Problem):
    r"""Nonlinearly constrained composite optimization problem.

    Formulation:

    .. math::

        \min_{x} \; f(x, d) + g(x) \quad \text{s.t.} \quad h(x, d) \in D,

    where :math:`f` is smooth, :math:`g` admits a proximal operator ``prox_fn``
    (e.g. box or simplex projection, or identity when unconstrained),
    :math:`h` is a smooth constraint map, and ``constraint_proj`` projects onto
    the closed convex constraint set :math:`D` (default: non-positive orthant
    :math:`D = (-\infty, 0]^m` for inequality constraints :math:`h(x, d) \le 0`).

    Attributes:
        smooth_fn: Smooth scalar objective ``(params, args) -> loss`` or ``(params,) -> loss``.
        constraint_fn: Smooth constraint map ``(params, args) -> c`` returning an array or PyTree.
        initial_params: Initial parameter PyTree ``x_0``.
        prox_fn: Optional proximal operator ``(params, step_size, args) -> params`` or
            ``(params, step_size) -> params``. When ``None``, uses the identity map.
        constraint_proj: Optional projection ``(c,) -> proj_D(c)`` onto the constraint set ``D``.
            Defaults to elementwise ``jnp.minimum(c, 0)`` (inequality ``h(x) <= 0``).
        nonsmooth_fn: Optional scalar nonsmooth objective ``(params, args) -> scalar`` or
            ``(params,) -> scalar`` evaluated at projected iterates for the Forward-Backward
            Envelope. ``None`` treats ``g`` as a zero-valued indicator function (e.g.
            box/simplex/ball projection).
        args: Optional problem arguments PyTree forwarded to ``smooth_fn``, ``constraint_fn``,
            ``prox_fn``, and ``nonsmooth_fn``.
        initial_duals: Optional initial multiplier PyTree matching ``constraint_fn`` output.
        value_and_constraints_fn: Optional joint evaluator ``(params, args) -> (loss, c)`` or
            ``(params,) -> (loss, c)`` computing both ``smooth_fn`` and ``constraint_fn`` in one
            shared forward pass (e.g., a single dynamics rollout in optimal control). When
            provided, :class:`AugmentedLagrangian` evaluates it once per augmented objective and
            once per KKT residual instead of invoking ``smooth_fn`` and ``constraint_fn``
            separately.
    """

    smooth_fn: Callable[..., jax.Array] = struct.field(pytree_node=False)
    constraint_fn: Callable[..., Any] = struct.field(pytree_node=False)
    initial_params: Any
    prox_fn: Callable[..., Any] | None = struct.field(pytree_node=False, default=None)
    constraint_proj: Callable[[Any], Any] | None = struct.field(pytree_node=False, default=None)
    nonsmooth_fn: Callable[..., jax.Array] | None = struct.field(pytree_node=False, default=None)
    args: Any = None
    initial_duals: Any = None
    value_and_constraints_fn: Callable[..., tuple[jax.Array, Any]] | None = struct.field(
        pytree_node=False, default=None
    )


class _LBFGSState(struct.PyTreeNode):
    """Fixed-size ring-buffer state for matrix-free L-BFGS two-loop recursion."""

    s_buf: jax.Array
    y_buf: jax.Array
    rho_buf: jax.Array
    count: jax.Array
    head: jax.Array


class _PANOCCarry(struct.PyTreeNode):
    """Internal while-loop carry for PANOC+."""

    x: jax.Array
    f_x: jax.Array
    grad_x: jax.Array
    x_bar: jax.Array
    f_x_bar: jax.Array
    g_x_bar: jax.Array
    res: jax.Array
    fbe: jax.Array
    gamma: jax.Array
    lbfgs: _LBFGSState
    step_count: jax.Array
    no_progress_count: jax.Array
    converged: jax.Array
    stalled: jax.Array
    has_nonfinite: jax.Array


class _ALCarry(struct.PyTreeNode):
    """Internal outer loop carry for Safeguarded Augmented Lagrangian."""

    x: jax.Array
    y: jax.Array
    y_hat: jax.Array
    rho: jax.Array
    v_inf: jax.Array
    prim_viol: jax.Array
    comp_viol: jax.Array
    inner_res: jax.Array
    inner_gamma: jax.Array
    outer_step: jax.Array
    total_inner_iters: jax.Array
    converged: jax.Array
    has_nonfinite: jax.Array


def _call_smooth(
    fn: Callable[..., jax.Array], params: Any, args: Any, dtype: jnp.dtype
) -> jax.Array:
    """Evaluate smooth scalar objective in ``dtype``."""
    return jnp.asarray(call_unary_or_binary(fn, params, args), dtype=dtype).reshape(())


def _nonsmooth_takes_one_arg(fn: Callable[..., Any]) -> bool:
    """Return ``True`` when ``fn`` accepts only ``(params,)`` (no ``args`` parameter)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params_list = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params_list):
        return False
    pos_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    positional = [p for p in params_list if p.kind in pos_kinds]
    return len(positional) == 1


def _call_nonsmooth(
    fn: Callable[..., jax.Array], params: Any, args: Any, dtype: jnp.dtype
) -> jax.Array:
    """Evaluate nonsmooth scalar penalty ``g(params)`` or ``g(params, args)`` in ``dtype``."""
    val = fn(params) if _nonsmooth_takes_one_arg(fn) else call_unary_or_binary(fn, params, args)
    return jnp.asarray(val, dtype=dtype).reshape(())


def _guard_panoc_carry(
    c: _PANOCCarry,
    lane_done: jax.Array,
    zero: jax.Array,
    one: jax.Array,
) -> _PANOCCarry:
    """Guard step inputs with ``stop_gradient`` on finished ``vmap`` lanes."""
    safe_gamma = jnp.where(
        lane_done, jax.lax.stop_gradient(jnp.where(c.gamma > zero, c.gamma, one)), c.gamma
    )
    return c.replace(
        x=jnp.where(lane_done, jax.lax.stop_gradient(c.x), c.x),
        f_x=jnp.where(lane_done, jax.lax.stop_gradient(c.f_x), c.f_x),
        grad_x=jnp.where(lane_done, jax.lax.stop_gradient(c.grad_x), c.grad_x),
        x_bar=jnp.where(lane_done, jax.lax.stop_gradient(c.x_bar), c.x_bar),
        f_x_bar=jnp.where(lane_done, jax.lax.stop_gradient(c.f_x_bar), c.f_x_bar),
        res=jnp.where(lane_done, jax.lax.stop_gradient(c.res), c.res),
        fbe=jnp.where(lane_done, jax.lax.stop_gradient(c.fbe), c.fbe),
        gamma=safe_gamma,
    )


def _call_optional_prox(
    prox_fn: Callable[..., Any] | None,
    params: Any,
    step: jax.Array,
    args: Any,
) -> Any:
    """Evaluate optional proximal operator accepting ``(x, step)`` or ``(x, step, args)``."""
    if prox_fn is None:
        return params
    return _call_prox(prox_fn, params, step, args)


def _inf_norm(vec: jax.Array, zero: jax.Array) -> jax.Array:
    """Return ``max(abs(vec))`` or ``zero`` when ``vec`` is empty."""
    return jnp.max(jnp.abs(vec)) if vec.size > 0 else zero


def _lbfgs_init(memory: int, dim: int, dtype: DTypeLike) -> _LBFGSState:
    """Initialize empty L-BFGS ring buffer."""
    return _LBFGSState(
        s_buf=jnp.zeros((memory, dim), dtype=dtype),
        y_buf=jnp.zeros((memory, dim), dtype=dtype),
        rho_buf=jnp.zeros((memory,), dtype=dtype),
        count=jnp.int32(0),
        head=jnp.int32(0),
    )


def _lbfgs_direction(
    state: _LBFGSState,
    vec: jax.Array,
    init_scale: jax.Array,
) -> jax.Array:
    """Compute matrix-free L-BFGS direction ``-H_k @ vec`` via static-length two-loop scan."""
    memory = state.s_buf.shape[0]
    if memory == 0:
        return -init_scale * vec
    dtype = vec.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    mem_i = jnp.int32(memory)
    one_i = jnp.int32(1)

    def _rev_body(q: jax.Array, i: jax.Array) -> tuple[jax.Array, jax.Array]:
        idx = (state.head - one_i - i) % mem_i
        active = i < state.count
        s_i = state.s_buf[idx]
        y_i = state.y_buf[idx]
        rho_i = state.rho_buf[idx]
        alpha_i = jnp.where(active, rho_i * jnp.dot(s_i, q), zero)
        return q - alpha_i * y_i, alpha_i

    q_mid, alphas = jax.lax.scan(_rev_body, vec, jnp.arange(memory, dtype=jnp.int32))

    last_idx = (state.head - one_i) % mem_i
    s_last = state.s_buf[last_idx]
    y_last = state.y_buf[last_idx]
    sy_last = jnp.dot(s_last, y_last)
    yy_last = jnp.dot(y_last, y_last)
    valid_last = (state.count > jnp.int32(0)) & (yy_last > zero) & (sy_last > zero)
    safe_yy = jnp.where(valid_last, yy_last, one)
    h0 = jnp.where(valid_last, sy_last / safe_yy, init_scale)
    r_init = h0 * q_mid

    def _fwd_body(r: jax.Array, i_rev: jax.Array) -> tuple[jax.Array, None]:
        i = mem_i - one_i - i_rev
        idx = (state.head - one_i - i) % mem_i
        active = i < state.count
        s_i = state.s_buf[idx]
        y_i = state.y_buf[idx]
        rho_i = state.rho_buf[idx]
        alpha_i = alphas[i]
        beta_i = jnp.where(active, rho_i * jnp.dot(y_i, r), zero)
        return r + jnp.where(active, (alpha_i - beta_i) * s_i, zero), None

    r_out, _ = jax.lax.scan(_fwd_body, r_init, jnp.arange(memory, dtype=jnp.int32))
    return -r_out


def _lbfgs_update(
    state: _LBFGSState,
    s_vec: jax.Array,
    y_vec: jax.Array,
) -> _LBFGSState:
    """Push ``(s_vec, y_vec)`` into the L-BFGS ring buffer under a cautious curvature guard."""
    memory = state.s_buf.shape[0]
    if memory == 0:
        return state
    dtype = s_vec.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    eps = jnp.asarray(float(jnp.finfo(dtype).eps), dtype=dtype)
    sy = jnp.dot(s_vec, y_vec)
    ss = jnp.dot(s_vec, s_vec)
    yy = jnp.dot(y_vec, y_vec)
    curv_floor = eps * safe_sqrt(jnp.maximum(ss * yy, zero))
    accept = (
        jnp.isfinite(sy)
        & jnp.isfinite(ss)
        & jnp.isfinite(yy)
        & (sy > curv_floor)
        & (ss > zero)
        & (yy > zero)
    )
    safe_sy = jnp.where(accept, sy, one)
    rho = jnp.where(accept, one / safe_sy, zero)
    slot = state.head
    new_s = jnp.where(accept, state.s_buf.at[slot].set(s_vec), state.s_buf)
    new_y = jnp.where(accept, state.y_buf.at[slot].set(y_vec), state.y_buf)
    new_rho = jnp.where(accept, state.rho_buf.at[slot].set(rho), state.rho_buf)
    mem_i = jnp.int32(memory)
    one_i = jnp.int32(1)
    new_head = jnp.where(accept, (slot + one_i) % mem_i, slot)
    new_count = jnp.where(accept, jnp.minimum(state.count + one_i, mem_i), state.count)
    return _LBFGSState(
        s_buf=new_s,
        y_buf=new_y,
        rho_buf=new_rho,
        count=new_count,
        head=new_head,
    )


class _PANOCOptions(NamedTuple):
    """Static and runtime options passed into :func:`_panoc_plus_core`."""

    max_iterations: int
    tol: float | jax.Array
    rtol: float | jax.Array | None
    eps_f: float | jax.Array | None
    max_no_progress: int
    initial_step: jax.Array
    lbfgs_memory: int
    beta: float
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint


def _validate_positive_floats(pairs: tuple[tuple[str, float], ...]) -> None:
    """Validate that every ``(name, value)`` pair is finite and strictly positive."""
    for name, val in pairs:
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"{name} must be finite and > 0; got {val}")


def _validate_positive_ints(pairs: tuple[tuple[str, int], ...]) -> None:
    """Validate that every ``(name, count)`` pair is an integer ``>= 1``."""
    for name, count in pairs:
        if isinstance(count, bool) or count < 1:
            raise ValueError(f"{name} must be >= 1; got {count}")


def _validate_lbfgs_and_adjoint(
    lbfgs_memory: int,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint,
) -> None:
    """Validate shared ``lbfgs_memory`` and ``adjoint`` solver options."""
    if isinstance(lbfgs_memory, bool) or lbfgs_memory < 0:
        raise ValueError(f"lbfgs_memory must be >= 0; got {lbfgs_memory}")
    if not isinstance(adjoint, (ImplicitAdjoint, RecursiveCheckpointAdjoint)):
        raise TypeError(
            "adjoint must be ImplicitAdjoint or RecursiveCheckpointAdjoint, "
            f"got {type(adjoint).__name__}"
        )


def _validate_open_unit_interval(name: str, val: float) -> None:
    """Validate that ``val`` is finite and lies strictly in ``(0, 1)``."""
    if not (math.isfinite(val) and 0.0 < val < 1.0):
        raise ValueError(f"{name} must lie in (0, 1); got {val}")


def _eval_fbe(
    f_flat: Callable[[jax.Array], jax.Array],
    prox_flat: Callable[[jax.Array, jax.Array], jax.Array],
    g_flat: Callable[[jax.Array], jax.Array] | None,
    x: jax.Array,
    f_x: jax.Array,
    grad_x: jax.Array,
    gamma: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate proximal step and Forward-Backward Envelope at ``(x, gamma)``."""
    dtype = x.dtype
    zero = jnp.zeros((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    x_bar = prox_flat(x - gamma * grad_x, gamma)
    res = x - x_bar
    f_bar = f_flat(x_bar)
    g_bar = zero if g_flat is None else jnp.asarray(g_flat(x_bar), dtype=dtype).reshape(())
    fbe = f_x + g_bar - jnp.dot(grad_x, res) + (half / gamma) * jnp.dot(res, res)
    return x_bar, f_bar, g_bar, res, fbe


class _PANOCCallbacks(NamedTuple):
    """Flattened objective, proximal, and optional nonsmooth callables for PANOC+."""

    f_flat: Callable[[jax.Array], jax.Array]
    prox_flat: Callable[[jax.Array, jax.Array], jax.Array]
    g_flat: Callable[[jax.Array], jax.Array] | None
    val_and_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]]


def _adapt_panoc_gamma(
    cbs: _PANOCCallbacks,
    x: jax.Array,
    f_x: jax.Array,
    grad_x: jax.Array,
    gamma_init: jax.Array,
    opts: _PANOCOptions,
    *,
    lane_done: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Shrink ``gamma`` until local Lipschitz descent holds at ``x_bar``."""
    dtype = x.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    eps = float(jnp.finfo(dtype).eps)
    one_minus_beta = jnp.asarray(1.0 - opts.beta, dtype=dtype)
    min_gamma = jnp.asarray(max(eps, 1e-12 if dtype == jnp.float64 else 1e-7), dtype=dtype)
    active_lane = jnp.bool_(True) if lane_done is None else ~lane_done

    x_bar0, f_bar0, g_bar0, res0, fbe0 = _eval_fbe(
        cbs.f_flat, cbs.prox_flat, cbs.g_flat, x, f_x, grad_x, gamma_init
    )

    def _violated(f_bar: jax.Array, res: jax.Array, gamma: jax.Array) -> jax.Array:
        cushion = sufficient_decrease_cushion(f_x, f_bar, opts.eps_f)
        rhs = (
            f_x
            - jnp.dot(grad_x, res)
            + (one_minus_beta * half / gamma) * jnp.dot(res, res)
            + cushion
        )
        return (~jnp.isfinite(f_bar)) | (f_bar > rhs)

    def _bt_cond(carry: tuple[jax.Array, ...]) -> jax.Array:
        g, _xb, fb, _gb, r, _fbe, k = carry
        return (
            active_lane
            & (k < jnp.int32(_MAX_GAMMA_BACKTRACKS))
            & (g > min_gamma)
            & _violated(fb, r, g)
        )

    def _bt_body(carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        g, _xb, _fb, _gb, _r, _fbe, k = carry
        g_new = jnp.maximum(g * half, min_gamma)
        xb, fb, gb, r, fbe = _eval_fbe(cbs.f_flat, cbs.prox_flat, cbs.g_flat, x, f_x, grad_x, g_new)
        return g_new, xb, fb, gb, r, fbe, k + jnp.int32(1)

    g_out, xb_out, fb_out, gb_out, r_out, fbe_out, _ = opts.adjoint.inner_while_loop(
        _bt_cond,
        _bt_body,
        (gamma_init, x_bar0, f_bar0, g_bar0, res0, fbe0, jnp.int32(0)),
        max_steps=_MAX_GAMMA_BACKTRACKS,
    )
    return g_out, xb_out, fb_out, gb_out, r_out, fbe_out


def _panoc_linesearch(
    cbs: _PANOCCallbacks,
    carry: _PANOCCarry,
    direction: jax.Array,
    safe_gamma: jax.Array,
    lane_done: jax.Array,
    opts: _PANOCOptions,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run monotone FBE backtracking line search with guaranteed ``x_bar`` fallback."""
    dtype = carry.x.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    sigma_fbe = jnp.asarray(0.01 * opts.beta, dtype=dtype)
    res_sq = jnp.dot(carry.res, carry.res)
    base_target_fbe = carry.fbe - (sigma_fbe * half / safe_gamma) * res_sq

    def _ls_cond(ls_carry: tuple[jax.Array, ...]) -> jax.Array:
        _tau, _xn, _fn, _gn, accepted, k = ls_carry
        return (~lane_done) & (~accepted) & (k < jnp.int32(_MAX_LS_STEPS))

    def _ls_body(ls_carry: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        tau, _xn, _fn, _gn, _acc, k = ls_carry
        x_cand = (one - tau) * carry.x_bar + tau * (carry.x + direction)
        f_cand, grad_cand = cbs.val_and_grad(x_cand)
        _xb_c, _fb_c, _gb_c, _r_c, fbe_cand = _eval_fbe(
            cbs.f_flat, cbs.prox_flat, cbs.g_flat, x_cand, f_cand, grad_cand, safe_gamma
        )
        target_fbe = base_target_fbe + sufficient_decrease_cushion(carry.fbe, fbe_cand, opts.eps_f)
        cand_ok = (
            jnp.isfinite(fbe_cand) & jnp.all(jnp.isfinite(grad_cand)) & (fbe_cand <= target_fbe)
        )
        return tau * half, x_cand, f_cand, grad_cand, cand_ok, k + jnp.int32(1)

    ls_init = (one, carry.x_bar, carry.f_x_bar, carry.grad_x, jnp.bool_(False), jnp.int32(0))
    _, x_ls, f_ls, grad_ls, accepted, _ = opts.adjoint.inner_while_loop(
        _ls_cond,
        _ls_body,
        ls_init,
        max_steps=_MAX_LS_STEPS,
    )
    f_fb, grad_fb = cbs.val_and_grad(carry.x_bar)
    return (
        jnp.where(accepted, x_ls, carry.x_bar),
        jnp.where(accepted, f_ls, f_fb),
        jnp.where(accepted, grad_ls, grad_fb),
    )


def _panoc_plus_core(
    *,
    f_flat: Callable[[jax.Array], jax.Array],
    prox_flat: Callable[[jax.Array, jax.Array], jax.Array],
    g_flat: Callable[[jax.Array], jax.Array] | None,
    x0: jax.Array,
    opts: _PANOCOptions,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run PANOC+ on ``x0``; return ``(x_star, status, iters, res_inf, gamma)``."""
    dtype = x0.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    if x0.size == 0:
        return (
            x0,
            jnp.asarray(int(Status.SUCCESS), dtype=jnp.int32),
            jnp.int32(0),
            zero,
            opts.initial_step,
        )

    eps = float(jnp.finfo(dtype).eps)
    min_gamma = jnp.asarray(max(eps, 1e-12 if dtype == jnp.float64 else 1e-7), dtype=dtype)
    gamma_reset_ratio = jnp.asarray(0.999, dtype=dtype)
    val_and_grad = jax.value_and_grad(f_flat)
    cbs = _PANOCCallbacks(f_flat, prox_flat, g_flat, val_and_grad)

    def _stationarity_inf(
        x_vec: jax.Array, grad_vec: jax.Array, r_vec: jax.Array, gamma_val: jax.Array
    ) -> jax.Array:
        """Step-normalized and unit-step proximal residuals (immune to tiny-gamma cancellation)."""
        fb_res = _inf_norm(r_vec, zero) / gamma_val
        unit_res = _inf_norm(x_vec - prox_flat(x_vec - grad_vec, one), zero)
        return jnp.maximum(fb_res, unit_res)

    gamma0 = jnp.maximum(opts.initial_step, min_gamma)
    f0, grad0 = val_and_grad(x0)
    g0, xb0, fb0, gb0, r0, fbe0 = _adapt_panoc_gamma(cbs, x0, f0, grad0, gamma0, opts)
    res_inf0 = _stationarity_inf(x0, grad0, r0, g0)
    nonfinite0 = (
        (~jnp.isfinite(f0))
        | (~jnp.all(jnp.isfinite(grad0)))
        | (~jnp.all(jnp.isfinite(xb0)))
        | (~jnp.isfinite(fbe0))
    )
    init_carry = _PANOCCarry(
        x=x0,
        f_x=f0,
        grad_x=grad0,
        x_bar=xb0,
        f_x_bar=fb0,
        g_x_bar=gb0,
        res=r0,
        fbe=fbe0,
        gamma=g0,
        lbfgs=_lbfgs_init(opts.lbfgs_memory, x0.shape[0], dtype),
        step_count=jnp.int32(0),
        no_progress_count=jnp.int32(0),
        converged=(~nonfinite0)
        & is_stationary(res_inf0, atol=opts.tol, initial_residual=res_inf0, rtol=opts.rtol),
        stalled=jnp.bool_(False),
        has_nonfinite=nonfinite0,
    )

    def _cond(c: _PANOCCarry) -> jax.Array:
        return (
            (c.step_count < jnp.int32(opts.max_iterations))
            & (~c.converged)
            & (~c.stalled)
            & (~c.has_nonfinite)
        )

    def _body(c: _PANOCCarry) -> _PANOCCarry:
        lane_done = c.converged | c.stalled | c.has_nonfinite
        # Guard step inputs with stop_gradient on finished lanes before evaluating candidate steps
        # so finished vmapped lanes cannot backpropagate 0 * NaN cotangents into active gradients.
        c_active = _guard_panoc_carry(c, lane_done, zero, one)
        safe_gamma = c_active.gamma
        f_res = c_active.res / safe_gamma
        direction = _lbfgs_direction(c.lbfgs, f_res, safe_gamma)
        x_cand_next, f_cand_next, grad_cand_next = _panoc_linesearch(
            cbs, c_active, direction, safe_gamma, lane_done, opts
        )
        gamma_cand, xb_cand, fb_cand, gb_cand, r_cand, fbe_cand = _adapt_panoc_gamma(
            cbs,
            x_cand_next,
            f_cand_next,
            grad_cand_next,
            safe_gamma,
            opts,
            lane_done=lane_done,
        )
        step_nonfinite = (
            (~jnp.isfinite(f_cand_next))
            | (~jnp.all(jnp.isfinite(grad_cand_next)))
            | (~jnp.all(jnp.isfinite(xb_cand)))
            | (~jnp.isfinite(fbe_cand))
        )
        freeze = lane_done | step_nonfinite
        cand_fields = (
            x_cand_next,
            f_cand_next,
            grad_cand_next,
            xb_cand,
            fb_cand,
            gb_cand,
            r_cand,
            fbe_cand,
            gamma_cand,
        )
        prev_fields = (
            c.x,
            c.f_x,
            c.grad_x,
            c.x_bar,
            c.f_x_bar,
            c.g_x_bar,
            c.res,
            c.fbe,
            c.gamma,
        )
        next_vals = tuple(
            jnp.where(freeze, prev, cand)
            for prev, cand in zip(prev_fields, cand_fields, strict=True)
        )
        x_next, f_next, grad_next, xb_next, fb_next, gb_next, r_next, fbe_next, gamma_next = (
            next_vals
        )

        s_vec = x_next - c.x
        y_vec = (r_next / gamma_next) - f_res
        gamma_changed = gamma_next < safe_gamma * gamma_reset_ratio
        base_lbfgs = jax.tree.map(
            lambda reset_leaf, old_leaf: jnp.where(gamma_changed, reset_leaf, old_leaf),
            _lbfgs_init(opts.lbfgs_memory, x0.shape[0], dtype),
            c.lbfgs,
        )
        lbfgs_updated = _lbfgs_update(base_lbfgs, s_vec, y_vec)
        lbfgs_next = jax.tree.map(
            lambda old_leaf, new_leaf: jnp.where(freeze, old_leaf, new_leaf),
            c.lbfgs,
            lbfgs_updated,
        )

        res_inf = _stationarity_inf(x_next, grad_next, r_next, gamma_next)
        conv_next = c.converged | (
            (~freeze)
            & is_stationary(res_inf, atol=opts.tol, initial_residual=res_inf0, rtol=opts.rtol)
        )
        active_prog = (~freeze) & (~conv_next)
        no_prog_next = update_no_progress_count(
            c.x, x_next, c.no_progress_count, active=active_prog
        )
        stalled_next = c.stalled | (
            active_prog & is_no_progress_stalled(no_prog_next, opts.max_no_progress)
        )
        return _PANOCCarry(
            x=x_next,
            f_x=f_next,
            grad_x=grad_next,
            x_bar=xb_next,
            f_x_bar=fb_next,
            g_x_bar=gb_next,
            res=r_next,
            fbe=fbe_next,
            gamma=gamma_next,
            lbfgs=lbfgs_next,
            step_count=jnp.where(lane_done, c.step_count, c.step_count + jnp.int32(1)),
            no_progress_count=no_prog_next,
            converged=conv_next,
            stalled=stalled_next,
            has_nonfinite=c.has_nonfinite | ((~lane_done) & step_nonfinite),
        )

    final = opts.adjoint.while_loop(_cond, _body, init_carry, max_steps=opts.max_iterations)
    res_inf = _stationarity_inf(final.x, final.grad_x, final.res, final.gamma)
    status = termination_status(
        has_nonfinite=final.has_nonfinite,
        converged=final.converged,
        stalled=final.stalled,
    )
    return final.x_bar, status, final.step_count, res_inf, final.gamma


class PANOCPlus(Method[CompositeOptimizationProblem]):
    r"""Matrix-free PANOC+ solver for smooth + proximable composite optimization.

    Implements De Marchi & Themelis (2022, Algorithm 1) with adaptive local
    Lipschitz backtracking, cautious L-BFGS two-loop directions, and monotone
    Forward-Backward Envelope line search. Tolerances (``tol``, ``rtol``,
    ``eps_f``) are traced pytree leaves so varying them compiles once; structural
    hyperparameters remain static metadata (``pytree_node=False``).

    Attributes:
        max_iterations: Maximum outer PANOC+ iterations.
        tol: Traced absolute infinity-norm tolerance on the step-normalized proximal
            residual :math:`\|x - \operatorname{prox}_{\gamma g}(x - \gamma \nabla f(x))\|_\infty`
            divided by :math:`\gamma`.
        rtol: Optional traced relative tolerance scaling the fixed initial residual
            (``None`` disables the relative term).
        eps_f: Optional traced objective noise bound in ``[0, 1)`` for the
            Hamaguchi-Marumo-Takeda (2026) backtracking/FBE cushion (``None`` disables
            noise relaxation).
        max_no_progress: Maximum consecutive bitwise-unchanged iterates before reporting
            :attr:`~substrax.solver.Status.STALLED` (default ``10``).
        initial_step: Initial forward-backward step size :math:`\gamma_0 > 0`.
        lbfgs_memory: Number of secant pairs retained in the matrix-free L-BFGS buffer.
        beta: Backtracking descent margin in ``(0, 1)`` (default ``0.05``).
        adjoint: Differentiation rule (:class:`~opifex.core.solver.ImplicitAdjoint`
            with :func:`~opifex.core.solver.lsmr_tangent_solve` by default, or
            :class:`~opifex.core.solver.RecursiveCheckpointAdjoint`).
    """

    max_iterations: int = struct.field(pytree_node=False, default=200)
    tol: float | jax.Array = 1e-6
    rtol: float | jax.Array | None = None
    eps_f: float | jax.Array | None = None
    max_no_progress: int = struct.field(pytree_node=False, default=DEFAULT_MAX_NO_PROGRESS)
    initial_step: float = struct.field(pytree_node=False, default=1.0)
    lbfgs_memory: int = struct.field(pytree_node=False, default=10)
    beta: float = struct.field(pytree_node=False, default=0.05)
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint = struct.field(
        pytree_node=False,
        default_factory=lambda: ImplicitAdjoint(linear_solver=lsmr_tangent_solve),
    )

    def _validate_configuration(self) -> None:
        """Validate PANOC+ static and concrete solver hyperparameters."""
        _validate_positive_ints((("max_iterations", self.max_iterations),))
        validate_traced_tolerance("tol", self.tol, allow_zero=True)
        if self.rtol is not None:
            validate_traced_tolerance("rtol", self.rtol, allow_zero=True)
        if self.eps_f is not None:
            validate_traced_tolerance("eps_f", self.eps_f, allow_zero=True, upper_bound=1.0)
        validate_max_no_progress(self.max_no_progress)
        _validate_positive_floats((("initial_step", self.initial_step),))
        _validate_open_unit_interval("beta", self.beta)
        _validate_lbfgs_and_adjoint(self.lbfgs_memory, self.adjoint)

    def solve(self, problem: CompositeOptimizationProblem) -> Solution:
        """Solve a :class:`~opifex.solvers.proximal_gradient.CompositeOptimizationProblem`.

        Args:
            problem: Composite optimization problem instance.

        Returns:
            Solution with ``fields={"params": ...}``, ``metrics``, ``status``, and ``stats``.

        Raises:
            TypeError: If ``problem`` is not a ``CompositeOptimizationProblem``.
        """
        if not isinstance(problem, CompositeOptimizationProblem):
            raise TypeError(
                f"PANOCPlus expects CompositeOptimizationProblem, got {type(problem).__name__}"
            )
        self._validate_configuration()
        dtype = infer_inexact_dtype(problem.initial_params, problem.args, problem.lipschitz)
        init_cast = cast_inexact_pytree(problem.initial_params, dtype)
        args_typed = cast_inexact_pytree(problem.args, dtype)
        x0_flat, unravel = ravel_pytree(init_cast)
        init_step_arr = (
            jnp.asarray(self.initial_step, dtype=dtype)
            if problem.lipschitz is None
            else jnp.ones((), dtype=dtype) / jnp.asarray(problem.lipschitz, dtype=dtype)
        )
        panoc_opts = _PANOCOptions(
            max_iterations=self.max_iterations,
            tol=self.tol,
            rtol=self.rtol,
            eps_f=self.eps_f,
            max_no_progress=self.max_no_progress,
            initial_step=init_step_arr,
            lbfgs_memory=self.lbfgs_memory,
            beta=self.beta,
            adjoint=self.adjoint,
        )

        def _f_flat(vec: jax.Array) -> jax.Array:
            return _call_smooth(problem.smooth_fn, unravel(vec), args_typed, dtype)

        def _prox_flat(vec: jax.Array, step: jax.Array) -> jax.Array:
            out_tree = _call_optional_prox(problem.prox_fn, unravel(vec), step, args_typed)
            out_vec, _ = ravel_pytree(cast_inexact_pytree(out_tree, dtype))
            return out_vec

        g_flat: Callable[[jax.Array], jax.Array] | None = None
        if problem.nonsmooth_fn is not None:
            nonsmooth_fn = problem.nonsmooth_fn

            def _g_flat(vec: jax.Array) -> jax.Array:
                return _call_nonsmooth(nonsmooth_fn, unravel(vec), args_typed, dtype)

            g_flat = _g_flat

        if isinstance(self.adjoint, ImplicitAdjoint):
            sol_fwd, status_fwd, iters_fwd, res_fwd, gamma_fwd = jax.lax.stop_gradient(
                _panoc_plus_core(
                    f_flat=_f_flat,
                    prox_flat=_prox_flat,
                    g_flat=g_flat,
                    x0=x0_flat,
                    opts=panoc_opts,
                )
            )
            eta_opt = jax.lax.stop_gradient(gamma_fwd)
            grad_smooth = jax.grad(_f_flat)

            def _optimality(vec: jax.Array) -> jax.Array:
                return vec - _prox_flat(vec - eta_opt * grad_smooth(vec), eta_opt)

            def _forward_panoc(_init_vec: jax.Array) -> tuple[jax.Array, ...]:
                return sol_fwd, status_fwd, iters_fwd, res_fwd, gamma_fwd

            x_opt, status, iters, res_inf, gamma = solve_custom_root_with_aux(
                _optimality,
                x0_flat,
                _forward_panoc,
                self.adjoint.linear_solver,
            )
        else:
            raw_opt, status, iters, res_inf, gamma = _panoc_plus_core(
                f_flat=_f_flat,
                prox_flat=_prox_flat,
                g_flat=g_flat,
                x0=x0_flat,
                opts=panoc_opts,
            )
            x_opt = guard_unconverged_tangents(raw_opt, is_successful(status))

        params_opt = unravel(x_opt)
        obj_val = _f_flat(x_opt)
        return Solution(
            fields={"params": params_opt},
            metrics={
                "smooth_loss": obj_val,
                "kkt_inf_norm": res_inf,
                "step_size": gamma,
            },
            status=status,
            stats={"num_iterations": iters},
        )


def _make_joint_evaluator(
    joint_fn: Callable[..., tuple[jax.Array, Any]] | None,
    f_flat: Callable[[jax.Array], jax.Array],
    h_flat: Callable[[jax.Array], jax.Array],
    unravel_x: Callable[[jax.Array], Any],
    args_typed: Any,
    dtype: jnp.dtype,
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Build flattened ``x_vec -> (f_val, h_val)`` using ``joint_fn`` when supplied."""
    if joint_fn is None:
        return lambda x_vec: (f_flat(x_vec), h_flat(x_vec))

    def _fh_flat(x_vec: jax.Array) -> tuple[jax.Array, jax.Array]:
        f_raw, c_tree = call_unary_or_binary(joint_fn, unravel_x(x_vec), args_typed)
        f_val = jnp.asarray(f_raw, dtype=dtype).reshape(())
        h_val = ravel_pytree(cast_inexact_pytree(c_tree, dtype))[0]
        return f_val, h_val

    return _fh_flat


def _default_nonpositive_proj(c: Any) -> Any:
    """Default constraint set projection onto the non-positive orthant ``c <= 0``."""
    return jax.tree.map(lambda leaf: jnp.minimum(leaf, jnp.zeros((), dtype=leaf.dtype)), c)


def _al_outer_loop(
    *,
    fh_flat: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    h_flat: Callable[[jax.Array], jax.Array],
    proj_d_flat: Callable[[jax.Array], jax.Array],
    prox_x_flat: Callable[[jax.Array, jax.Array], jax.Array],
    g_flat: Callable[[jax.Array], jax.Array] | None,
    x0_flat: jax.Array,
    y0_flat: jax.Array,
    method: AugmentedLagrangian,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run Safeguarded ALM outer loop with PANOC+ inner solves."""
    dtype = x0_flat.dtype
    zero, half, one = (
        jnp.zeros((), dtype=dtype),
        jnp.asarray(0.5, dtype=dtype),
        jnp.ones((), dtype=dtype),
    )
    y_bound = jnp.asarray(method.dual_bound, dtype=dtype)
    rho_max = jnp.asarray(method.max_penalty, dtype=dtype)
    rho_factor = jnp.asarray(method.penalty_factor, dtype=dtype)
    theta_arr = jnp.asarray(method.penalty_theta, dtype=dtype)
    tol_arr = jnp.asarray(method.tol, dtype=dtype)
    ctol_arr = jnp.asarray(method.constraint_tol, dtype=dtype)
    eps0_arr = jnp.asarray(
        method.tol
        if method.initial_inner_tol is None
        else max(method.tol, method.initial_inner_tol),
        dtype=dtype,
    )
    inner_decay_arr = jnp.asarray(method.inner_tol_decay, dtype=dtype)
    init_step_arr = jnp.asarray(method.initial_step, dtype=dtype)
    init_rho = jnp.asarray(method.initial_penalty, dtype=dtype)

    init_carry = _ALCarry(
        x=x0_flat,
        y=y0_flat,
        y_hat=jnp.clip(y0_flat, -y_bound, y_bound),
        rho=init_rho,
        v_inf=zero,
        prim_viol=zero,
        comp_viol=zero,
        inner_res=zero,
        inner_gamma=init_step_arr,
        outer_step=jnp.int32(0),
        total_inner_iters=jnp.int32(0),
        converged=jnp.bool_(False),
        has_nonfinite=jnp.bool_(False),
    )

    def _cond(c: _ALCarry) -> jax.Array:
        return (
            (c.outer_step < jnp.int32(method.max_outer_iterations))
            & (~c.converged)
            & (~c.has_nonfinite)
        )

    def _body(c: _ALCarry) -> _ALCarry:
        lane_done = c.converged | c.has_nonfinite
        # Guard step inputs on finished lanes before the inner solve to avoid 0 * NaN cotangents.
        safe_rho = jnp.where(
            lane_done, jax.lax.stop_gradient(jnp.where(c.rho > zero, c.rho, one)), c.rho
        )
        x_in = jnp.where(lane_done, jax.lax.stop_gradient(c.x), c.x)
        y_hat_in = jnp.where(lane_done, jax.lax.stop_gradient(c.y_hat), c.y_hat)

        def _al_smooth(x_vec: jax.Array) -> jax.Array:
            f_val, h_val = fh_flat(x_vec)
            shifted = h_val + y_hat_in / safe_rho
            dist_vec = shifted - proj_d_flat(shifted)
            return f_val + half * safe_rho * jnp.dot(dist_vec, dist_vec)

        inner_opts = _PANOCOptions(
            max_iterations=method.max_inner_iterations,
            tol=jnp.maximum(tol_arr, eps0_arr * (inner_decay_arr ** c.outer_step.astype(dtype))),
            rtol=None,
            eps_f=method.eps_f,
            max_no_progress=method.max_no_progress,
            initial_step=jnp.minimum(init_step_arr, one / jnp.maximum(safe_rho, one)),
            lbfgs_memory=method.lbfgs_memory,
            beta=0.05,
            adjoint=method.adjoint,
        )
        x_cand, inner_status, inner_iters, inner_res, inner_gamma = _panoc_plus_core(
            f_flat=_al_smooth, prox_flat=prox_x_flat, g_flat=g_flat, x0=x_in, opts=inner_opts
        )
        h_next = h_flat(x_cand)
        shifted = h_next + y_hat_in / safe_rho
        z_next = proj_d_flat(shifted)
        y_cand = safe_rho * (shifted - z_next)
        y_hat_cand = jnp.clip(y_cand, -y_bound, y_bound)

        v_inf = _inf_norm(h_next - z_next, zero)
        prim_viol = _inf_norm(h_next - proj_d_flat(h_next), zero)
        comp_viol = _inf_norm(h_next - proj_d_flat(h_next + y_cand), zero)
        step_nonfinite = (
            (inner_status == jnp.int32(Status.NONFINITE))
            | (~jnp.all(jnp.isfinite(x_cand)))
            | (~jnp.all(jnp.isfinite(y_cand)))
            | (~jnp.isfinite(prim_viol))
            | (~jnp.isfinite(comp_viol))
        )
        freeze = lane_done | step_nonfinite
        x_next, y_next, y_hat_next = (
            jnp.where(freeze, prev, cand)
            for prev, cand in ((c.x, x_cand), (c.y, y_cand), (c.y_hat, y_hat_cand))
        )
        conv_step = (
            (~freeze) & (inner_res <= tol_arr) & (prim_viol <= ctol_arr) & (comp_viol <= ctol_arr)
        )
        need_grow = (
            (~freeze)
            & (~conv_step)
            & (v_inf > ctol_arr)
            & (c.outer_step > jnp.int32(0))
            & (v_inf > theta_arr * c.v_inf)
        )
        return _ALCarry(
            x=x_next,
            y=y_next,
            y_hat=y_hat_next,
            rho=jnp.where(need_grow, jnp.minimum(safe_rho * rho_factor, rho_max), c.rho),
            v_inf=jnp.where(freeze, c.v_inf, v_inf),
            prim_viol=jnp.where(freeze, c.prim_viol, prim_viol),
            comp_viol=jnp.where(freeze, c.comp_viol, comp_viol),
            inner_res=jnp.where(freeze, c.inner_res, inner_res),
            inner_gamma=jnp.where(freeze, c.inner_gamma, inner_gamma),
            outer_step=jnp.where(lane_done, c.outer_step, c.outer_step + jnp.int32(1)),
            total_inner_iters=jnp.where(
                lane_done, c.total_inner_iters, c.total_inner_iters + inner_iters
            ),
            converged=c.converged | conv_step,
            has_nonfinite=c.has_nonfinite | ((~lane_done) & step_nonfinite),
        )

    final = method.adjoint.while_loop(
        _cond, _body, init_carry, max_steps=method.max_outer_iterations
    )
    status = loop_status(has_nonfinite=final.has_nonfinite, converged=final.converged)
    z_sol = jnp.concatenate([final.x, final.y], axis=0)
    return (
        z_sol,
        status,
        final.outer_step,
        final.total_inner_iters,
        final.prim_viol,
        final.inner_res,
        final.inner_gamma,
    )


class AugmentedLagrangian(Method[ConstrainedOptimizationProblem]):
    r"""Safeguarded Augmented Lagrangian solver with matrix-free PANOC+ inner solves.

    Implements De Marchi, Jia, Kanzow & Mehlitz (2023) for
    :class:`ConstrainedOptimizationProblem`:

    .. math::

        \min_{x} \; f(x, d) + g(x) \quad \text{s.t.} \quad h(x, d) \in D.

    Differentiates through converged primal-dual KKT fixed points using
    :class:`~opifex.core.solver.ImplicitAdjoint` (defaulting to matrix-free
    :func:`~opifex.core.solver.lsmr_tangent_solve`) or through unrolled outer
    iterations via :class:`~opifex.core.solver.RecursiveCheckpointAdjoint`.

    Attributes:
        max_outer_iterations: Maximum outer ALM multiplier/penalty updates.
        max_inner_iterations: Maximum inner PANOC+ iterations per outer step.
        tol: Primal stationarity tolerance for the inner problem.
        constraint_tol: Primal feasibility and complementarity infinity-norm tolerance.
        initial_penalty: Initial penalty parameter :math:`\rho_0 > 0`.
        penalty_factor: Penalty growth multiplier :math:`\Delta > 1`.
        max_penalty: Upper cap on penalty :math:`\rho_{\max}`.
        penalty_theta: Sufficient feasibility decrease factor in ``(0, 1)``.
        dual_bound: Safeguard bound :math:`y_{\max} > 0` clamping :math:`\hat{y}`.
        initial_step: Initial PANOC+ forward-backward step size :math:`\gamma_0 > 0`.
        lbfgs_memory: L-BFGS ring-buffer length for inner PANOC+ solves.
        initial_inner_tol: Optional starting inner stationarity tolerance
            :math:`\epsilon_0 \ge \text{tol}` decayed geometrically by ``inner_tol_decay``
            each outer iteration (:math:`\epsilon_k = \max(\text{tol}, \epsilon_0 \rho^k)`).
            ``None`` uses constant ``tol``.
        inner_tol_decay: Geometric decay factor in ``(0, 1]`` for ``initial_inner_tol``.
        eps_f: Optional traced objective noise bound in ``[0, 1)`` forwarded to inner
            PANOC+ solves.
        max_no_progress: Maximum consecutive bitwise-unchanged inner iterations before
            inner stall (default ``10``).
        adjoint: Differentiation rule (``ImplicitAdjoint(lsmr_tangent_solve)`` by default).
    """

    max_outer_iterations: int = struct.field(pytree_node=False, default=25)
    max_inner_iterations: int = struct.field(pytree_node=False, default=200)
    tol: float = struct.field(pytree_node=False, default=1e-6)
    constraint_tol: float = struct.field(pytree_node=False, default=1e-6)
    initial_penalty: float = struct.field(pytree_node=False, default=10.0)
    penalty_factor: float = struct.field(pytree_node=False, default=5.0)
    max_penalty: float = struct.field(pytree_node=False, default=1e8)
    penalty_theta: float = struct.field(pytree_node=False, default=0.25)
    dual_bound: float = struct.field(pytree_node=False, default=1e8)
    initial_step: float = struct.field(pytree_node=False, default=1.0)
    lbfgs_memory: int = struct.field(pytree_node=False, default=10)
    initial_inner_tol: float | None = struct.field(pytree_node=False, default=None)
    inner_tol_decay: float = struct.field(pytree_node=False, default=0.5)
    eps_f: float | jax.Array | None = None
    max_no_progress: int = struct.field(pytree_node=False, default=DEFAULT_MAX_NO_PROGRESS)
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint = struct.field(
        pytree_node=False,
        default_factory=lambda: ImplicitAdjoint(linear_solver=lsmr_tangent_solve),
    )

    def _validate_configuration(self) -> None:
        """Validate Augmented Lagrangian static hyperparameters."""
        _validate_positive_ints(
            (
                ("max_outer_iterations", self.max_outer_iterations),
                ("max_inner_iterations", self.max_inner_iterations),
            )
        )
        pos_pairs: list[tuple[str, float]] = [
            ("tol", self.tol),
            ("constraint_tol", self.constraint_tol),
            ("initial_penalty", self.initial_penalty),
            ("max_penalty", self.max_penalty),
            ("dual_bound", self.dual_bound),
            ("initial_step", self.initial_step),
        ]
        if self.initial_inner_tol is not None:
            pos_pairs.append(("initial_inner_tol", self.initial_inner_tol))
        _validate_positive_floats(tuple(pos_pairs))
        if self.eps_f is not None:
            validate_traced_tolerance("eps_f", self.eps_f, allow_zero=True, upper_bound=1.0)
        validate_max_no_progress(self.max_no_progress)
        if not (math.isfinite(self.inner_tol_decay) and 0.0 < self.inner_tol_decay <= 1.0):
            raise ValueError(f"inner_tol_decay must lie in (0, 1]; got {self.inner_tol_decay}")
        if not (math.isfinite(self.penalty_factor) and self.penalty_factor > 1.0):
            raise ValueError(f"penalty_factor must be finite and > 1; got {self.penalty_factor}")
        _validate_open_unit_interval("penalty_theta", self.penalty_theta)
        _validate_lbfgs_and_adjoint(self.lbfgs_memory, self.adjoint)

    def _solve_implicit(
        self,
        *,
        fh_flat: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
        h_flat: Callable[[jax.Array], jax.Array],
        proj_d_flat: Callable[[jax.Array], jax.Array],
        prox_x_flat: Callable[[jax.Array, jax.Array], jax.Array],
        g_flat: Callable[[jax.Array], jax.Array] | None,
        x0_flat: jax.Array,
        y0_flat: jax.Array,
        adjoint: ImplicitAdjoint,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Differentiate Safeguarded ALM via implicit differentiation on KKT fixed points."""
        n_x = x0_flat.shape[0]
        z_fwd, status_fwd, outer_fwd, inner_fwd, prim_viol_fwd, inner_res_fwd, gamma_fwd = (
            jax.lax.stop_gradient(
                _al_outer_loop(
                    fh_flat=fh_flat,
                    h_flat=h_flat,
                    proj_d_flat=proj_d_flat,
                    prox_x_flat=prox_x_flat,
                    g_flat=g_flat,
                    x0_flat=x0_flat,
                    y0_flat=y0_flat,
                    method=self,
                )
            )
        )
        eta_opt = jax.lax.stop_gradient(gamma_fwd)

        def _lagrangian_with_constraints(
            x_vec: jax.Array, y_vec: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            f_val, h_val = fh_flat(x_vec)
            return f_val + jnp.dot(h_val, y_vec), h_val

        val_and_grad_lag = jax.value_and_grad(_lagrangian_with_constraints, argnums=0, has_aux=True)

        def _kkt_residual(z_vec: jax.Array) -> jax.Array:
            x_vec, y_vec = z_vec[:n_x], z_vec[n_x:]
            (_, h_val), g_x = val_and_grad_lag(x_vec, y_vec)
            f_x = x_vec - prox_x_flat(x_vec - eta_opt * g_x, eta_opt)
            f_y = h_val - proj_d_flat(h_val + y_vec)
            return jnp.concatenate([f_x, f_y], axis=0)

        def _forward_al(_init_z: jax.Array) -> tuple[jax.Array, ...]:
            return z_fwd, status_fwd, outer_fwd, inner_fwd, prim_viol_fwd, inner_res_fwd

        z_opt, status, outer_iters, inner_iters_f, prim_viol, inner_res = (
            solve_custom_root_with_aux(
                _kkt_residual,
                jnp.concatenate([x0_flat, y0_flat], axis=0),
                _forward_al,
                adjoint.linear_solver,
            )
        )
        return z_opt, status, outer_iters, inner_iters_f.astype(jnp.int32), prim_viol, inner_res

    def solve(self, problem: ConstrainedOptimizationProblem) -> Solution:
        """Solve a :class:`ConstrainedOptimizationProblem` via Safeguarded ALM + PANOC+.

        Args:
            problem: Constrained composite optimization problem instance.

        Returns:
            Solution with ``fields={"params", "duals"}``, ``metrics``, ``status``, and ``stats``.

        Raises:
            TypeError: If ``problem`` is not a ``ConstrainedOptimizationProblem``.
            ValueError: If ``initial_duals`` flattened shape mismatches ``constraint_fn`` output.
        """
        if not isinstance(problem, ConstrainedOptimizationProblem):
            raise TypeError(
                "AugmentedLagrangian expects ConstrainedOptimizationProblem, "
                f"got {type(problem).__name__}"
            )
        self._validate_configuration()
        dtype = infer_inexact_dtype(problem.initial_params, problem.args, problem.initial_duals)
        init_cast = cast_inexact_pytree(problem.initial_params, dtype)
        args_typed = cast_inexact_pytree(problem.args, dtype)
        x0_flat, unravel_x = ravel_pytree(init_cast)
        constraint_proj = problem.constraint_proj or _default_nonpositive_proj

        c0_tree = cast_inexact_pytree(
            call_unary_or_binary(problem.constraint_fn, init_cast, args_typed), dtype
        )
        c0_flat, unravel_c = ravel_pytree(c0_tree)
        if problem.initial_duals is not None:
            y0_flat, _ = ravel_pytree(cast_inexact_pytree(problem.initial_duals, dtype))
            if y0_flat.shape != c0_flat.shape:
                raise ValueError(
                    f"initial_duals flattened shape {y0_flat.shape} does not match "
                    f"constraint_fn output shape {c0_flat.shape}"
                )
        else:
            y0_flat = jnp.zeros_like(c0_flat)

        def _f_flat(x_vec: jax.Array) -> jax.Array:
            return _call_smooth(problem.smooth_fn, unravel_x(x_vec), args_typed, dtype)

        def _h_flat(x_vec: jax.Array) -> jax.Array:
            c_tree = call_unary_or_binary(problem.constraint_fn, unravel_x(x_vec), args_typed)
            return ravel_pytree(cast_inexact_pytree(c_tree, dtype))[0]

        _fh_flat = _make_joint_evaluator(
            problem.value_and_constraints_fn, _f_flat, _h_flat, unravel_x, args_typed, dtype
        )

        def _proj_d_flat(z_vec: jax.Array) -> jax.Array:
            return ravel_pytree(cast_inexact_pytree(constraint_proj(unravel_c(z_vec)), dtype))[0]

        def _prox_x_flat(vec: jax.Array, step: jax.Array) -> jax.Array:
            out_tree = _call_optional_prox(problem.prox_fn, unravel_x(vec), step, args_typed)
            return ravel_pytree(cast_inexact_pytree(out_tree, dtype))[0]

        nonsmooth_fn = problem.nonsmooth_fn
        g_flat = (
            None
            if nonsmooth_fn is None
            else (lambda vec: _call_nonsmooth(nonsmooth_fn, unravel_x(vec), args_typed, dtype))
        )
        n_x = x0_flat.shape[0]
        if isinstance(self.adjoint, ImplicitAdjoint):
            z_opt, status, outer_iters, inner_iters, prim_viol, inner_res = self._solve_implicit(
                fh_flat=_fh_flat,
                h_flat=_h_flat,
                proj_d_flat=_proj_d_flat,
                prox_x_flat=_prox_x_flat,
                g_flat=g_flat,
                x0_flat=x0_flat,
                y0_flat=y0_flat,
                adjoint=self.adjoint,
            )
        else:
            z_raw, status, outer_iters, inner_iters, prim_viol, inner_res, _ = _al_outer_loop(
                fh_flat=_fh_flat,
                h_flat=_h_flat,
                proj_d_flat=_proj_d_flat,
                prox_x_flat=_prox_x_flat,
                g_flat=g_flat,
                x0_flat=x0_flat,
                y0_flat=y0_flat,
                method=self,
            )
            z_opt = guard_unconverged_tangents(z_raw, is_successful(status))

        x_opt = z_opt[:n_x]
        y_opt = z_opt[n_x:]
        params_opt = unravel_x(x_opt)
        duals_opt = unravel_c(y_opt)
        obj_val = _f_flat(x_opt)
        return Solution(
            fields={"params": params_opt, "duals": duals_opt},
            metrics={
                "objective": obj_val,
                "constraint_violation": prim_viol,
                "kkt_inf_norm": inner_res,
            },
            status=status,
            stats={
                "num_iterations": outer_iters,
                "inner_iterations": inner_iters,
            },
        )


def panoc_plus(  # noqa: PLR0913  # mirrors PANOCPlus solver hyperparameters
    problem: CompositeOptimizationProblem,
    *,
    max_iterations: int = 200,
    tol: float | jax.Array = 1e-6,
    rtol: float | jax.Array | None = None,
    eps_f: float | jax.Array | None = None,
    max_no_progress: int = DEFAULT_MAX_NO_PROGRESS,
    initial_step: float = 1.0,
    lbfgs_memory: int = 10,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | None = None,
) -> Solution:
    """Solve ``problem`` with :class:`PANOCPlus`.

    Args:
        problem: Composite optimization problem instance.
        max_iterations: Maximum outer PANOC+ iterations.
        tol: Traced absolute infinity-norm proximal residual tolerance.
        rtol: Optional traced relative tolerance scaling the initial residual.
        eps_f: Optional traced objective noise bound in ``[0, 1)``.
        max_no_progress: Maximum consecutive bitwise-unchanged iterates before stall.
        initial_step: Initial forward-backward step size.
        lbfgs_memory: Number of secant pairs in L-BFGS ring buffer.
        adjoint: Optional differentiation rule.

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution`.
    """
    method = PANOCPlus(
        max_iterations=max_iterations,
        tol=tol,
        rtol=rtol,
        eps_f=eps_f,
        max_no_progress=max_no_progress,
        initial_step=initial_step,
        lbfgs_memory=lbfgs_memory,
        adjoint=adjoint or ImplicitAdjoint(linear_solver=lsmr_tangent_solve),
    )
    return solve(problem, method)


def augmented_lagrangian(
    problem: ConstrainedOptimizationProblem,
    *,
    max_outer_iterations: int = 25,
    max_inner_iterations: int = 200,
    tol: float = 1e-6,
    constraint_tol: float = 1e-6,
    initial_penalty: float = 10.0,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | None = None,
) -> Solution:
    """Solve ``problem`` with :class:`AugmentedLagrangian`.

    Args:
        problem: Constrained composite optimization problem instance.
        max_outer_iterations: Maximum outer ALM updates.
        max_inner_iterations: Maximum inner PANOC+ iterations per outer step.
        tol: Inner primal stationarity tolerance.
        constraint_tol: Primal feasibility and complementarity tolerance.
        initial_penalty: Initial penalty parameter.
        adjoint: Optional differentiation rule.

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution`.
    """
    method = AugmentedLagrangian(
        max_outer_iterations=max_outer_iterations,
        max_inner_iterations=max_inner_iterations,
        tol=tol,
        constraint_tol=constraint_tol,
        initial_penalty=initial_penalty,
        adjoint=adjoint or ImplicitAdjoint(linear_solver=lsmr_tangent_solve),
    )
    return solve(problem, method)


__all__ = [
    "AugmentedLagrangian",
    "ConstrainedOptimizationProblem",
    "PANOCPlus",
    "augmented_lagrangian",
    "panoc_plus",
]
