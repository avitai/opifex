r"""Pure-JAX restarted Condat-Vũ / Chambolle-Pock PDHG forward solver for LPs and QPs.

Runs primal-dual hybrid gradient with:

* :math:`O(n^2)` power-iteration spectral-norm estimates for both :math:`\|A\|_2` and
  :math:`\|Q\|_2` (avoiding :math:`O(n^3)` SVDs),
* closed-form Condat-Vũ / Chambolle-Pock step sizing :math:`\tau (\|Q\|_2 + \sigma \|A\|_2^2)
  = \rho < 1` so primal weight :math:`\omega` can adapt cleanly for both LPs and QPs, and
* KKT-greedy adaptive and artificial restarts (Applegate et al. 2021, 2023).

References:
    * Chambolle, A., & Pock, T. (2011). "A first-order primal-dual algorithm for convex
      problems with applications to imaging." *J. Math. Imaging Vis.* 40(1), 120-145.
    * Condat, L. (2013). "A primal-dual splitting method for convex optimization involving
      Lipschitzian, proximable and linear composite terms." *J. Optim. Theory Appl.*
      158(2), 460-479.
    * Chambolle, A., & Pock, T. (2016). "On the ergodic convergence rates of a first-order
      primal-dual algorithm." *Math. Program.* 159, 253-287.
    * Applegate, D., et al. (2021). "Practical large-scale linear programming using
      primal-dual hybrid gradient." *NeurIPS* 34, 20243-20257.
    * Applegate, D., Hinder, O., Lu, H., & Lubin, M. (2023). "Faster first-order
      primal-dual methods for linear programming using restarts and sharpness."
      *Math. Program.* 201, 133-184.
    * Kuczyński, J., & Woźniakowski, H. (1992). "Estimating the largest eigenvalue by the
      power and Lanczos algorithms with a random start." *SIAM J. Matrix Anal. Appl.*
      13(4), 1094-1122 (Theorem 4.1(a)).
    * Stellato, B., et al. (2020). "OSQP: An operator splitting solver for quadratic
      programs." *Math. Program. Comput.* 12, 637-672 (§5.2).
"""

import math

import jax
import jax.numpy as jnp
from flax import struct
from substrax.control_flow import while_loop
from substrax.math import safe_divide, safe_norm

from opifex.solvers.qp._equilibration import (
    dual_infeasibility_certificate,
    is_optimal,
    max_abs,
    optimality_measures,
    primal_infeasibility_certificate,
    project_box,
    QPData,
    symmetrize,
)


_STEP_SAFETY: float = 0.9
# With rel_err = 0.04 on ||A||_2 and ||Q||_2, (1 - 0.04)^2 = 0.9216 > _STEP_SAFETY = 0.9,
# so tau * (||Q||_2 + sigma * ||A||_2^2) <= 0.9 / 0.9216 = 0.9766 < 1 (Condat-Vu stability).
_NORM_REL_ERROR: float = 0.04
_NORM_FAILURE_PROB: float = 1e-4
_NORM_SEED: int = 0
_TERMINATION_EVAL_FREQ: int = 64
_ARTIFICIAL_RESTART_THRESHOLD: float = 0.36
_SUFFICIENT_REDUCTION: float = 0.2
_NECESSARY_REDUCTION: float = 0.8
_PRIMAL_WEIGHT_SMOOTHING: float = 0.5
_MIN_PRIMAL_WEIGHT: float = 1e-5
_MAX_PRIMAL_WEIGHT: float = 1e5
_INFEAS_TOL_FLOOR: float = 1e-8
_INFEAS_EPS_MULT: float = 100.0


class _PDHGState(struct.PyTreeNode):
    """Loop state for restarted Condat-Vũ / Chambolle-Pock PDHG."""

    primal: jax.Array
    dual_eq: jax.Array
    primal_avg: jax.Array
    dual_avg: jax.Array
    avg_count: jax.Array
    restart_primal: jax.Array
    restart_dual: jax.Array
    last_reduction_ratio: jax.Array
    primal_weight: jax.Array
    iteration: jax.Array
    converged: jax.Array
    primal_infeasible: jax.Array
    dual_infeasible: jax.Array


def _power_method_failure_probability(
    dim: int,
    rel_eigen_err: float,
    num_iters: int,
) -> float:
    """Return Kuczyński & Woźniakowski (1992, Theorem 4.1(a)) power-method failure bound."""
    if dim <= 1:
        return 0.0
    if num_iters < 2:
        return 1.0
    coeff = min(0.824, 0.354 / math.sqrt(rel_eigen_err * (num_iters - 1)))
    return coeff * math.sqrt(dim) * ((1.0 - rel_eigen_err) ** (num_iters - 0.5))


def _power_method_sweeps(
    dim: int,
    rel_eigen_err: float,
    failure_prob: float = _NORM_FAILURE_PROB,
) -> int:
    """Return sweep count ensuring failure probability <= ``failure_prob``."""
    if dim <= 1:
        return 1
    k = 2
    while _power_method_failure_probability(dim, rel_eigen_err, k) > failure_prob:
        k += 1
    return k


def _estimate_matrix_norm(matrix: jax.Array, n_iters: int | None = None) -> jax.Array:
    """Estimate spectral norm ``||matrix||_2`` via Gaussian-seeded power iteration.

    Uses a fixed-key Gaussian start (zero probability of orthogonality to the top
    singular vector) and derives the sweep count from Kuczyński & Woźniakowski
    (1992, Theorem 4.1(a)) for relative singular-value error ``_NORM_REL_ERROR``
    and failure probability ``_NORM_FAILURE_PROB``.
    """
    dtype = matrix.dtype
    if matrix.size == 0:
        return jnp.asarray(0.0, dtype=dtype)
    mat = matrix.T if matrix.shape[0] < matrix.shape[1] else matrix
    dim = mat.shape[1]
    rel_eigen_err = 1.0 - (1.0 - _NORM_REL_ERROR) ** 2
    sweeps = _power_method_sweeps(dim, rel_eigen_err) if n_iters is None else n_iters
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    init_v = jax.random.normal(jax.random.key(_NORM_SEED), (dim,), dtype=dtype)
    init_v = init_v / jnp.maximum(safe_norm(init_v), tiny)

    def _step(vec: jax.Array, _: None) -> tuple[jax.Array, None]:
        """Apply ``mat.T @ (mat @ vec)`` and normalize."""
        mv = mat @ vec
        mtmv = mat.T @ mv
        return mtmv / jnp.maximum(safe_norm(mtmv), tiny), None

    v_final, _ = jax.lax.scan(_step, init_v, xs=None, length=sweeps)
    return jax.lax.stop_gradient(safe_norm(mat @ v_final))


def _estimate_symmetric_norm(matrix: jax.Array, n_iters: int | None = None) -> jax.Array:
    """Estimate spectral norm ``||Q||_2`` of symmetric PSD ``Q`` via Gaussian power iteration."""
    dtype = matrix.dtype
    if matrix.size == 0:
        return jnp.asarray(0.0, dtype=dtype)
    dim = matrix.shape[0]
    sweeps = _power_method_sweeps(dim, _NORM_REL_ERROR) if n_iters is None else n_iters
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    init_v = jax.random.normal(jax.random.key(_NORM_SEED), (dim,), dtype=dtype)
    init_v = init_v / jnp.maximum(safe_norm(init_v), tiny)

    def _step(vec: jax.Array, _: None) -> tuple[jax.Array, None]:
        """Apply ``Q @ vec`` and normalize."""
        qv = matrix @ vec
        return qv / jnp.maximum(safe_norm(qv), tiny), None

    v_final, _ = jax.lax.scan(_step, init_v, xs=None, length=sweeps)
    return jax.lax.stop_gradient(safe_norm(matrix @ v_final))


def _step_sizes(
    primal_weight: jax.Array,
    a_norm: jax.Array,
    q_norm: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute Condat-Vũ primal/dual step sizes ``(tau, sigma)`` satisfying stability.

    Solves ``(eta / omega) * ||Q||_2 + eta^2 * ||A||_2^2 = safety`` in closed form so
    ``tau = eta / omega`` and ``sigma = eta * omega`` satisfy
    ``tau * (||Q||_2 + sigma * ||A||_2^2) = safety < 1`` for every ``omega > 0``.
    """
    dtype = primal_weight.dtype
    safety = jnp.asarray(_STEP_SAFETY, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    a_eff = jnp.where(a_norm > tiny, a_norm, jnp.where(q_norm > tiny, zero, one))
    l_over_w = q_norm / primal_weight
    disc = l_over_w * l_over_w + 4.0 * safety * a_eff * a_eff
    denom = l_over_w + jnp.sqrt(jnp.maximum(disc, tiny * tiny))
    eta = (2.0 * safety) / jnp.maximum(denom, tiny)
    return eta / primal_weight, eta * primal_weight


def _initial_primal_weight(linear: jax.Array, eq_rhs: jax.Array) -> jax.Array:
    """Compute scale-invariant initial primal weight ``||q||_2 / ||b||_2`` (fallback ``1.0``)."""
    dtype = linear.dtype
    q_norm = safe_norm(linear)
    b_norm = safe_norm(eq_rhs) if eq_rhs.size > 0 else jnp.asarray(0.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    both_pos = (q_norm > tiny) & (b_norm > tiny)
    raw = safe_divide(q_norm, b_norm, fill_value=1.0)
    clamped = jnp.clip(
        raw,
        jnp.asarray(_MIN_PRIMAL_WEIGHT, dtype=dtype),
        jnp.asarray(_MAX_PRIMAL_WEIGHT, dtype=dtype),
    )
    return jnp.where(both_pos, clamped, jnp.asarray(1.0, dtype=dtype))


def _weighted_kkt_residual(
    data: QPData,
    primal: jax.Array,
    dual_eq: jax.Array,
    primal_weight: jax.Array,
    *,
    is_lp: bool,
) -> jax.Array:
    """Evaluate weighted KKT restart score (Applegate et al. 2023)."""
    measures = optimality_measures(data, primal, dual_eq, eps_ratio=1.0)
    if is_lp:
        dual_norm = max_abs(measures.dual_residual)
        return jnp.maximum(
            jnp.maximum(primal_weight * measures.primal_residual_norm, dual_norm / primal_weight),
            measures.absolute_gap,
        )
    return jnp.maximum(
        jnp.maximum(
            primal_weight * measures.relative_primal_residual,
            measures.relative_dual_residual / primal_weight,
        ),
        measures.relative_gap,
    )


def _average_or_current(state: _PDHGState) -> tuple[jax.Array, jax.Array]:
    """Return the running average once populated, else the current iterate."""
    has_avg = state.avg_count > 0
    return (
        jnp.where(has_avg, state.primal_avg, state.primal),
        jnp.where(has_avg, state.dual_avg, state.dual_eq),
    )


def _take_step(
    state: _PDHGState,
    data: QPData,
    tau: jax.Array,
    sigma: jax.Array,
) -> _PDHGState:
    """Execute one Condat-Vũ / Chambolle-Pock iteration and update running averages."""
    grad_x = data.quadratic @ state.primal + data.linear + data.eq_matrix.T @ state.dual_eq
    x_next = project_box(state.primal - tau * grad_x, data.lower, data.upper)
    y_next = state.dual_eq + sigma * (data.eq_matrix @ (2.0 * x_next - state.primal) - data.eq_rhs)
    weight = 1.0 / (state.avg_count.astype(x_next.dtype) + 1.0)
    return _PDHGState(
        primal=x_next,
        dual_eq=y_next,
        primal_avg=state.primal_avg + weight * (x_next - state.primal_avg),
        dual_avg=state.dual_avg + weight * (y_next - state.dual_avg),
        avg_count=state.avg_count + jnp.asarray(1, dtype=jnp.int32),
        restart_primal=state.restart_primal,
        restart_dual=state.restart_dual,
        last_reduction_ratio=state.last_reduction_ratio,
        primal_weight=state.primal_weight,
        iteration=state.iteration + jnp.asarray(1, dtype=jnp.int32),
        converged=state.converged,
        primal_infeasible=state.primal_infeasible,
        dual_infeasible=state.dual_infeasible,
    )


def _apply_restart(state: _PDHGState, data: QPData, *, is_lp: bool) -> _PDHGState:
    """Apply KKT-greedy adaptive and artificial restart with primal-weight smoothing."""
    dtype = state.primal.dtype
    omega = state.primal_weight
    cur_kkt = _weighted_kkt_residual(data, state.primal, state.dual_eq, omega, is_lp=is_lp)
    avg_kkt = _weighted_kkt_residual(data, state.primal_avg, state.dual_avg, omega, is_lp=is_lp)
    use_avg = cur_kkt >= avg_kkt
    cand_kkt = jnp.where(use_avg, avg_kkt, cur_kkt)
    last_kkt = _weighted_kkt_residual(
        data, state.restart_primal, state.restart_dual, omega, is_lp=is_lp
    )
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    ratio = jax.lax.stop_gradient(
        jnp.where(last_kkt > eps, cand_kkt / jnp.maximum(last_kkt, eps), 1.0)
    )
    adaptive = (ratio < _NECESSARY_REDUCTION) & (
        (ratio < _SUFFICIENT_REDUCTION) | (ratio > state.last_reduction_ratio)
    )
    artificial = state.avg_count.astype(dtype) >= (
        _ARTIFICIAL_RESTART_THRESHOLD * state.iteration.astype(dtype)
    )
    do_restart = (state.avg_count > 0) & (adaptive | artificial)

    new_x = jnp.where(use_avg, state.primal_avg, state.primal)
    new_y = jnp.where(use_avg, state.dual_avg, state.dual_eq)
    p_dist = safe_norm(state.primal_avg - state.restart_primal)
    d_dist = safe_norm(state.dual_avg - state.restart_dual)
    moved = (p_dist > eps) & (d_dist > eps)
    log_ratio = jnp.log(jnp.maximum(d_dist, eps)) - jnp.log(jnp.maximum(p_dist, eps))
    updated_w = jnp.clip(
        jnp.exp(
            _PRIMAL_WEIGHT_SMOOTHING * log_ratio + (1.0 - _PRIMAL_WEIGHT_SMOOTHING) * jnp.log(omega)
        ),
        jnp.asarray(_MIN_PRIMAL_WEIGHT, dtype=dtype),
        jnp.asarray(_MAX_PRIMAL_WEIGHT, dtype=dtype),
    )
    new_weight = jnp.where(moved, updated_w, omega)

    restarted = _PDHGState(
        primal=new_x,
        dual_eq=new_y,
        primal_avg=jnp.zeros_like(new_x),
        dual_avg=jnp.zeros_like(new_y),
        avg_count=jnp.zeros_like(state.avg_count),
        restart_primal=new_x,
        restart_dual=new_y,
        last_reduction_ratio=ratio,
        primal_weight=new_weight,
        iteration=state.iteration,
        converged=state.converged,
        primal_infeasible=state.primal_infeasible,
        dual_infeasible=state.dual_infeasible,
    )
    return jax.tree.map(lambda a, b: jnp.where(do_restart, a, b), restarted, state)


def _sanitize_finished_state(state: _PDHGState, done: jax.Array) -> _PDHGState:
    """Double-where guard finished/nonfinite lanes so vmap + checkpoint AD stays finite."""

    def _guard_leaf(leaf: jax.Array) -> jax.Array:
        """Replace non-finite values on completed lanes with stop-gradient zeros."""
        if not jnp.issubdtype(leaf.dtype, jnp.inexact):
            return leaf
        clean = jax.lax.stop_gradient(jnp.where(jnp.isfinite(leaf), leaf, jnp.zeros_like(leaf)))
        return jnp.where(done, clean, leaf)

    return jax.tree.map(_guard_leaf, state)


def run_pdhg(
    data: QPData,
    *,
    tol: float,
    max_iterations: int,
    is_lp: bool,
    checkpointed: bool = False,
    valid_bounds: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run restarted Condat-Vũ PDHG with QP/LP infeasibility detection.

    Args:
        data: Equilibrated equality-box :class:`QPData`.
        tol: PDLP relative optimality tolerance.
        max_iterations: Positive finite outer step limit.
        is_lp: Whether the problem has zero quadratic term.
        checkpointed: Whether to run the outer loop with reverse-mode checkpointing.
        valid_bounds: Optional scalar boolean array; when ``False``, exits at iteration 0.

    Returns:
        Tuple ``(primal, dual_eq, primal_infeasible, dual_infeasible, num_iterations)``.
    """
    dtype = data.linear.dtype
    sym_data = QPData(
        quadratic=symmetrize(data.quadratic),
        linear=data.linear,
        eq_matrix=data.eq_matrix,
        eq_rhs=data.eq_rhs,
        lower=data.lower,
        upper=data.upper,
    )
    a_norm = _estimate_matrix_norm(sym_data.eq_matrix)
    q_norm = (
        jnp.asarray(0.0, dtype=dtype) if is_lp else _estimate_symmetric_norm(sym_data.quadratic)
    )

    x0 = project_box(jnp.zeros_like(sym_data.linear), sym_data.lower, sym_data.upper)
    y0 = jnp.zeros_like(sym_data.eq_rhs)
    init_weight = _initial_primal_weight(sym_data.linear, sym_data.eq_rhs)
    init_done = (
        jnp.asarray(False, dtype=jnp.bool_)
        if valid_bounds is None
        else (~jnp.asarray(valid_bounds, dtype=jnp.bool_))
    )
    init = _PDHGState(
        primal=x0,
        dual_eq=y0,
        primal_avg=jnp.zeros_like(x0),
        dual_avg=jnp.zeros_like(y0),
        avg_count=jnp.asarray(0, dtype=jnp.int32),
        restart_primal=x0,
        restart_dual=y0,
        last_reduction_ratio=jnp.asarray(1.0, dtype=dtype),
        primal_weight=init_weight,
        iteration=jnp.asarray(0, dtype=jnp.int32),
        converged=init_done,
        primal_infeasible=jnp.asarray(False, dtype=jnp.bool_),
        dual_infeasible=jnp.asarray(False, dtype=jnp.bool_),
    )
    tol_arr = jnp.asarray(tol, dtype=dtype)
    eps_infeas = jnp.asarray(
        max(_INFEAS_TOL_FLOOR, _INFEAS_EPS_MULT * float(jnp.finfo(dtype).eps)),
        dtype=dtype,
    )
    limit = int(max_iterations)
    inner_indices = jnp.arange(_TERMINATION_EVAL_FREQ, dtype=jnp.int32)

    def _outer(state: _PDHGState) -> _PDHGState:
        """Check optimality and infeasibility certificates, restart, and advance one block."""
        x_eval, y_eval = _average_or_current(state)
        measures = optimality_measures(sym_data, x_eval, y_eval, eps_ratio=1.0)
        nonfinite = (~jnp.all(jnp.isfinite(x_eval))) | (~jnp.all(jnp.isfinite(y_eval)))
        opt = (~nonfinite) & is_optimal(measures, tol_arr)
        check_inf = (~opt) & (~nonfinite) & (state.iteration >= _TERMINATION_EVAL_FREQ)
        p_inf = check_inf & primal_infeasibility_certificate(sym_data, state.dual_eq, eps_infeas)
        d_inf = (
            check_inf
            & (~p_inf)
            & dual_infeasibility_certificate(sym_data, state.primal - x0, eps_infeas)
        )
        done = opt | p_inf | d_inf | (state.iteration >= limit) | nonfinite
        state_checked = state.replace(
            converged=done,
            primal_infeasible=p_inf,
            dual_infeasible=d_inf,
        )

        def _advance(cur: _PDHGState) -> _PDHGState:
            """Apply restart scheme and run up to ``_TERMINATION_EVAL_FREQ`` PDHG steps."""
            cur_safe = _sanitize_finished_state(cur, done) if checkpointed else cur
            restarted = _apply_restart(cur_safe, sym_data, is_lp=is_lp)
            tau, sigma = _step_sizes(restarted.primal_weight, a_norm, q_norm)
            n_steps = jnp.minimum(_TERMINATION_EVAL_FREQ, limit - restarted.iteration)

            def _inner(s: _PDHGState, step_idx: jax.Array) -> tuple[_PDHGState, None]:
                """Masked single PDHG step."""
                active = step_idx < n_steps
                s_in = _sanitize_finished_state(s, ~active) if checkpointed else s
                nxt = _take_step(s_in, sym_data, tau, sigma)
                return jax.tree.map(lambda a, b: jnp.where(active, a, b), nxt, s), None

            advanced, _ = jax.lax.scan(_inner, restarted, inner_indices)
            return advanced

        return jax.lax.cond(done, lambda s: s, _advance, state_checked)

    max_outer = max(1, (limit + _TERMINATION_EVAL_FREQ - 1) // _TERMINATION_EVAL_FREQ) + 1
    kind = "checkpointed" if checkpointed else "lax"
    final = while_loop(lambda s: ~s.converged, _outer, init, kind=kind, max_steps=max_outer)
    x_out, y_out = _average_or_current(final)
    return x_out, y_out, final.primal_infeasible, final.dual_infeasible, final.iteration


def identify_active_set_from_dual(
    data: QPData,
    primal: jax.Array,
    dual_eq: jax.Array,
    active_tol: float,
) -> tuple[jax.Array, jax.Array]:
    """Identify active bounds via Robinson projected-gradient sign (Stellato 2020 §4.3).

    Avoids pinning strictly interior points near a bound based on primal proximity alone:
    a bound is marked active only when fixed (``u - l <= active_tol``) or when the
    projected-gradient step pushes strictly across the bound (``x - g < l`` / ``x - g > u``).

    Args:
        data: Equality-box :class:`QPData`.
        primal: Approximate primal vector of shape ``(n,)``.
        dual_eq: Approximate equality multiplier vector of shape ``(m,)``.
        active_tol: Fixed-variable tolerance for equal lower and upper bounds.

    Returns:
        Tuple ``(active_lower, active_upper)`` of mutually exclusive ``{0, 1}`` masks.
    """
    dtype = primal.dtype
    tol = jnp.asarray(active_tol, dtype=dtype)
    grad_x = symmetrize(data.quadratic) @ primal + data.linear + data.eq_matrix.T @ dual_eq
    finite_l = jnp.isfinite(data.lower)
    finite_u = jnp.isfinite(data.upper)
    safe_l = jnp.where(finite_l, data.lower, primal)
    safe_u = jnp.where(finite_u, data.upper, primal)

    fixed = finite_l & finite_u & ((safe_u - safe_l) <= tol)
    active_l = (fixed | (finite_l & ((primal - grad_x) < safe_l))).astype(dtype)
    active_u = ((~fixed) & finite_u & ((primal - grad_x) > safe_u)).astype(dtype) * (1.0 - active_l)
    return active_l, active_u
