"""Pure-JAX matrix-free limited-memory BFGS minimizer (Nocedal & Wright Alg. 7.4).

Implements :class:`LBFGSSolver` as a peer of :class:`~opifex.optimization.second_order.BFGSSolver`
on :class:`~opifex.optimization.second_order.OptimizationProblem`, keeping ``O(m * N)`` memory
via the two-loop recursion with Strong Wolfe zoom line search and selectable differentiation:

* :class:`~opifex.core.solver.ImplicitAdjoint` (default: matrix-free
  :func:`~opifex.core.solver.lsmr_tangent_solve`) for forward and reverse implicit
  differentiation through stationary points ``grad f(x*) = 0`` (Blondel et al. 2022).
* :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` for reverse-mode differentiation
  through the executed finite iterations with bounded checkpoint memory.
* :class:`~opifex.core.solver.DirectAdjoint` for forward- and reverse-mode differentiation
  through the executed finite iterations via bounded scans.

References:
    * Liu, D. C., & Nocedal, J. (1989). "On the limited memory BFGS method for large scale
      optimization." *Mathematical Programming* 45(1-3), 503-528.
    * Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer,
      §7.2, Algorithm 7.4, pp. 177-179.
    * Blondel, M., Berthet, Q., Cuturi, M., Frostig, R., Hoyer, S., Llinares-López, F.,
      Pedregosa, F., & Vert, J.-P. (2022). "Efficient and modular implicit differentiation."
      *NeurIPS* 35.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.control_flow.unvmap import unvmap_any
from substrax.math import safe_sqrt

from opifex.core.solver.adjoint import (
    DirectAdjoint,
    ImplicitAdjoint,
    RecursiveCheckpointAdjoint,
)
from opifex.core.solver.implicit import (
    cast_inexact_pytree,
    infer_inexact_dtype,
    lsmr_tangent_solve,
    solve_custom_root_with_aux,
)
from opifex.core.solver.problem import Method, solve
from opifex.core.solver.solution import Solution
from opifex.core.solver.termination import (
    DEFAULT_MAX_NO_PROGRESS,
    is_no_progress_stalled,
    stationarity_threshold,
    termination_status,
    update_no_progress_count,
    validate_max_no_progress,
    validate_traced_tolerance,
)
from opifex.optimization.second_order._zoom_linesearch import run_zoom_linesearch
from opifex.optimization.second_order.config import LBFGSConfig
from opifex.optimization.second_order.wrappers import (
    _call_objective,
    OptimizationProblem,
)


_HIGHEST = jax.lax.Precision.HIGHEST
LBFGSAdjoint = ImplicitAdjoint | RecursiveCheckpointAdjoint | DirectAdjoint


def _default_lbfgs_adjoint() -> ImplicitAdjoint:
    """Return matrix-free implicit adjoint backed by ``lsmr_tangent_solve``."""
    return ImplicitAdjoint(linear_solver=lsmr_tangent_solve)


class _LBFGSCarry(struct.PyTreeNode):
    """Strongly typed loop carry for pure-JAX two-loop limited-memory BFGS."""

    theta: jax.Array
    value: jax.Array
    grad: jax.Array
    s_mem: jax.Array
    y_mem: jax.Array
    rho_mem: jax.Array
    mem_count: jax.Array
    step_count: jax.Array
    no_progress_count: jax.Array
    initialized: jax.Array
    gtol_eff: jax.Array
    converged: jax.Array
    stalled: jax.Array
    reset_available: jax.Array
    has_nonfinite: jax.Array


def _two_loop_direction(
    grad: jax.Array,
    s_mem: jax.Array,
    y_mem: jax.Array,
    rho_mem: jax.Array,
    mem_count: jax.Array,
    memory_size: int,
) -> jax.Array:
    """Compute Nocedal & Wright (2006, Algorithm 7.4) ``-H_k g_k`` in ``O(m N)``."""
    dtype = grad.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    head = mem_count % memory_size
    prev_idx = (mem_count - jnp.int32(1)) % memory_size

    sy_prev = jnp.dot(y_mem[prev_idx], s_mem[prev_idx], precision=_HIGHEST)
    yy_prev = jnp.dot(y_mem[prev_idx], y_mem[prev_idx], precision=_HIGHEST)
    yy_ok = (
        (mem_count > 0)
        & jnp.isfinite(sy_prev)
        & jnp.isfinite(yy_prev)
        & (sy_prev > zero)
        & (yy_prev > zero)
    )
    gamma_k = jnp.where(yy_ok, sy_prev / jnp.where(yy_ok, yy_prev, one), one)

    def backward_step(
        offset: jax.Array,
        state: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        """Run backward pass of two-loop recursion from newest to oldest curvature pair."""
        q_vec, alphas = state
        idx = (head - jnp.int32(1) - offset) % memory_size
        a_i = rho_mem[idx] * jnp.dot(s_mem[idx], q_vec, precision=_HIGHEST)
        return q_vec - a_i * y_mem[idx], alphas.at[idx].set(a_i)

    q_final, alphas_final = jax.lax.fori_loop(
        0,
        memory_size,
        backward_step,
        (grad, jnp.zeros((memory_size,), dtype=dtype)),
    )

    def forward_step(offset: jax.Array, r_vec: jax.Array) -> jax.Array:
        """Run forward pass of two-loop recursion from oldest to newest curvature pair."""
        idx = (head + offset) % memory_size
        b_i = rho_mem[idx] * jnp.dot(y_mem[idx], r_vec, precision=_HIGHEST)
        return r_vec + s_mem[idx] * (alphas_final[idx] - b_i)

    r_final = jax.lax.fori_loop(0, memory_size, forward_step, gamma_k * q_final)
    return -r_final


def _update_lbfgs_history(
    carry: _LBFGSCarry,
    s_vec: jax.Array,
    y_vec: jax.Array,
    *,
    can_update: jax.Array,
    reset_memory: jax.Array,
    memory_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Append curvature pair ``(s_vec, y_vec)`` to ring buffer with curvature guard or reset."""
    dtype = s_vec.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    ys = jnp.dot(y_vec, s_vec, precision=_HIGHEST)
    yy = jnp.dot(y_vec, y_vec, precision=_HIGHEST)
    ss = jnp.dot(s_vec, s_vec, precision=_HIGHEST)
    curv_floor = float(jnp.finfo(dtype).eps) * safe_sqrt(jnp.maximum(ss * yy, zero))
    curv_ok = (
        can_update
        & jnp.isfinite(ys)
        & jnp.isfinite(yy)
        & jnp.isfinite(ss)
        & (ys > curv_floor)
        & (yy > zero)
    )
    safe_ys = jnp.where(curv_ok, ys, one)
    rho = jnp.where(curv_ok, one / safe_ys, zero)

    slot = carry.mem_count % memory_size
    upd_s = jnp.where(curv_ok, carry.s_mem.at[slot].set(s_vec), carry.s_mem)
    upd_y = jnp.where(curv_ok, carry.y_mem.at[slot].set(y_vec), carry.y_mem)
    upd_rho = jnp.where(curv_ok, carry.rho_mem.at[slot].set(rho), carry.rho_mem)
    upd_count = jnp.where(curv_ok, carry.mem_count + jnp.int32(1), carry.mem_count)

    next_s = jnp.where(reset_memory, jnp.zeros_like(carry.s_mem), upd_s)
    next_y = jnp.where(reset_memory, jnp.zeros_like(carry.y_mem), upd_y)
    next_rho = jnp.where(reset_memory, jnp.zeros_like(carry.rho_mem), upd_rho)
    next_count = jnp.where(reset_memory, jnp.int32(0), upd_count)
    return next_s, next_y, next_rho, next_count


def _lbfgs_final_status(final: _LBFGSCarry) -> jax.Array:
    """Map final L-BFGS carry flags to an ``int32`` :class:`Status` code."""
    return termination_status(
        has_nonfinite=final.has_nonfinite,
        converged=final.converged,
        stalled=final.stalled,
    )


def _run_lbfgs_loop(
    loss_vec_fn: Callable[[jax.Array], jax.Array],
    theta0: jax.Array,
    solver: LBFGSSolver,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute matrix-free limited-memory BFGS with Strong Wolfe zoom line search."""
    dtype = theta0.dtype
    dim = theta0.shape[0]
    zero = jnp.zeros((), dtype=dtype)
    val_and_grad = jax.value_and_grad(loss_vec_fn)
    init_gtol = jnp.asarray(
        solver.gtol if solver.gtol is not None else solver.atol,
        dtype=dtype,
    )

    def cond_fn(carry: _LBFGSCarry) -> jax.Array:
        """Check whether the outer L-BFGS loop should continue."""
        return (
            (carry.step_count < solver.max_iterations)
            & (~carry.converged)
            & (~carry.stalled)
            & (~carry.has_nonfinite)
        )

    def body_fn(carry: _LBFGSCarry) -> _LBFGSCarry:
        """Execute one L-BFGS two-loop direction, Strong Wolfe zoom, and history update."""
        # Evaluate step-0 value/gradient inside the compiled loop so carry.value and
        # run_zoom_linesearch share identical compilation/FMA semantics (matching BFGSSolver).
        # Keying on ``~carry.initialized`` prevents completed step-0 vmap lanes from keeping
        # ``unvmap_any`` permanently True on subsequent iterations.
        is_step0 = ~carry.initialized
        cur_val, cur_grad = jax.lax.cond(
            unvmap_any(is_step0),
            lambda _: val_and_grad(carry.theta),
            lambda _: (carry.value, carry.grad),
            None,
        )
        init_nonfinite = is_step0 & (~jnp.isfinite(cur_val) | ~jnp.all(jnp.isfinite(cur_grad)))
        safe_val = jnp.where(init_nonfinite, zero, cur_val)
        safe_grad = jnp.where(init_nonfinite, jnp.zeros_like(cur_grad), cur_grad)
        cur_grad_inf = jnp.max(jnp.abs(safe_grad)) if dim > 0 else zero
        if solver.gtol is not None:
            step0_thresh = stationarity_threshold(
                atol=solver.gtol, initial_residual=cur_grad_inf, rtol=None
            )
        else:
            step0_thresh = stationarity_threshold(
                atol=solver.atol, initial_residual=cur_grad_inf, rtol=solver.rtol
            )
        step_gtol = jnp.where(is_step0, step0_thresh, carry.gtol_eff)
        init_converged = is_step0 & (~init_nonfinite) & (cur_grad_inf <= step_gtol)

        skip_ls = init_nonfinite | init_converged
        active_grad = jnp.where(skip_ls, jnp.zeros_like(safe_grad), safe_grad)
        grad_zero = jnp.all(active_grad == zero)
        raw_dir = _two_loop_direction(
            active_grad,
            carry.s_mem,
            carry.y_mem,
            carry.rho_mem,
            carry.mem_count,
            solver.memory_size,
        )
        not_descent = (~grad_zero) & (jnp.dot(raw_dir, active_grad, precision=_HIGHEST) >= zero)
        search_dir = jnp.where(not_descent, -active_grad, raw_dir)

        alpha, eval_val, eval_grad, dec_err = run_zoom_linesearch(
            val_and_grad,
            carry.theta,
            search_dir,
            safe_val,
            active_grad,
            max_linesearch_steps=solver.max_linesearch_steps,
            adjoint=solver.adjoint,
            eps_f=solver.eps_f,
        )
        ls_accepted = grad_zero | ((dec_err <= zero) & (alpha > zero))

        cand_theta = jnp.where(ls_accepted, carry.theta + alpha * search_dir, carry.theta)
        cand_val = jnp.where(ls_accepted, eval_val, safe_val)
        cand_grad = jnp.where(ls_accepted, eval_grad, safe_grad)
        step_nonfinite = init_nonfinite | (
            (~skip_ls) & (~jnp.isfinite(eval_val) | ~jnp.all(jnp.isfinite(eval_grad)))
        )

        eff_step = cand_theta - carry.theta
        cand_grad_inf = jnp.max(jnp.abs(cand_grad)) if dim > 0 else zero
        converged_step = cand_grad_inf <= step_gtol
        terminate = init_converged | ((~step_nonfinite) & ls_accepted & converged_step)

        ls_rejected = (~skip_ls) & (~step_nonfinite) & (~ls_accepted)
        ls_stalled = ls_rejected & (~carry.reset_available)
        active_prog = (~skip_ls) & (~step_nonfinite) & (~terminate)
        no_prog_next = update_no_progress_count(
            carry.theta, cand_theta, carry.no_progress_count, active=active_prog
        )
        no_prog_stalled = active_prog & is_no_progress_stalled(no_prog_next, solver.max_no_progress)
        next_s, next_y, next_rho, next_count = _update_lbfgs_history(
            carry,
            eff_step,
            cand_grad - safe_grad,
            can_update=(~skip_ls) & ls_accepted & (~step_nonfinite),
            reset_memory=ls_rejected | not_descent,
            memory_size=solver.memory_size,
        )
        return _LBFGSCarry(
            theta=jnp.where(step_nonfinite | init_converged, carry.theta, cand_theta),
            value=jnp.where(init_converged, safe_val, cand_val),
            grad=jnp.where(init_converged, safe_grad, cand_grad),
            s_mem=next_s,
            y_mem=next_y,
            rho_mem=next_rho,
            mem_count=next_count,
            step_count=carry.step_count + jnp.where(skip_ls, jnp.int32(0), jnp.int32(1)),
            no_progress_count=no_prog_next,
            initialized=jnp.asarray(True, dtype=jnp.bool_),
            gtol_eff=step_gtol,
            converged=terminate,
            stalled=ls_stalled | no_prog_stalled,
            reset_available=jnp.where(ls_rejected, jnp.asarray(False), jnp.asarray(True)),
            has_nonfinite=carry.has_nonfinite | step_nonfinite,
        )

    init_carry = _LBFGSCarry(
        theta=theta0,
        value=zero,
        grad=jnp.zeros_like(theta0),
        s_mem=jnp.zeros((solver.memory_size, dim), dtype=dtype),
        y_mem=jnp.zeros((solver.memory_size, dim), dtype=dtype),
        rho_mem=jnp.zeros((solver.memory_size,), dtype=dtype),
        mem_count=jnp.int32(0),
        step_count=jnp.int32(0),
        no_progress_count=jnp.int32(0),
        initialized=jnp.asarray(False, dtype=jnp.bool_),
        gtol_eff=init_gtol,
        converged=jnp.asarray(dim == 0, dtype=jnp.bool_),
        stalled=jnp.asarray(False, dtype=jnp.bool_),
        reset_available=jnp.asarray(True, dtype=jnp.bool_),
        has_nonfinite=jnp.asarray(False, dtype=jnp.bool_),
    )
    final = solver.adjoint.while_loop(cond_fn, body_fn, init_carry, max_steps=solver.max_iterations)
    return final.theta, _lbfgs_final_status(final), final.step_count


class LBFGSSolver(Method[OptimizationProblem]):
    """Pure-JAX matrix-free limited-memory BFGS minimizer with Strong Wolfe zoom line search.

    Maintains ``memory_size`` curvature pairs in ``O(m N)`` memory via Nocedal & Wright
    (2006, Algorithm 7.4) two-loop recursion. Stopping uses the shared gradient
    infinity-norm stationarity rule (matching ``jaxopt``'s L-BFGS criterion and
    ``RegularizedOptimization.jl`` ``R2_alg.jl:391-393``) with uniform default
    ``rtol=None`` and consecutive no-progress stagnation detection. Tolerances
    (``atol``, ``rtol``, ``gtol``, ``eps_f``) are traced pytree leaves so varying them
    compiles once. Under ``adjoint=ImplicitAdjoint(...)`` (defaulting to matrix-free
    :func:`~opifex.core.solver.lsmr_tangent_solve`), differentiates through ``theta*``
    implicitly via :func:`~opifex.core.solver.solve_custom_root_with_aux` and guards
    unconverged tangents to ``NaN``. Under :class:`RecursiveCheckpointAdjoint` or
    :class:`DirectAdjoint`, differentiates through the executed finite iterations.

    Attributes:
        memory_size: Number of curvature pairs ``(s_k, y_k)`` retained in the ring buffer.
        max_iterations: Maximum number of L-BFGS outer iterations.
        rtol: Optional traced relative stationarity tolerance scaling ``||grad(x_0)||_inf``
            (``None`` disables the relative term).
        atol: Traced absolute stationarity tolerance.
        gtol: Optional traced explicit gradient infinity-norm ceiling overriding
            ``(rtol, atol)``.
        eps_f: Optional traced objective noise bound in ``[0, 1)`` for the
            Hamaguchi-Marumo-Takeda (2026) sufficient-decrease cushion (``None`` disables
            noise relaxation).
        max_no_progress: Maximum consecutive bitwise-unchanged iterates before reporting
            :attr:`~substrax.solver.Status.STALLED` (default ``10``).
        max_linesearch_steps: Maximum Strong Wolfe zoom line-search steps per outer step.
        adjoint: Differentiation strategy (:class:`ImplicitAdjoint`,
            :class:`RecursiveCheckpointAdjoint`, or :class:`DirectAdjoint`).
    """

    memory_size: int = struct.field(pytree_node=False, default=10)
    max_iterations: int = struct.field(pytree_node=False, default=100)
    rtol: float | jax.Array | None = None
    atol: float | jax.Array = 1e-6
    gtol: float | jax.Array | None = None
    eps_f: float | jax.Array | None = None
    max_no_progress: int = struct.field(pytree_node=False, default=DEFAULT_MAX_NO_PROGRESS)
    max_linesearch_steps: int = struct.field(pytree_node=False, default=20)
    adjoint: LBFGSAdjoint = struct.field(pytree_node=False, default_factory=_default_lbfgs_adjoint)

    def _validate(self) -> None:
        """Validate static and concrete L-BFGS hyperparameters before tracing.

        Raises:
            ValueError: When memory size, iteration budgets, or tolerances are invalid.
            TypeError: When ``adjoint`` is not ``ImplicitAdjoint``,
                ``RecursiveCheckpointAdjoint``, or ``DirectAdjoint``.
        """
        if isinstance(self.memory_size, bool) or self.memory_size < 1:
            raise ValueError("memory_size must be at least 1.")
        if (
            isinstance(self.max_iterations, bool)
            or self.max_iterations < 1
            or isinstance(self.max_linesearch_steps, bool)
            or self.max_linesearch_steps < 1
        ):
            raise ValueError("max_iterations and max_linesearch_steps must be at least 1.")
        validate_traced_tolerance("atol", self.atol, allow_zero=True)
        if self.rtol is not None:
            validate_traced_tolerance("rtol", self.rtol, allow_zero=False)
        if self.gtol is not None:
            validate_traced_tolerance("gtol", self.gtol, allow_zero=False)
        if self.eps_f is not None:
            validate_traced_tolerance("eps_f", self.eps_f, allow_zero=True, upper_bound=1.0)
        validate_max_no_progress(self.max_no_progress)
        if not isinstance(
            self.adjoint, (ImplicitAdjoint, RecursiveCheckpointAdjoint, DirectAdjoint)
        ):
            raise TypeError(
                "adjoint must be ImplicitAdjoint, RecursiveCheckpointAdjoint, or DirectAdjoint, "
                f"got {type(self.adjoint).__name__}."
            )

    def solve(self, problem: OptimizationProblem) -> Solution:
        """Minimize ``problem`` in ``O(m N)`` memory and return a traced :class:`Solution`.

        Args:
            problem: Unconstrained minimization problem instance.

        Returns:
            :class:`Solution` with ``fields={"params": ...}``, ``metrics={"loss": ...,
            "grad_inf_norm": ...}``, ``status``, and ``stats={"num_iterations": ...}``.
        """
        self._validate()
        dtype = infer_inexact_dtype(problem.initial_params, problem.args)
        init_typed = cast_inexact_pytree(problem.initial_params, dtype)
        theta0, unravel = ravel_pytree(init_typed)

        def loss_vec_fn(theta_vec: jax.Array) -> jax.Array:
            """Evaluate the scalar objective on a flattened parameter vector."""
            return _call_objective(problem.objective_fn, unravel(theta_vec), problem.args).astype(
                dtype
            )

        def run(init_vec: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Run the matrix-free L-BFGS loop from ``init_vec``."""
            return _run_lbfgs_loop(loss_vec_fn, init_vec, self)

        if isinstance(self.adjoint, ImplicitAdjoint):
            theta_star, status, steps = solve_custom_root_with_aux(
                jax.grad(loss_vec_fn), theta0, run, self.adjoint.linear_solver
            )
        else:
            theta_star, status, steps = run(theta0)

        final_loss, final_grad = jax.value_and_grad(loss_vec_fn)(theta_star)
        grad_inf = (
            jnp.max(jnp.abs(final_grad)) if final_grad.size > 0 else jnp.asarray(0.0, dtype=dtype)
        )
        return Solution(
            fields={"params": unravel(theta_star)},
            metrics={"loss": final_loss, "grad_inf_norm": grad_inf},
            status=status,
            stats={"num_iterations": steps},
        )

    def minimise(
        self,
        objective_fn: Callable[..., jax.Array],
        initial_params: Any,
        *,
        args: Any = None,
    ) -> Solution:
        """Convenience functional entry point solving ``OptimizationProblem``.

        Args:
            objective_fn: Scalar objective ``(params, args) -> loss`` or ``(params,) -> loss``.
            initial_params: Initial parameter pytree.
            args: Optional problem arguments pytree.

        Returns:
            Traced :class:`Solution`.
        """
        return solve(
            OptimizationProblem(
                objective_fn=objective_fn,
                initial_params=initial_params,
                args=args,
            ),
            self,
        )


def create_lbfgs_solver(
    config: LBFGSConfig | None = None,
    *,
    adjoint: LBFGSAdjoint | None = None,
) -> LBFGSSolver:
    """Create a pure-JAX matrix-free :class:`LBFGSSolver` minimizer.

    Args:
        config: L-BFGS configuration. Uses defaults if ``None``.
        adjoint: How the solver is differentiated; ``None`` uses
            :class:`~opifex.core.solver.ImplicitAdjoint` with matrix-free
            :func:`~opifex.core.solver.lsmr_tangent_solve`.

    Returns:
        Configured pure-JAX :class:`LBFGSSolver`.
    """
    cfg = LBFGSConfig() if config is None else config
    return LBFGSSolver(
        memory_size=cfg.memory_size,
        max_iterations=cfg.max_iterations,
        rtol=None,
        atol=cfg.tolerance,
        max_linesearch_steps=cfg.max_linesearch_steps,
        adjoint=_default_lbfgs_adjoint() if adjoint is None else adjoint,
    )


__all__ = [
    "LBFGSAdjoint",
    "LBFGSSolver",
    "create_lbfgs_solver",
]
