"""Pure-JAX second-order optimization wrappers and full-memory BFGS solver.

Provides unified factory functions and :mod:`opifex.core.solver` methods for:
* :func:`create_lbfgs_optimizer` — :func:`optax.lbfgs` with zoom or backtracking line search.
* :func:`create_gauss_newton_solver` — pure-JAX Gauss-Newton via
  :class:`~opifex.solvers.nonlinear_least_squares.LevenbergMarquardt` with minimal damping
  and identity scaling.
* :func:`create_levenberg_marquardt_solver` — pure-JAX damped Levenberg-Marquardt via
  :class:`~opifex.solvers.nonlinear_least_squares.LevenbergMarquardt`.
* :class:`BFGSSolver` / :func:`create_bfgs_solver` — pure-JAX Nocedal & Wright (2006,
  Algorithm 6.1) full-memory BFGS minimizer with Strong Wolfe zoom line search
  (Algorithms 3.5-3.6), differentiated as its ``adjoint`` chooses, as in optimistix:
  implicitly (:class:`~opifex.core.solver.ImplicitAdjoint`, via
  :func:`~opifex.core.solver.solve_custom_root_with_aux`) or through the executed iterations
  in reverse mode (:class:`~opifex.core.solver.RecursiveCheckpointAdjoint`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.control_flow.unvmap import unvmap_any

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    cast_inexact_pytree,
    infer_inexact_dtype,
    solve_custom_root_with_aux,
)
from opifex.core.solver.problem import Method, Problem, solve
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
from opifex.optimization.second_order.config import (
    GaussNewtonConfig,
    LBFGSConfig,
    LinesearchType,
)
from opifex.solvers.nonlinear_least_squares import LevenbergMarquardt, ScalingKind


class OptimizationProblem(Problem):
    """Smooth unconstrained minimization problem ``min_x objective_fn(x, args)``.

    Attributes:
        objective_fn: Scalar objective ``(params, args) -> loss`` or ``(params,) -> loss``.
        initial_params: Initial parameter pytree ``x_0``.
        args: Optional problem arguments pytree forwarded to ``objective_fn``.
    """

    objective_fn: Callable[..., jax.Array] = struct.field(pytree_node=False)
    initial_params: Any
    args: Any = None


class _BFGSCarry(struct.PyTreeNode):
    """Internal loop carry for pure-JAX full-memory BFGS."""

    theta: jax.Array
    value: jax.Array
    grad: jax.Array
    inv_hess: jax.Array
    step_count: jax.Array
    no_progress_count: jax.Array
    initialized: jax.Array
    gtol_eff: jax.Array
    converged: jax.Array
    stalled: jax.Array
    reset_available: jax.Array
    has_nonfinite: jax.Array


def _call_objective(
    objective_fn: Callable[..., jax.Array],
    params: Any,
    args: Any,
) -> jax.Array:
    """Invoke ``objective_fn(params)`` or ``objective_fn(params, args)``."""
    return jnp.asarray(call_unary_or_binary(objective_fn, params, args)).squeeze()


def _bfgs_rank2_update(
    inv_hess: jax.Array,
    s_vec: jax.Array,
    y_vec: jax.Array,
    step_count: jax.Array,
) -> jax.Array:
    """Nocedal & Wright (2006) Algorithm 6.1 inverse-Hessian update with curvature guard.

    Evaluates (6.17), ``(I - rho s y^T) H (I - rho y s^T) + rho s s^T``, expanded with
    ``u = H y`` into ``H - rho (s u^T + u s^T) + (rho^2 y^T u + rho) s s^T``. That equals (6.17)
    for the symmetric ``H`` BFGS keeps and costs O(n^2), with no matrix-matrix product, as
    N&W (p. 140) state for the method and optimistix evaluates it
    (``optimistix/_solver/quasi_newton.py``, v0.1.0).
    """
    dtype = inv_hess.dtype
    dim = inv_hess.shape[0]
    eye = jnp.eye(dim, dtype=dtype)
    ys = jnp.dot(y_vec, s_vec)
    yy = jnp.dot(y_vec, y_vec)
    curv_floor = float(jnp.finfo(dtype).eps) * jnp.linalg.norm(s_vec) * jnp.linalg.norm(y_vec)
    valid = jnp.isfinite(ys) & jnp.isfinite(yy) & (ys > curv_floor) & (yy > 0.0)

    safe_yy = jnp.where(yy > 0.0, yy, jnp.asarray(1.0, dtype=dtype))
    init_scaled = (ys / safe_yy) * eye
    base_h = jnp.where((step_count == 0) & valid, init_scaled, inv_hess)

    rho = 1.0 / jnp.where(valid, ys, jnp.asarray(1.0, dtype=dtype))
    h_y = base_h @ y_vec
    s_coef = rho * rho * jnp.dot(y_vec, h_y) + rho
    cand_h = (
        base_h
        - rho * (jnp.outer(s_vec, h_y) + jnp.outer(h_y, s_vec))
        + s_coef * jnp.outer(s_vec, s_vec)
    )
    # Symmetric in exact arithmetic; averaging removes the asymmetry a fused multiply-add can leave.
    sym_h = 0.5 * (cand_h + cand_h.T)
    return jnp.where(valid, sym_h, inv_hess)


def _bfgs_step0_threshold(solver: BFGSSolver, cur_grad_inf: jax.Array) -> jax.Array:
    """Resolve the step-0 gradient-norm stationarity threshold for ``solver``."""
    if solver.gtol is not None:
        return stationarity_threshold(atol=solver.gtol, initial_residual=cur_grad_inf, rtol=None)
    return stationarity_threshold(atol=solver.atol, initial_residual=cur_grad_inf, rtol=solver.rtol)


def _bfgs_final_status(final: _BFGSCarry) -> jax.Array:
    """Map final BFGS carry flags to an ``int32`` :class:`Status` code."""
    return termination_status(
        has_nonfinite=final.has_nonfinite,
        converged=final.converged,
        stalled=final.stalled,
    )


def _run_bfgs_loop(
    loss_vec_fn: Callable[[jax.Array], jax.Array],
    theta0: jax.Array,
    solver: BFGSSolver,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute full-memory BFGS with Strong Wolfe zoom line search."""
    dtype = theta0.dtype
    dim = theta0.shape[0]
    zero = jnp.zeros((), dtype=dtype)
    eye = jnp.eye(dim, dtype=dtype)
    val_and_grad = jax.value_and_grad(loss_vec_fn)
    init_gtol = jnp.asarray(
        solver.gtol if solver.gtol is not None else solver.atol,
        dtype=dtype,
    )

    def cond_fn(carry: _BFGSCarry) -> jax.Array:
        """Check whether the outer BFGS loop should continue."""
        return (
            (carry.step_count < solver.max_iterations)
            & (~carry.converged)
            & (~carry.stalled)
            & (~carry.has_nonfinite)
        )

    def body_fn(carry: _BFGSCarry) -> _BFGSCarry:
        """Execute one BFGS search-direction, Strong Wolfe zoom, and rank-2 update step."""
        # Evaluate the initial value and gradient inside the compiled loop on step 0 so
        # carry.value and run_zoom_linesearch share identical compilation/FMA semantics.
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
        step_gtol = jnp.where(is_step0, _bfgs_step0_threshold(solver, cur_grad_inf), carry.gtol_eff)
        init_converged = is_step0 & (~init_nonfinite) & (cur_grad_inf <= step_gtol)

        skip_ls = init_nonfinite | init_converged
        active_grad = jnp.where(skip_ls, jnp.zeros_like(safe_grad), safe_grad)
        grad_zero = jnp.all(active_grad == zero)
        raw_dir = -(carry.inv_hess @ active_grad)
        not_descent = (~grad_zero) & (jnp.dot(raw_dir, active_grad) >= zero)
        search_dir = jnp.where(not_descent, -active_grad, raw_dir)
        active_h = jnp.where(not_descent, eye, carry.inv_hess)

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

        cand_grad_inf = jnp.max(jnp.abs(cand_grad)) if dim > 0 else zero
        terminate = init_converged | (
            (~step_nonfinite) & ls_accepted & (cand_grad_inf <= step_gtol)
        )

        ls_rejected = (~skip_ls) & (~step_nonfinite) & (~ls_accepted)
        active_prog = (~skip_ls) & (~step_nonfinite) & (~terminate)
        no_prog_next = update_no_progress_count(
            carry.theta, cand_theta, carry.no_progress_count, active=active_prog
        )
        stalled_step = (ls_rejected & (~carry.reset_available)) | (
            active_prog & is_no_progress_stalled(no_prog_next, solver.max_no_progress)
        )

        ranked_h = _bfgs_rank2_update(
            active_h, cand_theta - carry.theta, cand_grad - safe_grad, carry.step_count
        )
        next_h = jnp.where(ls_rejected, eye, ranked_h)
        next_reset = jnp.where(ls_rejected, jnp.asarray(False), jnp.asarray(True))
        return _BFGSCarry(
            theta=jnp.where(step_nonfinite | init_converged, carry.theta, cand_theta),
            value=jnp.where(init_converged, safe_val, cand_val),
            grad=jnp.where(init_converged, safe_grad, cand_grad),
            inv_hess=jnp.where(skip_ls, carry.inv_hess, next_h),
            step_count=carry.step_count + jnp.where(skip_ls, jnp.int32(0), jnp.int32(1)),
            no_progress_count=no_prog_next,
            initialized=jnp.asarray(True, dtype=jnp.bool_),
            gtol_eff=step_gtol,
            converged=terminate,
            stalled=stalled_step,
            reset_available=jnp.where(skip_ls, carry.reset_available, next_reset),
            has_nonfinite=carry.has_nonfinite | step_nonfinite,
        )

    init_carry = _BFGSCarry(
        theta=theta0,
        value=zero,
        grad=jnp.zeros_like(theta0),
        inv_hess=eye,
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
    return final.theta, _bfgs_final_status(final), final.step_count


class BFGSSolver(Method[OptimizationProblem]):
    """Pure-JAX full-memory BFGS minimizer with Strong Wolfe zoom line search.

    Uses the shared gradient infinity-norm stationarity rule
    (:func:`~opifex.core.solver.termination.stationarity_threshold`, matching ``jaxopt``'s
    L-BFGS gradient-norm criterion and ``RegularizedOptimization.jl`` ``R2_alg.jl:391-393``)
    and consecutive no-progress stagnation detection
    (:func:`~opifex.core.solver.termination.update_no_progress_count`). Tolerances
    (``atol``, ``rtol``, ``gtol``, ``eps_f``) are traced pytree leaves so varying them
    compiles once.

    Under ``adjoint=ImplicitAdjoint()`` (default), differentiates through ``theta*`` via
    :func:`~opifex.core.solver.solve_custom_root_with_aux` on ``grad f(theta*) = 0``
    (Blondel et al. 2022, Theorem 1) while running an early-exiting
    :func:`jax.lax.while_loop`; this is the only mode guaranteed to compute the
    optimal-solution sensitivity ``d theta* / d args``, in forward and reverse mode. Under
    ``adjoint=RecursiveCheckpointAdjoint()``, the outer quasi-Newton loop and the inner Strong
    Wolfe zoom line search run as checkpointed loops and the executed finite sequence of
    iterations is differentiated in reverse mode (iterative differentiation; Christianson
    1994; Grazzi et al. 2020).

    Attributes:
        max_iterations: Maximum number of BFGS outer iterations.
        rtol: Optional traced relative stationarity tolerance scaling ``||grad(x_0)||_inf``
            (``None`` disables the relative term).
        atol: Traced absolute stationarity tolerance.
        gtol: Optional traced explicit gradient infinity-norm ceiling overriding
            ``(rtol, atol)``.
        eps_f: Optional traced objective noise bound in ``[0, 1)`` for the
            Hamaguchi-Marumo-Takeda (2026) Armijo cushion (``None`` disables noise
            relaxation).
        max_no_progress: Maximum consecutive bitwise-unchanged iterates before reporting
            :attr:`~substrax.solver.Status.STALLED` (default ``10``).
        max_linesearch_steps: Maximum Strong Wolfe zoom line-search steps per outer step.
        adjoint: How the minimiser is differentiated:
            :class:`~opifex.core.solver.ImplicitAdjoint` (default; its ``linear_solver``,
            :func:`~opifex.core.solver.dense_tangent_solve` by default, solves the tangent
            system) or :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` (the executed
            iterations, reverse mode).
    """

    max_iterations: int = struct.field(pytree_node=False, default=100)
    rtol: float | jax.Array | None = None
    atol: float | jax.Array = 1e-6
    gtol: float | jax.Array | None = None
    eps_f: float | jax.Array | None = None
    max_no_progress: int = struct.field(pytree_node=False, default=DEFAULT_MAX_NO_PROGRESS)
    max_linesearch_steps: int = struct.field(pytree_node=False, default=20)
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint = struct.field(
        pytree_node=False, default_factory=ImplicitAdjoint
    )

    def _validate(self) -> None:
        """Validate static and concrete BFGS hyperparameters before tracing.

        Raises:
            ValueError: When iteration budgets or tolerances are invalid.
            TypeError: When ``adjoint`` is not ``ImplicitAdjoint`` or
                ``RecursiveCheckpointAdjoint``.
        """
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
        if not isinstance(self.adjoint, (ImplicitAdjoint, RecursiveCheckpointAdjoint)):
            raise TypeError(
                "adjoint must be ImplicitAdjoint or RecursiveCheckpointAdjoint, "
                f"got {type(self.adjoint).__name__}."
            )

    def solve(self, problem: OptimizationProblem) -> Solution:
        """Minimize ``problem`` and return a traced :class:`Solution`.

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
            """Run the BFGS loop from ``init_vec`` as the adjoint chooses."""
            return _run_bfgs_loop(loss_vec_fn, init_vec, self)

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
        """Convenience functional entry point solving ``OptimizationProblem``."""
        return solve(
            OptimizationProblem(
                objective_fn=objective_fn,
                initial_params=initial_params,
                args=args,
            ),
            self,
        )


def create_lbfgs_optimizer(
    config: LBFGSConfig | None = None,
) -> optax.GradientTransformation:
    """Create L-BFGS optimizer using :func:`optax.lbfgs`.

    Args:
        config: L-BFGS configuration. Uses defaults if ``None``.

    Returns:
        Optax L-BFGS gradient transformation.
    """
    if config is None:
        config = LBFGSConfig()

    if config.linesearch == LinesearchType.ZOOM:
        linesearch = optax.scale_by_zoom_linesearch(
            max_linesearch_steps=config.max_linesearch_steps,
        )
    else:
        linesearch = optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=config.max_linesearch_steps,
        )

    return optax.lbfgs(
        memory_size=config.memory_size,
        scale_init_precond=config.scale_init_precond,
        linesearch=linesearch,
    )


def _build_nls_solver(
    config: GaussNewtonConfig | None,
    *,
    initial_damping_fn: Callable[[GaussNewtonConfig], float],
    scaling: ScalingKind,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | None,
) -> LevenbergMarquardt:
    """Construct a configured :class:`LevenbergMarquardt` instance from ``config``."""
    cfg = GaussNewtonConfig() if config is None else config
    return LevenbergMarquardt(
        max_iterations=cfg.max_iterations,
        gtol=cfg.atol,
        xtol=cfg.rtol,
        ftol=cfg.rtol,
        initial_damping=max(initial_damping_fn(cfg), 1e-12),
        damping_up=max(cfg.damping_increase_factor, 1.0 + 1e-6),
        damping_down=min(max(cfg.damping_decrease_factor, 1e-6), 1.0 - 1e-6),
        linear_solver=cfg.linear_solver,
        scaling=scaling,
        jacobian_mode=cfg.jacobian_mode,
        jacobian_batch_size=cfg.jacobian_batch_size,
        adjoint=ImplicitAdjoint() if adjoint is None else adjoint,
    )


def create_gauss_newton_solver(
    config: GaussNewtonConfig | None = None,
    *,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | None = None,
) -> LevenbergMarquardt:
    """Create a pure-JAX Gauss-Newton nonlinear least-squares solver.

    Configures :class:`~opifex.solvers.nonlinear_least_squares.LevenbergMarquardt`
    with minimal initial damping (``max(config.min_damping, 1e-12)``) and identity
    scaling for Gauss-Newton steps under :mod:`opifex.core.solver`.

    Args:
        config: Gauss-Newton configuration. Uses defaults if ``None``.
        adjoint: How the solver is differentiated; ``None`` means
            :class:`~opifex.core.solver.ImplicitAdjoint` with
            :func:`~opifex.core.solver.dense_tangent_solve`. Pass
            :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` to differentiate the
            executed iterations in reverse mode.

    Returns:
        Configured pure-JAX :class:`LevenbergMarquardt` solver.
    """
    return _build_nls_solver(
        config,
        initial_damping_fn=lambda cfg: cfg.min_damping,
        scaling="identity",
        adjoint=adjoint,
    )


def create_levenberg_marquardt_solver(
    config: GaussNewtonConfig | None = None,
    *,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | None = None,
) -> LevenbergMarquardt:
    """Create a pure-JAX damped Levenberg-Marquardt nonlinear least-squares solver.

    Args:
        config: Gauss-Newton/LM configuration. Uses defaults if ``None``.
        adjoint: How the solver is differentiated; ``None`` means
            :class:`~opifex.core.solver.ImplicitAdjoint` with
            :func:`~opifex.core.solver.dense_tangent_solve`. Pass
            :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` to differentiate the
            executed iterations in reverse mode.

    Returns:
        Configured pure-JAX :class:`LevenbergMarquardt` solver.
    """
    return _build_nls_solver(
        config,
        initial_damping_fn=lambda cfg: cfg.damping_factor,
        scaling="marquardt",
        adjoint=adjoint,
    )


def create_bfgs_solver(
    config: GaussNewtonConfig | None = None,
    *,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | None = None,
) -> BFGSSolver:
    """Create a pure-JAX full-memory :class:`BFGSSolver` minimizer.

    Args:
        config: Configuration with iteration and tolerance settings. Uses defaults if ``None``.
        adjoint: How the solver is differentiated; ``None`` means
            :class:`~opifex.core.solver.ImplicitAdjoint` with
            :func:`~opifex.core.solver.dense_tangent_solve`. Pass
            :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` to differentiate the
            executed iterations in reverse mode.

    Returns:
        Configured pure-JAX :class:`BFGSSolver`.
    """
    cfg = GaussNewtonConfig() if config is None else config
    return BFGSSolver(
        max_iterations=cfg.max_iterations,
        rtol=cfg.rtol,
        atol=cfg.atol,
        adjoint=ImplicitAdjoint() if adjoint is None else adjoint,
    )


__all__ = [
    "BFGSSolver",
    "OptimizationProblem",
    "create_bfgs_solver",
    "create_gauss_newton_solver",
    "create_lbfgs_optimizer",
    "create_levenberg_marquardt_solver",
]
