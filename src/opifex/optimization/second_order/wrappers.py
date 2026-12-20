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

from collections.abc import Callable  # noqa: TC003
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.control_flow.unvmap import unvmap_any
from substrax.solver import Status

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    cast_inexact_pytree,
    infer_inexact_dtype,
    solve_custom_root_with_aux,
)
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution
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


def _cauchy_termination(
    rtol: float,
    atol: float,
    y: jax.Array,
    y_diff: jax.Array,
    f_val: jax.Array,
    f_diff: jax.Array,
) -> jax.Array:
    """Scale-aware supremum-norm iterate and objective Cauchy stopping criterion."""
    y_scale = atol + rtol * jnp.abs(y)
    f_scale = atol + rtol * jnp.abs(f_val)
    y_converged = jnp.max(jnp.abs(y_diff) / y_scale) < 1.0 if y.size > 0 else jnp.asarray(True)
    f_converged = (jnp.abs(f_diff) / f_scale) < 1.0
    return y_converged & f_converged


def _run_bfgs_loop(
    loss_vec_fn: Callable[[jax.Array], jax.Array],
    theta0: jax.Array,
    *,
    max_iterations: int,
    rtol: float,
    atol: float,
    max_linesearch_steps: int,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute full-memory BFGS with Strong Wolfe zoom line search."""
    dtype = theta0.dtype
    dim = theta0.shape[0]
    eye = jnp.eye(dim, dtype=dtype)
    val_and_grad = jax.value_and_grad(loss_vec_fn)
    conv0 = dim == 0

    def cond_fn(carry: _BFGSCarry) -> jax.Array:
        """Check whether the outer BFGS loop should continue."""
        return (
            (carry.step_count < max_iterations)
            & (~carry.converged)
            & (~carry.stalled)
            & (~carry.has_nonfinite)
        )

    def body_fn(carry: _BFGSCarry) -> _BFGSCarry:
        """Execute one BFGS search-direction, Strong Wolfe zoom, and rank-2 update step."""
        # Evaluate the initial value and gradient inside the compiled loop on step 0 so
        # carry.value and run_zoom_linesearch share identical compilation/FMA semantics
        # (matching optimistix AbstractQuasiNewton and preventing eager-vs-compiled ULP
        # mismatches at stationary starting points).
        cur_val, cur_grad = jax.lax.cond(
            unvmap_any(carry.step_count == 0),
            lambda _: val_and_grad(carry.theta),
            lambda _: (carry.value, carry.grad),
            None,
        )
        init_nonfinite = (carry.step_count == 0) & (
            ~jnp.isfinite(cur_val) | ~jnp.all(jnp.isfinite(cur_grad))
        )
        safe_val = jnp.where(init_nonfinite, jnp.zeros((), dtype=dtype), cur_val)
        safe_grad = jnp.where(init_nonfinite, jnp.zeros_like(cur_grad), cur_grad)

        grad_zero = jnp.all(safe_grad == 0.0)
        raw_dir = -(carry.inv_hess @ safe_grad)
        not_descent = (~grad_zero) & (jnp.dot(raw_dir, safe_grad) >= 0.0)
        search_dir = jnp.where(not_descent, -safe_grad, raw_dir)
        active_h = jnp.where(not_descent, eye, carry.inv_hess)

        alpha, eval_val, eval_grad, dec_err = run_zoom_linesearch(
            val_and_grad,
            carry.theta,
            search_dir,
            safe_val,
            safe_grad,
            max_linesearch_steps=max_linesearch_steps,
            adjoint=adjoint,
        )
        ls_accepted = grad_zero | ((dec_err <= 0.0) & (alpha > 0.0))

        cand_theta = jnp.where(ls_accepted, carry.theta + alpha * search_dir, carry.theta)
        cand_val = jnp.where(ls_accepted, eval_val, safe_val)
        cand_grad = jnp.where(ls_accepted, eval_grad, safe_grad)
        step_nonfinite = (
            init_nonfinite | (~jnp.isfinite(eval_val)) | (~jnp.all(jnp.isfinite(eval_grad)))
        )

        eff_step = cand_theta - carry.theta
        eff_f_diff = cand_val - safe_val
        cauchy_ok = _cauchy_termination(rtol, atol, cand_theta, eff_step, cand_val, eff_f_diff)
        # Require at least one inverse-Hessian update (step_count > 0) and an accepted
        # line-search step before declaring Cauchy convergence.
        terminate = (
            (~step_nonfinite)
            & ls_accepted
            & jnp.where(carry.step_count == 0, jnp.asarray(False), cauchy_ok)
        )

        ls_rejected = (~step_nonfinite) & (~ls_accepted)
        ranked_h = _bfgs_rank2_update(active_h, eff_step, cand_grad - safe_grad, carry.step_count)
        next_h = jnp.where(ls_rejected, eye, ranked_h)
        next_reset = jnp.where(ls_rejected, jnp.asarray(False), jnp.asarray(True))
        next_stalled = ls_rejected & (~carry.reset_available)

        next_theta = jnp.where(step_nonfinite, carry.theta, cand_theta)
        next_step_count = carry.step_count + jnp.where(
            init_nonfinite, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
        )
        return _BFGSCarry(
            theta=next_theta,
            value=jnp.where(init_nonfinite, cur_val, cand_val),
            grad=jnp.where(init_nonfinite, cur_grad, cand_grad),
            inv_hess=jnp.where(init_nonfinite, carry.inv_hess, next_h),
            step_count=next_step_count,
            converged=terminate,
            stalled=next_stalled,
            reset_available=jnp.where(init_nonfinite, carry.reset_available, next_reset),
            has_nonfinite=carry.has_nonfinite | step_nonfinite,
        )

    init_carry = _BFGSCarry(
        theta=theta0,
        value=jnp.zeros((), dtype=dtype),
        grad=jnp.zeros_like(theta0),
        inv_hess=eye,
        step_count=jnp.asarray(0, dtype=jnp.int32),
        converged=jnp.asarray(conv0, dtype=jnp.bool_),
        stalled=jnp.asarray(False, dtype=jnp.bool_),
        reset_available=jnp.asarray(True, dtype=jnp.bool_),
        has_nonfinite=jnp.asarray(False, dtype=jnp.bool_),
    )
    final = adjoint.while_loop(cond_fn, body_fn, init_carry, max_steps=max_iterations)

    status = jnp.where(
        final.has_nonfinite,
        jnp.asarray(int(Status.NONFINITE), dtype=jnp.int32),
        jnp.where(
            final.converged,
            jnp.asarray(int(Status.SUCCESS), dtype=jnp.int32),
            jnp.where(
                final.stalled,
                jnp.asarray(int(Status.STALLED), dtype=jnp.int32),
                jnp.asarray(int(Status.MAX_ITERS), dtype=jnp.int32),
            ),
        ),
    )
    return final.theta, status, final.step_count


class BFGSSolver(Method[OptimizationProblem]):
    """Pure-JAX full-memory BFGS minimizer with Strong Wolfe zoom line search.

    Under ``adjoint=ImplicitAdjoint()`` (default), differentiates through ``theta*`` via
    :func:`~opifex.core.solver.solve_custom_root_with_aux` on ``grad f(theta*) = 0``
    (Blondel et al. 2022, Theorem 1) while running an early-exiting
    :func:`jax.lax.while_loop`; this is the only mode guaranteed to compute the
    optimal-solution sensitivity ``d theta* / d args``, in forward and reverse mode. Under
    ``adjoint=RecursiveCheckpointAdjoint()``, the outer quasi-Newton loop and the inner Strong
    Wolfe zoom line search run as checkpointed loops and the executed finite sequence of
    iterations is differentiated in reverse mode (iterative differentiation; Christianson
    1994; Grazzi et al. 2020), without claiming that primal Cauchy stopping implies
    convergence of unrolled derivative iterates to ``d theta* / d args``.

    Attributes:
        max_iterations: Maximum number of BFGS outer iterations.
        rtol: Relative Cauchy iterate/objective convergence tolerance.
        atol: Absolute Cauchy iterate/objective convergence tolerance.
        max_linesearch_steps: Maximum Strong Wolfe zoom line-search steps per outer step.
        adjoint: How the minimiser is differentiated, as in optimistix:
            :class:`~opifex.core.solver.ImplicitAdjoint` (default; its ``linear_solver``,
            :func:`~opifex.core.solver.dense_tangent_solve` by default, solves the tangent
            system) or :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` (the executed
            iterations, reverse mode).
    """

    max_iterations: int = struct.field(pytree_node=False, default=100)
    rtol: float = struct.field(pytree_node=False, default=1e-6)
    atol: float = struct.field(pytree_node=False, default=1e-6)
    max_linesearch_steps: int = struct.field(pytree_node=False, default=20)
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint = struct.field(
        pytree_node=False, default_factory=ImplicitAdjoint
    )

    def _validate(self) -> None:
        """Validate static BFGS hyperparameters before tracing.

        Raises:
            ValueError: When iteration budgets or tolerances are non-positive.
            TypeError: When ``adjoint`` is not ``ImplicitAdjoint`` or
                ``RecursiveCheckpointAdjoint``.
        """
        if self.max_iterations < 1 or self.max_linesearch_steps < 1:
            raise ValueError("max_iterations and max_linesearch_steps must be at least 1.")
        if self.rtol <= 0.0 or self.atol <= 0.0:
            raise ValueError("rtol and atol must be strictly positive.")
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
            return _run_bfgs_loop(
                loss_vec_fn,
                init_vec,
                max_iterations=self.max_iterations,
                rtol=self.rtol,
                atol=self.atol,
                max_linesearch_steps=self.max_linesearch_steps,
                adjoint=self.adjoint,
            )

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
