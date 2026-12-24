"""PyTree-state differentiable Model Predictive Control (MPC) in JAX.

Provides :class:`PyTreeMPCConfig`, :class:`PyTreeMPCResult`,
:func:`rollout_pytree_dynamics`, :func:`project_cbf_action`, and
:func:`solve_pytree_mpc` composing :func:`opifex.core.solver.integrate`,
:class:`opifex.optimization.second_order.BFGSSolver`,
:class:`opifex.solvers.PANOCPlus`,
:class:`opifex.solvers.AugmentedLagrangian` (with matrix-free :class:`PANOCPlus`),
:func:`opifex.solvers.solve_qp`, and :func:`substrax.solver.select_converged_or_fallback`
with implicit differentiation (:class:`opifex.core.solver.ImplicitAdjoint`;
Blondel et al. 2022).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import core as jax_core
from jax.flatten_util import ravel_pytree
from substrax.solver import is_successful, select_converged_or_fallback

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import infer_inexact_dtype, lsmr_tangent_solve
from opifex.core.solver.integrate import integrate, Snapshots
from opifex.core.solver.problem import solve
from opifex.optimization.second_order.lbfgs import LBFGSSolver
from opifex.optimization.second_order.wrappers import BFGSSolver, OptimizationProblem
from opifex.solvers.panoc import AugmentedLagrangian, ConstrainedOptimizationProblem, PANOCPlus
from opifex.solvers.proximal_gradient import CompositeOptimizationProblem, ProximalGradient
from opifex.solvers.qp import PrimalDualQP, QuadraticProgram, solve_qp


def _validate_positive_ints(pairs: tuple[tuple[str, int], ...]) -> None:
    """Validate that every ``(name, value)`` pair is an integer ``>= 1``."""
    for name, int_val in pairs:
        if isinstance(int_val, bool) or int_val < 1:
            raise ValueError(f"{name} must be at least 1, got {int_val}")


def _validate_positive_floats(pairs: tuple[tuple[str, float], ...]) -> None:
    """Validate that every ``(name, value)`` pair is finite and strictly positive."""
    for name, val in pairs:
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"{name} must be finite and strictly positive, got {val}")


@dataclass(frozen=True, slots=True, kw_only=True)
class PyTreeMPCConfig:
    """Configuration for PyTree-state differentiable Model Predictive Control.

    Attributes:
        horizon: Static receding-horizon control length ``H >= 1``.
        max_iterations: Outer iteration budget for BFGS, L-BFGS, PANOC+, or
            ProximalGradient, or inner PANOC+ iteration budget per Augmented
            Lagrangian step.
        rtol: Relative convergence tolerance (used by BFGS, L-BFGS, PANOC+,
            and ProximalGradient).
        atol: Absolute stationarity tolerance (used by BFGS, L-BFGS, PANOC+,
            ProximalGradient, and ALM).
        checkpoint_rollout: Rematerialize each dynamics step in reverse mode.
        use_implicit_adjoint: Differentiate through ``u*`` via ``ImplicitAdjoint``
            (Blondel et al. 2022) when ``True`` or through unrolled iterations via
            ``RecursiveCheckpointAdjoint`` when ``False``.
        constraint_tol: Feasibility and complementarity tolerance for nonlinear
            constraints solved with :class:`~opifex.solvers.AugmentedLagrangian`.
        max_outer_iterations: Maximum outer Augmented Lagrangian iterations.
        initial_penalty: Initial ALM penalty weight ``rho_0 > 0``.
        penalty_factor: ALM penalty growth multiplier ``> 1``.
        max_penalty: Maximum ALM penalty weight cap.
        lbfgs_memory: Matrix-free L-BFGS ring-buffer depth for inner PANOC+ and
            unconstrained ``solver="lbfgs"`` solves.
        eps_f: Optional objective noise bound in ``[0, 1)`` for Hamaguchi-Marumo-Takeda
            (2026) sufficient-decrease relaxation (``None`` disables noise relaxation).
        solver: Unconstrained smooth solver backend: ``"bfgs"`` (dense quasi-Newton)
            or ``"lbfgs"`` (matrix-free limited-memory BFGS with Krylov implicit AD).
    """

    horizon: int
    max_iterations: int = 100
    rtol: float = 1e-6
    atol: float = 1e-6
    checkpoint_rollout: bool = True
    use_implicit_adjoint: bool = True
    constraint_tol: float = 1e-6
    max_outer_iterations: int = 25
    initial_penalty: float = 10.0
    penalty_factor: float = 5.0
    max_penalty: float = 1e8
    lbfgs_memory: int = 10
    eps_f: float | None = None
    solver: Literal["bfgs", "lbfgs"] = "bfgs"

    def __post_init__(self) -> None:
        """Validate PyTree MPC hyperparameters."""
        if self.solver not in ("bfgs", "lbfgs"):
            raise ValueError(f"solver must be 'bfgs' or 'lbfgs', got {self.solver!r}")
        _validate_positive_ints(
            (
                ("horizon", self.horizon),
                ("max_iterations", self.max_iterations),
                ("max_outer_iterations", self.max_outer_iterations),
            )
        )
        if isinstance(self.lbfgs_memory, bool) or self.lbfgs_memory < 0:
            raise ValueError(f"lbfgs_memory must be >= 0, got {self.lbfgs_memory}")
        _validate_positive_floats(
            (
                ("rtol", self.rtol),
                ("atol", self.atol),
                ("constraint_tol", self.constraint_tol),
                ("initial_penalty", self.initial_penalty),
                ("max_penalty", self.max_penalty),
            )
        )
        if self.eps_f is not None and not (math.isfinite(self.eps_f) and 0.0 <= self.eps_f < 1.0):
            raise ValueError(f"eps_f must be finite and in [0, 1), got {self.eps_f}")
        if not (math.isfinite(self.penalty_factor) and self.penalty_factor > 1.0):
            raise ValueError(
                f"penalty_factor must be finite and strictly > 1, got {self.penalty_factor}"
            )


class PyTreeMPCResult(NamedTuple):
    """Result from PyTree-state differentiable MPC solve.

    Attributes:
        control_action: First optimal control PyTree ``u_0*`` (receding horizon),
            after any optional ``cbf_filter``.
        control_sequence: Full optimal control sequence PyTree with leading axis ``horizon``.
        predicted_trajectory: Stacked state trajectory PyTree of leading length ``horizon + 1``
            including the initial state.
        objective_value: Scalar objective value evaluated at ``control_sequence``.
        converged: Boolean JAX scalar indicating solver convergence.
        iterations: Integer JAX scalar reporting executed outer iterations.
        constraint_violation: Optional infinity-norm constraint violation scalar (populated
            when ``inequality_constraint_fn`` or ``equality_constraint_fn`` is supplied).
        dual_variables: Optional dual multiplier PyTree matching the constraint output.
    """

    control_action: Any
    control_sequence: Any
    predicted_trajectory: Any
    objective_value: jax.Array
    converged: jax.Array
    iterations: jax.Array
    constraint_violation: jax.Array | None = None
    dual_variables: Any = None


def _validate_control_horizon(control_sequence: Any, expected_horizon: int | None = None) -> int:
    """Validate every control leaf has ``ndim >= 1`` and matching leading horizon."""
    leaves = jax.tree.leaves(control_sequence)
    if not leaves:
        msg = "control_sequence must contain at least one array leaf"
        raise ValueError(msg)
    horizons: list[int] = []
    for leaf in leaves:
        arr = jnp.asarray(leaf)
        if arr.ndim < 1:
            msg = f"Every control_sequence leaf must have ndim >= 1, got shape {arr.shape}"
            raise ValueError(msg)
        horizons.append(int(arr.shape[0]))
    horizon = horizons[0]
    if horizon < 1:
        msg = f"control_sequence horizon must be >= 1, got {horizon}"
        raise ValueError(msg)
    if any(h != horizon for h in horizons):
        msg = f"All control_sequence leaves must share the same leading axis, got {horizons}"
        raise ValueError(msg)
    if expected_horizon is not None and horizon != expected_horizon:
        msg = (
            f"initial_controls leading axis ({horizon}) must match "
            f"config.horizon ({expected_horizon})"
        )
        raise ValueError(msg)
    return horizon


def rollout_pytree_dynamics[S, U](
    step_fn: Callable[[S, U], S],
    initial_state: S,
    control_sequence: U,
    *,
    checkpoint: bool = True,
) -> S:
    """Roll out a PyTree state under a stacked PyTree control sequence via ``integrate``.

    Every leaf of ``control_sequence`` must have ``ndim >= 1`` and share the
    same leading horizon length ``H >= 1``.

    Args:
        step_fn: Single-step transition ``(state, control_t) -> next_state``.
        initial_state: Initial state PyTree ``x_0``.
        control_sequence: Stacked control PyTree with leading axis ``H``.
        checkpoint: Whether to rematerialize each step during reverse-mode AD.

    Returns:
        State trajectory PyTree with leading axis ``H + 1`` (``x_0, x_1, ..., x_H``).
    """
    horizon = _validate_control_horizon(control_sequence)

    def advance(state: S, idx: jax.Array) -> S:
        ctrl_t = jax.tree.map(lambda leaf: leaf[idx], control_sequence)
        return step_fn(state, ctrl_t)

    return integrate(
        advance,
        initial_state,
        num_steps=horizon,
        save=Snapshots(count=horizon, include_initial=True),
        checkpoint=checkpoint,
    )


def _is_scalar_or_none(bound: Any) -> bool:
    return (
        bound is None
        or isinstance(bound, (int, float))
        or (isinstance(bound, jax.Array) and bound.ndim == 0)
    )


def _expand_bound(params: Any, bound: Any) -> Any:
    """Broadcast a scalar or ``None`` bound across ``params``'s tree structure."""
    if _is_scalar_or_none(bound):
        return jax.tree.map(lambda _: bound, params)
    return bound


def _validate_concrete_bounds(params: Any, lower: Any, upper: Any) -> None:
    """Reject inverted box bounds ``lower > upper`` when concrete host values exist."""
    lo_tree = _expand_bound(params, lower)
    hi_tree = _expand_bound(params, upper)
    for lo, hi in zip(jax.tree.leaves(lo_tree), jax.tree.leaves(hi_tree), strict=True):
        if lo is None or hi is None:
            continue
        if isinstance(lo, jax_core.Tracer) or isinstance(hi, jax_core.Tracer):
            continue
        if bool(np.any(np.asarray(lo) > np.asarray(hi))):
            msg = "control_bounds requires lower <= upper for every element"
            raise ValueError(msg)


def _clip_pytree(params: Any, lower: Any, upper: Any) -> Any:
    """Project every leaf of ``params`` onto ``[lower, upper]`` box bounds."""
    lo_tree = _expand_bound(params, lower)
    hi_tree = _expand_bound(params, upper)

    def _clip_leaf(leaf: jax.Array, lo: Any, hi: Any) -> jax.Array:
        if lo is None and hi is None:
            return leaf
        if lo is None:
            return jnp.minimum(leaf, jnp.asarray(hi, dtype=leaf.dtype))
        if hi is None:
            return jnp.maximum(leaf, jnp.asarray(lo, dtype=leaf.dtype))
        return jnp.clip(leaf, jnp.asarray(lo, dtype=leaf.dtype), jnp.asarray(hi, dtype=leaf.dtype))

    return jax.tree.map(_clip_leaf, params, lo_tree, hi_tree)


def _ensure_scalar_cost(value: jax.Array) -> jax.Array:
    """Validate that ``cost_fn`` returns a scalar (0D or 1-element) value."""
    arr = jnp.asarray(value)
    if arr.size != 1:
        msg = f"cost_fn must return a scalar value, got shape {arr.shape}"
        raise ValueError(msg)
    return arr.reshape(())


def _zero_tree(tree: Any) -> Any:
    """Return a matching PyTree of zeros for equality constraint projection."""
    return jax.tree.map(jnp.zeros_like, tree)


def _nonpositive_tree(tree: Any) -> Any:
    """Project every leaf onto the non-positive orthant ``c <= 0``."""
    return jax.tree.map(lambda leaf: jnp.minimum(leaf, jnp.zeros((), dtype=leaf.dtype)), tree)


def _resolve_cbf_weight_matrix(
    weight_matrix: jax.Array | None,
    m: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Resolve and validate the ``(m, m)`` CBF QP quadratic metric."""
    w_mat = (
        jnp.eye(m, dtype=dtype)
        if weight_matrix is None
        else jnp.asarray(weight_matrix, dtype=dtype)
    )
    if w_mat.shape != (m, m):
        raise ValueError(f"weight_matrix must have shape ({m}, {m}), got {w_mat.shape}")
    return w_mat


def _validate_slack_weight(
    name: str,
    weight: float | jax.Array | None,
    k: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, np.ndarray | None]:
    """Broadcast a scalar or ``(k,)`` slack weight and return ``(array, concrete_np)``."""
    if weight is None:
        return jnp.zeros((k,), dtype=dtype), np.zeros((k,), dtype=np.float64)
    arr = jnp.asarray(weight, dtype=dtype)
    if arr.ndim == 0:
        arr = jnp.broadcast_to(arr, (k,))
    elif arr.shape != (k,):
        raise ValueError(f"{name} must be a scalar or have shape ({k},), got {arr.shape}")
    if isinstance(weight, jax_core.Tracer) or isinstance(arr, jax_core.Tracer):
        return arr, None
    arr_np = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np < 0.0)):
        raise ValueError(f"{name} must be finite and non-negative, got {weight}")
    return arr, arr_np


def _resolve_cbf_slack_weights(
    slack_linear_weight: float | jax.Array | None,
    slack_quadratic_weight: float | jax.Array | None,
    k: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Validate and broadcast linear ``z`` and quadratic ``Z`` CBF slack weights."""
    z_vec, z_np = _validate_slack_weight("slack_linear_weight", slack_linear_weight, k, dtype)
    q_vec, q_np = _validate_slack_weight("slack_quadratic_weight", slack_quadratic_weight, k, dtype)
    if z_np is not None and q_np is not None and bool(np.any((z_np + q_np) <= 0.0)):
        raise ValueError(
            "At least one of slack_linear_weight or slack_quadratic_weight must be "
            "strictly positive for every barrier constraint"
        )
    return z_vec, q_vec


def _validate_cbf_inputs(
    u_nom: jax.Array,
    a_cbf: jax.Array,
    b_cbf: jax.Array,
    weight_matrix: jax.Array | None,
    dtype: jnp.dtype,
) -> tuple[int, int, jax.Array]:
    """Validate CBF QP input shapes and return ``(m, k, weight_matrix)``."""
    if u_nom.ndim != 1:
        raise ValueError(f"nominal_action must be 1-D, got shape {u_nom.shape}")
    m = u_nom.shape[0]
    if a_cbf.ndim != 2 or a_cbf.shape[1] != m:
        raise ValueError(f"cbf_matrix must have shape (k, {m}), got {a_cbf.shape}")
    k = a_cbf.shape[0]
    if b_cbf.ndim != 1 or b_cbf.shape[0] != k:
        raise ValueError(f"cbf_rhs must have shape ({k},), got {b_cbf.shape}")
    return m, k, _resolve_cbf_weight_matrix(weight_matrix, m, dtype)


def project_cbf_action(  # noqa: PLR0913
    nominal_action: jax.Array,
    cbf_matrix: jax.Array,
    cbf_rhs: jax.Array,
    *,
    lower: jax.Array | float | None = None,
    upper: jax.Array | float | None = None,
    weight_matrix: jax.Array | None = None,
    slack_linear_weight: float | jax.Array | None = None,
    slack_quadratic_weight: float | jax.Array | None = None,
    qp_method: PrimalDualQP | None = None,
) -> tuple[jax.Array, jax.Array]:
    r"""Project a nominal control action onto linear Control Barrier Function constraints.

    Solves the differentiable safety-filter QP (Ames et al. 2019; acados exact-penalty
    slack convention ``zl`` / ``Zl``):

    .. math::

        \min_{u,\, \delta \ge 0} \;
        \frac{1}{2} (u - u_{\text{nom}})^\top W (u - u_{\text{nom}})
        + z^\top \delta + \frac{1}{2} \delta^\top \operatorname{diag}(Z) \delta
        \quad \text{s.t.} \quad A_{\text{cbf}} u - \delta \le b_{\text{cbf}},
        \quad l \le u \le u_{\max},

    via :func:`~opifex.solvers.solve_qp`. When both ``slack_linear_weight`` and
    ``slack_quadratic_weight`` are ``None``, no relaxation variables ``delta`` are
    added and the hard barrier :math:`A_{\text{cbf}} u \le b_{\text{cbf}}` is enforced.
    When either weight is supplied, a non-negative slack vector :math:`\delta \ge 0` is
    added with linear weight ``z`` and quadratic weight ``Z``; whenever ``z`` exceeds
    the active barrier multiplier, a feasible barrier is satisfied exactly
    (:math:`\delta^* = 0`).

    Returns the unmasked primal action paired with the boolean convergence flag so
    callers can compose directly with :func:`substrax.solver.select_converged_or_fallback`
    without leaking ``NaN`` reverse-mode gradients on infeasible inputs.

    Args:
        nominal_action: 1-D nominal action vector ``u_nom`` of shape ``(m,)``.
        cbf_matrix: Linear barrier matrix ``A_cbf`` of shape ``(k, m)``.
        cbf_rhs: Linear barrier right-hand side ``b_cbf`` of shape ``(k,)``.
        lower: Optional scalar or shape-``(m,)`` lower control bound.
        upper: Optional scalar or shape-``(m,)`` upper control bound.
        weight_matrix: Optional symmetric positive-definite ``(m, m)`` metric ``W``
            (defaults to identity ``I_m``).
        slack_linear_weight: Optional non-negative scalar or shape-``(k,)`` linear
            penalty weight ``z`` on barrier relaxation ``delta >= 0``. ``None`` omits
            linear slack weighting (hard filter when ``slack_quadratic_weight`` is also
            ``None``).
        slack_quadratic_weight: Optional non-negative scalar or shape-``(k,)``
            quadratic penalty weight ``Z`` on barrier relaxation ``delta >= 0``.
            ``None`` omits quadratic slack weighting (hard filter when
            ``slack_linear_weight`` is also ``None``).
        qp_method: Optional configured :class:`~opifex.solvers.PrimalDualQP` solver.

    Returns:
        Tuple ``(action, converged)`` where ``action`` is the unmasked primal action of
        shape ``(m,)`` and matching inexact dtype, and ``converged`` is a boolean JAX
        scalar indicating QP convergence.
    """
    dtype = infer_inexact_dtype(nominal_action, cbf_matrix, cbf_rhs, weight_matrix)
    u_nom = jnp.asarray(nominal_action, dtype=dtype)
    a_cbf = jnp.asarray(cbf_matrix, dtype=dtype)
    b_cbf = jnp.asarray(cbf_rhs, dtype=dtype)
    m, k, w_mat = _validate_cbf_inputs(u_nom, a_cbf, b_cbf, weight_matrix, dtype)

    inf_val = jnp.asarray(jnp.inf, dtype=dtype)
    lo_u = (
        jnp.full((m,), -inf_val, dtype=dtype)
        if lower is None
        else jnp.broadcast_to(jnp.asarray(lower, dtype=dtype), (m,))
    )
    hi_u = (
        jnp.full((m,), inf_val, dtype=dtype)
        if upper is None
        else jnp.broadcast_to(jnp.asarray(upper, dtype=dtype), (m,))
    )

    zero_k = jnp.zeros((k,), dtype=dtype)
    inf_k = jnp.full((k,), inf_val, dtype=dtype)
    eye_k = jnp.eye(k, dtype=dtype)

    if slack_linear_weight is None and slack_quadratic_weight is None:
        n_tot = m + k
        q_mat = jnp.zeros((n_tot, n_tot), dtype=dtype).at[:m, :m].set(w_mat)
        lin = jnp.concatenate([-(w_mat @ u_nom), zero_k], axis=0)
        eq_mat = jnp.concatenate([a_cbf, eye_k], axis=1)
        lo_all = jnp.concatenate([lo_u, zero_k], axis=0)
        hi_all = jnp.concatenate([hi_u, inf_k], axis=0)
    else:
        z_vec, q_diag = _resolve_cbf_slack_weights(
            slack_linear_weight, slack_quadratic_weight, k, dtype
        )
        n_tot = m + 2 * k
        q_mat = (
            jnp.zeros((n_tot, n_tot), dtype=dtype)
            .at[:m, :m]
            .set(w_mat)
            .at[m + k :, m + k :]
            .set(jnp.diag(q_diag))
        )
        lin = jnp.concatenate([-(w_mat @ u_nom), zero_k, z_vec], axis=0)
        eq_mat = jnp.concatenate([a_cbf, eye_k, -eye_k], axis=1)
        lo_all = jnp.concatenate([lo_u, zero_k, zero_k], axis=0)
        hi_all = jnp.concatenate([hi_u, inf_k, inf_k], axis=0)

    qp = QuadraticProgram(
        quadratic=q_mat,
        linear=lin,
        eq_matrix=eq_mat,
        eq_rhs=b_cbf,
        lower=lo_all,
        upper=hi_all,
    )
    resolved_method = PrimalDualQP(kkt_reg=0.0) if qp_method is None else qp_method
    sol = solve_qp(qp, method=resolved_method)
    return sol.fields["primal"][:m], is_successful(sol.status)


def _select_constraint_evaluator[S, U](
    inequality_constraint_fn: Callable[[S, U], Any] | None,
    equality_constraint_fn: Callable[[S, U], Any] | None,
) -> tuple[Callable[[S, U], Any], Callable[[Any], Any]]:
    """Return ``(eval_constraints, proj_fn)`` for inequality and/or equality constraints."""
    if inequality_constraint_fn is not None and equality_constraint_fn is not None:
        ineq_fn = inequality_constraint_fn
        eq_fn = equality_constraint_fn
        return (
            lambda future, controls: (ineq_fn(future, controls), eq_fn(future, controls)),
            lambda c_pair: (_nonpositive_tree(c_pair[0]), _zero_tree(c_pair[1])),
        )
    if inequality_constraint_fn is not None:
        return inequality_constraint_fn, _nonpositive_tree
    if equality_constraint_fn is not None:
        return equality_constraint_fn, _zero_tree
    msg = "At least one of inequality_constraint_fn or equality_constraint_fn is required"
    raise ValueError(msg)


def _build_constraint_bundle[S, U](
    *,
    dynamics_step: Callable[[S, U], S],
    cost_fn: Callable[[S, U], jax.Array],
    config: PyTreeMPCConfig,
    inequality_constraint_fn: Callable[[S, U], Any] | None,
    equality_constraint_fn: Callable[[S, U], Any] | None,
) -> tuple[
    Callable[[U, tuple[S, tuple[Any, Any] | None]], Any],
    Callable[[U, tuple[S, tuple[Any, Any] | None]], tuple[jax.Array, Any]],
    Callable[[Any], Any],
]:
    """Build ``(constraint_fn, value_and_constraints_fn, constraint_proj)`` for ALM MPC."""
    eval_c, proj_fn = _select_constraint_evaluator(inequality_constraint_fn, equality_constraint_fn)

    def _rollout_future(controls: U, state_0: S) -> S:
        traj = rollout_pytree_dynamics(
            dynamics_step,
            state_0,
            controls,
            checkpoint=config.checkpoint_rollout,
        )
        return jax.tree.map(lambda leaf: leaf[1:], traj)

    def _constraint_fn(controls: U, state_and_bounds: tuple[S, tuple[Any, Any] | None]) -> Any:
        return eval_c(_rollout_future(controls, state_and_bounds[0]), controls)

    def _value_and_constraints_fn(
        controls: U, state_and_bounds: tuple[S, tuple[Any, Any] | None]
    ) -> tuple[jax.Array, Any]:
        future = _rollout_future(controls, state_and_bounds[0])
        return _ensure_scalar_cost(cost_fn(future, controls)), eval_c(future, controls)

    return _constraint_fn, _value_and_constraints_fn, proj_fn


class _MPCDispatchSpec[S, U](NamedTuple):
    """Bundled problem callbacks and solver configuration for internal MPC dispatch."""

    objective: Callable[[U, tuple[S, tuple[Any, Any] | None]], jax.Array]
    cost_fn: Callable[[S, U], jax.Array]
    resolved_prox: Callable[[U, jax.Array, tuple[S, tuple[Any, Any] | None]], U]
    nonsmooth_fn: Callable[[U], jax.Array] | None
    dynamics_step: Callable[[S, U], S]
    config: PyTreeMPCConfig
    has_bounds_or_prox: bool
    use_panoc_composite: bool
    inequality_constraint_fn: Callable[[S, U], Any] | None
    equality_constraint_fn: Callable[[S, U], Any] | None


def _solve_unconstrained_or_composite_mpc[S, U](
    spec: _MPCDispatchSpec[S, U],
    initial_controls: U,
    solver_args: tuple[S, tuple[Any, Any] | None],
    krylov_adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint,
) -> Any:
    """Solve unconstrained or composite (box/proximal) MPC without nonlinear constraints."""
    config = spec.config
    if not spec.has_bounds_or_prox:
        problem = OptimizationProblem(
            objective_fn=spec.objective,
            initial_params=initial_controls,
            args=solver_args,
        )
        if config.solver == "lbfgs":
            return solve(
                problem,
                LBFGSSolver(
                    memory_size=max(config.lbfgs_memory, 1),
                    max_iterations=config.max_iterations,
                    rtol=config.rtol,
                    atol=config.atol,
                    eps_f=config.eps_f,
                    adjoint=krylov_adjoint,
                ),
            )
        bfgs_adjoint = (
            ImplicitAdjoint() if config.use_implicit_adjoint else RecursiveCheckpointAdjoint()
        )
        return solve(
            problem,
            BFGSSolver(
                max_iterations=config.max_iterations,
                rtol=config.rtol,
                atol=config.atol,
                eps_f=config.eps_f,
                adjoint=bfgs_adjoint,
            ),
        )

    comp_problem = CompositeOptimizationProblem(
        smooth_fn=spec.objective,
        prox_fn=spec.resolved_prox,
        initial_params=initial_controls,
        nonsmooth_fn=spec.nonsmooth_fn,
        args=solver_args,
    )
    if spec.use_panoc_composite:
        return solve(
            comp_problem,
            PANOCPlus(
                max_iterations=config.max_iterations,
                tol=config.atol,
                rtol=config.rtol,
                lbfgs_memory=config.lbfgs_memory,
                adjoint=krylov_adjoint,
            ),
        )
    return solve(
        comp_problem,
        ProximalGradient(
            max_iterations=config.max_iterations,
            tol=config.atol,
            rtol=config.rtol,
            adjoint=krylov_adjoint,
        ),
    )


def _dispatch_mpc_solver[S, U](
    spec: _MPCDispatchSpec[S, U],
    solver_inputs: tuple[U, S, tuple[Any, Any] | None],
) -> tuple[tuple[U, Any, jax.Array, jax.Array | None], jax.Array]:
    """Dispatch an MPC solve to ALM/PANOC+, PANOC+, ProximalGradient, L-BFGS, or BFGS."""
    initial_controls, initial_state, control_bounds = solver_inputs
    solver_args = (initial_state, control_bounds)
    config = spec.config
    inexact_dt = infer_inexact_dtype(initial_controls, solver_args)
    u_round = float(jnp.finfo(inexact_dt).eps) * 0.5
    tangent_rtol = max(16.0 * u_round, min(config.atol, 1e-12))
    krylov_adjoint = (
        ImplicitAdjoint(linear_solver=partial(lsmr_tangent_solve, rtol=tangent_rtol))
        if config.use_implicit_adjoint
        else RecursiveCheckpointAdjoint()
    )
    if spec.inequality_constraint_fn is not None or spec.equality_constraint_fn is not None:
        constraint_fn, value_and_constraints_fn, constraint_proj = _build_constraint_bundle(
            dynamics_step=spec.dynamics_step,
            cost_fn=spec.cost_fn,
            config=config,
            inequality_constraint_fn=spec.inequality_constraint_fn,
            equality_constraint_fn=spec.equality_constraint_fn,
        )
        c_problem = ConstrainedOptimizationProblem(
            smooth_fn=spec.objective,
            constraint_fn=constraint_fn,
            initial_params=initial_controls,
            prox_fn=spec.resolved_prox if spec.has_bounds_or_prox else None,
            nonsmooth_fn=spec.nonsmooth_fn,
            constraint_proj=constraint_proj,
            args=solver_args,
            value_and_constraints_fn=value_and_constraints_fn,
        )
        al_method = AugmentedLagrangian(
            max_outer_iterations=config.max_outer_iterations,
            max_inner_iterations=config.max_iterations,
            tol=config.atol,
            constraint_tol=config.constraint_tol,
            initial_penalty=config.initial_penalty,
            penalty_factor=config.penalty_factor,
            max_penalty=config.max_penalty,
            lbfgs_memory=config.lbfgs_memory,
            adjoint=krylov_adjoint,
        )
        sol = solve(c_problem, al_method)
        return (
            (
                sol.fields["params"],
                sol.fields["duals"],
                jnp.asarray(sol.stats["num_iterations"], dtype=jnp.int32),
                sol.metrics["constraint_violation"],
            ),
            is_successful(sol.status),
        )

    sol = _solve_unconstrained_or_composite_mpc(spec, initial_controls, solver_args, krylov_adjoint)
    return (
        (
            sol.fields["params"],
            None,
            jnp.asarray(sol.stats["num_iterations"], dtype=jnp.int32),
            None,
        ),
        is_successful(sol.status),
    )


def _validate_mpc_inputs[U](
    initial_controls: U,
    config: PyTreeMPCConfig,
    control_bounds: tuple[Any, Any] | None,
    prox_fn: Callable[[U, jax.Array], U] | None,
    nonsmooth_fn: Callable[[U], jax.Array] | None,
    fallback_controls: U | None,
) -> None:
    """Validate MPC horizon, proximal/bounds pairing, and fallback controls."""
    if nonsmooth_fn is not None and prox_fn is None:
        msg = "nonsmooth_fn requires prox_fn"
        raise ValueError(msg)
    _validate_control_horizon(initial_controls, expected_horizon=config.horizon)
    if control_bounds is not None:
        _validate_concrete_bounds(initial_controls, control_bounds[0], control_bounds[1])
    if fallback_controls is not None:
        _validate_control_horizon(fallback_controls, expected_horizon=config.horizon)


def _apply_cbf_filter[S, U](
    cbf_filter: Callable[[S, U], tuple[U, jax.Array]],
    initial_state: S,
    first_action: U,
    fb_first: Any,
    converged: jax.Array,
) -> tuple[U, jax.Array]:
    """Apply ``cbf_filter`` with optional fallback selection and fold convergence."""
    if fb_first is not None:
        safe_action, cbf_converged = select_converged_or_fallback(
            lambda pair: cbf_filter(pair[0], pair[1]),
            (initial_state, first_action),
            fb_first,
        )
    else:
        safe_action, cbf_converged = cbf_filter(initial_state, first_action)
    return safe_action, jnp.logical_and(converged, jnp.asarray(cbf_converged, dtype=jnp.bool_))


def solve_pytree_mpc[S, U](  # noqa: PLR0913
    initial_state: S,
    initial_controls: U,
    dynamics_step: Callable[[S, U], S],
    cost_fn: Callable[[S, U], jax.Array],
    config: PyTreeMPCConfig,
    *,
    control_bounds: tuple[Any, Any] | None = None,
    prox_fn: Callable[[U, jax.Array], U] | None = None,
    nonsmooth_fn: Callable[[U], jax.Array] | None = None,
    inequality_constraint_fn: Callable[[S, U], Any] | None = None,
    equality_constraint_fn: Callable[[S, U], Any] | None = None,
    fallback_controls: U | None = None,
    cbf_filter: Callable[[S, Any], tuple[Any, jax.Array]] | None = None,
) -> PyTreeMPCResult:
    """Solve a finite-horizon PyTree-state MPC problem with implicit differentiation.

    Dispatches across three matrix-free solver tiers:

    * Smooth unconstrained -> :class:`~opifex.optimization.second_order.BFGSSolver`
      (or :class:`~opifex.optimization.second_order.LBFGSSolver` when ``solver="lbfgs"``)
    * Box-constrained or ``prox_fn`` paired with ``nonsmooth_fn`` -> matrix-free
      :class:`~opifex.solvers.PANOCPlus` with :func:`~opifex.core.solver.lsmr_tangent_solve`
      implicit AD; bare ``prox_fn`` without ``nonsmooth_fn`` uses
      :class:`~opifex.solvers.ProximalGradient` with Krylov implicit AD so non-indicator
      proximal regularizers do not truncate the Forward-Backward Envelope
    * Nonlinearly constrained (``inequality_constraint_fn`` and/or
      ``equality_constraint_fn``) -> :class:`~opifex.solvers.AugmentedLagrangian`
      with matrix-free :class:`~opifex.solvers.PANOCPlus` inner solves, shared
      single-rollout objective/constraint evaluation, and
      :func:`~opifex.core.solver.lsmr_tangent_solve` implicit AD.

    When ``fallback_controls`` is provided, unconverged solves fall back cleanly via
    :func:`substrax.solver.select_converged_or_fallback` without leaking ``NaN``
    reverse-mode cotangents. An optional ``cbf_filter`` safety shield may be applied
    to the receding-horizon first control action ``u_0*``.

    Args:
        initial_state: Current state PyTree ``x_0``.
        initial_controls: Initial guess for control sequence PyTree with leading axis
            ``config.horizon``.
        dynamics_step: Pure-JAX single-step transition ``(state, control_t) -> next_state``.
        cost_fn: Scalar objective ``(predicted_states_1_to_H, control_sequence) -> loss``.
        config: Static :class:`PyTreeMPCConfig`.
        control_bounds: Optional ``(lower, upper)`` scalar, ``None`` (one-sided),
            or matching-structure PyTree box constraints on the control sequence.
        prox_fn: Optional custom proximal operator ``(controls, step_size) -> controls``.
            Cannot be combined with ``control_bounds``.
        nonsmooth_fn: Optional scalar nonsmooth regularizer ``controls -> g(controls)``
            paired with ``prox_fn`` so :class:`~opifex.solvers.PANOCPlus` evaluates the
            exact Forward-Backward Envelope. Cannot be supplied without ``prox_fn``.
        inequality_constraint_fn: Optional smooth inequality constraint
            ``(predicted_states_1_to_H, control_sequence) -> c`` enforcing ``c <= 0``.
        equality_constraint_fn: Optional smooth equality constraint
            ``(predicted_states_1_to_H, control_sequence) -> c`` enforcing ``c == 0``.
        fallback_controls: Optional safe fallback control sequence PyTree selected via
            :func:`substrax.solver.select_converged_or_fallback` when the MPC solve fails,
            with its leading action ``fallback_controls[0]`` also selected through
            :func:`substrax.solver.select_converged_or_fallback` when ``cbf_filter`` fails.
        cbf_filter: Optional safety filter
            ``(initial_state, first_action) -> (safe_action, cbf_converged)`` applied to
            the receding-horizon action ``u_0*``, folding ``cbf_converged`` into
            ``PyTreeMPCResult.converged`` and falling back to ``fallback_controls[0]``
            when ``fallback_controls`` is provided and ``cbf_converged`` is ``False``.

    Returns:
        :class:`PyTreeMPCResult` containing receding-horizon action ``u_0*``, full optimal
        sequence ``u*``, rollout trajectory, objective value, convergence flag, iteration
        count, and optional constraint violation and dual multipliers.

    Raises:
        ValueError: If both ``control_bounds`` and ``prox_fn`` are supplied,
            ``nonsmooth_fn`` is supplied without ``prox_fn``, ``initial_controls``
            horizon mismatches ``config.horizon``, or concrete ``control_bounds``
            have ``lower > upper``.
    """
    if control_bounds is not None and prox_fn is not None:
        msg = "Specify at most one of control_bounds or prox_fn"
        raise ValueError(msg)
    _validate_mpc_inputs(
        initial_controls, config, control_bounds, prox_fn, nonsmooth_fn, fallback_controls
    )
    has_bounds_or_prox = control_bounds is not None or prox_fn is not None
    use_panoc_composite = control_bounds is not None or nonsmooth_fn is not None

    def objective(controls: U, state_and_bounds: tuple[S, tuple[Any, Any] | None]) -> jax.Array:
        state_0, _ = state_and_bounds
        traj = rollout_pytree_dynamics(
            dynamics_step,
            state_0,
            controls,
            checkpoint=config.checkpoint_rollout,
        )
        future_states = jax.tree.map(lambda leaf: leaf[1:], traj)
        return _ensure_scalar_cost(cost_fn(future_states, controls))

    def resolved_prox(
        controls: U,
        step: jax.Array,
        state_and_bounds: tuple[S, tuple[Any, Any] | None],
    ) -> U:
        if prox_fn is not None:
            return prox_fn(controls, step)
        _, bounds = state_and_bounds
        if bounds is None:
            return controls
        return _clip_pytree(controls, bounds[0], bounds[1])

    dispatch_spec = _MPCDispatchSpec(
        objective=objective,
        cost_fn=cost_fn,
        resolved_prox=resolved_prox,
        nonsmooth_fn=nonsmooth_fn,
        dynamics_step=dynamics_step,
        config=config,
        has_bounds_or_prox=has_bounds_or_prox,
        use_panoc_composite=use_panoc_composite,
        inequality_constraint_fn=inequality_constraint_fn,
        equality_constraint_fn=equality_constraint_fn,
    )

    def _run_solver(
        solver_inputs: tuple[U, S, tuple[Any, Any] | None],
    ) -> tuple[tuple[U, Any, jax.Array, jax.Array | None], jax.Array]:
        return _dispatch_mpc_solver(dispatch_spec, solver_inputs)

    problem_args = (initial_state, control_bounds)
    solver_inputs = (initial_controls, initial_state, control_bounds)
    fb_first: Any = None
    if fallback_controls is not None:
        inexact_dt = infer_inexact_dtype(initial_controls, problem_args)
        fb_controls_typed = jax.tree.map(
            lambda leaf: jnp.asarray(leaf, dtype=inexact_dt), fallback_controls
        )
        fb_first = jax.tree.map(lambda leaf: leaf[0], fb_controls_typed)
        fb_duals: Any = None
        fb_viol: jax.Array | None = None
        if inequality_constraint_fn is not None or equality_constraint_fn is not None:
            constraint_fn, _, constraint_proj = _build_constraint_bundle(
                dynamics_step=dynamics_step,
                cost_fn=cost_fn,
                config=config,
                inequality_constraint_fn=inequality_constraint_fn,
                equality_constraint_fn=equality_constraint_fn,
            )
            c_fb = constraint_fn(fb_controls_typed, problem_args)
            c_fb_typed = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=inexact_dt), c_fb)
            fb_duals = jax.tree.map(jnp.zeros_like, c_fb_typed)
            c_diff_vec, _ = ravel_pytree(
                jax.tree.map(
                    lambda c_val, p_val: c_val - p_val,
                    c_fb_typed,
                    constraint_proj(c_fb_typed),
                )
            )
            fb_viol = (
                jnp.zeros((), dtype=inexact_dt)
                if c_diff_vec.size == 0
                else jnp.max(jnp.abs(c_diff_vec))
            )
        fallback_bundle = (fb_controls_typed, fb_duals, jnp.int32(0), fb_viol)
        (opt_controls, duals, iterations, constraint_violation), converged = (
            select_converged_or_fallback(_run_solver, solver_inputs, fallback_bundle)
        )
    else:
        (opt_controls, duals, iterations, constraint_violation), converged = _run_solver(
            solver_inputs
        )

    trajectory = rollout_pytree_dynamics(
        dynamics_step,
        initial_state,
        opt_controls,
        checkpoint=config.checkpoint_rollout,
    )
    future_states = jax.tree.map(lambda leaf: leaf[1:], trajectory)
    obj_val = _ensure_scalar_cost(cost_fn(future_states, opt_controls))
    first_action = jax.tree.map(lambda leaf: leaf[0], opt_controls)
    if cbf_filter is not None:
        first_action, converged = _apply_cbf_filter(
            cbf_filter, initial_state, first_action, fb_first, converged
        )
    return PyTreeMPCResult(
        control_action=first_action,
        control_sequence=opt_controls,
        predicted_trajectory=trajectory,
        objective_value=obj_val,
        converged=converged,
        iterations=iterations,
        constraint_violation=constraint_violation,
        dual_variables=duals,
    )


__all__ = [
    "PyTreeMPCConfig",
    "PyTreeMPCResult",
    "project_cbf_action",
    "rollout_pytree_dynamics",
    "solve_pytree_mpc",
]
