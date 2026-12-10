"""PyTree-state differentiable Model Predictive Control (MPC) in JAX.

Provides :class:`PyTreeMPCConfig`, :class:`PyTreeMPCResult`,
:func:`rollout_pytree_dynamics`, and :func:`solve_pytree_mpc` composing
:func:`opifex.core.solver.integrate`, :class:`opifex.optimization.second_order.BFGSSolver`,
and :class:`opifex.solvers.ProximalGradient` with implicit differentiation
(:class:`opifex.core.solver.ImplicitAdjoint`; Blondel et al. 2022).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax import core as jax_core
from substrax.solver import is_successful

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.integrate import integrate, Snapshots
from opifex.core.solver.problem import solve
from opifex.optimization.second_order.wrappers import BFGSSolver, OptimizationProblem
from opifex.solvers.proximal_gradient import CompositeOptimizationProblem, ProximalGradient


if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True, kw_only=True)
class PyTreeMPCConfig:
    """Configuration for PyTree-state differentiable Model Predictive Control.

    Attributes:
        horizon: Static receding-horizon control length ``H >= 1``.
        max_iterations: Outer iteration budget for BFGS or ProximalGradient.
        rtol: Relative convergence tolerance (used by BFGS).
        atol: Absolute convergence tolerance (used by BFGS and ProximalGradient).
        checkpoint_rollout: Rematerialize each dynamics step in reverse mode.
        use_implicit_adjoint: Differentiate through ``u*`` via ``ImplicitAdjoint``
            (Blondel et al. 2022) when ``True`` or through unrolled iterations via
            ``RecursiveCheckpointAdjoint`` when ``False``.
    """

    horizon: int
    max_iterations: int = 100
    rtol: float = 1e-6
    atol: float = 1e-6
    checkpoint_rollout: bool = True
    use_implicit_adjoint: bool = True

    def __post_init__(self) -> None:
        """Validate PyTree MPC hyperparameters."""
        if isinstance(self.horizon, bool) or self.horizon < 1:
            msg = f"horizon must be at least 1, got {self.horizon}"
            raise ValueError(msg)
        if isinstance(self.max_iterations, bool) or self.max_iterations < 1:
            msg = f"max_iterations must be at least 1, got {self.max_iterations}"
            raise ValueError(msg)
        if not (math.isfinite(self.rtol) and self.rtol > 0.0):
            msg = f"rtol must be finite and strictly positive, got {self.rtol}"
            raise ValueError(msg)
        if not (math.isfinite(self.atol) and self.atol > 0.0):
            msg = f"atol must be finite and strictly positive, got {self.atol}"
            raise ValueError(msg)


class PyTreeMPCResult(NamedTuple):
    """Result from PyTree-state differentiable MPC solve.

    Attributes:
        control_action: First optimal control PyTree ``u_0*`` (receding horizon).
        control_sequence: Full optimal control sequence PyTree with leading axis ``horizon``.
        predicted_trajectory: Stacked state trajectory PyTree of leading length ``horizon + 1``
            including the initial state.
        objective_value: Scalar objective value evaluated at ``control_sequence``.
        converged: Boolean JAX scalar indicating solver convergence.
        iterations: Integer JAX scalar reporting executed outer iterations.
    """

    control_action: Any
    control_sequence: Any
    predicted_trajectory: Any
    objective_value: jax.Array
    converged: jax.Array
    iterations: jax.Array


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
    """Project every leaf of ``params`` onto ``[lower, upper]`` box bounds.

    Supports scalar, ``None`` (one-sided), and PyTree bounds independently for
    ``lower`` and ``upper``.
    """
    lo_tree = _expand_bound(params, lower)
    hi_tree = _expand_bound(params, upper)

    def _clip_leaf(leaf: jax.Array, lo: Any, hi: Any) -> jax.Array:
        if lo is None and hi is None:
            return leaf
        if lo is None:
            return jnp.minimum(leaf, hi)
        if hi is None:
            return jnp.maximum(leaf, lo)
        return jnp.clip(leaf, lo, hi)

    return jax.tree.map(_clip_leaf, params, lo_tree, hi_tree)


def _ensure_scalar_cost(value: jax.Array) -> jax.Array:
    """Validate that ``cost_fn`` returns a scalar (0D or 1-element) value."""
    arr = jnp.asarray(value)
    if arr.size != 1:
        msg = f"cost_fn must return a scalar value, got shape {arr.shape}"
        raise ValueError(msg)
    return arr.reshape(())


def solve_pytree_mpc[S, U](
    initial_state: S,
    initial_controls: U,
    dynamics_step: Callable[[S, U], S],
    cost_fn: Callable[[S, U], jax.Array],
    config: PyTreeMPCConfig,
    *,
    control_bounds: tuple[Any, Any] | None = None,
    prox_fn: Callable[[U, jax.Array], U] | None = None,
) -> PyTreeMPCResult:
    """Solve a finite-horizon PyTree-state MPC problem with implicit differentiation.

    Delegates smooth unconstrained problems to :class:`~opifex.optimization.second_order.BFGSSolver`
    and box- or proximal-constrained problems to :class:`~opifex.solvers.ProximalGradient`,
    both using :func:`rollout_pytree_dynamics` (``opifex.core.solver.integrate``) and
    :class:`~opifex.core.solver.ImplicitAdjoint` (Blondel et al. 2022) by default.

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

    Returns:
        :class:`PyTreeMPCResult` containing receding-horizon action ``u_0*``, full optimal
        sequence ``u*``, rollout trajectory, objective value, convergence flag, and count.

    Raises:
        ValueError: If both ``control_bounds`` and ``prox_fn`` are supplied,
            ``initial_controls`` horizon mismatches ``config.horizon``, or concrete
            ``control_bounds`` have ``lower > upper``.
    """
    if control_bounds is not None and prox_fn is not None:
        msg = "Specify at most one of control_bounds or prox_fn"
        raise ValueError(msg)
    _validate_control_horizon(initial_controls, expected_horizon=config.horizon)
    if control_bounds is not None:
        _validate_concrete_bounds(initial_controls, control_bounds[0], control_bounds[1])

    adjoint = ImplicitAdjoint() if config.use_implicit_adjoint else RecursiveCheckpointAdjoint()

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

    problem_args = (initial_state, control_bounds)
    if control_bounds is None and prox_fn is None:
        problem = OptimizationProblem(
            objective_fn=objective,
            initial_params=initial_controls,
            args=problem_args,
        )
        method = BFGSSolver(
            max_iterations=config.max_iterations,
            rtol=config.rtol,
            atol=config.atol,
            adjoint=adjoint,
        )
        sol = solve(problem, method)
    else:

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

        comp_problem = CompositeOptimizationProblem(
            smooth_fn=objective,
            prox_fn=resolved_prox,
            initial_params=initial_controls,
            args=problem_args,
        )
        pg_method = ProximalGradient(
            max_iterations=config.max_iterations,
            tol=config.atol,
            adjoint=adjoint,
        )
        sol = solve(comp_problem, pg_method)

    opt_controls = sol.fields["params"]
    trajectory = rollout_pytree_dynamics(
        dynamics_step,
        initial_state,
        opt_controls,
        checkpoint=config.checkpoint_rollout,
    )
    future_states = jax.tree.map(lambda leaf: leaf[1:], trajectory)
    obj_val = _ensure_scalar_cost(cost_fn(future_states, opt_controls))
    first_action = jax.tree.map(lambda leaf: leaf[0], opt_controls)
    return PyTreeMPCResult(
        control_action=first_action,
        control_sequence=opt_controls,
        predicted_trajectory=trajectory,
        objective_value=obj_val,
        converged=is_successful(sol.status),
        iterations=jnp.asarray(sol.stats["num_iterations"]),
    )


__all__ = [
    "PyTreeMPCConfig",
    "PyTreeMPCResult",
    "rollout_pytree_dynamics",
    "solve_pytree_mpc",
]
