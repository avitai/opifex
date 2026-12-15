"""Domain-agnostic variational data assimilation (3D-Var, 4D-Var, weak-constraint 4D-Var, VarBC).

Estimates an initial state (and optional sensor bias parameters ``beta`` or
model-error increments ``eta_t``) in square-root preconditioned control-variable
space ``x = x_b + B^{1/2} z`` (Courtier, Thepaut, & Hollingsworth 1994; Dee 2004;
Tremolet 2006).

Inner minimization delegates to :class:`~opifex.optimization.second_order.LBFGSSolver`
(matrix-free ``O(m N)`` Strong Wolfe L-BFGS) or :func:`optax.adam`, paired with
either :class:`~opifex.core.solver.ImplicitAdjoint` (selectable matrix-free
:func:`~opifex.core.solver.lsmr_tangent_solve` or
:func:`~opifex.core.solver.gmres_tangent_solve`) or bounded forward/reverse
checkpointed differentiation (:class:`~opifex.core.solver.DirectAdjoint`), with
:func:`substrax.solver.guard_unconverged_tangents` poisoning tangents whenever
an inner solve fails to converge.

References:
    * Courtier, P., Thepaut, J.-N., & Hollingsworth, A. (1994). "A strategy for
      operational implementation of 4D-Var, using an incremental approach."
      *Q. J. R. Meteorol. Soc.* 120(519), 1367-1387.
    * Dee, D. P. (2004). "Variational bias correction of radiance data in the
      ECMWF system." *ECMWF Workshop on Assimilation of High Spectral Resolution
      Sounders in NWP*, pp. 97-112.
    * Tremolet, Y. (2006). "Accounting for an imperfect model in 4D-Var."
      *Q. J. R. Meteorol. Soc.* 132(621), 2483-2504.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal, overload, TYPE_CHECKING, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from jax import core as jax_core
from jax.flatten_util import ravel_pytree
from substrax.solver import guard_unconverged_tangents, is_successful

from opifex.core.solver.adjoint import DirectAdjoint, ImplicitAdjoint
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    gmres_tangent_solve,
    loop_status,
    lsmr_tangent_solve,
    solve_custom_root_with_aux,
    TangentSolverFn,
)
from opifex.core.solver.problem import solve
from opifex.optimization.second_order.lbfgs import LBFGSSolver
from opifex.optimization.second_order.wrappers import OptimizationProblem
from opifex.optimization.variational.covariance import (
    BackgroundCovariance,
    DiagonalCovariance,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike


VarSolver = Literal["lbfgs", "adam"]
VarAdjoint = Literal["implicit", "checkpoint"]
VarTangentSolver = Literal["lsmr", "gmres"]
_HIGHEST = jax.lax.Precision.HIGHEST
_T = TypeVar("_T")


def _require_positive_int(value: int, name: str) -> None:
    """Reject booleans or integers below ``1``."""
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _require_positive_float(value: float, name: str) -> None:
    """Reject non-finite or non-positive floating-point hyperparameters."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _validate_var_enums(
    solver: VarSolver,
    adjoint: VarAdjoint,
    tangent_solver: VarTangentSolver,
) -> None:
    """Validate literal solver, adjoint, and Krylov tangent-solver options."""
    if solver not in ("lbfgs", "adam"):
        raise ValueError(f"solver must be 'lbfgs' or 'adam', got {solver!r}")
    if adjoint not in ("implicit", "checkpoint"):
        raise ValueError(f"adjoint must be 'implicit' or 'checkpoint', got {adjoint!r}")
    if tangent_solver not in ("lsmr", "gmres"):
        raise ValueError(f"tangent_solver must be 'lsmr' or 'gmres', got {tangent_solver!r}")


@dataclasses.dataclass(frozen=True)
class VarConfig:
    """Configuration for variational data assimilation.

    Attributes:
        num_steps: Inner-loop minimization steps (must be ``>= 1``).
        learning_rate: Step size when ``solver == "adam"`` (must be ``> 0``).
        background_weight: Non-negative isotropic prior precision weight ``B^{-1}`` when
            ``background_covariance`` is omitted (``0.0`` disables the prior term).
        solver: Inner minimizer: ``"lbfgs"`` (default, matrix-free :class:`LBFGSSolver`)
            or ``"adam"``.
        memory_size: Number of curvature pairs retained by L-BFGS (must be ``>= 1``).
        max_linesearch_steps: Maximum Strong Wolfe zoom line-search steps per L-BFGS
            update (must be ``>= 1``).
        adjoint: Outer differentiation mode: ``"implicit"`` (default, Krylov
            ``solve_custom_root_with_aux``) or ``"checkpoint"`` (bounded scan AD).
        tangent_solver: Matrix-free Krylov solver for ``adjoint == "implicit"``:
            ``"lsmr"`` (default) or ``"gmres"``.
        rtol: Relative convergence tolerance (``> 0``).
        atol: Absolute convergence tolerance (``> 0``).
        gtol: Optional explicit gradient-infinity-norm ceiling overriding ``(rtol, atol)``.
            Unconverged solves poison tangents to ``NaN`` via ``guard_unconverged_tangents``.
        remat: Whether 4D-Var rollout steps are wrapped in :func:`jax.checkpoint`.
    """

    num_steps: int = 50
    learning_rate: float = 1e-2
    background_weight: float = 1.0
    solver: VarSolver = "lbfgs"
    memory_size: int = 10
    max_linesearch_steps: int = 20
    adjoint: VarAdjoint = "implicit"
    tangent_solver: VarTangentSolver = "lsmr"
    rtol: float = 1e-5
    atol: float = 1e-5
    gtol: float | None = None
    remat: bool = True

    def __post_init__(self) -> None:
        """Validate variational optimization hyperparameters.

        Raises:
            ValueError: When any hyperparameter is out of its valid domain.
        """
        _require_positive_int(self.num_steps, "num_steps")
        _require_positive_int(self.memory_size, "memory_size")
        _require_positive_int(self.max_linesearch_steps, "max_linesearch_steps")
        _require_positive_float(self.learning_rate, "learning_rate")
        _require_positive_float(self.rtol, "rtol")
        _require_positive_float(self.atol, "atol")
        if not math.isfinite(self.background_weight) or self.background_weight < 0.0:
            raise ValueError(f"background_weight must be >= 0, got {self.background_weight}")
        _validate_var_enums(self.solver, self.adjoint, self.tangent_solver)
        if self.gtol is not None:
            _require_positive_float(self.gtol, "gtol")


@dataclasses.dataclass(frozen=True)
class VarBCConfig:
    """Configuration for joint Variational Bias Correction (Dee 2004).

    Models systematic observation bias as ``P @ beta`` with Gaussian prior
    ``beta ~ N(prior_beta, diag(beta_std^2))``.

    Attributes:
        predictors: Predictor array ``(*obs_shape, n_pred)`` (or ``(window, *obs_shape, n_pred)``
            in ``four_dvar``).
        prior_beta: Prior bias coefficient vector of shape ``(n_pred,)``.
        beta_std: Positive scalar or ``(n_pred,)`` prior standard deviation for ``beta``.
    """

    predictors: ArrayLike
    prior_beta: ArrayLike
    beta_std: float | ArrayLike = 1.0

    def __post_init__(self) -> None:
        """Validate predictor and bias-prior dimensions.

        Raises:
            ValueError: When predictor/prior shapes mismatch or ``beta_std`` is non-positive.
        """
        beta_np = np.asarray(self.prior_beta)
        pred_np = np.asarray(self.predictors)
        std_np = np.asarray(self.beta_std, dtype=np.float64)
        if beta_np.ndim != 1 or beta_np.shape[0] < 1:
            raise ValueError(f"prior_beta must be 1D with length >= 1, got {beta_np.shape}")
        if pred_np.ndim < 2 or pred_np.shape[-1] != beta_np.shape[0]:
            raise ValueError(
                f"predictors trailing axis ({pred_np.shape}) must match "
                f"prior_beta ({beta_np.shape})"
            )
        if not np.all(np.isfinite(std_np)) or bool(np.any(std_np <= 0.0)):
            raise ValueError("beta_std must be finite and strictly positive")


@struct.dataclass(slots=True, kw_only=True)
class ObservationData:
    """PyTree container pairing observations with optional variance ``R`` and validity mask.

    Attributes:
        values: Observation tensor ``y`` (masked unobserved slots may hold ``NaN``).
        variance: Optional positive observation variance ``R`` (defaults to ``1.0``).
        mask: Optional boolean validity mask broadcastable to ``values`` (or time-indexed).
    """

    values: jax.Array
    variance: float | jax.Array | None = None
    mask: jax.Array | None = None


@struct.dataclass(slots=True, kw_only=True)
class VarBCResult:
    """Joint state analysis and bias-parameter estimate returned when ``varbc`` is enabled."""

    analysis: jax.Array
    beta: jax.Array


@struct.dataclass(slots=True, kw_only=True)
class WeakConstraint4DVarResult:
    """Posterior estimate returned by ``weak_constraint_four_dvar``."""

    initial_analysis: jax.Array
    trajectory: jax.Array
    model_errors: jax.Array


def _unpack_observations(
    observations: jax.Array | ObservationData,
) -> tuple[jax.Array, float | ArrayLike, ArrayLike | None]:
    """Extract ``(values, variance, mask)`` from a raw array or :class:`ObservationData`."""
    if isinstance(observations, ObservationData):
        return (
            observations.values,
            _resolve_obs_variance(observations.variance),
            observations.mask,
        )
    return observations, 1.0, None


def _precision_observation_quad(
    predicted: jax.Array,
    observations: jax.Array,
    obs_variance: float | ArrayLike,
    mask: ArrayLike | None,
) -> jax.Array:
    """Compute Bayesian ``0.5 * (H(x) - y)^T R^{-1} (H(x) - y)`` with double-where masking."""
    raw_var = jnp.broadcast_to(jnp.asarray(obs_variance, dtype=predicted.dtype), predicted.shape)
    var_ok = jnp.isfinite(raw_var) & (raw_var > 0.0)
    safe_var = jnp.where(var_ok, raw_var, jnp.ones_like(raw_var))
    inv_var = jnp.where(var_ok, 1.0 / safe_var, jnp.asarray(jnp.nan, dtype=predicted.dtype))
    if mask is None:
        diff = predicted - observations
        return 0.5 * jnp.sum(inv_var * diff * diff)
    valid = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), observations.shape)
    safe_obs = jnp.where(valid, observations, jax.lax.stop_gradient(predicted))
    diff = jnp.where(valid, predicted - safe_obs, jnp.zeros((), dtype=predicted.dtype))
    active_inv_var = jnp.where(valid, inv_var, jnp.zeros((), dtype=predicted.dtype))
    return 0.5 * jnp.sum(active_inv_var * diff * diff)


def _align_window_masks(
    observation_mask: ArrayLike,
    observations: jax.Array,
    window: int,
) -> jax.Array:
    """Align a static or time-indexed observation mask to ``(window, *obs_shape)``."""
    mask_arr = jnp.asarray(observation_mask, dtype=bool)
    target_shape = (window, *observations.shape[1:])
    if mask_arr.ndim == observations.ndim and mask_arr.shape[0] >= window:
        return jnp.broadcast_to(mask_arr[:window], target_shape)
    return jnp.broadcast_to(mask_arr, target_shape)


def _align_window_predictors(
    predictors: ArrayLike,
    observations: jax.Array,
    window: int,
    n_pred: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Align static ``(*obs, P)`` or window-indexed ``(window, *obs, P)`` predictors."""
    p_arr = jnp.asarray(predictors, dtype=dtype)
    target_shape = (window, *observations.shape[1:], n_pred)
    if p_arr.ndim == observations.ndim + 1 and p_arr.shape[0] >= window:
        return jnp.broadcast_to(p_arr[:window], target_shape)
    return jnp.broadcast_to(p_arr, target_shape)


def _resolve_window(observations: jax.Array) -> int:
    """Validate that ``observations`` has a non-empty leading time axis."""
    if observations.ndim < 1 or observations.shape[0] < 1:
        raise ValueError(f"observations must have leading time axis >= 1, got {observations.shape}")
    return int(observations.shape[0])


def _slice_step_inputs(step_inputs: Any, window: int) -> Any:
    """Slice optional time-indexed ``step_inputs`` pytree along axis ``0`` to ``window``."""
    if step_inputs is None:
        return None

    def _slice_leaf(leaf: Any) -> Any:
        """Validate leading time dimension and slice a leaf array to ``window``."""
        arr = jnp.asarray(leaf)
        if arr.ndim < 1 or arr.shape[0] < window:
            raise ValueError(
                f"step_inputs leaf must have leading time axis >= {window}, got {arr.shape}"
            )
        return arr[:window]

    return jax.tree.map(_slice_leaf, step_inputs)


def _resolve_covariance(
    background_covariance: BackgroundCovariance | None,
    cfg: VarConfig,
) -> tuple[BackgroundCovariance, bool]:
    """Resolve ``(covariance, has_prior)`` supporting unregularized ``background_weight == 0``."""
    if background_covariance is not None:
        return background_covariance, True
    if cfg.background_weight == 0.0:
        return DiagonalCovariance(std=1.0), False
    return DiagonalCovariance(std=1.0 / math.sqrt(cfg.background_weight)), True


def _resolve_obs_variance(observation_variance: float | ArrayLike | None) -> float | ArrayLike:
    """Validate concrete ``observation_variance > 0`` and resolve default ``1.0``."""
    if observation_variance is None:
        return 1.0
    if not isinstance(observation_variance, jax_core.Tracer):
        var_np = np.asarray(observation_variance, dtype=np.float64)
        if not np.all(np.isfinite(var_np)) or bool(np.any(var_np <= 0.0)):
            raise ValueError("observation_variance must be finite and strictly positive")
    return observation_variance


def _select_tangent_solver(name: VarTangentSolver) -> TangentSolverFn:
    """Select matrix-free Krylov tangent solver from ``opifex.core.solver.implicit``."""
    return gmres_tangent_solve if name == "gmres" else lsmr_tangent_solve


def _adam_stationarity_status(
    grad_cost: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    final_vec: jax.Array,
    last_step: jax.Array,
    *,
    rtol: float,
    atol: float,
    gtol: float | None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate ``(has_nonfinite, converged)`` for Adam inner loops."""
    dtype = final_vec.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    final_grad = grad_cost(final_vec)
    init_grad = grad_cost(init_vec)
    has_nonfinite = (~jnp.all(jnp.isfinite(final_vec))) | (~jnp.all(jnp.isfinite(final_grad)))
    grad_inf = jnp.max(jnp.abs(final_grad)) if final_grad.size > 0 else zero
    init_inf = jnp.max(jnp.abs(init_grad)) if init_grad.size > 0 else zero
    if gtol is not None:
        return has_nonfinite, (~has_nonfinite) & (grad_inf <= jnp.asarray(gtol, dtype=dtype))
    tol_bound = jnp.maximum(
        jnp.asarray(atol, dtype=dtype),
        jnp.asarray(rtol, dtype=dtype) * init_inf,
    )
    step_inf = jnp.max(jnp.abs(last_step)) if last_step.size > 0 else zero
    x_scale = (jnp.max(jnp.abs(final_vec)) if final_vec.size > 0 else zero) + one
    eps = float(jnp.finfo(dtype).eps)
    stalled_at_eps = (step_inf <= 2.0 * eps * x_scale) & (
        grad_inf <= 32.0 * eps * (init_inf + x_scale)
    )
    return has_nonfinite, (~has_nonfinite) & ((grad_inf <= tol_bound) | stalled_at_eps)


def _minimize_vec_adam(
    cost_vec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    config: VarConfig,
) -> tuple[jax.Array, jax.Array]:
    """First-order Adam inner loop over flattened control vector ``init_vec``."""
    optimizer = optax.adam(config.learning_rate)
    grad_fn = jax.grad(cost_vec)

    def run_adam_scan(u0: jax.Array, *, remat_step: bool) -> tuple[jax.Array, jax.Array]:
        """Run ``config.num_steps`` Adam updates and return ``(final_vec, last_delta)``."""
        opt_state0 = optimizer.init(u0)
        init_delta = jnp.full_like(u0, jnp.inf)

        def step(
            carry: tuple[jax.Array, optax.OptState, jax.Array],
            _unused: None,
        ) -> tuple[tuple[jax.Array, optax.OptState, jax.Array], None]:
            """Run one Adam parameter update."""
            vec, cur_opt_state, _prev_delta = carry
            updates, next_opt_state = optimizer.update(grad_fn(vec), cur_opt_state)
            next_vec = jnp.asarray(optax.apply_updates(vec, updates))
            return (next_vec, next_opt_state, next_vec - vec), None

        step_fn = jax.checkpoint(step) if remat_step else step
        (final_vec, _opt_f, last_delta), _ys = jax.lax.scan(
            step_fn, (u0, opt_state0, init_delta), None, length=config.num_steps
        )
        return final_vec, last_delta

    if config.adjoint == "checkpoint":
        sol_vec, last_delta = run_adam_scan(init_vec, remat_step=True)
        _, converged = _adam_stationarity_status(
            grad_fn,
            init_vec,
            sol_vec,
            last_delta,
            rtol=config.rtol,
            atol=config.atol,
            gtol=config.gtol,
        )
        return sol_vec, converged

    def forward_adam(u0: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run primal Adam scan and evaluate termination status."""
        final_vec, last_delta = run_adam_scan(u0, remat_step=False)
        has_nonfinite, converged = _adam_stationarity_status(
            grad_fn,
            u0,
            final_vec,
            last_delta,
            rtol=config.rtol,
            atol=config.atol,
            gtol=config.gtol,
        )
        status = loop_status(has_nonfinite=has_nonfinite, converged=converged)
        return final_vec, status, jnp.asarray(config.num_steps, dtype=jnp.int32)

    sol_vec, status_i32, _ = solve_custom_root_with_aux(
        grad_fn,
        init_vec,
        forward_adam,
        _select_tangent_solver(config.tangent_solver),
    )
    return sol_vec, is_successful(status_i32)


def _minimize_pytree(
    cost_fn: Callable[[_T], jax.Array],
    init_tree: _T,
    config: VarConfig,
) -> tuple[_T, jax.Array]:
    """Optimize ``cost_fn`` from ``init_tree`` via :class:`LBFGSSolver` or Adam."""
    if config.solver == "lbfgs":
        adjoint = (
            ImplicitAdjoint(linear_solver=_select_tangent_solver(config.tangent_solver))
            if config.adjoint == "implicit"
            else DirectAdjoint()
        )
        solver = LBFGSSolver(
            memory_size=config.memory_size,
            max_iterations=config.num_steps,
            rtol=config.rtol,
            atol=config.atol,
            gtol=config.gtol,
            max_linesearch_steps=config.max_linesearch_steps,
            adjoint=adjoint,
        )
        sol = solve(OptimizationProblem(objective_fn=cost_fn, initial_params=init_tree), solver)
        return sol.fields["params"], is_successful(sol.status)

    init_vec, unravel = ravel_pytree(init_tree)
    sol_vec, ok = _minimize_vec_adam(lambda v: cost_fn(unravel(v)), init_vec, config)
    return unravel(sol_vec), ok


def _guard_output(output: _T, is_converged: jax.Array) -> _T:
    """Poison tangents of all leaves in ``output`` when ``~is_converged``."""
    return jax.tree.map(lambda leaf: guard_unconverged_tangents(leaf, is_converged), output)


@overload
def three_dvar(
    background: jax.Array,
    observations: jax.Array | ObservationData,
    observation_operator: Callable[[jax.Array], jax.Array],
    *,
    config: VarConfig | None = None,
    background_covariance: BackgroundCovariance | None = None,
    varbc: None = None,
) -> jax.Array: ...


@overload
def three_dvar(
    background: jax.Array,
    observations: jax.Array | ObservationData,
    observation_operator: Callable[[jax.Array], jax.Array],
    *,
    config: VarConfig | None = None,
    background_covariance: BackgroundCovariance | None = None,
    varbc: VarBCConfig,
) -> VarBCResult: ...


def three_dvar(
    background: jax.Array,
    observations: jax.Array | ObservationData,
    observation_operator: Callable[[jax.Array], jax.Array],
    *,
    config: VarConfig | None = None,
    background_covariance: BackgroundCovariance | None = None,
    varbc: VarBCConfig | None = None,
) -> jax.Array | VarBCResult:
    """Fit a single state (and optional ``VarBC`` bias parameters) to observations at one time.

    Minimizes the Bayesian negative log-posterior
    ``0.5 * ||z||_2^2 + 0.5 * (H(x) - y)^T R^{-1} (H(x) - y)`` in square-root
    preconditioned control space ``x = background + B^{1/2} z``.

    Args:
        background: Prior state estimate ``x_b``.
        observations: Measured values ``y`` or :class:`ObservationData` carrying
            ``values``, optional positive ``variance``, and optional boolean ``mask``.
        observation_operator: Maps state to predicted observations ``H(x)``.
        config: Optimization settings (defaults to matrix-free :class:`LBFGSSolver`).
        background_covariance: Optional square-root covariance ``B^{1/2}``.
        varbc: Optional :class:`VarBCConfig` enabling joint state and sensor-bias estimation.

    Returns:
        Analysis array when ``varbc is None``, or :class:`VarBCResult` when ``varbc`` is given.
    """
    cfg = config or VarConfig()
    obs_values, obs_var, obs_mask = _unpack_observations(observations)
    cov, has_prior = _resolve_covariance(background_covariance, cfg)
    z0 = cov.zeros_control(background)

    if varbc is None:

        def precond_cost(z_x: jax.Array) -> jax.Array:
            """Evaluate square-root preconditioned Bayesian 3D-Var log-posterior."""
            state = background + cov.apply_sqrt(z_x)
            obs_quad = _precision_observation_quad(
                observation_operator(state), obs_values, obs_var, obs_mask
            )
            prior_quad = 0.5 * jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state.dtype)
            return prior_quad + obs_quad

        z_star, ok = _minimize_pytree(precond_cost, z0, cfg)
        return _guard_output(background + cov.apply_sqrt(z_star), ok)

    prior_beta = jnp.asarray(varbc.prior_beta, dtype=background.dtype)
    beta_std = jnp.asarray(varbc.beta_std, dtype=background.dtype)
    pred_mat = jnp.broadcast_to(
        jnp.asarray(varbc.predictors, dtype=background.dtype),
        (*obs_values.shape, prior_beta.shape[0]),
    )
    z_beta0 = jnp.zeros_like(prior_beta)

    def joint_varbc_cost(ctrl: tuple[jax.Array, jax.Array]) -> jax.Array:
        """Evaluate joint state + VarBC log-posterior in whitened control space."""
        z_x, z_beta = ctrl
        state = background + cov.apply_sqrt(z_x)
        beta = prior_beta + beta_std * z_beta
        bias = jnp.einsum("...p,p->...", pred_mat, beta, precision=_HIGHEST)
        obs_quad = _precision_observation_quad(
            observation_operator(state) + bias, obs_values, obs_var, obs_mask
        )
        state_prior = jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state.dtype)
        return 0.5 * (state_prior + jnp.sum(z_beta * z_beta)) + obs_quad

    (z_x_star, z_beta_star), ok = _minimize_pytree(joint_varbc_cost, (z0, z_beta0), cfg)
    return _guard_output(
        VarBCResult(
            analysis=background + cov.apply_sqrt(z_x_star),
            beta=prior_beta + beta_std * z_beta_star,
        ),
        ok,
    )


@overload
def four_dvar(
    step_fn: Callable[..., jax.Array],
    background: jax.Array,
    observations: jax.Array | ObservationData,
    observation_operator: Callable[[jax.Array], jax.Array],
    *,
    step_inputs: Any = None,
    config: VarConfig | None = None,
    background_covariance: BackgroundCovariance | None = None,
    varbc: None = None,
) -> jax.Array: ...


@overload
def four_dvar(
    step_fn: Callable[..., jax.Array],
    background: jax.Array,
    observations: jax.Array | ObservationData,
    observation_operator: Callable[[jax.Array], jax.Array],
    *,
    step_inputs: Any = None,
    config: VarConfig | None = None,
    background_covariance: BackgroundCovariance | None = None,
    varbc: VarBCConfig,
) -> VarBCResult: ...


def four_dvar(
    step_fn: Callable[..., jax.Array],
    background: jax.Array,
    observations: jax.Array | ObservationData,
    observation_operator: Callable[[jax.Array], jax.Array],
    *,
    step_inputs: Any = None,
    config: VarConfig | None = None,
    background_covariance: BackgroundCovariance | None = None,
    varbc: VarBCConfig | None = None,
) -> jax.Array | VarBCResult:
    """Strong-constraint 4D-Var over an assimilation window in ``B^{1/2}`` control space.

    Advances the state via ``step_fn(state)`` (when ``step_inputs is None`` and ``step_fn``
    is unary) or ``step_fn(state, step_input_t)`` across ``window = observations.shape[0]``
    discrete steps, matching each stepped state against ``observations[t]``.

    Args:
        step_fn: Pure-JAX single-step transition ``(state,) -> next_state`` or
            ``(state, step_input) -> next_state``.
        background: Prior initial state ``x_b``.
        observations: Window observations of shape ``(window, *obs_shape)`` or
            :class:`ObservationData` carrying ``values``, optional ``variance``, and
            optional static/time-indexed ``mask``.
        observation_operator: Maps state to predicted observations ``H(x)``.
        step_inputs: Optional pytree whose leaves have leading time axis ``>= window``.
        config: Optimization settings (including ``remat``; defaults to :class:`LBFGSSolver`).
        background_covariance: Optional square-root background covariance ``B^{1/2}``.
        varbc: Optional :class:`VarBCConfig` enabling joint initial-state and bias estimation.

    Returns:
        Initial-state analysis array when ``varbc is None``, or :class:`VarBCResult` when
        ``varbc`` is given.
    """
    cfg = config or VarConfig()
    obs_values, obs_var, obs_mask = _unpack_observations(observations)
    eff_window = _resolve_window(obs_values)
    window_inputs = _slice_step_inputs(step_inputs, eff_window)
    cov, has_prior = _resolve_covariance(background_covariance, cfg)
    window_masks = (
        jnp.ones(obs_values.shape, dtype=bool)
        if obs_mask is None
        else _align_window_masks(obs_mask, obs_values, eff_window)
    )
    obs_var_arr = jnp.broadcast_to(jnp.asarray(obs_var, dtype=background.dtype), obs_values.shape)
    z0 = cov.zeros_control(background)

    if varbc is None:

        def bayesian_4d_cost(z_x: jax.Array) -> jax.Array:
            """Evaluate square-root preconditioned Bayesian 4D-Var cost."""
            state0 = background + cov.apply_sqrt(z_x)

            def step(
                carry: jax.Array,
                step_data: tuple[jax.Array, jax.Array, jax.Array, Any],
            ) -> tuple[jax.Array, jax.Array]:
                """Advance one window step and evaluate precision-weighted misfit."""
                target, mask_t, var_t, step_in_t = step_data
                advanced = call_unary_or_binary(step_fn, carry, step_in_t)
                quad = _precision_observation_quad(
                    observation_operator(advanced), target, var_t, mask_t
                )
                return advanced, quad

            scan_step = jax.checkpoint(step) if cfg.remat else step
            _, quads = jax.lax.scan(
                scan_step, state0, (obs_values, window_masks, obs_var_arr, window_inputs)
            )
            prior_quad = (
                0.5 * jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state0.dtype)
            )
            return prior_quad + jnp.sum(quads)

        z_star, ok = _minimize_pytree(bayesian_4d_cost, z0, cfg)
        return _guard_output(background + cov.apply_sqrt(z_star), ok)

    prior_beta = jnp.asarray(varbc.prior_beta, dtype=background.dtype)
    beta_std = jnp.asarray(varbc.beta_std, dtype=background.dtype)
    window_preds = _align_window_predictors(
        varbc.predictors, obs_values, eff_window, prior_beta.shape[0], background.dtype
    )
    z_beta0 = jnp.zeros_like(prior_beta)

    def varbc_4d_cost(ctrl: tuple[jax.Array, jax.Array]) -> jax.Array:
        """Evaluate joint 4D-Var + VarBC log-posterior across the window."""
        z_x, z_beta = ctrl
        state0 = background + cov.apply_sqrt(z_x)
        beta = prior_beta + beta_std * z_beta

        def step(
            carry: jax.Array,
            step_data: tuple[jax.Array, jax.Array, jax.Array, jax.Array, Any],
        ) -> tuple[jax.Array, jax.Array]:
            """Advance one window step and evaluate bias-corrected misfit."""
            target, mask_t, var_t, pred_t, step_in_t = step_data
            advanced = call_unary_or_binary(step_fn, carry, step_in_t)
            bias_t = jnp.einsum("...p,p->...", pred_t, beta, precision=_HIGHEST)
            quad = _precision_observation_quad(
                observation_operator(advanced) + bias_t, target, var_t, mask_t
            )
            return advanced, quad

        scan_step = jax.checkpoint(step) if cfg.remat else step
        _, quads = jax.lax.scan(
            scan_step,
            state0,
            (obs_values, window_masks, obs_var_arr, window_preds, window_inputs),
        )
        state_prior = jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state0.dtype)
        return 0.5 * (state_prior + jnp.sum(z_beta * z_beta)) + jnp.sum(quads)

    (z_x_star, z_beta_star), ok = _minimize_pytree(varbc_4d_cost, (z0, z_beta0), cfg)
    return _guard_output(
        VarBCResult(
            analysis=background + cov.apply_sqrt(z_x_star),
            beta=prior_beta + beta_std * z_beta_star,
        ),
        ok,
    )


def weak_constraint_four_dvar(
    step_fn: Callable[..., jax.Array],
    background: jax.Array,
    observations: jax.Array | ObservationData,
    observation_operator: Callable[[jax.Array], jax.Array],
    *,
    step_inputs: Any = None,
    config: VarConfig | None = None,
    background_covariance: BackgroundCovariance | None = None,
    model_error_covariance: BackgroundCovariance | None = None,
) -> WeakConstraint4DVarResult:
    """Weak-constraint 4D-Var (Tremolet 2006) jointly estimating ``x_0`` and ``eta_t``.

    Args:
        step_fn: Pure-JAX single-step transition ``(state,) -> next_state`` or
            ``(state, step_input) -> next_state``.
        background: Prior initial state ``x_b``.
        observations: Window observations of shape ``(window, *obs_shape)`` or
            :class:`ObservationData` carrying ``values``, optional ``variance``, and
            optional static/time-indexed ``mask``.
        observation_operator: Maps state to predicted observations ``H(x)``.
        step_inputs: Optional pytree whose leaves have leading time axis ``>= window``.
        config: Optimization settings (including ``remat``; defaults to :class:`LBFGSSolver`).
        background_covariance: Optional square-root initial covariance ``B^{1/2}``.
        model_error_covariance: Optional square-root model-error covariance ``Q^{1/2}``
            (defaults to ``DiagonalCovariance(std=0.1)``).

    Returns:
        :class:`WeakConstraint4DVarResult` holding ``initial_analysis``, ``trajectory``,
        and ``model_errors``.
    """
    cfg = config or VarConfig()
    obs_values, obs_var, obs_mask = _unpack_observations(observations)
    eff_window = _resolve_window(obs_values)
    b_cov, has_prior = _resolve_covariance(background_covariance, cfg)
    q_cov = model_error_covariance or DiagonalCovariance(std=0.1)

    window_inputs = _slice_step_inputs(step_inputs, eff_window)
    window_masks = (
        jnp.ones(obs_values.shape, dtype=bool)
        if obs_mask is None
        else _align_window_masks(obs_mask, obs_values, eff_window)
    )
    obs_var_arr = jnp.broadcast_to(jnp.asarray(obs_var, dtype=background.dtype), obs_values.shape)

    z0_init = b_cov.zeros_control(background)
    w_single = q_cov.zeros_control(background)
    w_seq_init = jnp.zeros((eff_window, *w_single.shape), dtype=background.dtype)

    def rollout_with_errors(
        z_0: jax.Array,
        w_seq: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Roll out trajectory ``x_{t+1} = step_fn(x_t, u_t) + Q^{1/2} w_t`` and misfits."""
        x_0 = background + b_cov.apply_sqrt(z_0)

        def step(
            carry: jax.Array,
            step_data: tuple[jax.Array, jax.Array, jax.Array, jax.Array, Any],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            """Advance one weak-constraint step with model-error increment ``eta_t``."""
            w_t, target, mask_t, var_t, step_in_t = step_data
            eta_t = q_cov.apply_sqrt(w_t)
            next_state = call_unary_or_binary(step_fn, carry, step_in_t) + eta_t
            quad = _precision_observation_quad(
                observation_operator(next_state), target, var_t, mask_t
            )
            return next_state, (next_state, eta_t, quad)

        scan_step = jax.checkpoint(step) if cfg.remat else step
        _, (traj, etas, quads) = jax.lax.scan(
            scan_step,
            x_0,
            (w_seq, obs_values, window_masks, obs_var_arr, window_inputs),
        )
        return x_0, traj, etas, quads

    def weak_cost(ctrl: tuple[jax.Array, jax.Array]) -> jax.Array:
        """Evaluate joint weak-constraint 4D-Var MAP objective."""
        z_0, w_seq = ctrl
        _, _, _, quads = rollout_with_errors(z_0, w_seq)
        state_prior = jnp.sum(z_0 * z_0) if has_prior else jnp.zeros((), dtype=background.dtype)
        return 0.5 * (state_prior + jnp.sum(w_seq * w_seq)) + jnp.sum(quads)

    (z0_star, w_seq_star), ok = _minimize_pytree(weak_cost, (z0_init, w_seq_init), cfg)
    x0_star, traj_star, eta_star, _ = rollout_with_errors(z0_star, w_seq_star)
    return _guard_output(
        WeakConstraint4DVarResult(
            initial_analysis=x0_star,
            trajectory=traj_star,
            model_errors=eta_star,
        ),
        ok,
    )


__all__ = [
    "ObservationData",
    "VarAdjoint",
    "VarBCConfig",
    "VarBCResult",
    "VarConfig",
    "VarSolver",
    "VarTangentSolver",
    "WeakConstraint4DVarResult",
    "four_dvar",
    "three_dvar",
    "weak_constraint_four_dvar",
]
