"""Domain-agnostic variational data assimilation (3D-Var, 4D-Var, weak-constraint 4D-Var, VarBC).

Estimates an initial state (and optional sensor bias parameters ``beta`` or
model-error increments ``eta_t``) in square-root preconditioned control-variable
space ``x = x_b + B^{1/2} z`` (Courtier, Thepaut, & Hollingsworth 1994; Dee 2004;
Tremolet 2006).

Inner minimization delegates to :class:`~opifex.optimization.second_order.LBFGSSolver`
(matrix-free ``O(m N)`` Strong Wolfe L-BFGS) or :func:`optax.adam`, paired with
:class:`~opifex.core.solver.ImplicitAdjoint` (defaulting to matrix-free
:func:`~opifex.core.solver.lsmr_tangent_solve`),
:class:`~opifex.core.solver.RecursiveCheckpointAdjoint` (online treeverse
checkpointing), or :class:`~opifex.core.solver.DirectAdjoint` (bounded scan AD).
Under :class:`~opifex.core.solver.ImplicitAdjoint`,
:func:`substrax.solver.guard_unconverged_tangents` poisons tangents whenever an
inner solve fails to converge (since the implicit function theorem requires
stationarity); under :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` or
:class:`~opifex.core.solver.DirectAdjoint`, exact finite-horizon unrolled
sensitivities are preserved without poisoning.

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
from flax import nnx, struct
from jax import core as jax_core
from jax.ad_checkpoint import checkpoint_name
from jax.flatten_util import ravel_pytree
from substrax.control_flow import scan as control_flow_scan
from substrax.math import as_bool_mask
from substrax.solver import guard_unconverged_tangents, is_successful, nan_when_false

from opifex.core.solver.adjoint import (
    DirectAdjoint,
    ImplicitAdjoint,
    RecursiveCheckpointAdjoint,
)
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    loop_status,
    lsmr_tangent_solve,
    solve_custom_root_with_aux,
)
from opifex.core.solver.problem import solve
from opifex.optimization.second_order.lbfgs import LBFGSSolver
from opifex.optimization.second_order.wrappers import OptimizationProblem
from opifex.optimization.variational.covariance import (
    _coerce_numeric_leaf,
    _validate_concrete_positive_finite,
    BackgroundCovariance,
    DiagonalCovariance,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike


VarSolver = Literal["lbfgs", "adam"]
VarAdjoint = ImplicitAdjoint | RecursiveCheckpointAdjoint | DirectAdjoint
_HIGHEST = jax.lax.Precision.HIGHEST
_T = TypeVar("_T")


def _default_var_adjoint() -> ImplicitAdjoint:
    """Return default matrix-free implicit adjoint backed by ``lsmr_tangent_solve``."""
    return ImplicitAdjoint(linear_solver=lsmr_tangent_solve)


def _require_positive_int(value: int, name: str) -> None:
    """Reject booleans or integers below ``1``."""
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")


def _require_positive_float(value: float, name: str) -> None:
    """Reject non-finite or non-positive floating-point hyperparameters."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _validate_var_solver_and_adjoint(
    solver: VarSolver,
    adjoint: VarAdjoint,
) -> None:
    """Validate literal solver choice and structured adjoint strategy."""
    if solver not in ("lbfgs", "adam"):
        raise ValueError(f"solver must be 'lbfgs' or 'adam', got {solver!r}")
    if not isinstance(adjoint, (ImplicitAdjoint, RecursiveCheckpointAdjoint, DirectAdjoint)):
        raise TypeError(
            "adjoint must be ImplicitAdjoint, RecursiveCheckpointAdjoint, or DirectAdjoint, "
            f"got {type(adjoint).__name__}."
        )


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
        adjoint: Outer differentiation strategy (:class:`ImplicitAdjoint`,
            :class:`RecursiveCheckpointAdjoint`, or :class:`DirectAdjoint`). Defaults to
            ``ImplicitAdjoint(linear_solver=lsmr_tangent_solve)``.
        rtol: Relative convergence tolerance (``> 0``).
        atol: Absolute convergence tolerance (``> 0``).
        gtol: Optional explicit gradient-infinity-norm ceiling overriding ``(rtol, atol)``.
            Under :class:`ImplicitAdjoint`, unconverged solves poison tangents to ``NaN``
            via ``guard_unconverged_tangents``.
        remat: Whether 4D-Var rollout steps are wrapped in :func:`jax.checkpoint`.
        remat_policy: Optional :func:`jax.checkpoint` rematerialization policy forwarded
            when ``remat=True``.
        carry_checkpoint_name: Optional name passed to
            :func:`jax.ad_checkpoint.checkpoint_name` on each 4D-Var rollout carry state.
        observe_initial: When ``True``, ``observations[0]`` scores the initial state
            ``x_0`` before the first dynamics step and ``observations[1:]`` scores the
            rolled-out states ``x_1, ..., x_W`` (window length ``observations.shape[0] - 1``).
    """

    num_steps: int = 50
    learning_rate: float = 1e-2
    background_weight: float = 1.0
    solver: VarSolver = "lbfgs"
    memory_size: int = 10
    max_linesearch_steps: int = 20
    adjoint: VarAdjoint = dataclasses.field(default_factory=_default_var_adjoint)
    rtol: float = 1e-5
    atol: float = 1e-5
    gtol: float | None = None
    remat: bool = True
    remat_policy: Any = None
    carry_checkpoint_name: str | None = None
    observe_initial: bool = False

    def __post_init__(self) -> None:
        """Validate variational optimization hyperparameters.

        Raises:
            TypeError: When ``adjoint`` is not a supported adjoint struct or
                ``carry_checkpoint_name`` is not a string or ``None``.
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
        _validate_var_solver_and_adjoint(self.solver, self.adjoint)
        if self.gtol is not None:
            _require_positive_float(self.gtol, "gtol")
        if self.carry_checkpoint_name is not None and not isinstance(
            self.carry_checkpoint_name, str
        ):
            raise TypeError(
                "carry_checkpoint_name must be a str or None, "
                f"got {type(self.carry_checkpoint_name).__name__}"
            )


@nnx.register_data_type
@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class VarBCConfig:
    """Configuration for joint Variational Bias Correction (Dee 2004).

    Models systematic observation bias as ``P @ beta`` with Gaussian prior
    ``beta ~ N(prior_beta, diag(beta_std^2))``. Registered as a JAX PyTree
    and Flax NNX data type with all numeric fields stored as JAX arrays;
    ``tree_unflatten`` bypasses eager value checks so cotangents, Jacobians,
    and vmapped batches transform cleanly.

    Attributes:
        predictors: Predictor array ``(*obs_shape, n_pred)`` (or ``(window, *obs_shape, n_pred)``
            in ``four_dvar``).
        prior_beta: Prior bias coefficient vector of shape ``(n_pred,)``.
        beta_std: Positive scalar or ``(n_pred,)`` prior standard deviation for ``beta``.
    """

    predictors: Any
    prior_beta: Any
    beta_std: Any = 1.0

    def __post_init__(self) -> None:
        """Coerce dynamic fields to JAX arrays and validate dimensions and concrete bounds.

        Raises:
            ValueError: When predictor/prior shapes mismatch or ``beta_std`` is non-positive.
        """
        pred_arr = _coerce_numeric_leaf(self.predictors, name="predictors")
        beta_arr = _coerce_numeric_leaf(self.prior_beta, name="prior_beta")
        std_arr = _coerce_numeric_leaf(self.beta_std, name="beta_std")
        if isinstance(beta_arr, jax.Array) and (beta_arr.ndim != 1 or beta_arr.shape[0] < 1):
            raise ValueError(f"prior_beta must be 1D with length >= 1, got {beta_arr.shape}")
        if (
            isinstance(pred_arr, jax.Array)
            and isinstance(beta_arr, jax.Array)
            and (pred_arr.ndim < 2 or pred_arr.shape[-1] != beta_arr.shape[0])
        ):
            raise ValueError(
                f"predictors trailing axis ({pred_arr.shape}) must match "
                f"prior_beta ({beta_arr.shape})"
            )
        if isinstance(std_arr, jax.Array):
            _validate_concrete_positive_finite(std_arr, name="beta_std")
        object.__setattr__(self, "predictors", pred_arr)
        object.__setattr__(self, "prior_beta", beta_arr)
        object.__setattr__(self, "beta_std", std_arr)

    def tree_flatten(self) -> tuple[tuple[Any, Any, Any], None]:
        """Flatten dynamic arrays for JAX PyTree transforms."""
        return (self.predictors, self.prior_beta, self.beta_std), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[Any, Any, Any]) -> VarBCConfig:
        """Reconstruct without re-running eager positivity/rank checks on transform leaves."""
        del aux_data
        predictors, prior_beta, beta_std = children
        obj = object.__new__(cls)
        object.__setattr__(obj, "predictors", predictors)
        object.__setattr__(obj, "prior_beta", prior_beta)
        object.__setattr__(obj, "beta_std", beta_std)
        return obj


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
            _resolve_obs_variance(observations.variance, observations.mask),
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
    dtype = predicted.dtype
    zero = jnp.zeros((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    if mask is None:
        raw_var = jnp.broadcast_to(jnp.asarray(obs_variance, dtype=dtype), predicted.shape)
        obs = jnp.asarray(observations, dtype=dtype)
        var_ok = jnp.isfinite(raw_var) & (raw_var > zero)
        safe_var = jnp.where(var_ok, raw_var, jnp.ones_like(raw_var))
        inv_var = nan_when_false(var_ok, one / safe_var)
        diff = predicted - obs
        return half * jnp.sum(inv_var * diff * diff)
    obs_arr = jnp.asarray(observations)
    valid = jnp.broadcast_to(as_bool_mask(mask), obs_arr.shape)
    var_arr = jnp.broadcast_to(jnp.asarray(obs_variance), predicted.shape)
    # Mask both variance and observations before dtype cast so masked-out NaNs do not trip
    # convert_element_type under jax.debug_nans(True).
    safe_var_raw = jnp.where(valid, var_arr, jnp.ones_like(var_arr))
    raw_var = jnp.asarray(safe_var_raw, dtype=dtype)
    var_ok = (~valid) | (jnp.isfinite(raw_var) & (raw_var > zero))
    safe_var = jnp.where(valid & var_ok, raw_var, jnp.ones_like(raw_var))
    inv_var = nan_when_false(var_ok, one / safe_var)
    safe_obs_raw = jnp.where(valid, obs_arr, jnp.zeros_like(obs_arr))
    safe_obs = jnp.where(
        valid, jnp.asarray(safe_obs_raw, dtype=dtype), jax.lax.stop_gradient(predicted)
    )
    diff = jnp.where(valid, predicted - safe_obs, zero)
    active_inv_var = jnp.where(valid, inv_var, zero)
    return half * jnp.sum(active_inv_var * diff * diff)


def _align_window_masks(
    observation_mask: ArrayLike,
    observations: jax.Array,
    window: int,
) -> jax.Array:
    """Align a static or time-indexed observation mask to ``(window, *obs_shape)``."""
    mask_arr = as_bool_mask(observation_mask)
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


def _resolve_obs_variance(
    observation_variance: float | ArrayLike | None,
    mask: ArrayLike | None = None,
) -> float | ArrayLike:
    """Validate concrete active ``observation_variance > 0`` and resolve default ``1.0``."""
    if observation_variance is None:
        return 1.0
    if isinstance(observation_variance, jax_core.Tracer) or (
        mask is not None and isinstance(mask, jax_core.Tracer)
    ):
        return observation_variance
    var_np = np.asarray(observation_variance, dtype=np.float64)
    if mask is not None:
        mask_raw = np.asarray(mask)
        mask_np = (
            mask_raw if mask_raw.dtype == np.bool_ else (np.isfinite(mask_raw) & (mask_raw > 0))
        )
        var_b, mask_b = np.broadcast_arrays(var_np, mask_np)
        var_np = var_b[mask_b]
    if var_np.size > 0 and (not np.all(np.isfinite(var_np)) or bool(np.any(var_np <= 0.0))):
        raise ValueError("observation_variance must be finite and strictly positive")
    return observation_variance


def _wrap_rollout_step(step: Callable[..., Any], cfg: VarConfig) -> Callable[..., Any]:
    """Optionally wrap a 4D-Var scan step in :func:`jax.checkpoint` with ``cfg.remat_policy``."""
    if not cfg.remat:
        return step
    if cfg.remat_policy is None:
        return jax.checkpoint(step, prevent_cse=False)
    return jax.checkpoint(step, policy=cfg.remat_policy, prevent_cse=False)


def _tag_carry(carry: jax.Array, cfg: VarConfig) -> jax.Array:
    """Optionally attach ``cfg.carry_checkpoint_name`` to a 4D-Var rollout state."""
    if cfg.carry_checkpoint_name is None:
        return carry
    return checkpoint_name(carry, cfg.carry_checkpoint_name)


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

    def run_adam_scan(u0: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Run ``config.num_steps`` Adam updates under the configured adjoint scan mode."""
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

        if isinstance(config.adjoint, RecursiveCheckpointAdjoint):
            (final_vec, _opt_f, last_delta), _ys = control_flow_scan(
                step,
                (u0, opt_state0, init_delta),
                None,
                length=config.num_steps,
                kind="checkpointed",
                checkpoints=config.adjoint.checkpoints,
            )
            return final_vec, last_delta
        (final_vec, _opt_f, last_delta), _ys = jax.lax.scan(
            step, (u0, opt_state0, init_delta), None, length=config.num_steps
        )
        return final_vec, last_delta

    if not isinstance(config.adjoint, ImplicitAdjoint):
        sol_vec, _last_delta = run_adam_scan(init_vec)
        return sol_vec, jnp.asarray(True)

    def forward_adam(u0: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run primal Adam scan and evaluate termination status."""
        final_vec, last_delta = run_adam_scan(u0)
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
        config.adjoint.linear_solver,
    )
    return sol_vec, is_successful(status_i32)


def _minimize_pytree(
    cost_fn: Callable[[_T], jax.Array],
    init_tree: _T,
    config: VarConfig,
) -> tuple[_T, jax.Array]:
    """Optimize ``cost_fn`` from ``init_tree`` via :class:`LBFGSSolver` or Adam."""
    if config.solver == "lbfgs":
        solver = LBFGSSolver(
            memory_size=config.memory_size,
            max_iterations=config.num_steps,
            rtol=config.rtol,
            atol=config.atol,
            gtol=config.gtol,
            max_linesearch_steps=config.max_linesearch_steps,
            adjoint=config.adjoint,
        )
        sol = solve(OptimizationProblem(objective_fn=cost_fn, initial_params=init_tree), solver)
        return sol.fields["params"], is_successful(sol.status)

    init_vec, unravel = ravel_pytree(init_tree)
    sol_vec, ok = _minimize_vec_adam(lambda v: cost_fn(unravel(v)), init_vec, config)
    return unravel(sol_vec), ok


def _guard_output(output: _T, is_converged: jax.Array, cfg: VarConfig) -> _T:
    """Poison tangents when unconverged under :class:`ImplicitAdjoint` only.

    Under :class:`RecursiveCheckpointAdjoint` or :class:`DirectAdjoint`, AD
    differentiates the exact finite-step unrolled map, whose derivative is well
    defined regardless of inner stationarity.
    """
    if not isinstance(cfg.adjoint, ImplicitAdjoint):
        return output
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
            half = jnp.asarray(0.5, dtype=state.dtype)
            prior_quad = (
                half * jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state.dtype)
            )
            return prior_quad + obs_quad

        z_star, ok = _minimize_pytree(precond_cost, z0, cfg)
        return _guard_output(background + cov.apply_sqrt(z_star), ok, cfg)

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
        half = jnp.asarray(0.5, dtype=state.dtype)
        state_prior = jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state.dtype)
        return half * (state_prior + jnp.sum(z_beta * z_beta)) + obs_quad

    (z_x_star, z_beta_star), ok = _minimize_pytree(joint_varbc_cost, (z0, z_beta0), cfg)
    return _guard_output(
        VarBCResult(
            analysis=background + cov.apply_sqrt(z_x_star),
            beta=prior_beta + beta_std * z_beta_star,
        ),
        ok,
        cfg,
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
    n_obs = _resolve_window(obs_values)
    n_steps = n_obs - 1 if cfg.observe_initial else n_obs
    window_inputs = _slice_step_inputs(step_inputs, n_steps) if n_steps > 0 else None
    cov, has_prior = _resolve_covariance(background_covariance, cfg)
    window_masks = (
        jnp.ones(obs_values.shape, dtype=bool)
        if obs_mask is None
        else _align_window_masks(obs_mask, obs_values, n_obs)
    )
    obs_var_arr = jnp.broadcast_to(jnp.asarray(obs_var, dtype=background.dtype), obs_values.shape)
    z0 = cov.zeros_control(background)
    step_obs = obs_values[1:] if cfg.observe_initial else obs_values
    step_masks = window_masks[1:] if cfg.observe_initial else window_masks
    step_vars = obs_var_arr[1:] if cfg.observe_initial else obs_var_arr

    if varbc is None:

        def bayesian_4d_cost(z_x: jax.Array) -> jax.Array:
            """Evaluate square-root preconditioned Bayesian 4D-Var cost."""
            state0 = background + cov.apply_sqrt(z_x)
            init_quad = (
                _precision_observation_quad(
                    observation_operator(state0), obs_values[0], obs_var_arr[0], window_masks[0]
                )
                if cfg.observe_initial
                else jnp.zeros((), dtype=state0.dtype)
            )

            def step(
                carry: jax.Array,
                step_data: tuple[jax.Array, jax.Array, jax.Array, Any],
            ) -> tuple[jax.Array, jax.Array]:
                """Advance one window step and evaluate precision-weighted misfit."""
                tagged = _tag_carry(carry, cfg)
                target, mask_t, var_t, step_in_t = step_data
                advanced = call_unary_or_binary(step_fn, tagged, step_in_t)
                quad = _precision_observation_quad(
                    observation_operator(advanced), target, var_t, mask_t
                )
                return advanced, quad

            scan_quads = (
                jnp.sum(
                    jax.lax.scan(
                        _wrap_rollout_step(step, cfg),
                        state0,
                        (step_obs, step_masks, step_vars, window_inputs),
                    )[1]
                )
                if n_steps > 0
                else jnp.zeros((), dtype=state0.dtype)
            )
            half = jnp.asarray(0.5, dtype=state0.dtype)
            prior_quad = (
                half * jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state0.dtype)
            )
            return prior_quad + init_quad + scan_quads

        z_star, ok = _minimize_pytree(bayesian_4d_cost, z0, cfg)
        return _guard_output(background + cov.apply_sqrt(z_star), ok, cfg)

    prior_beta = jnp.asarray(varbc.prior_beta, dtype=background.dtype)
    beta_std = jnp.asarray(varbc.beta_std, dtype=background.dtype)
    window_preds = _align_window_predictors(
        varbc.predictors, obs_values, n_obs, prior_beta.shape[0], background.dtype
    )
    step_preds = window_preds[1:] if cfg.observe_initial else window_preds
    z_beta0 = jnp.zeros_like(prior_beta)

    def varbc_4d_cost(ctrl: tuple[jax.Array, jax.Array]) -> jax.Array:
        """Evaluate joint 4D-Var + VarBC log-posterior across the window."""
        z_x, z_beta = ctrl
        state0 = background + cov.apply_sqrt(z_x)
        beta = prior_beta + beta_std * z_beta
        init_quad = (
            _precision_observation_quad(
                observation_operator(state0)
                + jnp.einsum("...p,p->...", window_preds[0], beta, precision=_HIGHEST),
                obs_values[0],
                obs_var_arr[0],
                window_masks[0],
            )
            if cfg.observe_initial
            else jnp.zeros((), dtype=state0.dtype)
        )

        def step(
            carry: jax.Array,
            step_data: tuple[jax.Array, jax.Array, jax.Array, jax.Array, Any],
        ) -> tuple[jax.Array, jax.Array]:
            """Advance one window step and evaluate bias-corrected misfit."""
            tagged = _tag_carry(carry, cfg)
            target, mask_t, var_t, pred_t, step_in_t = step_data
            advanced = call_unary_or_binary(step_fn, tagged, step_in_t)
            bias_t = jnp.einsum("...p,p->...", pred_t, beta, precision=_HIGHEST)
            quad = _precision_observation_quad(
                observation_operator(advanced) + bias_t, target, var_t, mask_t
            )
            return advanced, quad

        scan_quads = (
            jnp.sum(
                jax.lax.scan(
                    _wrap_rollout_step(step, cfg),
                    state0,
                    (step_obs, step_masks, step_vars, step_preds, window_inputs),
                )[1]
            )
            if n_steps > 0
            else jnp.zeros((), dtype=state0.dtype)
        )
        half = jnp.asarray(0.5, dtype=state0.dtype)
        state_prior = jnp.sum(z_x * z_x) if has_prior else jnp.zeros((), dtype=state0.dtype)
        return half * (state_prior + jnp.sum(z_beta * z_beta)) + init_quad + scan_quads

    (z_x_star, z_beta_star), ok = _minimize_pytree(varbc_4d_cost, (z0, z_beta0), cfg)
    return _guard_output(
        VarBCResult(
            analysis=background + cov.apply_sqrt(z_x_star),
            beta=prior_beta + beta_std * z_beta_star,
        ),
        ok,
        cfg,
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
    n_obs = _resolve_window(obs_values)
    n_steps = n_obs - 1 if cfg.observe_initial else n_obs
    b_cov, has_prior = _resolve_covariance(background_covariance, cfg)
    q_cov = model_error_covariance or DiagonalCovariance(std=0.1)

    window_inputs = _slice_step_inputs(step_inputs, n_steps) if n_steps > 0 else None
    window_masks = (
        jnp.ones(obs_values.shape, dtype=bool)
        if obs_mask is None
        else _align_window_masks(obs_mask, obs_values, n_obs)
    )
    obs_var_arr = jnp.broadcast_to(jnp.asarray(obs_var, dtype=background.dtype), obs_values.shape)
    step_obs = obs_values[1:] if cfg.observe_initial else obs_values
    step_masks = window_masks[1:] if cfg.observe_initial else window_masks
    step_vars = obs_var_arr[1:] if cfg.observe_initial else obs_var_arr

    z0_init = b_cov.zeros_control(background)
    w_single = q_cov.zeros_control(background)
    w_seq_init = jnp.zeros((n_steps, *w_single.shape), dtype=background.dtype)

    def rollout_with_errors(
        z_0: jax.Array,
        w_seq: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Roll out trajectory ``x_{t+1} = step_fn(x_t, u_t) + Q^{1/2} w_t`` and misfits."""
        x_0 = background + b_cov.apply_sqrt(z_0)
        init_quad = (
            _precision_observation_quad(
                observation_operator(x_0), obs_values[0], obs_var_arr[0], window_masks[0]
            )
            if cfg.observe_initial
            else jnp.zeros((), dtype=x_0.dtype)
        )

        def step(
            carry: jax.Array,
            step_data: tuple[jax.Array, jax.Array, jax.Array, jax.Array, Any],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            """Advance one weak-constraint step with model-error increment ``eta_t``."""
            tagged = _tag_carry(carry, cfg)
            w_t, target, mask_t, var_t, step_in_t = step_data
            eta_t = q_cov.apply_sqrt(w_t)
            next_state = call_unary_or_binary(step_fn, tagged, step_in_t) + eta_t
            quad = _precision_observation_quad(
                observation_operator(next_state), target, var_t, mask_t
            )
            return next_state, (next_state, eta_t, quad)

        if n_steps > 0:
            _, (traj_steps, etas, step_quads) = jax.lax.scan(
                _wrap_rollout_step(step, cfg),
                x_0,
                (w_seq, step_obs, step_masks, step_vars, window_inputs),
            )
            total_quad = init_quad + jnp.sum(step_quads)
            traj = (
                jnp.concatenate([x_0[None], traj_steps], axis=0)
                if cfg.observe_initial
                else traj_steps
            )
        else:
            traj = x_0[None]
            etas = jnp.zeros((0, *x_0.shape), dtype=x_0.dtype)
            total_quad = init_quad
        return x_0, traj, etas, total_quad

    def weak_cost(ctrl: tuple[jax.Array, jax.Array]) -> jax.Array:
        """Evaluate joint weak-constraint 4D-Var MAP objective."""
        z_0, w_seq = ctrl
        _, _, _, total_quad = rollout_with_errors(z_0, w_seq)
        half = jnp.asarray(0.5, dtype=background.dtype)
        state_prior = jnp.sum(z_0 * z_0) if has_prior else jnp.zeros((), dtype=background.dtype)
        return half * (state_prior + jnp.sum(w_seq * w_seq)) + total_quad

    (z0_star, w_seq_star), ok = _minimize_pytree(weak_cost, (z0_init, w_seq_init), cfg)
    x0_star, traj_star, eta_star, _ = rollout_with_errors(z0_star, w_seq_star)
    return _guard_output(
        WeakConstraint4DVarResult(
            initial_analysis=x0_star,
            trajectory=traj_star,
            model_errors=eta_star,
        ),
        ok,
        cfg,
    )


__all__ = [
    "ObservationData",
    "VarAdjoint",
    "VarBCConfig",
    "VarBCResult",
    "VarConfig",
    "VarSolver",
    "WeakConstraint4DVarResult",
    "four_dvar",
    "three_dvar",
    "weak_constraint_four_dvar",
]
