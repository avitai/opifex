r"""Pure-JAX stiff Rosenbrock-Wanner and ESDIRK ordinary differential equation solvers.

Integrates stiff initial-value problems

.. math::

    \frac{\mathrm{d}y}{\mathrm{d}t} = f(t, y, \theta), \quad y(t_0) = y_0, \quad t \in [t_0, t_1]

entirely in JAX on top of :func:`opifex.core.solver.integrate` (:func:`jax.lax.scan` +
per-step :func:`jax.checkpoint` discretize-then-optimize reverse-mode AD, avoiding
continuous-adjoint trajectory drift).

Three canonical L-stable (:math:`R(\infty) = 0`) implicit methods are provided directly
from their published tableaux:

* :class:`Rodas4` — Hairer & Wanner's 6-stage, **4th-order** L-stable stiffly accurate
  Rosenbrock scheme (:math:`\gamma = 0.25`; Hairer & Wanner 1996, §IV.7, Table 7.2). Uses
  Hairer & Wanner's transformed matrix :math:`W = (h\gamma)^{-1} I - J` so each step
  performs **one** :func:`jax.scipy.linalg.lu_factor`, **zero** :math:`J v` matrix-vector
  products, and **one** :func:`jax.linearize` primal evaluation at stage 1 for
  :math:`(f_0, \partial_t f, J)`.
* :class:`Ros34PW2` — Rang & Angermann's 4-stage, **3rd-order** L-stable Rosenbrock-Wanner
  W-method (:math:`\gamma \approx 0.4358665215`; Rang & Angermann 2005).
  Satisfies W-method stiff order conditions on singular-perturbation and non-autonomous
  Prothero-Robinson systems.
* :class:`Kvaerno3` — Kværnø's 4-stage, **3rd-order** (stage order 2) A-L stable stiffly
  accurate ESDIRK3(2)4L[2]SA Butcher tableau with an explicit first stage (Kværnø 2004,
  *BIT* 44(3), 489-502, §4), paired with linear stage-derivative extrapolation predictors
  in a dimensionless :math:`f`-space simplified-Newton iteration (Hairer & Wanner 1996,
  §IV.8).

All three schemes preserve linear invariants :math:`c^\top y_n = c^\top y_0` (such as
chemical mass conservation) to floating-point rounding precision and support both uniform
and multi-decade geometric step schedules.

References:
    * Hairer, E., & Wanner, G. (1996). *Solving Ordinary Differential Equations II: Stiff
      and Differential-Algebraic Problems* (2nd ed.). Springer, §IV.6-IV.8.
    * Rang, J., & Angermann, L. (2005). "New Rosenbrock W-methods of order 3 for partial
      differential algebraic equations of index 1." *BIT Numer. Math.* 45(4), 761-787.
    * Kværnø, A. (2004). "Singly diagonally implicit Runge-Kutta methods with an explicit
      first stage." *BIT Numer. Math.* 44(3), 489-502.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import optax
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.solver import Status

from opifex.core.solver.implicit import cast_inexact_pytree, infer_inexact_dtype
from opifex.core.solver.integrate import FINAL_STATE, integrate, Snapshots
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution


GridKind = Literal["uniform", "geometric"]


@dataclass(frozen=True, slots=True, kw_only=True)
class _RosenbrockTableau:
    """Immutable Hairer-Wanner transformed Rosenbrock tableau."""

    gamma: float
    a_rows: tuple[tuple[float, ...], ...]
    c_rows: tuple[tuple[float, ...], ...]
    nodes: tuple[float, ...]
    d_time: tuple[float, ...]
    b_weights: tuple[float, ...]


# Hairer & Wanner (1996, §IV.7, Table 7.2) 6-stage, 4th-order L-stable Rodas4 tableau.
_RODAS4_TABLEAU: Final[_RosenbrockTableau] = _RosenbrockTableau(
    gamma=0.25,
    a_rows=(
        (),
        (1.544,),
        (0.9466785280815826, 0.2557011698983284),
        (3.314825187068521, 2.896124015972201, 0.9986419139977817),
        (1.221224509226641, 6.019134481288629, 12.53708332932087, -0.687886036105895),
        (1.221224509226641, 6.019134481288629, 12.53708332932087, -0.687886036105895, 1.0),
    ),
    c_rows=(
        (),
        (-5.6688,),
        (-2.430093356833875, -0.2063599157091915),
        (-0.1073529058151375, -9.594562251023355, -20.47028614809616),
        (7.496443313967647, -10.24680431464352, -33.99990352819905, 11.7089089320616),
        (
            8.083246795921522,
            -7.981132988064893,
            -31.52159432874371,
            16.31930543123136,
            -6.058818238834054,
        ),
    ),
    nodes=(0.0, 0.386, 0.21, 0.63, 1.0, 1.0),
    d_time=(0.25, -0.1043, 0.1035, -0.0362, 0.0, 0.0),
    b_weights=(
        1.221224509226641,
        6.019134481288629,
        12.53708332932087,
        -0.687886036105895,
        1.0,
        1.0,
    ),
)

# Rang & Angermann (2005) 4-stage, 3rd-order L-stable W-method Ros34PW2 tableau.
_ROS34PW2_TABLEAU: Final[_RosenbrockTableau] = _RosenbrockTableau(
    gamma=0.435866521508459,
    a_rows=(
        (),
        (2.0,),
        (1.4192173174557647, -0.2592322116729697),
        (4.18476048231916, -0.28519201735549593, 2.294280360279042),
    ),
    c_rows=(
        (),
        (-4.588560720558084,),
        (-4.18476048231916, 0.28519201735549593),
        (-6.368179200128359, -6.795620944466837, 2.8700986043310563),
    ),
    nodes=(0.0, 0.871733043016918, 0.7315799577888524, 1.0),
    d_time=(
        0.435866521508459,
        -0.435866521508459,
        -0.4133333762338865,
        -5.551115123125783e-17,  # float64 rounding residue (-2^-54) of 0
    ),
    b_weights=(4.1847604823191595, -0.28519201735549565, 2.2942803602790414, 1.0),
)

# Kværnø (2004, §4) 4-stage, 3rd-order (stage order 2) A-L stable ESDIRK3(2)4L[2]SA
# Butcher tableau (gamma, a_ij, b_i, c_i):
_KV_GAMMA: Final[float] = 0.43586652150845899942
_KV_A21: Final[float] = _KV_GAMMA
_KV_A31: Final[float] = (-4.0 * _KV_GAMMA * _KV_GAMMA + 6.0 * _KV_GAMMA - 1.0) / (4.0 * _KV_GAMMA)
_KV_A32: Final[float] = (-2.0 * _KV_GAMMA + 1.0) / (4.0 * _KV_GAMMA)
_KV_A41: Final[float] = (6.0 * _KV_GAMMA - 1.0) / (12.0 * _KV_GAMMA)
_KV_A42: Final[float] = -1.0 / ((24.0 * _KV_GAMMA - 12.0) * _KV_GAMMA)
_KV_A43: Final[float] = (-6.0 * _KV_GAMMA * _KV_GAMMA + 6.0 * _KV_GAMMA - 1.0) / (
    6.0 * _KV_GAMMA - 3.0
)
_KV_LOWER: Final[tuple[tuple[float, ...], ...]] = (
    (_KV_A21,),
    (_KV_A31, _KV_A32),
    (_KV_A41, _KV_A42, _KV_A43),
)
# Linear stage-derivative predictors seeding dimensionless f-space simplified-Newton:
# stage 2 copies k_1; stage 3 linearly extrapolates (c_1 = 0, c_2 = 2 * gamma) to c_3 = 1
# via theta = 1 / (2 * gamma); stage 4 combines earlier stage derivatives
# (a_41 + a_42 + a_43 + gamma = 1):
_KV_THETA: Final[float] = 1.0 / (2.0 * _KV_GAMMA)
_KV_PREDICTOR: Final[tuple[tuple[float, ...], ...]] = (
    (1.0,),
    (1.0 - _KV_THETA, _KV_THETA),
    (_KV_A31, _KV_A32, _KV_GAMMA),
)
_KV_IMPLICIT_NODES: Final[tuple[float, float, float]] = (2.0 * _KV_GAMMA, 1.0, 1.0)
_KV_WEIGHTS: Final[tuple[float, float, float, float]] = (
    _KV_A41,
    _KV_A42,
    _KV_A43,
    _KV_GAMMA,
)


class InitialValueProblem(Problem):
    r"""Ordinary differential equation initial-value problem on :math:`[t_0, t_1]`.

    State ``y0``, interval endpoints ``t0`` and ``t1``, and dynamic parameters ``args``
    are pytree leaves so ensembles of trajectories batch under :func:`jax.vmap` and
    differentiate with respect to ``y0``, ``t0``, ``t1``, and ``args``.

    Attributes:
        vector_field: Callable ``f(t, y, args) -> dy_dt`` returning a pytree matching ``y0``.
        y0: Initial state pytree at ``t0``.
        t0: Scalar initial time.
        t1: Scalar final time.
        args: Optional parameter pytree passed as the third argument of ``vector_field``.
    """

    vector_field: Callable[[jax.Array, Any, Any], Any] = struct.field(pytree_node=False)
    y0: Any
    t0: jax.Array | float
    t1: jax.Array | float
    args: Any = None


@struct.dataclass(slots=True, kw_only=True)
class EventSchedule:
    r"""Discrete state-impulse schedule for event-driven stiff ODE integration.

    Models instantaneous additive state resets :math:`y(t_e^+) = y(t_e^-) + \Delta_e`
    at timestamps ``event_times`` (for example, intravenous bolus doses, oral depot
    doses, or step perturbations in compartmental pharmacokinetics and chemical kinetics).

    Attributes:
        event_times: 1-D monotone non-decreasing timestamps of shape ``(E,)`` with
            ``event_times[0] >= t0`` (may be empty ``(0,)``).
        event_deltas: Additive state impulses whose pytree leaves match ``y0`` with a
            leading event axis of length ``E``.
        apply_before_save: When ``True`` (default), an event coinciding with a save time
            is applied before recording the saved state (right-limit :math:`y(t^+)`).
            When ``False``, the save records the left-limit :math:`y(t^-)` before the
            impulse is added.
    """

    event_times: jax.Array
    event_deltas: Any
    apply_before_save: bool = struct.field(pytree_node=False, default=True)


def validate_stiff_schedule(
    num_steps: int,
    grid: str,
    geometric_ratio: float,
) -> None:
    """Validate static time-grid parameters before tracing."""
    if num_steps < 1:
        msg = f"num_steps must be at least 1, got {num_steps}"
        raise ValueError(msg)
    if grid not in ("uniform", "geometric"):
        msg = f"grid must be 'uniform' or 'geometric', got {grid!r}"
        raise ValueError(msg)
    if grid == "geometric" and geometric_ratio <= 0.0:
        msg = f"geometric_ratio must be strictly positive, got {geometric_ratio}"
        raise ValueError(msg)


def grid_time_at_index(
    index: jax.Array,
    t0: jax.Array,
    t1: jax.Array,
    *,
    num_steps: int,
    grid: GridKind,
    geometric_ratio: float,
) -> jax.Array:
    r"""Evaluate grid node :math:`t_k` with cancellation-free endpoints."""
    dtype = t0.dtype
    span = t1 - t0
    if grid == "uniform":
        frac = index.astype(dtype) / num_steps
    else:
        ratio = jnp.asarray(geometric_ratio, dtype=dtype)
        log_r = jnp.log1p(ratio)
        frac = jnp.expm1((index.astype(dtype) / num_steps) * log_r) / ratio
    t_val = t0 + span * frac
    t_val = jnp.where(index == 0, t0, t_val)
    return jnp.where(index == num_steps, t1, t_val)


def _rosenbrock_single_step(
    rhs_vec: Callable[[jax.Array, jax.Array], jax.Array],
    t_curr: jax.Array,
    t_next: jax.Array,
    y_k: jax.Array,
    tableau: _RosenbrockTableau,
) -> jax.Array:
    """Advance one Hairer-Wanner transformed Rosenbrock step with zero ``J @ v`` products."""
    dt = t_next - t_curr
    dim = y_k.shape[0]
    f0, lin = jax.linearize(rhs_vec, t_curr, y_k)
    zero_t = jnp.zeros_like(t_curr)
    df_dt = lin(jnp.ones_like(t_curr), jnp.zeros_like(y_k))
    eye = jnp.eye(dim, dtype=y_k.dtype)
    jac = jax.vmap(lambda e: lin(zero_t, e), out_axes=-1)(eye)

    w_hw = eye / (dt * tableau.gamma) - jac
    lu_piv = jsp_linalg.lu_factor(w_hw)

    ks: list[jax.Array] = [jsp_linalg.lu_solve(lu_piv, f0 + (dt * tableau.d_time[0]) * df_dt)]
    for stage_idx in range(1, len(tableau.b_weights)):
        u_stage = y_k
        c_accum = jnp.zeros_like(y_k)
        for prev_idx in range(stage_idx):
            u_stage = u_stage + tableau.a_rows[stage_idx][prev_idx] * ks[prev_idx]
            c_accum = c_accum + (tableau.c_rows[stage_idx][prev_idx] / dt) * ks[prev_idx]
        node = tableau.nodes[stage_idx]
        t_stage = t_next if node == 1.0 else t_curr + node * dt
        f_stage = rhs_vec(t_stage, u_stage)
        rhs_stage = f_stage + (dt * tableau.d_time[stage_idx]) * df_dt + c_accum
        ks.append(jsp_linalg.lu_solve(lu_piv, rhs_stage))

    y_next = y_k
    for stage_idx, weight in enumerate(tableau.b_weights):
        y_next = y_next + weight * ks[stage_idx]
    return y_next


def check_chord_newton_step(
    y_k: jax.Array,
    y_stage: jax.Array,
    dt_diag: jax.Array,
    d_prev: jax.Array,
    df_post: jax.Array,
    *,
    rtol: jax.Array,
    atol: jax.Array,
) -> jax.Array:
    """Verify chord-Newton convergence in ``y``-space (Hairer & Wanner IV.8 Eq. 8.19).

    Evaluates the scaled RMS norm of the post-update linearized state correction
    ``dt_diag * df_post`` against ``atol + rtol * max(|y_k|, |y_stage|)`` and checks
    both the rounding floor and contraction rate ``theta = d_post / d_prev``.
    """
    real_dtype = jnp.finfo(y_k.dtype).dtype
    u_round = jnp.asarray(float(jnp.finfo(real_dtype).eps), dtype=real_dtype)
    scale = atol + rtol * jnp.maximum(jnp.abs(y_k), jnp.abs(y_stage))
    d_post = jnp.sqrt(jnp.mean(jnp.abs((dt_diag * df_post) / scale) ** 2)).astype(real_dtype)
    one = jnp.ones((), dtype=real_dtype)
    half = jnp.asarray(0.5, dtype=real_dtype)
    theta = d_post / jnp.maximum(d_prev, u_round)
    contracting = theta < jnp.asarray(0.99, dtype=real_dtype)
    safe_denom = jnp.where(contracting, one - theta, one)
    eta = jnp.where(contracting, theta / safe_denom, jnp.asarray(jnp.inf, dtype=real_dtype))
    return jnp.isfinite(d_post) & ((d_post <= half) | ((d_post <= one) & (eta * d_post <= one)))


def _kvaerno3_single_step(
    rhs_vec: Callable[[jax.Array, jax.Array], jax.Array],
    t_curr: jax.Array,
    t_next: jax.Array,
    y_k: jax.Array,
    newton_iterations: int,
    *,
    newton_rtol: float | None = None,
    newton_atol: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Advance one Kværnø (2004) ESDIRK3(2)4L[2]SA step and return ``(y_next, converged)``."""
    dt = t_next - t_curr
    dim = y_k.shape[0]
    real_dtype = jnp.finfo(y_k.dtype).dtype
    u_round = float(jnp.finfo(real_dtype).eps)
    eff_rtol = jnp.asarray(
        max(1e-6, 32.0 * u_round) if newton_rtol is None else newton_rtol, dtype=real_dtype
    )
    eff_atol = jnp.asarray(
        max(1e-8, 32.0 * u_round) if newton_atol is None else newton_atol, dtype=real_dtype
    )

    f1, lin_y = jax.linearize(lambda u: rhs_vec(t_curr, u), y_k)
    eye = jnp.eye(dim, dtype=y_k.dtype)
    jac = jax.vmap(lin_y, out_axes=-1)(eye)
    lu_piv = jsp_linalg.lu_factor(eye - (dt * _KV_GAMMA) * jac)
    dt_gamma = dt * _KV_GAMMA

    all_converged = jnp.asarray(True)
    stage_fs: list[jax.Array] = [f1]
    for imp_idx in range(3):
        y_partial = y_k
        f_stage = jnp.zeros_like(y_k)
        for prev_idx in range(imp_idx + 1):
            y_partial = y_partial + (dt * _KV_LOWER[imp_idx][prev_idx]) * stage_fs[prev_idx]
            f_stage = f_stage + _KV_PREDICTOR[imp_idx][prev_idx] * stage_fs[prev_idx]
        node = _KV_IMPLICIT_NODES[imp_idx]
        t_stage = t_next if node == 1.0 else t_curr + node * dt
        d_prev = jnp.asarray(jnp.inf, dtype=real_dtype)
        for _ in range(newton_iterations):
            y_curr = y_partial + dt_gamma * f_stage
            residual = rhs_vec(t_stage, y_curr) - f_stage
            delta_f = jsp_linalg.lu_solve(lu_piv, residual)
            scale = eff_atol + eff_rtol * jnp.maximum(jnp.abs(y_k), jnp.abs(y_curr))
            d_prev = jnp.sqrt(jnp.mean(jnp.abs((dt_gamma * delta_f) / scale) ** 2)).astype(
                real_dtype
            )
            f_stage = f_stage + delta_f
        y_final = y_partial + dt_gamma * f_stage
        res_post = rhs_vec(t_stage, y_final) - f_stage
        df_post = jsp_linalg.lu_solve(lu_piv, res_post)
        stage_ok = check_chord_newton_step(
            y_k, y_final, dt_gamma, d_prev, df_post, rtol=eff_rtol, atol=eff_atol
        )
        all_converged = all_converged & stage_ok
        stage_fs.append(f_stage)

    y_next = y_k
    for stage_idx, weight in enumerate(_KV_WEIGHTS):
        y_next = y_next + (dt * weight) * stage_fs[stage_idx]
    return y_next, all_converged


@dataclass(frozen=True, slots=True)
class StiffScanSchedule:
    """Grid, snapshot, and checkpointing configuration for :func:`execute_stiff_scan`."""

    num_steps: int
    grid: GridKind
    geometric_ratio: float
    save: Snapshots
    checkpoint: bool


def execute_stiff_scan(
    y0: Any,
    t0_val: jax.Array | float,
    t1_val: jax.Array | float,
    step_vec_fn: Callable[[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    *,
    dtype: jnp.dtype,
    schedule: StiffScanSchedule,
) -> Solution:
    """Shared scan driver bridging flat vector steps ``(t_curr, t_next, y) -> (y_next, ok)``."""
    time_dtype = jnp.finfo(dtype).dtype
    y0_vec, unravel = ravel_pytree(cast_inexact_pytree(y0, dtype))
    t0 = jnp.asarray(t0_val, dtype=time_dtype)
    t1 = jnp.asarray(t1_val, dtype=time_dtype)

    def advance(state: dict[str, jax.Array], index: jax.Array) -> dict[str, jax.Array]:
        """Advance ``(y, t, converged)`` across global grid step ``index``."""
        t_curr = grid_time_at_index(
            index,
            t0,
            t1,
            num_steps=schedule.num_steps,
            grid=schedule.grid,
            geometric_ratio=schedule.geometric_ratio,
        )
        t_next = grid_time_at_index(
            index + 1,
            t0,
            t1,
            num_steps=schedule.num_steps,
            grid=schedule.grid,
            geometric_ratio=schedule.geometric_ratio,
        )
        y_next, step_converged = step_vec_fn(t_curr, t_next, state["y"])
        return {"y": y_next, "t": t_next, "converged": state["converged"] & step_converged}

    saved = integrate(
        advance,
        {"y": y0_vec, "t": t0, "converged": jnp.asarray(True)},
        num_steps=schedule.num_steps,
        save=schedule.save,
        checkpoint=schedule.checkpoint,
    )
    saved_y_tree = jax.vmap(unravel)(saved["y"])
    finite_ok = jnp.all(jnp.isfinite(saved["y"])) & jnp.all(jnp.isfinite(saved["t"]))
    all_converged = jnp.all(saved["converged"])
    status = jnp.where(
        ~finite_ok,
        jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
        jnp.where(
            all_converged,
            jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
            jnp.asarray(Status.MAX_ITERS, dtype=jnp.int32),
        ),
    )
    return Solution(
        fields={"y": saved_y_tree, "t": saved["t"]},
        metrics={"final_norm": optax.safe_norm(saved["y"][-1], 0.0)},
        status=status,
        stats={"num_steps": jnp.asarray(schedule.num_steps, dtype=jnp.int32)},
    )


def _execute_stiff_integration(
    problem: InitialValueProblem,
    step_fn: Callable[
        [Callable[[jax.Array, jax.Array], jax.Array], jax.Array, jax.Array, jax.Array],
        jax.Array,
    ],
    *,
    num_steps: int,
    grid: GridKind,
    geometric_ratio: float,
    save: Snapshots,
    checkpoint: bool,
) -> Solution:
    """Shared driver bridging flat vector-field steps to :func:`execute_stiff_scan`."""
    dtype = infer_inexact_dtype(problem.y0, problem.t0, problem.t1, problem.args)
    _, unravel = ravel_pytree(cast_inexact_pytree(problem.y0, dtype))

    def rhs_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
        """Evaluate flattened ODE vector field at ``(tau, u_vec)``."""
        dy_tree = problem.vector_field(tau, unravel(u_vec), problem.args)
        dy_flat, _ = ravel_pytree(dy_tree)
        return dy_flat.astype(dtype)

    def step_vec_fn(
        t_curr: jax.Array,
        t_next: jax.Array,
        y_k: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return step_fn(rhs_vec, t_curr, t_next, y_k), jnp.asarray(True)

    return execute_stiff_scan(
        problem.y0,
        problem.t0,
        problem.t1,
        step_vec_fn,
        dtype=dtype,
        schedule=StiffScanSchedule(
            num_steps=num_steps,
            grid=grid,
            geometric_ratio=geometric_ratio,
            save=save,
            checkpoint=checkpoint,
        ),
    )


class _RosenbrockMethodBase(Method[InitialValueProblem]):
    """Shared base configuration and execution path for Rosenbrock-Wanner methods."""

    num_steps: int = struct.field(pytree_node=False, default=128)
    grid: GridKind = struct.field(pytree_node=False, default="uniform")
    geometric_ratio: float = struct.field(pytree_node=False, default=1e6)
    save: Snapshots = struct.field(pytree_node=False, default=FINAL_STATE)
    checkpoint: bool = struct.field(pytree_node=False, default=True)

    def _solve_with_tableau(
        self,
        problem: InitialValueProblem,
        tableau: _RosenbrockTableau,
    ) -> Solution:
        """Validate static grid parameters and integrate ``problem`` with ``tableau``."""
        validate_stiff_schedule(self.num_steps, self.grid, self.geometric_ratio)

        def step_fn(
            rhs_vec: Callable[[jax.Array, jax.Array], jax.Array],
            t_curr: jax.Array,
            t_next: jax.Array,
            y_k: jax.Array,
        ) -> jax.Array:
            """Advance one Rosenbrock step using ``tableau``."""
            return _rosenbrock_single_step(rhs_vec, t_curr, t_next, y_k, tableau)

        return _execute_stiff_integration(
            problem,
            step_fn,
            num_steps=self.num_steps,
            grid=self.grid,
            geometric_ratio=self.geometric_ratio,
            save=self.save,
            checkpoint=self.checkpoint,
        )


class Rodas4(_RosenbrockMethodBase):
    r"""Hairer & Wanner (1996) 6-stage, 4th-order L-stable stiffly accurate Rosenbrock solver.

    Attributes:
        num_steps: Static number of time steps across :math:`[t_0, t_1]`.
        grid: Step spacing schedule, ``"uniform"`` or ``"geometric"``.
        geometric_ratio: Ratio parameter :math:`R > 0` for ``grid="geometric"``.
        save: Trajectory snapshot schedule passed to :func:`~opifex.core.solver.integrate`.
        checkpoint: Rematerialize each step in reverse-mode AD.
    """

    def solve(self, problem: InitialValueProblem) -> Solution:
        """Integrate ``problem`` with the 6-stage, 4th-order ``Rodas4`` method.

        Args:
            problem: Stiff initial-value problem instance.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics={"final_norm": ...}``,
            traced ``status``, and ``stats={"num_steps": ...}``.
        """
        return self._solve_with_tableau(problem, _RODAS4_TABLEAU)


class Ros34PW2(_RosenbrockMethodBase):
    r"""Rang & Angermann (2005) 4-stage, 3rd-order L-stable Rosenbrock-Wanner W-method.

    Attributes:
        num_steps: Static number of time steps across :math:`[t_0, t_1]`.
        grid: Step spacing schedule, ``"uniform"`` or ``"geometric"``.
        geometric_ratio: Ratio parameter :math:`R > 0` for ``grid="geometric"``.
        save: Trajectory snapshot schedule passed to :func:`~opifex.core.solver.integrate`.
        checkpoint: Rematerialize each step in reverse-mode AD.
    """

    def solve(self, problem: InitialValueProblem) -> Solution:
        """Integrate ``problem`` with the 4-stage, 3rd-order ``Ros34PW2`` W-method.

        Args:
            problem: Stiff initial-value problem instance.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics={"final_norm": ...}``,
            traced ``status``, and ``stats={"num_steps": ...}``.
        """
        return self._solve_with_tableau(problem, _ROS34PW2_TABLEAU)


class Kvaerno3(Method[InitialValueProblem]):
    r"""Kværnø (2004) 4-stage, 3rd-order A-L stable stiffly accurate ESDIRK solver.

    Combines the ESDIRK3(2)4L[2]SA Butcher tableau of Kværnø (2004, §4) with linear
    earlier-stage derivative predictors and dimensionless ``f``-space simplified
    Newton iterations (Hairer & Wanner 1996, §IV.8).

    Attributes:
        num_steps: Static number of time steps across :math:`[t_0, t_1]`.
        newton_iterations: Static number of dimensionless ``f``-space chord-Newton
            iterations per implicit stage reusing the step's LU factorization.
        grid: Step spacing schedule, ``"uniform"`` or ``"geometric"``.
        geometric_ratio: Ratio parameter :math:`R > 0` for ``grid="geometric"``.
        save: Trajectory snapshot schedule passed to :func:`~opifex.core.solver.integrate`.
        checkpoint: Rematerialize each step in reverse-mode AD.
    """

    num_steps: int = struct.field(pytree_node=False, default=128)
    newton_iterations: int = struct.field(pytree_node=False, default=4)
    newton_rtol: float | None = struct.field(pytree_node=False, default=None)
    newton_atol: float | None = struct.field(pytree_node=False, default=None)
    grid: GridKind = struct.field(pytree_node=False, default="uniform")
    geometric_ratio: float = struct.field(pytree_node=False, default=1e6)
    save: Snapshots = struct.field(pytree_node=False, default=FINAL_STATE)
    checkpoint: bool = struct.field(pytree_node=False, default=True)

    def solve(self, problem: InitialValueProblem) -> Solution:
        """Integrate ``problem`` with Kværnø's 4-stage ESDIRK3(2)4L[2]SA method.

        Args:
            problem: Stiff initial-value problem instance.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics={"final_norm": ...}``,
            traced ``status``, and ``stats={"num_steps": ...}``.

        Raises:
            ValueError: If ``newton_iterations`` is less than 1 or tolerances are invalid.
        """
        if self.newton_iterations < 1:
            msg = f"newton_iterations must be at least 1, got {self.newton_iterations}"
            raise ValueError(msg)
        if self.newton_rtol is not None and self.newton_rtol <= 0.0:
            raise ValueError(f"newton_rtol must be positive, got {self.newton_rtol}")
        if self.newton_atol is not None and self.newton_atol < 0.0:
            raise ValueError(f"newton_atol must be non-negative, got {self.newton_atol}")
        validate_stiff_schedule(self.num_steps, self.grid, self.geometric_ratio)
        dtype = infer_inexact_dtype(problem.y0, problem.t0, problem.t1, problem.args)
        _, unravel = ravel_pytree(cast_inexact_pytree(problem.y0, dtype))

        def rhs_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
            """Evaluate flattened ODE vector field at ``(tau, u_vec)``."""
            dy_flat, _ = ravel_pytree(problem.vector_field(tau, unravel(u_vec), problem.args))
            return dy_flat.astype(dtype)

        def step_vec_fn(
            t_curr: jax.Array,
            t_next: jax.Array,
            y_k: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            """Advance one Kvaerno3 step with y-space chord-Newton verification."""
            return _kvaerno3_single_step(
                rhs_vec,
                t_curr,
                t_next,
                y_k,
                self.newton_iterations,
                newton_rtol=self.newton_rtol,
                newton_atol=self.newton_atol,
            )

        return execute_stiff_scan(
            problem.y0,
            problem.t0,
            problem.t1,
            step_vec_fn,
            dtype=dtype,
            schedule=StiffScanSchedule(
                num_steps=self.num_steps,
                grid=self.grid,
                geometric_ratio=self.geometric_ratio,
                save=self.save,
                checkpoint=self.checkpoint,
            ),
        )


def solve_stiff_ode(
    vector_field: Callable[[jax.Array, Any, Any], Any],
    y0: Any,
    *,
    t0: jax.Array | float,
    t1: jax.Array | float,
    args: Any = None,
    method: Method[InitialValueProblem] = Rodas4(),
) -> Solution:
    """Functional convenience wrapper integrating a stiff initial-value problem.

    Args:
        vector_field: Right-hand side ``f(t, y, args) -> dy_dt``.
        y0: Initial state pytree at ``t0``.
        t0: Initial time.
        t1: Final time.
        args: Optional dynamic parameters passed to ``vector_field``.
        method: Stiff ODE method (:class:`Rodas4`, :class:`Ros34PW2`, or :class:`Kvaerno3`).

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution`.
    """
    problem = InitialValueProblem(
        vector_field=vector_field,
        y0=y0,
        t0=jnp.asarray(t0),
        t1=jnp.asarray(t1),
        args=args,
    )
    return solve(problem, method)


def _resolve_event_method(
    method: Rodas4 | Ros34PW2 | Kvaerno3,
) -> tuple[
    Callable[
        [Callable[[jax.Array, jax.Array], jax.Array], jax.Array, jax.Array, jax.Array],
        jax.Array,
    ],
    int,
    GridKind,
    float,
    bool,
]:
    """Validate stiff method and return ``(step_fn, num_steps, grid, ratio, checkpoint)``."""
    if isinstance(method, Rodas4):
        validate_stiff_schedule(method.num_steps, method.grid, method.geometric_ratio)
        return (
            lambda rhs, t_c, t_n, y_k: _rosenbrock_single_step(rhs, t_c, t_n, y_k, _RODAS4_TABLEAU),
            method.num_steps,
            method.grid,
            method.geometric_ratio,
            method.checkpoint,
        )
    if isinstance(method, Ros34PW2):
        validate_stiff_schedule(method.num_steps, method.grid, method.geometric_ratio)
        return (
            lambda rhs, t_c, t_n, y_k: _rosenbrock_single_step(
                rhs, t_c, t_n, y_k, _ROS34PW2_TABLEAU
            ),
            method.num_steps,
            method.grid,
            method.geometric_ratio,
            method.checkpoint,
        )
    if isinstance(method, Kvaerno3):
        if method.newton_iterations < 1:
            msg = f"newton_iterations must be at least 1, got {method.newton_iterations}"
            raise ValueError(msg)
        validate_stiff_schedule(method.num_steps, method.grid, method.geometric_ratio)
        n_iters = method.newton_iterations
        return (
            lambda rhs, t_c, t_n, y_k: _kvaerno3_single_step(rhs, t_c, t_n, y_k, n_iters)[0],
            method.num_steps,
            method.grid,
            method.geometric_ratio,
            method.checkpoint,
        )
    msg = f"method must be Rodas4, Ros34PW2, or Kvaerno3; got {type(method).__name__}"
    raise TypeError(msg)


def _pack_event_schedule(
    events: EventSchedule | None,
    *,
    state_dim: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, bool]:
    """Flatten optional :class:`EventSchedule` into times, deltas, and tie-order flag."""
    if events is None:
        return (
            jnp.zeros((0,), dtype=dtype),
            jnp.zeros((0, state_dim), dtype=dtype),
            True,
        )
    evt_times = jnp.asarray(events.event_times, dtype=dtype)
    if evt_times.ndim != 1:
        msg = f"events.event_times must be 1-D; got shape {evt_times.shape}"
        raise ValueError(msg)
    num_events = int(evt_times.shape[0])
    if num_events == 0:
        return evt_times, jnp.zeros((0, state_dim), dtype=dtype), events.apply_before_save

    deltas_typed = cast_inexact_pytree(events.event_deltas, dtype)
    leaves = jax.tree_util.tree_leaves(deltas_typed)
    if any(
        jnp.asarray(leaf).ndim < 1 or jnp.asarray(leaf).shape[0] != num_events for leaf in leaves
    ):
        msg = f"Every leaf of events.event_deltas must have leading event dimension {num_events}."
        raise ValueError(msg)
    flat_deltas = jax.vmap(lambda delta_tree: ravel_pytree(delta_tree)[0])(deltas_typed)
    if flat_deltas.shape != (num_events, state_dim):
        msg = (
            f"Flattened events.event_deltas shape {flat_deltas.shape} does not match "
            f"(num_events={num_events}, state_dim={state_dim})."
        )
        raise ValueError(msg)
    return evt_times, flat_deltas.astype(dtype), events.apply_before_save


def _merge_event_knots(
    save_ts: jax.Array,
    evt_ts: jax.Array,
    evt_deltas: jax.Array,
    *,
    apply_before_save: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Merge save and event knots into sorted ``(times, deltas, save_positions)``."""
    num_saves = int(save_ts.shape[0])
    num_events = int(evt_ts.shape[0])
    state_dim = int(evt_deltas.shape[1])
    save_deltas = jnp.zeros((num_saves, state_dim), dtype=save_ts.dtype)
    all_times = jnp.concatenate([save_ts, evt_ts], axis=0)
    all_deltas = jnp.concatenate([save_deltas, evt_deltas], axis=0)
    save_kind = 1 if apply_before_save else 0
    evt_kind = 0 if apply_before_save else 1
    kind_keys = jnp.concatenate(
        [
            jnp.full((num_saves,), save_kind, dtype=jnp.int32),
            jnp.full((num_events,), evt_kind, dtype=jnp.int32),
        ],
        axis=0,
    )
    order = jnp.lexsort((kind_keys, all_times))
    return all_times[order], all_deltas[order], jnp.argsort(order)[:num_saves]


def _event_schedule_status(
    t0: jax.Array,
    save_ts: jax.Array,
    evt_ts: jax.Array,
    saved_y_vec: jax.Array,
) -> jax.Array:
    """Compute traced solver status for monotonicity, ``>= t0``, and finiteness."""
    save_monotone = (
        jnp.all(save_ts[1:] >= save_ts[:-1]) if save_ts.shape[0] > 1 else jnp.array(True)
    )
    evt_monotone = jnp.all(evt_ts[1:] >= evt_ts[:-1]) if evt_ts.shape[0] > 1 else jnp.array(True)
    times_after_t0 = jnp.all(save_ts >= t0) & (
        jnp.all(evt_ts >= t0) if evt_ts.shape[0] > 0 else jnp.array(True)
    )
    times_valid = save_monotone & evt_monotone & times_after_t0
    finite_ok = jnp.all(jnp.isfinite(saved_y_vec)) & jnp.all(jnp.isfinite(save_ts))
    return jnp.where(
        ~times_valid,
        jnp.asarray(Status.INITIAL_FAILURE, dtype=jnp.int32),
        jnp.where(
            finite_ok,
            jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
            jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
        ),
    )


def solve_event_stiff_ode(
    vector_field: Callable[[jax.Array, Any, Any], Any],
    y0: Any,
    *,
    t0: jax.Array | float,
    save_ts: jax.Array,
    events: EventSchedule | None = None,
    args: Any = None,
    method: Rodas4 | Ros34PW2 | Kvaerno3 = Rodas4(num_steps=16),
) -> Solution:
    r"""Integrate a stiff ODE across arbitrary save timestamps and discrete state impulses.

    Merges ``save_ts`` and ``events.event_times`` into a fixed-length sorted knot grid in
    pure JAX and integrates each segment with ``method`` (using ``method.num_steps``
    substeps per knot interval under ``method.grid`` and ``method.checkpoint``). Coinciding
    knots (zero-length segments such as a bolus at ``t0`` or a save coinciding with an
    event) are protected by a double-``where`` guard so both forward integration and
    reverse-mode ``jax.grad`` stay finite without ``0 * inf`` NaNs.

    Args:
        vector_field: Right-hand side ``f(t, y, args) -> dy_dt``.
        y0: Initial state pytree at ``t0``.
        t0: Scalar initial time.
        save_ts: 1-D monotone non-decreasing save timestamps ``(S,)`` with
            ``save_ts[0] >= t0``.
        events: Optional :class:`EventSchedule` of discrete additive state resets.
        args: Optional dynamic parameter pytree passed to ``vector_field``.
        method: Stiff method (:class:`Rodas4`, :class:`Ros34PW2`, or :class:`Kvaerno3`)
            whose ``num_steps`` specifies substeps per knot segment.

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution` with
        ``fields={"y": saved_y_tree, "t": save_ts}``, ``metrics={"final_norm": ...}``,
        traced ``status``, and ``stats={"num_steps": ..., "num_segments": ...}``.

    Raises:
        ValueError: If ``save_ts`` is not a non-empty 1-D array or ``events`` shapes mismatch.
    """
    step_fn, steps_per_segment, grid, geometric_ratio, checkpoint = _resolve_event_method(method)
    save_ts_raw = jnp.asarray(save_ts)
    if save_ts_raw.ndim != 1 or save_ts_raw.shape[0] < 1:
        msg = f"save_ts must be a non-empty 1-D array; got shape {save_ts_raw.shape}"
        raise ValueError(msg)

    dtype = infer_inexact_dtype(
        y0,
        t0,
        save_ts_raw,
        events.event_times if events is not None else None,
        events.event_deltas if events is not None else None,
        args,
    )
    y0_vec, unravel = ravel_pytree(cast_inexact_pytree(y0, dtype))
    t0_arr = jnp.asarray(t0, dtype=dtype)
    save_ts_arr = save_ts_raw.astype(dtype)
    evt_ts, evt_deltas, apply_before_save = _pack_event_schedule(
        events, state_dim=int(y0_vec.shape[0]), dtype=dtype
    )
    sorted_times, sorted_deltas, save_positions = _merge_event_knots(
        save_ts_arr, evt_ts, evt_deltas, apply_before_save=apply_before_save
    )

    def rhs_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
        """Evaluate flattened ODE vector field at ``(tau, u_vec)``."""
        dy_flat, _ = ravel_pytree(vector_field(tau, unravel(u_vec), args))
        return dy_flat.astype(dtype)

    zero_t = jnp.asarray(0.0, dtype=dtype)
    substep_indices = jnp.arange(steps_per_segment, dtype=jnp.int32)
    dummy_dt = jnp.asarray(1.0e-6, dtype=dtype)
    zero_steps = jnp.asarray(0, dtype=jnp.int32)
    seg_steps = jnp.asarray(steps_per_segment, dtype=jnp.int32)

    def _segment_step(
        carry: tuple[jax.Array, jax.Array],
        knot: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        """Advance across one knot interval, skipping zero-span knots via ``lax.cond``."""
        y_curr, t_curr = carry
        t_target, delta = knot
        has_span = (t_target - t_curr) > zero_t
        safe_t_target = jnp.where(has_span, t_target, t_curr + dummy_dt)

        def _integrate_span(
            operands: tuple[jax.Array, jax.Array, jax.Array],
        ) -> jax.Array:
            y_init, t_start, t_end = operands

            def _one_substep(y_k: jax.Array, idx: jax.Array) -> tuple[jax.Array, None]:
                t_c = grid_time_at_index(
                    idx,
                    t_start,
                    t_end,
                    num_steps=steps_per_segment,
                    grid=grid,
                    geometric_ratio=geometric_ratio,
                )
                t_n = grid_time_at_index(
                    idx + 1,
                    t_start,
                    t_end,
                    num_steps=steps_per_segment,
                    grid=grid,
                    geometric_ratio=geometric_ratio,
                )
                return step_fn(rhs_vec, t_c, t_n, y_k), None

            substep_kernel = jax.checkpoint(_one_substep) if checkpoint else _one_substep
            y_integrated, _ = jax.lax.scan(substep_kernel, y_init, substep_indices)
            return y_integrated

        y_advanced = jax.lax.cond(
            has_span,
            _integrate_span,
            lambda operands: operands[0],
            (y_curr, t_curr, safe_t_target),
        )
        y_after = y_advanced + delta
        active_steps = jnp.where(has_span, seg_steps, zero_steps)
        return (y_after, jnp.where(has_span, t_target, t_curr)), (y_after, active_steps)

    _, (knot_states, active_steps) = jax.lax.scan(
        _segment_step, (y0_vec, t0_arr), (sorted_times, sorted_deltas)
    )
    saved_y_vec = knot_states[save_positions]
    status = _event_schedule_status(t0_arr, save_ts_arr, evt_ts, saved_y_vec)
    num_segments = int(sorted_times.shape[0])
    return Solution(
        fields={"y": jax.vmap(unravel)(saved_y_vec), "t": save_ts_arr},
        metrics={"final_norm": optax.safe_norm(saved_y_vec[-1], 0.0)},
        status=status,
        stats={
            "num_steps": jnp.sum(active_steps, dtype=jnp.int32),
            "num_segments": jnp.asarray(num_segments, dtype=jnp.int32),
        },
    )


__all__ = [
    "EventSchedule",
    "GridKind",
    "InitialValueProblem",
    "Kvaerno3",
    "Rodas4",
    "Ros34PW2",
    "StiffScanSchedule",
    "check_chord_newton_step",
    "execute_stiff_scan",
    "grid_time_at_index",
    "solve_event_stiff_ode",
    "solve_stiff_ode",
    "validate_stiff_schedule",
]
