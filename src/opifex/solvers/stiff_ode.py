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
  *BIT* 44(3), 489-502, §4), paired with stage-increment predictors in a :math:`z`-space
  simplified chord-Newton iteration (Hairer & Wanner 1996, §IV.8) differentiated implicitly
  via :func:`~opifex.core.solver.implicit.solve_custom_root_with_aux`.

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
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.math import safe_norm
from substrax.solver import combine_statuses, Status

from opifex.core.solver.implicit import (
    cast_inexact_pytree,
    dense_tangent_solve,
    infer_inexact_dtype,
    solve_custom_root_with_aux,
    TangentSolverFn,
)
from opifex.core.solver.integrate import FINAL_STATE, integrate, Snapshots
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution
from opifex.solvers._error_norm import validate_error_tolerances, weighted_rms_error_norm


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
    b_err: tuple[float, ...]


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
    # Hairer & Wanner (1996, §IV.7, p. 119): embedded 3rd-order solution is u_6, so
    # y_{n+1} - y_hat_{n+1} = k_6.
    b_err=(0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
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
    # Rang & Angermann (2005) embedded 2nd-order error weights (OrdinaryDiffEq.jl
    # ROS34PW2RodasTableau btilde).
    b_err=(0.2777499476479681, -1.4032398951759992, 1.7726301276675507, 0.5),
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
# Bounded z-space stage predictors (z_i = Y_i - y_k) for Kvaerno3 implicit stages:
# stage 1 starts at z = 0 (Y = y_k); stage 2 extrapolates linearly from (0, 0) and
# (c_1 = 2 * gamma, z_1) to c_2 = 1; stage 3 reuses z_2 (c_3 = c_2 = 1). Keeping
# predictors in z-space avoids O(h * lambda) blow-up on extremely stiff steps.
_KV_Z2_EXTRAP: Final[float] = 1.0 / (2.0 * _KV_GAMMA)
_KV_IMPLICIT_NODES: Final[tuple[float, float, float]] = (2.0 * _KV_GAMMA, 1.0, 1.0)
_KV_WEIGHTS: Final[tuple[float, float, float, float]] = (
    _KV_A41,
    _KV_A42,
    _KV_A43,
    _KV_GAMMA,
)
# Kværnø (2004, §4) ESDIRK3(2)4L[2]SA embedded 2nd-order error weights: stage 3 is the
# L-stable 2nd-order embedded method (a_31, a_32, gamma, 0), so b - b_hat = b - a_3
# (matches diffrax/_solver/kvaerno3.py:40 b_error = [a41 - a31, a42 - a32, a43 - gamma, gamma]).
_KV_ERR_WEIGHTS: Final[tuple[float, float, float, float]] = (
    _KV_A41 - _KV_A31,
    _KV_A42 - _KV_A32,
    _KV_A43 - _KV_GAMMA,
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
) -> tuple[jax.Array, jax.Array]:
    """Advance one Hairer-Wanner transformed Rosenbrock step and return ``(y_next, err_vec)``."""
    dtype = y_k.dtype
    t_dtype = t_curr.dtype
    dt_real = t_next - t_curr
    dt = dt_real.astype(dtype)
    dim = y_k.shape[0]
    f0, lin = jax.linearize(rhs_vec, t_curr, y_k)
    zero_t = jnp.zeros_like(t_curr)
    df_dt = lin(jnp.ones_like(t_curr), jnp.zeros_like(y_k))
    eye = jnp.eye(dim, dtype=dtype)
    jac = jax.vmap(lambda e: lin(zero_t, e), out_axes=-1)(eye)

    w_hw = eye / (dt * jnp.asarray(tableau.gamma, dtype=dtype)) - jac
    lu_piv = jsp_linalg.lu_factor(w_hw)

    ks: list[jax.Array] = [
        jsp_linalg.lu_solve(lu_piv, f0 + (dt * jnp.asarray(tableau.d_time[0], dtype=dtype)) * df_dt)
    ]
    for stage_idx in range(1, len(tableau.b_weights)):
        u_stage = y_k
        c_accum = jnp.zeros_like(y_k)
        for prev_idx in range(stage_idx):
            u_stage = (
                u_stage
                + jnp.asarray(tableau.a_rows[stage_idx][prev_idx], dtype=dtype) * ks[prev_idx]
            )
            c_accum = (
                c_accum
                + (jnp.asarray(tableau.c_rows[stage_idx][prev_idx], dtype=dtype) / dt)
                * ks[prev_idx]
            )
        node = tableau.nodes[stage_idx]
        t_stage = t_next if node == 1.0 else t_curr + jnp.asarray(node, dtype=t_dtype) * dt_real
        f_stage = rhs_vec(t_stage, u_stage)
        rhs_stage = (
            f_stage + (dt * jnp.asarray(tableau.d_time[stage_idx], dtype=dtype)) * df_dt + c_accum
        )
        ks.append(jsp_linalg.lu_solve(lu_piv, rhs_stage))

    y_next = y_k
    for stage_idx, weight in enumerate(tableau.b_weights):
        y_next = y_next + jnp.asarray(weight, dtype=dtype) * ks[stage_idx]
    err_vec = jnp.zeros_like(y_k)
    for stage_idx, e_weight in enumerate(tableau.b_err):
        if e_weight != 0.0:
            err_vec = err_vec + jnp.asarray(e_weight, dtype=dtype) * ks[stage_idx]
    return y_next, err_vec


# SciPy validate_tol floor (100 * eps; scipy/integrate/_ivp/common.py:47), Hairer & Wanner
# (1996, §IV.8, Radau5) Newton stopping safety factor (fnewt >= 10 * u / rtol), and CVODE /
# OrdinaryDiffEq.jl contraction-rate damping factor CRDOWN = 0.3 and CVLS_EPLIN = 0.05.
_SCIPY_TOL_EPS_FLOOR: Final[float] = 100.0
_RADAU_FNEWT_U_FACTOR: Final[float] = 10.0
_CVODE_CRDOWN: Final[float] = 0.3
CVLS_EPLIN: Final[float] = 0.05


@dataclass(frozen=True, slots=True)
class ChordNewtonConfig:
    """Static convergence configuration for :func:`solve_chord_newton_stage`.

    Defaults match Diffrax and OrdinaryDiffEq.jl (``max_iterations=10``,
    ``kappa=1e-2``).

    Attributes:
        max_iterations: Static maximum chord-Newton iterations per implicit stage.
            Unconverged stages propagate ``NaN`` tangents on the failing lane (isolated
            per lane under :func:`jax.vmap`), following
            :func:`~opifex.core.solver.implicit.solve_custom_root_with_aux`.
        rtol: Optional relative state tolerance (defaults to ``max(1e-6, 100 * eps)``,
            matching SciPy ``validate_tol``, ``scipy/integrate/_ivp/common.py:47-51``).
        atol: Optional absolute state tolerance (defaults to ``max(1e-8, 100 * eps)``;
            derived for unit-scale components from Hairer & Wanner (1996, §IV.8, p. 121)
            ``fnewt = max(10 * uround / rtol, min(0.03, rtol ** 0.5))`` (SciPy
            ``_ivp/radau.py:315``, ``_ivp/bdf.py:217``) so the unit-scale stopping
            threshold ``effective_kappa * atol >= 10 * u`` stays above ``real_dtype``
            roundoff; explicit ``atol`` values are never floored, matching SciPy
            ``validate_tol``, ``scipy/integrate/_ivp/common.py:57-58``).
        kappa: Hairer–Wanner contraction-rate stopping factor (default ``1e-2``).
    """

    max_iterations: int = 10
    rtol: float | None = None
    atol: float | None = None
    kappa: float = 1e-2

    def validate(self) -> None:
        """Validate iteration budget and tolerance bounds eagerly.

        Raises:
            ValueError: If ``max_iterations < 1``, ``rtol <= 0``, ``atol < 0``,
                or ``kappa <= 0``.
        """
        if self.max_iterations < 1:
            raise ValueError(f"newton_iterations must be at least 1, got {self.max_iterations}")
        if self.rtol is not None and self.rtol <= 0.0:
            raise ValueError(f"newton_rtol must be positive, got {self.rtol}")
        if self.atol is not None and self.atol < 0.0:
            raise ValueError(f"newton_atol must be non-negative, got {self.atol}")
        if self.kappa <= 0.0:
            raise ValueError(f"kappa must be positive, got {self.kappa}")

    def resolve_tolerances(self, real_dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        """Return ``(eff_rtol, eff_atol)`` with dtype-safe defaults and unfloored ``atol``."""
        eps = float(jnp.finfo(real_dtype).eps)
        floor = _SCIPY_TOL_EPS_FLOOR * eps
        eff_rtol = jnp.asarray(
            max(1e-6, floor) if self.rtol is None else self.rtol,
            dtype=real_dtype,
        )
        eff_atol = jnp.asarray(
            max(1e-8, floor) if self.atol is None else self.atol,
            dtype=real_dtype,
        )
        return eff_rtol, eff_atol

    def effective_kappa(self, real_dtype: jnp.dtype) -> jax.Array:
        """Return Radau5-floored stopping factor ``max(kappa, 10 * u / rtol)``."""
        rtol, _ = self.resolve_tolerances(real_dtype)
        unit_roundoff = jnp.asarray(0.5 * float(jnp.finfo(real_dtype).eps), dtype=real_dtype)
        return jnp.maximum(
            jnp.asarray(self.kappa, dtype=real_dtype),
            jnp.asarray(_RADAU_FNEWT_U_FACTOR, dtype=real_dtype) * unit_roundoff / rtol,
        )


def default_chord_newton_tolerances(
    real_dtype: jnp.dtype,
    newton_rtol: float | None,
    newton_atol: float | None,
) -> tuple[jax.Array, jax.Array]:
    """Return dtype-scaled ``(eff_rtol, eff_atol)`` for chord-Newton stage solves."""
    return ChordNewtonConfig(rtol=newton_rtol, atol=newton_atol).resolve_tolerances(real_dtype)


def _chord_newton_status(
    conv_f: jax.Array,
    div_f: jax.Array,
    lfail_f: jax.Array,
    nf_f: jax.Array,
) -> jax.Array:
    """Map chord-Newton stage termination flags onto a :class:`~substrax.solver.Status` code."""
    return jnp.where(
        nf_f,
        jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
        jnp.where(
            lfail_f,
            jnp.asarray(Status.LINEAR_SOLVE_FAILED, dtype=jnp.int32),
            jnp.where(
                div_f,
                jnp.asarray(Status.CONVERGENCE_FAILURE, dtype=jnp.int32),
                jnp.where(
                    conv_f,
                    jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
                    jnp.asarray(Status.MAX_ITERS, dtype=jnp.int32),
                ),
            ),
        ),
    )


def solve_chord_newton_stage(
    rhs_fn: Callable[[jax.Array], jax.Array],
    linear_solve_fn: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
    y_k: jax.Array,
    z_base: jax.Array,
    z_init: jax.Array,
    dt_diag: jax.Array,
    *,
    config: ChordNewtonConfig = ChordNewtonConfig(),
    tangent_solver: TangentSolverFn = dense_tangent_solve,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""Solve an implicit Runge-Kutta stage in :math:`z`-space via chord-Newton.

    Solves :math:`z = z_{\text{base}} + h \gamma f(y_k + z)` using a fixed-count
    :func:`jax.lax.scan` with :func:`jax.lax.cond` early stopping so converged stages
    skip redundant linear solves while differentiating implicitly via
    :func:`~opifex.core.solver.implicit.solve_custom_root_with_aux` so forward- and
    reverse-mode derivatives depend only on the stage fixed-point equation
    :math:`z - z_{\text{base}} - h \gamma f(y_k + z) = 0` and not on which chord-Newton
    iterations ran (including zero-residual equilibria). Termination follows Hairer &
    Wanner (1996, §IV.8, Eq. 8.19), CVODE, and OrdinaryDiffEq.jl: step norm
    :math:`d_k = \|\Delta z_k / (\text{atol} + \text{rtol}\max(|y_k|, |y_{k+1}|))\|_{\text{RMS}}`
    and contraction rate :math:`\theta_k = \max(0.3\,\theta_{k-1}, d_k / d_{k-1})` use the
    same iterate weights with the ``CRDOWN = 0.3`` floor, accepting when
    :math:`\frac{\theta_k}{1 - \theta_k} d_k \le \kappa` or when the update reaches the
    IEEE-754 fixed point ``z_curr + delta_z == z_curr`` with :math:`d_k \le 1`. Matching
    Diffrax, iteration 1 accepts only when the initial residual is zero or the update is
    already an IEEE-754 fixed point with weighted residual :math:`\le \kappa`, so a
    non-zero linear stage with ``max_iterations=1`` reports :attr:`Status.MAX_ITERS`
    despite an exact linear solve. Residuals with weighted RMS below ``0.05 * kappa``
    (CVODE ``CVLS_EPLIN``) skip subsequent linear solves.

    Args:
        rhs_fn: Implicit stage vector field ``y -> f_I(t_stage, y)``.
        linear_solve_fn: Linear solver mapping ``(residual, scale_curr, r_rms) -> delta_z``
            for ``(I - dt_diag * J) delta_z = residual``.
        y_k: Base state vector at the start of the step.
        z_base: Known lower-stage increment sum ``z_base`` for this stage.
        z_init: Initial guess for the stage increment ``z = Y - y_k``.
        dt_diag: Scalar step-size diagonal product ``h * a_ii``.
        config: Static :class:`ChordNewtonConfig` specifying iteration budget and tolerances.
        tangent_solver: Linear solver ``(lin_op, rhs) -> v`` passed to
            :func:`~opifex.core.solver.implicit.solve_custom_root_with_aux` for
            implicit differentiation of the converged stage (default
            :func:`~opifex.core.solver.implicit.dense_tangent_solve`).

    Returns:
        Tuple ``(z_stage, y_stage, stage_status)`` where ``y_stage = y_k + z_stage`` and
        ``stage_status`` is a traced ``int32`` :class:`~substrax.solver.Status` code.
    """
    real_dtype = jnp.finfo(y_k.dtype).dtype
    rtol, atol = config.resolve_tolerances(real_dtype)
    one_r, zero_r, two_r = (
        jnp.ones((), dtype=real_dtype),
        jnp.zeros((), dtype=real_dtype),
        jnp.asarray(2.0, dtype=real_dtype),
    )
    crdown = jnp.asarray(_CVODE_CRDOWN, dtype=real_dtype)
    kappa_r = config.effective_kappa(real_dtype)
    lin_skip_tol = jnp.asarray(CVLS_EPLIN, dtype=real_dtype) * kappa_r
    inf_r = jnp.asarray(jnp.inf, dtype=real_dtype)

    def _scan_step(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        iter_idx: jax.Array,
    ) -> tuple[
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        None,
    ]:
        _z_c, _d_p, _th_p, conv, div, lfail, nf = carry
        active = (~conv) & (~div) & (~lfail) & (~nf)
        is_first = iter_idx == jnp.int32(0)

        def _do_iter(
            state: tuple[
                jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
            ],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            z_curr, d_prev, theta_prev, _conv, _div, _lfail, _nf = state
            residual = (z_base + dt_diag * rhs_fn(y_k + z_curr)) - z_curr
            rhs_finite = jnp.all(jnp.isfinite(residual))
            safe_res = jnp.where(rhs_finite, residual, jnp.zeros_like(residual))
            scale_curr = atol + rtol * jnp.maximum(jnp.abs(y_k), jnp.abs(y_k + z_curr))
            res_ratio = jnp.abs(safe_res) / scale_curr
            r_rms = jnp.sqrt(jnp.mean(res_ratio * res_ratio)).astype(real_dtype)
            r_zero = jnp.all(safe_res == jnp.zeros((), dtype=safe_res.dtype))
            skip_lin = (~rhs_finite) | r_zero | ((~is_first) & (r_rms <= lin_skip_tol))
            delta_z = jax.lax.cond(
                skip_lin,
                lambda args: jnp.zeros_like(args[0]),
                lambda args: linear_solve_fn(args[0], args[1], args[2]),
                (safe_res, scale_curr, r_rms),
            )
            lin_ok = rhs_finite & jnp.all(jnp.isfinite(delta_z))
            safe_dz = jnp.where(lin_ok, delta_z, jnp.zeros_like(delta_z))
            z_cand = z_curr + safe_dz
            z_next = jnp.where(rhs_finite, z_cand, z_curr + residual)
            dz_ratio = jnp.abs(safe_dz) / scale_curr
            d_curr = jnp.sqrt(jnp.mean(dz_ratio * dz_ratio)).astype(real_dtype)
            at_fp_limit = jnp.all(z_cand == z_curr) & (d_curr <= one_r)

            theta_raw = jnp.where(
                d_prev > zero_r, d_curr / jnp.where(d_prev > zero_r, d_prev, one_r), inf_r
            )
            theta = jnp.where(is_first, theta_prev, jnp.maximum(crdown * theta_prev, theta_raw))
            contracting = theta < one_r
            eta = jnp.where(
                contracting, theta / jnp.where(contracting, one_r - theta, one_r), inf_r
            )
            conv_now = lin_ok & jnp.where(
                is_first,
                r_zero | (at_fp_limit & (r_rms <= kappa_r)),
                at_fp_limit | (contracting & (eta * d_curr <= kappa_r)),
            )
            div_now = lin_ok & (~is_first) & (~conv_now) & (theta > two_r)
            return (
                z_next,
                jnp.where(lin_ok, d_curr, d_prev),
                jnp.where(lin_ok, theta, theta_prev),
                conv_now,
                div_now,
                rhs_finite & (~lin_ok),
                ~rhs_finite,
            )

        return jax.lax.cond(active, _do_iter, lambda s: s, carry), None

    def _forward_solve(x0: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        false_b = jnp.asarray(False)
        init_carry = (x0, inf_r, one_r, false_b, false_b, false_b, false_b)
        final_carry, _ = jax.lax.scan(
            _scan_step, init_carry, jnp.arange(config.max_iterations, dtype=jnp.int32)
        )
        z_fin, _dp, _tp, conv_f, div_f, lfail_f, nf_f = final_carry
        return z_fin, _chord_newton_status(conv_f, div_f, lfail_f, nf_f), jnp.int32(0)

    z_stage, stage_status, _steps = solve_custom_root_with_aux(
        lambda z: z - (z_base + dt_diag * rhs_fn(y_k + z)),
        z_init,
        _forward_solve,
        tangent_solver,
    )
    return z_stage, y_k + z_stage, stage_status


def _kvaerno3_single_step(
    rhs_vec: Callable[[jax.Array, jax.Array], jax.Array],
    t_curr: jax.Array,
    t_next: jax.Array,
    y_k: jax.Array,
    newton_config: ChordNewtonConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance one Kværnø (2004) ESDIRK3(2)4L[2]SA step -> ``(y_next, status, err_vec)``."""
    dt_real = t_next - t_curr
    dim = y_k.shape[0]
    dtype = y_k.dtype
    dt = dt_real.astype(dtype)

    f1, lin_y = jax.linearize(lambda u: rhs_vec(t_curr, u), y_k)
    eye = jnp.eye(dim, dtype=dtype)
    jac = jax.vmap(lin_y, out_axes=-1)(eye)
    gamma_d = jnp.asarray(_KV_GAMMA, dtype=dtype)
    dt_gamma = dt * gamma_d
    lu_piv = jsp_linalg.lu_factor(eye - dt_gamma * jac)

    def _lu_solve(rhs: jax.Array, _scale: jax.Array, _r_rms: jax.Array) -> jax.Array:
        return jsp_linalg.lu_solve(lu_piv, rhs)

    step_status = jnp.asarray(Status.SUCCESS, dtype=jnp.int32)
    stage_ws: list[jax.Array] = [dt * f1]
    stage_zs: list[jax.Array] = []
    for imp_idx in range(3):
        z_base = jnp.zeros_like(y_k)
        for prev_idx in range(imp_idx + 1):
            z_base = (
                z_base + jnp.asarray(_KV_LOWER[imp_idx][prev_idx], dtype=dtype) * stage_ws[prev_idx]
            )
        if imp_idx == 0:
            z_init = jnp.zeros_like(y_k)
        elif imp_idx == 1:
            z_init = jnp.asarray(_KV_Z2_EXTRAP, dtype=dtype) * stage_zs[0]
        else:
            z_init = stage_zs[1]
        node = _KV_IMPLICIT_NODES[imp_idx]
        t_stage = (
            t_next if node == 1.0 else t_curr + jnp.asarray(node, dtype=t_curr.dtype) * dt_real
        )
        z_stage, _y_stage, stage_status = solve_chord_newton_stage(
            lambda u, ts=t_stage: rhs_vec(ts, u),
            _lu_solve,
            y_k,
            z_base,
            z_init,
            dt_gamma,
            config=newton_config,
        )
        step_status = combine_statuses(step_status, stage_status)
        stage_zs.append(z_stage)
        stage_ws.append((z_stage - z_base) / gamma_d)

    # Kvaerno3 is stiffly accurate (b == last row of A), so y_{k+1} = y_k + z_3 avoids
    # re-summing O(h * lambda) explicit stage derivatives; stage_ws[i] = dt * f_i.
    err_vec = jnp.zeros_like(y_k)
    for stage_idx, e_weight in enumerate(_KV_ERR_WEIGHTS):
        err_vec = err_vec + jnp.asarray(e_weight, dtype=dtype) * stage_ws[stage_idx]
    return y_k + stage_zs[-1], step_status, err_vec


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
    step_vec_fn: Callable[
        [jax.Array, jax.Array, jax.Array],
        tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array],
    ],
    *,
    dtype: jnp.dtype,
    schedule: StiffScanSchedule,
    error_tolerances: tuple[float, float] | None = None,
) -> Solution:
    """Shared scan driver bridging flat vector steps with optional embedded error norms.

    ``step_vec_fn(t_curr, t_next, y)`` returns either ``(y_next, status)`` or
    ``(y_next, status, err_vec)``. Time grids and ``max_error_norm`` always stay in
    ``jnp.finfo(dtype).dtype`` (real even when ``dtype`` is complex).
    """
    time_dtype = jnp.finfo(dtype).dtype
    y0_vec, unravel = ravel_pytree(cast_inexact_pytree(y0, dtype))
    t0 = jnp.asarray(t0_val, dtype=time_dtype)
    t1 = jnp.asarray(t1_val, dtype=time_dtype)

    def advance(state: dict[str, jax.Array], index: jax.Array) -> dict[str, jax.Array]:
        """Advance state across global grid step ``index``."""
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
        step_result = step_vec_fn(t_curr, t_next, state["y"])
        if len(step_result) == 2:
            y_next, step_status = step_result
            err_vec: jax.Array | None = None
        else:
            y_next, step_status, err_vec = step_result
        next_status = combine_statuses(state["status"], step_status)
        if error_tolerances is None:
            return {"y": y_next, "t": t_next, "status": next_status}
        if err_vec is None:
            msg = "step_vec_fn must return (y_next, status, err_vec) when error_tolerances is set."
            raise ValueError(msg)
        err_rtol, err_atol = error_tolerances
        step_err = weighted_rms_error_norm(
            err_vec, state["y"], y_next, rtol=err_rtol, atol=err_atol
        )
        return {
            "y": y_next,
            "t": t_next,
            "status": next_status,
            "max_error_norm": jnp.maximum(state["max_error_norm"], step_err),
        }

    init_state: dict[str, jax.Array] = {
        "y": y0_vec,
        "t": t0,
        "status": jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
    }
    if error_tolerances is not None:
        init_state["max_error_norm"] = jnp.asarray(0.0, dtype=time_dtype)

    saved = integrate(
        advance,
        init_state,
        num_steps=schedule.num_steps,
        save=schedule.save,
        checkpoint=schedule.checkpoint,
    )
    saved_y_tree = jax.vmap(unravel)(saved["y"])
    finite_ok = jnp.all(jnp.isfinite(saved["y"])) & jnp.all(jnp.isfinite(saved["t"]))
    finite_status = jnp.where(
        finite_ok,
        jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
        jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
    )
    status = combine_statuses(finite_status, saved["status"][-1])
    stats: dict[str, jax.Array] = {"num_steps": jnp.asarray(schedule.num_steps, dtype=jnp.int32)}
    if error_tolerances is not None:
        stats["max_error_norm"] = jax.lax.stop_gradient(saved["max_error_norm"][-1])
    return Solution(
        fields={"y": saved_y_tree, "t": saved["t"]},
        metrics={"final_norm": safe_norm(saved["y"][-1])},
        status=status,
        stats=stats,
    )


def _execute_stiff_integration(  # mirrors stiff ODE solver options
    problem: InitialValueProblem,
    step_fn: Callable[
        [Callable[[jax.Array, jax.Array], jax.Array], jax.Array, jax.Array, jax.Array],
        tuple[jax.Array, jax.Array, jax.Array],
    ],
    *,
    num_steps: int,
    grid: GridKind,
    geometric_ratio: float,
    save: Snapshots,
    checkpoint: bool,
    error_tolerances: tuple[float, float] | None = None,
) -> Solution:
    """Delegate stiff IVP stepping to :func:`execute_stiff_scan`."""
    dtype = infer_inexact_dtype(problem.y0, problem.t0, problem.t1, problem.args)
    _, unravel = ravel_pytree(cast_inexact_pytree(problem.y0, dtype))

    def rhs_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
        """Evaluate flattened ODE vector field at ``(tau, u_vec)``."""
        dy_tree = problem.vector_field(tau, unravel(u_vec), problem.args)
        dy_flat, _ = ravel_pytree(dy_tree)
        return dy_flat.astype(dtype)

    return execute_stiff_scan(
        problem.y0,
        problem.t0,
        problem.t1,
        lambda t_c, t_n, y_k: step_fn(rhs_vec, t_c, t_n, y_k),
        dtype=dtype,
        schedule=StiffScanSchedule(
            num_steps=num_steps,
            grid=grid,
            geometric_ratio=geometric_ratio,
            save=save,
            checkpoint=checkpoint,
        ),
        error_tolerances=error_tolerances,
    )


class _RosenbrockMethodBase(Method[InitialValueProblem]):
    """Shared base configuration and execution path for fixed-grid Rosenbrock-Wanner methods.

    Fixed-grid integration performs no adaptive step-size or accuracy control. When both
    ``rtol`` and ``atol`` are provided, each step evaluates its embedded local error
    estimate and reports the running maximum Hairer-Wanner weighted RMS norm in
    ``Solution.stats["max_error_norm"]`` (following SUNDIALS ARKODE ``ARK_ACCUMERROR_MAX``)
    behind ``jax.lax.stop_gradient``. When both are ``None`` (the default), no error norm
    is computed and ``stats`` omits ``"max_error_norm"``.
    """

    num_steps: int = struct.field(pytree_node=False, default=128)
    grid: GridKind = struct.field(pytree_node=False, default="uniform")
    geometric_ratio: float = struct.field(pytree_node=False, default=1e6)
    save: Snapshots = struct.field(pytree_node=False, default=FINAL_STATE)
    checkpoint: bool = struct.field(pytree_node=False, default=True)
    rtol: float | None = struct.field(pytree_node=False, default=None)
    atol: float | None = struct.field(pytree_node=False, default=None)

    def _solve_with_tableau(
        self,
        problem: InitialValueProblem,
        tableau: _RosenbrockTableau,
    ) -> Solution:
        """Validate static grid parameters and integrate ``problem`` with ``tableau``."""
        validate_stiff_schedule(self.num_steps, self.grid, self.geometric_ratio)
        error_tols = validate_error_tolerances(self.rtol, self.atol)
        ok_status = jnp.asarray(Status.SUCCESS, dtype=jnp.int32)

        def step_fn(
            rhs_vec: Callable[[jax.Array, jax.Array], jax.Array],
            t_curr: jax.Array,
            t_next: jax.Array,
            y_k: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Advance one Rosenbrock step using ``tableau``."""
            y_next, err_vec = _rosenbrock_single_step(rhs_vec, t_curr, t_next, y_k, tableau)
            return y_next, ok_status, err_vec

        return _execute_stiff_integration(
            problem,
            step_fn,
            num_steps=self.num_steps,
            grid=self.grid,
            geometric_ratio=self.geometric_ratio,
            save=self.save,
            checkpoint=self.checkpoint,
            error_tolerances=error_tols,
        )


class Rodas4(_RosenbrockMethodBase):
    r"""Hairer & Wanner (1996) 6-stage, 4th-order L-stable stiffly accurate Rosenbrock solver.

    Attributes:
        num_steps: Static number of time steps across :math:`[t_0, t_1]`.
        grid: Step spacing schedule, ``"uniform"`` or ``"geometric"``.
        geometric_ratio: Ratio parameter :math:`R > 0` for ``grid="geometric"``.
        save: Trajectory snapshot schedule passed to :func:`~opifex.core.solver.integrate`.
        checkpoint: Rematerialize each step in reverse-mode AD.
        rtol: Optional relative tolerance for embedded error norm reporting (must be paired
            with ``atol``; ``None`` disables error norm computation).
        atol: Optional absolute tolerance for embedded error norm reporting (must be paired
            with ``rtol``; ``None`` disables error norm computation).
    """

    def solve(self, problem: InitialValueProblem) -> Solution:
        """Integrate ``problem`` with the 6-stage, 4th-order ``Rodas4`` method.

        Args:
            problem: Stiff initial-value problem instance.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics={"final_norm": ...}``,
            traced ``status``, and ``stats={"num_steps": ...}`` (plus ``"max_error_norm"``
            when ``rtol`` and ``atol`` are set).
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
        rtol: Optional relative tolerance for embedded error norm reporting (must be paired
            with ``atol``; ``None`` disables error norm computation).
        atol: Optional absolute tolerance for embedded error norm reporting (must be paired
            with ``rtol``; ``None`` disables error norm computation).
    """

    def solve(self, problem: InitialValueProblem) -> Solution:
        """Integrate ``problem`` with the 4-stage, 3rd-order ``Ros34PW2`` W-method.

        Args:
            problem: Stiff initial-value problem instance.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics={"final_norm": ...}``,
            traced ``status``, and ``stats={"num_steps": ...}`` (plus ``"max_error_norm"``
            when ``rtol`` and ``atol`` are set).
        """
        return self._solve_with_tableau(problem, _ROS34PW2_TABLEAU)


class Kvaerno3(Method[InitialValueProblem]):
    r"""Kværnø (2004) 4-stage, 3rd-order A-L stable stiffly accurate ESDIRK solver.

    Combines the ESDIRK3(2)4L[2]SA Butcher tableau of Kværnø (2004, §4) with
    stage-increment predictors and :math:`z`-space simplified chord-Newton iterations
    (Hairer & Wanner 1996, §IV.8) differentiated implicitly via
    :func:`~opifex.core.solver.implicit.solve_custom_root_with_aux`. Default
    ``newton_iterations=10`` matches Diffrax and OrdinaryDiffEq.jl; matching Diffrax,
    iteration 1 accepts only zero-residual or IEEE-754 fixed-point stages so a non-zero
    linear stage with ``newton_iterations=1`` reports :attr:`Status.MAX_ITERS`.
    Fixed-grid integration performs no adaptive step-size or accuracy control; when
    ``rtol`` and ``atol`` are set, the running maximum Hairer-Wanner weighted RMS
    embedded error norm is reported in ``Solution.stats["max_error_norm"]`` behind
    ``jax.lax.stop_gradient``.

    Attributes:
        num_steps: Static number of time steps across :math:`[t_0, t_1]`.
        newton_iterations: Static maximum :math:`z`-space chord-Newton iterations per
            implicit stage reusing the step's LU factorization (default ``10``).
            Unconverged stages propagate ``NaN`` tangents on the failing lane (isolated
            per lane under :func:`jax.vmap`), following
            :func:`~opifex.core.solver.implicit.solve_custom_root_with_aux`.
        newton_rtol: Optional relative state tolerance for stage convergence (defaults to
            ``max(1e-6, 100 * eps)``, matching SciPy ``validate_tol``).
        newton_atol: Optional absolute state tolerance for stage convergence (defaults to
            ``max(1e-8, 100 * eps)`` so ``effective_kappa * atol >= 10 * u`` stays
            reachable in ``float32``; explicit values are never floored).
        grid: Step spacing schedule, ``"uniform"`` or ``"geometric"``.
        geometric_ratio: Ratio parameter :math:`R > 0` for ``grid="geometric"``.
        save: Trajectory snapshot schedule passed to :func:`~opifex.core.solver.integrate`.
        checkpoint: Rematerialize each step in reverse-mode AD.
        rtol: Optional relative tolerance for embedded error norm reporting (must be paired
            with ``atol``; ``None`` disables error norm computation).
        atol: Optional absolute tolerance for embedded error norm reporting (must be paired
            with ``rtol``; ``None`` disables error norm computation).
    """

    num_steps: int = struct.field(pytree_node=False, default=128)
    newton_iterations: int = struct.field(pytree_node=False, default=10)
    newton_rtol: float | None = struct.field(pytree_node=False, default=None)
    newton_atol: float | None = struct.field(pytree_node=False, default=None)
    grid: GridKind = struct.field(pytree_node=False, default="uniform")
    geometric_ratio: float = struct.field(pytree_node=False, default=1e6)
    save: Snapshots = struct.field(pytree_node=False, default=FINAL_STATE)
    checkpoint: bool = struct.field(pytree_node=False, default=True)
    rtol: float | None = struct.field(pytree_node=False, default=None)
    atol: float | None = struct.field(pytree_node=False, default=None)

    def solve(self, problem: InitialValueProblem) -> Solution:
        """Integrate ``problem`` with Kværnø's 4-stage ESDIRK3(2)4L[2]SA method.

        Args:
            problem: Stiff initial-value problem instance.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics={"final_norm": ...}``,
            traced ``status``, and ``stats={"num_steps": ...}`` (plus ``"max_error_norm"``
            when ``rtol`` and ``atol`` are set).
        """
        newton_cfg = ChordNewtonConfig(
            max_iterations=self.newton_iterations,
            rtol=self.newton_rtol,
            atol=self.newton_atol,
        )
        newton_cfg.validate()
        validate_stiff_schedule(self.num_steps, self.grid, self.geometric_ratio)
        error_tols = validate_error_tolerances(self.rtol, self.atol)

        def step_fn(
            rhs_vec: Callable[[jax.Array, jax.Array], jax.Array],
            t_curr: jax.Array,
            t_next: jax.Array,
            y_k: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            """Advance one Kvaerno3 step with z-space chord-Newton verification."""
            return _kvaerno3_single_step(rhs_vec, t_curr, t_next, y_k, newton_cfg)

        return _execute_stiff_integration(
            problem,
            step_fn,
            num_steps=self.num_steps,
            grid=self.grid,
            geometric_ratio=self.geometric_ratio,
            save=self.save,
            checkpoint=self.checkpoint,
            error_tolerances=error_tols,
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
        tuple[jax.Array, jax.Array, jax.Array],
    ],
    int,
    GridKind,
    float,
    bool,
    tuple[float, float] | None,
]:
    """Validate stiff method and return ``(step_fn, num_steps, grid, ratio, ckpt, error_tols)``."""
    ok_status = jnp.asarray(Status.SUCCESS, dtype=jnp.int32)
    if isinstance(method, Rodas4):
        validate_stiff_schedule(method.num_steps, method.grid, method.geometric_ratio)
        error_tols = validate_error_tolerances(method.rtol, method.atol)

        def _rodas4_step(
            rhs: Callable[[jax.Array, jax.Array], jax.Array],
            t_c: jax.Array,
            t_n: jax.Array,
            y_k: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            y_next, err_vec = _rosenbrock_single_step(rhs, t_c, t_n, y_k, _RODAS4_TABLEAU)
            return y_next, ok_status, err_vec

        return (
            _rodas4_step,
            method.num_steps,
            method.grid,
            method.geometric_ratio,
            method.checkpoint,
            error_tols,
        )
    if isinstance(method, Ros34PW2):
        validate_stiff_schedule(method.num_steps, method.grid, method.geometric_ratio)
        error_tols = validate_error_tolerances(method.rtol, method.atol)

        def _ros34_step(
            rhs: Callable[[jax.Array, jax.Array], jax.Array],
            t_c: jax.Array,
            t_n: jax.Array,
            y_k: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            y_next, err_vec = _rosenbrock_single_step(rhs, t_c, t_n, y_k, _ROS34PW2_TABLEAU)
            return y_next, ok_status, err_vec

        return (
            _ros34_step,
            method.num_steps,
            method.grid,
            method.geometric_ratio,
            method.checkpoint,
            error_tols,
        )
    if isinstance(method, Kvaerno3):
        newton_cfg = ChordNewtonConfig(
            max_iterations=method.newton_iterations,
            rtol=method.newton_rtol,
            atol=method.newton_atol,
        )
        newton_cfg.validate()
        validate_stiff_schedule(method.num_steps, method.grid, method.geometric_ratio)
        error_tols = validate_error_tolerances(method.rtol, method.atol)
        return (
            lambda rhs, t_c, t_n, y_k: _kvaerno3_single_step(rhs, t_c, t_n, y_k, newton_cfg),
            method.num_steps,
            method.grid,
            method.geometric_ratio,
            method.checkpoint,
            error_tols,
        )
    msg = f"method must be Rodas4, Ros34PW2, or Kvaerno3; got {type(method).__name__}"
    raise TypeError(msg)


def _pack_event_schedule(
    events: EventSchedule | None,
    *,
    state_dim: int,
    dtype: jnp.dtype,
    time_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, bool]:
    """Flatten optional :class:`EventSchedule` into times, deltas, and tie-order flag."""
    if events is None:
        return (
            jnp.zeros((0,), dtype=time_dtype),
            jnp.zeros((0, state_dim), dtype=dtype),
            True,
        )
    evt_times = jnp.asarray(events.event_times, dtype=time_dtype)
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
    save_deltas = jnp.zeros((num_saves, state_dim), dtype=evt_deltas.dtype)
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
    step_status: jax.Array,
) -> jax.Array:
    """Compute traced solver status for monotonicity, ``>= t0``, finiteness, and stage solves."""
    save_monotone = (
        jnp.all(save_ts[1:] >= save_ts[:-1]) if save_ts.shape[0] > 1 else jnp.array(True)
    )
    evt_monotone = jnp.all(evt_ts[1:] >= evt_ts[:-1]) if evt_ts.shape[0] > 1 else jnp.array(True)
    times_after_t0 = jnp.all(save_ts >= t0) & (
        jnp.all(evt_ts >= t0) if evt_ts.shape[0] > 0 else jnp.array(True)
    )
    times_valid = save_monotone & evt_monotone & times_after_t0
    finite_ok = jnp.all(jnp.isfinite(saved_y_vec)) & jnp.all(jnp.isfinite(save_ts))
    order_status = jnp.where(
        times_valid,
        jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
        jnp.asarray(Status.INITIAL_FAILURE, dtype=jnp.int32),
    )
    finite_status = jnp.where(
        finite_ok,
        jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
        jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
    )
    return combine_statuses(order_status, combine_statuses(finite_status, step_status))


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
    step_fn, steps_per_segment, grid, geometric_ratio, checkpoint, error_tols = (
        _resolve_event_method(method)
    )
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
    time_dtype = jnp.finfo(dtype).dtype
    y0_vec, unravel = ravel_pytree(cast_inexact_pytree(y0, dtype))
    t0_arr = jnp.asarray(t0, dtype=time_dtype)
    save_ts_arr = save_ts_raw.astype(time_dtype)
    evt_ts, evt_deltas, apply_before_save = _pack_event_schedule(
        events, state_dim=int(y0_vec.shape[0]), dtype=dtype, time_dtype=time_dtype
    )
    sorted_times, sorted_deltas, save_positions = _merge_event_knots(
        save_ts_arr, evt_ts, evt_deltas, apply_before_save=apply_before_save
    )

    def rhs_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
        """Evaluate flattened ODE vector field at ``(tau, u_vec)``."""
        dy_flat, _ = ravel_pytree(vector_field(tau, unravel(u_vec), args))
        return dy_flat.astype(dtype)

    zero_t = jnp.asarray(0.0, dtype=time_dtype)
    substep_indices = jnp.arange(steps_per_segment, dtype=jnp.int32)
    dummy_dt = jnp.asarray(1.0e-6, dtype=time_dtype)
    zero_steps = jnp.asarray(0, dtype=jnp.int32)
    seg_steps = jnp.asarray(steps_per_segment, dtype=jnp.int32)

    ok_status = jnp.asarray(Status.SUCCESS, dtype=jnp.int32)

    def _segment_step(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        knot: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        """Advance across one knot interval, skipping zero-span knots via ``lax.cond``."""
        y_curr, t_curr, run_status, max_err_curr = carry
        t_target, delta = knot
        has_span = (t_target - t_curr) > zero_t
        safe_t_target = jnp.where(has_span, t_target, t_curr + dummy_dt)

        def _integrate_span(
            operands: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            y_init, t_start, t_end, err_init = operands

            def _one_substep(
                sub_carry: tuple[jax.Array, jax.Array, jax.Array],
                idx: jax.Array,
            ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
                y_k, sub_status, err_k = sub_carry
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
                y_next, st, err_vec = step_fn(rhs_vec, t_c, t_n, y_k)
                next_sub_status = combine_statuses(sub_status, st)
                if error_tols is None:
                    return (y_next, next_sub_status, err_k), None
                step_err = weighted_rms_error_norm(
                    err_vec, y_k, y_next, rtol=error_tols[0], atol=error_tols[1]
                )
                return (y_next, next_sub_status, jnp.maximum(err_k, step_err)), None

            substep_kernel = jax.checkpoint(_one_substep) if checkpoint else _one_substep
            (y_integrated, seg_status, err_integrated), _ = jax.lax.scan(
                substep_kernel, (y_init, ok_status, err_init), substep_indices
            )
            return y_integrated, seg_status, err_integrated

        y_advanced, seg_status, max_err_next = jax.lax.cond(
            has_span,
            _integrate_span,
            lambda operands: (operands[0], ok_status, operands[3]),
            (y_curr, t_curr, safe_t_target, max_err_curr),
        )
        y_after = y_advanced + delta
        active_steps = jnp.where(has_span, seg_steps, zero_steps)
        next_status = combine_statuses(run_status, seg_status)
        return (y_after, jnp.where(has_span, t_target, t_curr), next_status, max_err_next), (
            y_after,
            active_steps,
        )

    (_, _, run_status, max_error_norm), (knot_states, active_steps) = jax.lax.scan(
        _segment_step, (y0_vec, t0_arr, ok_status, zero_t), (sorted_times, sorted_deltas)
    )
    saved_y_vec = knot_states[save_positions]
    status = _event_schedule_status(t0_arr, save_ts_arr, evt_ts, saved_y_vec, run_status)
    stats: dict[str, jax.Array] = {
        "num_steps": jnp.sum(active_steps, dtype=jnp.int32),
        "num_segments": jnp.asarray(int(sorted_times.shape[0]), dtype=jnp.int32),
    }
    if error_tols is not None:
        stats["max_error_norm"] = jax.lax.stop_gradient(max_error_norm)
    return Solution(
        fields={"y": jax.vmap(unravel)(saved_y_vec), "t": save_ts_arr},
        metrics={"final_norm": safe_norm(saved_y_vec[-1])},
        status=status,
        stats=stats,
    )


__all__ = [
    "CVLS_EPLIN",
    "ChordNewtonConfig",
    "EventSchedule",
    "GridKind",
    "InitialValueProblem",
    "Kvaerno3",
    "Rodas4",
    "Ros34PW2",
    "StiffScanSchedule",
    "default_chord_newton_tolerances",
    "execute_stiff_scan",
    "grid_time_at_index",
    "solve_chord_newton_stage",
    "solve_event_stiff_ode",
    "solve_stiff_ode",
    "validate_stiff_schedule",
]
