r"""Tableau-driven IMEX Additive Runge-Kutta (ARK) solvers with compensated state carry.

Integrates partitioned stiff/non-stiff initial-value problems

.. math::

    \frac{\mathrm{d}y}{\mathrm{d}t} = f_E(t, y, \theta) + f_I(t, y, \theta),
    \quad y(t_0) = y_0, \quad t \in [t_0, t_1]

entirely in JAX on top of :func:`opifex.core.solver.integrate` (:func:`jax.lax.scan` +
per-step :func:`jax.checkpoint` discretize-then-optimize reverse-mode AD).

Four published stiffly accurate, L-stable (:math:`R_I(\infty) = 0`) IMEX-ARK schemes
are provided from their exact published Butcher tableaux:

* :class:`ARS343` — Ascher, Ruuth & Spiteri (1997, §2.8) 4-stage, 3rd-order SDIRK-IMEX
  scheme (3 implicit stages, skips :math:`f_I(t_n, y_n)` because column 0 of :math:`A^I`
  is identically zero).
* :class:`KenCarp3` — Kennedy & Carpenter (2003, Table C.1) ``ARK3(2)4L[2]SA`` 4-stage,
  3rd-order (implicit stage order 2) ESDIRK-IMEX scheme.
* :class:`KenCarp4` — Kennedy & Carpenter (2003, Table C.2) ``ARK4(3)6L[2]SA`` 6-stage,
  4th-order (implicit stage order 2) ESDIRK-IMEX scheme (:math:`\gamma = 1/4`).
* :class:`SIL3` — Whitaker & Kar (2013) 4-stage FSAL EDIRK-IMEX scheme (3rd-order for
  linear autonomous explicit terms, 2nd-order nonlinear; distinct implicit diagonals
  :math:`(0, \tfrac{1}{6}, \tfrac{1}{3}, \tfrac{1}{4})`).

Implicit stages are solved in dimensionless :math:`f_I`-space using simplified chord-Newton
iterations reusing a single step Jacobian (and single LU factorization for shared-diagonal
schemes). Stage increments are accumulated before adding to :math:`y_n`, and steps update
state with Neumaier (1974) compensated summation ``(y, c)`` so small updates never stall
in ``float32``.

References:
    * Ascher, U. M., Ruuth, S. J., & Spiteri, R. J. (1997). "Implicit-explicit
      Runge-Kutta methods for time-dependent partial differential equations."
      *Appl. Numer. Math.* 25(2-3), 151-167 (§2.8).
    * Kennedy, C. A., & Carpenter, M. H. (2003). "Additive Runge-Kutta schemes for
      convection-diffusion-reaction equations." *Appl. Numer. Math.* 44(1-2), 139-181.
    * Whitaker, J. S., & Kar, S. K. (2013). "Implicit-explicit Runge-Kutta methods for
      fast-slow wave problems." *Mon. Wea. Rev.* 141(10), 3426-3434.
    * Neumaier, A. (1974). "Rundungsfehleranalyse einiger Verfahren zur Summation
      endlicher Summen." *Z. Angew. Math. Mech.* 54(1), 39-51.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final, TYPE_CHECKING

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
from opifex.solvers.stiff_ode import _grid_time_at_index, _validate_stiff_schedule, GridKind


if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True, slots=True, kw_only=True)
class ImexArkTableau:
    """Immutable Additive Runge-Kutta (IMEX) Butcher tableau.

    Attributes:
        name: Canonical tableau identifier.
        a_explicit: Strictly lower-triangular explicit stage weights ``a^E_{i, j<i}``.
        a_implicit: Strictly lower-triangular implicit stage weights ``a^I_{i, j<i}``.
        diag_implicit: Implicit diagonal entries ``a^I_{i, i}`` (length ``s``).
        b_explicit: Final step explicit weights ``b^E`` (length ``s``).
        b_implicit: Final step implicit weights ``b^I`` (length ``s``).
        c_nodes: Stage abscissae ``c`` (length ``s``).
        explicit_first_stage: ``True`` if stage 0 evaluates ``f_I(t_n, y_n)`` (ESDIRK/EDIRK);
            ``False`` if column 0 of ``A^I`` is identically zero (SDIRK, e.g. ARS343).
    """

    name: str
    a_explicit: tuple[tuple[float, ...], ...]
    a_implicit: tuple[tuple[float, ...], ...]
    diag_implicit: tuple[float, ...]
    b_explicit: tuple[float, ...]
    b_implicit: tuple[float, ...]
    c_nodes: tuple[float, ...]
    explicit_first_stage: bool


def _build_ars343_tableau() -> ImexArkTableau:
    """Construct exact float64 Ascher-Ruuth-Spiteri (1997, §2.8) ARS(3,4,3) tableau."""
    gamma = 0.43586652150845899941601945
    for _ in range(10):
        gamma -= (6.0 * gamma**3 - 18.0 * gamma**2 + 9.0 * gamma - 1.0) / (
            18.0 * gamma**2 - 36.0 * gamma + 9.0
        )
    b1 = -1.5 * gamma**2 + 4.0 * gamma - 0.25
    b2 = 1.5 * gamma**2 - 5.0 * gamma + 1.25
    quad_a = 1.5 * gamma + 0.5
    quad_b = -1.0 / (6.0 * gamma)
    quad_c = b2 / (24.0 * gamma**2)
    alpha = (-quad_b + math.sqrt(quad_b**2 - 4.0 * quad_a * quad_c)) / (2.0 * quad_a)
    a42 = alpha
    a43 = alpha
    a31 = (
        (1.0 - 4.5 * gamma + 1.5 * gamma**2) * a42
        + (2.75 - 10.5 * gamma + 3.75 * gamma**2) * a43
        - 3.5
        + 13.0 * gamma
        - 4.5 * gamma**2
    )
    a32 = (
        (-1.0 + 4.5 * gamma - 1.5 * gamma**2) * a42
        + (-2.75 + 10.5 * gamma - 3.75 * gamma**2) * a43
        + 4.0
        - 12.5 * gamma
        + 4.5 * gamma**2
    )
    a41 = 1.0 - a42 - a43
    return ImexArkTableau(
        name="ARS343",
        a_explicit=((), (gamma,), (a31, a32), (a41, a42, a43)),
        a_implicit=((), (0.0,), (0.0, 0.5 * (1.0 - gamma)), (0.0, b1, b2)),
        diag_implicit=(0.0, gamma, gamma, gamma),
        b_explicit=(0.0, b1, b2, gamma),
        b_implicit=(0.0, b1, b2, gamma),
        c_nodes=(0.0, gamma, 0.5 * (1.0 + gamma), 1.0),
        explicit_first_stage=False,
    )


_ARS343_TABLEAU: Final[ImexArkTableau] = _build_ars343_tableau()

_KC3_GAMMA: Final[float] = 1767732205903.0 / 4055673282236.0
_KC3_B: Final[tuple[float, ...]] = (
    1471266399579.0 / 7840856788654.0,
    -4482444167858.0 / 7529755066697.0,
    11266239266428.0 / 11593286722821.0,
    _KC3_GAMMA,
)
_KENCARP3_TABLEAU: Final[ImexArkTableau] = ImexArkTableau(
    name="KenCarp3",
    a_explicit=(
        (),
        (2.0 * _KC3_GAMMA,),
        (5535828885825.0 / 10492691773637.0, 788022342437.0 / 10882634858940.0),
        (
            6485989280629.0 / 16251701735622.0,
            -4246266847089.0 / 9704473918619.0,
            10755448449292.0 / 10357097424841.0,
        ),
    ),
    a_implicit=(
        (),
        (_KC3_GAMMA,),
        (2746238789719.0 / 10658868560708.0, -640167445237.0 / 6845629431997.0),
        _KC3_B[:3],
    ),
    diag_implicit=(0.0, _KC3_GAMMA, _KC3_GAMMA, _KC3_GAMMA),
    b_explicit=_KC3_B,
    b_implicit=_KC3_B,
    c_nodes=(0.0, 2.0 * _KC3_GAMMA, 0.6, 1.0),
    explicit_first_stage=True,
)

_KC4_B: Final[tuple[float, ...]] = (
    82889.0 / 524892.0,
    0.0,
    15625.0 / 83664.0,
    69875.0 / 102672.0,
    -2260.0 / 8211.0,
    0.25,
)
_KENCARP4_TABLEAU: Final[ImexArkTableau] = ImexArkTableau(
    name="KenCarp4",
    a_explicit=(
        (),
        (0.5,),
        (13861.0 / 62500.0, 6889.0 / 62500.0),
        (
            -116923316275.0 / 2393684061468.0,
            -2731218467317.0 / 15368042101831.0,
            9408046702089.0 / 11113171139209.0,
        ),
        (
            -451086348788.0 / 2902428689909.0,
            -2682348792572.0 / 7519795681897.0,
            12662868775082.0 / 11960479115383.0,
            3355817975965.0 / 11060851509271.0,
        ),
        (
            647845179188.0 / 3216320057751.0,
            73281519250.0 / 8382639484533.0,
            552539513391.0 / 3454668386233.0,
            3354512671639.0 / 8306763924573.0,
            4040.0 / 17871.0,
        ),
    ),
    a_implicit=(
        (),
        (0.25,),
        (8611.0 / 62500.0, -1743.0 / 31250.0),
        (5012029.0 / 34652500.0, -654441.0 / 2922500.0, 174375.0 / 388108.0),
        (
            15267082809.0 / 155376265600.0,
            -71443401.0 / 120774400.0,
            730878875.0 / 902184768.0,
            2285395.0 / 8070912.0,
        ),
        _KC4_B[:5],
    ),
    diag_implicit=(0.0, 0.25, 0.25, 0.25, 0.25, 0.25),
    b_explicit=_KC4_B,
    b_implicit=_KC4_B,
    c_nodes=(0.0, 0.5, 83.0 / 250.0, 31.0 / 50.0, 17.0 / 20.0, 1.0),
    explicit_first_stage=True,
)

_SIL3_TABLEAU: Final[ImexArkTableau] = ImexArkTableau(
    name="SIL3",
    a_explicit=(
        (),
        (1.0 / 3.0,),
        (1.0 / 6.0, 0.5),
        (0.5, -0.5, 1.0),
    ),
    a_implicit=(
        (),
        (1.0 / 6.0,),
        (1.0 / 3.0, 0.0),
        (3.0 / 8.0, 0.0, 3.0 / 8.0),
    ),
    diag_implicit=(0.0, 1.0 / 6.0, 1.0 / 3.0, 0.25),
    b_explicit=(0.5, -0.5, 1.0, 0.0),
    b_implicit=(3.0 / 8.0, 0.0, 3.0 / 8.0, 0.25),
    c_nodes=(0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0),
    explicit_first_stage=True,
)


class SplitInitialValueProblem(Problem):
    r"""Partitioned ODE initial-value problem :math:`y' = f_E(t, y, \theta) + f_I(t, y, \theta)`.

    Attributes:
        explicit_field: Non-stiff explicit vector field ``f_E(t, y, args) -> dy_dt``.
        implicit_field: Stiff implicit vector field ``f_I(t, y, args) -> dy_dt``.
        y0: Initial state pytree at ``t0``.
        t0: Scalar initial time.
        t1: Scalar final time.
        args: Optional dynamic parameter pytree passed as the third argument of both fields.
    """

    explicit_field: Callable[[jax.Array, Any, Any], Any] = struct.field(pytree_node=False)
    implicit_field: Callable[[jax.Array, Any, Any], Any] = struct.field(pytree_node=False)
    y0: Any
    t0: jax.Array | float
    t1: jax.Array | float
    args: Any = None


def _neumaier_add(
    total: jax.Array,
    comp: jax.Array,
    increment: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Neumaier (1974) compensated summation ``(total + increment, updated_comp)``."""
    next_total = total + increment
    next_comp = comp + jnp.where(
        jnp.abs(total) >= jnp.abs(increment),
        (total - next_total) + increment,
        (increment - next_total) + total,
    )
    return next_total, next_comp


def _imex_stage_increment(
    explicit_vec: Callable[[jax.Array, jax.Array], jax.Array],
    implicit_vec: Callable[[jax.Array, jax.Array], jax.Array],
    t_curr: jax.Array,
    t_next: jax.Array,
    y_k: jax.Array,
    *,
    tableau: ImexArkTableau,
    newton_iterations: int,
) -> jax.Array:
    """Compute one increment-space IMEX-ARK step delta ``y_{n+1} - y_n``."""
    dt = (t_next - t_curr).astype(y_k.dtype)
    t_dtype = t_curr.dtype
    dtype = y_k.dtype
    dim = y_k.shape[0]
    eye = jnp.eye(dim, dtype=dtype)
    zero_vec = jnp.zeros_like(y_k)

    k_exp: list[jax.Array] = [explicit_vec(t_curr, y_k)]
    f_im0, lin_im = jax.linearize(lambda u: implicit_vec(t_curr, u), y_k)
    jac = jax.vmap(lin_im, out_axes=-1)(eye)
    k_imp: list[jax.Array] = [f_im0 if tableau.explicit_first_stage else zero_vec]

    shared_diags = set(tableau.diag_implicit[1:])
    shared_lu = (
        jsp_linalg.lu_factor(eye - (dt * jnp.asarray(next(iter(shared_diags)), dtype=dtype)) * jac)
        if len(shared_diags) == 1
        else None
    )

    num_stages = len(tableau.c_nodes)
    for stage_idx in range(1, num_stages):
        z_base = zero_vec
        for prev_idx in range(stage_idx):
            a_e = tableau.a_explicit[stage_idx][prev_idx]
            a_i = tableau.a_implicit[stage_idx][prev_idx]
            if a_e != 0.0:
                z_base = z_base + (dt * jnp.asarray(a_e, dtype=dtype)) * k_exp[prev_idx]
            if a_i != 0.0:
                z_base = z_base + (dt * jnp.asarray(a_i, dtype=dtype)) * k_imp[prev_idx]

        node = tableau.c_nodes[stage_idx]
        t_stage = (
            t_next if node == 1.0 else t_curr + jnp.asarray(node, dtype=t_dtype) * (t_next - t_curr)
        )
        diag_a = jnp.asarray(tableau.diag_implicit[stage_idx], dtype=dtype)
        dt_diag = dt * diag_a
        lu_piv = shared_lu if shared_lu is not None else jsp_linalg.lu_factor(eye - dt_diag * jac)

        # Seed simplified chord-Newton with the most recent evaluated implicit derivative.
        f_stage = k_imp[-1] if (stage_idx > 1 or tableau.explicit_first_stage) else f_im0
        for _ in range(newton_iterations):
            residual = implicit_vec(t_stage, y_k + (z_base + dt_diag * f_stage)) - f_stage
            f_stage = f_stage + jsp_linalg.lu_solve(lu_piv, residual)

        k_imp.append(f_stage)
        stage_y = y_k + (z_base + dt_diag * f_stage)
        needs_exp = tableau.b_explicit[stage_idx] != 0.0 or any(
            tableau.a_explicit[later][stage_idx] != 0.0
            for later in range(stage_idx + 1, num_stages)
        )
        k_exp.append(explicit_vec(t_stage, stage_y) if needs_exp else zero_vec)

    delta_y = zero_vec
    for stage_idx in range(num_stages):
        b_e = tableau.b_explicit[stage_idx]
        b_i = tableau.b_implicit[stage_idx]
        if b_e != 0.0:
            delta_y = delta_y + (dt * jnp.asarray(b_e, dtype=dtype)) * k_exp[stage_idx]
        if b_i != 0.0:
            delta_y = delta_y + (dt * jnp.asarray(b_i, dtype=dtype)) * k_imp[stage_idx]
    return delta_y


class _ImexArkMethodBase(Method[SplitInitialValueProblem]):
    """Shared base configuration and compensated scan driver for IMEX-ARK methods."""

    num_steps: int = struct.field(pytree_node=False, default=128)
    newton_iterations: int = struct.field(pytree_node=False, default=4)
    grid: GridKind = struct.field(pytree_node=False, default="uniform")
    geometric_ratio: float = struct.field(pytree_node=False, default=1e6)
    save: Snapshots = struct.field(pytree_node=False, default=FINAL_STATE)
    checkpoint: bool = struct.field(pytree_node=False, default=True)
    compensated: bool = struct.field(pytree_node=False, default=True)

    def _solve_with_tableau(
        self,
        problem: SplitInitialValueProblem,
        tableau: ImexArkTableau,
    ) -> Solution:
        """Validate hyperparameters and integrate ``problem`` with ``tableau``."""
        if self.newton_iterations < 1:
            raise ValueError(f"newton_iterations must be at least 1, got {self.newton_iterations}")
        _validate_stiff_schedule(self.num_steps, self.grid, self.geometric_ratio)

        dtype = infer_inexact_dtype(problem.y0, problem.t0, problem.t1, problem.args)
        time_dtype = jnp.finfo(dtype).dtype
        y0_vec, unravel = ravel_pytree(cast_inexact_pytree(problem.y0, dtype))
        t0 = jnp.asarray(problem.t0, dtype=time_dtype)
        t1 = jnp.asarray(problem.t1, dtype=time_dtype)

        def explicit_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
            dy_flat, _ = ravel_pytree(problem.explicit_field(tau, unravel(u_vec), problem.args))
            return dy_flat.astype(dtype)

        def implicit_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
            dy_flat, _ = ravel_pytree(problem.implicit_field(tau, unravel(u_vec), problem.args))
            return dy_flat.astype(dtype)

        def advance(state: dict[str, jax.Array], index: jax.Array) -> dict[str, jax.Array]:
            t_curr = _grid_time_at_index(
                index,
                t0,
                t1,
                num_steps=self.num_steps,
                grid=self.grid,
                geometric_ratio=self.geometric_ratio,
            )
            t_next = _grid_time_at_index(
                index + 1,
                t0,
                t1,
                num_steps=self.num_steps,
                grid=self.grid,
                geometric_ratio=self.geometric_ratio,
            )
            y_eff = state["y"] + state["c"] if self.compensated else state["y"]
            delta_y = _imex_stage_increment(
                explicit_vec,
                implicit_vec,
                t_curr,
                t_next,
                y_eff,
                tableau=tableau,
                newton_iterations=self.newton_iterations,
            )
            if self.compensated:
                y_next, c_next = _neumaier_add(state["y"], state["c"], delta_y)
            else:
                y_next, c_next = state["y"] + delta_y, state["c"]
            return {"y": y_next, "c": c_next, "t": t_next}

        saved = integrate(
            advance,
            {"y": y0_vec, "c": jnp.zeros_like(y0_vec), "t": t0},
            num_steps=self.num_steps,
            save=self.save,
            checkpoint=self.checkpoint,
        )
        saved_y_vec = saved["y"] + saved["c"] if self.compensated else saved["y"]
        saved_y_tree = jax.vmap(unravel)(saved_y_vec)
        finite_ok = jnp.all(jnp.isfinite(saved_y_vec)) & jnp.all(jnp.isfinite(saved["t"]))
        status = jnp.where(
            finite_ok,
            jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
            jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
        )
        return Solution(
            fields={"y": saved_y_tree, "t": saved["t"]},
            metrics={"final_norm": optax.safe_norm(saved_y_vec[-1], 0.0)},
            status=status,
            stats={"num_steps": jnp.asarray(self.num_steps, dtype=jnp.int32)},
        )


class ARS343(_ImexArkMethodBase):
    """Ascher, Ruuth & Spiteri (1997, §2.8) 4-stage, 3rd-order L-stable SDIRK-IMEX solver."""

    def solve(self, problem: SplitInitialValueProblem) -> Solution:
        """Integrate ``problem`` with ARS(3,4,3).

        Args:
            problem: Partitioned stiff/non-stiff initial-value problem.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics``, ``status``, and ``stats``.
        """
        return self._solve_with_tableau(problem, _ARS343_TABLEAU)


class KenCarp3(_ImexArkMethodBase):
    """Kennedy & Carpenter (2003, Table C.1) 4-stage, 3rd-order L-stable ESDIRK-IMEX solver."""

    def solve(self, problem: SplitInitialValueProblem) -> Solution:
        """Integrate ``problem`` with KenCarp3 (``ARK3(2)4L[2]SA``).

        Args:
            problem: Partitioned stiff/non-stiff initial-value problem.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics``, ``status``, and ``stats``.
        """
        return self._solve_with_tableau(problem, _KENCARP3_TABLEAU)


class KenCarp4(_ImexArkMethodBase):
    """Kennedy & Carpenter (2003, Table C.2) 6-stage, 4th-order L-stable ESDIRK-IMEX solver."""

    def solve(self, problem: SplitInitialValueProblem) -> Solution:
        """Integrate ``problem`` with KenCarp4 (``ARK4(3)6L[2]SA``).

        Args:
            problem: Partitioned stiff/non-stiff initial-value problem.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics``, ``status``, and ``stats``.
        """
        return self._solve_with_tableau(problem, _KENCARP4_TABLEAU)


class SIL3(_ImexArkMethodBase):
    """Whitaker & Kar (2013) 4-stage FSAL L-stable EDIRK-IMEX solver."""

    def solve(self, problem: SplitInitialValueProblem) -> Solution:
        """Integrate ``problem`` with SIL3.

        Args:
            problem: Partitioned stiff/non-stiff initial-value problem.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics``, ``status``, and ``stats``.
        """
        return self._solve_with_tableau(problem, _SIL3_TABLEAU)


def solve_imex_ode(
    explicit_field: Callable[[jax.Array, Any, Any], Any],
    implicit_field: Callable[[jax.Array, Any, Any], Any],
    y0: Any,
    *,
    t0: jax.Array | float,
    t1: jax.Array | float,
    args: Any = None,
    method: Method[SplitInitialValueProblem] = KenCarp3(),
) -> Solution:
    """Functional convenience wrapper integrating a partitioned IMEX-ARK problem.

    Args:
        explicit_field: Non-stiff RHS ``f_E(t, y, args) -> dy_dt``.
        implicit_field: Stiff RHS ``f_I(t, y, args) -> dy_dt``.
        y0: Initial state pytree at ``t0``.
        t0: Initial time.
        t1: Final time.
        args: Optional dynamic parameter pytree passed to both vector fields.
        method: IMEX-ARK solver (:class:`ARS343`, :class:`KenCarp3`, :class:`KenCarp4`,
            or :class:`SIL3`).

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution`.
    """
    problem = SplitInitialValueProblem(
        explicit_field=explicit_field,
        implicit_field=implicit_field,
        y0=y0,
        t0=jnp.asarray(t0),
        t1=jnp.asarray(t1),
        args=args,
    )
    return solve(problem, method)


__all__ = [
    "ARS343",
    "SIL3",
    "ImexArkTableau",
    "KenCarp3",
    "KenCarp4",
    "SplitInitialValueProblem",
    "solve_imex_ode",
]
