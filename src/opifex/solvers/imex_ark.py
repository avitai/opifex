r"""Tableau-driven IMEX Additive Runge-Kutta (ARK) solvers.

Integrates partitioned stiff/non-stiff initial-value problems

.. math::

    \frac{\mathrm{d}y}{\mathrm{d}t} = f_E(t, y, \theta) + f_I(t, y, \theta),
    \quad y(t_0) = y_0, \quad t \in [t_0, t_1]

entirely in JAX on top of :func:`opifex.solvers.stiff_ode.execute_stiff_scan`
(:func:`jax.lax.scan` + per-step :func:`jax.checkpoint` discretize-then-optimize
reverse-mode AD).

Four published stiffly accurate, L-stable (:math:`R_I(\infty) = 0`) IMEX-ARK schemes
are provided from their exact published Butcher tableaux:

* :class:`ARS343` — Ascher, Ruuth & Spiteri (1997, §2.8) 4-stage, classical order 3
  (implicit stage order 1) SDIRK-IMEX scheme (skips :math:`f_I(t_n, y_n)` because
  column 0 of :math:`A^I` is identically zero).
* :class:`KenCarp3` — Kennedy & Carpenter (2003, Table C.1) ``ARK3(2)4L[2]SA`` 4-stage,
  classical order 3 (implicit stage order 2) ESDIRK-IMEX scheme.
* :class:`KenCarp4` — Kennedy & Carpenter (2003, Table C.2) ``ARK4(3)6L[2]SA`` 6-stage,
  classical order 4 (implicit stage order 2) ESDIRK-IMEX scheme (:math:`\gamma = 1/4`).
* :class:`SIL3` — Whitaker & Kar (2013) 4-stage FSAL EDIRK-IMEX scheme (classical order 3
  for linear autonomous explicit terms, order 2 nonlinear, implicit stage order 1; distinct
  implicit diagonals :math:`(0, \tfrac{1}{6}, \tfrac{1}{3}, \tfrac{1}{4})`).

Note on stiff order reduction: on strongly stiff non-autonomous systems (such as
Prothero-Robinson with :math:`|h\lambda| \gg 1`), ESDIRK/SDIRK schemes exhibit
stage-order reduction toward their implicit stage order (order 2 for ``KenCarp3`` and
``KenCarp4``, order 1 for ``ARS343`` and ``SIL3``).

Implicit stages are solved in :math:`z`-space (:math:`z_i = Y_i - y_n`) using shared
simplified chord-Newton iterations (:func:`opifex.solvers.stiff_ode.solve_chord_newton_stage`)
with either a dense LU factorization (``linear_solver="dense"``) or matrix-free Krylov solves
via :func:`opifex.core.solver.implicit.gmres_tangent_solve` (``linear_solver="gmres"``).
Complex states solve the chord-Newton linear system in their real-split view so non-holomorphic
implicit fields (e.g. ``-200 |y|^2 y``) are handled without assuming :math:`\mathbb{C}`-linearity.
Each implicit stage checks Hairer–Wanner IV.8 contraction-rate convergence directly from loop
deltas and reports distinct :class:`substrax.solver.Status` codes (``NONFINITE``,
``LINEAR_SOLVE_FAILED``, ``CONVERGENCE_FAILURE``, ``MAX_ITERS``) via
:func:`substrax.solver.combine_statuses`.

References:
    * Ascher, U. M., Ruuth, S. J., & Spiteri, R. J. (1997). "Implicit-explicit
      Runge-Kutta methods for time-dependent partial differential equations."
      *Appl. Numer. Math.* 25(2-3), 151-167 (§2.8).
    * Kennedy, C. A., & Carpenter, M. H. (2003). "Additive Runge-Kutta schemes for
      convection-diffusion-reaction equations." *Appl. Numer. Math.* 44(1-2), 139-181.
    * Whitaker, J. S., & Kar, S. K. (2013). "Implicit-explicit Runge-Kutta methods for
      fast-slow wave problems." *Mon. Wea. Rev.* 141(10), 3426-3434.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.solver import combine_statuses, Status

from opifex.core.solver.implicit import (
    cast_inexact_pytree,
    default_krylov_rtol,
    dense_tangent_solve,
    gmres_tangent_solve,
    infer_inexact_dtype,
    TangentSolverFn,
)
from opifex.core.solver.integrate import FINAL_STATE, Snapshots
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution
from opifex.solvers.stiff_ode import (
    ChordNewtonConfig,
    CVLS_EPLIN,
    execute_stiff_scan,
    GridKind,
    solve_chord_newton_stage,
    StiffScanSchedule,
    validate_stiff_schedule,
)


ImexLinearSolverKind = Literal["dense", "gmres"]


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


def _to_real_split(vec: jax.Array) -> jax.Array:
    """View a complex vector ``(n,)`` as a real vector ``(2n,)``; pass real vectors through."""
    if jnp.iscomplexobj(vec):
        return jnp.concatenate([jnp.real(vec), jnp.imag(vec)], axis=0)
    return vec


def _from_real_split(vec_real: jax.Array, is_complex: bool) -> jax.Array:
    """Invert :func:`_to_real_split` back to the state's native dtype."""
    if is_complex:
        half = vec_real.shape[0] // 2
        return jax.lax.complex(vec_real[:half], vec_real[half:])
    return vec_real


@dataclass(frozen=True, slots=True)
class _ImexLinearOptions:
    """Bundled linear-solver and GMRES configuration for IMEX-ARK stage solves."""

    linear_solver: ImexLinearSolverKind = "dense"
    restart: int = 32
    max_cycles: int | None = None
    rtol: float | None = None
    preconditioner: Callable[[jax.Array, jax.Array], jax.Array] | None = None


def _make_stage_linear_solver(
    lin_im_real: Callable[[jax.Array], jax.Array],
    dt_real: jax.Array,
    *,
    tableau: ImexArkTableau,
    real_dim: int,
    real_dtype: jnp.dtype,
    linear_options: _ImexLinearOptions,
    kappa_r: jax.Array,
) -> Callable[[float, jax.Array, jax.Array, jax.Array], jax.Array]:
    """Build a per-stage solver for ``(I - dt * a_ii * J) delta = residual`` in real view."""
    if linear_options.linear_solver == "gmres":
        min_gmres_rtol = jnp.asarray(default_krylov_rtol(real_dtype), dtype=real_dtype)
        lin_abs_tol = jnp.asarray(CVLS_EPLIN, dtype=real_dtype) * kappa_r
        one_r = jnp.ones((), dtype=real_dtype)

        def _solve_gmres(
            diag_a: float,
            rhs_real: jax.Array,
            scale_curr: jax.Array,
            _r_rms: jax.Array,
        ) -> jax.Array:
            dt_diag = dt_real * jnp.asarray(diag_a, dtype=real_dtype)
            precond_fn = linear_options.preconditioner
            right_precond = None if precond_fn is None else (lambda v: precond_fn(dt_diag, v))
            if linear_options.rtol is not None:
                return gmres_tangent_solve(
                    lambda v: v - dt_diag * lin_im_real(v),
                    rhs_real,
                    restart=linear_options.restart,
                    max_cycles=linear_options.max_cycles,
                    rtol=linear_options.rtol,
                    right_preconditioner=right_precond,
                )
            # SUNDIALS CVODE (src/cvode/cvode_ls.c, cvLsSolve, lines 1688-1708; CVLS_EPLIN = 0.05)
            # and OrdinaryDiffEq.jl absolute linear tolerance in Newton weights, expressed in
            # unscaled 2-norm without similarity scaling A:
            # ||A dz - r||_2 <= 0.05 * kappa_r * min(scale_curr) * sqrt(n) guarantees
            # ||(A dz - r) / scale_curr||_RMS <= 0.05 * kappa_r while preserving A's exact
            # spectrum and preconditioner compatibility. Unlike cvLsSolve (which returns x = b
            # on curiter == 0 and x = 0 after), returning dz = 0 whenever ||r||_2 <= abs_tol
            # leaves an already-converged z-space stage iterate unchanged at every iteration
            # without altering the fixed point. Note: under jax.vmap with a batched predicate,
            # jax.lax.cond lowers to select_n and evaluates both branches (_cond_batching_rule),
            # so this shortcut skips GMRES only for unbatched/uniform-predicate jit calls;
            # gradients through the zero branch propagate exact zero tangents.
            r_norm = jnp.linalg.norm(rhs_real).astype(real_dtype)
            sqrt_n = jnp.asarray(math.sqrt(scale_curr.size), dtype=real_dtype)
            abs_tol = lin_abs_tol * jnp.min(scale_curr) * sqrt_n

            def _run_gmres(b: jax.Array) -> jax.Array:
                safe_r_norm = jnp.where(r_norm > 0.0, r_norm, one_r)
                eff_rtol = jnp.maximum(abs_tol / safe_r_norm, min_gmres_rtol)
                return gmres_tangent_solve(
                    lambda v: v - dt_diag * lin_im_real(v),
                    b,
                    restart=linear_options.restart,
                    max_cycles=linear_options.max_cycles,
                    rtol=eff_rtol,
                    right_preconditioner=right_precond,
                )

            return jax.lax.cond(
                r_norm <= abs_tol,
                jnp.zeros_like,
                _run_gmres,
                rhs_real,
            )

        return _solve_gmres

    eye = jnp.eye(real_dim, dtype=real_dtype)
    jac = jax.vmap(lin_im_real, out_axes=-1)(eye)
    shared_diags = set(tableau.diag_implicit[1:])
    shared_lu = (
        jsp_linalg.lu_factor(
            eye - (dt_real * jnp.asarray(next(iter(shared_diags)), dtype=real_dtype)) * jac
        )
        if len(shared_diags) == 1
        else None
    )

    def _solve_dense(
        diag_a: float,
        rhs_real: jax.Array,
        _scale_curr: jax.Array,
        _r_rms: jax.Array,
    ) -> jax.Array:
        lu_piv = (
            shared_lu
            if shared_lu is not None
            else jsp_linalg.lu_factor(eye - (dt_real * jnp.asarray(diag_a, dtype=real_dtype)) * jac)
        )
        return jsp_linalg.lu_solve(lu_piv, rhs_real)

    return _solve_dense


def _make_stage_tangent_solver(
    *,
    dt_diag_real: jax.Array,
    is_complex: bool,
    linear_options: _ImexLinearOptions,
) -> TangentSolverFn:
    """Build an IFT stage tangent solver matching ``linear_options`` in real-split view."""
    base_solver: TangentSolverFn
    if linear_options.linear_solver == "gmres":
        precond_fn = linear_options.preconditioner
        right_precond = None if precond_fn is None else (lambda v: precond_fn(dt_diag_real, v))

        def _gmres_solver(lin_op: Callable[[jax.Array], jax.Array], rhs_r: jax.Array) -> jax.Array:
            return gmres_tangent_solve(
                lin_op,
                rhs_r,
                restart=linear_options.restart,
                max_cycles=linear_options.max_cycles,
                rtol=linear_options.rtol,
                right_preconditioner=right_precond,
            )

        base_solver = _gmres_solver
    else:
        base_solver = dense_tangent_solve

    if not is_complex:
        return base_solver

    def _real_split_solver(lin_op: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
        sol_r = base_solver(
            lambda v_r: _to_real_split(lin_op(_from_real_split(v_r, True))),
            _to_real_split(rhs),
        )
        return _from_real_split(sol_r, True)

    return _real_split_solver


def _imex_single_step(
    explicit_vec: Callable[[jax.Array, jax.Array], jax.Array],
    implicit_vec: Callable[[jax.Array, jax.Array], jax.Array],
    t_curr: jax.Array,
    t_next: jax.Array,
    y_k: jax.Array,
    *,
    tableau: ImexArkTableau,
    newton_config: ChordNewtonConfig,
    linear_options: _ImexLinearOptions,
) -> tuple[jax.Array, jax.Array]:
    """Advance one IMEX-ARK step and return ``(y_next, step_status)``."""
    dtype = y_k.dtype
    is_complex = bool(jnp.iscomplexobj(y_k))
    real_dtype = jnp.finfo(dtype).dtype
    dt_real = (t_next - t_curr).astype(real_dtype)
    dt = dt_real.astype(dtype)
    t_dtype = t_curr.dtype
    zero_vec = jnp.zeros_like(y_k)

    w_exp: list[jax.Array] = [dt * explicit_vec(t_curr, y_k)]
    # Linearize in the real-split view so non-holomorphic complex f_I works identically.
    y_real = _to_real_split(y_k)
    f_im0_real, lin_im_real = jax.linearize(
        lambda u_r: _to_real_split(implicit_vec(t_curr, _from_real_split(u_r, is_complex))),
        y_real,
    )
    f_im0 = _from_real_split(f_im0_real, is_complex)
    w_imp: list[jax.Array] = [dt * f_im0 if tableau.explicit_first_stage else zero_vec]
    stage_solve = _make_stage_linear_solver(
        lin_im_real,
        dt_real,
        tableau=tableau,
        real_dim=y_real.shape[0],
        real_dtype=real_dtype,
        linear_options=linear_options,
        kappa_r=newton_config.effective_kappa(real_dtype),
    )

    step_status = jnp.asarray(Status.SUCCESS, dtype=jnp.int32)
    num_stages = len(tableau.c_nodes)
    z_prev = zero_vec
    for stage_idx in range(1, num_stages):
        z_base = zero_vec
        for prev_idx in range(stage_idx):
            a_e = tableau.a_explicit[stage_idx][prev_idx]
            a_i = tableau.a_implicit[stage_idx][prev_idx]
            if a_e != 0.0:
                z_base = z_base + jnp.asarray(a_e, dtype=dtype) * w_exp[prev_idx]
            if a_i != 0.0:
                z_base = z_base + jnp.asarray(a_i, dtype=dtype) * w_imp[prev_idx]

        node = tableau.c_nodes[stage_idx]
        t_stage = (
            t_next if node == 1.0 else t_curr + jnp.asarray(node, dtype=t_dtype) * (t_next - t_curr)
        )
        diag_a = tableau.diag_implicit[stage_idx]
        diag_a_d = jnp.asarray(diag_a, dtype=dtype)
        stage_tangent_solver = _make_stage_tangent_solver(
            dt_diag_real=dt_real * jnp.asarray(diag_a, dtype=real_dtype),
            is_complex=is_complex,
            linear_options=linear_options,
        )
        z_stage, stage_y, stage_status = solve_chord_newton_stage(
            lambda u, ts=t_stage: implicit_vec(ts, u),
            lambda res, sc, rms, da=diag_a: _from_real_split(
                stage_solve(da, _to_real_split(res), sc, rms), is_complex
            ),
            y_k,
            z_base,
            zero_vec if stage_idx == 1 else z_prev,
            dt * diag_a_d,
            config=newton_config,
            tangent_solver=stage_tangent_solver,
        )
        step_status = combine_statuses(step_status, stage_status)
        z_prev = z_stage
        w_imp.append((z_stage - z_base) / diag_a_d)
        needs_exp = tableau.b_explicit[stage_idx] != 0.0 or any(
            tableau.a_explicit[later][stage_idx] != 0.0
            for later in range(stage_idx + 1, num_stages)
        )
        w_exp.append(dt * explicit_vec(t_stage, stage_y) if needs_exp else zero_vec)

    # All shipped IMEX-ARK tableaux are implicitly stiffly accurate (b^I == last row of A^I),
    # so z_prev already holds the exact stiff implicit sum plus the last stage's explicit base;
    # only the non-stiff explicit weight difference needs to be accumulated.
    last_a_e = tableau.a_explicit[-1]
    delta_y = z_prev
    for stage_idx in range(num_stages - 1):
        diff_e = tableau.b_explicit[stage_idx] - last_a_e[stage_idx]
        if diff_e != 0.0:
            delta_y = delta_y + jnp.asarray(diff_e, dtype=dtype) * w_exp[stage_idx]
    if tableau.b_explicit[-1] != 0.0:
        delta_y = delta_y + jnp.asarray(tableau.b_explicit[-1], dtype=dtype) * w_exp[-1]
    return y_k + delta_y, step_status


class _ImexArkMethodBase(Method[SplitInitialValueProblem]):
    """Shared base configuration and scan driver for IMEX-ARK methods.

    Default ``newton_iterations=10`` matches Diffrax and OrdinaryDiffEq.jl; default
    ``newton_rtol`` defaults to ``max(1e-6, 100 * eps)`` (SciPy ``validate_tol``) and
    ``newton_atol`` defaults to ``max(1e-8, 100 * eps)`` (explicit values are never floored).
    Unconverged chord-Newton stages propagate ``NaN`` tangents on the failing lane
    (isolated per lane under :func:`jax.vmap`), following
    :func:`~opifex.core.solver.implicit.solve_custom_root_with_aux`.
    """

    num_steps: int = struct.field(pytree_node=False, default=128)
    newton_iterations: int = struct.field(pytree_node=False, default=10)
    newton_rtol: float | None = struct.field(pytree_node=False, default=None)
    newton_atol: float | None = struct.field(pytree_node=False, default=None)
    linear_solver: ImexLinearSolverKind = struct.field(pytree_node=False, default="dense")
    gmres_restart: int = struct.field(pytree_node=False, default=32)
    gmres_max_cycles: int | None = struct.field(pytree_node=False, default=None)
    gmres_rtol: float | None = struct.field(pytree_node=False, default=None)
    gmres_preconditioner: Callable[[jax.Array, Any], Any] | None = struct.field(
        pytree_node=False, default=None
    )
    grid: GridKind = struct.field(pytree_node=False, default="uniform")
    geometric_ratio: float = struct.field(pytree_node=False, default=1e6)
    save: Snapshots = struct.field(pytree_node=False, default=FINAL_STATE)
    checkpoint: bool = struct.field(pytree_node=False, default=True)

    def _solve_with_tableau(
        self,
        problem: SplitInitialValueProblem,
        tableau: ImexArkTableau,
    ) -> Solution:
        """Validate hyperparameters and integrate ``problem`` with ``tableau``."""
        newton_cfg = ChordNewtonConfig(
            max_iterations=self.newton_iterations,
            rtol=self.newton_rtol,
            atol=self.newton_atol,
        )
        newton_cfg.validate()
        if self.linear_solver not in ("dense", "gmres"):
            raise ValueError(
                f"linear_solver must be 'dense' or 'gmres', got {self.linear_solver!r}"
            )
        validate_stiff_schedule(self.num_steps, self.grid, self.geometric_ratio)

        dtype = infer_inexact_dtype(problem.y0, problem.t0, problem.t1, problem.args)
        is_complex = bool(jnp.issubdtype(dtype, jnp.complexfloating))
        _, unravel = ravel_pytree(cast_inexact_pytree(problem.y0, dtype))

        def explicit_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
            dy_flat, _ = ravel_pytree(problem.explicit_field(tau, unravel(u_vec), problem.args))
            return dy_flat.astype(dtype)

        def implicit_vec(tau: jax.Array, u_vec: jax.Array) -> jax.Array:
            dy_flat, _ = ravel_pytree(problem.implicit_field(tau, unravel(u_vec), problem.args))
            return dy_flat.astype(dtype)

        user_precond = self.gmres_preconditioner
        precond_real: Callable[[jax.Array, jax.Array], jax.Array] | None = None
        if user_precond is not None:

            def _precond_real(dt_diag: jax.Array, v_real: jax.Array) -> jax.Array:
                v_tree = unravel(_from_real_split(v_real, is_complex))
                out_flat, _ = ravel_pytree(user_precond(dt_diag, v_tree))
                return _to_real_split(out_flat.astype(dtype))

            precond_real = _precond_real

        linear_opts = _ImexLinearOptions(
            linear_solver=self.linear_solver,
            restart=self.gmres_restart,
            max_cycles=self.gmres_max_cycles,
            rtol=self.gmres_rtol,
            preconditioner=precond_real,
        )

        def step_vec_fn(
            t_curr: jax.Array, t_next: jax.Array, y_k: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return _imex_single_step(
                explicit_vec,
                implicit_vec,
                t_curr,
                t_next,
                y_k,
                tableau=tableau,
                newton_config=newton_cfg,
                linear_options=linear_opts,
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


class ARS343(_ImexArkMethodBase):
    """Ascher, Ruuth & Spiteri (1997, §2.8) 4-stage, order-3 (stage order 1) SDIRK-IMEX solver."""

    def solve(self, problem: SplitInitialValueProblem) -> Solution:
        """Integrate ``problem`` with ARS(3,4,3).

        Args:
            problem: Partitioned stiff/non-stiff initial-value problem.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics``, ``status``, and ``stats``.
        """
        return self._solve_with_tableau(problem, _ARS343_TABLEAU)


class KenCarp3(_ImexArkMethodBase):
    """Kennedy & Carpenter (2003, Table C.1) 4-stage, order-3 (stage order 2) ESDIRK-IMEX solver."""

    def solve(self, problem: SplitInitialValueProblem) -> Solution:
        """Integrate ``problem`` with KenCarp3 (``ARK3(2)4L[2]SA``).

        Args:
            problem: Partitioned stiff/non-stiff initial-value problem.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics``, ``status``, and ``stats``.
        """
        return self._solve_with_tableau(problem, _KENCARP3_TABLEAU)


class KenCarp4(_ImexArkMethodBase):
    """Kennedy & Carpenter (2003, Table C.2) 6-stage, order-4 (stage order 2) ESDIRK-IMEX solver."""

    def solve(self, problem: SplitInitialValueProblem) -> Solution:
        """Integrate ``problem`` with KenCarp4 (``ARK4(3)6L[2]SA``).

        Args:
            problem: Partitioned stiff/non-stiff initial-value problem.

        Returns:
            Solution with ``fields={"y": ..., "t": ...}``, ``metrics``, ``status``, and ``stats``.
        """
        return self._solve_with_tableau(problem, _KENCARP4_TABLEAU)


class SIL3(_ImexArkMethodBase):
    """Whitaker & Kar (2013) 4-stage FSAL L-stable EDIRK-IMEX solver (stage order 1)."""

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
    "ImexLinearSolverKind",
    "KenCarp3",
    "KenCarp4",
    "SplitInitialValueProblem",
    "solve_imex_ode",
]
