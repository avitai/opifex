r"""Pure-JAX differentiable quadratic and linear programming solver.

Solves equality- and box-constrained convex quadratic (and linear) programs

.. math::

    \min_{x \in \mathbb{R}^n} \; \frac{1}{2} x^\top Q x + q^\top x
    \quad \text{s.t.} \quad A x = b, \quad l \le x \le u

on the :mod:`opifex.core.solver` protocol (:class:`QuadraticProgram`,
:class:`PrimalDualQP`, :func:`solve_qp`).

Algorithm
---------
* **Preconditioning** applies zero-column-safe Ruiz equilibration (Ruiz 2001).
* **Forward solve** defaults to pure-JAX restarted Condat-Vũ / Chambolle-Pock PDHG
  with power-iteration spectral-norm bounds, closed-form stability step sizing
  supporting adaptive primal weights for both LPs and QPs, and KKT-greedy restarts
  (Chambolle & Pock 2011, 2016; Condat 2013; Applegate et al. 2021, 2023). An optional
  ``QPBackend.MPAX`` backend delegates LP forwards to MPAX r²HPDHG (Lu & Yang 2024).
* **Active-set polish** solves a reduced :math:`(n + m) \times (n + m)` symmetric
  masked KKT system with single LU factorization, OSQP §4.3 iterative refinement, and
  early-stopping Murty bound refinement (Murty 1988; Nocedal & Wright 2006; Stellato
  et al. 2020).
* **Differentiation** (``adjoint=ImplicitAdjoint()``, default) wraps the forward and
  polish in :func:`~opifex.core.solver.solve_custom_root_with_aux` against the active-set
  KKT stationarity residual (Amos & Kolter 2017; Blondel et al. 2022), providing both
  forward-mode (``jacfwd``) and reverse-mode (``jacrev``) derivatives with automatic
  unconverged/infeasible ``NaN`` tangent poisoning. Optional ``qptl_reg > 0`` smooths
  degenerate LP faces consistently in both forward and backward passes (Wilder et al.
  2019). ``adjoint=RecursiveCheckpointAdjoint()`` differentiates through bounded PDHG
  iterations in reverse mode.

References:
    * Ruiz, D. (2001). "A scaling algorithm to equilibrate both rows and columns norms
      in matrices." *RAL-TR-2001-034*.
    * Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer,
      §16.5.
    * Chambolle, A., & Pock, T. (2011). "A first-order primal-dual algorithm for convex
      problems with applications to imaging." *J. Math. Imaging Vis.* 40(1), 120-145.
    * Condat, L. (2013). "A primal-dual splitting method for convex optimization involving
      Lipschitzian, proximable and linear composite terms." *J. Optim. Theory Appl.*
      158(2), 460-479.
    * Chambolle, A., & Pock, T. (2016). "On the ergodic convergence rates of a first-order
      primal-dual algorithm." *Math. Program.* 159, 253-287.
    * Amos, B., & Kolter, J. Z. (2017). "OptNet: Differentiable optimization as a layer
      in neural networks." *ICML* 70, 136-145.
    * Wilder, B., Dilkina, B., & Tambe, M. (2019). "Melding the data-decisions pipeline:
      Decision-focused learning for combinatorial optimization." *AAAI* 33(01), 1658-1665.
    * Stellato, B., et al. (2020). "OSQP: An operator splitting solver for quadratic
      programs." *Math. Program. Comput.* 12, 637-672.
    * Applegate, D., et al. (2021). "Practical large-scale linear programming using
      primal-dual hybrid gradient." *NeurIPS* 34, 20243-20257.
    * Blondel, M., et al. (2022). "Efficient and modular implicit differentiation."
      *NeurIPS* 35, 5230-5242.
    * Applegate, D., Hinder, O., Lu, H., & Lubin, M. (2023). "Faster first-order
      primal-dual methods for linear programming using restarts and sharpness."
      *Math. Program.* 201, 133-184.
    * Lu, H., & Yang, J. (2024). "MPAX: Mathematical programming in JAX."
      *arXiv:2412.09734*.
"""

from __future__ import annotations

import enum
import math

import jax
import jax.numpy as jnp
from flax import struct

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import (
    guard_unconverged_tangents,
    infer_inexact_dtype,
    solve_custom_root_with_aux,
)
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution
from opifex.core.solver.status import is_successful, Status
from opifex.solvers.qp._equilibration import (
    apply_ruiz_scaling,
    identity_scaling,
    is_optimal,
    max_abs,
    optimality_measures,
    OptimalityMeasures,
    polish_improves_measures,
    project_box,
    QPData,
    ruiz_equilibrate,
    RuizScaling,
    safe_bounds,
    symmetrize,
)
from opifex.solvers.qp._mpax import mpax_available, mpax_infeasibility, run_mpax
from opifex.solvers.qp._pdhg import identify_active_set_from_dual, run_pdhg
from opifex.solvers.qp._polish import polish_active_set


_DEFAULT_MAX_ITERATIONS: int = 50_000
_DEFAULT_TOL_F64: float = 1e-6
_DEFAULT_TOL_F32: float = 1e-4
_DEFAULT_KKT_REG_F64: float = 1e-7
_DEFAULT_KKT_REG_F32: float = 1e-4


class QPBackend(enum.StrEnum):
    """Forward iteration backend for :class:`PrimalDualQP`."""

    PDHG = "pdhg"
    MPAX = "mpax"


class QuadraticProgram(Problem):
    r"""Equality- and box-constrained convex quadratic (or linear) program.

    Formulation:

    .. math::

        \min_{x \in \mathbb{R}^n} \; \frac{1}{2} x^\top Q x + q^\top x
        \quad \text{s.t.} \quad A x = b, \quad l \le x \le u.

    All fields are pytree leaves so batches compile once under :func:`jax.vmap` and
    differentiate cleanly with respect to every problem parameter.

    Attributes:
        linear: Linear cost vector ``q`` of shape ``(n,)``.
        eq_matrix: Equality constraint matrix ``A`` of shape ``(m, n)``.
        eq_rhs: Equality right-hand side ``b`` of shape ``(m,)``.
        lower: Elementwise lower bounds ``l`` of shape ``(n,)`` (``-inf`` allowed).
        upper: Elementwise upper bounds ``u`` of shape ``(n,)`` (``+inf`` allowed).
        quadratic: Optional symmetric positive semi-definite Hessian ``Q`` of shape
            ``(n, n)``. ``None`` poses a pure linear program.
    """

    linear: jax.Array
    eq_matrix: jax.Array
    eq_rhs: jax.Array
    lower: jax.Array
    upper: jax.Array
    quadratic: jax.Array | None = None


def _reconstruct_bound_duals(
    data: QPData,
    primal: jax.Array,
    dual_eq: jax.Array,
    status: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Reconstruct differentiable box-bound multipliers from KKT stationarity."""
    dtype = primal.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    grad_x = data.quadratic @ primal + data.linear + data.eq_matrix.T @ dual_eq
    finite_l = jnp.isfinite(data.lower)
    finite_u = jnp.isfinite(data.upper)
    is_fixed = finite_l & finite_u & (data.lower >= data.upper)
    lower_mask = (finite_l & ((grad_x > zero) | (is_fixed & (grad_x >= zero)))).astype(dtype)
    upper_mask = (finite_u & (grad_x < zero)).astype(dtype)
    converged = is_successful(status)
    return (
        guard_unconverged_tangents(lower_mask * grad_x, converged),
        guard_unconverged_tangents(upper_mask * (-grad_x), converged),
    )


def _classify_qp_status(
    *,
    valid_bounds: jax.Array,
    finite: jax.Array,
    optimal: jax.Array,
    primal_infeasible: jax.Array,
    dual_infeasible: jax.Array,
) -> jax.Array:
    """Encode QP/LP termination outcome as a traced ``int32`` :class:`Status`."""
    outcome = jnp.where(
        dual_infeasible,
        jnp.asarray(int(Status.DUAL_INFEASIBLE), dtype=jnp.int32),
        jnp.where(
            finite,
            jnp.asarray(int(Status.MAX_ITERS), dtype=jnp.int32),
            jnp.asarray(int(Status.NONFINITE), dtype=jnp.int32),
        ),
    )
    outcome = jnp.where(
        primal_infeasible,
        jnp.asarray(int(Status.PRIMAL_INFEASIBLE), dtype=jnp.int32),
        outcome,
    )
    outcome = jnp.where(
        optimal & finite,
        jnp.asarray(int(Status.SUCCESS), dtype=jnp.int32),
        outcome,
    )
    return jnp.where(
        valid_bounds,
        outcome,
        jnp.asarray(int(Status.INITIAL_FAILURE), dtype=jnp.int32),
    )


def _prepare_qp_data(
    problem: QuadraticProgram,
    qptl_reg: float,
) -> tuple[QPData, jax.Array, bool, jnp.dtype]:
    """Infer working dtype, validate shapes, apply optional QPTL smoothing, and guard bounds."""
    dtype = infer_inexact_dtype(
        problem.linear,
        problem.eq_matrix,
        problem.eq_rhs,
        problem.lower,
        problem.upper,
        problem.quadratic,
    )
    q_vec = jnp.asarray(problem.linear, dtype=dtype)
    a_mat = jnp.asarray(problem.eq_matrix, dtype=dtype)
    b_vec = jnp.asarray(problem.eq_rhs, dtype=dtype)
    lower_raw = jnp.asarray(problem.lower, dtype=dtype)
    upper_raw = jnp.asarray(problem.upper, dtype=dtype)

    n_vars = q_vec.shape[0]
    if q_vec.ndim != 1:
        msg = f"linear must be 1-D of shape (n,), got {q_vec.shape}"
        raise ValueError(msg)
    if a_mat.ndim != 2 or a_mat.shape[1] != n_vars:
        msg = f"eq_matrix must have shape (m, {n_vars}), got {a_mat.shape}"
        raise ValueError(msg)
    if b_vec.ndim != 1 or b_vec.shape[0] != a_mat.shape[0]:
        msg = f"eq_rhs must have shape ({a_mat.shape[0]},), got {b_vec.shape}"
        raise ValueError(msg)
    if lower_raw.shape != (n_vars,) or upper_raw.shape != (n_vars,):
        msg = (
            f"lower and upper must have shape ({n_vars},), got {lower_raw.shape}, {upper_raw.shape}"
        )
        raise ValueError(msg)

    has_quadratic = problem.quadratic is not None or qptl_reg > 0.0
    if problem.quadratic is None:
        q_mat = jnp.zeros((n_vars, n_vars), dtype=dtype)
    else:
        q_mat = jnp.asarray(problem.quadratic, dtype=dtype)
        if q_mat.shape != (n_vars, n_vars):
            msg = f"quadratic must have shape ({n_vars}, {n_vars}), got {q_mat.shape}"
            raise ValueError(msg)
    if qptl_reg > 0.0:
        q_mat = q_mat + jnp.asarray(qptl_reg, dtype=dtype) * jnp.eye(n_vars, dtype=dtype)
    q_mat = symmetrize(q_mat)

    lower_in, upper_in, valid_bounds = safe_bounds(lower_raw, upper_raw)
    data = QPData(
        quadratic=q_mat,
        linear=q_vec,
        eq_matrix=a_mat,
        eq_rhs=b_vec,
        lower=lower_in,
        upper=upper_in,
    )
    return data, valid_bounds, has_quadratic, dtype


class PrimalDualQP(Method[QuadraticProgram]):
    r"""Restarted primal-dual QP/LP solver with reduced KKT polish and implicit AD.

    All configuration fields are static metadata (``pytree_node=False``) so one compiled
    XLA program serves arbitrary batches of :class:`QuadraticProgram` instances.

    Attributes:
        max_iterations: Finite outer PDHG iteration budget (default ``50_000``).
        tol: Optional PDLP relative primal, dual, and duality-gap optimality tolerance.
            ``None`` selects ``1e-6`` in ``float64`` and ``1e-4`` in ``float32``.
        kkt_reg: Optional Tikhonov regularization on the reduced active-set KKT polish
            and implicit tangent operator for rank-deficient equality constraints.
            ``None`` selects ``1e-7`` in ``float64`` and ``1e-4`` in ``float32``.
        qptl_reg: Optional QPTL quadratic smoothing ``Q <- Q + qptl_reg * I`` applied
            consistently in forward and backward passes (Wilder et al. 2019).
        active_tol: Fixed-variable and active-set refinement tolerance.
        use_ruiz: Enable Ruiz equilibration preconditioning.
        ruiz_iters: Number of Ruiz equilibration sweeps.
        polish: Enable reduced ``(n + m)`` active-set KKT polish with strict monotone
            OSQP §4.3 residual acceptance.
        max_refine_iters: Maximum active-set refinement KKT solves.
        backend: Forward solver backend (:attr:`QPBackend.PDHG` or :attr:`QPBackend.MPAX`).
        adjoint: Differentiation adjoint (:class:`ImplicitAdjoint` default for both
            ``jacfwd`` and ``jacrev``, or :class:`RecursiveCheckpointAdjoint` for reverse
            mode through bounded PDHG iterations).
    """

    max_iterations: int = struct.field(pytree_node=False, default=_DEFAULT_MAX_ITERATIONS)
    tol: float | None = struct.field(pytree_node=False, default=None)
    kkt_reg: float | None = struct.field(pytree_node=False, default=None)
    qptl_reg: float = struct.field(pytree_node=False, default=0.0)
    active_tol: float = struct.field(pytree_node=False, default=1e-5)
    use_ruiz: bool = struct.field(pytree_node=False, default=True)
    ruiz_iters: int = struct.field(pytree_node=False, default=10)
    polish: bool = struct.field(pytree_node=False, default=True)
    max_refine_iters: int = struct.field(pytree_node=False, default=10)
    backend: QPBackend = struct.field(pytree_node=False, default=QPBackend.PDHG)
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint = struct.field(
        pytree_node=False, default_factory=ImplicitAdjoint
    )

    def _resolve_tolerances(self, dtype: jnp.dtype) -> tuple[float, float]:
        """Resolve dtype-aware ``(tol, kkt_reg)`` defaults when omitted."""
        is_f64 = jnp.dtype(dtype) == jnp.dtype(jnp.float64)
        tol = (_DEFAULT_TOL_F64 if is_f64 else _DEFAULT_TOL_F32) if self.tol is None else self.tol
        kkt_reg = (
            (_DEFAULT_KKT_REG_F64 if is_f64 else _DEFAULT_KKT_REG_F32)
            if self.kkt_reg is None
            else self.kkt_reg
        )
        return float(tol), float(kkt_reg)

    def _validate_numeric_knobs(self) -> None:
        """Validate scalar iteration counts and finite non-negative numeric tolerances."""
        if isinstance(self.max_iterations, bool) or self.max_iterations < 1:
            msg = f"max_iterations must be a positive integer, got {self.max_iterations}"
            raise ValueError(msg)
        for name, value in (
            ("tol", self.tol),
            ("kkt_reg", self.kkt_reg),
            ("qptl_reg", self.qptl_reg),
            ("active_tol", self.active_tol),
        ):
            if value is None:
                continue
            if not math.isfinite(value) or value < 0.0:
                msg = f"{name} must be finite and non-negative, got {value}"
                raise ValueError(msg)
        if self.ruiz_iters < 1 or self.max_refine_iters < 1:
            msg = (
                "ruiz_iters and max_refine_iters must be at least 1, "
                f"got {self.ruiz_iters} and {self.max_refine_iters}"
            )
            raise ValueError(msg)

    def _validate_configuration(self, *, has_quadratic: bool) -> QPBackend:
        """Validate static solver hyperparameters on the host at trace time."""
        self._validate_numeric_knobs()
        backend = QPBackend(self.backend)
        if not isinstance(self.adjoint, (ImplicitAdjoint, RecursiveCheckpointAdjoint)):
            msg = (
                "adjoint must be ImplicitAdjoint or RecursiveCheckpointAdjoint, "
                f"got {type(self.adjoint).__name__}"
            )
            raise TypeError(msg)
        if backend is QPBackend.MPAX and has_quadratic:
            msg = (
                "QPBackend.MPAX solves linear programs only (quadratic=None and qptl_reg=0.0); "
                "use QPBackend.PDHG for quadratic programs or QPTL regularization."
            )
            raise ValueError(msg)
        if isinstance(self.adjoint, RecursiveCheckpointAdjoint) and backend is QPBackend.MPAX:
            msg = "RecursiveCheckpointAdjoint requires QPBackend.PDHG (not QPBackend.MPAX)"
            raise ValueError(msg)
        return backend

    def _run_primal_pipeline(
        self,
        data: QPData,
        valid_bounds: jax.Array,
        *,
        backend: QPBackend,
        has_quadratic: bool,
        tol: float,
        kkt_reg: float,
        checkpointed: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run equilibration, forward solver, monotone KKT polish, and status classification."""
        n_vars = data.linear.shape[0]
        n_eq = data.eq_rhs.shape[0]
        dtype = data.linear.dtype
        tol_arr = jnp.asarray(tol, dtype=dtype)

        scaling = jax.lax.stop_gradient(
            ruiz_equilibrate(data.quadratic, data.eq_matrix, n_iters=self.ruiz_iters)
            if self.use_ruiz
            else identity_scaling(n_vars, n_eq, dtype)
        )
        scaled = apply_ruiz_scaling(scaling, data)

        if backend is QPBackend.MPAX:
            x_fwd, y_mpax, mpax_status, iters = run_mpax(
                scaled, tol=tol, max_iterations=self.max_iterations
            )
            y_fwd = -y_mpax
            primal_infeasible, dual_infeasible = mpax_infeasibility(mpax_status)
            iters = jnp.where(valid_bounds, iters, jnp.asarray(0, dtype=jnp.int32))
        else:
            x_fwd, y_fwd, primal_infeasible, dual_infeasible, iters = run_pdhg(
                scaled,
                tol=tol,
                max_iterations=self.max_iterations,
                is_lp=not has_quadratic,
                checkpointed=checkpointed,
                valid_bounds=valid_bounds,
            )

        x_fwd_canon = scaling.var_scale * x_fwd
        y_fwd_canon = scaling.eq_scale * y_fwd
        fwd_measures = optimality_measures(
            jax.lax.stop_gradient(data),
            jax.lax.stop_gradient(x_fwd_canon),
            jax.lax.stop_gradient(y_fwd_canon),
            eps_ratio=1.0,
        )

        if self.polish:
            a_l_init, a_u_init = identify_active_set_from_dual(
                scaled, x_fwd, y_fwd, self.active_tol
            )
            x_pol_s, y_pol_s, _, _ = polish_active_set(
                scaled,
                (jax.lax.stop_gradient(a_l_init), jax.lax.stop_gradient(a_u_init)),
                (x_fwd, y_fwd),
                kkt_reg=jnp.asarray(kkt_reg, dtype=dtype),
                feasibility_tol=self.active_tol,
                max_refine_iters=self.max_refine_iters,
                checkpointed=checkpointed,
            )
            x_pol_canon = scaling.var_scale * x_pol_s
            y_pol_canon = scaling.eq_scale * y_pol_s
            pol_finite = jnp.all(jnp.isfinite(x_pol_canon)) & jnp.all(jnp.isfinite(y_pol_canon))
            pol_measures = optimality_measures(
                jax.lax.stop_gradient(data),
                jax.lax.stop_gradient(x_pol_canon),
                jax.lax.stop_gradient(y_pol_canon),
                eps_ratio=1.0,
            )
            accept_polish = (
                valid_bounds
                & (~primal_infeasible)
                & (~dual_infeasible)
                & polish_improves_measures(fwd_measures, pol_measures, pol_finite, tol_arr)
            )
            x_canon = jnp.where(accept_polish, x_pol_canon, x_fwd_canon)
            y_canon = jnp.where(accept_polish, y_pol_canon, y_fwd_canon)
            measures = jax.tree.map(
                lambda a, b: jnp.where(accept_polish, a, b), pol_measures, fwd_measures
            )
        else:
            x_canon, y_canon, measures = x_fwd_canon, y_fwd_canon, fwd_measures

        finite = jnp.all(jnp.isfinite(x_canon)) & jnp.all(jnp.isfinite(y_canon))
        status = _classify_qp_status(
            valid_bounds=valid_bounds,
            finite=finite,
            optimal=is_optimal(measures, tol_arr),
            primal_infeasible=primal_infeasible,
            dual_infeasible=dual_infeasible,
        )
        return jnp.concatenate([x_canon, y_canon], axis=0), status, iters

    def solve(self, problem: QuadraticProgram) -> Solution:
        """Solve ``problem`` and return a traced :class:`~opifex.core.solver.solution.Solution`.

        Args:
            problem: Equality-box :class:`QuadraticProgram` instance.

        Returns:
            Solution carrying ``fields={"primal", "dual_eq", "dual_lower", "dual_upper"}``,
            ``metrics={"objective", "equality_linf", "lower_violation_linf",
            "upper_violation_linf", "stationarity_linf", "relative_gap"}``, traced
            ``status``, and ``stats={"num_iterations"}``.
        """
        data, valid_bounds, has_quadratic, dtype = _prepare_qp_data(problem, self.qptl_reg)
        backend = self._validate_configuration(has_quadratic=has_quadratic)
        tol, kkt_reg = self._resolve_tolerances(dtype)
        n_vars = data.linear.shape[0]
        n_eq = data.eq_rhs.shape[0]

        if isinstance(self.adjoint, ImplicitAdjoint):
            reg = jnp.asarray(kkt_reg, dtype=dtype)
            zero_x = jnp.zeros((n_vars,), dtype=dtype)

            def _optimality(z_vec: jax.Array) -> jax.Array:
                """Strict-inequality Robinson normal-map KKT residual (Blondel et al. 2022)."""
                x_var = z_vec[:n_vars]
                y_var = z_vec[n_vars:]
                x_sg = jax.lax.stop_gradient(x_var)
                y_sg = jax.lax.stop_gradient(y_var)
                g_sg = jax.lax.stop_gradient(
                    data.quadratic @ x_sg + data.linear + data.eq_matrix.T @ y_sg
                )
                l_sg = jax.lax.stop_gradient(data.lower)
                u_sg = jax.lax.stop_gradient(data.upper)
                finite_l_sg = jnp.isfinite(l_sg)
                finite_u_sg = jnp.isfinite(u_sg)
                is_fixed = finite_l_sg & finite_u_sg & (l_sg >= u_sg)
                at_lower = is_fixed | (finite_l_sg & ((x_sg - g_sg) < l_sg))
                at_upper = (~at_lower) & finite_u_sg & ((x_sg - g_sg) > u_sg)
                fixed = at_lower | at_upper
                safe_l = jnp.where(finite_l_sg, data.lower, zero_x)
                safe_u = jnp.where(finite_u_sg, data.upper, zero_x)
                x_bound = at_lower.astype(dtype) * safe_l + at_upper.astype(dtype) * safe_u
                grad_x = (
                    data.quadratic @ x_var
                    + data.linear
                    + data.eq_matrix.T @ y_var
                    + reg * (x_var - x_sg)
                )
                fixed_f = fixed.astype(dtype)
                r_x = fixed_f * (x_var - x_bound) + (1.0 - fixed_f) * grad_x
                r_y = data.eq_matrix @ x_var - data.eq_rhs - reg * (y_var - y_sg)
                return jnp.concatenate([r_x, r_y], axis=0)

            def _forward_root(_init_z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
                """Execute primal QP pipeline for ``solve_custom_root_with_aux``."""
                return self._run_primal_pipeline(
                    data,
                    valid_bounds,
                    backend=backend,
                    has_quadratic=has_quadratic,
                    tol=tol,
                    kkt_reg=kkt_reg,
                    checkpointed=False,
                )

            init_z = jnp.zeros((n_vars + n_eq,), dtype=dtype)
            sol_z, status, iters = solve_custom_root_with_aux(
                _optimality,
                init_z,
                _forward_root,
                self.adjoint.linear_solver,
            )
        else:
            raw_z, status, iters = self._run_primal_pipeline(
                data,
                valid_bounds,
                backend=backend,
                has_quadratic=has_quadratic,
                tol=tol,
                kkt_reg=kkt_reg,
                checkpointed=True,
            )
            sol_z = guard_unconverged_tangents(raw_z, is_successful(status))

        primal = sol_z[:n_vars]
        dual_eq = sol_z[n_vars:]
        objective = 0.5 * jnp.dot(primal, data.quadratic @ primal) + jnp.dot(data.linear, primal)
        zero = jnp.asarray(0.0, dtype=dtype)
        dual_lower, dual_upper = _reconstruct_bound_duals(data, primal, dual_eq, status)
        measures = optimality_measures(
            jax.lax.stop_gradient(data),
            jax.lax.stop_gradient(primal),
            jax.lax.stop_gradient(dual_eq),
            eps_ratio=1.0,
        )
        return Solution(
            fields={
                "primal": primal,
                "dual_eq": dual_eq,
                "dual_lower": dual_lower,
                "dual_upper": dual_upper,
            },
            metrics={
                "objective": objective,
                "equality_linf": max_abs(data.eq_matrix @ primal - data.eq_rhs),
                "lower_violation_linf": max_abs(jnp.maximum(data.lower - primal, zero)),
                "upper_violation_linf": max_abs(jnp.maximum(primal - data.upper, zero)),
                "stationarity_linf": max_abs(measures.dual_residual),
                "relative_gap": measures.relative_gap,
            },
            status=status,
            stats={"num_iterations": iters},
        )


def solve_qp(
    problem: QuadraticProgram,
    method: PrimalDualQP | None = None,
) -> Solution:
    """Functional convenience wrapper solving a :class:`QuadraticProgram`.

    Args:
        problem: Equality- and box-constrained quadratic or linear program.
        method: Configured :class:`PrimalDualQP` solver (defaults to ``PrimalDualQP()``).

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution`.
    """
    return solve(problem, PrimalDualQP() if method is None else method)


__all__ = [
    "OptimalityMeasures",
    "PrimalDualQP",
    "QPBackend",
    "QPData",
    "QuadraticProgram",
    "RuizScaling",
    "mpax_available",
    "optimality_measures",
    "project_box",
    "ruiz_equilibrate",
    "solve_qp",
]
