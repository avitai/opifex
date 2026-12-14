r"""Pure-JAX batched Levenberg-Marquardt nonlinear least-squares solver.

Solves weighted nonlinear least-squares problems

.. math::

    \theta^\star \in \arg\min_{\theta \in \mathbb{R}^p}
    \frac{1}{2} \|W^{1/2} r(\theta, d)\|_2^2, \qquad W = \operatorname{diag}(w),

inside :func:`jax.jit`, :func:`jax.vmap`, and :func:`jax.grad`, conforming to
:mod:`opifex.core.solver` and reusing :func:`opifex.core.solver.lsmr` and the shared
implicit tangent linear solvers in :mod:`opifex.core.solver`.

Algorithm
---------
* **Forward trust-ratio iteration** follows Madsen & Nielsen (2010, Algorithm 6.18) and
  Moré (1978, MINPACK), as one early-exiting loop that halts a batch once every element has
  converged. The loop runs as ``adjoint`` chooses, as in optimistix:
  :class:`~opifex.core.solver.ImplicitAdjoint` (default) runs it as
  :func:`jax.lax.while_loop`, and :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` runs
  it reverse-mode differentiable with checkpointed memory.
* **Three linear subproblem solvers** are supported:
  1. ``"qr"`` (default): thin Householder QR on the augmented damped system
     :math:`\begin{bmatrix} W^{1/2} J \\ \sqrt{\mu}\,\operatorname{diag}(s) \end{bmatrix}
     \delta = \begin{bmatrix} -W^{1/2} r \\ 0 \end{bmatrix}`, avoiding forming
     :math:`J^\top W J` so :math:`\kappa(J)` is never squared in ``float32``.
  2. ``"cholesky"``: Cholesky factorization of the damped normal equations
     :math:`(J^\top W J + \mu\,\operatorname{diag}(s^2))\,\delta = -J^\top W r`.
  3. ``"lsmr"``: matrix-free Golub-Kahan bidiagonalization via
     :func:`opifex.core.solver.lsmr` (Fong & Saunders 2011) using only
     :func:`jax.linearize` and :func:`jax.linear_transpose`, never materializing
     :math:`J \in \mathbb{R}^{m \times p}`.
* **Jacobian builds** for ``"qr"`` and ``"cholesky"``: by default forward mode over every
  basis vector of the whole residual, as lineax materialises an operator. A residual declared
  ``blockwise`` (groups of blocks: one block per entry of a group's data, such as a point or an
  observation, with a group per kind of block) is differentiated one block at a time, reverse
  mode for a block with fewer residuals than parameters, each group batched on its own, as
  jaxls builds its per-cost Jacobians; this avoids carrying every
  point's inner values in each of the :math:`p` forward passes when a residual nests derivatives
  of a model. ``jacobian_batch_size`` computes that many blocks or columns at a time, each chunk
  rematerialized, so the build and a reverse pass through it hold one chunk
  (:mod:`substrax.jacobians`).
* **Implicit differentiation** (``adjoint=ImplicitAdjoint()``, default) wraps the converged
  optimum in :func:`~opifex.core.solver.solve_custom_root_with_aux` on the stationarity
  system :math:`\nabla_\theta \Phi(\theta^\star) = J(\theta^\star)^\top W
  r(\theta^\star) = 0` (Blondel et al. 2022, Theorem 1) and solves the tangent linear
  system with the adjoint's ``linear_solver`` (defaulting to
  :func:`~opifex.core.solver.dense_tangent_solve`), returning ``NaN`` tangents on singular
  Hessians or unconverged solves; this is the only mode documented to compute
  :math:`\mathrm{d}\theta^\star / \mathrm{d}d`, in forward and reverse mode.
  ``adjoint=RecursiveCheckpointAdjoint()`` differentiates the executed finite trust-ratio
  iterations (Christianson 1994) in reverse mode, without claiming derivative convergence to
  :math:`\mathrm{d}\theta^\star / \mathrm{d}d` when the primal stopping rule halts early.

* **Optional box constraints** (``lower_bounds`` / ``upper_bounds`` on
  :class:`NonlinearLeastSquaresProblem`) use Coleman-Li affine-scaling trust-region steps
  (Branch, Coleman & Li 1999; Bellavia, Macconi & Morini 2006) with projected-Cauchy
  safeguard so every iterate stays feasible without Jacobian collapse at active bounds.
  Implicit differentiation uses the curvature-scaled projected-gradient fixed-point
  residual :math:`F(\theta) = \theta - \Pi_{[l, u]}(\theta - \eta_0 \nabla_\theta
  \Phi(\theta)) = 0` (Blondel et al. 2022, Theorem 1), giving exact sensitivities at both
  interior and active-bound optima.

References:
    * Branch, M. A., Coleman, T. F., & Li, Y. (1999). "A Subspace, Interior, and
      Conjugate Gradient Method for Large-Scale Bound-Constrained Minimization Problems."
      *SIAM J. Sci. Comput.* 21(1), 1-23.
    * Bellavia, S., Macconi, M., & Morini, B. (2006). "An affine scaling trust-region
      approach to bound-constrained nonlinear systems." *IMA J. Numer. Anal.* 26(3),
      501-522.
    * Marquardt, D. W. (1963). "An Algorithm for Least-Squares Estimation of Nonlinear
      Parameters." *J. Soc. Indust. Appl. Math.* 11(2), 431-441.
    * Moré, J. J. (1978). "The Levenberg-Marquardt algorithm: Implementation and theory."
      *Numerical Analysis*, Lecture Notes in Mathematics 630, 105-116.
    * Nielsen, H. B. (1999). *Damping Parameter in Marquardt's Method*. Technical Report
      IMM-REP-1999-05, Technical University of Denmark.
    * Conn, A. R., Gould, N. I. M., & Toint, P. L. (2000). *Trust-Region Methods*. SIAM,
      §17.4.2, Eq. 17.4.4.
    * Madsen, K., & Nielsen, H. B. (2010). *Introduction to Optimization and Data
      Fitting*. Technical University of Denmark, §6.3, Algorithm 6.18.
    * Blondel, M., et al. (2022). "Efficient and Modular Implicit Differentiation."
      *NeurIPS* 35, 5230-5242.
"""

from collections.abc import Callable
from typing import Any, cast, Literal, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import optax
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.jacobians import block_jacobian, JacobianMode, materialize_linear_map
from substrax.solver import Status

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    cast_inexact_pytree,
    infer_inexact_dtype,
    solve_custom_root_with_aux,
)
from opifex.core.solver.lsmr import lsmr
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution
from opifex.solvers._box_bounds import (
    BoxBounds,
    coleman_li_scaling,
    prepare_box_bounds,
    projected_cauchy_step,
    projected_gradient_norm,
    safe_box_project,
    select_best_feasible_step,
    solve_scaled_cholesky_step,
    solve_scaled_qr_step,
)


LinearSolverKind = Literal["qr", "cholesky", "lsmr"]
ScalingKind = Literal["marquardt", "identity"]


class NonlinearLeastSquaresProblem(Problem):
    r"""Weighted nonlinear least-squares problem :math:`\frac{1}{2} \|W^{1/2} r(\theta, d)\|_2^2`.

    Instance arrays (``initial_params``, ``data``, ``weights``) are pytree leaves so
    batches of curve fits compile once under :func:`jax.vmap` and differentiate with
    respect to observations or weights; ``residual_fn`` is static metadata.

    Attributes:
        residual_fn: Callable ``(params, data) -> residuals`` (or ``(params,) -> residuals``
            when ``data`` is ``None``); for a ``blockwise`` residual, a tuple of block
            functions ``(params, block) -> residuals``, one per group.
        initial_params: Initial parameter pytree :math:`\theta_0`.
        data: Optional problem data pytree passed to ``residual_fn``; for a ``blockwise``
            residual, a tuple of one pytree per group, whose leaves' leading axis indexes that
            group's blocks.
        weights: Optional non-negative observation weights broadcastable to the
            flattened residual vector. ``None`` corresponds to unit weights.
        blockwise: Whether the residual is given as groups of blocks: group ``g`` calls
            ``residual_fn[g](params, block)`` for each entry along the leading axis of
            ``data[g]``, every block of a group the same shape, so the solver builds the
            Jacobian one block at a time, each group batched on its own (jaxls's cost groups).
            The residual vector is the groups' blocks concatenated in order.
        lower_bounds: Optional elementwise lower bounds (``None``, scalar, or pytree matching
            ``initial_params``; use ``-inf`` for unbounded coordinates).
        upper_bounds: Optional elementwise upper bounds (``None``, scalar, or pytree matching
            ``initial_params``; use ``+inf`` for unbounded coordinates).
    """

    residual_fn: Callable[..., jax.Array] | tuple[Callable[..., jax.Array], ...] = struct.field(
        pytree_node=False
    )
    initial_params: Any
    data: Any = None
    weights: jax.Array | None = None
    blockwise: bool = struct.field(pytree_node=False, default=False)
    lower_bounds: Any = None
    upper_bounds: Any = None


class LevenbergMarquardt(Method[NonlinearLeastSquaresProblem]):
    r"""Madsen-Nielsen / Moré damped Gauss-Newton solver with implicit differentiation.

    All configuration fields are static metadata (``pytree_node=False``), so one compiled
    XLA program serves arbitrary batches of problem instances.

    Attributes:
        max_iterations: Static outer iteration budget.
        gtol: Infinity-norm tolerance on the normal-equation gradient :math:`J^\top W r`.
        xtol: Relative parameter-step norm tolerance.
        ftol: Relative residual-vector change tolerance (gated by trust-ratio quality
            :math:`\rho > 0.25`).
        initial_damping: Initial damping factor :math:`\tau > 0` (scaled by
            :math:`\max \operatorname{diag}(J^\top W J)` under ``scaling="identity"``
            for ``"qr"`` and ``"cholesky"``; applied directly as an absolute shift under
            matrix-free ``"lsmr"``).
        damping_up: Initial multiplicative growth factor :math:`\nu_0 > 1` on rejected steps.
        damping_down: Minimum shrink factor :math:`\in (0, 1)` in Nielsen's cubic rule.
        linear_solver: Subproblem solver: ``"qr"`` (augmented Householder QR, default),
            ``"cholesky"`` (normal-equations Cholesky), or ``"lsmr"`` (matrix-free
            :func:`opifex.core.solver.lsmr`).
        scaling: Trust-region diagonal scaling: ``"marquardt"`` (Moré 1978 monotone column
            norms, default) or ``"identity"`` (Madsen & Nielsen 2010).
        lsmr_iterations: Static Krylov iteration budget when ``linear_solver="lsmr"``.
        jacobian_mode: How a ``blockwise`` residual's Jacobian is built, block by block:
            ``"auto"`` (reverse mode for a block with fewer residuals than parameters, forward
            mode otherwise), ``"forward"`` or ``"reverse"``. Only ``"auto"`` applies to a
            residual that is not blockwise, whose Jacobian is built by forward mode.
        jacobian_batch_size: ``None`` builds every block or column in one :func:`jax.vmap`; an
            int builds that many at a time, each chunk rematerialized, bounding the memory of
            the build and of a reverse pass through it. Ignored by ``"lsmr"``.
        adjoint: How the fit is differentiated, as in optimistix:
            :class:`~opifex.core.solver.ImplicitAdjoint` (default) differentiates
            :math:`\theta^\star` via :func:`jax.lax.custom_root` on
            :math:`\nabla_\theta \Phi(\theta) = 0`, solving with its ``linear_solver``
            (:func:`~opifex.core.solver.dense_tangent_solve` by default; pass
            :func:`~opifex.core.solver.lsmr_tangent_solve` or
            :func:`~opifex.core.solver.gmres_tangent_solve` for matrix-free tangents);
            :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` differentiates the
            executed finite iterations in reverse mode.
    """

    max_iterations: int = struct.field(pytree_node=False, default=50)
    gtol: float = struct.field(pytree_node=False, default=1e-8)
    xtol: float = struct.field(pytree_node=False, default=1e-8)
    ftol: float = struct.field(pytree_node=False, default=1e-8)
    initial_damping: float = struct.field(pytree_node=False, default=1e-3)
    damping_up: float = struct.field(pytree_node=False, default=2.0)
    damping_down: float = struct.field(pytree_node=False, default=1.0 / 3.0)
    linear_solver: LinearSolverKind = struct.field(pytree_node=False, default="qr")
    scaling: ScalingKind = struct.field(pytree_node=False, default="marquardt")
    lsmr_iterations: int = struct.field(pytree_node=False, default=32)
    jacobian_mode: JacobianMode = struct.field(pytree_node=False, default="auto")
    jacobian_batch_size: int | None = struct.field(pytree_node=False, default=None)
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint = struct.field(
        pytree_node=False, default_factory=ImplicitAdjoint
    )

    def _validate_configuration(self) -> None:
        """Validate static solver hyperparameters on the host at trace time."""
        if min(self.max_iterations, self.lsmr_iterations) < 1:
            msg = "max_iterations and lsmr_iterations must be at least 1"
            raise ValueError(msg)
        _validate_positive_scalars(
            {
                "gtol": self.gtol,
                "xtol": self.xtol,
                "ftol": self.ftol,
                "initial_damping": self.initial_damping,
            }
        )
        if self.damping_up <= 1.0 or not 0.0 < self.damping_down < 1.0:
            msg = "damping_up must exceed 1.0 and damping_down must lie in (0, 1)"
            raise ValueError(msg)
        if self.scaling not in ("marquardt", "identity"):
            msg = f"scaling must be 'marquardt' or 'identity', got {self.scaling!r}"
            raise ValueError(msg)
        validate_solver_options(self.linear_solver, self.jacobian_mode, self.jacobian_batch_size)
        if not isinstance(self.adjoint, (ImplicitAdjoint, RecursiveCheckpointAdjoint)):
            msg = (
                "adjoint must be ImplicitAdjoint or RecursiveCheckpointAdjoint, "
                f"got {type(self.adjoint).__name__}"
            )
            raise TypeError(msg)

    def solve(self, problem: NonlinearLeastSquaresProblem) -> Solution:
        """Solve ``problem`` and return a traced :class:`~opifex.core.solver.solution.Solution`.

        Args:
            problem: Nonlinear least-squares problem instance.

        Returns:
            Solution carrying ``fields={"params": ..., "residuals": ...}``,
            ``metrics={"cost": ..., "grad_inf_norm": ..., "final_damping": ...}``,
            traced ``status``, and ``stats={"num_iterations": ...}``.
        """
        self._validate_configuration()
        _validate_blockwise_problem(problem, self.jacobian_mode)
        dtype = infer_inexact_dtype(problem.initial_params, problem.data, problem.weights)
        init_typed = cast_inexact_pytree(problem.initial_params, dtype)
        theta0_raw, unravel_typed = ravel_pytree(init_typed)
        bounds = prepare_box_bounds(problem.lower_bounds, problem.upper_bounds, init_typed, dtype)
        theta0 = (
            theta0_raw
            if bounds is None
            else jnp.where(
                bounds.valid, safe_box_project(theta0_raw, bounds.lower, bounds.upper), theta0_raw
            )
        )
        residual = (
            _blockwise_residual(problem, unravel_typed, theta0, self)
            if problem.blockwise
            else _whole_residual(problem, unravel_typed, theta0, self)
        )
        raw_eval, sqrt_w, weighted_eval = residual.raw, residual.sqrt_w, residual.value

        def loss_fn(theta_vec: jax.Array) -> jax.Array:
            r"""Scalar weighted least-squares objective :math:`\frac{1}{2}\|W^{1/2}r\|_2^2`."""
            rw = weighted_eval(theta_vec)
            return 0.5 * jnp.sum(rw * rw)

        grad_loss = jax.grad(loss_fn)

        def optimality_fn(theta_vec: jax.Array) -> jax.Array:
            """Stationarity map vanishing at the constrained or unconstrained optimum."""
            grad = grad_loss(theta_vec)
            if bounds is None:
                return grad
            eta0 = _estimate_projected_step_scale(theta_vec, residual, self.linear_solver)
            step = theta_vec - eta0 * grad
            pg_res = theta_vec - safe_box_project(step, bounds.lower, bounds.upper)
            return jnp.where(bounds.valid, pg_res, grad)

        if isinstance(self.adjoint, ImplicitAdjoint):

            def _forward_lm(
                init_vec: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                """Run the primal Levenberg-Marquardt loop for ``solve_custom_root_with_aux``."""
                sol_vec, (st_i32, n_i32, damp) = _run_lm_loop(init_vec, residual, self, bounds)
                return sol_vec, st_i32, n_i32, damp

            theta_star, status, steps, final_damping = solve_custom_root_with_aux(
                optimality_fn,
                theta0,
                _forward_lm,
                self.adjoint.linear_solver,
            )
        else:
            theta_star, (status, steps, final_damping) = _run_lm_loop(
                theta0, residual, self, bounds
            )

        final_raw_res = raw_eval(theta_star)
        final_res_w = sqrt_w * final_raw_res
        final_cost = 0.5 * jnp.sum(final_res_w * final_res_w)
        final_grad = grad_loss(theta_star)

        return Solution(
            fields={
                "params": unravel_typed(theta_star),
                "residuals": final_raw_res,
            },
            metrics={
                "cost": final_cost,
                "grad_inf_norm": projected_gradient_norm(theta_star, final_grad, bounds),
                "final_damping": final_damping,
            },
            status=status,
            stats={"num_iterations": steps},
        )


class _LMCarry(struct.PyTreeNode):
    """Internal loop state for one Levenberg-Marquardt solve."""

    theta: jax.Array
    res_w: jax.Array
    cost: jax.Array
    jac_w: jax.Array
    grad: jax.Array
    col_scale: jax.Array
    damping: jax.Array
    nu: jax.Array
    status: jax.Array
    steps: jax.Array


def _call_residual(
    residual_fn: Callable[..., jax.Array],
    params: Any,
    data: Any,
) -> jax.Array:
    """Invoke ``residual_fn`` with ``(params, data)`` or ``(params,)`` when ``data`` is ``None``."""
    return jnp.asarray(call_unary_or_binary(residual_fn, params, data)).reshape(-1)


class _WeightedResidual(NamedTuple):
    r"""The weighted residual :math:`W^{1/2} r(\theta)` and how its Jacobian is built.

    Attributes:
        raw: Unweighted flattened residual :math:`r(\theta)`.
        sqrt_w: Zero-safe square root of the observation weights, one per residual.
        value: Weighted residual :math:`W^{1/2} r(\theta)`.
        derivatives: ``theta -> (W^{1/2} r, W^{1/2} J)``, the residual and its Jacobian.
    """

    raw: Callable[[jax.Array], jax.Array]
    sqrt_w: jax.Array
    value: Callable[[jax.Array], jax.Array]
    derivatives: Callable[[jax.Array], tuple[jax.Array, jax.Array]]


def _whole_residual(
    problem: NonlinearLeastSquaresProblem,
    unravel: Callable[[jax.Array], Any],
    theta0: jax.Array,
    method: LevenbergMarquardt,
) -> _WeightedResidual:
    """A residual evaluated whole; J by forward mode over every basis vector, chunked or not."""
    dtype = theta0.dtype

    residual_fn = _whole_function(problem.residual_fn)

    def raw(theta: jax.Array) -> jax.Array:
        return _call_residual(residual_fn, unravel(theta), problem.data).astype(dtype)

    sqrt_w = _prepare_sqrt_weights(problem.weights, jax.eval_shape(raw, theta0).shape[0], dtype)

    def value(theta: jax.Array) -> jax.Array:
        return sqrt_w * raw(theta)

    def derivatives(theta: jax.Array) -> tuple[jax.Array, jax.Array]:
        res_w, lin = jax.linearize(value, theta)
        jac_w = materialize_linear_map(
            lin, theta.shape[0], dtype, batch_size=method.jacobian_batch_size
        )
        return res_w, jac_w

    return _WeightedResidual(raw=raw, sqrt_w=sqrt_w, value=value, derivatives=derivatives)


def _group_block_residual(
    fn: Callable[..., jax.Array], unravel: Callable[[jax.Array], Any], dtype: jnp.dtype
) -> Callable[[jax.Array, Any], jax.Array]:
    """One group's block residual on the flat parameter vector, flattened and cast to ``dtype``."""

    def block_residual(theta: jax.Array, block: Any) -> jax.Array:
        return jnp.asarray(fn(unravel(theta), block)).reshape(-1).astype(dtype)

    return block_residual


def _flat_group(
    block_residual: Callable[[jax.Array, Any], jax.Array], data: Any
) -> Callable[[jax.Array], jax.Array]:
    """One group's residuals for every block of ``data``, flattened in block order."""

    def group_raw(theta: jax.Array) -> jax.Array:
        return jax.vmap(block_residual, in_axes=(None, 0))(theta, data).reshape(-1)

    return group_raw


def _weighted(
    block_residual: Callable[[jax.Array, Any], jax.Array],
) -> Callable[[jax.Array, tuple[Any, jax.Array]], jax.Array]:
    """The block residual times its blocks' weight square roots, which travel as data."""

    def weighted_block(theta: jax.Array, block_and_weight: tuple[Any, jax.Array]) -> jax.Array:
        block, block_sqrt_w = block_and_weight
        return block_sqrt_w * block_residual(theta, block)

    return weighted_block


def _blockwise_residual(
    problem: NonlinearLeastSquaresProblem,
    unravel: Callable[[jax.Array], Any],
    theta0: jax.Array,
    method: LevenbergMarquardt,
) -> _WeightedResidual:
    """Residual groups of blocks, each group batched on its own; J one block at a time (jaxls).

    Group ``g`` is ``residual_fn[g](params, block)`` over the leading axis of ``data[g]``. The
    residual vector and the Jacobian's rows are the groups' blocks concatenated in order, as
    jaxls stacks its cost groups (``src/jaxls/_problem.py:286-296``, ``:786-820``).
    """
    dtype = theta0.dtype
    blocks = tuple(
        (_group_block_residual(fn, unravel, dtype), data)
        for fn, data in zip(_block_functions(problem.residual_fn), problem.data, strict=True)
    )

    group_raws = tuple(_flat_group(fn, data) for fn, data in blocks)

    def raw(theta: jax.Array) -> jax.Array:
        return jnp.concatenate([group_raw(theta) for group_raw in group_raws])

    sizes = [jax.eval_shape(group_raw, theta0).shape[0] for group_raw in group_raws]
    sqrt_w = _prepare_sqrt_weights(problem.weights, sum(sizes), dtype)
    group_weights = []
    start = 0
    for (_, data), size in zip(blocks, sizes, strict=True):
        n_blocks = jax.tree.leaves(data)[0].shape[0]
        group_weights.append(sqrt_w[start : start + size].reshape(n_blocks, size // n_blocks))
        start += size

    def value(theta: jax.Array) -> jax.Array:
        return sqrt_w * raw(theta)

    def derivatives(theta: jax.Array) -> tuple[jax.Array, jax.Array]:
        rows = [
            block_jacobian(
                _weighted(fn),
                theta,
                (data, block_sqrt_w),
                mode=method.jacobian_mode,
                batch_size=method.jacobian_batch_size,
            ).reshape(-1, theta.shape[0])
            for (fn, data), block_sqrt_w in zip(blocks, group_weights, strict=True)
        ]
        return value(theta), jnp.concatenate(rows, axis=0)

    return _WeightedResidual(raw=raw, sqrt_w=sqrt_w, value=value, derivatives=derivatives)


def _linearize_matrix_free(
    weighted_eval: Callable[[jax.Array], jax.Array],
    theta: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate weighted residual and VJP gradient without materializing the Jacobian."""
    res_w, lin = jax.linearize(weighted_eval, theta)
    vjp_fn = jax.linear_transpose(lin, theta)
    (grad,) = vjp_fn(res_w)
    empty_jac = jnp.zeros((0, theta.shape[0]), dtype=theta.dtype)
    return res_w, empty_jac, grad


def _eval_derivatives(
    residual: _WeightedResidual,
    theta: jax.Array,
    linear_solver: LinearSolverKind,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Weighted residual, Jacobian and gradient, by the build ``linear_solver`` needs."""
    if linear_solver == "lsmr":
        return _linearize_matrix_free(residual.value, theta)
    res_w, jac_w = residual.derivatives(theta)
    return res_w, jac_w, jac_w.T @ res_w


def _solve_qr_step(
    jac_w: jax.Array,
    res_w: jax.Array,
    col_scale: jax.Array,
    damping: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Solve augmented damped least-squares step via thin Householder QR (Moré 1978)."""
    num_obs = res_w.shape[0]
    sqrt_mu_diag = jnp.diag(jnp.sqrt(damping) * col_scale)
    aug_jac = jnp.concatenate([jac_w, sqrt_mu_diag], axis=0)
    q_mat, r_tri = jsp_linalg.qr(aug_jac, mode="economic")
    rhs_proj = -(q_mat[:num_obs, :].T @ res_w)
    delta = jsp_linalg.solve_triangular(r_tri, rhs_proj, lower=False)
    return delta, jac_w @ delta


def _solve_cholesky_step(
    jac_w: jax.Array,
    grad: jax.Array,
    col_scale: jax.Array,
    damping: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Solve damped normal equations via Cholesky with safe ridge fallback."""
    dtype = grad.dtype
    jtj = jac_w.T @ jac_w
    lhs = jtj + damping * jnp.diag(col_scale * col_scale)
    neg_grad = -grad
    cho_fac = jsp_linalg.cho_factor(lhs, lower=True)
    delta_cho = jsp_linalg.cho_solve(cho_fac, neg_grad)
    ridge = jnp.finfo(dtype).eps * jnp.maximum(jnp.max(jnp.diag(jtj)), jnp.asarray(1.0, dtype))
    delta_lu = jnp.linalg.solve(lhs + ridge * jnp.eye(grad.shape[0], dtype=dtype), neg_grad)
    delta = jnp.where(jnp.all(jnp.isfinite(delta_cho)), delta_cho, delta_lu)
    return delta, jac_w @ delta


def _solve_lsmr_step(
    weighted_eval: Callable[[jax.Array], jax.Array],
    theta: jax.Array,
    res_w: jax.Array,
    damping: jax.Array,
    lsmr_iterations: int,
) -> tuple[jax.Array, jax.Array]:
    """Solve matrix-free damped least squares via :func:`opifex.core.solver.lsmr`."""
    _, jvp_fn = jax.linearize(weighted_eval, theta)
    vjp_fn = jax.linear_transpose(jvp_fn, theta)
    delta = lsmr(
        matvec=jvp_fn,
        matvec_transpose=lambda u: vjp_fn(u)[0],
        rhs=-res_w,
        dim_cols=theta.shape[0],
        num_matvecs=lsmr_iterations,
        damping=cast("Any", jnp.sqrt(damping)),
    )
    return delta, jvp_fn(delta)


def _estimate_projected_step_scale(
    theta_vec: jax.Array,
    residual: _WeightedResidual,
    linear_solver: LinearSolverKind,
) -> jax.Array:
    """Estimate stop-gradient inverse curvature scale ``eta0`` for bounded implicit AD.

    Normalizing the projected-gradient residual ``theta - proj(theta - eta0 * grad)`` by
    the local Gauss-Newton curvature keeps the free-variable Hessian block and active-variable
    identity block on comparable scales inside ``dense_tangent_solve``.
    """
    theta_sg = jax.lax.stop_gradient(theta_vec)
    dtype = theta_vec.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    if linear_solver == "lsmr":
        norm_factor = jnp.sqrt(jnp.maximum(jnp.asarray(theta_sg.size, dtype=dtype), one))
        u = jnp.ones_like(theta_sg) / norm_factor
        _, jvp_fn = jax.linearize(residual.value, theta_sg)
        ju = jvp_fn(u)
        curv = jnp.sum(ju * ju)
    else:
        _, jac_w = residual.derivatives(theta_sg)
        curv = jnp.max(jnp.sum(jac_w * jac_w, axis=0))
    safe_curv = jnp.where(jnp.isfinite(curv) & (curv > eps), jnp.clip(curv, eps, one / eps), one)
    return jax.lax.stop_gradient(one / safe_curv)


def _solve_bounded_lsmr_step(
    carry: _LMCarry,
    weighted_eval: Callable[[jax.Array], jax.Array],
    method: LevenbergMarquardt,
    bounds: BoxBounds,
    d_scale: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Solve matrix-free Coleman-Li scaled step with projected Cauchy safeguard."""
    _, jvp_fn = jax.linearize(weighted_eval, carry.theta)
    vjp_fn = jax.linear_transpose(jvp_fn, carry.theta)
    delta_hat = lsmr(
        matvec=lambda u: jvp_fn(d_scale * u),
        matvec_transpose=lambda v: d_scale * vjp_fn(v)[0],
        rhs=-carry.res_w,
        dim_cols=carry.theta.shape[0],
        num_matvecs=method.lsmr_iterations,
        damping=cast("Any", jnp.sqrt(carry.damping)),
    )
    delta_cl = (
        safe_box_project(carry.theta + d_scale * delta_hat, bounds.lower, bounds.upper)
        - carry.theta
    )
    j_delta_cl = jvp_fn(delta_cl)
    direction = (d_scale * d_scale) * carry.grad
    j_dir = jvp_fn(direction)
    delta_c = projected_cauchy_step(
        carry.theta, carry.grad, j_dir, carry.col_scale, carry.damping, bounds, direction
    )
    j_delta_c = jvp_fn(delta_c)
    return select_best_feasible_step(carry.grad, ((delta_cl, j_delta_cl), (delta_c, j_delta_c)))


def _compute_bounded_trial_step(
    carry: _LMCarry,
    residual: _WeightedResidual,
    method: LevenbergMarquardt,
    bounds: BoxBounds,
) -> tuple[jax.Array, jax.Array]:
    """Compute feasible Coleman-Li / projected-LM / Cauchy trial step inside ``[lower, upper]``."""
    d_scale, curvature = coleman_li_scaling(carry.theta, carry.grad, bounds)
    if method.linear_solver == "lsmr":
        return _solve_bounded_lsmr_step(carry, residual.value, method, bounds, d_scale)

    if method.linear_solver == "qr":
        raw_cl = solve_scaled_qr_step(
            carry.jac_w, carry.res_w, carry.col_scale, carry.damping, d_scale, curvature
        )
        raw_pgn, _ = _solve_qr_step(carry.jac_w, carry.res_w, carry.col_scale, carry.damping)
    else:
        raw_cl = solve_scaled_cholesky_step(
            carry.jac_w, carry.grad, carry.col_scale, carry.damping, d_scale, curvature
        )
        raw_pgn, _ = _solve_cholesky_step(carry.jac_w, carry.grad, carry.col_scale, carry.damping)

    delta_cl = safe_box_project(carry.theta + raw_cl, bounds.lower, bounds.upper) - carry.theta
    delta_pgn = safe_box_project(carry.theta + raw_pgn, bounds.lower, bounds.upper) - carry.theta
    direction = (d_scale * d_scale) * carry.grad
    delta_c = projected_cauchy_step(
        carry.theta,
        carry.grad,
        carry.jac_w @ direction,
        carry.col_scale,
        carry.damping,
        bounds,
        direction,
    )
    return select_best_feasible_step(
        carry.grad,
        (
            (delta_cl, carry.jac_w @ delta_cl),
            (delta_pgn, carry.jac_w @ delta_pgn),
            (delta_c, carry.jac_w @ delta_c),
        ),
    )


def _compute_trial_step(
    carry: _LMCarry,
    residual: _WeightedResidual,
    method: LevenbergMarquardt,
    bounds: BoxBounds | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute trial parameter increment ``delta`` and linearized residual step ``J_w @ delta``."""
    if bounds is not None:
        return _compute_bounded_trial_step(carry, residual, method, bounds)
    if method.linear_solver == "qr":
        return _solve_qr_step(carry.jac_w, carry.res_w, carry.col_scale, carry.damping)
    if method.linear_solver == "cholesky":
        return _solve_cholesky_step(carry.jac_w, carry.grad, carry.col_scale, carry.damping)
    return _solve_lsmr_step(
        residual.value,
        carry.theta,
        carry.res_w,
        carry.damping,
        method.lsmr_iterations,
    )


def _update_column_scale(
    prev_scale: jax.Array,
    jac_w: jax.Array,
    scaling: ScalingKind,
    linear_solver: LinearSolverKind,
) -> jax.Array:
    """Update monotone column-norm diagonal scaling (Moré 1978, §5)."""
    if scaling == "identity" or linear_solver == "lsmr":
        return prev_scale
    col_norms = jnp.sqrt(jnp.sum(jac_w * jac_w, axis=0))
    return jnp.maximum(prev_scale, col_norms)


def _classify_step_status(
    *,
    finite_state: jax.Array,
    pre_grad_ok: jax.Array,
    grad_upd_inf: jax.Array,
    cauchy_converged: jax.Array,
    overdamped_away_from_min: jax.Array,
    damping_overflow: jax.Array,
    gtol: float,
) -> jax.Array:
    """Map step diagnostics to a traced :class:`~substrax.solver.Status` code."""
    stalled_code = jnp.where(
        overdamped_away_from_min,
        jnp.asarray(Status.STALLED, dtype=jnp.int32),
        jnp.asarray(Status.STALLED_SUCCESS, dtype=jnp.int32),
    )
    cand_status = jnp.asarray(Status.DEFAULT, dtype=jnp.int32)
    cand_status = jnp.where(damping_overflow | cauchy_converged, stalled_code, cand_status)
    cand_status = jnp.where(
        grad_upd_inf <= gtol,
        jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
        cand_status,
    )
    cand_status = jnp.where(
        pre_grad_ok,
        jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
        cand_status,
    )
    return jnp.where(
        ~finite_state,
        jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
        cand_status,
    )


def _lm_active_step(
    carry: _LMCarry,
    residual: _WeightedResidual,
    method: LevenbergMarquardt,
    bounds: BoxBounds | None = None,
) -> _LMCarry:
    """Execute one Madsen-Nielsen (2010, Algorithm 6.18) trust-ratio step on an active problem."""
    dtype = carry.theta.dtype
    eps = jnp.finfo(dtype).eps

    finite_state = (
        jnp.all(jnp.isfinite(carry.theta))
        & jnp.isfinite(carry.cost)
        & jnp.all(jnp.isfinite(carry.grad))
    )
    grad_inf = projected_gradient_norm(carry.theta, carry.grad, bounds)
    pre_grad_ok = grad_inf <= method.gtol

    delta, j_delta = _compute_trial_step(carry, residual, method, bounds)
    step_norm = optax.safe_norm(delta, 0.0)
    step_tol = method.xtol * (method.xtol + optax.safe_norm(carry.theta, 0.0))
    # Madsen & Nielsen (2010, Algorithm 6.18): parameter-step convergence check.
    xtol_converged = step_norm <= step_tol

    theta_cand = (
        carry.theta + delta
        if bounds is None
        else safe_box_project(carry.theta + delta, bounds.lower, bounds.upper)
    )
    res_cand = residual.value(theta_cand)
    cost_cand = 0.5 * jnp.sum(res_cand * res_cand)

    # Factored quadratic model reduction and difference-of-squares objective reduction
    # with Conn, Gould & Toint (2000, §17.4.2, Eq. 17.4.4) rounding offset 10 * eps * max(cost, 1).
    pred_reduction = -jnp.dot(delta, carry.grad) - 0.5 * jnp.sum(j_delta * j_delta)
    actual_reduction = 0.5 * jnp.sum((carry.res_w - res_cand) * (carry.res_w + res_cand))
    delta_f = 10.0 * eps * jnp.maximum(carry.cost, jnp.asarray(1.0, dtype=dtype))
    has_pred = pred_reduction > jnp.asarray(0.0, dtype=dtype)
    safe_pred = jnp.where(has_pred, pred_reduction + delta_f, jnp.asarray(1.0, dtype=dtype))
    rho = jnp.where(
        has_pred,
        jnp.clip((actual_reduction + delta_f) / safe_pred, -10.0, 10.0),
        jnp.asarray(0.0, dtype=dtype),
    )
    accept = (
        (~xtol_converged)
        & has_pred
        & (rho > 0.0)
        & jnp.isfinite(cost_cand)
        & jnp.all(jnp.isfinite(res_cand))
    )

    def accepted_derivs(th_c: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Re-linearize only when the trial step is accepted."""
        _, j_c, g_c = _eval_derivatives(residual, th_c, method.linear_solver)
        s_c = _update_column_scale(carry.col_scale, j_c, method.scaling, method.linear_solver)
        return j_c, g_c, s_c

    jac_upd, grad_upd, scale_upd = jax.lax.cond(
        accept,
        accepted_derivs,
        lambda _: (carry.jac_w, carry.grad, carry.col_scale),
        theta_cand,
    )
    theta_upd = jnp.where(accept, theta_cand, carry.theta)
    res_upd = jnp.where(accept, res_cand, carry.res_w)
    cost_upd = jnp.where(accept, cost_cand, carry.cost)

    # Nielsen (1999) smooth cubic shrink on acceptance; geometric growth on rejection.
    cubic_shrink = jnp.maximum(
        jnp.asarray(method.damping_down, dtype=dtype),
        1.0 - (2.0 * rho - 1.0) ** 3,
    )
    damping_acc = jnp.maximum(carry.damping * cubic_shrink, eps)
    damping_rej = jnp.minimum(carry.damping * carry.nu, jnp.asarray(1e16, dtype=dtype))
    damping_upd = jnp.where(accept, damping_acc, damping_rej)
    nu_upd = jnp.where(accept, jnp.asarray(method.damping_up, dtype=dtype), 2.0 * carry.nu)

    # Residual-space Cauchy check gated by trust-ratio quality rho > 0.25 (Moré 1978).
    res_tol = method.ftol * (method.ftol + optax.safe_norm(res_cand, 0.0))
    ftol_converged = (
        accept & (rho > 0.25) & (optax.safe_norm(res_cand - carry.res_w, 0.0) <= res_tol)
    )
    damping_overflow = (
        (~accept) & (~xtol_converged) & (damping_rej >= jnp.asarray(1e15, dtype=dtype))
    )
    grad_floor = jnp.sqrt(eps) * jnp.maximum(carry.cost, jnp.asarray(1.0, dtype=dtype))
    overdamped_away_from_min = (carry.damping >= jnp.asarray(1e12, dtype=dtype)) & (
        grad_inf > grad_floor
    )

    cand_status = _classify_step_status(
        finite_state=finite_state,
        pre_grad_ok=pre_grad_ok,
        grad_upd_inf=projected_gradient_norm(theta_upd, grad_upd, bounds),
        cauchy_converged=xtol_converged | ftol_converged,
        overdamped_away_from_min=overdamped_away_from_min,
        damping_overflow=damping_overflow,
        gtol=method.gtol,
    )

    take = finite_state & (~pre_grad_ok)
    return _LMCarry(
        theta=jnp.where(take, theta_upd, carry.theta),
        res_w=jnp.where(take, res_upd, carry.res_w),
        cost=jnp.where(take, cost_upd, carry.cost),
        jac_w=jnp.where(take, jac_upd, carry.jac_w),
        grad=jnp.where(take, grad_upd, carry.grad),
        col_scale=jnp.where(take, scale_upd, carry.col_scale),
        damping=jnp.where(take, damping_upd, carry.damping),
        nu=jnp.where(take, nu_upd, carry.nu),
        status=cand_status,
        steps=carry.steps + take.astype(jnp.int32),
    )


def _initial_scale_and_damping(
    jac_w: jax.Array,
    theta0: jax.Array,
    method: LevenbergMarquardt,
) -> tuple[jax.Array, jax.Array]:
    """Initialize column scaling and damping (Moré 1978; Madsen & Nielsen 2010)."""
    dtype = theta0.dtype
    tau = jnp.asarray(method.initial_damping, dtype=dtype)
    ones = jnp.ones((theta0.shape[0],), dtype=dtype)
    if method.linear_solver == "lsmr":
        return ones, tau
    col_sq = jnp.sum(jac_w * jac_w, axis=0)
    if method.scaling == "identity":
        max_diag = jnp.maximum(jnp.max(col_sq), jnp.asarray(1.0, dtype=dtype))
        return ones, tau * max_diag
    col_norms = jnp.sqrt(col_sq)
    return jnp.where(col_norms == 0.0, ones, col_norms), tau


def _run_lm_loop(
    theta0: jax.Array,
    residual: _WeightedResidual,
    method: LevenbergMarquardt,
    bounds: BoxBounds | None = None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """Run up to ``method.max_iterations`` trust-ratio steps with early termination."""
    dtype = theta0.dtype
    res0, jac0, grad0 = _eval_derivatives(residual, theta0, method.linear_solver)
    cost0 = 0.5 * jnp.sum(res0 * res0)
    col_scale0, damping0 = _initial_scale_and_damping(jac0, theta0, method)

    init_status = (
        jnp.asarray(Status.DEFAULT, dtype=jnp.int32)
        if bounds is None
        else jnp.where(
            bounds.valid,
            jnp.asarray(Status.DEFAULT, dtype=jnp.int32),
            jnp.asarray(Status.INITIAL_FAILURE, dtype=jnp.int32),
        )
    )
    init_carry = _LMCarry(
        theta=theta0,
        res_w=res0,
        cost=cost0,
        jac_w=jac0,
        grad=grad0,
        col_scale=col_scale0,
        damping=damping0,
        nu=jnp.asarray(method.damping_up, dtype=dtype),
        status=init_status,
        steps=jnp.asarray(0, dtype=jnp.int32),
    )

    def cond_fn(carry: _LMCarry) -> jax.Array:
        """Continue while the lane is unset and under ``max_iterations``."""
        return (carry.status == jnp.asarray(Status.DEFAULT, dtype=jnp.int32)) & (
            carry.steps < method.max_iterations
        )

    final_carry = method.adjoint.while_loop(
        cond_fn,
        lambda c: _lm_active_step(c, residual, method, bounds),
        init_carry,
        max_steps=method.max_iterations,
    )

    unset = final_carry.status == jnp.asarray(Status.DEFAULT, dtype=jnp.int32)
    final_grad_ok = (
        projected_gradient_norm(final_carry.theta, final_carry.grad, bounds) <= method.gtol
    )
    fallback_status = jnp.where(
        final_grad_ok,
        jnp.asarray(Status.SUCCESS, dtype=jnp.int32),
        jnp.asarray(Status.MAX_ITERS, dtype=jnp.int32),
    )
    status = jnp.where(unset, fallback_status, final_carry.status)
    status = jnp.where(
        jnp.all(jnp.isfinite(final_carry.theta)) & jnp.isfinite(final_carry.cost),
        status,
        jnp.asarray(Status.NONFINITE, dtype=jnp.int32),
    )
    return final_carry.theta, (status, final_carry.steps, final_carry.damping)


def _validate_positive_scalars(values: dict[str, float]) -> None:
    """Ensure every named scalar hyperparameter is strictly positive."""
    for name, val in values.items():
        if val <= 0.0:
            msg = f"{name} must be strictly positive, got {val}"
            raise ValueError(msg)


def validate_solver_options(linear_solver: str, mode: str, batch_size: int | None) -> None:
    """Refuse an unknown ``linear_solver`` or ``jacobian_mode``, or a non-positive batch size.

    Args:
        linear_solver: ``"qr"``, ``"cholesky"`` or ``"lsmr"``.
        mode: ``jacobian_mode``: ``"auto"``, ``"forward"`` or ``"reverse"``.
        batch_size: ``jacobian_batch_size``: ``None`` or a positive int.

    Raises:
        ValueError: If any of the three is outside those values.
    """
    if linear_solver not in ("qr", "cholesky", "lsmr"):
        msg = f"linear_solver must be 'qr', 'cholesky', or 'lsmr', got {linear_solver!r}"
        raise ValueError(msg)
    if mode not in ("auto", "forward", "reverse"):
        msg = f"jacobian_mode must be 'auto', 'forward' or 'reverse', got {mode!r}"
        raise ValueError(msg)
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        msg = f"jacobian_batch_size must be None or a positive int, got {batch_size!r}"
        raise ValueError(msg)


def _validate_blockwise_problem(problem: NonlinearLeastSquaresProblem, mode: str) -> None:
    """Refuse a malformed group tuple, and a Jacobian mode on a whole residual."""
    if problem.blockwise:
        _validate_residual_groups(problem.residual_fn, problem.data)
    elif mode != "auto":
        msg = f"jacobian_mode={mode!r} applies to a blockwise residual (blockwise=True)"
        raise ValueError(msg)


def _whole_function(
    residual_fn: Callable[..., jax.Array] | tuple[Callable[..., jax.Array], ...],
) -> Callable[..., jax.Array]:
    """The residual function of a residual that is not blockwise; refuses a tuple of groups."""
    if isinstance(residual_fn, tuple):
        msg = "a tuple of block functions is a blockwise residual: pass blockwise=True"
        raise TypeError(msg)
    return residual_fn


def _block_functions(
    residual_fn: Callable[..., jax.Array] | tuple[Callable[..., jax.Array], ...],
) -> tuple[Callable[..., jax.Array], ...]:
    """The block functions of a blockwise residual; refuses a single function."""
    if not isinstance(residual_fn, tuple):
        msg = "a blockwise residual is a tuple of block functions, one per group"
        raise TypeError(msg)
    return residual_fn


def _validate_residual_groups(residual_fn: Any, data: Any) -> None:
    """Refuse groups unless ``residual_fn`` and ``data`` are tuples of one non-zero length."""
    if data is None:
        msg = "a blockwise residual needs data: one pytree per group, leading axis the blocks"
        raise ValueError(msg)
    if not isinstance(residual_fn, tuple) or not isinstance(data, tuple):
        msg = (
            "a blockwise residual is a tuple of block functions with a tuple of their data, "
            f"got {type(residual_fn).__name__} and {type(data).__name__}"
        )
        raise TypeError(msg)
    if not residual_fn:
        msg = "a blockwise residual needs at least one group"
        raise ValueError(msg)
    if len(residual_fn) != len(data):
        msg = (
            f"a blockwise residual needs one data pytree per block function: {len(residual_fn)} "
            f"functions, {len(data)} data"
        )
        raise ValueError(msg)


def _prepare_sqrt_weights(
    weights: jax.Array | None,
    num_obs: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Broadcast observation weights and take a zero-safe elementwise square root."""
    if weights is None:
        return jnp.ones((num_obs,), dtype=dtype)
    raw_w = jnp.asarray(weights, dtype=dtype).reshape(-1)
    w_vec = jnp.broadcast_to(raw_w, (num_obs,))
    has_pos_w = w_vec > 0.0
    return jnp.where(has_pos_w, jnp.sqrt(jnp.where(has_pos_w, w_vec, 1.0)), 0.0)


def levenberg_marquardt(
    residual_fn: Callable[..., jax.Array] | tuple[Callable[..., jax.Array], ...],
    initial_params: Any,
    *,
    data: Any = None,
    weights: jax.Array | None = None,
    blockwise: bool = False,
    lower_bounds: Any = None,
    upper_bounds: Any = None,
    method: LevenbergMarquardt = LevenbergMarquardt(),
) -> Solution:
    r"""Functional convenience wrapper solving a nonlinear least-squares problem.

    Args:
        residual_fn: Residual function ``(params, data) -> residuals`` (or
            ``(params,) -> residuals`` when ``data`` is ``None``).
        initial_params: Initial parameter guess :math:`\theta_0`.
        data: Optional observation data pytree passed to ``residual_fn``.
        weights: Optional non-negative observation weights.
        blockwise: Whether ``residual_fn`` and ``data`` are tuples of residual groups, one
            block function and its blocks' data each (see :class:`NonlinearLeastSquaresProblem`).
        lower_bounds: Optional elementwise lower bounds (``None``, scalar, or pytree matching
            ``initial_params``; use ``-inf`` for unbounded coordinates).
        upper_bounds: Optional elementwise upper bounds (``None``, scalar, or pytree matching
            ``initial_params``; use ``+inf`` for unbounded coordinates).
        method: Configured :class:`LevenbergMarquardt` method instance.

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution`.
    """
    return solve(
        NonlinearLeastSquaresProblem(
            residual_fn=residual_fn,
            initial_params=initial_params,
            data=data,
            weights=weights,
            blockwise=blockwise,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
        ),
        method,
    )


__all__ = [
    "LevenbergMarquardt",
    "LinearSolverKind",
    "NonlinearLeastSquaresProblem",
    "ScalingKind",
    "levenberg_marquardt",
]
