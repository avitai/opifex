r"""Pure-JAX composite proximal-gradient (FISTA) solver and fractional-logit GLM.

Solves composite convex (and smooth-plus-proximal) optimization problems

.. math::

    x^\star \in \arg\min_{x} \; f(x, d) + g(x),

where :math:`f` is differentiable with Lipschitz-continuous gradient and :math:`g` admits an
efficient proximal operator :math:`\operatorname{prox}_{\eta g}(u) = \arg\min_z \{ \frac{1}{2\eta}
\|z - u\|_2^2 + g(z) \}`.

Algorithm
---------
* **Forward iteration** implements Nesterov-accelerated proximal gradient (FISTA; Beck &
  Teboulle 2009) with the gradient-scheme adaptive restart of O'Donoghue & Candès (2015),
  running inside :meth:`opifex.core.solver.AbstractAdjoint.while_loop`. When
  ``problem.lipschitz`` is supplied, a fixed step :math:`\eta = 1 / L` is used; when
  ``problem.lipschitz is None``, Beck & Teboulle (2009) majorization backtracking adapts
  :math:`\eta` per step.
* **Stopping criterion** monitors the step-normalized proximal-gradient mapping
  :math:`\|G_\eta(x)\|_\infty = \|x - \operatorname{prox}_{\eta g}(x - \eta \nabla f(x))\|_\infty
  / \eta`, which equals the active-set KKT subgradient residual independently of :math:`\eta`.
* **Implicit differentiation** (``adjoint=ImplicitAdjoint()``, default) wraps the converged
  fixed point in :func:`~opifex.core.solver.solve_custom_root_with_aux` using the invariant
  proximal fixed-point residual :math:`F(x) = x - \operatorname{prox}_{\eta_0 g}(x - \eta_0
  \nabla f(x)) = 0` at a fixed positive step :math:`\eta_0` (Blondel et al. 2022, Theorem 1),
  and solves the resulting non-symmetric linear tangent system via the adjoint's
  ``linear_solver`` (default :func:`~opifex.core.solver.dense_tangent_solve`).
  ``adjoint=RecursiveCheckpointAdjoint()`` differentiates through the executed iterations in
  reverse mode.
* **Fractional-logit GLM** (:func:`fractional_logit_smooth_loss`,
  :func:`fit_fractional_logit`) implements Papke & Wooldridge (1996) quasi-binomial regression
  for bounded continuous responses :math:`y \in [0, 1]` with ElasticNet regularization
  :math:`\lambda_1 \|w\|_1 + \frac{\lambda_2}{2} \|w\|_2^2` (Tibshirani 1996; Zou & Hastie
  2005), reusing :func:`optax.losses.sigmoid_binary_cross_entropy` and enforcing
  :math:`\lambda_1 > 0` or :math:`\lambda_2 > 0` to prevent complete-separation divergence
  (Albert & Anderson 1984).

References:
    * Albert, A., & Anderson, J. A. (1984). "On the existence of maximum likelihood estimates
      in logistic regression models." *Biometrika* 71(1), 1-10.
    * Papke, L. E., & Wooldridge, J. M. (1996). "Econometric methods for fractional response
      variables with an application to 401(k) plan participation rates." *J. Appl. Econometrics*
      11(6), 619-632.
    * Tibshirani, R. (1996). "Regression shrinkage and selection via the lasso." *J. R. Stat.
      Soc. B* 58(1), 267-288.
    * Zou, H., & Hastie, T. (2005). "Regularization and variable selection via the elastic net."
      *J. R. Stat. Soc. B* 67(2), 301-320.
    * Beck, A., & Teboulle, M. (2009). "A fast iterative shrinkage-thresholding algorithm for
      linear inverse problems." *SIAM J. Imaging Sci.* 2(1), 183-202.
    * Friedman, J., Hastie, T., & Tibshirani, R. (2010). "Regularization paths for generalized
      linear models via coordinate descent." *J. Stat. Softw.* 33(1), 1-22.
    * O'Donoghue, B., & Candès, E. (2015). "Adaptive restart for accelerated gradient schemes."
      *Found. Comput. Math.* 15(3), 715-732.
    * Blondel, M., et al. (2022). "Efficient and modular implicit differentiation."
      *NeurIPS* 35, 5230-5242.
"""

import inspect
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import struct
from jax.flatten_util import ravel_pytree
from substrax.solver import guard_unconverged_tangents, is_successful, Status

from opifex.core.solver.adjoint import ImplicitAdjoint, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    cast_inexact_pytree,
    infer_inexact_dtype,
    solve_custom_root_with_aux,
)
from opifex.core.solver.problem import Method, Problem, solve
from opifex.core.solver.solution import Solution
from opifex.core.solver.termination import (
    DEFAULT_MAX_NO_PROGRESS,
    is_no_progress_stalled,
    is_stationary,
    sufficient_decrease_cushion,
    termination_status,
    update_no_progress_count,
    validate_max_no_progress,
    validate_traced_tolerance,
)


_FRACTIONAL_MEAN_CLIP: float = 1e-6


def _soft_threshold_array(u: jax.Array, threshold: jax.Array | float) -> jax.Array:
    """Apply exact soft-thresholding with clean zero-kink and unconverged-NaN propagation.

    Multiplying by binary float masks ``(u > lam)`` and ``(u < -lam)`` yields zero derivative
    at the inactive boundary ``|u| <= lam`` for finite cotangents while preserving IEEE-754
    ``0.0 * NaN = NaN`` propagation when an outer status guard poisons reverse cotangents.
    Guarding ``(lam <= 0) & (u == 0)`` preserves unit derivative ``d/du = 1`` for unpenalized
    coordinates that land at zero.

    Args:
        u: Input floating array.
        threshold: Non-negative soft-thresholding scalar or broadcastable array.

    Returns:
        Soft-thresholded array with the same shape and dtype as ``u``.
    """
    lam = jnp.asarray(threshold, dtype=u.dtype)
    pos_mask = (u > lam).astype(u.dtype)
    neg_mask = (u < -lam).astype(u.dtype)
    shrunk = pos_mask * (u - lam) + neg_mask * (u + lam)
    return jnp.where((lam <= 0.0) & (u == 0.0), u, shrunk)


def _broadcast_threshold(x: Any, threshold: Any) -> Any:
    """Broadcast a scalar threshold across every leaf of ``x`` if ``threshold`` is scalar."""
    if isinstance(threshold, (int, float)) or (
        isinstance(threshold, jax.Array) and threshold.ndim == 0
    ):
        return jax.tree.map(lambda _leaf: threshold, x)
    return threshold


def prox_l1(x: Any, threshold: Any) -> Any:
    r"""Proximal operator of the :math:`\ell_1` norm :math:`\lambda \|x\|_1`.

    Args:
        x: Array or pytree of arrays.
        threshold: Non-negative scalar or matching pytree of per-leaf/per-coordinate thresholds
            :math:`\eta \lambda`.

    Returns:
        Soft-thresholded array or pytree matching the structure and dtypes of ``x``.
    """
    thresholds = _broadcast_threshold(x, threshold)
    return jax.tree.map(_soft_threshold_array, x, thresholds)


def prox_elastic_net(
    x: Any,
    l1_threshold: Any,
    l2_threshold: Any = 0.0,
) -> Any:
    r"""Proximal operator of ElasticNet :math:`\lambda_1 \|x\|_1 + \frac{\lambda_2}{2}\|x\|_2^2`.

    Follows the canonical ElasticNet convention (Zou & Hastie 2005) with the :math:`\frac{1}{2}`
    factor on the squared :math:`\ell_2` penalty, giving
    :math:`\operatorname{prox}(u) = \operatorname{prox}_{\lambda_1}(u) / (1 + \lambda_2)`.

    Args:
        x: Array or pytree of arrays.
        l1_threshold: Non-negative scalar or matching pytree for :math:`\eta \lambda_1`.
        l2_threshold: Non-negative scalar or matching pytree for :math:`\eta \lambda_2`.

    Returns:
        Proximal update matching the structure and dtypes of ``x``.
    """
    l1_tree = _broadcast_threshold(x, l1_threshold)
    l2_tree = _broadcast_threshold(x, l2_threshold)
    return jax.tree.map(
        lambda u, t1, t2: _soft_threshold_array(u, t1) / (1.0 + jnp.asarray(t2, dtype=u.dtype)),
        x,
        l1_tree,
        l2_tree,
    )


def prox_l0(x: Any, threshold: Any) -> Any:
    r"""Hard-thresholding proximal operator of :math:`\lambda \|x\|_0`.

    Zeroes entries satisfying :math:`|u| \le \sqrt{2 \lambda}` (thresholding convention of
    Zheng et al. 2019 SR3).

    Args:
        x: Array or pytree of arrays.
        threshold: Non-negative scalar or matching pytree for :math:`\eta \lambda`.

    Returns:
        Hard-thresholded array or pytree matching the structure and dtypes of ``x``.
    """
    thresholds = _broadcast_threshold(x, threshold)
    return jax.tree.map(
        lambda u, lam: (
            u
            * (
                jnp.abs(u)
                > jnp.sqrt(
                    2.0 * jnp.maximum(jnp.asarray(lam, dtype=u.dtype), jnp.zeros((), dtype=u.dtype))
                )
            )
        ),
        x,
        thresholds,
    )


def _prox_takes_two_args(fn: Callable[..., Any]) -> bool:
    """Return ``True`` when ``fn`` should be called as ``fn(params, step)`` if ``args is None``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    pos_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    positional = [p for p in sig.parameters.values() if p.kind in pos_kinds]
    if len(positional) == 2:
        return True
    if not positional:
        return any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    required = sum(p.default is inspect.Parameter.empty for p in positional)
    return required <= 2 and (len(positional) < 3 or positional[2].default is not None)


def _call_prox(
    prox_fn: Callable[..., Any],
    params: Any,
    step: jax.Array,
    args: Any,
) -> Any:
    """Invoke ``prox_fn(params, step)`` or ``prox_fn(params, step, args)``."""
    if _prox_takes_two_args(prox_fn):
        return prox_fn(params, step)
    return prox_fn(params, step, args)


class CompositeOptimizationProblem(Problem):
    r"""Composite minimization problem :math:`\min_x f(x, d) + g(x)`.

    Instance arrays (``initial_params``, ``args``, ``lipschitz``) are pytree leaves so
    batches compile once under :func:`jax.vmap` and differentiate with respect to problem
    data; ``smooth_fn``, ``prox_fn``, and ``nonsmooth_fn`` are static metadata.

    Attributes:
        smooth_fn: Differentiable objective ``(params, args) -> scalar`` (or ``(params,) ->
            scalar`` when ``args`` is ``None``).
        prox_fn: Proximal operator ``(params, step, args) -> params`` (or ``(params, step) ->
            params``) evaluating :math:`\operatorname{prox}_{\text{step}\cdot g}`.
        initial_params: Initial parameter pytree :math:`x_0`.
        args: Optional problem data pytree forwarded to ``smooth_fn``, ``prox_fn``, and
            ``nonsmooth_fn``.
        lipschitz: Optional positive global Lipschitz constant :math:`L` for
            :math:`\nabla f`. When provided, uses fixed step :math:`1 / L`; when ``None``,
            uses monotone majorization backtracking.
        nonsmooth_fn: Optional nonsmooth term ``(params, args) -> scalar`` (or
            ``(params,) -> scalar``) evaluating :math:`g(x)`. Used by envelope solvers
            such as :class:`~opifex.solvers.PANOCPlus` to evaluate the exact
            Forward-Backward Envelope. When ``None``, :math:`g` is treated as a
            zero-valued indicator function on the image of ``prox_fn``.
    """

    smooth_fn: Callable[..., jax.Array] = struct.field(pytree_node=False)
    prox_fn: Callable[..., Any] = struct.field(pytree_node=False)
    initial_params: Any
    args: Any = None
    lipschitz: jax.Array | float | None = None
    nonsmooth_fn: Callable[..., jax.Array] | None = struct.field(pytree_node=False, default=None)


class _PGCarry(struct.PyTreeNode):
    """Internal loop carry for adaptive-restart proximal gradient (FISTA)."""

    x: jax.Array
    y: jax.Array
    t: jax.Array
    at_x: jax.Array
    step_size: jax.Array
    init_res: jax.Array
    step_count: jax.Array
    no_progress_count: jax.Array
    converged: jax.Array
    stalled: jax.Array
    has_nonfinite: jax.Array


class _BacktrackCarry(struct.PyTreeNode):
    """Internal carry for Beck & Teboulle (2009) majorization backtracking."""

    eta: jax.Array
    x_cand: jax.Array
    accepted: jax.Array
    bt_steps: jax.Array


def _backtrack_step(
    smooth_vec: Callable[[jax.Array], jax.Array],
    prox_vec: Callable[[jax.Array, jax.Array], jax.Array],
    y_k: jax.Array,
    f_y: jax.Array,
    g_y: jax.Array,
    eta_init: jax.Array,
    method: "ProximalGradient",
) -> tuple[jax.Array, jax.Array]:
    """Find a step size satisfying the quadratic majorization inequality."""
    dtype = y_k.dtype
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    factor_arr = jnp.asarray(method.backtrack_factor, dtype=dtype)

    def _eval_cand(eta: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Evaluate proximal trial step and majorization inequality at step ``eta``."""
        safe_eta = jnp.maximum(eta, tiny)
        x_cand = prox_vec(y_k - safe_eta * g_y, safe_eta)
        diff = x_cand - y_k
        f_cand = smooth_vec(x_cand)
        cushion = sufficient_decrease_cushion(f_y, f_cand, method.eps_f)
        quad_bound = f_y + jnp.dot(g_y, diff) + (0.5 / safe_eta) * jnp.dot(diff, diff) + cushion
        ok = (
            (eta > tiny)
            & jnp.isfinite(f_cand)
            & jnp.all(jnp.isfinite(x_cand))
            & (f_cand <= quad_bound)
        )
        return x_cand, ok

    x0, ok0 = _eval_cand(eta_init)
    init_bt = _BacktrackCarry(
        eta=eta_init,
        x_cand=x0,
        accepted=ok0,
        bt_steps=jnp.asarray(0, dtype=jnp.int32),
    )

    def bt_cond(c: _BacktrackCarry) -> jax.Array:
        """Continue backtracking while majorization fails within the step budget."""
        return (~c.accepted) & (c.bt_steps < method.max_backtrack_steps)

    def bt_body(c: _BacktrackCarry) -> _BacktrackCarry:
        """Shrink step size by ``backtrack_factor`` and re-evaluate trial iterate."""
        eta_next = c.eta * factor_arr
        x_next, ok_next = _eval_cand(eta_next)
        return _BacktrackCarry(
            eta=eta_next,
            x_cand=x_next,
            accepted=ok_next,
            bt_steps=c.bt_steps + jnp.asarray(1, dtype=jnp.int32),
        )

    final_bt = method.adjoint.inner_while_loop(
        bt_cond, bt_body, init_bt, max_steps=method.max_backtrack_steps
    )
    return final_bt.x_cand, final_bt.eta


def _pg_status(final: _PGCarry, *, valid_inputs: jax.Array) -> jax.Array:
    """Map final proximal-gradient loop state to a traced ``int32`` :class:`Status`."""
    outcome = termination_status(
        has_nonfinite=final.has_nonfinite,
        converged=final.converged,
        stalled=final.stalled,
    )
    return jnp.where(
        valid_inputs,
        outcome,
        jnp.asarray(int(Status.INITIAL_FAILURE), dtype=jnp.int32),
    )


def _momentum_extrapolate(
    c: _PGCarry,
    safe_x: jax.Array,
    method: "ProximalGradient",
    *,
    force_restart: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute FISTA ``(t_next, y_next, at_x_next)`` with optional adaptive restart."""
    dtype = safe_x.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero_f = jnp.asarray(0.0, dtype=dtype)
    if not method.accelerated:
        return one, safe_x, jnp.asarray(True, dtype=jnp.bool_)
    grad_restart = (
        jnp.dot(c.y - safe_x, safe_x - c.x) > zero_f
        if method.adaptive_restart
        else jnp.asarray(False, dtype=jnp.bool_)
    )
    restart = grad_restart | force_restart
    t_cand = 0.5 * (one + jnp.sqrt(one + 4.0 * c.t * c.t))
    t_next = jnp.where(restart, one, t_cand)
    beta = jnp.where(restart, zero_f, (c.t - one) / t_next)
    return t_next, safe_x + beta * (safe_x - c.x), beta == zero_f


def _run_pg_loop(
    smooth_vec: Callable[[jax.Array], jax.Array],
    prox_vec: Callable[[jax.Array, jax.Array], jax.Array],
    x0: jax.Array,
    lipschitz: jax.Array | None,
    method: "ProximalGradient",
    *,
    valid_inputs: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run proximal gradient / adaptive-restart FISTA with one gradient call per step."""
    dtype = x0.dtype
    val_and_grad = jax.value_and_grad(smooth_vec)
    one = jnp.asarray(1.0, dtype=dtype)
    zero_f = jnp.asarray(0.0, dtype=dtype)
    inputs_ok = (
        jnp.asarray(True, dtype=jnp.bool_)
        if valid_inputs is None
        else jnp.asarray(valid_inputs, dtype=jnp.bool_)
    )

    fixed_eta = None if lipschitz is None else one / jnp.asarray(lipschitz, dtype=dtype)
    init_eta = jnp.asarray(method.initial_step, dtype=dtype) if fixed_eta is None else fixed_eta
    lip_bad = (
        jnp.asarray(False, dtype=jnp.bool_)
        if fixed_eta is None
        else (~jnp.isfinite(fixed_eta)) | (fixed_eta <= zero_f)
    )

    init_carry = _PGCarry(
        x=x0,
        y=x0,
        t=one,
        at_x=jnp.asarray(True, dtype=jnp.bool_),
        step_size=init_eta,
        init_res=zero_f,
        step_count=jnp.asarray(0, dtype=jnp.int32),
        no_progress_count=jnp.asarray(0, dtype=jnp.int32),
        converged=jnp.asarray((~inputs_ok) | ((~lip_bad) & (x0.size == 0)), dtype=jnp.bool_),
        stalled=jnp.asarray(False, dtype=jnp.bool_),
        has_nonfinite=jnp.asarray(inputs_ok & lip_bad, dtype=jnp.bool_),
    )

    def cond_fn(c: _PGCarry) -> jax.Array:
        """Continue outer loop while unconverged, finite, unstalled, and within budget."""
        return (
            (c.step_count < method.max_iterations)
            & (~c.converged)
            & (~c.stalled)
            & (~c.has_nonfinite)
        )

    def body_fn(c: _PGCarry) -> _PGCarry:
        """Execute one single-gradient proximal step and certify KKT when ``y == x``."""
        lane_done = c.converged | c.stalled | c.has_nonfinite
        y_in = jnp.where(
            lane_done,
            jax.lax.stop_gradient(jnp.where(jnp.isfinite(c.y), c.y, jnp.zeros_like(c.y))),
            c.y,
        )
        eta_in = jnp.where(
            lane_done,
            jax.lax.stop_gradient(jnp.where(jnp.isfinite(c.step_size), c.step_size, one)),
            c.step_size,
        )
        f_y, g_y = val_and_grad(y_in)
        if fixed_eta is not None:
            eta_next = fixed_eta
            x_next = prox_vec(y_in - eta_next * g_y, eta_next)
        else:
            x_next, eta_next = _backtrack_step(smooth_vec, prox_vec, y_in, f_y, g_y, eta_in, method)

        step_nonfinite = (
            (~jnp.isfinite(f_y))
            | (~jnp.all(jnp.isfinite(g_y)))
            | (~jnp.all(jnp.isfinite(x_next)))
            | (~jnp.isfinite(eta_next))
            | (eta_next <= zero_f)
        )
        # Double-where guard prevents 0 * NaN cotangent leaks under RecursiveCheckpointAdjoint.
        clean_x_next = jnp.where(step_nonfinite, jax.lax.stop_gradient(c.x), x_next)
        clean_eta_next = jnp.where(step_nonfinite, jax.lax.stop_gradient(eta_in), eta_next)
        safe_x = jnp.where(step_nonfinite, c.x, clean_x_next)
        safe_eta = jnp.where(step_nonfinite, eta_in, clean_eta_next)
        map_y = jnp.where(
            step_nonfinite,
            jnp.asarray(jnp.inf, dtype=dtype),
            jnp.max(jnp.abs(y_in - safe_x)) / safe_eta if safe_x.size > 0 else zero_f,
        )
        unit_kkt = jnp.where(
            step_nonfinite,
            jnp.asarray(jnp.inf, dtype=dtype),
            jnp.max(jnp.abs(y_in - prox_vec(y_in - g_y, one))) if safe_x.size > 0 else zero_f,
        )
        stat_res = jnp.maximum(map_y, unit_kkt)
        is_step0 = (c.step_count == jnp.int32(0)) & (~lane_done)
        init_res_next = jnp.where(is_step0 & (~step_nonfinite), stat_res, c.init_res)

        stat_y = is_stationary(
            stat_res,
            atol=method.tol,
            initial_residual=init_res_next,
            rtol=method.rtol,
        )
        converged_next = c.converged | ((~lane_done) & (~step_nonfinite) & c.at_x & stat_y)
        active_prog = (~lane_done) & (~step_nonfinite) & (~converged_next)
        no_prog_next = update_no_progress_count(
            c.x, safe_x, c.no_progress_count, active=active_prog
        )
        stalled_next = c.stalled | (
            active_prog & is_no_progress_stalled(no_prog_next, method.max_no_progress)
        )
        done = converged_next | stalled_next
        unchanged_x = jnp.all(safe_x == c.x) if safe_x.size > 0 else jnp.bool_(False)
        near_done = (~step_nonfinite) & (~c.at_x) & (stat_y | unchanged_x)
        t_next, y_next, at_x_next = _momentum_extrapolate(
            c, safe_x, method, force_restart=near_done
        )
        freeze = lane_done | step_nonfinite | done
        return _PGCarry(
            x=jnp.where(freeze, c.x, safe_x),
            y=jnp.where(freeze, c.y, y_next),
            t=jnp.where(freeze, c.t, t_next),
            at_x=jnp.where(freeze, c.at_x, at_x_next),
            step_size=jnp.where(lane_done | step_nonfinite, c.step_size, safe_eta),
            init_res=init_res_next,
            step_count=jnp.where(
                lane_done | converged_next,
                c.step_count,
                c.step_count + jnp.asarray(1, dtype=jnp.int32),
            ),
            no_progress_count=no_prog_next,
            converged=converged_next,
            stalled=stalled_next,
            has_nonfinite=c.has_nonfinite | ((~lane_done) & step_nonfinite),
        )

    final = method.adjoint.while_loop(cond_fn, body_fn, init_carry, max_steps=method.max_iterations)
    return final.x, _pg_status(final, valid_inputs=inputs_ok), final.step_count, final.step_size


class ProximalGradient(Method[CompositeOptimizationProblem]):
    r"""Adaptive-restart FISTA / proximal-gradient solver with implicit differentiation.

    Tolerances (``tol``, ``rtol``, ``eps_f``) are traced pytree leaves so varying them
    under :func:`jax.jit` incurs zero recompilation; structural options remain static
    metadata (``pytree_node=False``).

    Attributes:
        max_iterations: Static outer iteration budget.
        tol: Traced absolute supremum-norm tolerance on the step-normalized
            proximal-gradient mapping :math:`\|G_\eta(x)\|_\infty`.
        rtol: Optional traced relative tolerance scaling the fixed initial residual
            :math:`\|G_\eta(x_0)\|_\infty` (``None`` disables the relative term).
        eps_f: Optional traced objective noise bound in ``[0, 1)`` for the
            Hamaguchi-Marumo-Takeda (2026) backtracking cushion (``None`` disables noise
            relaxation).
        max_no_progress: Maximum consecutive bitwise-unchanged iterates allowed before
            reporting :attr:`~substrax.solver.Status.STALLED` (default ``10``).
        accelerated: Enable Nesterov FISTA extrapolation (Beck & Teboulle 2009).
        adaptive_restart: Enable gradient-scheme adaptive momentum restart (O'Donoghue &
            Candès 2015).
        initial_step: Initial step size :math:`\eta_0 > 0` when ``problem.lipschitz`` is
            ``None``.
        backtrack_factor: Multiplicative step-size shrink factor in ``(0, 1)`` for
            backtracking line search.
        max_backtrack_steps: Maximum backtracking halvings per outer iteration.
        adjoint: How the solve is differentiated:
            :class:`~opifex.core.solver.ImplicitAdjoint` (default) differentiates through the
            proximal fixed-point residual via :func:`jax.lax.custom_root`;
            :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` differentiates through the
            executed finite iterations in reverse mode.
    """

    max_iterations: int = struct.field(pytree_node=False, default=2000)
    tol: float | jax.Array = 1e-10
    rtol: float | jax.Array | None = None
    eps_f: float | jax.Array | None = None
    max_no_progress: int = struct.field(pytree_node=False, default=DEFAULT_MAX_NO_PROGRESS)
    accelerated: bool = struct.field(pytree_node=False, default=True)
    adaptive_restart: bool = struct.field(pytree_node=False, default=True)
    initial_step: float = struct.field(pytree_node=False, default=1.0)
    backtrack_factor: float = struct.field(pytree_node=False, default=0.5)
    max_backtrack_steps: int = struct.field(pytree_node=False, default=40)
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint = struct.field(
        pytree_node=False, default_factory=ImplicitAdjoint
    )

    def _validate_configuration(self) -> None:
        """Validate static and concrete solver hyperparameters on the host."""
        if isinstance(self.max_iterations, bool) or self.max_iterations < 1:
            msg = f"max_iterations must be at least 1, got {self.max_iterations}"
            raise ValueError(msg)
        validate_traced_tolerance("tol", self.tol, allow_zero=True)
        if self.rtol is not None:
            validate_traced_tolerance("rtol", self.rtol, allow_zero=True)
        if self.eps_f is not None:
            validate_traced_tolerance("eps_f", self.eps_f, allow_zero=True, upper_bound=1.0)
        validate_max_no_progress(self.max_no_progress)
        if not math.isfinite(self.initial_step) or self.initial_step <= 0.0:
            msg = f"initial_step must be finite and positive, got {self.initial_step}"
            raise ValueError(msg)
        if not math.isfinite(self.backtrack_factor) or not 0.0 < self.backtrack_factor < 1.0:
            msg = f"backtrack_factor must lie in (0, 1), got {self.backtrack_factor}"
            raise ValueError(msg)
        if isinstance(self.max_backtrack_steps, bool) or self.max_backtrack_steps < 1:
            msg = f"max_backtrack_steps must be at least 1, got {self.max_backtrack_steps}"
            raise ValueError(msg)
        if not isinstance(self.adjoint, (ImplicitAdjoint, RecursiveCheckpointAdjoint)):
            msg = (
                "adjoint must be ImplicitAdjoint or RecursiveCheckpointAdjoint, "
                f"got {type(self.adjoint).__name__}"
            )
            raise TypeError(msg)

    def _solve_with_validity(
        self,
        problem: CompositeOptimizationProblem,
        *,
        valid_inputs: jax.Array | None = None,
    ) -> Solution:
        """Solve ``problem`` with optional traced ``valid_inputs`` short-circuit."""
        self._validate_configuration()
        dtype = infer_inexact_dtype(problem.initial_params, problem.args, problem.lipschitz)
        init_typed = cast_inexact_pytree(problem.initial_params, dtype)
        args_typed = cast_inexact_pytree(problem.args, dtype)
        lip_typed = (
            None if problem.lipschitz is None else jnp.asarray(problem.lipschitz, dtype=dtype)
        )
        x0, unravel = ravel_pytree(init_typed)

        def smooth_vec(vec: jax.Array) -> jax.Array:
            """Evaluate scalar smooth objective on flattened parameter vector."""
            params = unravel(vec)
            return jnp.asarray(
                call_unary_or_binary(problem.smooth_fn, params, args_typed), dtype=dtype
            ).squeeze()

        def prox_vec(vec: jax.Array, step: jax.Array) -> jax.Array:
            """Apply proximal operator on flattened parameter vector."""
            params = unravel(vec)
            proxed = _call_prox(problem.prox_fn, params, step, args_typed)
            flat, _ = ravel_pytree(cast_inexact_pytree(proxed, dtype))
            return flat

        if isinstance(self.adjoint, ImplicitAdjoint):
            # Run primal forward solve once under stop_gradient so backtracking's adapted
            # final_eta scales F(x) = x - prox_{eta g}(x - eta grad f(x)) with O(1)
            # Jacobian conditioning instead of kappa = L.
            sol_fwd, status_fwd, steps_fwd, final_eta_fwd = jax.lax.stop_gradient(
                _run_pg_loop(smooth_vec, prox_vec, x0, lip_typed, self, valid_inputs=valid_inputs)
            )
            eta_opt = jax.lax.stop_gradient(
                jnp.asarray(1.0, dtype=dtype) / lip_typed
                if lip_typed is not None
                else final_eta_fwd
            )
            grad_smooth = jax.grad(smooth_vec)

            def _optimality(vec: jax.Array) -> jax.Array:
                """Fixed-point stationarity residual ``x - prox(x - eta_opt * grad f(x))``."""
                return vec - prox_vec(vec - eta_opt * grad_smooth(vec), eta_opt)

            def _forward_pg(
                _init_vec: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                """Return precomputed primal solution for ``solve_custom_root_with_aux``."""
                return sol_fwd, status_fwd, steps_fwd, final_eta_fwd

            sol_vec, status, steps, final_eta = solve_custom_root_with_aux(
                _optimality,
                x0,
                _forward_pg,
                self.adjoint.linear_solver,
            )
        else:
            raw_vec, status, steps, final_eta = _run_pg_loop(
                smooth_vec, prox_vec, x0, lip_typed, self, valid_inputs=valid_inputs
            )
            sol_vec = guard_unconverged_tangents(raw_vec, is_successful(status))

        final_loss, final_grad = jax.value_and_grad(smooth_vec)(sol_vec)
        one_d = jnp.ones((), dtype=dtype)
        final_kkt = (
            jnp.maximum(
                jnp.max(jnp.abs(sol_vec - prox_vec(sol_vec - final_eta * final_grad, final_eta)))
                / final_eta,
                jnp.max(jnp.abs(sol_vec - prox_vec(sol_vec - final_grad, one_d))),
            )
            if sol_vec.size > 0
            else jnp.zeros((), dtype=dtype)
        )
        return Solution(
            fields={"params": unravel(sol_vec)},
            metrics={
                "smooth_loss": final_loss,
                "kkt_inf_norm": final_kkt,
                "step_size": final_eta,
            },
            status=status,
            stats={"num_iterations": steps},
        )

    def solve(self, problem: CompositeOptimizationProblem) -> Solution:
        """Solve ``problem`` and return a traced :class:`~opifex.core.solver.solution.Solution`.

        Args:
            problem: Composite optimization problem instance.

        Returns:
            Solution carrying ``fields={"params": ...}``,
            ``metrics={"smooth_loss": ..., "kkt_inf_norm": ..., "step_size": ...}``,
            traced ``status``, and ``stats={"num_iterations": ...}``.
        """
        return self._solve_with_validity(problem)


def proximal_gradient(
    smooth_fn: Callable[..., jax.Array],
    prox_fn: Callable[..., Any],
    initial_params: Any,
    *,
    args: Any = None,
    lipschitz: jax.Array | float | None = None,
    method: ProximalGradient | None = None,
) -> Solution:
    """Functional convenience wrapper solving a composite optimization problem.

    Args:
        smooth_fn: Differentiable smooth objective ``(params, args) -> scalar`` or
            ``(params,) -> scalar``.
        prox_fn: Proximal operator ``(params, step, args) -> params`` or
            ``(params, step) -> params``.
        initial_params: Initial parameter pytree.
        args: Optional data pytree forwarded to ``smooth_fn`` and ``prox_fn``.
        lipschitz: Optional global Lipschitz constant of ``grad(smooth_fn)``.
        method: Configured :class:`ProximalGradient` method instance (defaults to
            ``ProximalGradient()``).

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution`.
    """
    problem = CompositeOptimizationProblem(
        smooth_fn=smooth_fn,
        prox_fn=prox_fn,
        initial_params=initial_params,
        args=args,
        lipschitz=lipschitz,
    )
    return solve(problem, ProximalGradient() if method is None else method)


def fractional_logit_smooth_loss(
    params: tuple[jax.Array, jax.Array],
    data: tuple[jax.Array, jax.Array],
) -> jax.Array:
    r"""Papke & Wooldridge (1996) fractional-logit quasi-binomial negative log-likelihood.

    Evaluates the globally convex Bernoulli quasi-log-likelihood deviance for continuous
    responses :math:`y \in [0, 1]` using :func:`optax.losses.sigmoid_binary_cross_entropy`:

    .. math::

        \ell(w, b) = \frac{1}{N} \sum_{i=1}^N \big[
            -y_i \log \sigma(x_i^\top w + b) - (1 - y_i)\log(1 - \sigma(x_i^\top w + b))
        \big].

    Its gradient with respect to :math:`w` is :math:`\frac{1}{N} X^\top(\sigma(Xw + b) - y)`,
    matching linear Lasso's first-order score equation at identical :math:`\ell_1` scale.

    Args:
        params: Tuple ``(weights, intercept)`` where ``weights`` has shape ``(p,)`` and
            ``intercept`` is a scalar array.
        data: Tuple ``(features, targets)`` with shapes ``(n, p)`` and ``(n,)`` and targets in
            ``[0, 1]``.

    Returns:
        Scalar mean quasi-binomial deviance loss.
    """
    weights, intercept = params
    features, targets = data
    logits = features @ weights + intercept
    return jnp.mean(optax.losses.sigmoid_binary_cross_entropy(logits=logits, labels=targets))


def _validate_concrete_targets(targets: jax.Array) -> None:
    """Reject non-finite, out-of-range, or constant-boundary concrete target arrays."""
    y_arr = jnp.asarray(targets)
    try:
        all_finite = bool(jnp.all(jnp.isfinite(y_arr)))
        out_of_bounds = bool(jnp.any((y_arr < 0.0) | (y_arr > 1.0)))
        constant_boundary = bool(jnp.all(y_arr == 0.0)) or bool(jnp.all(y_arr == 1.0))
    except jax.errors.TracerBoolConversionError:
        return
    if not all_finite:
        msg = "targets must contain only finite values"
        raise ValueError(msg)
    if out_of_bounds:
        msg = "targets must lie within [0, 1]"
        raise ValueError(msg)
    if constant_boundary:
        msg = (
            "targets cannot be constant boundary values (all 0 or all 1): "
            "unpenalized intercept has no finite MLE (Albert & Anderson 1984)"
        )
        raise ValueError(msg)


def _validate_regularization_scalar(name: str, value: float | jax.Array) -> None:
    """Reject negative or non-finite host regularization strengths."""
    if isinstance(value, (int, float)) and (not math.isfinite(value) or value < 0.0):
        msg = f"{name} must be finite and non-negative, got {value}"
        raise ValueError(msg)


def _validate_fractional_logit_inputs(
    features: jax.Array,
    targets: jax.Array,
    l1_strength: float | jax.Array,
    l2_strength: float | jax.Array,
) -> None:
    """Validate shapes and regularization preconditions for :func:`fit_fractional_logit`."""
    if features.ndim != 2:
        msg = f"features must be 2-D with shape (n_samples, n_features), got {features.shape}"
        raise ValueError(msg)
    if targets.ndim != 1:
        msg = f"targets must be 1-D with shape (n_samples,), got {targets.shape}"
        raise ValueError(msg)
    if features.shape[0] != targets.shape[0]:
        msg = (
            f"features and targets must have the same sample count, "
            f"got {features.shape[0]} and {targets.shape[0]}"
        )
        raise ValueError(msg)
    if features.shape[0] < 2:
        msg = f"at least 2 samples are required to fit fractional logit, got {features.shape[0]}"
        raise ValueError(msg)
    _validate_regularization_scalar("l1_strength", l1_strength)
    _validate_regularization_scalar("l2_strength", l2_strength)
    if (
        isinstance(l1_strength, (int, float))
        and isinstance(l2_strength, (int, float))
        and l1_strength == 0.0
        and l2_strength == 0.0
    ):
        msg = (
            "at least one of l1_strength or l2_strength must be positive to prevent "
            "complete-separation divergence (Albert & Anderson 1984)"
        )
        raise ValueError(msg)
    _validate_concrete_targets(targets)


def fit_fractional_logit(  # noqa: PLR0913  # mirrors ProximalGradient hyperparameters
    features: jax.Array,
    targets: jax.Array,
    *,
    l1_strength: float | jax.Array = 0.1,
    l2_strength: float | jax.Array = 0.0,
    tol: float | jax.Array = 1e-10,
    rtol: float | jax.Array | None = None,
    eps_f: float | jax.Array | None = None,
    max_iterations: int = 2000,
    adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint | None = None,
) -> Solution:
    r"""Fit a regularized fractional-logit GLM via adaptive-restart FISTA.

    Minimizes

    .. math::

        \min_{w \in \mathbb{R}^p,\; b \in \mathbb{R}} \;
        \ell(w, b; X, y) + \lambda_1 \|w\|_1 + \frac{\lambda_2}{2} \|w\|_2^2

    where :math:`\ell` is :func:`fractional_logit_smooth_loss` and the intercept :math:`b` is
    unpenalized. The objective is globally convex (strictly convex with a unique minimizer
    whenever ``l2_strength > 0``) with exact global Lipschitz constant
    :math:`L = \frac{1}{4 N} \|[X, \mathbf{1}]\|_2^2`.

    Note:
        At :math:`\lambda_1 \ge \alpha_{\max} = \max_j |\frac{1}{N} X_{\cdot j}^\top
        (\bar{y} - y)|`, the exact optimum is :math:`w^\star = 0` (intercept-only model).

    Args:
        features: Design matrix of shape ``(n_samples, n_features)``. Callers should
            standardize heterogeneous-scale columns prior to calling.
        targets: Continuous responses in ``[0, 1]`` of shape ``(n_samples,)``.
        l1_strength: Non-negative :math:`\ell_1` penalty weight :math:`\lambda_1`.
        l2_strength: Non-negative ElasticNet :math:`\ell_2` penalty weight :math:`\lambda_2`.
            At least one of ``l1_strength`` or ``l2_strength`` must be positive.
        tol: Absolute supremum-norm KKT proximal-gradient tolerance.
        rtol: Optional relative tolerance scaling the initial KKT residual.
        eps_f: Optional objective noise bound in ``[0, 1)``.
        max_iterations: Maximum outer FISTA iterations.
        adjoint: Differentiation adjoint (defaults to :class:`ImplicitAdjoint`).

    Returns:
        Traced :class:`~opifex.core.solver.solution.Solution` with
        ``fields["params"] = (weights, intercept)``.
    """
    _validate_fractional_logit_inputs(features, targets, l1_strength, l2_strength)
    dtype = infer_inexact_dtype(features, targets, l1_strength, l2_strength)
    x_mat = jnp.asarray(features, dtype=dtype)
    y_vec = jnp.asarray(targets, dtype=dtype)
    lam1 = jnp.asarray(l1_strength, dtype=dtype)
    lam2 = jnp.asarray(l2_strength, dtype=dtype)

    n_samples, n_features = x_mat.shape
    x_aug = jnp.concatenate([x_mat, jnp.ones((n_samples, 1), dtype=dtype)], axis=1)
    # Stop gradient on SVD spectral-norm step size so repeated singular values in features
    # never produce NaN gradients when differentiating with respect to features.
    smax = jax.lax.stop_gradient(jnp.linalg.norm(x_aug, ord=2))
    lipschitz = jax.lax.stop_gradient(
        (smax * smax) / (4.0 * n_samples) + jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    )
    bad_targets = (
        (~jnp.all(jnp.isfinite(y_vec)))
        | jnp.any((y_vec < 0.0) | (y_vec > 1.0))
        | jnp.all(y_vec == 0.0)
        | jnp.all(y_vec == 1.0)
    )

    y_bar = jnp.clip(jnp.mean(y_vec), _FRACTIONAL_MEAN_CLIP, 1.0 - _FRACTIONAL_MEAN_CLIP)
    init_w = jnp.zeros((n_features,), dtype=dtype)
    init_b = jnp.log(y_bar / (1.0 - y_bar))

    def _smooth(
        params: tuple[jax.Array, jax.Array],
        args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        """Evaluate fractional-logit smooth loss given packed args."""
        feat, targ, _l1, _l2 = args
        return fractional_logit_smooth_loss(params, (feat, targ))

    def _prox(
        params: tuple[jax.Array, jax.Array],
        step: jax.Array,
        args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        """Apply ElasticNet proximal operator to weights while leaving intercept unpenalized."""
        _feat, _targ, l1_w, l2_w = args
        weights, intercept = params
        w_next = prox_elastic_net(weights, step * l1_w, step * l2_w)
        return (w_next, intercept)

    problem = CompositeOptimizationProblem(
        smooth_fn=_smooth,
        prox_fn=_prox,
        initial_params=(init_w, init_b),
        args=(x_mat, y_vec, lam1, lam2),
        lipschitz=lipschitz,
    )
    method = ProximalGradient(
        max_iterations=max_iterations,
        tol=tol,
        rtol=rtol,
        eps_f=eps_f,
        accelerated=True,
        adaptive_restart=True,
        adjoint=ImplicitAdjoint() if adjoint is None else adjoint,
    )
    return method._solve_with_validity(problem, valid_inputs=~bad_targets)


__all__ = [
    "CompositeOptimizationProblem",
    "ProximalGradient",
    "fit_fractional_logit",
    "fractional_logit_smooth_loss",
    "prox_elastic_net",
    "prox_l0",
    "prox_l1",
    "proximal_gradient",
]
