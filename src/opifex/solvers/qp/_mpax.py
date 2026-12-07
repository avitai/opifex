"""Optional MPAX r²HPDHG linear-programming backend adapter.

Wraps the optional ``mpax`` package (Lu & Yang 2024) for primal LP forward solves.
Implicit differentiation in both forward and reverse modes is supplied by the outer
:func:`opifex.core.solver.implicit.solve_custom_root_with_aux` boundary so MPAX's
internal ``while_loop`` runs strictly on the primal pass.

References:
    * Lu, H., & Yang, J. (2024). "MPAX: Mathematical programming in JAX."
      *arXiv:2412.09734*.
"""

from __future__ import annotations

import functools
from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp


if TYPE_CHECKING:
    from opifex.solvers.qp._equilibration import QPData


@functools.lru_cache(maxsize=1)
def _load_mpax_symbols() -> tuple[Any, Any, bool, int, int]:
    """Lazily import optional ``mpax`` symbols and status codes on first use."""
    try:
        from mpax import create_lp, r2HPDHG  # type: ignore[import-not-found]
        from mpax.utils import TerminationStatus  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - optional dependency guard
        return None, None, False, -1, -1
    return (
        create_lp,
        r2HPDHG,
        True,
        int(TerminationStatus.PRIMAL_INFEASIBLE),
        int(TerminationStatus.DUAL_INFEASIBLE),
    )


def mpax_available() -> bool:
    """Return ``True`` when the optional ``mpax`` package is importable.

    Returns:
        Boolean availability flag.
    """
    return bool(_load_mpax_symbols()[2])


def mpax_infeasibility(mpax_status: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Decode ``(primal_infeasible, dual_infeasible)`` flags from an MPAX status code.

    Args:
        mpax_status: Traced ``int32`` MPAX termination code.

    Returns:
        Tuple ``(primal_infeasible, dual_infeasible)`` of scalar boolean arrays.
    """
    _, _, _, pinf_code, dinf_code = _load_mpax_symbols()
    return mpax_status == pinf_code, mpax_status == dinf_code


def run_mpax(
    data: QPData,
    *,
    tol: float,
    max_iterations: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solve an equality-box LP via MPAX r²HPDHG and return primal, dual, status, iters.

    Args:
        data: Equilibrated :class:`QPData` (quadratic term ignored; callers must verify
            the problem is an LP).
        tol: Absolute and relative optimality tolerance passed to MPAX.
        max_iterations: Positive finite iteration cap.

    Returns:
        Tuple ``(primal, dual_eq_mpax_sign, mpax_status, num_iterations)``.

    Raises:
        RuntimeError: If ``mpax`` is not installed in the active environment.
    """
    create_lp, r2hpdhg, is_available, _, _ = _load_mpax_symbols()
    if not is_available or create_lp is None or r2hpdhg is None:
        msg = (
            "The optional 'mpax' package is required for QPBackend.MPAX; install mpax "
            "or use the default pure-JAX QPBackend.PDHG backend."
        )
        raise RuntimeError(msg)
    n_vars = data.linear.shape[0]
    n_eq = data.eq_matrix.shape[0]
    dtype = data.linear.dtype
    empty_g = jnp.zeros((0, n_vars), dtype=dtype)
    empty_h = jnp.zeros((0,), dtype=dtype)
    # MPAX reduces over constraint rows with max(); pad m == 0 with a single 0*x == 0 row.
    if n_eq == 0:
        eq_mat = jnp.zeros((1, n_vars), dtype=dtype)
        eq_rhs = jnp.zeros((1,), dtype=dtype)
    else:
        eq_mat = data.eq_matrix
        eq_rhs = data.eq_rhs
    # MPAX's relative gap uses denominator 1 + |p| + |d| (up to 2x larger than 1 + max(|p|, |d|));
    # tightening MPAX's internal tolerance by 0.5 ensures its converged iterates satisfy our
    # stricter L_inf PDLP optimality check at ``tol``.
    mpax_tol = 0.5 * float(tol)
    lp = create_lp(
        data.linear,
        eq_mat,
        eq_rhs,
        empty_g,
        empty_h,
        data.lower,
        data.upper,
        use_sparse_matrix=False,
    )
    solver = r2hpdhg(
        eps_abs=mpax_tol,
        eps_rel=mpax_tol,
        verbose=False,
        iteration_limit=int(max_iterations),
    )
    result = solver.optimize(lp)
    dual_sol = jnp.asarray(result.dual_solution, dtype=dtype)[:n_eq]
    return (
        jnp.asarray(result.primal_solution, dtype=dtype),
        dual_sol,
        jnp.asarray(result.termination_status, dtype=jnp.int32),
        jnp.asarray(result.iteration_count, dtype=jnp.int32),
    )
