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

from typing import Any, TYPE_CHECKING

import jax
import jax.numpy as jnp


if TYPE_CHECKING:
    from opifex.solvers.qp._equilibration import QPData


def _load_mpax_symbols() -> tuple[Any, Any, bool, int, int]:
    """Import optional ``mpax`` symbols and status codes if available."""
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


_create_lp, _r2hpdhg, _is_mpax_available, _primal_infeasible_code, _dual_infeasible_code = (
    _load_mpax_symbols()
)


def mpax_available() -> bool:
    """Return ``True`` when the optional ``mpax`` package is importable.

    Returns:
        Boolean availability flag.
    """
    return _is_mpax_available


def mpax_infeasibility(mpax_status: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Decode ``(primal_infeasible, dual_infeasible)`` flags from an MPAX status code.

    Args:
        mpax_status: Traced ``int32`` MPAX termination code.

    Returns:
        Tuple ``(primal_infeasible, dual_infeasible)`` of scalar boolean arrays.
    """
    return mpax_status == _primal_infeasible_code, mpax_status == _dual_infeasible_code


def run_mpax(
    data: QPData,
    *,
    tol: float,
    max_iterations: int | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solve an equality-box LP via MPAX r²HPDHG and return primal, dual, status, iters.

    Args:
        data: Equilibrated :class:`QPData` (quadratic term ignored; callers must verify
            the problem is an LP).
        tol: Absolute and relative optimality tolerance passed to MPAX.
        max_iterations: Optional iteration cap; ``None`` uses ``int32.max``.

    Returns:
        Tuple ``(primal, dual_eq_mpax_sign, mpax_status, num_iterations)``.

    Raises:
        RuntimeError: If ``mpax`` is not installed in the active environment.
    """
    if not _is_mpax_available or _create_lp is None or _r2hpdhg is None:
        msg = (
            "The optional 'mpax' package is required for QPBackend.MPAX; install mpax "
            "or use the default pure-JAX QPBackend.PDHG backend."
        )
        raise RuntimeError(msg)
    n_vars = data.linear.shape[0]
    dtype = data.linear.dtype
    empty_g = jnp.zeros((0, n_vars), dtype=dtype)
    empty_h = jnp.zeros((0,), dtype=dtype)
    limit = int(jnp.iinfo(jnp.int32).max) if max_iterations is None else int(max_iterations)
    lp = _create_lp(
        data.linear,
        data.eq_matrix,
        data.eq_rhs,
        empty_g,
        empty_h,
        data.lower,
        data.upper,
        use_sparse_matrix=False,
    )
    solver = _r2hpdhg(
        eps_abs=float(tol),
        eps_rel=float(tol),
        verbose=False,
        iteration_limit=limit,
    )
    result = solver.optimize(lp)
    return (
        jnp.asarray(result.primal_solution, dtype=dtype),
        jnp.asarray(result.dual_solution, dtype=dtype),
        jnp.asarray(result.termination_status, dtype=jnp.int32),
        jnp.asarray(result.iteration_count, dtype=jnp.int32),
    )
