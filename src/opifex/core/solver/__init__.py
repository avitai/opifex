"""The solve protocol: problems, methods, and the solutions they produce.

A :class:`Problem` states what to solve, a :class:`Method` how, and :func:`solve` applies
one to the other after checking that they belong together. Time-stepping methods build on
:func:`integrate`; every result is a :class:`Solution` whose ``status`` says how it went.
"""

from opifex.core.solver.adjoint import (
    AbstractAdjoint,
    DirectAdjoint,
    ForwardMode,
    ImplicitAdjoint,
    LoopKind,
    RecursiveCheckpointAdjoint,
)
from opifex.core.solver.implicit import (
    call_unary_or_binary,
    cast_inexact_pytree,
    dense_tangent_solve,
    gmres_tangent_solve,
    infer_inexact_dtype,
    loop_status,
    lsmr_tangent_solve,
    solve_custom_root_with_aux,
    TangentSolverFn,
)
from opifex.core.solver.integrate import FINAL_STATE, integrate, Snapshots
from opifex.core.solver.lsmr import lsmr
from opifex.core.solver.problem import IncompatibleProblemError, Method, Problem, solve
from opifex.core.solver.solution import Solution
from opifex.core.solver.termination import (
    DEFAULT_MAX_NO_PROGRESS,
    ecnoise,
    is_no_progress_stalled,
    is_stationary,
    stationarity_threshold,
    sufficient_decrease_cushion,
    termination_status,
    update_no_progress_count,
    validate_max_no_progress,
    validate_traced_tolerance,
)


__all__ = [
    "DEFAULT_MAX_NO_PROGRESS",
    "FINAL_STATE",
    "AbstractAdjoint",
    "DirectAdjoint",
    "ForwardMode",
    "ImplicitAdjoint",
    "IncompatibleProblemError",
    "LoopKind",
    "Method",
    "Problem",
    "RecursiveCheckpointAdjoint",
    "Snapshots",
    "Solution",
    "TangentSolverFn",
    "call_unary_or_binary",
    "cast_inexact_pytree",
    "dense_tangent_solve",
    "ecnoise",
    "gmres_tangent_solve",
    "infer_inexact_dtype",
    "integrate",
    "is_no_progress_stalled",
    "is_stationary",
    "loop_status",
    "lsmr",
    "lsmr_tangent_solve",
    "solve",
    "solve_custom_root_with_aux",
    "stationarity_threshold",
    "sufficient_decrease_cushion",
    "termination_status",
    "update_no_progress_count",
    "validate_max_no_progress",
    "validate_traced_tolerance",
]
