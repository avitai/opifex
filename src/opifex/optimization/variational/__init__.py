"""Variational data assimilation subpackage for Opifex.

Provides domain-agnostic square-root preconditioned 3D-Var, strong- and
weak-constraint 4D-Var, and Variational Bias Correction (VarBC) composed over
:class:`~opifex.optimization.second_order.LBFGSSolver` and
:mod:`opifex.core.solver`.
"""

from opifex.optimization.variational.assimilation import (
    four_dvar,
    ObservationData,
    three_dvar,
    VarAdjoint,
    VarBCConfig,
    VarBCResult,
    VarConfig,
    VarSolver,
    VarTangentSolver,
    weak_constraint_four_dvar,
    WeakConstraint4DVarResult,
)
from opifex.optimization.variational.covariance import (
    apply_channel_factor,
    BackgroundCovariance,
    DiagonalCovariance,
    validate_channel_cholesky,
)


__all__ = [
    "BackgroundCovariance",
    "DiagonalCovariance",
    "ObservationData",
    "VarAdjoint",
    "VarBCConfig",
    "VarBCResult",
    "VarConfig",
    "VarSolver",
    "VarTangentSolver",
    "WeakConstraint4DVarResult",
    "apply_channel_factor",
    "four_dvar",
    "three_dvar",
    "validate_channel_cholesky",
    "weak_constraint_four_dvar",
]
