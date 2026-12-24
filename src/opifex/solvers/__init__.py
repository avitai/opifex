"""Solvers package for Opifex.

Exports all unified solvers and wrappers.
"""

from opifex.core.solver.projections import (
    projection_box,
    projection_halfspace,
    projection_hyperplane,
    projection_l1_ball,
    projection_l2_ball,
    projection_metric_simplex,
    projection_simplex,
    projection_weighted_mean,
    projection_weighted_simplex,
)
from opifex.solvers._uq_capabilities import SOLVER_CAPABILITIES
from opifex.solvers.hybrid import additive_hybrid
from opifex.solvers.imex_ark import (
    ARS343,
    ImexArkTableau,
    ImexLinearSolverKind,
    KenCarp3,
    KenCarp4,
    SIL3,
    solve_imex_ode,
    SplitInitialValueProblem,
)
from opifex.solvers.neural_operator import NeuralOperatorSolver
from opifex.solvers.nonlinear_least_squares import (
    levenberg_marquardt,
    LevenbergMarquardt,
    LinearSolverKind,
    NonlinearLeastSquaresProblem,
    ScalingKind,
)
from opifex.solvers.panoc import (
    augmented_lagrangian,
    AugmentedLagrangian,
    ConstrainedOptimizationProblem,
    panoc_plus,
    PANOCPlus,
)
from opifex.solvers.pinn import (
    heat_residual,
    helmholtz_residual,
    PINNConfig,
    PINNResult,
    PINNSolver,
    poisson_residual,
)
from opifex.solvers.proximal_gradient import (
    CompositeOptimizationProblem,
    fit_fractional_logit,
    fractional_logit_smooth_loss,
    prox_elastic_net,
    prox_l0,
    prox_l1,
    proximal_gradient,
    ProximalGradient,
)
from opifex.solvers.qp import (
    PrimalDualQP,
    QPBackend,
    QuadraticProgram,
    solve_qp,
)
from opifex.solvers.stiff_ode import (
    EventSchedule,
    GridKind,
    InitialValueProblem,
    Kvaerno3,
    Rodas4,
    Ros34PW2,
    solve_event_stiff_ode,
    solve_stiff_ode,
)
from opifex.solvers.ude import (
    create_ude,
    NeuralODE,
    tsit5_solve,
    UDEConfig,
    UDESolver,
)


__all__ = [
    "ARS343",
    "SIL3",
    "SOLVER_CAPABILITIES",
    "AugmentedLagrangian",
    "CompositeOptimizationProblem",
    "ConstrainedOptimizationProblem",
    "EventSchedule",
    "GridKind",
    "ImexArkTableau",
    "ImexLinearSolverKind",
    "InitialValueProblem",
    "KenCarp3",
    "KenCarp4",
    "Kvaerno3",
    "LevenbergMarquardt",
    "LinearSolverKind",
    "NeuralODE",
    "NeuralOperatorSolver",
    "NonlinearLeastSquaresProblem",
    "PANOCPlus",
    "PINNConfig",
    "PINNResult",
    "PINNSolver",
    "PrimalDualQP",
    "ProximalGradient",
    "QPBackend",
    "QuadraticProgram",
    "Rodas4",
    "Ros34PW2",
    "ScalingKind",
    "SplitInitialValueProblem",
    "UDEConfig",
    "UDESolver",
    "additive_hybrid",
    "augmented_lagrangian",
    "create_ude",
    "fit_fractional_logit",
    "fractional_logit_smooth_loss",
    "heat_residual",
    "helmholtz_residual",
    "levenberg_marquardt",
    "panoc_plus",
    "poisson_residual",
    "projection_box",
    "projection_halfspace",
    "projection_hyperplane",
    "projection_l1_ball",
    "projection_l2_ball",
    "projection_metric_simplex",
    "projection_simplex",
    "projection_weighted_mean",
    "projection_weighted_simplex",
    "prox_elastic_net",
    "prox_l0",
    "prox_l1",
    "proximal_gradient",
    "solve_event_stiff_ode",
    "solve_imex_ode",
    "solve_qp",
    "solve_stiff_ode",
    "tsit5_solve",
]
