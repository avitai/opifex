"""Control module for Learn-to-Optimize (L2O) framework.

This module implements differentiable predictive control components including
system identification networks and model predictive control frameworks.
"""

from opifex.optimization.control.mpc import (
    BatchMPCResult,
    ConstraintProjector,
    ControlBarrier,
    DifferentiableMPC,
    MPCConfig,
    MPCObjective,
    MPCResult,
    OptimizationResult,
    PredictiveModel,
    RealTimeOptimizer,
    RecedingHorizonController,
    SafetyCriticalMPC,
)
from opifex.optimization.control.projections import (
    ActionBoundValue,
    is_box_and_slew_feasible,
    project_box_and_slew,
    tighten_slew_reachability_tube,
)
from opifex.optimization.control.pytree_mpc import (
    PyTreeMPCConfig,
    PyTreeMPCResult,
    rollout_pytree_dynamics,
    solve_pytree_mpc,
)
from opifex.optimization.control.system_id import (
    BenchmarkValidationResult,
    ControlIntegratedSystemID,
    OnlineSystemLearner,
    PhysicsConstrainedSystemID,
    PhysicsConstraint,
    SystemDynamicsModel,
    SystemIdentifier,
)


__all__ = [
    "ActionBoundValue",
    "BatchMPCResult",
    "BenchmarkValidationResult",
    "ConstraintProjector",
    "ControlBarrier",
    "ControlIntegratedSystemID",
    "DifferentiableMPC",
    "MPCConfig",
    "MPCObjective",
    "MPCResult",
    "OnlineSystemLearner",
    "OptimizationResult",
    "PhysicsConstrainedSystemID",
    "PhysicsConstraint",
    "PredictiveModel",
    "PyTreeMPCConfig",
    "PyTreeMPCResult",
    "RealTimeOptimizer",
    "RecedingHorizonController",
    "SafetyCriticalMPC",
    "SystemDynamicsModel",
    "SystemIdentifier",
    "is_box_and_slew_feasible",
    "project_box_and_slew",
    "rollout_pytree_dynamics",
    "solve_pytree_mpc",
    "tighten_slew_reachability_tube",
]
