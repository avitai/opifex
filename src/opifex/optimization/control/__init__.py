"""Control module for Learn-to-Optimize (L2O) framework.

This module implements differentiable predictive control components including
system identification networks and model predictive control frameworks.
"""

from opifex.optimization.control.projections import (
    ActionBoundValue,
    is_box_and_slew_feasible,
    project_box_and_slew,
    tighten_slew_reachability_tube,
)
from opifex.optimization.control.pytree_mpc import (
    project_cbf_action,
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
    "BenchmarkValidationResult",
    "ControlIntegratedSystemID",
    "OnlineSystemLearner",
    "PhysicsConstrainedSystemID",
    "PhysicsConstraint",
    "PyTreeMPCConfig",
    "PyTreeMPCResult",
    "SystemDynamicsModel",
    "SystemIdentifier",
    "is_box_and_slew_feasible",
    "project_box_and_slew",
    "project_cbf_action",
    "rollout_pytree_dynamics",
    "solve_pytree_mpc",
    "tighten_slew_reachability_tube",
]
