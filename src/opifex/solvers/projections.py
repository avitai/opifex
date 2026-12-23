"""Public solver re-exports of dtype-strict, scale-safe convex set projections.

Canonical implementations live in :mod:`opifex.core.solver.projections` so lower-layer
modules (such as :mod:`opifex.fields.remapping`) and :mod:`opifex.solvers` share one
implementation without duplicating code or violating package layering.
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


__all__ = [
    "projection_box",
    "projection_halfspace",
    "projection_hyperplane",
    "projection_l1_ball",
    "projection_l2_ball",
    "projection_metric_simplex",
    "projection_simplex",
    "projection_weighted_mean",
    "projection_weighted_simplex",
]
