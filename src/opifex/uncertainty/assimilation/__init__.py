"""Data-assimilation and digital-twin state utilities.

A thin orchestration layer over :mod:`opifex.uncertainty.statespace`:
this package supplies the digital-twin-aware containers
(:class:`AssimilationState`), sensor-mask helpers, and a
``jax.lax.scan``-driven sequential update loop. The actual Kalman
math is re-exported from the canonical state-space module so callers
have a one-stop import surface without duplicating filter equations.
"""

from opifex.uncertainty.assimilation._uq_capabilities import ASSIMILATION_CAPABILITIES
from opifex.uncertainty.assimilation.state import (
    AssimilationState,
    build_default_metadata,
)
from opifex.uncertainty.assimilation.updates import (
    annotate_metadata,
    observation_matrix_from_mask,
    predict,
    sequential_update,
    update,
)

# Re-exports of the underlying Kalman math, so importers can use the
# whole pipeline through ``opifex.uncertainty.assimilation`` if they
# don't want to reach into the state-space subpackage directly.
from opifex.uncertainty.statespace import (
    enkf_update,
    etkf_update,
    kalman_predict,
    kalman_update,
    ukf_predict,
    ukf_update,
)


__all__ = [
    "ASSIMILATION_CAPABILITIES",
    "AssimilationState",
    "annotate_metadata",
    "build_default_metadata",
    "enkf_update",
    "etkf_update",
    "kalman_predict",
    "kalman_update",
    "observation_matrix_from_mask",
    "predict",
    "sequential_update",
    "ukf_predict",
    "ukf_update",
    "update",
]
