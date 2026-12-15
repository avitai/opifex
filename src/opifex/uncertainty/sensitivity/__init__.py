"""Global and local sensitivity analysis utilities.

Three complementary techniques for model-input sensitivity and identifiability:

* :func:`sobol_indices` — variance-based first-order and total-order indices via
  Saltelli/Jansen pick-freeze with randomized QMC Halton sampling.
* :func:`morris_screening` — elementary-effects screening with optional Campolongo
  et al. (2007) optimal trajectory selection.
* :func:`jacobian_identifiability` — local scaled-Jacobian SVD practical identifiability
  and Brun et al. (2001) collinearity index.
"""

from opifex.uncertainty.sensitivity.identifiability import (
    collinearity_index_for_subset,
    IdentifiabilityResult,
    jacobian_identifiability,
)
from opifex.uncertainty.sensitivity.morris import morris_screening, MorrisResult
from opifex.uncertainty.sensitivity.sobol import sobol_indices, SobolResult, SobolSamplingKind


__all__ = [
    "IdentifiabilityResult",
    "MorrisResult",
    "SobolResult",
    "SobolSamplingKind",
    "collinearity_index_for_subset",
    "jacobian_identifiability",
    "morris_screening",
    "sobol_indices",
]
