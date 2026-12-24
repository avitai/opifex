"""
Opifex Physics Infrastructure

JAX-native physics solvers and numerical methods for scientific computing.
Supports PDE solvers, numerical schemes, and physics-informed neural networks.
"""

from opifex.physics import absorbing, boundary, finite_difference, solvers
from opifex.physics.absorbing import (
    build_cfs_pml_coefficients,
    cerjan_sponge_profile,
    cfs_pml_scaled_derivative,
    cfs_pml_update_memory,
    CFSPMLCoefficients,
    CFSPMLConfig,
    telegrapher_sponge_profile,
)
from opifex.physics.boundary import BoundaryFace, validate_boundary_faces
from opifex.physics.finite_difference import (
    laplacian_4th,
    laplacian_sbp4,
    sbp4_norm_weights,
)


__all__ = [
    "BoundaryFace",
    "CFSPMLCoefficients",
    "CFSPMLConfig",
    "absorbing",
    "boundary",
    "build_cfs_pml_coefficients",
    "cerjan_sponge_profile",
    "cfs_pml_scaled_derivative",
    "cfs_pml_update_memory",
    "finite_difference",
    "laplacian_4th",
    "laplacian_sbp4",
    "sbp4_norm_weights",
    "solvers",
    "telegrapher_sponge_profile",
    "validate_boundary_faces",
]
