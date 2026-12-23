"""Field abstractions for scientific computing on structured grids.

Provides immutable JAX pytree field types and differential operators
inspired by PhiFlow, implemented in pure JAX.

Reference:
    Holl et al. "PhiFlow: A Differentiable PDE Solving Framework"
"""

from opifex.fields.advection import maccormack, semi_lagrangian
from opifex.fields.field import Box, CenteredGrid, Extrapolation
from opifex.fields.interpolation import (
    bilinear_gather,
    bilinear_gather_stencil,
    bilinear_splat,
    bilinear_splat_stencil,
    bilinear_stencil,
    BilinearStencil,
    scale_bilinear_stencil,
)
from opifex.fields.operations import curl_2d, divergence, gradient, laplacian
from opifex.fields.pressure import pressure_solve_lsmr, pressure_solve_spectral
from opifex.fields.remapping import (
    conservative_remap,
    ELLPACKRemapper,
    RemapCorrection,
    SeparableRemapper,
)


__all__ = [
    "BilinearStencil",
    "Box",
    "CenteredGrid",
    "ELLPACKRemapper",
    "Extrapolation",
    "RemapCorrection",
    "SeparableRemapper",
    "bilinear_gather",
    "bilinear_gather_stencil",
    "bilinear_splat",
    "bilinear_splat_stencil",
    "bilinear_stencil",
    "conservative_remap",
    "curl_2d",
    "divergence",
    "gradient",
    "laplacian",
    "maccormack",
    "pressure_solve_lsmr",
    "pressure_solve_spectral",
    "scale_bilinear_stencil",
    "semi_lagrangian",
]
