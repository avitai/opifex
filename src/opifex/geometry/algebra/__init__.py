"""Algebraic structures for geometric deep learning.

This module provides Lie groups and algebraic structures used in
geometric deep learning applications.
"""

from opifex.geometry.algebra.groups import (
    kabsch_rotation,
    principal_axis_rotations,
    SE2Group,
    SE3Group,
    SO2Group,
    SO3Group,
    weighted_kabsch_align,
)
from opifex.geometry.algebra.wigner import (
    clebsch_gordan,
    clebsch_gordan_numpy,
    wigner_d,
    wigner_d_fast,
)


__all__ = [
    "SE2Group",
    "SE3Group",
    "SO2Group",
    "SO3Group",
    "clebsch_gordan",
    "clebsch_gordan_numpy",
    "kabsch_rotation",
    "principal_axis_rotations",
    "weighted_kabsch_align",
    "wigner_d",
    "wigner_d_fast",
]
