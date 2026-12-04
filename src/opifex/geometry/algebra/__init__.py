"""Algebraic structures for geometric deep learning.

This module provides Lie groups and algebraic structures used in
geometric deep learning applications.
"""

from opifex.geometry.algebra.groups import principal_axis_rotations, SE3Group, SO3Group
from opifex.geometry.algebra.wigner import (
    clebsch_gordan,
    clebsch_gordan_numpy,
    wigner_d,
    wigner_d_fast,
)


__all__ = [
    "SE3Group",
    "SO3Group",
    "clebsch_gordan",
    "clebsch_gordan_numpy",
    "principal_axis_rotations",
    "wigner_d",
    "wigner_d_fast",
]
