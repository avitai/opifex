"""Shared boundary face identifiers for ``opifex.physics`` grid operators."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class BoundaryFace:
    """Validated axis/side identifier for one boundary face of an ``N``-D Cartesian grid.

    Attributes:
        axis: Zero-based spatial axis index (``axis >= 0``).
        side: ``-1`` for the low-index boundary (``index 0``) or ``1`` for the
            high-index boundary (``index -1``).
    """

    axis: int
    side: Literal[-1, 1]

    def __post_init__(self) -> None:
        """Validate ``axis`` and ``side`` at construction so invalid faces cannot exist."""
        if isinstance(self.axis, bool) or not isinstance(self.axis, int):
            raise TypeError(f"BoundaryFace.axis must be an int, got {type(self.axis).__name__}.")
        if self.axis < 0:
            raise ValueError(f"BoundaryFace.axis must be >= 0; got {self.axis}.")
        if isinstance(self.side, bool) or not isinstance(self.side, int):
            raise TypeError(f"BoundaryFace.side must be -1 or 1, got {type(self.side).__name__}.")
        if self.side not in (-1, 1):
            raise ValueError(f"BoundaryFace.side must be -1 or 1; got {self.side}.")


def validate_boundary_faces(
    faces: tuple[BoundaryFace, ...],
    ndim: int,
    *,
    name: str,
) -> frozenset[BoundaryFace]:
    """Validate a static tuple of :class:`BoundaryFace` entries against grid rank ``ndim``.

    Args:
        faces: Static tuple of :class:`BoundaryFace` objects.
        ndim: Number of spatial grid dimensions (must be ``>= 1``).
        name: Parameter name included in error messages.

    Returns:
        Validated ``frozenset`` of :class:`BoundaryFace` entries.

    Raises:
        TypeError: If ``faces`` is not a tuple or contains a non-:class:`BoundaryFace` item.
        ValueError: If any entry has ``axis >= ndim``.
    """
    if not isinstance(faces, tuple):
        raise TypeError(
            f"{name} must be a tuple of BoundaryFace entries; got {type(faces).__name__}."
        )
    for face in faces:
        if not isinstance(face, BoundaryFace):
            raise TypeError(
                f"{name} entries must be BoundaryFace instances; got {type(face).__name__}."
            )
        if face.axis >= ndim:
            raise ValueError(f"{name} entry {face!r} has axis >= {ndim} for {ndim}D grid.")
    return frozenset(faces)


__all__ = [
    "BoundaryFace",
    "validate_boundary_faces",
]
