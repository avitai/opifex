"""Shared validation helpers for linear and non-linear multi-fidelity GPs."""

from __future__ import annotations


def validate_target_level(target_level: int, num_levels: int) -> None:
    """Validate that ``target_level`` is a non-boolean integer inside ``[0, num_levels - 1]``.

    Args:
        target_level: Fidelity level index requested by the caller.
        num_levels: Total number of fidelity levels stored in the fitted GP state.

    Raises:
        ValueError: When ``target_level`` is a ``bool``, non-integer, or out of bounds.
    """
    if (
        isinstance(target_level, bool)
        or not isinstance(target_level, int)
        or not (0 <= target_level < num_levels)
    ):
        raise ValueError(
            f"target_level must be an integer in [0, {num_levels - 1}]; got {target_level!r}."
        )


__all__ = ["validate_target_level"]
