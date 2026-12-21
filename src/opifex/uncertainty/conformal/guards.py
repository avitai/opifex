"""Pre-flight guards for group-conditional (Mondrian) conformal calibration.

Two inputs have no finite ``1 - alpha`` conformal threshold:

1. **A calibration group too small for the requested level.** Split conformal
   requires ``ceil((n + 1) * (1 - alpha)) <= n`` (i.e.,
   ``n >= minimum_calibration_size(alpha=alpha)``); below that threshold,
   the calibrator returns ``+inf`` intervals.
2. **A test group absent from calibration.** It contributed no conformity
   scores, so it produces unbounded ``(-inf, +inf)`` intervals at test time.

These helpers inspect group counts and refuse underfilled or uncalibrated
groups at the workflow boundary, naming the offending group identifiers before
unbounded intervals propagate silently into downstream interval metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TYPE_CHECKING

import numpy as np

from opifex.uncertainty.conformal.scores import minimum_calibration_size


if TYPE_CHECKING:
    from jaxtyping import Array, Int


#: Maximum number of offending group IDs named verbatim before summarising the rest.
NAMED_GROUP_LIMIT: Final[int] = 10


class UnderfilledGroupError(ValueError):
    """A calibration group holds too few points for the requested miscoverage level."""


class UncalibratedGroupError(ValueError):
    """A test group has no calibration data and therefore no finite conformal threshold."""


@dataclass(frozen=True, slots=True)
class GroupSizes:
    """Per-group calibration sample counts alongside the level's required minimum.

    Attributes:
        group_ids: Distinct group identifiers, sorted ascending.
        sizes: Calibration sample counts aligned with ``group_ids``.
        minimum_required: ``minimum_calibration_size(alpha=alpha)`` for the
            evaluated miscoverage level.
    """

    group_ids: tuple[int, ...]
    sizes: tuple[int, ...]
    minimum_required: int

    @property
    def underfilled(self) -> tuple[tuple[int, int], ...]:
        """Groups below ``minimum_required``, as ``(group_id, size)`` pairs."""
        return tuple(
            (group_id, size)
            for group_id, size in zip(self.group_ids, self.sizes, strict=True)
            if size < self.minimum_required
        )

    @property
    def is_sufficient(self) -> bool:
        """Whether every calibration group meets ``minimum_required``."""
        return not self.underfilled

    @property
    def smallest(self) -> int:
        """Sample count of the smallest calibration group."""
        return min(self.sizes)


def measure_group_sizes(*, groups: Int[Array, " calibration"], alpha: float) -> GroupSizes:
    """Count calibration points per group without raising on underfilled groups.

    Args:
        groups: 1-D integer group identifier per calibration sample.
        alpha: Miscoverage level in ``(0, 1)``.

    Returns:
        :class:`GroupSizes` carrying sorted group IDs, counts, and the
        minimum calibration size required for ``alpha``.

    Raises:
        ValueError: If ``groups`` is not 1-D or is empty.
    """
    required = minimum_calibration_size(alpha=alpha)
    values = np.asarray(groups)
    if values.ndim != 1:
        raise ValueError(f"groups must be 1-D, one entry per calibration point, got {values.shape}")
    if values.size == 0:
        raise ValueError("no calibration points, so there are no groups to size")

    identifiers, counts = np.unique(values, return_counts=True)
    return GroupSizes(
        group_ids=tuple(int(identifier) for identifier in identifiers),
        sizes=tuple(int(count) for count in counts),
        minimum_required=required,
    )


def _summarise_groups(pairs: tuple[tuple[int, int], ...]) -> str:
    """Render ``(group_id, size)`` pairs with bounded length for error messages."""
    shown = ", ".join(f"{group_id} (n={size})" for group_id, size in pairs[:NAMED_GROUP_LIMIT])
    if len(pairs) > NAMED_GROUP_LIMIT:
        return f"{shown}, and {len(pairs) - NAMED_GROUP_LIMIT} more"
    return shown


def require_calibratable_groups(*, groups: Int[Array, " calibration"], alpha: float) -> GroupSizes:
    """Refuse a calibration set holding any group smaller than ``minimum_calibration_size``.

    Args:
        groups: 1-D integer group identifier per calibration sample.
        alpha: Miscoverage level in ``(0, 1)``.

    Returns:
        :class:`GroupSizes` when every group is sufficiently populated.

    Raises:
        UnderfilledGroupError: If any group holds fewer than
            ``minimum_calibration_size(alpha=alpha)`` points.
    """
    sizes = measure_group_sizes(groups=groups, alpha=alpha)
    if not sizes.is_sufficient:
        raise UnderfilledGroupError(
            f"{len(sizes.underfilled)} group(s) hold fewer than "
            f"{sizes.minimum_required} calibration points required for alpha={alpha}: "
            f"{_summarise_groups(sizes.underfilled)}. Merge undersized groups, "
            "widen alpha, or calibrate them separately."
        )
    return sizes


def require_calibrated_groups(
    *,
    calibration_groups: Int[Array, " calibration"],
    test_groups: Int[Array, " test"],
) -> None:
    """Refuse test groups that did not appear in the calibration partition.

    Args:
        calibration_groups: Group identifiers present during calibration.
        test_groups: Group identifiers queried at prediction time.

    Raises:
        UncalibratedGroupError: If any test group is absent from calibration.
    """
    calibrated = set(np.asarray(calibration_groups).ravel().tolist())
    unseen = sorted(set(np.asarray(test_groups).ravel().tolist()) - calibrated)
    if unseen:
        named = ", ".join(str(group_id) for group_id in unseen[:NAMED_GROUP_LIMIT])
        suffix = (
            f", and {len(unseen) - NAMED_GROUP_LIMIT} more"
            if len(unseen) > NAMED_GROUP_LIMIT
            else ""
        )
        raise UncalibratedGroupError(
            f"{len(unseen)} test group(s) have no calibration data: {named}{suffix}. "
            "Group on a feature shared by both calibration and test partitions or "
            "calibrate the missing groups before predicting."
        )


__all__ = [
    "NAMED_GROUP_LIMIT",
    "GroupSizes",
    "UncalibratedGroupError",
    "UnderfilledGroupError",
    "measure_group_sizes",
    "require_calibratable_groups",
    "require_calibrated_groups",
]
