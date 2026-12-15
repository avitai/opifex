"""Selective prediction abstention decisions.

Selective-risk scalar metrics (``risk_coverage_curve``, ``area_under_risk_coverage``,
``excess_aurc``) live in :mod:`calibrax.metrics.functional`.
"""

from __future__ import annotations

from opifex.uncertainty.selective.abstention import abstention_decision, AbstentionDecision


__all__ = [
    "AbstentionDecision",
    "abstention_decision",
]
