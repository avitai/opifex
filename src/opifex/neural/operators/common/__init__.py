"""Common utilities for neural operators."""

from opifex.neural.operators.common.protocols import CallableModule
from opifex.neural.operators.common.spectral_normalization import (
    AdaptiveSpectralNorm,
    PowerIteration,
    spectral_norm_summary,
    SpectralLinear,
    SpectralMultiHeadAttention,
    SpectralNorm,
    SpectralNormalizedConv,
)


__all__ = [
    "AdaptiveSpectralNorm",
    "CallableModule",
    "PowerIteration",
    "SpectralLinear",
    "SpectralMultiHeadAttention",
    "SpectralNorm",
    "SpectralNormalizedConv",
    "spectral_norm_summary",
]
