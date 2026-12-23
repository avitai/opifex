"""Hardware identity is substrax's and hardware specs are calibrax's.

Opifex keeps neither local JAX runtime setup helpers nor local GPU/layout wrapper modules.
"""

from __future__ import annotations

import importlib.util

import opifex
import opifex.core


def test_jax_runtime_and_gpu_wrapper_modules_are_gone() -> None:
    """JAX runtime settings and profiling belong to substrax and calibrax."""
    for module_name in (
        "opifex.core.device_utils",
        "opifex.core.gpu_acceleration",
        "opifex.core.optimization",
    ):
        assert importlib.util.find_spec(module_name) is None, module_name
    for name in (
        "get_device_info",
        "get_platform",
        "is_gpu_available",
        "configure_jax_precision",
        "OptimizedGPUManager",
        "RooflineMemoryManager",
        "MixedPrecisionOptimizer",
    ):
        assert not hasattr(opifex.core, name), name
        assert name not in opifex.core.__all__, name
    assert not hasattr(opifex, "setup_jax_optimization")
