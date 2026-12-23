"""Shared JAX x64 pinning for the neural-wavefunction / VMC tests.

VMC energies are validated against *exact* reference values to chemical
accuracy (~1 mHa), so float64 is enabled for the whole package.
"""

from __future__ import annotations

from collections.abc import Iterator  # noqa: TC003

import jax
import pytest


@pytest.fixture(scope="function", autouse=True)
def vmc_x64() -> Iterator[None]:
    """Enable x64 for every VMC test."""
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)
