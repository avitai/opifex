"""Shared fixtures and JAX x64 pinning for the quantum integral tests.

The Gaussian-integral engine is validated at float64 against an eager
cross-check and PySCF, so x64 is enabled for the whole package.
"""

from __future__ import annotations

from collections.abc import Iterator  # noqa: TC003

import jax
import pytest


@pytest.fixture(scope="function", autouse=True)
def quantum_x64() -> Iterator[None]:
    """Enable x64 for every integral test."""
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)
