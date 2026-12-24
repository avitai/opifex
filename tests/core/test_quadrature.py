"""Tests for shared high-precision quadrature tables in ``opifex.core.quadrature``."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import unit_roundoff

from opifex.core.quadrature import (
    gauss_kronrod_nodes_weights,
    gauss_legendre_nodes_weights,
    gauss_legendre_quadrature,
    gauss_order_for_unit_roundoff,
)


@pytest.mark.parametrize("n", [1, 3, 5, 8, 12])
def test_gauss_legendre_tables_match_numpy_and_exact_polynomial_degree(n: int) -> None:
    """Cached Gauss-Legendre tables match ``leggauss``, sum to 2, and integrate degree ``2n-1``."""
    nodes, weights = gauss_legendre_nodes_weights(n)
    ref_nodes, ref_weights = np.polynomial.legendre.leggauss(n)
    assert nodes.dtype == np.float64
    assert weights.dtype == np.float64
    assert np.array_equal(nodes, ref_nodes)
    assert np.array_equal(weights, ref_weights)

    u64 = unit_roundoff(jnp.float64)
    assert abs(float(np.sum(weights)) - 2.0) <= 2.0 * n * u64

    # Exact for every monomial x^d with 0 <= d <= 2n - 1 (odd degrees integrate to 0 by symmetry).
    for deg in range(2 * n):
        exact = 0.0 if deg % 2 == 1 else 2.0 / (deg + 1)
        got = float(np.sum(weights * (nodes**deg)))
        # Sum of n terms of magnitude <= 2: rounding error <= 2 * (n + 2) * u64.
        assert abs(got - exact) <= 4.0 * (n + 2) * u64

    # JAX wrapper casts the cached float64 table with <= 1 u rounding in float32.
    u32 = unit_roundoff(jnp.float32)
    pts32, wts32 = gauss_legendre_quadrature(n)
    assert pts32.dtype == jnp.float32
    assert wts32.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(pts32 - jnp.asarray(ref_nodes, dtype=jnp.float32)))) <= u32
    assert float(jnp.max(jnp.abs(wts32 - jnp.asarray(ref_weights, dtype=jnp.float32)))) <= u32


@pytest.mark.parametrize("n", [2, 3, 5, 7, 11])
def test_gauss_kronrod_rules_embed_gauss_and_integrate_degree_3n_plus_1(n: int) -> None:
    """``(G_n, K_{2n+1})`` embeds ``G_n`` at odd indices and integrates degree ``3n + 1``."""
    x_k, w_k, w_g_emb = gauss_kronrod_nodes_weights(n)
    x_g, w_g = gauss_legendre_nodes_weights(n)
    assert x_k.shape == (2 * n + 1,)
    assert w_k.shape == (2 * n + 1,)
    assert w_g_emb.shape == (2 * n + 1,)
    assert bool(np.all(np.diff(x_k) > 0.0))
    assert bool(np.all(w_k > 0.0))

    u64 = unit_roundoff(jnp.float64)
    # Odd indices hold the exact embedded Gauss-Legendre nodes and weights.
    assert float(np.max(np.abs(x_k[1::2] - x_g))) <= 2.0 * u64
    assert np.array_equal(w_g_emb[1::2], w_g)
    assert np.all(w_g_emb[0::2] == 0.0)
    assert abs(float(np.sum(w_k)) - 2.0) <= 4.0 * (2 * n + 1) * u64

    max_deg = 3 * n + 1 if n % 2 == 0 else 3 * n + 2
    for deg in range(max_deg + 1):
        exact = 0.0 if deg % 2 == 1 else 2.0 / (deg + 1)
        got = float(np.sum(w_k * (x_k**deg)))
        assert abs(got - exact) <= 8.0 * (2 * n + 2) * u64


def test_quadrature_rejects_nonpositive_order() -> None:
    """Table constructors and order derivation reject non-positive or non-finite inputs."""
    with pytest.raises(ValueError, match="at least 1"):
        gauss_legendre_nodes_weights(0)
    with pytest.raises(ValueError, match="at least 1"):
        gauss_kronrod_nodes_weights(0)
    for bad in (0.0, -1e-7, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            gauss_order_for_unit_roundoff(bad)
