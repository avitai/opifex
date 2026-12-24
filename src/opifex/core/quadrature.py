"""Shared high-precision quadrature rules computed in float64."""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, DTypeLike


@functools.lru_cache(maxsize=64)
def gauss_legendre_nodes_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``float64`` Gauss-Legendre nodes and weights on ``[-1, 1]``.

    Computed once per node count via :func:`numpy.polynomial.legendre.leggauss` in
    ``float64`` precision so callers in both ``float32`` and ``float64`` share one
    exact static table without runtime eigendecomposition.

    Args:
        n: Positive number of Gauss-Legendre quadrature nodes.

    Returns:
        Tuple ``(nodes, weights)`` of read-only ``float64`` NumPy arrays of shape ``(n,)``.

    Raises:
        ValueError: If ``n < 1``.
    """
    if n < 1:
        msg = f"Gauss-Legendre node count must be at least 1, got {n}"
        raise ValueError(msg)
    nodes, weights = np.polynomial.legendre.leggauss(n)
    nodes = np.asarray(nodes, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


@functools.lru_cache(maxsize=64)
def gauss_kronrod_nodes_weights(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``float64`` Gauss-Kronrod ``(G_n, K_{2n+1})`` rules on ``[-1, 1]``.

    Computes the Stieltjes polynomial ``E_{n+1}`` orthogonal to ``P_n`` in the Legendre
    basis via an exact ``(2n + 2)``-point Gauss-Legendre inner product, interlaces its
    ``n + 1`` roots with the ``n`` Gauss-Legendre nodes (placed at odd indices
    ``1, 3, ..., 2n - 1``), and solves the Legendre moment system for the ``2n + 1``
    Kronrod weights (exact for polynomials of degree ``<= 3n + 1``, or ``3n + 2`` for odd
    ``n``; Piessens et al. 1983, QUADPACK).

    Args:
        n: Positive base Gauss-Legendre node count (returns ``2n + 1`` Kronrod nodes).

    Returns:
        Tuple ``(nodes_k, weights_k, weights_g_embedded)`` of read-only ``float64`` NumPy
        arrays of shape ``(2n + 1,)``, where ``weights_g_embedded`` places the ``n``
        Gauss-Legendre weights at odd indices and zero at even indices so the a-posteriori
        error estimate ``|Q_K - Q_G|`` reuses the same ``2n + 1`` integrand evaluations.

    Raises:
        ValueError: If ``n < 1``.
    """
    if n < 1:
        msg = f"Gauss-Kronrod base node count must be at least 1, got {n}"
        raise ValueError(msg)
    x_g, w_g = gauss_legendre_nodes_weights(n)
    x_q, w_q = gauss_legendre_nodes_weights(2 * n + 2)
    p_mat = np.polynomial.legendre.legvander(x_q, n + 1)
    w_pn = w_q * p_mat[:, n]
    # E_{n+1} has parity (n + 1) mod 2; P_n * E_{n+1} is odd, so test against odd P_k.
    j_idx = np.arange((n + 1) % 2, n + 1, 2)
    k_idx = np.arange(1, n + 1, 2)
    lhs = (p_mat[:, k_idx].T * w_pn[None, :]) @ p_mat[:, j_idx]
    rhs = -((p_mat[:, k_idx].T * w_pn[None, :]) @ p_mat[:, n + 1])
    coeffs = np.zeros(n + 2, dtype=np.float64)
    coeffs[j_idx] = np.linalg.solve(lhs, rhs)
    coeffs[n + 1] = 1.0
    x_stieltjes = np.sort(np.real(np.polynomial.legendre.legroots(coeffs)))

    nodes_k = np.empty(2 * n + 1, dtype=np.float64)
    nodes_k[0::2] = x_stieltjes
    nodes_k[1::2] = x_g
    v_leg = np.polynomial.legendre.legvander(nodes_k, 2 * n).T
    moments = np.zeros(2 * n + 1, dtype=np.float64)
    moments[0] = 2.0
    weights_k = np.linalg.solve(v_leg, moments)

    nodes_k = 0.5 * (nodes_k - nodes_k[::-1])
    weights_k = 0.5 * (weights_k + weights_k[::-1])
    weights_g_embedded = np.zeros(2 * n + 1, dtype=np.float64)
    weights_g_embedded[1::2] = w_g

    nodes_k.setflags(write=False)
    weights_k.setflags(write=False)
    weights_g_embedded.setflags(write=False)
    return nodes_k, weights_k, weights_g_embedded


def gauss_legendre_quadrature(
    n: int,
    *,
    dtype: DTypeLike | None = None,
) -> tuple[Array, Array]:
    """Return Gauss-Legendre quadrature nodes and weights on ``[-1, 1]`` as JAX arrays.

    Args:
        n: Positive number of quadrature points.
        dtype: Target floating dtype. Defaults to ``jnp.float32`` when ``None``.

    Returns:
        Tuple ``(points, weights)`` of shape ``(n,)`` cast from the cached ``float64``
        :func:`gauss_legendre_nodes_weights` table.
    """
    nodes_np, weights_np = gauss_legendre_nodes_weights(n)
    target_dtype = jnp.float32 if dtype is None else jnp.dtype(dtype)
    return jnp.asarray(nodes_np, dtype=target_dtype), jnp.asarray(weights_np, dtype=target_dtype)


__all__ = [
    "gauss_kronrod_nodes_weights",
    "gauss_legendre_nodes_weights",
    "gauss_legendre_quadrature",
]
