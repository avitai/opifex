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
    "gauss_legendre_nodes_weights",
    "gauss_legendre_quadrature",
]
