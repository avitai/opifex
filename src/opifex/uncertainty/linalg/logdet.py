"""Stochastic Lanczos quadrature for log-determinant estimation.

For a symmetric positive-definite operator ``A`` accessed only through a
``matvec`` callable, this module estimates ``log det(A) = trace(log(A))``
using stochastic Lanczos quadrature (SLQ): for each Rademacher probe
``v``, the quadratic form ``v.T @ log(A) @ v`` is approximated via the
Lanczos tridiagonalisation, and the trace estimator averages over probes.

Algorithm
---------
1. Sample ``num_samples`` Rademacher probes (per-entry ±1).
2. For each probe, normalise to unit length, build a Lanczos
   tridiagonalisation of dimension ``num_matvecs``, and compute
   ``length^2 * e_1.T @ log(T) @ e_1`` using ``dense_funm_sym_eigh(log)``.
3. Return the mean of the per-probe estimates.

References:
----------
* Ubaru, Chen, Saad 2017 — *Fast estimation of tr(f(A)) via stochastic
  Lanczos quadrature*, SIAM J. Matrix Anal. Appl.
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices*.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from opifex.uncertainty.linalg.funm import dense_funm_sym_eigh
from opifex.uncertainty.linalg.krylov import complete_krylov_projection, lanczos_tridiag


def slq_logdet(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    dim: int,
    num_samples: int,
    num_matvecs: int,
    key: jax.Array,
) -> jax.Array:
    """Estimate ``log det(A)`` for symmetric positive-definite ``A``.

    Args:
        matvec: SPD matvec callable.
        dim: matrix dimension ``n`` (static).
        num_samples: number of Rademacher probes (static). Variance of
            the estimator scales as ``O(1 / num_samples)``.
        num_matvecs: Lanczos depth per probe (static). Higher depth
            improves the per-probe quadratic-form approximation.
        key: PRNG key, split into one substream per probe.

    Returns:
        Scalar JAX array containing the SLQ estimate of ``log det(A)``.
    """
    bernoulli = jax.random.bernoulli(key, shape=(num_samples, dim))
    probes = 2.0 * bernoulli.astype(jnp.float32) - 1.0

    def per_probe_estimate(probe: jax.Array) -> jax.Array:
        """Return the Lanczos-quadrature log-determinant estimate for one probe vector."""
        _basis, diag, off_diag = lanczos_tridiag(
            matvec=matvec, init_vec=probe, num_matvecs=num_matvecs
        )
        work_dtype = diag.dtype
        length = jnp.linalg.norm(probe.astype(work_dtype))
        off_diag_arr = jnp.asarray(off_diag, dtype=work_dtype)
        tridiagonal = complete_krylov_projection(
            jnp.diag(diag) + jnp.diag(off_diag_arr, k=1) + jnp.diag(off_diag_arr, k=-1)
        )
        log_tridiagonal = dense_funm_sym_eigh(matrix=tridiagonal, matfun=jnp.log)
        e1 = jnp.eye(num_matvecs, dtype=work_dtype)[0, :]
        return length**2 * (e1 @ log_tridiagonal @ e1)

    estimates = jax.vmap(per_probe_estimate)(probes)
    return jnp.mean(estimates)


__all__ = ["slq_logdet"]
