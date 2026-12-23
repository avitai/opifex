"""Matrix-function-vector products via Krylov projection and Chebyshev expansion.

Given a symmetric (or general square) operator ``A`` accessed only through
``matvec`` and a scalar function ``matfun`` analytic on the spectrum of
``A``, these routines approximate ``f(A) @ v`` without ever materialising
``A`` or ``f(A)``.

Algorithms
----------
* ``dense_funm_sym_eigh`` — apply ``matfun`` to a small dense symmetric
  matrix via eigendecomposition. Building block for the Krylov-projection
  matrix functions below.
* ``funm_lanczos_sym`` — symmetric Krylov projection: Lanczos →
  tridiagonal ``T`` → dense ``f(T)`` → lift via ``length * Q @ f(T) @ e_1``.
* ``funm_arnoldi`` — non-symmetric Krylov projection via Arnoldi.
* ``funm_chebyshev`` — Chebyshev polynomial expansion on a spectrum
  contained in ``(-1, 1)``. Cheaper than Lanczos / Arnoldi when ``matfun``
  is analytic on a bounded interval and the spectrum is known a priori.

References:
----------
* Higham — *Functions of Matrices: Theory and Computation* (2008).
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices*.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from opifex.linalg import safe_eigh
from opifex.uncertainty.linalg.krylov import arnoldi_hessenberg, lanczos_tridiag


if TYPE_CHECKING:
    from collections.abc import Callable


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _sym_funm_impl(matrix: jax.Array, matfun: Callable[[jax.Array], jax.Array]) -> jax.Array:
    """Apply ``matfun`` to symmetric ``matrix`` with Daleckii-Krein divided-difference JVP."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = safe_eigh(sym)
    transformed = matfun(eigvals)
    return jnp.matmul(
        eigvecs * transformed[None, :], eigvecs.T, precision=jax.lax.Precision.HIGHEST
    )


def _sym_funm_jvp(
    matfun: Callable[[jax.Array], jax.Array],
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Exact Daleckii-Krein JVP using divided differences and ``grad(matfun)`` on degeneracies."""
    (matrix,) = primals
    (dmatrix,) = tangents
    sym = 0.5 * (matrix + matrix.T)
    dsym = 0.5 * (dmatrix + dmatrix.T)
    eigvals, eigvecs = safe_eigh(sym)
    f_vals = matfun(eigvals)
    f_mat = _sym_funm_impl(sym, matfun)

    dtype = eigvals.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    diff_lam = eigvals[:, None] - eigvals[None, :]
    scale = jnp.maximum(one, jnp.max(jnp.abs(eigvals)))
    tol = jnp.asarray(16.0 * float(jnp.finfo(dtype).eps), dtype=dtype) * scale
    distinct = jnp.abs(diff_lam) > tol
    safe_diff = jnp.where(distinct, diff_lam, one)
    div_diff = (f_vals[:, None] - f_vals[None, :]) / safe_diff

    f_prime = jax.vmap(jax.grad(lambda s: jnp.sum(matfun(s))))(eigvals)
    midpoint_prime = 0.5 * (f_prime[:, None] + f_prime[None, :])
    loewner = jnp.where(distinct, div_diff, midpoint_prime)

    vt_da_v = jnp.matmul(
        jnp.matmul(eigvecs.T, dsym, precision=jax.lax.Precision.HIGHEST),
        eigvecs,
        precision=jax.lax.Precision.HIGHEST,
    )
    df = jnp.matmul(
        jnp.matmul(eigvecs, loewner * vt_da_v, precision=jax.lax.Precision.HIGHEST),
        eigvecs.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    return f_mat, df


_sym_funm_impl.defjvp(_sym_funm_jvp)


def dense_funm_sym_eigh(
    *,
    matrix: jax.Array,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Apply ``matfun`` to a dense symmetric matrix via eigendecomposition.

    Computes ``U @ diag(matfun(eigvals)) @ U.T`` where ``eigvals, U`` are
    the eigenvalues and orthonormal eigenvectors of ``matrix``, using a
    Daleckii-Krein divided-difference custom JVP so first-order derivatives
    remain exact even on repeated eigenvalues. For arbitrary-order derivatives
    of SPD matrix roots on degenerate spectra, prefer :func:`opifex.linalg.spd_sqrt`
    and :func:`opifex.linalg.spd_inv_sqrt`. ``matfun`` must be jittable and broadcast
    over the eigenvalue array.
    """
    return _sym_funm_impl(matrix, matfun)


def funm_lanczos_sym(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Compute ``matfun(A) @ init_vec`` via Lanczos for symmetric ``A``.

    Pipeline: Lanczos → tridiagonal ``T`` → dense ``f(T)`` → lift.

    Args:
        matvec: symmetric matvec callable.
        init_vec: vector ``v`` such that the function returns ``f(A) @ v``.
        num_matvecs: number of Lanczos iterations. Static.
        matfun: scalar function applied to eigenvalues of the tridiagonal
            projection. Must broadcast over a 1-D array.

    Returns:
        The approximation of ``matfun(A) @ init_vec`` as a ``(dim,)`` array.
    """
    length = jnp.linalg.norm(init_vec)
    basis, diag, off_diag = lanczos_tridiag(
        matvec=matvec, init_vec=init_vec, num_matvecs=num_matvecs
    )
    tridiagonal = jnp.diag(diag) + jnp.diag(off_diag, k=1) + jnp.diag(off_diag, k=-1)
    transformed = dense_funm_sym_eigh(matrix=tridiagonal, matfun=matfun)
    e1 = jnp.eye(num_matvecs)[0, :]
    return length * (basis @ (transformed @ e1))


def funm_arnoldi(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Compute ``matfun(A) @ init_vec`` via Arnoldi for general square ``A``.

    Pipeline: Arnoldi → Hessenberg ``H`` → dense ``f(H)`` via Schur–Parlett
    (:func:`jax.scipy.linalg.funm`) → lift. Works stably on non-normal and
    near-defective matrices where naive eigendecomposition fails.
    """
    length = jnp.linalg.norm(init_vec)
    basis, hessenberg = arnoldi_hessenberg(
        matvec=matvec, init_vec=init_vec, num_matvecs=num_matvecs
    )
    transformed_raw = jax.scipy.linalg.funm(hessenberg, matfun, disp=True)
    transformed = transformed_raw[0] if isinstance(transformed_raw, tuple) else transformed_raw
    e1 = jnp.eye(num_matvecs, dtype=transformed.dtype)[0, :]
    result = length * (basis.astype(transformed.dtype) @ (transformed @ e1))
    if jnp.iscomplexobj(init_vec):
        return result.astype(init_vec.dtype)
    return result.real.astype(init_vec.dtype)


def funm_chebyshev(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Compute ``matfun(A) @ init_vec`` via Chebyshev polynomial expansion.

    Assumes the spectrum of ``A`` is contained in ``(-1, 1)`` and
    ``matfun`` is analytic on that interval. Faster than Lanczos / Arnoldi
    when both conditions hold because no Krylov basis is built.

    Args:
        matvec: callable mapping ``(dim,)`` to ``(dim,)``.
        init_vec: vector ``v`` such that the function returns ``f(A) @ v``.
        num_matvecs: degree of the Chebyshev expansion (static).
        matfun: scalar function broadcasting over the Chebyshev nodes.

    Returns:
        Approximation of ``matfun(A) @ init_vec``.
    """
    indices = jnp.arange(num_matvecs, dtype=init_vec.dtype) + 1
    nodes = jnp.cos((2 * indices - 1) / (2 * num_matvecs) * jnp.pi)
    fx_nodes = matfun(nodes)

    t2_n = nodes
    t1_n = jnp.ones_like(nodes)
    c1 = jnp.mean(fx_nodes * t1_n)
    c2 = 2.0 * jnp.mean(fx_nodes * t2_n)

    t2_x = matvec(init_vec)
    t1_x = init_vec
    value = c1 * t1_x + c2 * t2_x

    def body(
        _step: int,
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Advance the Chebyshev recurrence by one term, accumulating the result."""
        value_state, t2_n_state, t1_n_state, t2_x_state, t1_x_state = state
        next_t2_n = 2.0 * nodes * t2_n_state - t1_n_state
        next_t1_n = t2_n_state
        next_c2 = 2.0 * jnp.mean(fx_nodes * next_t2_n)
        next_t2_x = 2.0 * matvec(t2_x_state) - t1_x_state
        next_t1_x = t2_x_state
        next_value = value_state + next_c2 * next_t2_x
        return next_value, next_t2_n, next_t1_n, next_t2_x, next_t1_x

    final = jax.lax.fori_loop(0, num_matvecs - 1, body, (value, t2_n, t1_n, t2_x, t1_x))
    return final[0]


__all__ = [
    "dense_funm_sym_eigh",
    "funm_arnoldi",
    "funm_chebyshev",
    "funm_lanczos_sym",
]
