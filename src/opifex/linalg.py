r"""Degeneracy-safe linear algebra decompositions and orthogonalization primitives.

Provides pure-JAX, transformation-compatible primitives:

* :func:`safe_eigh` — symmetric/Hermitian eigendecomposition with a first-order
  custom JVP that zeroes singular :math:`1 / (\lambda_j - \lambda_i)` eigenvector
  couplings within :math:`16 \varepsilon \max(1, \|\lambda\|_\infty)` (Giles 2008)
  so first-order gradients stay finite at repeated eigenvalues. Second-order
  differentiation at repeated eigenvalues fails loudly (``NaN``, matching
  :func:`jax.numpy.linalg.eigh`) because individual eigenvectors are not smoothly
  defined on degenerate blocks; smooth spectral matrix functions
  :math:`V f(\Lambda) V^\top` require Daleckii-Krein or Lyapunov JVPs (e.g.
  :func:`opifex.uncertainty.linalg.dense_funm_sym_eigh`).
* :func:`safe_svd` — real singular value decomposition (square and rectangular,
  reduced and full) with a first-order custom JVP that guards both repeated
  singular values and zero singular values (Giles 2008; Townsend 2016).
* :func:`orthogonalize_icgs2` — two-pass iterated classical Gram-Schmidt (ICGS)
  against an active orthonormal basis at ``Precision.HIGHEST``, shared by Krylov
  and iterative linear solvers.

References:
    * Giles, M. B. (2008). "An extended collection of matrix derivative results
      for forward and reverse mode algorithmic differentiation." Oxford NA-08/01.
    * Townsend, J. (2016). "Differentiating the singular value decomposition."
      Technical Report, University College London.
    * Giraud, L., Langou, J., & Rozložník, M. (2005). "The loss of orthogonality
      in the Gram-Schmidt orthogonalization process." *Comput. Math. Appl.* 50(7),
      1069-1075.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp


_HIGHEST = jax.lax.Precision.HIGHEST


def _hmatmul(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """Matrix multiply at ``Precision.HIGHEST`` (no TF32 truncation on GPU)."""
    return jnp.matmul(lhs, rhs, precision=_HIGHEST)


def _adjoint(mat: jax.Array) -> jax.Array:
    """Conjugate transpose over the last two axes."""
    transposed = jnp.swapaxes(mat, -2, -1)
    return jnp.conj(transposed) if jnp.iscomplexobj(mat) else transposed


def orthogonalize_icgs2(
    basis: jax.Array,
    vec: jax.Array,
    active_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Orthogonalize ``vec`` against active rows of ``basis`` via two-pass ICGS.

    Computes two passes of iterated classical Gram-Schmidt using the Hermitian inner
    product at ``Precision.HIGHEST`` so GPU TF32 never degrades Krylov orthogonality.
    Masks projection coefficients rather than copying ``basis`` (avoiding an extra
    basis-sized temporary buffer), so callers must keep inactive rows of ``basis``
    finite (e.g., zero-initialized).

    Args:
        basis: Basis matrix with orthonormal vectors stored along rows, shape ``(m, n)``;
            inactive rows (where ``active_mask`` is ``False``) must be finite.
        vec: Vector to orthogonalize, shape ``(n,)``.
        active_mask: Boolean mask of active basis rows, shape ``(m,)``.

    Returns:
        Tuple ``(coeffs, residual)`` where ``coeffs`` has shape ``(m,)`` (zero outside
        ``active_mask``) and ``residual`` has shape ``(n,)``.
    """
    zero_c = jnp.zeros(basis.shape[:1], dtype=vec.dtype)
    basis_conj = jnp.conj(basis)
    proj1 = jnp.where(
        active_mask,
        jnp.einsum("jc,c->j", basis_conj, vec, precision=_HIGHEST),
        zero_c,
    )
    mid = vec - jnp.einsum("j,jc->c", proj1, basis, precision=_HIGHEST)
    proj2 = jnp.where(
        active_mask,
        jnp.einsum("jc,c->j", basis_conj, mid, precision=_HIGHEST),
        zero_c,
    )
    residual = mid - jnp.einsum("j,jc->c", proj2, basis, precision=_HIGHEST)
    return proj1 + proj2, residual


@jax.custom_jvp
def safe_eigh(matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Symmetric/Hermitian eigendecomposition with degeneracy-safe autodiff.

    Args:
        matrix: Symmetric or Hermitian array of shape ``(..., n, n)``.

    Returns:
        Tuple ``(eigenvalues, eigenvectors)`` matching :func:`jax.numpy.linalg.eigh`.
    """
    eigvals, eigvecs = jnp.linalg.eigh(matrix)
    return eigvals, eigvecs


def _safe_eigh_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Custom JVP zeroing singular ``1 / (w_j - w_i)`` couplings on repeated eigenvalues."""
    (matrix,) = primals
    (dmatrix,) = tangents
    sym = 0.5 * (matrix + _adjoint(matrix))
    dsym = 0.5 * (dmatrix + _adjoint(dmatrix))
    # First-order contract: delegate primal solve to jnp.linalg.eigh so higher-order
    # differentiation at degenerate spectra fails loudly rather than silently dropping
    # degenerate-block eigenvector rotations.
    eigvals, eigvecs = jnp.linalg.eigh(sym)

    real_dtype = eigvals.dtype
    mat_dtype = eigvecs.dtype
    one = jnp.asarray(1.0, dtype=real_dtype)
    zero = jnp.asarray(0.0, dtype=real_dtype)
    n = sym.shape[-1]
    eye_n = jnp.eye(n, dtype=jnp.bool_)

    delta_w = eigvals[..., None, :] - eigvals[..., :, None]
    scale = jnp.maximum(one, jnp.max(jnp.abs(eigvals), axis=-1, keepdims=True))[..., None]
    tol = jnp.asarray(16.0 * float(jnp.finfo(real_dtype).eps), dtype=real_dtype) * scale
    non_deg = (~eye_n) & (jnp.abs(delta_w) > tol)
    safe_delta = jnp.where(non_deg, delta_w, one)
    f_mat = jnp.where(non_deg, one / safe_delta, zero).astype(mat_dtype)

    vh_da_v = _hmatmul(_hmatmul(_adjoint(eigvecs), dsym), eigvecs)
    diag = jnp.diagonal(vh_da_v, axis1=-2, axis2=-1)
    dw = jnp.real(diag).astype(real_dtype)
    dv = _hmatmul(eigvecs, f_mat * vh_da_v)
    return (eigvals, eigvecs), (dw, dv)


safe_eigh.defjvp(_safe_eigh_jvp)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def safe_svd(
    matrix: jax.Array,
    full_matrices: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Singular value decomposition with degeneracy- and rank-deficiency-safe autodiff.

    First-order derivatives stay finite at repeated and zero singular values. Second-order
    differentiation delegates to :func:`jax.numpy.linalg.svd`'s JVP, which fails loudly at
    degenerate singular values and raises :class:`NotImplementedError` on rectangular inputs
    when ``full_matrices=True`` (pass ``full_matrices=False`` for higher-order AD on
    distinct-spectrum rectangular matrices).

    Args:
        matrix: Real array of shape ``(..., m, n)``.
        full_matrices: Whether to return full ``(..., m, m)`` / ``(..., n, n)``
            unitary factors (default ``True``) or reduced ``k = min(m, n)`` factors.

    Returns:
        Tuple ``(u, s, vh)`` matching :func:`jax.numpy.linalg.svd`.
    """
    u, s, vh = jnp.linalg.svd(matrix, full_matrices=full_matrices)
    return u, s, vh


def _svd_rectangular_terms(
    dmat: jax.Array,
    u: jax.Array,
    vh: jax.Array,
    dp: jax.Array,
    inv_s: jax.Array,
    du_k: jax.Array,
    dv_k: jax.Array,
    *,
    full_matrices: bool,
) -> tuple[jax.Array, jax.Array]:
    """Assemble orthogonal-complement and full-nullspace tangents for rectangular SVD."""
    m, n = dmat.shape[-2], dmat.shape[-1]
    k = min(m, n)
    u_k = u[..., :, :k]
    vh_k = vh[..., :k, :]
    v_k = jnp.swapaxes(vh_k, -2, -1)
    dp_t = jnp.swapaxes(dp, -2, -1)

    if m > k:
        u_perp_da_v = _hmatmul(dmat, v_k) - _hmatmul(u_k, dp)
        du_k = du_k + u_perp_da_v * inv_s[..., None, :]
    if n > k:
        v_perp_dat_u = _hmatmul(jnp.swapaxes(dmat, -2, -1), u_k) - _hmatmul(v_k, dp_t)
        dv_k = dv_k + v_perp_dat_u * inv_s[..., None, :]

    if full_matrices and m > k:
        u_perp = u[..., :, k:]
        proj = _hmatmul(jnp.swapaxes(u_perp, -2, -1), du_k)
        du = jnp.concatenate([du_k, -_hmatmul(u_k, jnp.swapaxes(proj, -2, -1))], axis=-1)
    else:
        du = du_k

    dvh_k = jnp.swapaxes(dv_k, -2, -1)
    if full_matrices and n > k:
        vh_perp = vh[..., k:, :]
        dvh = jnp.concatenate([dvh_k, -_hmatmul(_hmatmul(vh_perp, dv_k), vh_k)], axis=-2)
    else:
        dvh = dvh_k
    return du, dvh


def _safe_svd_jvp(
    full_matrices: bool,
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """Custom JVP guarding repeated and zero singular values (Giles 2008; Townsend 2016)."""
    (mat,) = primals
    (dmat,) = tangents
    # First-order contract: delegate primal solve to jnp.linalg.svd so higher-order
    # differentiation at degenerate spectra fails loudly rather than silently wrong.
    u, s, vh = jnp.linalg.svd(mat, full_matrices=full_matrices)

    k = min(mat.shape[-2], mat.shape[-1])
    dtype = s.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    eps16 = jnp.asarray(16.0 * float(jnp.finfo(dtype).eps), dtype=dtype)

    u_k = u[..., :, :k]
    v_k = jnp.swapaxes(vh[..., :k, :], -2, -1)
    dp = _hmatmul(_hmatmul(jnp.swapaxes(u_k, -2, -1), dmat), v_k)
    dp_t = jnp.swapaxes(dp, -2, -1)
    ds = jnp.diagonal(dp, axis1=-2, axis2=-1)

    s_sq = s * s
    delta_s2 = s_sq[..., None, :] - s_sq[..., :, None]
    tol_s2 = eps16 * jnp.maximum(one, jnp.max(s_sq, axis=-1, keepdims=True))[..., None]
    non_deg = (~jnp.eye(k, dtype=jnp.bool_)) & (jnp.abs(delta_s2) > tol_s2)
    f_mat = jnp.where(non_deg, one / jnp.where(non_deg, delta_s2, one), zero)

    tol_s = eps16 * jnp.maximum(one, jnp.max(s, axis=-1, keepdims=True))
    nonzero_s = s > tol_s
    inv_s = jnp.where(nonzero_s, one / jnp.where(nonzero_s, s, one), zero)

    s_row = s[..., None, :]
    s_col = s[..., :, None]
    du_k = _hmatmul(u_k, f_mat * (dp * s_row + s_col * dp_t))
    dv_k = _hmatmul(v_k, f_mat * (s_col * dp + dp_t * s_row))
    du, dvh = _svd_rectangular_terms(
        dmat, u, vh, dp, inv_s, du_k, dv_k, full_matrices=full_matrices
    )
    return (u, s, vh), (du, ds, dvh)


safe_svd.defjvp(_safe_svd_jvp)


__all__ = ["orthogonalize_icgs2", "safe_eigh", "safe_svd"]
