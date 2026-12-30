"""Tests for matrix-free Krylov decompositions.

References
----------
* Lanczos 1950 — *An iteration method for the solution of the eigenvalue problem
  of linear differential and integral operators*.
* Arnoldi 1951 — *The principle of minimized iterations in the solution of the
  matrix eigenvalue problem*.
* Golub & Kahan 1965 — *Calculating the singular values and pseudo-inverse of a
  matrix*.
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices* (differentiable Lanczos / Arnoldi).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from opifex.uncertainty.linalg import (
    arnoldi_hessenberg,
    dense_funm_sym_eigh,
    golub_kahan_bidiag,
    lanczos_tridiag,
    slq_logdet,
)


def test_lanczos_tridiag_basis_is_orthonormal() -> None:
    """Lanczos vectors form an orthonormal basis of the Krylov subspace.

    Cite: Lanczos 1950. After ``num_matvecs`` iterations the columns of the
    returned basis should satisfy ``basis.T @ basis ≈ I``.
    """
    rng = jax.random.PRNGKey(0)
    raw = jax.random.normal(rng, (6, 6))
    matrix = raw @ raw.T + 0.1 * jnp.eye(6)  # SPD

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(1), (6,))
    basis, diag, off_diag = lanczos_tridiag(matvec=matvec, init_vec=init_vec, num_matvecs=6)
    gram = basis.T @ basis
    assert basis.shape == (6, 6)
    assert diag.shape == (6,)
    assert off_diag.shape == (5,)
    assert jnp.allclose(gram, jnp.eye(6), atol=1e-3)


def test_lanczos_tridiag_reconstructs_symmetric_operator() -> None:
    """Full-dimension Lanczos recovers ``A = V T V^T`` exactly (modulo roundoff)."""
    rng = jax.random.PRNGKey(2)
    raw = jax.random.normal(rng, (5, 5))
    matrix = 0.5 * (raw + raw.T) + 0.5 * jnp.eye(5)

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(3), (5,))
    basis, diag, off_diag = lanczos_tridiag(matvec=matvec, init_vec=init_vec, num_matvecs=5)
    tridiagonal = jnp.diag(diag) + jnp.diag(off_diag, k=1) + jnp.diag(off_diag, k=-1)
    reconstructed = basis @ tridiagonal @ basis.T
    assert jnp.allclose(reconstructed, matrix, atol=1e-3)


def test_lanczos_tridiag_is_jit_compatible() -> None:
    """The Lanczos forward pass must compile under ``jax.jit``."""
    matrix = jnp.diag(jnp.asarray([1.0, 2.0, 3.0, 4.0]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(lambda v: lanczos_tridiag(matvec=matvec, init_vec=v, num_matvecs=4))
    basis, diag, off_diag = jitted(jnp.asarray([1.0, 1.0, 1.0, 1.0]))
    assert basis.shape == (4, 4)
    assert jnp.all(jnp.isfinite(diag))
    assert jnp.all(jnp.isfinite(off_diag))


def test_arnoldi_hessenberg_basis_is_orthonormal_on_non_symmetric_matrix() -> None:
    """Arnoldi produces an orthonormal basis of the Krylov subspace.

    Cite: Arnoldi 1951. For non-symmetric matrices the projection is upper
    Hessenberg, not tridiagonal.
    """
    rng = jax.random.PRNGKey(11)
    matrix = jax.random.normal(rng, (5, 5))  # non-symmetric

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(12), (5,))
    basis, hessenberg = arnoldi_hessenberg(matvec=matvec, init_vec=init_vec, num_matvecs=5)
    assert basis.shape == (5, 5)
    assert hessenberg.shape == (5, 5)
    assert jnp.allclose(basis.T @ basis, jnp.eye(5), atol=1e-3)
    # Hessenberg structure: zero below the first sub-diagonal.
    below_subdiag = jnp.tril(hessenberg, k=-2)
    assert jnp.allclose(below_subdiag, jnp.zeros((5, 5)), atol=1e-5)


def test_arnoldi_hessenberg_reconstructs_non_symmetric_operator() -> None:
    """Full-dimension Arnoldi recovers ``A = V H V^T`` exactly."""
    rng = jax.random.PRNGKey(20)
    matrix = jax.random.normal(rng, (4, 4))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(21), (4,))
    basis, hessenberg = arnoldi_hessenberg(matvec=matvec, init_vec=init_vec, num_matvecs=4)
    reconstructed = basis @ hessenberg @ basis.T
    assert jnp.allclose(reconstructed, matrix, atol=1e-3)


def test_arnoldi_hessenberg_is_jit_compatible() -> None:
    """The Arnoldi forward pass must compile under ``jax.jit``."""
    matrix = jnp.asarray([[2.0, 1.0, 0.5], [0.3, 2.0, 1.0], [0.1, 0.4, 2.0]])

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(lambda v: arnoldi_hessenberg(matvec=matvec, init_vec=v, num_matvecs=3))
    init_vec = jnp.asarray([1.0, 1.0, 1.0])
    basis, hessenberg = jitted(init_vec)
    assert basis.shape == (3, 3)
    assert jnp.all(jnp.isfinite(hessenberg))


def test_arnoldi_hessenberg_handles_lucky_breakdown_without_nan() -> None:
    """When the Krylov subspace is A-invariant, the algorithm must not produce NaN.

    Cite: Saad, *Iterative Methods for Sparse Linear Systems*, §6.5 — *lucky
    breakdown*. An exact A-invariant subspace yields ``beta = 0`` at some
    step ``k``; the canonical handling is to zero-pad the basis past ``k``
    and set ``hessenberg[k+1:, k+1:] = 0`` so callers can detect breakdown
    via the zero sub-diagonal entry. Implementation must remain
    ``jax.jit``-compatible (static loop bounds).
    """
    # The standard basis vector ``e_0`` is in an invariant subspace of an
    # upper-triangular matrix, so Arnoldi terminates after one step.
    matrix = jnp.asarray([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]])

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    basis, hessenberg = arnoldi_hessenberg(
        matvec=matvec, init_vec=jnp.asarray([1.0, 0.0, 0.0]), num_matvecs=3
    )
    assert jnp.all(jnp.isfinite(basis))
    assert jnp.all(jnp.isfinite(hessenberg))
    # Sub-diagonal entry [1, 0] signals lucky breakdown at step 0.
    assert jnp.allclose(hessenberg[1, 0], 0.0, atol=1e-6)


def test_lanczos_tridiag_handles_lucky_breakdown_without_nan() -> None:
    """Lanczos must zero-pad when the Krylov subspace is A-invariant.

    Cite: Saad, *Iterative Methods*, §6.5. An eigenvector of ``A`` triggers
    immediate lucky breakdown: ``r_0 = A v_0 - alpha_0 v_0 = 0``.
    """
    eigenvalue = 3.0
    matrix = jnp.diag(jnp.asarray([eigenvalue, 1.0, 2.0]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    # init_vec is exactly an eigenvector — Lanczos breaks down at step 0.
    basis, diag, off_diag = lanczos_tridiag(
        matvec=matvec, init_vec=jnp.asarray([1.0, 0.0, 0.0]), num_matvecs=3
    )
    assert jnp.all(jnp.isfinite(basis))
    assert jnp.all(jnp.isfinite(diag))
    assert jnp.all(jnp.isfinite(off_diag))
    # The first diagonal entry is the eigenvalue; off-diagonals are zero.
    assert jnp.allclose(diag[0], eigenvalue, atol=1e-6)
    assert jnp.allclose(off_diag, jnp.zeros_like(off_diag), atol=1e-6)


def test_golub_kahan_bidiag_factors_recover_singular_values() -> None:
    """Bidiagonalisation produces left/right bases whose bidiag matches ``A``.

    Cite: Golub & Kahan 1965. ``A = U B V^T`` where ``B`` is bidiagonal.
    The singular values of ``A`` equal the singular values of ``B``.
    """
    rng = jax.random.PRNGKey(31)
    matrix = jax.random.normal(rng, (4, 4))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    def matvec_t(vector: jax.Array) -> jax.Array:
        return matrix.T @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(32), (4,))
    left_basis, right_basis, bidiag = golub_kahan_bidiag(
        matvec=matvec,
        matvec_transpose=matvec_t,
        init_vec=init_vec,
        num_matvecs=4,
    )
    assert left_basis.shape == (4, 4)
    assert right_basis.shape == (4, 4)
    assert bidiag.shape == (4, 4)
    # Singular values of bidiag should match singular values of the matrix.
    matrix_singular_values = jnp.sort(jnp.linalg.svd(matrix, compute_uv=False))
    bidiag_singular_values = jnp.sort(jnp.linalg.svd(bidiag, compute_uv=False))
    assert jnp.allclose(matrix_singular_values, bidiag_singular_values, atol=1e-3)


def test_golub_kahan_bidiag_is_jit_compatible() -> None:
    """The Golub-Kahan bidiag pass compiles under ``jax.jit``."""
    matrix = jnp.eye(3) * 2.0 + jnp.diag(jnp.asarray([0.5, 0.3]), k=1)

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    def matvec_t(vector: jax.Array) -> jax.Array:
        return matrix.T @ vector

    jitted = jax.jit(
        lambda v: golub_kahan_bidiag(
            matvec=matvec, matvec_transpose=matvec_t, init_vec=v, num_matvecs=3
        )
    )
    left_basis, right_basis, bidiag = jitted(jnp.asarray([1.0, 0.0, 0.0]))
    assert left_basis.shape == (3, 3)
    assert right_basis.shape == (3, 3)
    assert bidiag.shape == (3, 3)


def test_golub_kahan_bidiag_handles_lucky_breakdown_without_nan() -> None:
    """Bidiagonalisation must zero-pad on a rank-deficient operator.

    Cite: Golub & Van Loan, *Matrix Computations*, §10.4. A rank-1 operator
    triggers ``alpha = 0`` after the first step; the algorithm should set
    the rest of the basis and bidiagonal to zero rather than producing NaN.
    """
    column = jnp.asarray([1.0, 2.0, 3.0])
    matrix = jnp.outer(column, column) / 14.0  # rank-1 symmetric PSD

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    def matvec_t(vector: jax.Array) -> jax.Array:
        return matrix.T @ vector

    left_basis, _right_basis, bidiag = golub_kahan_bidiag(
        matvec=matvec,
        matvec_transpose=matvec_t,
        init_vec=column,
        num_matvecs=3,
    )
    assert jnp.all(jnp.isfinite(left_basis))
    assert jnp.all(jnp.isfinite(bidiag))
    # Beyond rank 1, the bidiagonal entries are zero — the algorithm has
    # detected the invariant subspace.
    assert jnp.allclose(bidiag[1:, 1:], jnp.zeros_like(bidiag[1:, 1:]), atol=1e-6)


_KRYLOV_SCALES: tuple[float, ...] = (1e-30, 1e-12, 1e-6, 1.0, 1e12)


def _spd_test_matrix(dim: int, *, seed: int) -> np.ndarray:
    """Build a deterministic well-conditioned SPD matrix with eigenvalues in [1, 10]."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigvals = np.linspace(1.0, 10.0, dim)
    mat = (q * eigvals) @ q.T
    return 0.5 * (mat + mat.T)


def _nonsym_test_matrix(dim: int, *, seed: int) -> np.ndarray:
    """Build a deterministic well-conditioned non-symmetric matrix with singular values in [1, 5]."""
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    v, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    svals = np.linspace(1.0, 5.0, dim)
    return (u * svals) @ v.T


@pytest.mark.parametrize("scale", _KRYLOV_SCALES)
def test_lanczos_tridiag_is_scale_invariant_across_orders_of_magnitude(scale: float) -> None:
    """Lanczos factors scale linearly with operator magnitude from 1e-30 to 1e12."""
    dim, num_matvecs = 16, 6
    mat64 = _spd_test_matrix(dim, seed=101)
    init64 = np.random.default_rng(102).standard_normal(dim)
    mat32 = jnp.asarray(mat64, dtype=jnp.float32) * jnp.float32(scale)
    init32 = jnp.asarray(init64, dtype=jnp.float32)

    basis_s, diag_s, off_diag_s = lanczos_tridiag(
        matvec=lambda v: mat32 @ v, init_vec=init32, num_matvecs=num_matvecs
    )
    assert jnp.all(off_diag_s > 0.0)

    def _ref_fn(a: jax.Array, v: jax.Array) -> dict[str, jax.Array]:
        b, d, od = lanczos_tridiag(matvec=lambda x: a @ x, init_vec=v, num_matvecs=num_matvecs)
        return {"basis": b, "diag": d, "off_diag": od}

    with jax.enable_x64(True):
        a64 = jnp.asarray(mat64, dtype=jnp.float64)
        v64 = jnp.asarray(init64, dtype=jnp.float64)
        ref64 = _ref_fn(a64, v64)
    kappas = mixed_condition_number(_ref_fn, mat64, init64)

    scaled_back = {
        "basis": basis_s,
        "diag": diag_s / jnp.float32(scale),
        "off_diag": off_diag_s / jnp.float32(scale),
    }
    assert_forward_error(
        scaled_back,
        ref64,
        condition=kappas,
        what=f"lanczos_tridiag scale={scale:g}",
    )


@pytest.mark.parametrize("scale", _KRYLOV_SCALES)
def test_arnoldi_hessenberg_is_scale_invariant_across_orders_of_magnitude(scale: float) -> None:
    """Arnoldi basis and Hessenberg factors scale linearly from 1e-30 to 1e12."""
    dim, num_matvecs = 12, 6
    mat64 = _nonsym_test_matrix(dim, seed=201)
    init64 = np.random.default_rng(202).standard_normal(dim)
    mat32 = jnp.asarray(mat64, dtype=jnp.float32) * jnp.float32(scale)
    init32 = jnp.asarray(init64, dtype=jnp.float32)

    basis_s, hess_s = arnoldi_hessenberg(
        matvec=lambda v: mat32 @ v, init_vec=init32, num_matvecs=num_matvecs
    )
    subdiag = jnp.diag(hess_s, k=-1)
    assert jnp.all(subdiag > 0.0)

    def _ref_fn(a: jax.Array, v: jax.Array) -> dict[str, jax.Array]:
        b, h = arnoldi_hessenberg(matvec=lambda x: a @ x, init_vec=v, num_matvecs=num_matvecs)
        return {"basis": b, "hessenberg": h}

    with jax.enable_x64(True):
        a64 = jnp.asarray(mat64, dtype=jnp.float64)
        v64 = jnp.asarray(init64, dtype=jnp.float64)
        ref64 = _ref_fn(a64, v64)
    kappas = mixed_condition_number(_ref_fn, mat64, init64)

    assert_forward_error(
        {"basis": basis_s, "hessenberg": hess_s / jnp.float32(scale)},
        ref64,
        condition=kappas,
        what=f"arnoldi_hessenberg scale={scale:g}",
    )


@pytest.mark.parametrize("scale", _KRYLOV_SCALES)
def test_golub_kahan_bidiag_is_scale_invariant_across_orders_of_magnitude(scale: float) -> None:
    """Golub-Kahan bases and bidiagonal factors scale linearly from 1e-30 to 1e12."""
    dim, num_matvecs = 12, 6
    mat64 = _nonsym_test_matrix(dim, seed=301)
    init64 = np.random.default_rng(302).standard_normal(dim)
    mat32 = jnp.asarray(mat64, dtype=jnp.float32) * jnp.float32(scale)
    init32 = jnp.asarray(init64, dtype=jnp.float32)

    left_s, right_s, bidiag_s = golub_kahan_bidiag(
        matvec=lambda v: mat32 @ v,
        matvec_transpose=lambda v: mat32.T @ v,
        init_vec=init32,
        num_matvecs=num_matvecs,
    )
    assert jnp.all(jnp.diag(bidiag_s) > 0.0)
    assert jnp.all(jnp.diag(bidiag_s, k=1) > 0.0)

    def _ref_fn(a: jax.Array, v: jax.Array) -> dict[str, jax.Array]:
        left, right, bidiag = golub_kahan_bidiag(
            matvec=lambda x: a @ x,
            matvec_transpose=lambda x: a.T @ x,
            init_vec=v,
            num_matvecs=num_matvecs,
        )
        return {"left": left, "right": right, "bidiag": bidiag}

    with jax.enable_x64(True):
        a64 = jnp.asarray(mat64, dtype=jnp.float64)
        v64 = jnp.asarray(init64, dtype=jnp.float64)
        ref64 = _ref_fn(a64, v64)
    kappas = mixed_condition_number(_ref_fn, mat64, init64)

    assert_forward_error(
        {"left": left_s, "right": right_s, "bidiag": bidiag_s / jnp.float32(scale)},
        ref64,
        condition=kappas,
        what=f"golub_kahan_bidiag scale={scale:g}",
    )


@pytest.mark.parametrize("scale", _KRYLOV_SCALES)
def test_slq_logdet_preserves_scale_shift_identity_across_orders_of_magnitude(scale: float) -> None:
    """``slq_logdet(scale * A)`` shifts by ``dim * log(scale)`` from 1e-30 to 1e12."""
    dim, num_samples, num_matvecs = 16, 8, 8
    mat64 = _spd_test_matrix(dim, seed=401)
    key = jax.random.key(402)
    mat32 = jnp.asarray(mat64, dtype=jnp.float32) * jnp.float32(scale)

    est_s = slq_logdet(
        matvec=lambda v: mat32 @ v,
        dim=dim,
        num_samples=num_samples,
        num_matvecs=num_matvecs,
        key=key,
    )

    bernoulli = jax.random.bernoulli(key, shape=(num_samples, dim))

    def _slq_f64(a: jax.Array) -> jax.Array:
        probes = 2.0 * bernoulli.astype(jnp.float64) - 1.0

        def _one_probe(probe: jax.Array) -> jax.Array:
            length = jnp.linalg.norm(probe)
            _, diag, off_diag = lanczos_tridiag(
                matvec=lambda v: a @ v, init_vec=probe, num_matvecs=num_matvecs
            )
            tridiag = jnp.diag(diag) + jnp.diag(off_diag, k=1) + jnp.diag(off_diag, k=-1)
            log_t = dense_funm_sym_eigh(matrix=tridiag, matfun=jnp.log)
            return length**2 * log_t[0, 0]

        return jnp.mean(jax.vmap(_one_probe)(probes))

    with jax.enable_x64(True):
        a64_s = jnp.asarray(mat64, dtype=jnp.float64) * jnp.float64(scale)
        ref64_s = _slq_f64(a64_s)
    kappa = mixed_condition_number(_slq_f64, mat64 * scale)

    assert_forward_error(
        est_s,
        ref64_s,
        condition=kappa,
        what=f"slq_logdet scale={scale:g}",
    )


@pytest.mark.parametrize("scale", _KRYLOV_SCALES)
def test_exact_invariant_subspace_is_detected_at_every_scale(scale: float) -> None:
    """Lucky breakdown zeros trailing off-diagonals and basis columns at every scale."""
    s32 = jnp.float32(scale)

    # 1. Lanczos on a rotated 2-D invariant subspace (non-trivial rounding residual).
    q, _ = np.linalg.qr(np.random.default_rng(501).standard_normal((5, 5)))
    eigvals = np.array([2.0, 5.0, 1.0, 3.0, 4.0])
    sym = jnp.asarray((q * eigvals) @ q.T, dtype=jnp.float32) * s32
    init_2d = jnp.asarray(q[:, 0] + 0.5 * q[:, 1], dtype=jnp.float32)
    basis_l, diag_l, off_l = lanczos_tridiag(
        matvec=lambda v: sym @ v, init_vec=init_2d, num_matvecs=5
    )
    assert jnp.all(jnp.isfinite(basis_l))
    assert jnp.all(jnp.isfinite(diag_l))
    assert off_l[0] > 0.0
    assert jnp.array_equal(off_l[1:], jnp.zeros_like(off_l[1:]))
    assert jnp.array_equal(basis_l[:, 2:], jnp.zeros_like(basis_l[:, 2:]))

    # 2. Arnoldi on an upper-triangular invariant subspace.
    upper = (
        jnp.asarray([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 2.0]], dtype=jnp.float32) * s32
    )
    basis_a, hess_a = arnoldi_hessenberg(
        matvec=lambda v: upper @ v,
        init_vec=jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32),
        num_matvecs=3,
    )
    assert jnp.all(jnp.isfinite(basis_a))
    assert jnp.all(jnp.isfinite(hess_a))
    assert hess_a[1, 0] == 0.0
    assert jnp.array_equal(basis_a[:, 1:], jnp.zeros_like(basis_a[:, 1:]))

    # 3. Golub-Kahan on a rank-1 operator.
    col = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float32)
    rank1 = (jnp.outer(col, col) / jnp.float32(14.0)) * s32
    left_g, right_g, bidiag_g = golub_kahan_bidiag(
        matvec=lambda v: rank1 @ v,
        matvec_transpose=lambda v: rank1.T @ v,
        init_vec=col,
        num_matvecs=3,
    )
    assert jnp.all(jnp.isfinite(left_g))
    assert jnp.all(jnp.isfinite(right_g))
    assert bidiag_g[0, 0] > 0.0
    assert bidiag_g[0, 1] == 0.0
    assert jnp.array_equal(bidiag_g[1:, 1:], jnp.zeros_like(bidiag_g[1:, 1:]))


def test_small_norm_starting_vector_matches_unscaled_basis() -> None:
    """A starting vector of norm 1e-10 produces the same Krylov basis as the unit vector."""
    dim, num_matvecs = 8, 4
    sym = jnp.asarray(_spd_test_matrix(dim, seed=601), dtype=jnp.float32)
    nonsym = jnp.asarray(_nonsym_test_matrix(dim, seed=602), dtype=jnp.float32)
    raw = jnp.asarray(np.random.default_rng(603).standard_normal(dim), dtype=jnp.float32)
    unit = raw / jnp.linalg.norm(raw)
    tiny = jnp.float32(1e-10) * unit

    basis_l1, diag_l1, off_l1 = lanczos_tridiag(
        matvec=lambda v: sym @ v, init_vec=unit, num_matvecs=num_matvecs
    )
    basis_lt, diag_lt, off_lt = lanczos_tridiag(
        matvec=lambda v: sym @ v, init_vec=tiny, num_matvecs=num_matvecs
    )
    assert_forward_error(
        {"basis": basis_lt, "diag": diag_lt, "off_diag": off_lt},
        {"basis": basis_l1, "diag": diag_l1, "off_diag": off_l1},
        condition=10.0,
        what="lanczos_tridiag tiny init_vec",
    )

    basis_a1, hess_a1 = arnoldi_hessenberg(
        matvec=lambda v: nonsym @ v, init_vec=unit, num_matvecs=num_matvecs
    )
    basis_at, hess_at = arnoldi_hessenberg(
        matvec=lambda v: nonsym @ v, init_vec=tiny, num_matvecs=num_matvecs
    )
    assert_forward_error(
        {"basis": basis_at, "hessenberg": hess_at},
        {"basis": basis_a1, "hessenberg": hess_a1},
        condition=10.0,
        what="arnoldi_hessenberg tiny init_vec",
    )

    left_g1, right_g1, bidiag_g1 = golub_kahan_bidiag(
        matvec=lambda v: nonsym @ v,
        matvec_transpose=lambda v: nonsym.T @ v,
        init_vec=unit,
        num_matvecs=num_matvecs,
    )
    left_gt, right_gt, bidiag_gt = golub_kahan_bidiag(
        matvec=lambda v: nonsym @ v,
        matvec_transpose=lambda v: nonsym.T @ v,
        init_vec=tiny,
        num_matvecs=num_matvecs,
    )
    assert_forward_error(
        {"left": left_gt, "right": right_gt, "bidiag": bidiag_gt},
        {"left": left_g1, "right": right_g1, "bidiag": bidiag_g1},
        condition=10.0,
        what="golub_kahan_bidiag tiny init_vec",
    )


def test_scaled_krylov_factorisations_support_jit_vmap_and_grad() -> None:
    """All three factorisations compose with jit, vmap over scales, and grad at small scales."""
    dim, num_matvecs = 8, 4
    sym64 = _spd_test_matrix(dim, seed=701)
    nonsym64 = _nonsym_test_matrix(dim, seed=702)
    init64 = np.random.default_rng(703).standard_normal(dim)
    sym32 = jnp.asarray(sym64, dtype=jnp.float32)
    nonsym32 = jnp.asarray(nonsym64, dtype=jnp.float32)
    init32 = jnp.asarray(init64, dtype=jnp.float32)
    scales = jnp.asarray([1e-12, 1e-6, 1.0, 1e6], dtype=jnp.float32)

    # jit + vmap over scales matches eager calls.
    vmapped_lanczos = jax.jit(
        jax.vmap(
            lambda s: lanczos_tridiag(
                matvec=lambda v: (s * sym32) @ v, init_vec=init32, num_matvecs=num_matvecs
            )
        )
    )
    v_basis, v_diag, v_off = vmapped_lanczos(scales)
    for i, s in enumerate(scales):
        eb, ed, eo = lanczos_tridiag(
            matvec=lambda v, sc=s: (sc * sym32) @ v, init_vec=init32, num_matvecs=num_matvecs
        )
        assert_forward_error(
            {"basis": v_basis[i], "diag": v_diag[i], "off_diag": v_off[i]},
            {"basis": eb, "diag": ed, "off_diag": eo},
            condition=10.0,
            what=f"vmapped lanczos scale={float(s):g}",
        )

    vmapped_arnoldi = jax.jit(
        jax.vmap(
            lambda s: arnoldi_hessenberg(
                matvec=lambda v: (s * nonsym32) @ v, init_vec=init32, num_matvecs=num_matvecs
            )
        )
    )
    _, v_hess = vmapped_arnoldi(scales)
    assert jnp.all(jnp.isfinite(v_hess))
    assert jnp.all(jnp.diagonal(v_hess, offset=-1, axis1=-2, axis2=-1) > 0.0)

    vmapped_gk = jax.jit(
        jax.vmap(
            lambda s: golub_kahan_bidiag(
                matvec=lambda v: (s * nonsym32) @ v,
                matvec_transpose=lambda v: (s * nonsym32).T @ v,
                init_vec=init32,
                num_matvecs=num_matvecs,
            )
        )
    )
    _, _, v_bidiag = vmapped_gk(scales)
    assert jnp.all(jnp.isfinite(v_bidiag))
    assert jnp.all(jnp.diagonal(v_bidiag, offset=0, axis1=-2, axis2=-1) > 0.0)

    # Reverse-mode gradients at small scale 1e-6 match float64 reference gradients.
    small_scale = 1e-6

    def _lanczos_loss(a: jax.Array) -> jax.Array:
        _, diag, off_diag = lanczos_tridiag(
            matvec=lambda v: a @ v, init_vec=init32.astype(a.dtype), num_matvecs=num_matvecs
        )
        return jnp.sum(diag) + jnp.sum(off_diag)

    def _arnoldi_loss(a: jax.Array) -> jax.Array:
        _, hess = arnoldi_hessenberg(
            matvec=lambda v: a @ v, init_vec=init32.astype(a.dtype), num_matvecs=num_matvecs
        )
        return jnp.sum(hess)

    def _gk_loss(a: jax.Array) -> jax.Array:
        _, _, bidiag = golub_kahan_bidiag(
            matvec=lambda v: a @ v,
            matvec_transpose=lambda v: a.T @ v,
            init_vec=init32.astype(a.dtype),
            num_matvecs=num_matvecs,
        )
        return jnp.sum(bidiag)

    for name, loss_fn, mat_base in (
        ("lanczos", _lanczos_loss, sym64),
        ("arnoldi", _arnoldi_loss, nonsym64),
        ("golub_kahan", _gk_loss, nonsym64),
    ):
        a32 = jnp.asarray(mat_base, dtype=jnp.float32) * jnp.float32(small_scale)
        g32 = jax.jit(jax.grad(loss_fn))(a32)
        with jax.enable_x64(True):
            a64 = jnp.asarray(mat_base, dtype=jnp.float64) * jnp.float64(small_scale)
            g64 = jax.grad(loss_fn)(a64)
        kappa_g = mixed_condition_number(jax.grad(loss_fn), mat_base * small_scale)
        assert_forward_error(g32, g64, condition=kappa_g, what=f"{name} grad at scale=1e-6")


@pytest.mark.parametrize(("dim", "rank"), [(32, 2), (32, 3), (256, 2), (256, 3)])
@pytest.mark.parametrize("scale", [1e-30, 1e-12, 1.0, 1e12])
def test_low_rank_operator_breakdown_uses_running_max_image_norm(
    dim: int, rank: int, scale: float
) -> None:
    """Low-rank operators break down at exact Krylov dimension across scales and seeds."""
    depth = 8
    s32 = jnp.float32(scale)
    seeds = range(16) if scale == 1.0 else (0, 7)
    for seed in seeds:
        rng = np.random.default_rng(1000 * dim + 100 * rank + seed)
        q_fac, _ = np.linalg.qr(rng.standard_normal((dim, rank)))
        eigs = np.linspace(1.0, float(rank), rank)
        q32 = jnp.asarray(q_fac, dtype=jnp.float32)
        e32 = jnp.asarray(eigs, dtype=jnp.float32) * s32
        # Build a generic starting vector with non-degenerate projection onto every nonzero
        # eigenspace and the null space so exact Krylov dimension is always rank + 1.
        null_part = rng.standard_normal(dim)
        null_part = null_part - q_fac @ (q_fac.T @ null_part)
        null_part = null_part / np.linalg.norm(null_part)
        eig_coeffs = rng.choice([-1.0, 1.0], size=rank) * rng.uniform(0.3, 1.0, size=rank)
        init_vec = jnp.asarray(null_part + q_fac @ eig_coeffs, dtype=jnp.float32)

        def _op(v: jax.Array, q: jax.Array = q32, e: jax.Array = e32) -> jax.Array:
            return q @ (e * (q.T @ v))

        _, hess = arnoldi_hessenberg(matvec=_op, init_vec=init_vec, num_matvecs=depth)
        subdiag = jnp.diagonal(hess, offset=-1)
        assert bool(jnp.all(subdiag[:rank] > 0.0)), (dim, rank, scale, seed, subdiag)
        assert bool(jnp.all(subdiag[rank:] == 0.0)), (dim, rank, scale, seed, subdiag)

        _, _, off_diag = lanczos_tridiag(matvec=_op, init_vec=init_vec, num_matvecs=depth)
        assert bool(jnp.all(off_diag[:rank] > 0.0)), (dim, rank, scale, seed, off_diag)
        assert bool(jnp.all(off_diag[rank:] == 0.0)), (dim, rank, scale, seed, off_diag)

        _, _, bidiag = golub_kahan_bidiag(
            matvec=_op,
            matvec_transpose=_op,
            init_vec=init_vec,
            num_matvecs=depth,
        )
        gk_diag = jnp.diagonal(bidiag, offset=0)
        gk_super = jnp.diagonal(bidiag, offset=1)
        assert bool(jnp.all(gk_diag[:rank] > 0.0)), (dim, rank, scale, seed, gk_diag)
        assert bool(jnp.all(gk_diag[rank:] == 0.0)), (dim, rank, scale, seed, gk_diag)
        assert bool(jnp.all(gk_super[rank:] == 0.0)), (dim, rank, scale, seed, gk_super)


def test_krylov_factorisations_promote_to_operator_float64_dtype_and_keep_float32() -> None:
    """All three factorisations resolve working dtype from init_vec and operator image."""
    with jax.enable_x64(True):
        mat64 = jnp.diag(jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64))
        nonsym64 = jnp.asarray(
            [
                [2.0, 0.5, 0.1, 0.0],
                [0.2, 3.0, 0.4, 0.1],
                [0.0, 0.3, 4.0, 0.2],
                [0.1, 0.0, 0.3, 5.0],
            ],
            dtype=jnp.float64,
        )
        v32 = jnp.asarray([1.0, 0.5, -0.5, 0.25], dtype=jnp.float32)

        l_basis, l_diag, l_off = lanczos_tridiag(
            matvec=lambda x: mat64 @ x, init_vec=v32, num_matvecs=4
        )
        assert l_basis.dtype == jnp.float64
        assert l_diag.dtype == jnp.float64
        assert l_off.dtype == jnp.float64

        a_basis, a_hess = arnoldi_hessenberg(
            matvec=lambda x: nonsym64 @ x, init_vec=v32, num_matvecs=4
        )
        assert a_basis.dtype == jnp.float64
        assert a_hess.dtype == jnp.float64

        gk_left, gk_right, gk_bidiag = golub_kahan_bidiag(
            matvec=lambda x: nonsym64 @ x,
            matvec_transpose=lambda x: nonsym64.T @ x,
            init_vec=v32,
            num_matvecs=4,
        )
        assert gk_left.dtype == jnp.float64
        assert gk_right.dtype == jnp.float64
        assert gk_bidiag.dtype == jnp.float64

        # Float32 operators still return float32 factors.
        mat32 = mat64.astype(jnp.float32)
        nonsym32 = nonsym64.astype(jnp.float32)
        l32_basis, l32_diag, l32_off = lanczos_tridiag(
            matvec=lambda x: mat32 @ x, init_vec=v32, num_matvecs=4
        )
        assert (l32_basis.dtype, l32_diag.dtype, l32_off.dtype) == (
            jnp.float32,
            jnp.float32,
            jnp.float32,
        )
        a32_basis, a32_hess = arnoldi_hessenberg(
            matvec=lambda x: nonsym32 @ x, init_vec=v32, num_matvecs=4
        )
        assert (a32_basis.dtype, a32_hess.dtype) == (jnp.float32, jnp.float32)
        gk32_l, gk32_r, gk32_b = golub_kahan_bidiag(
            matvec=lambda x: nonsym32 @ x,
            matvec_transpose=lambda x: nonsym32.T @ x,
            init_vec=v32,
            num_matvecs=4,
        )
        assert (gk32_l.dtype, gk32_r.dtype, gk32_b.dtype) == (
            jnp.float32,
            jnp.float32,
            jnp.float32,
        )


def test_lanczos_reortho_and_golub_kahan_bases_stay_orthonormal_at_depth_30() -> None:
    """Full ICGS2 reorthogonalisation keeps Lanczos and both Golub-Kahan bases orthonormal."""
    dim = 300
    depth = 30
    u32 = float(np.finfo(np.float32).eps)
    rng = np.random.default_rng(1782)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigs = np.array([0.8**i for i in range(dim)], dtype=np.float64)
    mat32 = jnp.asarray(0.5 * ((q * eigs) @ q.T + ((q * eigs) @ q.T).T), dtype=jnp.float32)
    init32 = jnp.asarray(rng.standard_normal(dim), dtype=jnp.float32)

    def _mv(v: jax.Array) -> jax.Array:
        return mat32 @ v

    l_basis, _, _ = lanczos_tridiag(matvec=_mv, init_vec=init32, num_matvecs=depth, reortho=True)
    gk_left, gk_right, _ = golub_kahan_bidiag(
        matvec=_mv, matvec_transpose=_mv, init_vec=init32, num_matvecs=depth
    )
    for label, basis in (
        ("lanczos(reortho=True)", l_basis),
        ("golub_kahan left", gk_left),
        ("golub_kahan right", gk_right),
    ):
        gram_err = float(jnp.max(jnp.abs(basis.T @ basis - jnp.eye(depth, dtype=jnp.float32))))
        assert gram_err <= 30.0 * u32, f"{label}: ||Q^T Q - I||_inf = {gram_err:.3e}"
