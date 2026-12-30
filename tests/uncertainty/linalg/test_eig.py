"""Tests for matrix-free partial eigendecomposition / SVD.

The ``eig`` module wraps the Krylov decompositions in :mod:`opifex.uncertainty.linalg.krylov`
to produce partial eigen / singular value decompositions of matrix-free
operators.

References: Lanczos 1950, Arnoldi 1951, Golub & Kahan 1965 (see
:mod:`opifex.uncertainty.linalg.krylov`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from opifex.uncertainty.linalg import eig_partial, eigh_partial, lanczos_tridiag, svd_partial


def test_eigh_partial_recovers_full_spectrum_when_num_matvecs_equals_dim() -> None:
    """Full-dimension Lanczos + small ``eigh`` recovers the matrix's spectrum.

    Cite: Lanczos 1950 + Golub & Van Loan §10.1.4. When ``num_matvecs == dim``
    and Lanczos does not break down early, the projected tridiagonal matrix
    is similar to ``A`` and shares its eigenvalues.
    """
    rng = jax.random.PRNGKey(0)
    raw = jax.random.normal(rng, (6, 6))
    matrix = raw @ raw.T + 0.1 * jnp.eye(6)  # SPD

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(1), (6,))
    eigenvalues, eigenvectors = eigh_partial(matvec=matvec, init_vec=init_vec, num_matvecs=6)
    reference = jnp.sort(jnp.linalg.eigvalsh(matrix))
    assert jnp.allclose(jnp.sort(eigenvalues), reference, atol=1e-3)
    # Eigenvectors stored column-wise; check approximate orthogonality.
    assert jnp.allclose(eigenvectors.T @ eigenvectors, jnp.eye(6), atol=1e-3)


def test_eigh_partial_eigenpairs_satisfy_av_equals_lambda_v() -> None:
    """Each returned eigenpair satisfies the defining equation ``A v = λ v``."""
    rng = jax.random.PRNGKey(2)
    raw = jax.random.normal(rng, (5, 5))
    matrix = 0.5 * (raw + raw.T) + 1.0 * jnp.eye(5)

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(3), (5,))
    eigenvalues, eigenvectors = eigh_partial(matvec=matvec, init_vec=init_vec, num_matvecs=5)
    for k in range(5):
        lhs = matrix @ eigenvectors[:, k]
        rhs = eigenvalues[k] * eigenvectors[:, k]
        assert jnp.allclose(lhs, rhs, atol=1e-2)


def test_eigh_partial_is_jit_compatible() -> None:
    """The combined Lanczos + dense ``eigh`` chain compiles under ``jax.jit``."""
    matrix = jnp.diag(jnp.asarray([1.0, 2.0, 3.0, 4.0]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(lambda v: eigh_partial(matvec=matvec, init_vec=v, num_matvecs=4))
    eigenvalues, eigenvectors = jitted(jnp.asarray([1.0, 1.0, 1.0, 1.0]))
    assert eigenvalues.shape == (4,)
    assert eigenvectors.shape == (4, 4)


def test_svd_partial_recovers_singular_values_when_num_matvecs_equals_dim() -> None:
    """Full-dimension Golub-Kahan + small SVD recovers the singular spectrum.

    Cite: Golub & Kahan 1965. The bidiagonal matrix from Golub-Kahan has
    the same singular values as ``A``.
    """
    rng = jax.random.PRNGKey(11)
    matrix = jax.random.normal(rng, (4, 4))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    def matvec_t(vector: jax.Array) -> jax.Array:
        return matrix.T @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(12), (4,))
    left_singvecs, singvals, right_singvecs = svd_partial(
        matvec=matvec,
        matvec_transpose=matvec_t,
        init_vec=init_vec,
        num_matvecs=4,
    )
    reference = jnp.sort(jnp.linalg.svd(matrix, compute_uv=False))
    assert jnp.allclose(jnp.sort(singvals), reference, atol=1e-3)
    assert left_singvecs.shape == (4, 4)
    assert right_singvecs.shape == (4, 4)


def test_svd_partial_is_jit_compatible() -> None:
    """SVD partial decomposition passes ``jax.jit``."""
    matrix = jnp.diag(jnp.asarray([3.0, 2.0, 1.0]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    def matvec_t(vector: jax.Array) -> jax.Array:
        return matrix.T @ vector

    jitted = jax.jit(
        lambda v: svd_partial(
            matvec=matvec,
            matvec_transpose=matvec_t,
            init_vec=v,
            num_matvecs=3,
        )
    )
    left, sv, right = jitted(jnp.asarray([1.0, 1.0, 1.0]))
    assert left.shape == (3, 3)
    assert sv.shape == (3,)
    assert right.shape == (3, 3)


def test_eig_partial_recovers_full_spectrum_for_non_symmetric_matrix() -> None:
    """Full-dimension Arnoldi + small dense ``eig`` recovers the spectrum.

    Cite: Arnoldi 1951. For non-symmetric matrices the eigenvalues may be
    complex; the projected Hessenberg matrix is similar to ``A`` and
    shares its eigenvalues.
    """
    rng = jax.random.PRNGKey(21)
    matrix = jax.random.normal(rng, (4, 4))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(22), (4,))
    eigenvalues, _eigenvectors = eig_partial(matvec=matvec, init_vec=init_vec, num_matvecs=4)
    reference = jnp.sort(jnp.abs(jnp.linalg.eigvals(matrix)))
    assert jnp.allclose(jnp.sort(jnp.abs(eigenvalues)), reference, atol=1e-3)


def test_eig_partial_is_jit_compatible() -> None:
    """The Arnoldi + dense ``eig`` chain compiles under ``jax.jit``."""
    matrix = jnp.asarray([[2.0, 1.0, 0.5], [0.3, 2.0, 1.0], [0.1, 0.4, 2.0]])

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(lambda v: eig_partial(matvec=matvec, init_vec=v, num_matvecs=3))
    eigenvalues, eigenvectors = jitted(jnp.asarray([1.0, 1.0, 1.0]))
    assert eigenvalues.shape == (3,)
    assert eigenvectors.shape == (3, 3)


def test_eigh_partial_complex_hermitian_recovers_real_eigenvalues() -> None:
    """``eigh_partial`` returns accurate real eigenvalues for a complex Hermitian operator."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(1742)
        raw = rng.standard_normal((7, 7)) + 1j * rng.standard_normal((7, 7))
        q, _ = np.linalg.qr(raw)
        eigvals = jnp.linspace(0.5, 2.5, 7, dtype=jnp.float64)
        herm_np = (q * np.asarray(eigvals)) @ q.conj().T
        herm_np = 0.5 * (herm_np + herm_np.conj().T)
        a_re = jnp.asarray(herm_np.real, dtype=jnp.float64)
        a_im = jnp.asarray(herm_np.imag, dtype=jnp.float64)
        herm = a_re + 1j * a_im

        def _eigvalsh_parts(re_a: jax.Array, im_a: jax.Array) -> jax.Array:
            mat = re_a + 1j * im_a
            return jnp.linalg.eigvalsh(0.5 * (mat + mat.conj().T))

        cond = float(mixed_condition_number(_eigvalsh_parts, a_re, a_im))
        b_real = jnp.asarray(rng.standard_normal(7), dtype=jnp.float64)
        b_complex = jnp.asarray(
            rng.standard_normal(7) + 1j * rng.standard_normal(7), dtype=jnp.complex128
        )

        for label, init_vec in (("real init_vec", b_real), ("complex init_vec", b_complex)):
            got_vals, got_vecs = eigh_partial(
                matvec=lambda x: herm @ x, init_vec=init_vec, num_matvecs=7
            )
            assert got_vals.dtype == jnp.float64
            assert got_vecs.dtype == jnp.complex128
            assert_forward_error(
                jnp.sort(got_vals),
                eigvals,
                condition=max(cond, 1.0),
                what=f"eigh_partial complex128 Hermitian ({label})",
            )


@pytest.mark.parametrize(
    ("name", "eigs_np"),
    [
        ("geometric_0.5", np.array([0.5**i for i in range(300)], dtype=np.float64)),
        ("geometric_0.8", np.array([0.8**i for i in range(300)], dtype=np.float64)),
        ("rank3_zero_tail", np.array([1.0, 0.1, 0.01] + [0.0] * 297, dtype=np.float64)),
    ],
    ids=["0.5^i", "0.8^i", "1_0.1_0.01_0"],
)
def test_eigh_partial_and_svd_partial_recover_top_values_on_fast_decaying_spectra(
    name: str, eigs_np: np.ndarray
) -> None:
    """Reorthogonalised Lanczos and Golub-Kahan avoid ghost copies of converged leading values."""
    dim = eigs_np.shape[0]
    depth = 30
    u32 = float(np.finfo(np.float32).eps)
    for seed in (0, 1, 2):
        rng = np.random.default_rng(1780 + seed)
        q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        mat64 = 0.5 * ((q * eigs_np) @ q.T + ((q * eigs_np) @ q.T).T)
        mat32 = jnp.asarray(mat64, dtype=jnp.float32)
        init32 = jnp.asarray(rng.standard_normal(dim), dtype=jnp.float32)

        def _mv(v: jax.Array, m: jax.Array = mat32) -> jax.Array:
            return m @ v

        eigvals, _ = eigh_partial(matvec=_mv, init_vec=init32, num_matvecs=depth)
        _, singvals, _ = svd_partial(
            matvec=_mv, matvec_transpose=_mv, init_vec=init32, num_matvecs=depth
        )
        top4_eig = jnp.sort(eigvals)[::-1][:4]
        top4_sv = jnp.sort(singvals)[::-1][:4]
        expected = eigs_np[:4]
        nonzero_count = int(np.sum(expected > 0.0))
        # By Weyl's inequality, every eigenvalue/singular value has condition number
        # ||A||_2 / lambda_k wrt matrix perturbations of norm ||A||_2.
        for label, got in (("eigh_partial", top4_eig), ("svd_partial", top4_sv)):
            for idx in range(nonzero_count):
                cond = float(expected[0] / expected[idx])
                assert_forward_error(
                    got[idx],
                    np.float64(expected[idx]),
                    condition=max(cond, 1.0),
                    what=f"{label} {name} seed={seed} idx={idx}",
                )
            for idx in range(nonzero_count, 4):
                assert abs(float(got[idx])) <= 30.0 * u32 * float(expected[0]), (
                    f"{label} {name} seed={seed} idx={idx}: got {float(got[idx])}"
                )


def test_eigh_partial_and_svd_partial_jit_vmap_and_grad_of_separated_value() -> None:
    """``jit``, ``vmap``, and ``grad`` of a separated leading singular/eigenvalue match dense."""
    rng = np.random.default_rng(1781)
    dim = 16
    depth = 12
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigs = np.array([4.0, 2.0, 1.0, 0.5, *np.linspace(0.2, 0.05, dim - 4)], dtype=np.float64)
    mat64 = 0.5 * ((q * eigs) @ q.T + ((q * eigs) @ q.T).T)
    mat32 = jnp.asarray(mat64, dtype=jnp.float32)
    init32 = jnp.asarray(rng.standard_normal(dim), dtype=jnp.float32)
    init_batch = jnp.stack([init32, jnp.asarray(rng.standard_normal(dim), dtype=jnp.float32)])

    def _svd_top(m: jax.Array, v: jax.Array) -> jax.Array:
        _, sv, _ = svd_partial(
            matvec=lambda x: m @ x,
            matvec_transpose=lambda x: m.T @ x,
            init_vec=v,
            num_matvecs=depth,
        )
        return jnp.max(sv)

    def _eigh_top(m: jax.Array, v: jax.Array) -> jax.Array:
        ev, _ = eigh_partial(matvec=lambda x: m @ x, init_vec=v, num_matvecs=depth)
        return jnp.max(ev)

    # jit and vmap over starting vectors
    sv_batch = jax.jit(jax.vmap(lambda v: _svd_top(mat32, v)))(init_batch)
    ev_batch = jax.jit(jax.vmap(lambda v: _eigh_top(mat32, v)))(init_batch)
    assert sv_batch.shape == (2,)
    assert ev_batch.shape == (2,)
    for batch_vals, label in ((sv_batch, "svd_partial"), (ev_batch, "eigh_partial")):
        assert_forward_error(
            batch_vals,
            np.full((2,), 4.0, dtype=np.float64),
            condition=1.0,
            what=f"vmap({label}) leading value",
        )

    # grad of separated leading singular value matches dense float64 grad (u_1 v_1^T).
    def _dense_top_sv(m: jax.Array) -> jax.Array:
        return jnp.max(jnp.linalg.svd(m, compute_uv=False))

    def _dense_top_eig(m: jax.Array) -> jax.Array:
        return jnp.max(jnp.linalg.eigvalsh(0.5 * (m + m.T)))

    with jax.enable_x64(True):
        m64 = jnp.asarray(mat32, dtype=jnp.float64)
        ref_sv_grad = jax.grad(_dense_top_sv)(m64)
        cond_sv_grad = float(mixed_condition_number(jax.grad(_dense_top_sv), m64))
        ref_ev_grad = jax.grad(_dense_top_eig)(m64)
        cond_ev_grad = float(mixed_condition_number(jax.grad(_dense_top_eig), m64))

    got_sv_grad = jax.jit(jax.grad(lambda m: _svd_top(m, init32)))(mat32)
    got_ev_grad = jax.jit(jax.grad(lambda m: _eigh_top(m, init32)))(mat32)
    assert_forward_error(
        got_sv_grad,
        ref_sv_grad,
        condition=max(cond_sv_grad, 1.0),
        what="grad(svd_partial) separated leading singular value",
    )
    assert_forward_error(
        0.5 * (got_ev_grad + got_ev_grad.T),
        ref_ev_grad,
        condition=max(cond_ev_grad, 1.0),
        what="grad(eigh_partial) separated leading eigenvalue",
    )


def test_eigh_partial_and_lanczos_reortho_complex64_hermitian_40x40() -> None:
    """Conjugated two-pass ICGS keeps complex64 Hermitian basis orthonormal and eigenvalues exact."""
    dim = 40
    depth = 40
    u32 = float(np.finfo(np.float32).eps)
    rng = np.random.default_rng(1785)
    raw = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(raw)
    eigs = np.linspace(0.5, 4.0, dim, dtype=np.float64)
    herm64 = (q * eigs) @ q.conj().T
    herm64 = 0.5 * (herm64 + herm64.conj().T)
    herm32 = jnp.asarray(herm64, dtype=jnp.complex64)
    init32 = jnp.asarray(
        rng.standard_normal(dim) + 1j * rng.standard_normal(dim), dtype=jnp.complex64
    )

    def _mv(v: jax.Array) -> jax.Array:
        return herm32 @ v

    basis, _, _ = lanczos_tridiag(matvec=_mv, init_vec=init32, num_matvecs=depth, reortho=True)
    gram_err = float(jnp.max(jnp.abs(basis.conj().T @ basis - jnp.eye(depth, dtype=jnp.complex64))))
    assert gram_err <= 30.0 * u32, f"||Q^H Q - I||_inf = {gram_err:.3e}"

    got_vals, _ = eigh_partial(matvec=_mv, init_vec=init32, num_matvecs=depth)
    assert got_vals.dtype == jnp.float32
    assert_forward_error(
        jnp.sort(got_vals),
        eigs,
        condition=float(eigs[-1] / eigs[0]),
        what="eigh_partial complex64 40x40 Hermitian at full depth",
    )
