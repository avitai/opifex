"""Tests for stochastic Lanczos quadrature log-determinant estimator.

References
----------
* Ubaru, Chen, Saad 2017 — *Fast estimation of tr(f(A)) via stochastic
  Lanczos quadrature*.
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices*.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from opifex.core.quadrature import gauss_legendre_quadrature
from opifex.uncertainty.linalg import slq_logdet


def test_slq_logdet_matches_exact_logdet_on_diagonal_spd_matrix() -> None:
    """SLQ converges to ``sum(log(eigvals))`` within a variance bound.

    Cite: Ubaru+ 2017. The estimator is unbiased; with a diagonal matrix
    the Lanczos basis is exact after one step per probe and the variance
    over Rademacher probes vanishes for diagonal A.
    """
    eigenvalues = jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
    matrix = jnp.diag(eigenvalues)
    exact_logdet = jnp.sum(jnp.log(eigenvalues))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    estimate = slq_logdet(
        matvec=matvec,
        dim=5,
        num_samples=32,
        num_matvecs=5,
        key=jax.random.PRNGKey(0),
    )
    assert jnp.allclose(estimate, exact_logdet, atol=1e-1)


def test_slq_logdet_is_zero_on_identity_matrix() -> None:
    """``log det(I) = 0`` is the trivial baseline."""
    identity = jnp.eye(4)

    def matvec(vector: jax.Array) -> jax.Array:
        return identity @ vector

    estimate = slq_logdet(
        matvec=matvec,
        dim=4,
        num_samples=16,
        num_matvecs=4,
        key=jax.random.PRNGKey(1),
    )
    assert jnp.allclose(estimate, 0.0, atol=1e-4)


def test_slq_logdet_converges_to_dense_value_on_random_spd_matrix() -> None:
    """SLQ converges to ``slogdet`` over many probes on a random SPD matrix."""
    rng = jax.random.PRNGKey(2)
    raw = jax.random.normal(rng, (6, 6))
    matrix = raw @ raw.T + 1.0 * jnp.eye(6)
    sign, exact_logdet = jnp.linalg.slogdet(matrix)
    assert sign > 0  # sanity

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    estimate = slq_logdet(
        matvec=matvec,
        dim=6,
        num_samples=256,
        num_matvecs=6,
        key=jax.random.PRNGKey(3),
    )
    assert jnp.allclose(estimate, exact_logdet, atol=2.0)


def test_slq_logdet_is_jit_compatible() -> None:
    """SLQ compiles under ``jax.jit``."""
    matrix = jnp.diag(jnp.asarray([1.0, 2.0, 3.0]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(
        lambda k: slq_logdet(matvec=matvec, dim=3, num_samples=8, num_matvecs=3, key=k)
    )
    estimate = jitted(jax.random.PRNGKey(4))
    assert jnp.isfinite(estimate)


def test_slq_logdet_gradient_at_breakdown_matches_dense_reference() -> None:
    """``slq_logdet`` gradient at Krylov breakdown matches the dense probe-averaged reference."""
    dim = 6
    num_samples = 8
    num_matvecs = 6
    key = jax.random.key(0)
    bernoulli = jax.random.bernoulli(key, shape=(num_samples, dim))
    probes_f32 = 2.0 * bernoulli.astype(jnp.float32) - 1.0

    with jax.enable_x64(True):
        nodes_gl, weights_gl = gauss_legendre_quadrature(32, dtype=jnp.float64)
        s_nodes = 0.5 * (nodes_gl + 1.0)
        s_weights = 0.5 * weights_gl
        eye64 = jnp.eye(dim, dtype=jnp.float64)
        probes64 = jnp.asarray(np.asarray(probes_f32, dtype=np.float64), dtype=jnp.float64)
        probe_cov64 = (probes64.T @ probes64) / float(num_samples)

    def _dense_grad64(mat: jax.Array) -> jax.Array:
        # Higham, Functions of Matrices (2008), Theorem 11.10: the Fréchet derivative
        # adjoint of tr(cov @ log(mat)) is integral_0^1 (s(M - I) + I)^{-1} cov
        # (s(M - I) + I)^{-1} ds, smooth across repeated eigenvalues.
        sym = 0.5 * (mat + mat.T)

        def _integrand(s: jax.Array) -> jax.Array:
            shifted = s * (sym - eye64) + eye64
            left = jnp.linalg.solve(shifted, probe_cov64)
            return jnp.linalg.solve(shifted, left.T).T

        vals = jax.vmap(_integrand)(s_nodes)
        return jnp.tensordot(s_weights, vals, axes=(0, 0))

    cases = [
        ("scaled_identity_2I", 2.0 * jnp.eye(dim, dtype=jnp.float32)),
        (
            "two_distinct_eigenvalues",
            jnp.diag(jnp.array([2.0, 2.0, 2.0, 5.0, 5.0, 5.0], dtype=jnp.float32)),
        ),
    ]

    for label, matrix in cases:

        def _slq_loss(mat: jax.Array) -> jax.Array:
            sym = 0.5 * (mat + mat.T)
            return slq_logdet(
                matvec=lambda v: sym @ v,
                dim=dim,
                num_samples=num_samples,
                num_matvecs=num_matvecs,
                key=key,
            )

        grad_slq = jax.grad(_slq_loss)(matrix)

        with jax.enable_x64(True):
            mat64 = jnp.asarray(np.asarray(matrix, dtype=np.float64), dtype=jnp.float64)
            expected_grad = _dense_grad64(mat64)
            cond = float(mixed_condition_number(_dense_grad64, mat64))

        assert_forward_error(
            grad_slq,
            expected_grad,
            condition=cond,
            what=f"grad(slq_logdet) {label}",
        )


def test_slq_logdet_handles_float64_operator_and_preserves_float32_operator() -> None:
    """``slq_logdet`` promotes to float64 for float64 operators and stays float32 for float32."""
    from substrax.testing.accuracy import assert_forward_error

    with jax.enable_x64(True):
        # Diagonal SPD matrix at full depth: every Rademacher probe recovers the exact
        # quadratic form v^T log(A) v = sum(log(eigvals)) with zero probe variance.
        eigvals64 = jnp.arange(1.0, 7.0, dtype=jnp.float64)
        mat64 = jnp.diag(eigvals64)
        exact_logdet64 = jnp.sum(jnp.log(eigvals64))

        estimate64 = slq_logdet(
            matvec=lambda v: mat64 @ v,
            dim=6,
            num_samples=6,
            num_matvecs=6,
            key=jax.random.key(0),
        )
        assert estimate64.dtype == jnp.float64
        # Condition number of sum(log(lambda_i)) wrt lambda_i: sum(1) / |sum(log(lambda_i))|.
        cond = float(jnp.sum(jnp.ones_like(eigvals64)) / jnp.abs(exact_logdet64))
        assert_forward_error(
            estimate64,
            exact_logdet64,
            condition=max(cond, 1.0),
            what="float64 slq_logdet on diagonal SPD matrix at full depth",
        )

        # Float32 operator still returns float32 even when x64 is enabled.
        mat32 = jnp.diag(jnp.arange(1.0, 7.0, dtype=jnp.float32))
        estimate32 = slq_logdet(
            matvec=lambda v: mat32 @ v,
            dim=6,
            num_samples=6,
            num_matvecs=6,
            key=jax.random.key(0),
        )
        assert estimate32.dtype == jnp.float32


def test_slq_logdet_complex_hermitian_block_operator_matches_exact_real_value() -> None:
    """``slq_logdet`` returns an accurate real logdet for a complex Hermitian operator.

    Using 2x2 Hermitian blocks ``[[a, ib], [-ib, a]]`` with ``a > b > 0``, ``Re(log(A))``
    is diagonal with entries ``0.5 * log(a^2 - b^2)``, so Rademacher probes have zero
    sampling variance and recover ``sum(log(a_k^2 - b_k^2))`` exactly.
    """
    with jax.enable_x64(True):
        a_vals = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64)
        b_vals = jnp.asarray([0.5, 0.7, 0.9], dtype=jnp.float64)
        blocks = [
            jnp.asarray([[a, 1j * b], [-1j * b, a]], dtype=jnp.complex128)
            for a, b in zip(a_vals, b_vals, strict=True)
        ]
        matrix = jax.scipy.linalg.block_diag(*blocks)
        exact = jnp.sum(jnp.log(a_vals * a_vals - b_vals * b_vals))

        estimate = slq_logdet(
            matvec=lambda v: matrix @ v,
            dim=6,
            num_samples=8,
            num_matvecs=6,
            key=jax.random.key(0),
        )
        assert estimate.dtype == jnp.float64
        cond = float(
            mixed_condition_number(
                lambda a, b: jnp.sum(jnp.log(a * a - b * b)),
                a_vals,
                b_vals,
            )
        )
        assert_forward_error(
            estimate,
            exact,
            condition=max(cond, 1.0),
            what="complex128 Hermitian block-diagonal slq_logdet",
        )


def test_slq_logdet_fast_decaying_positive_spectrum_matches_dense_probes() -> None:
    """``slq_logdet`` at 30 steps matches dense probe averages on fast-decaying positive spectra."""
    dim = 300
    depth = 30
    num_samples = 8
    key = jax.random.key(178)
    bernoulli = jax.random.bernoulli(key, shape=(num_samples, dim))
    probes_np = 2.0 * np.asarray(bernoulli, dtype=np.float64) - 1.0

    rng = np.random.default_rng(1784)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    for label, eigs in (
        ("0.5^i + 1e-3", np.array([0.5**i + 1e-3 for i in range(dim)], dtype=np.float64)),
        ("0.8^i + 1e-3", np.array([0.8**i + 1e-3 for i in range(dim)], dtype=np.float64)),
    ):
        mat64 = 0.5 * ((q * eigs) @ q.T + ((q * eigs) @ q.T).T)
        mat32 = jnp.asarray(mat64, dtype=jnp.float32)
        log_mat64 = (q * np.log(eigs)) @ q.T
        dense_probe_mean = float(np.mean([p @ (log_mat64 @ p) for p in probes_np]))
        cond = float(np.sum(eigs[0] / eigs) / abs(np.sum(np.log(eigs))))

        est = slq_logdet(
            matvec=lambda v, m=mat32: m @ v,
            dim=dim,
            num_samples=num_samples,
            num_matvecs=depth,
            key=key,
        )
        assert_forward_error(
            est,
            np.float64(dense_probe_mean),
            condition=max(cond, 1.0),
            what=f"slq_logdet depth=30 on {label}",
        )
