"""Tests for matrix-function evaluators (Lanczos / Arnoldi / Chebyshev).

References
----------
* Higham — *Functions of Matrices: Theory and Computation* (2008).
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices*.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
import pytest

from opifex.uncertainty.linalg import (
    dense_funm_pade_exp,
    dense_funm_schur,
    dense_funm_sym_eigh,
    funm_arnoldi,
    funm_chebyshev,
    funm_lanczos_sym,
)


def test_dense_funm_sym_eigh_exp_matches_jax_expm() -> None:
    """``f(A) = exp(A)`` via eigh on a symmetric matrix matches ``jsp.linalg.expm``."""
    rng = jax.random.PRNGKey(0)
    raw = jax.random.normal(rng, (4, 4))
    matrix = 0.5 * (raw + raw.T)  # symmetric

    actual = dense_funm_sym_eigh(matrix=matrix, matfun=jnp.exp)
    reference = jsp_linalg.expm(matrix)
    assert jnp.allclose(actual, reference, atol=1e-3)


def test_funm_lanczos_sym_exp_matches_matrix_exponential_action() -> None:
    """``funm_lanczos_sym(exp)(A) @ v`` matches ``expm(A) @ v`` on SPD A."""
    rng = jax.random.PRNGKey(1)
    raw = jax.random.normal(rng, (5, 5))
    matrix = raw @ raw.T + 0.5 * jnp.eye(5)

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(2), (5,))
    actual = funm_lanczos_sym(matvec=matvec, init_vec=init_vec, num_matvecs=5, matfun=jnp.exp)
    reference = jsp_linalg.expm(matrix) @ init_vec
    assert jnp.allclose(actual, reference, atol=1e-2)


def test_funm_lanczos_sym_sqrt_matches_matrix_sqrt_action() -> None:
    """``funm_lanczos_sym(sqrt)(A) @ v`` matches ``sqrtm(A) @ v`` on SPD A."""
    rng = jax.random.PRNGKey(3)
    raw = jax.random.normal(rng, (4, 4))
    matrix = raw @ raw.T + 1.0 * jnp.eye(4)

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(4), (4,))
    actual = funm_lanczos_sym(matvec=matvec, init_vec=init_vec, num_matvecs=4, matfun=jnp.sqrt)
    # Build sqrt(A) via eigh — jsp.linalg.sqrtm is not supported on CUDA.
    eigvals, eigvecs = jnp.linalg.eigh(matrix)
    sqrt_matrix = eigvecs @ jnp.diag(jnp.sqrt(eigvals)) @ eigvecs.T
    reference = sqrt_matrix @ init_vec
    assert jnp.allclose(actual, reference, atol=1e-2)


def test_funm_lanczos_sym_returns_eigenvector_action_under_lucky_breakdown() -> None:
    """When ``init_vec`` is an eigenvector, ``funm(λ) * v`` is returned exactly.

    Cite: Lanczos 1950 + Saad §6.5. Lucky breakdown at step 0 yields a
    1x1 tridiagonal ``T = [[λ]]``, and ``f(T) @ e_1 = f(λ)``.
    """
    eigenvalue = 3.0
    matrix = jnp.diag(jnp.asarray([eigenvalue, 1.0, 2.0]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jnp.asarray([1.0, 0.0, 0.0])
    actual = funm_lanczos_sym(matvec=matvec, init_vec=init_vec, num_matvecs=3, matfun=jnp.exp)
    assert jnp.allclose(actual, jnp.exp(eigenvalue) * init_vec, atol=1e-4)


def test_funm_lanczos_sym_is_jit_compatible() -> None:
    """The combined Lanczos + dense funm chain compiles under ``jax.jit``."""
    matrix = jnp.diag(jnp.asarray([1.0, 2.0, 3.0]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(
        lambda v: funm_lanczos_sym(matvec=matvec, init_vec=v, num_matvecs=3, matfun=jnp.exp)
    )
    result = jitted(jnp.asarray([1.0, 1.0, 1.0]))
    assert result.shape == (3,)
    assert jnp.all(jnp.isfinite(result))


def test_funm_arnoldi_exp_matches_matrix_exponential_action_on_non_symmetric() -> None:
    """``funm_arnoldi`` with default Padé exp matches ``expm(A) @ v`` on non-normal/defective A."""
    rng = jax.random.PRNGKey(11)
    matrix = jax.random.normal(rng, (4, 4))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jax.random.normal(jax.random.PRNGKey(12), (4,))
    actual = funm_arnoldi(matvec=matvec, init_vec=init_vec, num_matvecs=4)
    reference = jsp_linalg.expm(matrix) @ init_vec
    assert jnp.allclose(actual, reference, atol=1e-4)

    # Defective / repeated-eigenvalue non-normal Jordan block: Padé expm stays exact.
    with jax.enable_x64(True):
        jordan = jnp.asarray(
            [
                [2.0, 1.0, 0.0, 0.0],
                [0.0, 2.0, 1.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
            ],
            dtype=jnp.float64,
        )
        v_j = jnp.asarray([0.5, -1.0, 0.7, 0.3], dtype=jnp.float64)
        got_j = funm_arnoldi(
            matvec=lambda x: jordan @ x, init_vec=v_j, num_matvecs=4, dense_funm=dense_funm_pade_exp
        )
        ref_j = jsp_linalg.expm(jordan) @ v_j
        assert jnp.allclose(got_j, ref_j, rtol=1e-12, atol=1e-12)

    # CPU-only Schur path supports arbitrary analytic scalar functions.
    cpu_dev = jax.devices("cpu")[0]
    with jax.default_device(cpu_dev):
        m_cpu = jax.device_put(matrix, cpu_dev)
        v_cpu = jax.device_put(init_vec, cpu_dev)
        schur_cos = funm_arnoldi(
            matvec=lambda x: m_cpu @ x,
            init_vec=v_cpu,
            num_matvecs=4,
            dense_funm=dense_funm_schur(jnp.cos),
        )
    assert schur_cos.shape == (4,)
    assert jnp.all(jnp.isfinite(schur_cos))


def test_funm_arnoldi_is_jit_compatible_and_lowers_to_cuda() -> None:
    """Default Padé ``funm_arnoldi`` compiles under ``jax.jit`` and lowers cleanly to CUDA."""
    matrix = jnp.asarray([[2.0, 1.0, 0.5], [0.3, 2.0, 1.0], [0.1, 0.4, 2.0]], dtype=jnp.float32)

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(lambda v: funm_arnoldi(matvec=matvec, init_vec=v, num_matvecs=3))
    vec = jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float32)
    result = jitted(vec)
    assert result.shape == (3,)
    assert jnp.all(jnp.isfinite(result))

    # Verify CUDA lowering directly on CPU CI (catches CPU-only primitives like XLA schur).
    lowered = jitted.trace(vec).lower(lowering_platforms=("cuda",))
    assert lowered is not None


def test_funm_chebyshev_recovers_linear_polynomial_exactly() -> None:
    """``funm_chebyshev`` with ``f(x) = x`` on spectrum ⊂ (-1, 1) gives ``A @ v``.

    The Chebyshev expansion truncated to ``num_matvecs`` terms is exact
    when ``f`` is a polynomial of degree at most ``num_matvecs - 1``.
    """
    matrix = jnp.diag(jnp.asarray([0.5, -0.3, 0.1]))  # spectrum in (-1, 1)

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    init_vec = jnp.asarray([1.0, 1.0, 1.0])
    actual = funm_chebyshev(matvec=matvec, init_vec=init_vec, num_matvecs=4, matfun=lambda x: x)
    reference = matrix @ init_vec
    assert jnp.allclose(actual, reference, atol=1e-3)


def test_funm_chebyshev_is_jit_compatible() -> None:
    """``funm_chebyshev`` compiles under ``jax.jit``."""
    matrix = jnp.diag(jnp.asarray([0.2, -0.4, 0.6]))

    def matvec(vector: jax.Array) -> jax.Array:
        return matrix @ vector

    jitted = jax.jit(
        lambda v: funm_chebyshev(matvec=matvec, init_vec=v, num_matvecs=8, matfun=jnp.exp)
    )
    result = jitted(jnp.asarray([1.0, 1.0, 1.0]))
    assert result.shape == (3,)
    assert jnp.all(jnp.isfinite(result))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dense_funm_sym_eigh_local_loewner_accuracy_across_scales(dtype: jnp.dtype) -> None:
    """Closed-form log/sqrt/exp kernels hit machine precision and generic switch guards stationary points."""
    with jax.enable_x64(True):
        eps = float(jnp.finfo(dtype).eps)
        closed_bound = 16.0 * eps
        generic_bound = 2.0 * (eps**0.5)

        def _exact_log(a: float, b: float) -> float:
            if a == b:
                return 1.0 / a
            lo, hi = (a, b) if a < b else (b, a)
            return float(np.log1p((hi - lo) / lo) / (hi - lo))

        def _exact_sqrt(a: float, b: float) -> float:
            return float(1.0 / (np.sqrt(a) + np.sqrt(b)))

        def _exact_exp(a: float, b: float) -> float:
            if a == b:
                return float(np.exp(a))
            lo, hi = (a, b) if a < b else (b, a)
            return float(np.exp(lo) * np.expm1(hi - lo) / (hi - lo))

        def _exact_cos(a: float, b: float) -> float:
            if a == b:
                return float(-np.sin(a))
            return float(-2.0 * np.sin(0.5 * (a + b)) * np.sin(0.5 * (b - a)) / (b - a))

        probe_e01 = jnp.zeros((4, 4), dtype=dtype).at[0, 1].set(1.0).at[1, 0].set(1.0)
        # Closed-form kernels: log at small 1e-4 / 1e-8, sqrt, exp at large lambda=50.
        for fn, ref_fn, bases, kappa_fn in (
            (jnp.log, _exact_log, (1e-4, 0.01, 10.0), lambda x: max(1.0, abs(float(np.log(x))))),
            (jnp.sqrt, _exact_sqrt, (1e-4, 0.01, 10.0), lambda _x: 1.0),
            (jnp.exp, _exact_exp, (0.0, 10.0, 50.0), lambda x: max(1.0, abs(x))),
        ):
            for base_val in bases:
                bound_val = 30.0 * kappa_fn(base_val) * eps
                for gap in (0.0, 3e-5, 1e-3):
                    vals = [base_val, base_val + gap, 1.0, 2.0]
                    mat = jnp.diag(jnp.asarray(vals, dtype=dtype))
                    _, df = jax.jvp(
                        lambda m, f=fn: dense_funm_sym_eigh(matrix=m, matfun=f),
                        (mat,),
                        (probe_e01,),
                    )
                    ev64 = np.asarray(jnp.diag(mat), dtype=np.float64)
                    ref = ref_fn(float(ev64[0]), float(ev64[1]))
                    rel = abs(float(df[0, 1]) - ref) / max(abs(ref), 1e-30)
                    assert rel <= bound_val

        # Generic stationary-point guard: cos at (0, g) exercises the cancellation guard directly
        # (fails if the guard is disabled), while x^3 at (0, g) keeps exact divided differences.
        gap_stat = 1e-4 if dtype == jnp.float64 else 1e-2
        mat_cos = jnp.diag(jnp.asarray([0.0, gap_stat, 1.0, 2.0], dtype=dtype))
        _, df_cos = jax.jvp(
            lambda m: dense_funm_sym_eigh(matrix=m, matfun=jnp.cos),
            (mat_cos,),
            (probe_e01,),
        )
        ev_cos = np.asarray(jnp.diag(mat_cos), dtype=np.float64)
        ref_cos = _exact_cos(float(ev_cos[0]), float(ev_cos[1]))
        assert abs(float(df_cos[0, 1]) - ref_cos) / abs(ref_cos) <= generic_bound

        mat_x3 = jnp.diag(jnp.asarray([0.0, 1e-4, 1.0, 2.0], dtype=dtype))
        _, df_x3 = jax.jvp(
            lambda m: dense_funm_sym_eigh(matrix=m, matfun=lambda x: x**3),
            (mat_x3,),
            (probe_e01,),
        )
        ev_x3 = np.asarray(jnp.diag(mat_x3), dtype=np.float64)
        ref_x3 = float(ev_x3[0] ** 2 + ev_x3[0] * ev_x3[1] + ev_x3[1] ** 2)
        assert abs(float(df_x3[0, 1]) - ref_x3) / abs(ref_x3) <= closed_bound


def test_funm_arnoldi_fwd_and_rev_ad_before_and_at_breakdown() -> None:
    """``funm_arnoldi`` forward and reverse AD match FD without breakdown; breakdown is documented."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(19)
        mat = jnp.asarray(rng.standard_normal((6, 6)) * 0.2, dtype=jnp.float64)
        init_vec = jnp.asarray(rng.standard_normal((6,)), dtype=jnp.float64)
        probe = jnp.asarray(rng.standard_normal((6,)), dtype=jnp.float64)
        direction = jnp.asarray(rng.standard_normal((6,)), dtype=jnp.float64)

        for num_matvecs in (4, 5, 6):

            def _loss(v: jax.Array, k: int = num_matvecs) -> jax.Array:
                out = funm_arnoldi(matvec=lambda x: mat @ x, init_vec=v, num_matvecs=k)
                return jnp.sum(out * probe)

            grad_ad = jax.grad(_loss)(init_vec)
            _, jvp_ad = jax.jvp(_loss, (init_vec,), (direction,))
            assert bool(jnp.all(jnp.isfinite(grad_ad)))
            assert bool(jnp.isfinite(jvp_ad))
            eps_fd = 1e-6
            fd = float(
                (_loss(init_vec + eps_fd * direction) - _loss(init_vec - eps_fd * direction))
                / (2.0 * eps_fd)
            )
            ad_rev = float(jnp.sum(grad_ad * direction))
            assert abs(ad_rev - fd) / max(abs(fd), 1.0) < 1e-7
            assert abs(float(jvp_ad) - fd) / max(abs(fd), 1.0) < 1e-7

        # Documented breakdown contract: on an exact invariant subspace (exact zero residual),
        # forward value stays exact, reverse-mode VJP hits 0/0 (NaN), and forward-mode JVP
        # drops the zero-residual branch (diverges from true expm(A) @ d).
        diag_mat = jnp.diag(jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64))
        eig_vec = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        out_bd = funm_arnoldi(matvec=lambda x: diag_mat @ x, init_vec=eig_vec, num_matvecs=3)
        np.testing.assert_allclose(
            np.asarray(out_bd), np.asarray(jnp.exp(1.0) * eig_vec), rtol=1e-12, atol=1e-12
        )
        grad_bd = jax.grad(
            lambda v: jnp.sum(
                funm_arnoldi(matvec=lambda x: diag_mat @ x, init_vec=v, num_matvecs=3)
            )
        )(eig_vec)
        assert bool(jnp.any(jnp.isnan(grad_bd)))

        tangent_bd = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
        _, jvp_bd = jax.jvp(
            lambda v: funm_arnoldi(matvec=lambda x: diag_mat @ x, init_vec=v, num_matvecs=3),
            (eig_vec,),
            (tangent_bd,),
        )
        exact_jvp = jsp_linalg.expm(diag_mat) @ tangent_bd
        assert float(jnp.linalg.norm(jvp_bd - exact_jvp)) > 1.0
