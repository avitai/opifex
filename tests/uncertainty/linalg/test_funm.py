"""Tests for matrix-function evaluators (Lanczos / Arnoldi / Chebyshev).

References
----------
* Higham — *Functions of Matrices: Theory and Computation* (2008).
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices*.
"""

from __future__ import annotations

import decimal

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
import pytest
from substrax.testing.accuracy import unit_roundoff

from opifex.core.quadrature import gauss_legendre_nodes_weights
from opifex.neural.pinns.vpinn import gauss_legendre_quadrature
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


def _decimal_divdiff(
    a_val: float,
    b_val: float,
    fn_dec,
    deriv_dec,
) -> float:
    """Evaluate exact first divided difference in 60-digit decimal arithmetic."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        da = decimal.Decimal(a_val)
        db = decimal.Decimal(b_val)
        if da == db:
            return float(deriv_dec(da))
        return float((fn_dec(db) - fn_dec(da)) / (db - da))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dense_funm_sym_eigh_local_loewner_accuracy_across_scales(dtype: jnp.dtype) -> None:
    """Closed-form log/sqrt/exp kernels and generic eps^(1/3) switch match 60-digit references."""
    with jax.enable_x64(True):
        u_round = 0.5 * float(jnp.finfo(dtype).eps)
        probe_e01 = jnp.zeros((4, 4), dtype=dtype).at[0, 1].set(1.0).at[1, 0].set(1.0)
        probe2 = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)

        # Closed-form kernels against independent 60-digit Decimal references with derived bounds:
        # - log: <= (8 + 8 * |log(base)|) * u (arctanh/Taylor & wide subtraction conditioning)
        # - sqrt: 1 / (sqrt(a) + sqrt(b)) -> 2 sqrts + sum + reciprocal <= 4 * u (plus 2u for eigh)
        # - exp: exp(hi) * (-expm1(-delta)) / delta -> (|hi| + 6) * u
        for fn, dec_f, dec_df, bases, bound_fn in (
            (
                jnp.log,
                lambda x: x.ln(),
                lambda x: decimal.Decimal(1) / x,
                (1e-4, 0.01, 10.0),
                lambda a, _b: (8.0 + 8.0 * abs(float(np.log(a)))) * u_round,
            ),
            (
                jnp.sqrt,
                lambda x: x.sqrt(),
                lambda x: decimal.Decimal(1) / (decimal.Decimal(2) * x.sqrt()),
                (1e-4, 0.01, 10.0),
                lambda _a, _b: 8.0 * u_round,
            ),
            (
                jnp.exp,
                lambda x: x.exp(),
                lambda x: x.exp(),
                (0.0, 10.0, 50.0),
                # eigh backward error <= 2 * ||A||_2 * u perturbs exp(hi) by 2 * |hi| * u, plus 8*u
                # for exp(hi) * (-expm1(-delta)) / delta and eigvec sandwich.
                lambda a, b: (2.0 * max(abs(a), abs(b)) + 8.0) * u_round,
            ),
        ):
            for base_val in bases:
                for gap in (0.0, 3e-5, 1e-3):
                    vals = [base_val, base_val + gap, 1.0, 2.0]
                    mat = jnp.diag(jnp.asarray(vals, dtype=dtype))
                    _, df = jax.jit(
                        lambda m, f=fn: jax.jvp(
                            lambda x: dense_funm_sym_eigh(matrix=x, matfun=f),
                            (m,),
                            (probe_e01,),
                        )
                    )(mat)
                    ev_in = np.asarray(jnp.diag(mat), dtype=np.float64)
                    ref = _decimal_divdiff(float(ev_in[0]), float(ev_in[1]), dec_f, dec_df)
                    rel = abs(float(df[0, 1]) - ref) / abs(ref)
                    assert rel <= bound_fn(float(ev_in[0]), float(ev_in[1]))

        # D1: stiff negative exp pair (-100, 0) must not overflow expm1(delta) in float32/float64.
        mat_d1 = jnp.diag(jnp.asarray([-100.0, 0.0], dtype=dtype))
        _, df_d1 = jax.jvp(
            lambda m: dense_funm_sym_eigh(matrix=m, matfun=jnp.exp),
            (mat_d1,),
            (probe2,),
        )
        ref_d1 = _decimal_divdiff(-100.0, 0.0, lambda x: x.exp(), lambda x: x.exp())
        assert bool(jnp.isfinite(df_d1[0, 1]))
        # hi = 0 -> exp(hi) * (-expm1(-delta)) / delta has error <= 6 * u.
        assert abs(float(df_d1[0, 1]) - ref_d1) / abs(ref_d1) <= 6.0 * u_round

        # D2: symmetric pair straddling stationary point x*exp(-x) at (0.5, 1.5) (f'(1) = 0).
        mat_d2 = jnp.diag(jnp.asarray([0.5, 1.5], dtype=dtype))
        _, df_d2 = jax.jvp(
            lambda m: dense_funm_sym_eigh(matrix=m, matfun=lambda x: x * jnp.exp(-x)),
            (mat_d2,),
            (probe2,),
        )
        ref_d2 = _decimal_divdiff(
            0.5,
            1.5,
            lambda x: x * (-x).exp(),
            lambda x: (decimal.Decimal(1) - x) * (-x).exp(),
        )
        # Subtraction conditioning kappa_sub = (|f(0.5)| + |f(1.5)|) / |f(1.5) - f(0.5)| ~= 20.30;
        # each f(x) = x*exp(-x) has <= (|x| + 2)*u -> (20.30 * 3.5 + 2) * u < 80 * u.
        assert abs(float(df_d2[0, 1]) - ref_d2) / abs(ref_d2) <= 80.0 * u_round

        # Verify jit + vmap + grad + lax.scan composition on D1/D2 matrices.
        grad_exp = jax.grad(lambda x: jnp.sum(dense_funm_sym_eigh(matrix=x, matfun=jnp.exp)))
        batch_mats = jnp.stack([mat_d1, mat_d2], axis=0)
        batch_grads = jax.jit(jax.vmap(grad_exp))(batch_mats)
        assert bool(jnp.all(jnp.isfinite(batch_grads)))
        _, scan_grads = jax.jit(
            lambda ms: jax.lax.scan(
                lambda carry, m: (carry, grad_exp(m)),
                jnp.zeros((), dtype=dtype),
                ms,
            )
        )(batch_mats)
        assert bool(jnp.array_equal(scan_grads, batch_grads))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dense_funm_sym_eigh_generic_gauss_legendre_and_shared_table(dtype: jnp.dtype) -> None:
    """Generic Loewner Gauss-Legendre kernel matches 60-digit references near zero and wide gaps."""
    with jax.enable_x64(True):
        u_round = unit_roundoff(dtype)
        probe2 = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)

        def _generic_exp(x: jax.Array) -> jax.Array:
            return jnp.exp(x)

        def _generic_log(x: jax.Array) -> jax.Array:
            return jnp.log(x)

        for pair_vals in ([0.0, 1e-9], [1e-3, 1e-3 + 2e-8], [-100.0, 0.0]):
            mat_g = jnp.diag(jnp.asarray(pair_vals, dtype=dtype))
            _, df_g = jax.jvp(
                lambda m: dense_funm_sym_eigh(matrix=m, matfun=_generic_exp),
                (mat_g,),
                (probe2,),
            )
            ev_g = np.asarray(jnp.diag(mat_g), dtype=np.float64)
            ref_g = _decimal_divdiff(
                float(ev_g[0]), float(ev_g[1]), lambda x: x.exp(), lambda x: x.exp()
            )
            assert abs(float(df_g[0, 1]) - ref_g) / abs(ref_g) <= 16.0 * u_round

        # D3 (1e-8, 2e-8) and wide pole-adjacent ratio (1e-8, 1e-4).
        for pair_vals in ([1e-8, 2e-8], [1e-8, 1e-4]):
            mat_l = jnp.diag(jnp.asarray(pair_vals, dtype=dtype))
            _, df_l = jax.jvp(
                lambda m: dense_funm_sym_eigh(matrix=m, matfun=_generic_log),
                (mat_l,),
                (probe2,),
            )
            ev_l = np.asarray(jnp.diag(mat_l), dtype=np.float64)
            ref_l = _decimal_divdiff(
                float(ev_l[0]),
                float(ev_l[1]),
                lambda x: x.ln(),
                lambda x: decimal.Decimal(1) / x,
            )
            assert abs(float(df_l[0, 1]) - ref_l) / abs(ref_l) <= 16.0 * u_round

        # Shared float64 leggauss table serves both funm and vpinn.gauss_legendre_quadrature.
        xi64, wi64 = gauss_legendre_nodes_weights(8)
        assert xi64.dtype == np.float64
        assert wi64.dtype == np.float64
        pts_vpinn, wts_vpinn = gauss_legendre_quadrature(8)
        u32 = unit_roundoff(jnp.float32)
        assert float(jnp.max(jnp.abs(pts_vpinn - jnp.asarray(xi64, dtype=jnp.float32)))) <= u32
        assert float(jnp.max(jnp.abs(wts_vpinn - jnp.asarray(wi64, dtype=jnp.float32)))) <= u32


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
