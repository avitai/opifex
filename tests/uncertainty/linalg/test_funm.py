"""Tests for matrix-function evaluators (Lanczos / Arnoldi / Chebyshev).

References
----------
* Higham — *Functions of Matrices: Theory and Computation* (2008).
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices*.
"""

from __future__ import annotations

import decimal
import math

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
import pytest
from jaxtyping import DTypeLike
from substrax.testing.accuracy import (
    assert_forward_error,
    mixed_condition_number,
    unit_roundoff,
)

from opifex.core.quadrature import gauss_legendre_quadrature, gauss_order_for_unit_roundoff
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
def test_dense_funm_sym_eigh_generic_gauss_kronrod_and_wide_cancelling_pairs(
    dtype: jnp.dtype,
) -> None:
    """Generic Loewner Gauss-Kronrod selector is accurate on close, wide, and cancelling pairs."""
    with jax.enable_x64(True):
        u_round = unit_roundoff(dtype)
        probe2 = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)

        def _generic_exp(x: jax.Array) -> jax.Array:
            return jnp.exp(x)

        def _generic_log(x: jax.Array) -> jax.Array:
            return jnp.log(x)

        def _entropy_integrand(x: jax.Array) -> jax.Array:
            return x * jnp.log(x)

        def _small_power(x: jax.Array) -> jax.Array:
            return x ** jnp.asarray(0.01, dtype=x.dtype)

        # Close pairs and wide exp pair where quadrature dominates or matches quotient:
        # for exp, |f'(x)| = exp(x) <= max(|f'(a)|, |f'(b)|); each K_{2n+1} node evaluates
        # exp(pt) within <= 2 u and weighted sum adds <= 4 u -> <= 8 u * max(|f'(a)|, |f'(b)|).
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
            # For (-100, 0) quotient error is (|f(a)|+|f(b)|)/|a-b| * u + 3*|ref|*u = 4*|ref|*u;
            # for close pairs K_{2n+1} sum error on positive exp(x) is <= 8 * u * |ref|.
            assert abs(float(df_g[0, 1]) - ref_g) <= 8.0 * u_round * abs(ref_g)

        # D3 (1e-8, 2e-8) and wide pole-adjacent (1e-8, 1e-4) for generic log:
        for pair_vals in ([1e-8, 2e-8], [1e-8, 1e-4]):
            mat_l = jnp.diag(jnp.asarray(pair_vals, dtype=dtype))
            _, df_l = jax.jvp(
                lambda m: dense_funm_sym_eigh(matrix=m, matfun=_generic_log),
                (mat_l,),
                (probe2,),
            )
            ev_l = np.asarray(jnp.diag(mat_l), dtype=np.float64)
            a_v, b_v = float(ev_l[0]), float(ev_l[1])
            ref_l = _decimal_divdiff(a_v, b_v, lambda x: x.ln(), lambda x: decimal.Decimal(1) / x)
            # Direct quotient rounding bound: (|log a| + |log b|) / |b - a| * 2u + 3 * |ref| * u
            # (or 8 * u * |ref| when quadrature wins on 2:1 pair).
            quot_bound = (
                2.0 * (abs(np.log(a_v)) + abs(np.log(b_v))) / abs(b_v - a_v) + 3.0 * abs(ref_l)
            ) * u_round
            assert abs(float(df_l[0, 1]) - ref_l) <= max(quot_bound, 8.0 * u_round * abs(ref_l))

        # Wide cancelling pairs (x*log(x), x**0.01, and generic log at large magnitude) where
        # f(a) - f(b) cancels across a wide interval |a - b| so the direct divided difference
        # stays accurate to problem conditioning while fixed-order quadrature loses accuracy.
        wide_cases = [
            (
                "x*log(x) (0.01, 0.953)",
                _entropy_integrand,
                (0.01, 0.953),
                lambda d: d * d.ln(),
                lambda d: d.ln() + decimal.Decimal(1),
                3.0,
            ),
            (
                "x*log(x) (0.05, 0.835)",
                _entropy_integrand,
                (0.05, 0.835),
                lambda d: d * d.ln(),
                lambda d: d.ln() + decimal.Decimal(1),
                3.0,
            ),
            (
                "x**0.01 (1, 1e5)",
                _small_power,
                (1.0, 1e5),
                lambda d: d ** decimal.Decimal("0.01"),
                lambda d: decimal.Decimal("0.01") * (d ** decimal.Decimal("-0.99")),
                4.0,
            ),
            (
                "generic log (1e6, 1e7)",
                _generic_log,
                (1e6, 1e7),
                lambda d: d.ln(),
                lambda d: decimal.Decimal(1) / d,
                2.0,
            ),
        ]
        for label, fn, pair_vals, f_dec, fp_dec, f_eval_u in wide_cases:
            mat_w = jnp.diag(jnp.asarray(pair_vals, dtype=dtype))
            _, df_w = jax.jvp(
                lambda m, f=fn: dense_funm_sym_eigh(matrix=m, matfun=f),
                (mat_w,),
                (probe2,),
            )
            ev_w = np.asarray(jnp.diag(mat_w), dtype=np.float64)
            a_v, b_v = float(ev_w[0]), float(ev_w[1])
            ref_w = _decimal_divdiff(a_v, b_v, f_dec, fp_dec)
            with decimal.localcontext() as ctx:
                ctx.prec = 60
                da = decimal.Decimal.from_float(a_v)
                db = decimal.Decimal.from_float(b_v)
                fa_abs, fb_abs = float(abs(f_dec(da))), float(abs(f_dec(db)))
                fpa_abs, fpb_abs = float(abs(fp_dec(da))), float(abs(fp_dec(db)))
            # First-order error bound of (f(b_hat) - f(a_hat)) / (b_hat - a_hat) through eigh:
            # eigh perturbs each eigenvalue by <= u * max(|a|, |b|), contributing
            # (|f'(a)| + |f'(b)|) * max(|a|, |b|) / |b - a| * u; evaluating f adds
            # f_eval_u * (|f(a)| + |f(b)|) / |b - a| * u; subtraction and division add 3 * |ref| * u.
            eig_pert = (fpa_abs + fpb_abs) * max(abs(a_v), abs(b_v)) / abs(b_v - a_v)
            quot_pert = f_eval_u * (fa_abs + fb_abs) / abs(b_v - a_v)
            bound_w = (eig_pert + quot_pert + 3.0 * abs(ref_w)) * u_round
            assert abs(float(df_w[0, 1]) - ref_w) <= bound_w, f"{label} ({dtype}) exceeded bound"


@pytest.mark.parametrize("scale", [1e-30, 1e-22, 1.0, 1e20, 1e30])
def test_funm_lanczos_sym_and_arnoldi_init_vec_scale_invariance(scale: float) -> None:
    """``funm_lanczos_sym`` and ``funm_arnoldi`` stay accurate across extreme ``init_vec`` scales."""
    rng = np.random.default_rng(2026)
    raw = rng.standard_normal((6, 6)) * 0.25
    sym64 = 0.5 * (raw + raw.T)
    b_unit64 = rng.standard_normal(6)
    b_scaled32 = jnp.asarray(b_unit64, dtype=jnp.float32) * jnp.float32(scale)
    sym32 = jnp.asarray(sym64, dtype=jnp.float32)

    with jax.enable_x64(True):
        sym64_j = jnp.asarray(sym64, dtype=jnp.float64)
        b_scaled64 = jnp.asarray(np.asarray(b_scaled32, dtype=np.float64), dtype=jnp.float64)
        ref = jsp_linalg.expm(sym64_j) @ b_scaled64
        kappa = float(
            mixed_condition_number(lambda m, v: jsp_linalg.expm(m) @ v, sym64_j, b_scaled64)
        )

    got_lanczos = funm_lanczos_sym(
        matvec=lambda v: sym32 @ v,
        init_vec=b_scaled32,
        num_matvecs=6,
        matfun=jnp.exp,
    )
    got_arnoldi = funm_arnoldi(
        matvec=lambda v: sym32 @ v,
        init_vec=b_scaled32,
        num_matvecs=6,
    )
    assert_forward_error(
        got_lanczos, ref, condition=kappa, what=f"funm_lanczos_sym init_vec scale={scale:g}"
    )
    assert_forward_error(
        got_arnoldi, ref, condition=kappa, what=f"funm_arnoldi init_vec scale={scale:g}"
    )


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

        # At exact invariant-subspace breakdown, the primal value stays exact.
        diag_mat = jnp.diag(jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64))
        eig_vec = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        out_bd = funm_arnoldi(matvec=lambda x: diag_mat @ x, init_vec=eig_vec, num_matvecs=3)
        np.testing.assert_allclose(
            np.asarray(out_bd), np.asarray(jnp.exp(1.0) * eig_vec), rtol=1e-12, atol=1e-12
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Reverse-mode AD through Krylov factors at breakdown is tracked in #173",
)
def test_funm_arnoldi_rev_ad_at_breakdown_matches_exact_expm() -> None:
    """Reverse-mode gradient of ``funm_arnoldi`` at breakdown should match ``expm``."""
    with jax.enable_x64(True):
        diag_mat = jnp.diag(jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64))
        eig_vec = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        grad_bd = jax.grad(
            lambda v: jnp.sum(
                funm_arnoldi(matvec=lambda x: diag_mat @ x, init_vec=v, num_matvecs=3)
            )
        )(eig_vec)
        exact_grad = jsp_linalg.expm(diag_mat).T @ jnp.ones((3,), dtype=jnp.float64)
        np.testing.assert_allclose(
            np.asarray(grad_bd), np.asarray(exact_grad), rtol=1e-10, atol=1e-10
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Forward-mode AD through Krylov factors at breakdown is tracked in #173",
)
def test_funm_arnoldi_fwd_ad_at_breakdown_matches_exact_expm() -> None:
    """Forward-mode JVP of ``funm_arnoldi`` at breakdown should match ``expm``."""
    with jax.enable_x64(True):
        diag_mat = jnp.diag(jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64))
        eig_vec = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        tangent_bd = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
        _, jvp_bd = jax.jvp(
            lambda v: funm_arnoldi(matvec=lambda x: diag_mat @ x, init_vec=v, num_matvecs=3),
            (eig_vec,),
            (tangent_bd,),
        )
        exact_jvp = jsp_linalg.expm(diag_mat) @ tangent_bd
        np.testing.assert_allclose(
            np.asarray(jvp_bd), np.asarray(exact_jvp), rtol=1e-10, atol=1e-10
        )


def test_dense_funm_sym_eigh_jvp_kronrod_order_is_minimal_for_model_problem() -> None:
    """Compiled Loewner Gauss-Kronrod order ``n`` is minimal for ``1/x`` on ``[1, 2]`` per dtype."""

    def _rel_err_one_over_x(order: int) -> float:
        nodes, weights = gauss_legendre_quadrature(order, dtype=jnp.float64)
        x_nodes = 1.5 + 0.5 * np.asarray(nodes, dtype=np.float64)
        val = 0.5 * float(np.sum(np.asarray(weights, dtype=np.float64) / x_nodes))
        return abs(val - math.log(2.0)) / math.log(2.0)

    def _compiled_kronrod_count(dtype: DTypeLike) -> int:
        mat = jnp.diag(jnp.asarray([1.0, 2.0, 3.0], dtype=dtype))
        dmat = jnp.ones((3, 3), dtype=dtype)
        jaxpr = jax.make_jaxpr(
            lambda x, dx: jax.jvp(
                lambda z: dense_funm_sym_eigh(matrix=z, matfun=lambda s: s * jnp.log(s)),
                (x,),
                (dx,),
            )
        )(mat, dmat)
        # Extract the (3, 3, 2n + 1) node dimension used inside the generic Loewner kernel.
        node_dims: set[int] = set()
        for eqn in jaxpr.jaxpr.eqns:
            for var in eqn.outvars:
                shape = getattr(var.aval, "shape", ())
                if len(shape) == 3 and shape[:2] == (3, 3) and shape[2] >= 5 and shape[2] % 2 == 1:
                    node_dims.add(int(shape[2]))
        assert len(node_dims) == 1, (
            f"expected unique Kronrod node count for {dtype}, got {node_dims}"
        )
        return next(iter(node_dims))

    with jax.enable_x64(True):
        expected = [
            (jnp.bfloat16, 2),
            (jnp.float16, 3),
            (jnp.float32, 5),
            (jnp.float64, 11),
        ]
        for dtype, expected_n in expected:
            u = float(unit_roundoff(dtype))
            n = gauss_order_for_unit_roundoff(u)
            assert n == expected_n, f"{dtype}: expected n={expected_n}, got n={n}"
            assert _rel_err_one_over_x(n) <= u
            assert _rel_err_one_over_x(n - 1) > u
            if dtype in (jnp.float32, jnp.float64):
                k_nodes = _compiled_kronrod_count(dtype)
                assert k_nodes == 2 * n + 1, (
                    f"{dtype}: expected {2 * n + 1} Kronrod nodes in compiled JVP, got {k_nodes}"
                )


@pytest.mark.parametrize(("dtype", "n_gauss"), [(jnp.float32, 5), (jnp.float64, 11)])
def test_dense_funm_sym_eigh_jvp_temp_memory_below_full_node_array(
    dtype: DTypeLike, n_gauss: int
) -> None:
    """Single-reduction Loewner quadrature keeps CPU compiled temporaries below ``(m, m, 2n + 1)``."""
    m = 256
    cpu = jax.devices("cpu")[0]
    with jax.enable_x64(True), jax.default_device(cpu):
        mat = jnp.diag(jnp.linspace(0.5, 2.0, m, dtype=dtype))
        dmat = jnp.ones((m, m), dtype=dtype)
        compiled = (
            jax.jit(
                lambda x, dx: jax.jvp(
                    lambda z: dense_funm_sym_eigh(matrix=z, matfun=lambda s: s * jnp.log(s)),
                    (x,),
                    (dx,),
                )
            )
            .lower(mat, dmat)
            .compile()
        )
    mem = compiled.memory_analysis()
    assert mem is not None
    temp_bytes = mem.temp_size_in_bytes
    full_node_array_bytes = m * m * (2 * n_gauss + 1) * jnp.dtype(dtype).itemsize
    assert temp_bytes < full_node_array_bytes, (
        f"{dtype}: temp_size_in_bytes={temp_bytes} >= full node array {full_node_array_bytes}"
    )


def test_funm_lanczos_and_arnoldi_preserve_float64_precision_with_float32_init_vec() -> None:
    """``funm_lanczos_sym`` and ``funm_arnoldi`` take norm in working dtype and return basis dtype."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(174)
        q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
        sym64 = jnp.asarray((q * np.linspace(0.5, 2.5, 6)) @ q.T, dtype=jnp.float64)
        sym64 = 0.5 * (sym64 + sym64.T)
        nonsym64 = jnp.asarray(0.25 * rng.standard_normal((6, 6)) + np.eye(6), dtype=jnp.float64)
        # Non-power-of-two float32 vector whose float32 norm differs from its float64 norm (~1e-8).
        v32 = jnp.asarray([1.1, -0.7, 0.3, 1.9, -0.5, 0.8], dtype=jnp.float32)
        v64 = v32.astype(jnp.float64)

        def _dense_exp(mat: jax.Array, vec: jax.Array) -> jax.Array:
            return jsp_linalg.expm(mat) @ vec

        ref_sym = _dense_exp(sym64, v64)
        cond_sym = float(mixed_condition_number(_dense_exp, sym64, v64))
        got_sym = funm_lanczos_sym(
            matvec=lambda x: sym64 @ x,
            init_vec=v32,
            num_matvecs=6,
            matfun=jnp.exp,
        )
        assert got_sym.dtype == jnp.float64
        assert_forward_error(
            got_sym,
            ref_sym,
            condition=max(cond_sym, 1.0),
            what="funm_lanczos_sym float32 init_vec + float64 operator",
        )

        ref_nonsym = _dense_exp(nonsym64, v64)
        cond_nonsym = float(mixed_condition_number(_dense_exp, nonsym64, v64))
        got_nonsym = funm_arnoldi(
            matvec=lambda x: nonsym64 @ x,
            init_vec=v32,
            num_matvecs=6,
        )
        assert got_nonsym.dtype == jnp.float64
        assert_forward_error(
            got_nonsym,
            ref_nonsym,
            condition=max(cond_nonsym, 1.0),
            what="funm_arnoldi float32 init_vec + float64 operator",
        )


def test_funm_lanczos_sym_complex_hermitian_matches_expm_for_real_and_complex_vectors() -> None:
    """``funm_lanczos_sym`` conjugates its inner product for complex Hermitian operators."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(1741)
        raw = rng.standard_normal((7, 7)) + 1j * rng.standard_normal((7, 7))
        q, _ = np.linalg.qr(raw)
        eigvals = np.linspace(0.5, 2.5, 7)
        herm_np = (q * eigvals) @ q.conj().T
        herm_np = 0.5 * (herm_np + herm_np.conj().T)
        a_re = jnp.asarray(herm_np.real, dtype=jnp.float64)
        a_im = jnp.asarray(herm_np.imag, dtype=jnp.float64)
        herm = a_re + 1j * a_im

        b_real = jnp.asarray(rng.standard_normal(7), dtype=jnp.float64)
        b_re = jnp.asarray(rng.standard_normal(7), dtype=jnp.float64)
        b_im = jnp.asarray(rng.standard_normal(7), dtype=jnp.float64)
        b_complex = b_re + 1j * b_im

        def _expm_re_real(re_a: jax.Array, im_a: jax.Array, v: jax.Array) -> jax.Array:
            return jnp.real(jsp_linalg.expm(re_a + 1j * im_a) @ v)

        def _expm_im_real(re_a: jax.Array, im_a: jax.Array, v: jax.Array) -> jax.Array:
            return jnp.imag(jsp_linalg.expm(re_a + 1j * im_a) @ v)

        def _expm_re_complex(
            re_a: jax.Array, im_a: jax.Array, re_v: jax.Array, im_v: jax.Array
        ) -> jax.Array:
            return jnp.real(jsp_linalg.expm(re_a + 1j * im_a) @ (re_v + 1j * im_v))

        def _expm_im_complex(
            re_a: jax.Array, im_a: jax.Array, re_v: jax.Array, im_v: jax.Array
        ) -> jax.Array:
            return jnp.imag(jsp_linalg.expm(re_a + 1j * im_a) @ (re_v + 1j * im_v))

        got_real = funm_lanczos_sym(
            matvec=lambda x: herm @ x, init_vec=b_real, num_matvecs=7, matfun=jnp.exp
        )
        ref_real = jsp_linalg.expm(herm) @ b_real
        assert got_real.dtype == jnp.complex128
        cond_re_r = float(mixed_condition_number(_expm_re_real, a_re, a_im, b_real))
        cond_im_r = float(mixed_condition_number(_expm_im_real, a_re, a_im, b_real))
        assert_forward_error(
            jnp.real(got_real),
            jnp.real(ref_real),
            condition=max(cond_re_r, 1.0),
            what="funm_lanczos_sym complex128 Hermitian real init_vec (real part)",
        )
        assert_forward_error(
            jnp.imag(got_real),
            jnp.imag(ref_real),
            condition=max(cond_im_r, 1.0),
            what="funm_lanczos_sym complex128 Hermitian real init_vec (imag part)",
        )

        got_complex = funm_lanczos_sym(
            matvec=lambda x: herm @ x, init_vec=b_complex, num_matvecs=7, matfun=jnp.exp
        )
        ref_complex = jsp_linalg.expm(herm) @ b_complex
        assert got_complex.dtype == jnp.complex128
        cond_re_c = float(mixed_condition_number(_expm_re_complex, a_re, a_im, b_re, b_im))
        cond_im_c = float(mixed_condition_number(_expm_im_complex, a_re, a_im, b_re, b_im))
        assert_forward_error(
            jnp.real(got_complex),
            jnp.real(ref_complex),
            condition=max(cond_re_c, 1.0),
            what="funm_lanczos_sym complex128 Hermitian complex init_vec (real part)",
        )
        assert_forward_error(
            jnp.imag(got_complex),
            jnp.imag(ref_complex),
            condition=max(cond_im_c, 1.0),
            what="funm_lanczos_sym complex128 Hermitian complex init_vec (imag part)",
        )


def _breakdown_sym_cases() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Four 6x6 symmetric SPD breakdown and generic cases for #175."""
    rng = np.random.default_rng(175)
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    generic_b = rng.standard_normal(6)

    mat_2i = 2.0 * np.eye(6)
    eigs_distinct = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
    mat_distinct = q @ np.diag(eigs_distinct) @ q.T
    mat_two_eigs = q @ np.diag(np.array([2.0, 2.0, 2.0, 5.0, 5.0, 5.0])) @ q.T
    return [
        ("A=2I", mat_2i, generic_b),
        ("eigenvector_b", mat_distinct, q[:, 2]),
        ("two_distinct_eigenvalues", mat_two_eigs, generic_b),
        ("distinct_generic_b", mat_distinct, generic_b),
    ]


@pytest.mark.parametrize(
    ("case_name", "mat_np", "vec_np"),
    _breakdown_sym_cases(),
    ids=[c[0] for c in _breakdown_sym_cases()],
)
@pytest.mark.parametrize(
    ("fn_name", "matfun"),
    [
        ("log", jnp.log),
        ("inv", lambda x: 1.0 / x),
        ("sqrt", jnp.sqrt),
        ("exp", jnp.exp),
    ],
    ids=["log", "inv", "sqrt", "exp"],
)
def test_funm_lanczos_sym_singular_and_smooth_at_breakdown(
    case_name: str,
    mat_np: np.ndarray,
    vec_np: np.ndarray,
    fn_name: str,
    matfun,
) -> None:
    """Block-diagonal completion keeps ``funm_lanczos_sym`` accurate at breakdown (#175)."""
    from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

    with jax.enable_x64(True):
        m64 = jnp.asarray(mat_np, dtype=jnp.float64)
        v64 = jnp.asarray(vec_np, dtype=jnp.float64)

        def _dense(m: jax.Array, v: jax.Array) -> jax.Array:
            return dense_funm_sym_eigh(matrix=m, matfun=matfun) @ v

        ref64 = np.asarray(_dense(m64, v64), dtype=np.float64)
        cond = float(mixed_condition_number(_dense, m64, v64))

    m32 = jnp.asarray(mat_np, dtype=jnp.float32)
    v32 = jnp.asarray(vec_np, dtype=jnp.float32)

    def _run(v: jax.Array) -> jax.Array:
        return funm_lanczos_sym(matvec=lambda x: m32 @ x, init_vec=v, num_matvecs=6, matfun=matfun)

    eager = _run(v32)
    jitted = jax.jit(_run)(v32)
    vmapped = jax.vmap(_run)(jnp.stack([v32, v32 * jnp.float32(2.0)], axis=0))
    for label, got in (("eager", eager), ("jit", jitted), ("vmap[0]", vmapped[0])):
        assert_forward_error(
            got,
            ref64,
            condition=max(cond, 1.0),
            what=f"funm_lanczos_sym[{case_name}, {fn_name}, {label}]",
        )


def test_funm_lanczos_sym_sqrt_grad_and_jvp_at_breakdown() -> None:
    """``sqrt`` grad and jvp wrt ``b`` match exact ``sqrt(A)`` on A=2I and two-eigenvalue cases."""
    from substrax.testing.accuracy import assert_forward_error

    cases = {name: (m, v) for name, m, v in _breakdown_sym_cases()}
    rng = np.random.default_rng(1750)
    cotangent_np = rng.standard_normal(6)
    tangent_np = rng.standard_normal(6)

    with jax.enable_x64(True):
        for case_name in ("A=2I", "two_distinct_eigenvalues"):
            mat_np, vec_np = cases[case_name]
            m64 = jnp.asarray(mat_np, dtype=jnp.float64)
            v64 = jnp.asarray(vec_np, dtype=jnp.float64)
            c64 = jnp.asarray(cotangent_np, dtype=jnp.float64)
            t64 = jnp.asarray(tangent_np, dtype=jnp.float64)

            sqrt_a = dense_funm_sym_eigh(matrix=m64, matfun=jnp.sqrt)
            ref_jvp = np.asarray(sqrt_a @ t64, dtype=np.float64)
            ref_grad = np.asarray(sqrt_a.T @ c64, dtype=np.float64)
            cond_a = float(np.linalg.cond(np.asarray(sqrt_a)))

            def _apply(v: jax.Array, mat: jax.Array = m64) -> jax.Array:
                return funm_lanczos_sym(
                    matvec=lambda x: mat @ x, init_vec=v, num_matvecs=6, matfun=jnp.sqrt
                )

            _, got_jvp = jax.jvp(_apply, (v64,), (t64,))
            got_grad = jax.grad(lambda v, cot=c64, fn=_apply: jnp.dot(cot, fn(v)))(v64)
            assert_forward_error(
                got_jvp, ref_jvp, condition=max(cond_a, 1.0), what=f"sqrt jvp[{case_name}]"
            )
            assert_forward_error(
                got_grad, ref_grad, condition=max(cond_a, 1.0), what=f"sqrt grad[{case_name}]"
            )


def test_funm_lanczos_sym_domain_excluding_one_uses_rayleigh_fill() -> None:
    """Filling inactive diagonal entries with ``diag[0]`` handles ``log(x - 2)`` on spectrum > 2."""
    from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

    def _shifted_log(x: jax.Array) -> jax.Array:
        return jnp.log(x - jnp.asarray(2.0, dtype=x.dtype))

    with jax.enable_x64(True):
        # Spectrum {3.0, 5.0} -> breakdown at step 2 with num_matvecs=6; 1 is outside log(x - 2).
        rng = np.random.default_rng(1751)
        q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
        mat64 = jnp.asarray(
            q @ np.diag(np.array([3.0, 3.0, 3.0, 5.0, 5.0, 5.0])) @ q.T, dtype=jnp.float64
        )
        vec64 = jnp.asarray(rng.standard_normal(6), dtype=jnp.float64)

        def _dense(m: jax.Array, v: jax.Array) -> jax.Array:
            return dense_funm_sym_eigh(matrix=m, matfun=_shifted_log) @ v

        ref64 = np.asarray(_dense(mat64, vec64), dtype=np.float64)
        cond = float(mixed_condition_number(_dense, mat64, vec64))

        got64 = funm_lanczos_sym(
            matvec=lambda x: mat64 @ x, init_vec=vec64, num_matvecs=6, matfun=_shifted_log
        )
        assert_forward_error(
            got64,
            ref64,
            condition=max(cond, 1.0),
            what="funm_lanczos_sym log(x-2) on spectrum {3, 5}",
        )


def test_funm_arnoldi_singular_at_zero_symmetric_nonsymmetric_and_rotation() -> None:
    """``funm_arnoldi`` with ``jnp.linalg.inv`` stays exact at breakdown for sym, nonsym, rot."""
    from substrax.testing.accuracy import assert_forward_error

    with jax.enable_x64(True):
        # 1. Symmetric breakdown: A = 2I (breaks down at step 1, num_matvecs=4).
        sym_a = 2.0 * jnp.eye(4, dtype=jnp.float64)
        b_sym = jnp.asarray([1.0, -2.0, 0.5, 3.0], dtype=jnp.float64)
        ref_sym = np.asarray(jnp.linalg.solve(sym_a, b_sym), dtype=np.float64)
        got_sym = funm_arnoldi(
            matvec=lambda x: sym_a @ x,
            init_vec=b_sym,
            num_matvecs=4,
            dense_funm=jnp.linalg.inv,
        )
        assert_forward_error(
            got_sym, ref_sym, condition=1.0, what="funm_arnoldi inv on symmetric A=2I"
        )

        # 2. Non-symmetric breakdown: upper-triangular 2D invariant block [e_0, e_1].
        nonsym_a = jnp.asarray(
            [
                [3.0, 1.0, 0.0, 0.0],
                [0.0, 4.0, 0.0, 0.0],
                [0.0, 0.0, 5.0, 2.0],
                [0.0, 0.0, 0.0, 6.0],
            ],
            dtype=jnp.float64,
        )
        b_nonsym = jnp.asarray([1.0, 1.0, 0.0, 0.0], dtype=jnp.float64)
        ref_nonsym = np.asarray(jnp.linalg.solve(nonsym_a, b_nonsym), dtype=jnp.float64)
        got_nonsym = funm_arnoldi(
            matvec=lambda x: nonsym_a @ x,
            init_vec=b_nonsym,
            num_matvecs=4,
            dense_funm=jnp.linalg.inv,
        )
        cond_nonsym = float(np.linalg.cond(np.asarray(nonsym_a)))
        assert_forward_error(
            got_nonsym,
            ref_nonsym,
            condition=max(cond_nonsym, 1.0),
            what="funm_arnoldi inv on non-symmetric invariant subspace",
        )

        # 3. Rotation block-diagonal [[0, 1], [-1, 0]] repeated 3 times: breaks down at
        # dimension 2 with H[0, 0] == 0 (up to rounding), while A is orthogonal (kappa = 1).
        rot2 = jnp.asarray([[0.0, 1.0], [-1.0, 0.0]], dtype=jnp.float64)
        rot_a = jsp_linalg.block_diag(rot2, rot2, rot2)
        b_rot = jnp.asarray([1.0, -0.5, 0.25, 0.75, -1.2, 0.3], dtype=jnp.float64)
        ref_rot = np.asarray(jnp.linalg.solve(rot_a, b_rot), dtype=jnp.float64)
        got_rot = funm_arnoldi(
            matvec=lambda x: rot_a @ x,
            init_vec=b_rot,
            num_matvecs=6,
            dense_funm=jnp.linalg.inv,
        )
        assert_forward_error(
            got_rot,
            ref_rot,
            condition=1.0,
            what="funm_arnoldi inv on block-diagonal 2D rotation",
        )

        # Also verify jit and vmap for all three breakdown cases above.
        for label, mat, vec, ref, cond in (
            ("sym", sym_a, b_sym, ref_sym, 1.0),
            ("nonsym", nonsym_a, b_nonsym, ref_nonsym, max(cond_nonsym, 1.0)),
            ("rot", rot_a, b_rot, ref_rot, 1.0),
        ):
            fn = lambda v, m=mat: funm_arnoldi(
                matvec=lambda x: m @ x,
                init_vec=v,
                num_matvecs=m.shape[0],
                dense_funm=jnp.linalg.inv,
            )
            got_jit = jax.jit(fn)(vec)
            got_vmap = jax.jit(jax.vmap(fn))(jnp.stack([vec, 2.0 * vec]))
            assert_forward_error(
                got_jit, ref, condition=cond, what=f"funm_arnoldi inv jit[{label}]"
            )
            assert_forward_error(
                got_vmap[0], ref, condition=cond, what=f"funm_arnoldi inv vmap0[{label}]"
            )
            assert_forward_error(
                got_vmap[1], 2.0 * ref, condition=cond, what=f"funm_arnoldi inv vmap1[{label}]"
            )


def _denman_beavers_sqrt(matrix: jax.Array) -> jax.Array:
    """Matrix square root via Denman-Beavers iteration (pure JAX, jit/vmap safe)."""
    eye = jnp.eye(matrix.shape[0], dtype=matrix.dtype)

    def _step(_i: int, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y, z = carry
        return 0.5 * (y + jnp.linalg.inv(z)), 0.5 * (z + jnp.linalg.inv(y))

    y_final, _ = jax.lax.fori_loop(0, 20, _step, (matrix, eye))
    return y_final


def test_funm_arnoldi_nonsymmetric_mean_fill_when_h00_outside_domain() -> None:
    """Active diagonal mean stays in the eigenvalue convex hull even when H[0, 0] is outside."""
    from substrax.testing.accuracy import assert_forward_error

    with jax.enable_x64(True):
        # Block 1: [[-1, 3], [-2, 4]] has eigenvalues {1, 2}, H[0, 0] = -1, mean = 1.5.
        b1 = jnp.asarray([[-1.0, 3.0], [-2.0, 4.0]], dtype=jnp.float64)
        a1 = jsp_linalg.block_diag(b1, b1, b1)
        # Block 2: [[1, 3], [-2, 6]] = B1 + 2I has eigenvalues {3, 4}, H[0, 0] = 1, mean = 3.5.
        b2 = jnp.asarray([[1.0, 3.0], [-2.0, 6.0]], dtype=jnp.float64)
        a2 = jsp_linalg.block_diag(b2, b2, b2)
        e0 = jnp.zeros((6,), dtype=jnp.float64).at[0].set(1.0)

        # Exact closed forms from P = [[3, 1], [2, 1]], P^-1 = [[1, -1], [-2, 3]].
        log2 = float(np.log(2.0))
        sqrt2 = float(np.sqrt(2.0))
        ref_log = np.array([-2.0 * log2, -2.0 * log2, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ref_sqrt = np.array(
            [3.0 - 2.0 * sqrt2, 2.0 - 2.0 * sqrt2, 0.0, 0.0, 0.0, 0.0], dtype=np.float64
        )

        # Row 1: log on [[-1, 3], [-2, 4]] (eigenvalues 1, 2; H[0, 0] = -1).
        log_fn = dense_funm_schur(jnp.log)
        got_log = funm_arnoldi(
            matvec=lambda x: a1 @ x, init_vec=e0, num_matvecs=6, dense_funm=log_fn
        )
        got_log_jit = jax.jit(
            lambda v: funm_arnoldi(
                matvec=lambda x: a1 @ x, init_vec=v, num_matvecs=6, dense_funm=log_fn
            )
        )(e0)
        assert_forward_error(got_log, ref_log, condition=10.0, what="arnoldi log H00=-1 eager")
        assert_forward_error(got_log_jit, ref_log, condition=10.0, what="arnoldi log H00=-1 jit")

        # Row 2: Denman-Beavers sqrt on [[-1, 3], [-2, 4]] (eager, jit, vmap).
        sqrt_apply = lambda v: funm_arnoldi(
            matvec=lambda x: a1 @ x, init_vec=v, num_matvecs=6, dense_funm=_denman_beavers_sqrt
        )
        got_sqrt = sqrt_apply(e0)
        got_sqrt_jit = jax.jit(sqrt_apply)(e0)
        got_sqrt_vmap = jax.jit(jax.vmap(sqrt_apply))(jnp.stack([e0, 2.0 * e0]))
        assert_forward_error(got_sqrt, ref_sqrt, condition=10.0, what="arnoldi sqrt H00=-1 eager")
        assert_forward_error(got_sqrt_jit, ref_sqrt, condition=10.0, what="arnoldi sqrt H00=-1 jit")
        assert_forward_error(
            got_sqrt_vmap[0], ref_sqrt, condition=10.0, what="arnoldi sqrt H00=-1 vmap0"
        )
        assert_forward_error(
            got_sqrt_vmap[1], 2.0 * ref_sqrt, condition=10.0, what="arnoldi sqrt H00=-1 vmap1"
        )

        # Row 3: log(x - 2) on [[1, 3], [-2, 6]] (eigenvalues 3, 4; H[0, 0] = 1).
        shifted_log = dense_funm_schur(lambda z: jnp.log(z - 2.0))
        got_slog = funm_arnoldi(
            matvec=lambda x: a2 @ x, init_vec=e0, num_matvecs=6, dense_funm=shifted_log
        )
        got_slog_jit = jax.jit(
            lambda v: funm_arnoldi(
                matvec=lambda x: a2 @ x, init_vec=v, num_matvecs=6, dense_funm=shifted_log
            )
        )(e0)
        assert_forward_error(got_slog, ref_log, condition=10.0, what="arnoldi log(x-2) H00=1 eager")
        assert_forward_error(
            got_slog_jit, ref_log, condition=10.0, what="arnoldi log(x-2) H00=1 jit"
        )


def test_funm_zero_start_vector_returns_zeros_eager_and_jit() -> None:
    """``f(A) 0 = 0`` for singular functions under eager and jit; ``A v = 0`` with v != 0 stays undefined."""
    with jax.enable_x64(True):
        mat = jnp.diag(jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=jnp.float64))
        zeros = jnp.zeros((6,), dtype=jnp.float64)

        for matfun in (jnp.log, lambda x: 1.0 / x):
            fn = lambda v, f=matfun: funm_lanczos_sym(
                matvec=lambda x: mat @ x, init_vec=v, num_matvecs=6, matfun=f
            )
            eager_out = fn(zeros)
            jit_out = jax.jit(fn)(zeros)
            assert bool(jnp.all(eager_out == 0.0))
            assert bool(jnp.all(jit_out == 0.0))

        arnoldi_inv = lambda v: funm_arnoldi(
            matvec=lambda x: mat @ x, init_vec=v, num_matvecs=6, dense_funm=jnp.linalg.inv
        )
        assert bool(jnp.all(arnoldi_inv(zeros) == 0.0))
        assert bool(jnp.all(jax.jit(arnoldi_inv)(zeros) == 0.0))

        # Control: non-zero start vector with zero operator genuinely has eigenvalue 0 -> non-finite.
        nonzero = jnp.ones((6,), dtype=jnp.float64)
        zero_op_log = funm_lanczos_sym(
            matvec=jnp.zeros_like, init_vec=nonzero, num_matvecs=4, matfun=jnp.log
        )
        assert not bool(jnp.all(jnp.isfinite(zero_op_log)))
