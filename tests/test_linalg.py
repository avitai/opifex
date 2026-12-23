"""Tests for degeneracy-safe linear algebra primitives in ``opifex.linalg``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from substrax.testing.accuracy import assert_forward_error

from opifex.linalg import orthogonalize_icgs2, safe_eigh, safe_svd
from opifex.uncertainty.linalg.funm import dense_funm_sym_eigh
from opifex.uncertainty.scientific._specialised import dense_output_sample


class TestSafeEigh:
    """Verify ``safe_eigh`` matches ``jnp.linalg.eigh`` and stays finite on degeneracies."""

    def test_non_degenerate_real_and_complex_match_check_grads(self) -> None:
        """Forward and reverse derivatives match finite differences on distinct spectra."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(7)
            raw = rng.standard_normal((4, 4))
            sym = jnp.asarray(
                0.5 * (raw + raw.T) + np.diag([1.0, 2.5, 4.0, 6.0]), dtype=jnp.float64
            )

            def real_obj(mat: jax.Array) -> jax.Array:
                w, v = safe_eigh(mat)
                return jnp.sum(w**2) + jnp.sum((v @ jnp.diag(w) @ v.T) ** 2)

            check_grads(real_obj, (sym,), order=1, modes=["fwd", "rev"])

            imag_raw = rng.standard_normal((3, 3))
            herm = jnp.asarray(
                0.5 * (raw[:3, :3] + raw[:3, :3].T)
                + 1j * 0.5 * (imag_raw - imag_raw.T)
                + np.diag([1.0, 3.0, 5.5]),
                dtype=jnp.complex128,
            )
            w_ref, _ = jnp.linalg.eigh(herm)
            w_got, v_got = safe_eigh(herm)
            assert_forward_error(w_got, w_ref, condition=1.0, what="complex safe_eigh eigenvalues")
            rebuilt_herm = v_got @ (w_got[:, None] * jnp.conj(v_got.T))
            herm_cond = float(np.linalg.cond(np.asarray(herm)))
            assert_forward_error(
                jnp.real(rebuilt_herm),
                jnp.real(herm),
                condition=herm_cond,
                what="complex safe_eigh reconstruction (real)",
            )
            assert_forward_error(
                jnp.imag(rebuilt_herm),
                jnp.imag(herm),
                condition=herm_cond,
                what="complex safe_eigh reconstruction (imag)",
            )

            def herm_obj(mat: jax.Array) -> jax.Array:
                w, v = safe_eigh(mat)
                rebuilt = v @ (w[:, None] * jnp.conj(v.T))
                return jnp.real(jnp.sum(w**2) + jnp.sum(rebuilt * jnp.conj(rebuilt)))

            g_herm = jax.jit(jax.grad(herm_obj))(herm)
            assert bool(jnp.all(jnp.isfinite(g_herm)))

    def test_degenerate_real_and_complex_gradients_are_finite_and_vmap_clean(self) -> None:
        """Repeated eigenvalues produce finite JVP/VJP under jit and vmap."""
        with jax.enable_x64(True):
            eye4 = 2.0 * jnp.eye(4, dtype=jnp.float64)
            grad_eye = jax.jit(
                jax.grad(lambda m: jnp.sum(safe_eigh(m)[0]) + jnp.sum(safe_eigh(m)[1] ** 2))
            )(eye4)
            assert bool(jnp.all(jnp.isfinite(grad_eye)))

            batch = jnp.stack([eye4, jnp.diag(jnp.array([1.0, 1.0, 3.0, 3.0], dtype=jnp.float64))])
            w_b, v_b = jax.jit(safe_eigh)(batch)
            assert w_b.shape == (2, 4)
            assert v_b.shape == (2, 4, 4)
            g_vmap = jax.vmap(jax.grad(lambda m: jnp.sum(safe_eigh(m)[1] ** 2)))(batch)
            assert bool(jnp.all(jnp.isfinite(g_vmap)))

            herm_deg = 3.0 * jnp.eye(3, dtype=jnp.complex128)
            g_herm_deg = jax.grad(
                lambda m: jnp.real(
                    jnp.sum(safe_eigh(m)[0]) + jnp.sum(jnp.abs(safe_eigh(m)[1]) ** 2)
                )
            )(herm_deg)
            assert bool(jnp.all(jnp.isfinite(g_herm_deg)))


class TestSafeSvd:
    """Verify ``safe_svd`` on square, tall, wide, full/reduced, degenerate, and rank-deficient matrices."""

    @pytest.mark.parametrize(("rows", "cols"), [(3, 3), (5, 3), (3, 5)])
    @pytest.mark.parametrize("full_matrices", [False, True])
    def test_distinct_singular_values_match_check_grads(
        self, rows: int, cols: int, full_matrices: bool
    ) -> None:
        """Forward and reverse modes match finite differences across all shapes."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(17 + rows * 10 + cols)
            mat = jnp.asarray(rng.standard_normal((rows, cols)), dtype=jnp.float64)

            def obj(x: jax.Array) -> jax.Array:
                u, s, vh = safe_svd(x, full_matrices=full_matrices)
                k = min(rows, cols)
                rebuilt = (u[:, :k] * s[None, :]) @ vh[:k, :]
                # Gauge-invariant rank-1 projectors test non-trivial singular-vector derivatives.
                p_u0 = jnp.outer(u[:, 0], u[:, 0])
                p_v0 = jnp.outer(vh[0, :], vh[0, :])
                w_u = jnp.arange(1.0, rows + 1.0, dtype=jnp.float64)
                w_v = jnp.arange(1.0, cols + 1.0, dtype=jnp.float64)
                proj_full = jnp.sum((u @ u.T) ** 2) + jnp.sum((vh.T @ vh) ** 2)
                return (
                    jnp.sum(s**2)
                    + jnp.sum(rebuilt**2)
                    + jnp.sum((p_u0 * w_u[:, None]) ** 2)
                    + jnp.sum((p_v0 * w_v[:, None]) ** 2)
                    + 0.1 * proj_full
                )

            check_grads(obj, (mat,), order=1, modes=["fwd", "rev"])

    @pytest.mark.parametrize(("rows", "cols"), [(4, 4), (5, 3), (3, 5)])
    @pytest.mark.parametrize("full_matrices", [False, True])
    def test_repeated_and_zero_singular_values_have_finite_derivatives(
        self, rows: int, cols: int, full_matrices: bool
    ) -> None:
        """Degenerate and rank-deficient matrices yield finite JVP and VJP under jit/vmap."""
        with jax.enable_x64(True):
            eye_rect = jnp.eye(rows, cols, dtype=jnp.float64)
            zeros = jnp.zeros((rows, cols), dtype=jnp.float64)
            rank_one = jnp.outer(
                jnp.arange(1.0, rows + 1.0, dtype=jnp.float64),
                jnp.arange(1.0, cols + 1.0, dtype=jnp.float64),
            )
            batch = jnp.stack([eye_rect, zeros, rank_one], axis=0)

            def loss(x: jax.Array) -> jax.Array:
                u, s, vh = safe_svd(x, full_matrices=full_matrices)
                return jnp.sum(s) + jnp.sum(u**2) + jnp.sum(vh**2)

            grads = jax.jit(jax.vmap(jax.grad(loss)))(batch)
            assert bool(jnp.all(jnp.isfinite(grads)))

            tangent = jnp.ones_like(eye_rect)
            primals, tangents = jax.jvp(
                lambda x: safe_svd(x, full_matrices=full_matrices), (eye_rect,), (tangent,)
            )
            assert all(bool(jnp.all(jnp.isfinite(t))) for t in tangents)
            assert primals[1].shape == (min(rows, cols),)


class TestFunmAndIcgs:
    """Verify ``safe_eigh``/``safe_svd`` HVPs, ``dense_funm_sym_eigh`` near-degeneracy, and ICGS2."""

    def test_safe_eigh_and_safe_svd_second_order_hvps_have_zero_nans_at_degeneracy(self) -> None:
        """Recursive safe_eigh/safe_svd JVPs keep second-order HVPs finite at ``2 * I``."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(77)
            raw = rng.standard_normal((4, 4))
            tangent = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)
            base = 2.0 * jnp.eye(4, dtype=jnp.float64)

            def grad_eigh(m: jax.Array) -> jax.Array:
                return jax.grad(
                    lambda x: jnp.sum(safe_eigh(x)[0] ** 2) + jnp.sum(safe_eigh(x)[1] ** 2)
                )(m)

            _, hvp_eigh = jax.jvp(grad_eigh, (base,), (tangent,))
            assert bool(jnp.all(jnp.isfinite(hvp_eigh)))

            def grad_svd(m: jax.Array) -> jax.Array:
                def _loss(x: jax.Array) -> jax.Array:
                    u, s, vh = safe_svd(x, full_matrices=True)
                    return jnp.sum(s**2) + jnp.sum(u**2) + jnp.sum(vh**2)

                return jax.grad(_loss)(m)

            _, hvp_svd = jax.jvp(grad_svd, (base,), (tangent,))
            assert bool(jnp.all(jnp.isfinite(hvp_svd)))

    def test_dense_funm_sym_eigh_near_degenerate_accuracy_matches_expm_frechet(self) -> None:
        """Optimal ``eps^(1/3)`` midpoint switching keeps 1st-order Loewner error tiny near degeneracy."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(42)
            raw = rng.standard_normal((4, 4))
            tangent = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)
            # Test across exact degeneracy (0) and gaps bracketing eps^(1/3) ~ 6e-6.
            for gap in (0.0, 1e-14, 1e-10, 1e-6, 1e-4):
                base = jnp.diag(jnp.array([2.0, 2.0 + gap, 3.5, 5.0], dtype=jnp.float64))
                _, jvp_got = jax.jvp(
                    lambda m: dense_funm_sym_eigh(matrix=m, matfun=jnp.exp), (base,), (tangent,)
                )
                _, jvp_ref = jax.jvp(jax.scipy.linalg.expm, (base,), (tangent,))
                rel_err = float(jnp.linalg.norm(jvp_got - jvp_ref) / jnp.linalg.norm(jvp_ref))
                assert rel_err < 1e-10

    def test_orthogonalize_icgs2_achieves_machine_orthogonality(self) -> None:
        """Two-pass ICGS restores orthogonality even on nearly collinear vectors."""
        with jax.enable_x64(True):
            basis = jnp.zeros((4, 6), dtype=jnp.float64).at[0, 0].set(1.0).at[1, 1].set(1.0)
            mask = jnp.array([True, True, False, False])
            vec = jnp.array([1.0, 1.0, 1e-7, 2e-7, 0.0, 0.0], dtype=jnp.float64)
            coeffs, resid = orthogonalize_icgs2(basis, vec, mask)
            assert float(jnp.max(jnp.abs(basis[:2] @ resid))) < 1e-15
            np.testing.assert_allclose(np.asarray(coeffs[:2]), [1.0, 1.0], atol=1e-15)
            assert float(coeffs[2]) == 0.0 and float(coeffs[3]) == 0.0

    def test_dense_funm_sym_eigh_exact_degenerate_jvp_and_second_order_distinct(self) -> None:
        """Daleckii-Krein JVP is exact on ``2 * I`` (1st order) and matches 2nd-order on distinct spectra."""
        with jax.enable_x64(True):
            lam = 2.0
            base = lam * jnp.eye(4, dtype=jnp.float64)
            rng = np.random.default_rng(42)
            raw = rng.standard_normal((4, 4))
            tangent = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)
            distinct = jnp.diag(jnp.array([1.0, 2.0, 3.5, 5.0], dtype=jnp.float64)) + 0.1 * tangent

            for matfun, deriv_at_lam in (
                (jnp.exp, float(np.exp(lam))),
                (jnp.log, 1.0 / lam),
                (jnp.sqrt, 0.5 / float(np.sqrt(lam))),
            ):
                primal, jvp_out = jax.jvp(
                    lambda m, fn=matfun: dense_funm_sym_eigh(matrix=m, matfun=fn),
                    (base,),
                    (tangent,),
                )
                assert_forward_error(
                    primal,
                    matfun(jnp.asarray(lam, dtype=jnp.float64)) * jnp.eye(4, dtype=jnp.float64),
                    condition=1.0,
                    what="dense_funm primal",
                )
                assert_forward_error(
                    jvp_out,
                    deriv_at_lam * tangent,
                    condition=2.0,
                    what="dense_funm degenerate Daleckii-Krein JVP",
                )
                check_grads(
                    lambda m, fn=matfun: jnp.sum(dense_funm_sym_eigh(matrix=m, matfun=fn) ** 2),
                    (distinct,),
                    order=2,
                    modes=["fwd", "rev"],
                )

    def test_dense_output_sample_singular_covariance_has_finite_gradient(self) -> None:
        """Singular covariance with zero eigenvalues has finite gradient through ``dense_output_sample``."""
        with jax.enable_x64(True):
            mean = jnp.zeros((3,), dtype=jnp.float64)
            # Rank-1 PSD covariance with a 2-fold zero eigenvalue.
            v = jnp.array([1.0, 2.0, -1.0], dtype=jnp.float64)
            cov = jnp.outer(v, v)
            key = jax.random.key(0)

            grad_cov = jax.jit(
                jax.grad(lambda c: jnp.sum(dense_output_sample(mean=mean, cov=c, key=key) ** 2))
            )(cov)
            assert bool(jnp.all(jnp.isfinite(grad_cov)))
