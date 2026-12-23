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

    def test_second_order_rectangular_full_matrices_raises_not_implemented(self) -> None:
        """2nd-order ``safe_svd`` on rectangular ``full_matrices=True`` surfaces JAX's NotImplementedError."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(91)
            rect = jnp.asarray(rng.standard_normal((5, 3)), dtype=jnp.float64)
            direction = jnp.asarray(rng.standard_normal((5, 3)), dtype=jnp.float64)

            def _phi(t: jax.Array) -> jax.Array:
                return jnp.sum(safe_svd(rect + t * direction, full_matrices=True)[1] ** 2)

            with pytest.raises(NotImplementedError):
                jax.grad(jax.grad(_phi))(jnp.float64(0.0))


class TestFunmAndIcgs:
    """Verify ``safe_eigh``/``safe_svd`` HVPs, ``dense_funm_sym_eigh`` near-degeneracy, and ICGS2."""

    def test_safe_eigh_second_order_matches_2_tr_e2_on_distinct_and_is_loud_at_degeneracy(
        self,
    ) -> None:
        """2nd derivative of ``sum(w^2)`` matches ``2 tr(E^2)`` on distinct spectra and fails loudly at ``2I``."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(77)
            raw = rng.standard_normal((4, 4))
            direction = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)
            expected_d2 = float(2.0 * jnp.sum(direction * direction))

            distinct = jnp.diag(jnp.array([1.0, 2.0, 3.5, 5.0], dtype=jnp.float64))

            def _phi_distinct(t: jax.Array) -> jax.Array:
                return jnp.sum(safe_eigh(distinct + t * direction)[0] ** 2)

            d2_distinct = float(jax.grad(jax.grad(_phi_distinct))(jnp.float64(0.0)))
            np.testing.assert_allclose(d2_distinct, expected_d2, rtol=1e-12, atol=1e-12)

            # At repeated eigenvalues (2I), second-order eigh differentiation must fail loudly
            # (NaN) rather than silently dropping degenerate-block eigenvector rotations.
            base = 2.0 * jnp.eye(4, dtype=jnp.float64)

            def _phi_deg(t: jax.Array) -> jax.Array:
                return jnp.sum(safe_eigh(base + t * direction)[0] ** 2)

            d2_deg = jax.grad(jax.grad(_phi_deg))(jnp.float64(0.0))
            assert bool(jnp.isnan(d2_deg))

    def test_orthogonalize_icgs2_beats_single_pass_and_masks_inactive_rows(self) -> None:
        """Two-pass ICGS restores machine orthogonality on nearly collinear vectors and masks inactive rows."""
        with jax.enable_x64(True):
            # Orthonormal basis [q0, q1] with finite non-zero inactive rows (must be ignored).
            rng = np.random.default_rng(123)
            q_mat, _ = jnp.linalg.qr(jnp.asarray(rng.standard_normal((8, 3)), dtype=jnp.float64))
            basis = (
                jnp.zeros((4, 8), dtype=jnp.float64)
                .at[0]
                .set(q_mat[:, 0])
                .at[1]
                .set(q_mat[:, 1])
                .at[2]
                .set(q_mat[:, 2])
                .at[3]
                .set(jnp.ones(8, dtype=jnp.float64))
            )
            mask = jnp.array([True, True, False, False])

            # Nearly parallel to span{q0, q1}: heavy cancellation causes 1-pass CGS to lose
            # orthogonality (> 1e-8), while 2-pass ICGS restores machine orthogonality (< 1e-15).
            vec = q_mat[:, 0] + q_mat[:, 1] + 1e-10 * q_mat[:, 2]
            proj_one = basis[:2] @ vec
            resid_one = vec - proj_one @ basis[:2]
            orth_one = float(jnp.max(jnp.abs(basis[:2] @ resid_one)) / jnp.linalg.norm(resid_one))

            coeffs, resid = orthogonalize_icgs2(basis, vec, mask)
            assert bool(jnp.all(jnp.isfinite(coeffs))) and bool(jnp.all(jnp.isfinite(resid)))
            orth_two = float(jnp.max(jnp.abs(basis[:2] @ resid)) / jnp.linalg.norm(resid))
            assert orth_one > 1e-8
            assert orth_two < 1e-15
            assert float(coeffs[2]) == 0.0 and float(coeffs[3]) == 0.0
            # Inactive finite row q_mat[:, 2] must not have been projected out of resid.
            assert abs(float(jnp.dot(q_mat[:, 2], resid)) - 1e-10) < 1e-15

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

            # 2nd-order HVP at degenerate 2I must fail loudly (NaN), never finite-and-wrong.
            def _exp_obj(t: jax.Array) -> jax.Array:
                return jnp.sum(dense_funm_sym_eigh(matrix=base + t * tangent, matfun=jnp.exp) ** 2)

            d2_deg_funm = jax.grad(jax.grad(_exp_obj))(jnp.float64(0.0))
            assert bool(jnp.isnan(d2_deg_funm))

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
