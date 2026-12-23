"""Tests for degeneracy-safe linear algebra primitives in ``opifex.linalg``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from substrax.testing.accuracy import assert_forward_error

from opifex.linalg import safe_eigh, safe_svd, spd_inv_sqrt, spd_sqrt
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


class TestSpdRootsAndFunm:
    """Verify arbitrary-order degenerate AD for ``spd_sqrt``, ``spd_inv_sqrt``, and ``dense_funm_sym_eigh``."""

    @pytest.mark.parametrize("dim", [4, 5])
    def test_spd_sqrt_and_inv_sqrt_high_order_degenerate_taylor_exact(self, dim: int) -> None:
        """1st-, 2nd-, and 3rd-order derivatives at ``c * I`` match analytic Taylor coefficients."""
        with jax.enable_x64(True):
            rng = np.random.default_rng(100 + dim)
            raw = rng.standard_normal((dim, dim))
            direction = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)
            probe_raw = rng.standard_normal((dim, dim))
            probe = jnp.asarray(0.5 * (probe_raw + probe_raw.T), dtype=jnp.float64)
            c = 4.0
            base = c * jnp.eye(dim, dtype=jnp.float64)

            def sqrt_scalar(t: jax.Array) -> jax.Array:
                return jnp.sum(spd_sqrt(base + t * direction) * probe)

            def inv_sqrt_scalar(t: jax.Array) -> jax.Array:
                return jnp.sum(spd_inv_sqrt(base + t * direction) * probe)

            # Analytic Taylor series of (c I + t H)^p at t=0:
            # d^k/dt^k = p (p-1) ... (p-k+1) * c^(p-k) * H^k.
            d2 = direction @ direction
            d3 = d2 @ direction
            for fn, p in ((sqrt_scalar, 0.5), (inv_sqrt_scalar, -0.5)):
                g1 = jax.grad(fn)(jnp.asarray(0.0, dtype=jnp.float64))
                g2 = jax.grad(jax.grad(fn))(jnp.asarray(0.0, dtype=jnp.float64))
                g3 = jax.grad(jax.grad(jax.grad(fn)))(jnp.asarray(0.0, dtype=jnp.float64))

                ref1 = p * (c ** (p - 1.0)) * jnp.sum(direction * probe)
                ref2 = p * (p - 1.0) * (c ** (p - 2.0)) * jnp.sum(d2 * probe)
                ref3 = p * (p - 1.0) * (p - 2.0) * (c ** (p - 3.0)) * jnp.sum(d3 * probe)

                assert_forward_error(g1, ref1, condition=10.0, what=f"order-1 p={p} dim={dim}")
                assert_forward_error(g2, ref2, condition=25.0, what=f"order-2 p={p} dim={dim}")
                assert_forward_error(g3, ref3, condition=50.0, what=f"order-3 p={p} dim={dim}")

            # Batched leading dimension matches vmap.
            batch = jnp.stack([base, base + 0.2 * direction], axis=0)
            batched_sqrt = jax.jit(spd_sqrt)(batch)
            vmapped_sqrt = jax.vmap(spd_sqrt)(batch)
            assert_forward_error(batched_sqrt, vmapped_sqrt, condition=1.0, what="batched spd_sqrt")

            batched_inv = jax.jit(spd_inv_sqrt)(batch)
            vmapped_inv = jax.vmap(spd_inv_sqrt)(batch)
            assert_forward_error(
                batched_inv, vmapped_inv, condition=1.0, what="batched spd_inv_sqrt"
            )

    def test_dense_funm_sym_eigh_exact_degenerate_jvp_and_finite_second_order(self) -> None:
        """Daleckii-Krein divided-difference JVP is exact on ``2 * I`` and finite at 2nd order."""
        with jax.enable_x64(True):
            lam = 2.0
            base = lam * jnp.eye(4, dtype=jnp.float64)
            rng = np.random.default_rng(42)
            raw = rng.standard_normal((4, 4))
            tangent = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)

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

                # 2nd-order scalar derivative on degenerate input must remain finite (no NaN).
                d2 = jax.grad(
                    jax.grad(
                        lambda t, fn=matfun: jnp.sum(
                            dense_funm_sym_eigh(matrix=base + t * tangent, matfun=fn) ** 2
                        )
                    )
                )(jnp.asarray(0.0, dtype=jnp.float64))
                assert bool(jnp.isfinite(d2))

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
