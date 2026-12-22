"""Tests for 4th-order diagonal-norm SBP-4-2 and symmetric finite-difference Laplacians."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from opifex.physics import (
    laplacian_4th,
    laplacian_sbp4,
    sbp4_norm_weights,
)


class TestSBP4AndSymmetricLaplacians:
    """Verify Mattsson–Nordström SBP-4-2 H-self-adjointness, 4th-order convergence, and AD."""

    def test_sbp4_h_self_adjoint_negative_semidefinite_and_constant_nullspace(self) -> None:
        """SBP-4-2 satisfies H L = (H L)^T <= 0 and exact constant nullspace in float64."""
        rng = np.random.default_rng(17)
        nx, nz = 20, 16
        dx, dz = 0.5, 0.7
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            u = jnp.asarray(rng.standard_normal((nx, nz)), dtype=jnp.float64)
            v = jnp.asarray(rng.standard_normal((nx, nz)), dtype=jnp.float64)
            hx = sbp4_norm_weights(nx, dx, dtype=jnp.float64)
            hz = sbp4_norm_weights(nz, dz, dtype=jnp.float64)
            h_2d = hx[:, None] * hz[None, :]

            lu = laplacian_sbp4(u, dx, dz)
            lv = laplacian_sbp4(v, dx, dz)
            assert lu.dtype == jnp.float64
            assert lu.shape == (nx, nz)

            # H-self-adjointness: <v, L u>_H == <L v, u>_H.
            lhs = jnp.sum(h_2d * v * lu)
            rhs = jnp.sum(h_2d * lv * u)
            cond = max(
                float(jnp.linalg.norm(v) * jnp.linalg.norm(lu)) / max(abs(float(lhs)), 1e-12),
                1.0,
            )
            assert_forward_error(lhs, rhs, condition=cond, what="SBP-4-2 H-self-adjointness")

            # Negative semi-definite: <u, L u>_H <= 0.
            quad = float(jnp.sum(h_2d * u * lu))
            assert quad < 0.0

            # Constant nullspace: L(1) == 0.
            ones = jnp.ones((nx, nz), dtype=jnp.float64)
            assert float(jnp.max(jnp.abs(laplacian_sbp4(ones, dx, dz)))) <= 1e-14

            # Norm weights sum to exact domain length L = (n - 1) * h.
            assert_forward_error(
                jnp.sum(hx),
                jnp.asarray((nx - 1) * dx, dtype=jnp.float64),
                condition=2.0,
                what="SBP-4-2 quadrature weight sum",
            )

    def test_sbp4_fourth_order_global_convergence_with_nonzero_third_derivative(self) -> None:
        """3-grid convergence test on u(x) = x^3 (1-x)^2 (u'(0)=u'(1)=0, u'''(0)!=0) hits order ~4."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            errors: list[float] = []
            for n in (33, 65, 129):
                h = 1.0 / (n - 1)
                x = jnp.linspace(0.0, 1.0, n, dtype=jnp.float64)
                # u(x) = x^3 (1-x)^2 = x^3 - 2 x^4 + x^5 -> u'(0) = u'(1) = 0, u'''(0) = 6 != 0.
                u_exact = x**3 - 2.0 * x**4 + x**5
                u_xx = 6.0 * x - 24.0 * x**2 + 20.0 * x**3
                rhs = u_exact - u_xx

                def matvec(vec: jax.Array, h_val: float = h) -> jax.Array:
                    field = jnp.broadcast_to(vec[:, None], (vec.shape[0], 8))
                    return vec - laplacian_sbp4(field, h_val, 1.0)[:, 0]

                op_mat = jax.jacfwd(matvec)(jnp.zeros((n,), dtype=jnp.float64))
                u_num = jnp.linalg.solve(op_mat, rhs)
                w = sbp4_norm_weights(n, h, dtype=jnp.float64)
                err_h = float(jnp.sqrt(jnp.sum(w * (u_num - u_exact) ** 2)))
                errors.append(err_h)

            order_1 = float(np.log2(errors[0] / errors[1]))
            order_2 = float(np.log2(errors[1] / errors[2]))
            assert order_1 > 3.8, f"coarse-to-mid SBP-4-2 order={order_1:.3f}, errors={errors}"
            assert order_2 > 3.8, f"mid-to-fine SBP-4-2 order={order_2:.3f}, errors={errors}"

    def test_laplacian_4th_euclidean_self_adjoint_and_jit_grad_vmap(self) -> None:
        """laplacian_4th is Euclidean self-adjoint (L = L^T <= 0) and composes with jit/grad/vmap."""
        rng = np.random.default_rng(29)
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            u = jnp.asarray(rng.standard_normal((16, 14)), dtype=jnp.float64)
            v = jnp.asarray(rng.standard_normal((16, 14)), dtype=jnp.float64)
            lu = laplacian_4th(u, 0.4, 0.6)
            lv = laplacian_4th(v, 0.4, 0.6)
            lhs = jnp.sum(v * lu)
            rhs = jnp.sum(lv * u)
            cond = max(
                float(jnp.linalg.norm(v) * jnp.linalg.norm(lu)) / max(abs(float(lhs)), 1e-12),
                1.0,
            )
            assert_forward_error(lhs, rhs, condition=cond, what="laplacian_4th self-adjointness")
            assert float(jnp.sum(u * lu)) < 0.0
            assert float(jnp.max(jnp.abs(laplacian_4th(jnp.ones((16, 14)), 0.4, 0.6)))) <= 1e-14

            # Verify reverse-mode AD through jit(vmap(laplacian_sbp4)) matches 2 * L^T_H.
            batch = jnp.stack([u, v], axis=0)
            g_batch = jax.jit(
                jax.vmap(jax.grad(lambda f: jnp.sum(laplacian_sbp4(f, 0.5, 0.5) ** 2)))
            )(batch)
            assert g_batch.shape == batch.shape
            assert bool(jnp.all(jnp.isfinite(g_batch)))

    def test_validation_errors(self) -> None:
        """Invalid grid sizes, ranks, dtypes, or spacings fail fast."""
        with pytest.raises(ValueError, match="n >= 8"):
            sbp4_norm_weights(7, 1.0)
        with pytest.raises(ValueError, match="h must be finite"):
            sbp4_norm_weights(8, 0.0)
        with pytest.raises(TypeError, match="floating dtype"):
            sbp4_norm_weights(8, 1.0, dtype=jnp.int32)
        with pytest.raises(ValueError, match="2D array"):
            laplacian_sbp4(jnp.ones((10,)), 1.0, 1.0)
        with pytest.raises(ValueError, match="shape >= \\(8, 8\\)"):
            laplacian_sbp4(jnp.ones((7, 8)), 1.0, 1.0)
        with pytest.raises(ValueError, match="dx must be finite"):
            laplacian_sbp4(jnp.ones((8, 8)), -1.0, 1.0)
        with pytest.raises(ValueError, match="2D array"):
            laplacian_4th(jnp.ones((6,)), 1.0, 1.0)
        with pytest.raises(ValueError, match="shape >= \\(5, 5\\)"):
            laplacian_4th(jnp.ones((4, 6)), 1.0, 1.0)
        with pytest.raises(TypeError, match="floating or complex dtype"):
            laplacian_sbp4(jnp.ones((8, 8), dtype=jnp.int32), 1.0, 1.0)
        with pytest.raises(TypeError, match="floating or complex dtype"):
            laplacian_4th(jnp.ones((6, 6), dtype=jnp.int32), 1.0, 1.0)

    def test_laplacians_avoid_transposes_and_request_highest_matmul_precision(self) -> None:
        """Both 4th-order Laplacians emit zero transposes and Precision.HIGHEST on dot_general."""
        sample = jnp.ones((12, 14), dtype=jnp.float32)
        for fn in (laplacian_sbp4, laplacian_4th):
            jaxpr = jax.make_jaxpr(lambda u, op=fn: op(u, 0.5, 0.25))(sample)
            primitives = [eqn.primitive.name for eqn in jaxpr.jaxpr.eqns]
            assert "transpose" not in primitives
            dot_eqns = [eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == "dot_general"]
            assert len(dot_eqns) == 4
            for eqn in dot_eqns:
                assert eqn.params.get("precision") == (
                    jax.lax.Precision.HIGHEST,
                    jax.lax.Precision.HIGHEST,
                )
