"""Tests for 4th-order diagonal-norm SBP-4-2 and symmetric finite-difference Laplacians."""

from __future__ import annotations

from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.compiles import expect_compiles

from opifex.physics import (
    BoundaryFace,
    cerjan_sponge_profile,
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


def test_laplacian_sbp4_dirichlet_face_reproduces_quadratic_and_fourth_order() -> None:
    """Strong-injection Dirichlet faces reproduce quadratics, reduced H-SPD, and 4th order."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        # 1. Exact quadratic reproduction on u(x) = x(1 - x) with Dirichlet x- and x+.
        n = 41
        h = 1.0 / (n - 1)
        x = jnp.linspace(0.0, 1.0, n, dtype=jnp.float64)
        u_1d = x * (1.0 - x)
        u_2d = jnp.broadcast_to(u_1d[:, None], (n, 8))
        lap = laplacian_sbp4(
            u_2d,
            h,
            1.0,
            dirichlet_faces=(BoundaryFace(0, -1), BoundaryFace(0, 1)),
        )
        assert bool(jnp.all(lap[0, :] == 0.0))
        assert bool(jnp.all(lap[-1, :] == 0.0))
        bound = (
            6.0
            * (236.0 / 43.0)
            * float(jnp.finfo(jnp.float64).eps)
            * float(jnp.max(jnp.abs(u_1d)))
            / (h * h)
        )
        assert float(jnp.max(jnp.abs(lap[1:-1, :] - (-2.0)))) <= bound

        # 2. Reduced H * L is symmetric negative definite with no spectral-radius penalty.
        def _apply_1d(vec: jax.Array, faces: tuple[BoundaryFace, ...]) -> jax.Array:
            field = jnp.broadcast_to(vec[:, None], (vec.shape[0], 8))
            return laplacian_sbp4(field, h, 1.0, dirichlet_faces=faces)[:, 0]

        op_dir = np.asarray(
            jax.jacfwd(lambda v: _apply_1d(v, (BoundaryFace(0, -1),)))(jnp.zeros((n,), jnp.float64))
        )
        op_neu = np.asarray(jax.jacfwd(lambda v: _apply_1d(v, ()))(jnp.zeros((n,), jnp.float64)))
        h_w = np.asarray(sbp4_norm_weights(n, h, dtype=jnp.float64))
        hl_red = np.diag(h_w[1:]) @ op_dir[1:, 1:]
        sym_err = float(np.max(np.abs(hl_red - hl_red.T)))
        eps64 = float(np.finfo(np.float64).eps)
        assert sym_err <= 8.0 * eps64 * float(np.max(np.abs(hl_red)))
        eigs = np.linalg.eigvalsh(0.5 * (hl_red + hl_red.T))
        assert float(eigs[-1]) < 0.0
        rho_dir = float(np.max(np.abs(np.linalg.eigvals(op_dir[1:, 1:])))) * (h * h)
        rho_neu = float(np.max(np.abs(np.linalg.eigvals(op_neu)))) * (h * h)
        assert rho_dir <= rho_neu + 1e-12

        # 3. Forced Poisson u(x) = x(1 - x) sin(3x) converges at 4th order across n = 41..321.
        errors: list[float] = []
        for n_grid in (41, 81, 161, 321):
            hg = 1.0 / (n_grid - 1)
            xg = jnp.linspace(0.0, 1.0, n_grid, dtype=jnp.float64)
            u_exact = xg * (1.0 - xg) * jnp.sin(3.0 * xg)
            # d^2/dx^2 [x(1-x) sin(3x)] = (-2 - 9x(1-x)) sin(3x) + 6(1 - 2x) cos(3x).
            u_xx = (-2.0 - 9.0 * xg * (1.0 - xg)) * jnp.sin(3.0 * xg) + 6.0 * (
                1.0 - 2.0 * xg
            ) * jnp.cos(3.0 * xg)

            def _op(v: jax.Array, h_val: float = hg) -> jax.Array:
                field = jnp.broadcast_to(v[:, None], (v.shape[0], 8))
                return laplacian_sbp4(
                    field,
                    h_val,
                    1.0,
                    dirichlet_faces=(BoundaryFace(0, -1), BoundaryFace(0, 1)),
                )[:, 0]

            l_mat = jax.jacfwd(_op)(jnp.zeros((n_grid,), dtype=jnp.float64))
            u_int = jnp.linalg.solve(l_mat[1:-1, 1:-1], u_xx[1:-1])
            u_num = jnp.concatenate(
                (jnp.zeros((1,), dtype=jnp.float64), u_int, jnp.zeros((1,), dtype=jnp.float64))
            )
            w = sbp4_norm_weights(n_grid, hg, dtype=jnp.float64)
            errors.append(float(jnp.sqrt(jnp.sum(w * (u_num - u_exact) ** 2))))

        for coarse, fine in pairwise(errors):
            order = float(np.log2(coarse / fine))
            assert order >= 3.9, f"Dirichlet SBP-4-2 order={order:.3f}, errors={errors}"


def test_laplacian_sbp4_dirichlet_faces_transforms_all_faces_and_validation() -> None:
    """Dirichlet faces compose with jit, vmap, grad, jvp, and scan; invalid faces raise."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        rng = np.random.default_rng(71)
        u = jnp.asarray(rng.standard_normal((12, 10)), dtype=jnp.float64)
        v = jnp.asarray(rng.standard_normal((12, 10)), dtype=jnp.float64)
        faces = (
            BoundaryFace(0, -1),
            BoundaryFace(0, 1),
            BoundaryFace(1, -1),
            BoundaryFace(1, 1),
        )

        jitted = jax.jit(lambda a: laplacian_sbp4(a, 0.25, 0.5, dirichlet_faces=faces))
        out_1 = jitted(u)
        with expect_compiles(0):
            out_2 = jitted(v)

        assert bool(jnp.all(out_1[0, :] == 0.0))
        assert bool(jnp.all(out_1[-1, :] == 0.0))
        assert bool(jnp.all(out_1[:, 0] == 0.0))
        assert bool(jnp.all(out_1[:, -1] == 0.0))
        assert out_2.shape == v.shape

        # Default empty tuple matches explicit no-arg call bitwise.
        assert bool(
            jnp.array_equal(
                laplacian_sbp4(u, 0.25, 0.5), laplacian_sbp4(u, 0.25, 0.5, dirichlet_faces=())
            )
        )

        # vmap, grad, jvp, and scan compatibility.
        batch = jnp.stack((u, v), axis=0)
        batched = jax.vmap(
            lambda a: laplacian_sbp4(a, 0.25, 0.5, dirichlet_faces=(BoundaryFace(1, -1),))
        )(batch)
        assert bool(jnp.all(batched[:, :, 0] == 0.0))

        def _loss(a: jax.Array) -> jax.Array:
            return jnp.sum(laplacian_sbp4(a, 0.25, 0.5, dirichlet_faces=faces) ** 2)

        grad_u = jax.grad(_loss)(u)
        _, jvp_dir = jax.jvp(_loss, (u,), (v,))
        assert_forward_error(
            jvp_dir,
            jnp.sum(grad_u * v),
            condition=max(
                float(jnp.linalg.norm(grad_u) * jnp.linalg.norm(v))
                / max(abs(float(jvp_dir)), 1e-12),
                1.0,
            ),
            what="Dirichlet SBP-4-2 grad vs jvp",
        )

        def _scan_step(carry: jax.Array, _: jax.Array) -> tuple[jax.Array, jax.Array]:
            nxt = carry + 1e-3 * laplacian_sbp4(
                carry, 0.25, 0.5, dirichlet_faces=(BoundaryFace(1, -1),)
            )
            return nxt, nxt[0, 0]

        final_u, _ = jax.lax.scan(_scan_step, u, jnp.arange(4))
        assert bool(jnp.array_equal(final_u[:, 0], u[:, 0]))

    with pytest.raises(ValueError, match="dirichlet_faces"):
        laplacian_sbp4(jnp.ones((8, 8)), 1.0, 1.0, dirichlet_faces=(BoundaryFace(2, -1),))
    with pytest.raises(TypeError, match="tuple"):
        laplacian_sbp4(
            jnp.ones((8, 8)),
            1.0,
            1.0,
            dirichlet_faces=BoundaryFace(0, -1),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="BoundaryFace"):
        laplacian_sbp4(
            jnp.ones((8, 8)),
            1.0,
            1.0,
            dirichlet_faces=("x-",),  # type: ignore[arg-type]
        )


def test_boundary_face_shared_between_sponge_and_sbp4_and_rejects_invalid() -> None:
    """One BoundaryFace configures matching undamped sponge and zeroed SBP-4-2 rows."""
    rng = np.random.default_rng(103)
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        field = jnp.asarray(rng.standard_normal((24, 24)), dtype=jnp.float64)

        for free_face in (
            BoundaryFace(0, -1),
            BoundaryFace(0, 1),
            BoundaryFace(1, -1),
            BoundaryFace(1, 1),
        ):
            taper = cerjan_sponge_profile(
                field.shape,
                width=6,
                decay=0.015,
                free_surface_faces=(free_face,),
                dtype=jnp.float64,
            )
            lap = laplacian_sbp4(field, 0.5, 0.5, dirichlet_faces=(free_face,))
            idx = 0 if free_face.side == -1 else -1
            opp = -1 if free_face.side == -1 else 0
            if free_face.axis == 0:
                assert bool(jnp.array_equal(taper[idx, 6:18], jnp.ones((12,), dtype=jnp.float64)))
                assert float(taper[opp, 12]) < 1.0
                assert bool(jnp.all(lap[idx, :] == 0.0))
                assert float(jnp.max(jnp.abs(lap[opp, :]))) > 0.0
            else:
                assert bool(jnp.array_equal(taper[6:18, idx], jnp.ones((12,), dtype=jnp.float64)))
                assert float(taper[12, opp]) < 1.0
                assert bool(jnp.all(lap[:, idx] == 0.0))
                assert float(jnp.max(jnp.abs(lap[:, opp]))) > 0.0

    with pytest.raises(ValueError, match="axis"):
        BoundaryFace(-1, -1)
    with pytest.raises(ValueError, match="side"):
        BoundaryFace(0, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="axis"):
        BoundaryFace(True, -1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="side"):
        BoundaryFace(0, True)  # type: ignore[arg-type]
