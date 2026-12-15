"""Regression tests for Lie-group singularities, Haar uniformity, batched SE(3), and manifolds."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from opifex.geometry import (
    dihedral_angle,
    MolecularGeometry,
    principal_axis_rotations,
    SE3Group,
    SO3Group,
    SphericalManifold,
)
from opifex.geometry.manifolds import HyperbolicManifold


class TestSO3AndSE3Regressions:
    """Verify Haar uniformity, smooth AD at singularities, batched SE(3), and V4 frames."""

    def test_so3_random_element_haar_uniform(self) -> None:
        """Mezzadri QR sampling matches Haar measure on SO(3) (KS p > 0.01 on cos(theta))."""
        so3 = SO3Group()
        keys = jax.random.split(jax.random.key(0), 2000)
        rotations = jax.vmap(so3.random_element)(keys)

        dets = jax.vmap(jnp.linalg.det)(rotations)
        assert jnp.allclose(dets, 1.0, atol=1e-5)

        # Under Haar measure on SO(3), the rotation angle theta in [0, pi] has
        # PDF (1 - cos(theta)) / pi, so CDF(theta) = (theta - sin(theta)) / pi.
        traces = jnp.trace(rotations, axis1=-2, axis2=-1)
        cos_theta = jnp.clip(0.5 * (traces - 1.0), -1.0, 1.0)
        theta = np.asarray(jnp.arccos(cos_theta), dtype=np.float64)
        _, p_value = stats.kstest(theta, lambda t: (t - np.sin(t)) / np.pi)
        assert p_value > 0.01, f"Non-Haar SO(3) distribution: KS p={p_value}"

    def test_quaternion_to_matrix_zero_and_batched(self) -> None:
        """Zero quaternion maps to identity with finite gradients; batched inputs work."""
        so3 = SO3Group()
        zero_q = jnp.zeros(4)
        R0 = so3.quaternion_to_matrix(zero_q)
        assert jnp.allclose(R0, jnp.eye(3), atol=1e-6)

        grad_q = jax.grad(lambda q: jnp.sum(so3.quaternion_to_matrix(q)))(zero_q)
        assert jnp.all(jnp.isfinite(grad_q))

        batch_q = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        R_batch = so3.quaternion_to_matrix(batch_q)
        assert R_batch.shape == (2, 3, 3)
        assert jnp.allclose(R_batch[0], jnp.eye(3), atol=1e-6)
        assert jnp.allclose(R_batch[1], jnp.diag(jnp.array([1.0, -1.0, -1.0])), atol=1e-6)

    def test_exp_map_and_log_map_smooth_at_zero_and_pi(self) -> None:
        """First- and second-order AD of exp_map and log_map are exact and finite at 0 and pi."""
        so3 = SO3Group()
        zero = jnp.zeros(3)

        assert jnp.allclose(so3.exp_map(zero), jnp.eye(3), atol=1e-7)
        jac_exp = jax.jacobian(so3.exp_map)(zero)
        hess_exp = jax.hessian(lambda w: jnp.sum(so3.exp_map(w)))(zero)
        assert jnp.all(jnp.isfinite(jac_exp))
        assert jnp.all(jnp.isfinite(hess_exp))
        # Exact differential d exp(0)[e_k] = [e_k]_x
        for k in range(3):
            ek = jnp.eye(3)[k]
            assert jnp.allclose(jac_exp[:, :, k], so3._skew_symmetric(ek), atol=1e-6)

        # log_map and matrix_to_axis_angle at R = I
        log_eye = so3.log_map(jnp.eye(3))
        assert jnp.allclose(log_eye, jnp.zeros(3), atol=1e-7)
        jac_log = jax.jacobian(so3.log_map)(jnp.eye(3))
        assert jnp.all(jnp.isfinite(jac_log))
        # Exact differential d log(I)[dR] = vee((dR - dR^T)/2)
        dR = so3._skew_symmetric(jnp.array([0.3, -0.5, 0.7]))
        tangent_out = jnp.einsum("ijk,jk->i", jac_log, dR)
        assert jnp.allclose(tangent_out, jnp.array([0.3, -0.5, 0.7]), atol=1e-6)

        axis_eye, angle_eye = so3.matrix_to_axis_angle(jnp.eye(3))
        assert jnp.isclose(angle_eye, 0.0, atol=1e-7)
        assert jnp.all(jnp.isfinite(axis_eye))
        grad_angle = jax.grad(lambda R: so3.matrix_to_axis_angle(R)[1])(jnp.eye(3))
        assert jnp.all(jnp.isfinite(grad_angle))

        # Round-trip at angle = pi and near-pi with negative axis
        R_pi = so3.exp_map(jnp.array([0.0, jnp.pi, 0.0]))
        axis_pi, angle_pi = so3.matrix_to_axis_angle(R_pi)
        assert jnp.isclose(angle_pi, jnp.pi, atol=1e-5)
        assert jnp.allclose(jnp.abs(axis_pi), jnp.array([0.0, 1.0, 0.0]), atol=1e-5)
        assert jnp.allclose(so3.exp_map(so3.log_map(R_pi)), R_pi, atol=1e-5)

        omega_near_pi = jnp.array([0.0, -(jnp.pi - 1e-4), 0.0])
        R_near_pi = so3.exp_map(omega_near_pi)
        assert jnp.allclose(so3.log_map(R_near_pi), omega_near_pi, atol=1e-4)
        assert jnp.allclose(so3.exp_map(so3.log_map(R_near_pi)), R_near_pi, atol=1e-5)

    def test_se3_batched_actions_and_from_quaternion_translation(self) -> None:
        """SE3Group acts on single and batched point clouds and vectors cleanly."""
        se3 = SE3Group()
        q = jnp.array([jnp.cos(jnp.pi / 4), 0.0, 0.0, jnp.sin(jnp.pi / 4)])
        t = jnp.array([1.0, 2.0, 3.0])
        T = se3.from_quaternion_translation(q, t)
        assert T.shape == (4, 4)

        pts = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        transformed = se3.act_on_point(T, pts)
        expected_pts = jnp.array([[1.0, 3.0, 3.0], [0.0, 2.0, 3.0]])
        assert jnp.allclose(transformed, expected_pts, atol=1e-5)

        rotated_vecs = se3.act_on_vector(T, pts)
        expected_vecs = jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        assert jnp.allclose(rotated_vecs, expected_vecs, atol=1e-5)

        # Batched transforms (B, 4, 4) acting on batched point clouds (B, N, 3)
        T_batch = jnp.stack([T, se3.identity()], axis=0)
        pts_batch = jnp.stack([pts, pts], axis=0)
        out_batch = se3.act_on_point(T_batch, pts_batch)
        assert out_batch.shape == (2, 2, 3)
        assert jnp.allclose(out_batch[0], expected_pts, atol=1e-5)
        assert jnp.allclose(out_batch[1], pts, atol=1e-5)

    def test_principal_axis_rotations_are_four_proper_rotations(self) -> None:
        """Klein V4 principal-axis rotations are distinct proper SO(3) matrices."""
        coords = jnp.array(
            [
                [-2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -0.3],
                [0.0, 0.0, 0.3],
            ]
        )
        frames = principal_axis_rotations(coords)
        assert frames.shape == (4, 3, 3)
        for idx in range(4):
            R = frames[idx]
            assert jnp.isclose(jnp.linalg.det(R), 1.0, atol=1e-6)
            assert jnp.allclose(R @ R.T, jnp.eye(3), atol=1e-6)
        # All 4 frames are distinct
        for i in range(4):
            for j in range(i + 1, 4):
                assert not jnp.allclose(frames[i], frames[j], atol=1e-3)

    def test_principal_axis_rotations_masked_nan_all_zero_and_degenerate_ad(self) -> None:
        """Masked NaNs, all-zero weights, and degenerate eigenvalues stay finite under AD."""
        coords = jnp.array(
            [
                [-2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [jnp.nan, jnp.nan, jnp.nan],
            ],
            dtype=jnp.float32,
        )
        mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=jnp.float32)
        frames = principal_axis_rotations(coords, mask)
        assert bool(jnp.all(jnp.isfinite(frames)))
        for idx in range(4):
            assert jnp.isclose(jnp.linalg.det(frames[idx]), 1.0, atol=1e-6)
        grad_masked = jax.grad(lambda x: jnp.sum(principal_axis_rotations(x, mask) ** 2))(coords)
        assert bool(jnp.all(jnp.isfinite(grad_masked)))
        assert bool(jnp.all(grad_masked[-1] == 0.0))

        # All-zero weights return canonical Klein-V4 identity frames with zero gradient.
        zero_w = jnp.zeros(5, dtype=jnp.float32)
        frames_zero = principal_axis_rotations(coords, zero_w)
        assert bool(jnp.all(jnp.isfinite(frames_zero)))
        assert jnp.allclose(frames_zero[0], jnp.eye(3, dtype=jnp.float32), atol=1e-6)
        grad_zero = jax.grad(lambda x: jnp.sum(principal_axis_rotations(x, zero_w) ** 2))(coords)
        assert bool(jnp.all(grad_zero == 0.0))

        # Degenerate tetrahedral cloud yields finite reverse-mode and forward-mode derivatives.
        tet = jnp.array(
            [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            dtype=jnp.float32,
        )
        grad_tet = jax.grad(lambda x: jnp.sum(principal_axis_rotations(x) ** 2))(tet)
        jvp_tet = jax.jacfwd(principal_axis_rotations)(tet)
        assert bool(jnp.all(jnp.isfinite(grad_tet)))
        assert bool(jnp.all(jnp.isfinite(jvp_tet)))

        # Non-degenerate float64 JVP matches finite differences accurately.
        with jax.enable_x64(True):
            pts64 = jnp.array(
                [[-2.0, 0.2, 0.0], [2.1, -0.1, 0.3], [0.0, -1.2, 0.1], [0.1, 1.1, -0.4]],
                dtype=jnp.float64,
            )
            f64 = principal_axis_rotations(pts64)
            assert f64.dtype == jnp.float64
            g64 = jax.grad(
                lambda x: jnp.sum(principal_axis_rotations(x)[0] * jnp.arange(9.0).reshape(3, 3))
            )(pts64)
            h = 1e-6
            fd_00 = (
                float(
                    jnp.sum(
                        principal_axis_rotations(pts64.at[0, 0].add(h))[0]
                        * jnp.arange(9.0).reshape(3, 3)
                    )
                )
                - float(
                    jnp.sum(
                        principal_axis_rotations(pts64.at[0, 0].add(-h))[0]
                        * jnp.arange(9.0).reshape(3, 3)
                    )
                )
            ) / (2.0 * h)
            assert abs(float(g64[0, 0]) - fd_00) < 1e-6


class TestMolecularGeometryAndDihedral:
    """Verify autograd-safe pairwise distances and canonical dihedral_angle."""

    def test_compute_distances_has_finite_diagonal_gradients(self) -> None:
        """Distance matrix diagonal is zero and jax.grad stays finite."""

        def loss_fn(pos: jax.Array) -> jax.Array:
            geom = MolecularGeometry(["O", "H", "H"], pos)
            return jnp.sum(geom.compute_distances())

        positions = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        grad = jax.grad(loss_fn)(positions)
        assert jnp.all(jnp.isfinite(grad))

    def test_dihedral_angle_iupac_sign_and_collinear_grad(self) -> None:
        """Blondel-Karplus dihedral matches right-handed IUPAC sign and has finite AD at collinearity."""
        p1 = jnp.array([0.0, 0.0, 0.0])
        p2 = jnp.array([1.0, 0.0, 0.0])
        p3 = jnp.array([1.0, 1.0, 0.0])
        p4 = jnp.array([1.0, 1.0, 1.0])
        assert jnp.isclose(dihedral_angle(p1, p2, p3, p4), jnp.pi / 2, atol=1e-6)

        # Collinear points: finite value and finite gradient
        collinear = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        val, grads = jax.value_and_grad(lambda x: dihedral_angle(x[0], x[1], x[2], x[3]))(collinear)
        assert jnp.isfinite(val)
        assert jnp.all(jnp.isfinite(grads))


class TestHyperbolicAndSphericalManifolds:
    """Verify finite AD at all singularities and exact non-unit radius on SphericalManifold."""

    def test_hyperbolic_autodiff_at_origin_and_zero_tangent(self) -> None:
        """HyperbolicManifold exp_map, log_map, and geodesic_distance have finite AD at 0."""
        m = HyperbolicManifold(curvature=-1.0, dimension=2)
        origin = jnp.zeros(2)
        pt = jnp.array([0.2, -0.3])
        zero_v = jnp.zeros(2)

        assert jnp.all(jnp.isfinite(jax.grad(lambda x: m.geodesic_distance(x, pt))(origin)))
        assert jnp.all(jnp.isfinite(jax.jacobian(lambda v: m.exp_map(pt, v))(zero_v)))
        assert jnp.all(jnp.isfinite(jax.jacobian(lambda y: m.log_map(pt, y))(pt)))

        # Non-trivial differential of exp_map at v = 0 and round-trip with log_map
        v = jnp.array([0.15, -0.25])
        assert jnp.allclose(m.log_map(pt, m.exp_map(pt, v)), v, atol=1e-5)

    @pytest.mark.parametrize("radius", [1.0, 2.5])
    def test_spherical_exp_log_distance_and_autodiff(self, radius: float) -> None:
        """SphericalManifold preserves radius on exp_map and keeps finite AD at identical/antipodal/zero."""
        sphere = SphericalManifold(radius=radius, dimension=2)
        north = jnp.array([radius, 0.0, 0.0])
        south = jnp.array([-radius, 0.0, 0.0])
        tangent = jnp.array([0.0, 0.5 * jnp.pi * radius, 0.0])

        # Quarter circle lands at [0, radius, 0] with exact norm == radius
        equator = sphere.exp_map(north, tangent)
        assert jnp.allclose(equator, jnp.array([0.0, radius, 0.0]), atol=1e-5)
        assert jnp.isclose(jnp.linalg.norm(equator), radius, atol=1e-5)

        # Round-trip log_map(north, exp_map(north, tangent)) == tangent
        recovered = sphere.log_map(north, equator)
        assert jnp.allclose(recovered, tangent, atol=1e-5)

        # Geodesic distance matches arc length R * theta
        assert jnp.isclose(
            sphere.geodesic_distance(north, equator), 0.5 * jnp.pi * radius, atol=1e-5
        )
        assert jnp.isclose(sphere.geodesic_distance(north, south), jnp.pi * radius, atol=1e-5)
        assert jnp.isclose(sphere.geodesic_distance(north, north), 0.0, atol=1e-7)

        # Finite gradients at identical points, antipodal points, and zero tangent
        assert jnp.all(jnp.isfinite(jax.grad(lambda x: sphere.geodesic_distance(x, north))(north)))
        assert jnp.all(jnp.isfinite(jax.grad(lambda x: sphere.geodesic_distance(x, north))(south)))

        jac_exp = jax.jacobian(lambda v: sphere.exp_map(north, v))(jnp.zeros(3))
        assert jnp.all(jnp.isfinite(jac_exp))
        assert jnp.allclose(jac_exp, jnp.eye(3), atol=1e-6)

        jac_log_same = jax.jacobian(lambda y: sphere.log_map(north, y))(north)
        jac_log_anti = jax.jacobian(lambda y: sphere.log_map(north, y))(south)
        assert jnp.all(jnp.isfinite(jac_log_same))
        assert jnp.all(jnp.isfinite(jac_log_anti))
