"""Tests for Lie group implementations (SO2, SE2, SO3, SE3)."""

import jax
import jax.numpy as jnp
import pytest
from substrax.testing.accuracy import assert_forward_error

from opifex.geometry import SE2Group, SO2Group
from opifex.geometry.algebra import (
    kabsch_rotation,
    principal_axis_rotations,
    SE3Group,
    SO3Group,
    weighted_kabsch_align,
)


class TestSO3Group:
    """Tests for SO(3) rotation group."""

    def test_identity_is_eye(self):
        """Identity element is the 3x3 identity matrix."""
        so3 = SO3Group()
        assert jnp.allclose(so3.identity(), jnp.eye(3))

    def test_random_element_is_rotation(self):
        """Random element has determinant +1 and is orthogonal."""
        so3 = SO3Group()
        R = so3.random_element(jax.random.PRNGKey(0))
        assert R.shape == (3, 3)
        assert jnp.allclose(jnp.linalg.det(R), 1.0, atol=1e-5)
        assert jnp.allclose(R @ R.T, jnp.eye(3), atol=1e-5)

    def test_compose_is_matrix_multiply(self):
        """Composition of rotations is matrix multiplication."""
        so3 = SO3Group()
        R1 = so3.random_element(jax.random.PRNGKey(0))
        R2 = so3.random_element(jax.random.PRNGKey(1))
        composed = so3.compose(R1, R2)
        assert jnp.allclose(composed, R1 @ R2, atol=1e-5)

    def test_inverse_gives_transpose(self):
        """Inverse of rotation is its transpose."""
        so3 = SO3Group()
        R = so3.random_element(jax.random.PRNGKey(0))
        R_inv = so3.inverse(R)
        assert jnp.allclose(R @ R_inv, jnp.eye(3), atol=1e-5)

    def test_act_on_vector_preserves_norm(self):
        """Rotation preserves vector norm."""
        so3 = SO3Group()
        R = so3.random_element(jax.random.PRNGKey(0))
        v = jnp.array([1.0, 2.0, 3.0])
        Rv = so3.act_on_vector(R, v)
        assert jnp.allclose(jnp.linalg.norm(v), jnp.linalg.norm(Rv), atol=1e-5)

    def test_quaternion_to_matrix_identity(self):
        """Identity quaternion [1,0,0,0] gives identity matrix."""
        so3 = SO3Group()
        q = jnp.array([1.0, 0.0, 0.0, 0.0])
        R = so3.quaternion_to_matrix(q)
        assert jnp.allclose(R, jnp.eye(3), atol=1e-5)

    def test_exp_log_roundtrip(self):
        """exp(log(R)) recovers original rotation (near identity)."""
        so3 = SO3Group()
        # Small rotation angle to stay near identity
        tangent = jnp.array([0.1, 0.2, -0.1])
        R = so3.exp_map(tangent)
        recovered = so3.log_map(R)
        assert jnp.allclose(tangent, recovered, atol=1e-4)


class TestSE3Group:
    """Tests for SE(3) rigid transformation group."""

    def test_identity_is_4x4_eye(self):
        """Identity element is the 4x4 identity matrix."""
        se3 = SE3Group()
        assert jnp.allclose(se3.identity(), jnp.eye(4))

    def test_from_rotation_translation(self):
        """Constructs valid 4x4 homogeneous matrix."""
        se3 = SE3Group()
        R = jnp.eye(3)
        t = jnp.array([1.0, 2.0, 3.0])
        T = se3.from_rotation_translation(R, t)
        assert T.shape == (4, 4)
        assert jnp.allclose(T[:3, :3], R)
        assert jnp.allclose(T[:3, 3], t)
        assert jnp.allclose(T[3], jnp.array([0, 0, 0, 1]))

    def test_to_rotation_translation_roundtrip(self):
        """Decomposition recovers original R and t."""
        se3 = SE3Group()
        R = jnp.eye(3)
        t = jnp.array([1.0, 2.0, 3.0])
        T = se3.from_rotation_translation(R, t)
        R_out, t_out = se3.to_rotation_translation(T)
        assert jnp.allclose(R_out, R)
        assert jnp.allclose(t_out, t)

    def test_compose_identity(self):
        """Composing with identity gives original."""
        se3 = SE3Group()
        T = se3.from_rotation_translation(jnp.eye(3), jnp.array([1.0, 0.0, 0.0]))
        result = se3.compose(T, se3.identity())
        assert jnp.allclose(result, T, atol=1e-5)

    def test_inverse_composition_gives_identity(self):
        """T * T^{-1} = I."""
        se3 = SE3Group()
        T = se3.from_rotation_translation(jnp.eye(3), jnp.array([5.0, -3.0, 1.0]))
        T_inv = se3.inverse(T)
        result = se3.compose(T, T_inv)
        assert jnp.allclose(result, jnp.eye(4), atol=1e-5)

    def test_act_on_point_translation(self):
        """Pure translation moves point correctly."""
        se3 = SE3Group()
        T = se3.from_rotation_translation(jnp.eye(3), jnp.array([1.0, 2.0, 3.0]))
        p = jnp.array([0.0, 0.0, 0.0])
        result = se3.act_on_point(T, p)
        assert jnp.allclose(result, jnp.array([1.0, 2.0, 3.0]))

    @pytest.mark.parametrize(
        "tangent",
        [
            [1.0, -2.0, 3.0, 0.0, 0.0, 0.0],
            [1.0, -2.0, 3.0, 1e-6, -2e-6, 1e-6],
            [1.0, -2.0, 3.0, 0.5, -0.7, 0.3],
            [1.0, -2.0, 3.0, 2.1, -0.8, 0.4],
        ],
    )
    def test_exp_log_matches_expm_and_roundtrips(self, tangent: list[float]):
        """SE(3) exp_map/log_map match matrix exponential and preserve finite AD at identity."""
        se3 = SE3Group()
        with jax.enable_x64(True):
            xi = jnp.asarray(tangent, dtype=jnp.float64)
            K = se3.so3._skew_symmetric(xi[3:])
            hat = jnp.zeros((4, 4), dtype=jnp.float64).at[:3, :3].set(K).at[:3, 3].set(xi[:3])
            T_expm = jax.scipy.linalg.expm(hat)
            T = se3.exp_map(xi)
            assert jnp.allclose(T, T_expm, rtol=1e-12, atol=1e-12)
            xi_rec = se3.log_map(T)
            assert jnp.allclose(xi_rec, xi, rtol=1e-11, atol=1e-11)

            grad_exp = jax.grad(lambda x: jnp.sum(se3.exp_map(x)))(xi)
            grad_log = jax.grad(lambda x: jnp.sum(se3.log_map(se3.exp_map(x))))(xi)
            _, jvp_log = jax.jvp(lambda x: se3.log_map(se3.exp_map(x)), (xi,), (jnp.ones_like(xi),))
            assert bool(jnp.all(jnp.isfinite(grad_exp)))
            assert bool(jnp.all(jnp.isfinite(grad_log)))
            assert bool(jnp.all(jnp.isfinite(jvp_log)))


class TestSO2Group:
    """Tests for SO(2) planar rotation group."""

    def test_identity_random_compose_inverse_and_action(self):
        """SO(2) group axioms hold for unbatched and batched inputs."""
        so2 = SO2Group()
        assert jnp.allclose(so2.identity(), jnp.eye(2))
        R1 = so2.random_element(jax.random.key(0))
        R2 = so2.random_element(jax.random.key(1))
        assert R1.shape == (2, 2)
        assert jnp.allclose(jnp.linalg.det(R1), 1.0, atol=1e-5)
        assert jnp.allclose(so2.compose(R1, so2.inverse(R1)), jnp.eye(2), atol=1e-5)
        assert jnp.allclose(so2.compose(R1, R2), R1 @ R2, atol=1e-5)

        v = jnp.array([3.0, -4.0])
        Rv = so2.act_on_vector(R1, v)
        assert jnp.allclose(jnp.linalg.norm(Rv), jnp.linalg.norm(v), atol=1e-5)

        # Batched action and PyTree roundtrip.
        angles = jnp.array([0.0, 0.5, -1.2])
        R_batch = so2.from_angle(angles)
        assert jnp.allclose(so2.to_angle(R_batch), angles, atol=1e-5)
        v_batch = jnp.ones((3, 2))
        assert so2.act_on_vector(R_batch, v_batch).shape == (3, 2)
        assert jax.jit(lambda g, a: g.to_angle(g.from_angle(a)))(so2, angles).shape == (3,)

    @pytest.mark.parametrize("angle", [0.0, 1e-6, 0.7, -2.1, 3.14])
    def test_exp_log_roundtrip_and_dual_ad(self, angle: float):
        """SO(2) exp_map/log_map roundtrip with finite grad and jvp at theta=0."""
        so2 = SO2Group()
        with jax.enable_x64(True):
            xi = jnp.array([angle], dtype=jnp.float64)
            R = so2.exp_map(xi)
            rec = so2.log_map(R)
            assert jnp.allclose(rec, xi, rtol=1e-12, atol=1e-12)
            grad_val = jax.grad(lambda x: jnp.sum(so2.log_map(so2.exp_map(x))))(xi)
            _, jvp_val = jax.jvp(lambda x: so2.log_map(so2.exp_map(x)), (xi,), (jnp.ones_like(xi),))
            assert jnp.allclose(grad_val, jnp.ones_like(xi), atol=1e-10)
            assert jnp.allclose(jvp_val, jnp.ones_like(xi), atol=1e-10)


class TestSE2Group:
    """Tests for SE(2) planar rigid transformation group."""

    def test_group_axioms_actions_and_adjoint(self):
        """SE(2) composition, inverse, actions, and Adjoint identity hold."""
        se2 = SE2Group()
        assert jnp.allclose(se2.identity(), jnp.eye(3))
        with jax.enable_x64(True):
            T1 = se2.from_angle_translation(
                jnp.asarray(0.8, dtype=jnp.float64), jnp.array([2.0, -3.0], dtype=jnp.float64)
            )
            T2 = se2.from_angle_translation(
                jnp.asarray(-0.4, dtype=jnp.float64), jnp.array([-1.0, 4.0], dtype=jnp.float64)
            )
            assert jnp.allclose(se2.compose(T1, se2.inverse(T1)), jnp.eye(3), atol=1e-12)
            assert jnp.allclose(se2.compose(T1, T2), T1 @ T2, atol=1e-12)
            angle_out, t_out = se2.to_angle_translation(T1)
            assert jnp.allclose(angle_out, 0.8, atol=1e-12)
            assert jnp.allclose(t_out, jnp.array([2.0, -3.0]), atol=1e-12)

            p = jnp.array([1.0, 2.0], dtype=jnp.float64)
            assert jnp.allclose(se2.act_on_point(T1, p), T1[:2, :2] @ p + T1[:2, 2], atol=1e-12)
            assert jnp.allclose(se2.act_on_vector(T1, p), T1[:2, :2] @ p, atol=1e-12)

            # Adjoint identity: T @ hat(xi) @ T^-1 == hat(Ad_T @ xi).
            xi = jnp.array([0.5, -1.1, 0.4], dtype=jnp.float64)
            hat_xi = jnp.array(
                [[0.0, -xi[2], xi[0]], [xi[2], 0.0, xi[1]], [0.0, 0.0, 0.0]], dtype=jnp.float64
            )
            adj = se2.adjoint_action(T1, xi)
            hat_adj = jnp.array(
                [[0.0, -adj[2], adj[0]], [adj[2], 0.0, adj[1]], [0.0, 0.0, 0.0]], dtype=jnp.float64
            )
            assert jnp.allclose(T1 @ hat_xi @ se2.inverse(T1), hat_adj, atol=1e-12)

    @pytest.mark.parametrize(
        "tangent",
        [
            [1.2, -0.7, 0.0],
            [1.2, -0.7, 1e-6],
            [1.2, -0.7, 1.3],
            [1.2, -0.7, 3.14159],
        ],
    )
    def test_exp_log_matches_expm_and_dual_ad(self, tangent: list[float]):
        """SE(2) exp_map/log_map match matrix exponential and have finite AD at identity."""
        se2 = SE2Group()
        with jax.enable_x64(True):
            xi = jnp.asarray(tangent, dtype=jnp.float64)
            hat = jnp.array(
                [[0.0, -xi[2], xi[0]], [xi[2], 0.0, xi[1]], [0.0, 0.0, 0.0]], dtype=jnp.float64
            )
            T_expm = jax.scipy.linalg.expm(hat)
            T = se2.exp_map(xi)
            assert jnp.allclose(T, T_expm, rtol=1e-12, atol=1e-12)
            xi_rec = se2.log_map(T)
            assert jnp.allclose(xi_rec, xi, rtol=1e-11, atol=1e-11)

            grad_log = jax.grad(lambda x: jnp.sum(se2.log_map(se2.exp_map(x))))(xi)
            _, jvp_log = jax.jvp(lambda x: se2.log_map(se2.exp_map(x)), (xi,), (jnp.ones_like(xi),))
            assert jnp.allclose(grad_log, jnp.ones_like(xi), atol=1e-9)
            assert jnp.allclose(jvp_log, jnp.ones_like(xi), atol=1e-9)

        # Verify jit + vmap + PyTree compatibility.
        batch_xi = jnp.asarray([tangent, [0.0, 0.0, 0.0]], dtype=jnp.float32)
        T_batch = jax.jit(jax.vmap(se2.exp_map))(batch_xi)
        assert T_batch.shape == (2, 3, 3)
        assert jax.jit(lambda g, x: g.log_map(g.exp_map(x)))(se2, batch_xi).shape == (2, 3)


class TestWeightedKabsch:
    """Tests for weighted Kabsch-Umeyama SO(3)/SE(3) rigid alignment."""

    def test_recovers_exact_rigid_transform_float64_and_float32(self):
        """Recovers known (R, t) and aligned coordinates under non-uniform weights."""
        so3 = SO3Group()
        with jax.enable_x64(True):
            source = jnp.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.5, 0.2, -0.4],
                    [-0.3, 2.1, 0.7],
                    [0.8, -1.1, 1.9],
                    [-1.4, -0.5, -1.2],
                ],
                dtype=jnp.float64,
            )
            r_true = so3.exp_map(jnp.array([0.4, -0.9, 0.6], dtype=jnp.float64))
            t_true = jnp.array([2.5, -1.3, 0.7], dtype=jnp.float64)
            target = source @ r_true.T + t_true
            weights = jnp.array([1.0, 2.5, 0.5, 3.0, 1.5], dtype=jnp.float64)

            rot, trans = kabsch_rotation(source, target, weights)
            assert rot.dtype == jnp.float64
            assert jnp.allclose(rot @ rot.T, jnp.eye(3, dtype=jnp.float64), atol=1e-13)
            assert jnp.allclose(jnp.linalg.det(rot), 1.0, atol=1e-13)
            assert jnp.allclose(rot, r_true, atol=1e-12)
            assert jnp.allclose(trans, t_true, atol=1e-12)

            aligned = weighted_kabsch_align(source, target, weights)
            assert jnp.allclose(aligned, target, atol=1e-12)

        # Float32 parity
        source32 = source.astype(jnp.float32)
        target32 = target.astype(jnp.float32)
        weights32 = weights.astype(jnp.float32)
        rot32, trans32 = kabsch_rotation(source32, target32, weights32)
        assert rot32.dtype == jnp.float32
        assert jnp.allclose(jnp.linalg.det(rot32), 1.0, atol=1e-5)
        assert jnp.allclose(source32 @ rot32.T + trans32, target32, atol=1e-5)

    def test_enforces_proper_rotation_on_reflected_cloud(self):
        """Mirror-reflected targets still yield a proper rotation with det == +1."""
        with jax.enable_x64(True):
            source = jnp.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [-1.0, -1.0, -1.0],
                ],
                dtype=jnp.float64,
            )
            # Mirror reflection across the xy-plane (det == -1)
            target = source.at[:, 2].set(-source[:, 2])
            rot, trans = kabsch_rotation(source, target)
            assert jnp.allclose(jnp.linalg.det(rot), 1.0, atol=1e-13)
            assert jnp.allclose(rot @ rot.T, jnp.eye(3, dtype=jnp.float64), atol=1e-13)
            aligned = source @ rot.T + trans
            # Must beat identity on weighted squared distance
            err_aligned = jnp.sum((aligned - target) ** 2)
            err_ident = jnp.sum((source - target) ** 2)
            assert float(err_aligned) <= float(err_ident) + 1e-12

    def test_sanitizes_masked_nans_and_all_zero_weights(self):
        """Zero-weighted NaN rows are ignored and all-zero weights return (I, 0)."""
        so3 = SO3Group()
        with jax.enable_x64(True):
            base_src = jnp.array(
                [[0.0, 0.0, 0.0], [1.2, 0.3, -0.5], [-0.4, 1.8, 0.9], [0.7, -0.9, 1.4]],
                dtype=jnp.float64,
            )
            r_true = so3.exp_map(jnp.array([-0.5, 0.3, 0.8], dtype=jnp.float64))
            t_true = jnp.array([1.0, -2.0, 0.5], dtype=jnp.float64)
            base_tgt = base_src @ r_true.T + t_true

            nan_row = jnp.array([[jnp.nan, jnp.inf, -jnp.inf]], dtype=jnp.float64)
            src_padded = jnp.concatenate([base_src, nan_row], axis=0)
            tgt_padded = jnp.concatenate([base_tgt, nan_row], axis=0)
            weights = jnp.array([1.0, 2.0, 1.5, 0.5, 0.0], dtype=jnp.float64)

            rot, trans = kabsch_rotation(src_padded, tgt_padded, weights)
            assert jnp.allclose(rot, r_true, atol=1e-12)
            assert jnp.allclose(trans, t_true, atol=1e-12)

            # All-zero weights -> identity rotation and zero translation with finite grads
            zero_w = jnp.zeros(4, dtype=jnp.float64)
            rot_z, trans_z = kabsch_rotation(base_src, base_tgt, zero_w)
            assert jnp.allclose(rot_z, jnp.eye(3, dtype=jnp.float64), atol=1e-13)
            assert jnp.allclose(trans_z, jnp.zeros(3, dtype=jnp.float64), atol=1e-13)

            grad_src = jax.grad(lambda s: jnp.sum(weighted_kabsch_align(s, base_tgt, zero_w)))(
                base_src
            )
            assert bool(jnp.isfinite(grad_src).all())

    def test_autodiff_matches_finite_diff_and_stays_finite_on_degeneracies(self):
        """Reverse/forward AD matches finite differences and is finite on planar/zero clouds."""
        with jax.enable_x64(True):
            source = jnp.array(
                [[0.1, -0.4, 0.2], [1.6, 0.5, -0.3], [-0.5, 2.0, 0.8], [0.9, -1.2, 1.7]],
                dtype=jnp.float64,
            )
            target = jnp.array(
                [[-0.3, 0.7, 1.1], [0.9, 1.4, 0.2], [1.2, -0.8, 1.9], [-1.1, 0.2, -0.6]],
                dtype=jnp.float64,
            )
            weights = jnp.array([1.0, 1.5, 0.8, 2.0], dtype=jnp.float64)

            def loss_fn(src: jax.Array) -> jax.Array:
                aligned = weighted_kabsch_align(src, target, weights)
                return jnp.sum(
                    aligned * jnp.linspace(0.5, 1.5, 12, dtype=jnp.float64).reshape(4, 3)
                )

            grad_ad = jax.grad(loss_fn)(source)
            eps = 1e-6
            grad_fd = jnp.zeros_like(source)
            for i in range(4):
                for j in range(3):
                    e = jnp.zeros_like(source).at[i, j].set(eps)
                    grad_fd = grad_fd.at[i, j].set(
                        (loss_fn(source + e) - loss_fn(source - e)) / (2 * eps)
                    )
            assert jnp.allclose(grad_ad, grad_fd, rtol=1e-6, atol=1e-7)

            # Degenerate identical & planar clouds must produce finite gradients
            planar = jnp.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
                dtype=jnp.float64,
            )
            for deg_src, deg_tgt in [
                (source, source),
                (planar, planar),
                (jnp.zeros((4, 3)), planar),
            ]:
                g_s, g_t = jax.grad(
                    lambda s, t: jnp.sum(weighted_kabsch_align(s, t)),
                    argnums=(0, 1),
                )(deg_src, deg_tgt)
                assert bool(jnp.isfinite(g_s).all())
                assert bool(jnp.isfinite(g_t).all())

    def test_stop_gradient_and_batched_jit_vmap(self):
        """stop_gradient blocks target gradients and supports batched jit/vmap."""
        so3 = SO3Group()
        with jax.enable_x64(True):
            source = jnp.array(
                [[0.0, 0.0, 0.0], [1.3, 0.1, -0.4], [-0.2, 1.9, 0.6], [0.6, -0.8, 1.5]],
                dtype=jnp.float64,
            )
            r_true = so3.exp_map(jnp.array([0.3, -0.5, 0.2], dtype=jnp.float64))
            target = source @ r_true.T + jnp.array([0.4, -0.6, 1.1], dtype=jnp.float64)
            weights = jnp.array([1.0, 2.0, 1.0, 1.5], dtype=jnp.float64)

            g_src, g_tgt = jax.grad(
                lambda s, t: jnp.sum(weighted_kabsch_align(s, t, weights, stop_gradient=True)),
                argnums=(0, 1),
            )(source, target)
            assert jnp.allclose(g_tgt, jnp.zeros_like(target), atol=1e-13)
            expected_g_src = jnp.broadcast_to(jnp.sum(r_true, axis=0), source.shape)
            assert jnp.allclose(g_src, expected_g_src, atol=1e-12)

        # Native batched (B, N, 3) + jit + vmap parity
        src32 = source.astype(jnp.float32)
        tgt32 = target.astype(jnp.float32)
        w32 = weights.astype(jnp.float32)
        src_b = jnp.stack([src32, src32 * 1.5], axis=0)
        tgt_b = jnp.stack([tgt32, tgt32 * 1.5], axis=0)
        w_b = jnp.stack([w32, w32], axis=0)

        aligned_batched = jax.jit(weighted_kabsch_align)(src_b, tgt_b, w_b)
        aligned_vmapped = jax.jit(jax.vmap(weighted_kabsch_align))(src_b, tgt_b, w_b)
        assert aligned_batched.shape == (2, 4, 3)
        assert jnp.allclose(aligned_batched, aligned_vmapped, atol=1e-5)
        assert jnp.allclose(aligned_batched, tgt_b, atol=1e-5)

    def test_weighted_kabsch_align_masked_nan_gradients_and_strict_dtypes(self) -> None:
        """Masked NaN rows never poison gradients, and strict promotion works across dtypes."""
        so3 = SO3Group()
        with jax.enable_x64(True):
            base_src = jnp.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.3, 0.1, -0.4],
                    [-0.2, 1.9, 0.6],
                    [0.6, -0.8, 1.5],
                    [10.0, -20.0, 30.0],
                ],
                dtype=jnp.float64,
            )
            r_true = so3.exp_map(jnp.array([0.3, -0.5, 0.2], dtype=jnp.float64))
            # Non-rigid perturbation keeps MSE non-stationary so dL/dsrc and dL/dtgt are O(1).
            non_rigid = jnp.array(
                [
                    [0.3, -0.2, 0.1],
                    [-0.1, 0.4, -0.2],
                    [0.2, 0.1, -0.3],
                    [-0.4, -0.3, 0.4],
                    [0.0, 0.0, 0.0],
                ],
                dtype=jnp.float64,
            )
            base_tgt = (
                base_src @ r_true.T + jnp.array([0.4, -0.6, 1.1], dtype=jnp.float64) + non_rigid
            )
            src_nan = base_src.at[4].set(jnp.nan)
            tgt_nan = base_tgt.at[4].set(jnp.nan)
            weights_f = jnp.array([1.0, 2.0, 1.0, 1.5, 0.0], dtype=jnp.float64)
            active = jnp.array([True, True, True, True, False])

            # Pre-construct narrow/mixed NaN inputs before entering debug_nans(True).
            src_bf16_nan = base_src.astype(jnp.bfloat16).at[4].set(jnp.bfloat16(jnp.nan))
            tgt_bf16_nan = base_tgt.astype(jnp.bfloat16).at[4].set(jnp.bfloat16(jnp.nan))
            w_bool = active

            with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
                for stop_grad in (True, False):

                    def _masked_mse(
                        s: jax.Array,
                        t: jax.Array,
                        *,
                        sg: bool = stop_grad,
                    ) -> jax.Array:
                        aligned = weighted_kabsch_align(s, t, weights_f, stop_gradient=sg)
                        t_safe = jnp.where(active[:, None], t, jnp.zeros_like(t))
                        diff = jnp.where(active[:, None], aligned - t_safe, jnp.zeros_like(aligned))
                        return jnp.sum(diff * diff)

                    aligned_nan = weighted_kabsch_align(
                        src_nan, tgt_nan, weights_f, stop_gradient=stop_grad
                    )
                    aligned_clean = weighted_kabsch_align(
                        base_src, base_tgt, weights_f, stop_gradient=stop_grad
                    )
                    assert bool(jnp.all(jnp.isfinite(aligned_nan)))
                    # Identical active-row values after sanitizing row 4 -> exact parity (cond=1).
                    assert_forward_error(
                        aligned_nan[:4],
                        aligned_clean[:4],
                        condition=1.0,
                        what=f"weighted_kabsch_align masked NaN active rows (sg={stop_grad})",
                    )
                    g_src_nan, g_tgt_nan = jax.grad(_masked_mse, argnums=(0, 1))(src_nan, tgt_nan)
                    g_src_ref, g_tgt_ref = jax.grad(_masked_mse, argnums=(0, 1))(base_src, base_tgt)
                    assert bool(jnp.all(jnp.isfinite(g_src_nan)))
                    assert bool(jnp.all(jnp.isfinite(g_tgt_nan)))
                    assert float(jnp.max(jnp.abs(g_src_ref[:4]))) > 0.5
                    assert float(jnp.max(jnp.abs(g_tgt_ref[:4]))) > 0.5
                    assert bool(jnp.all(g_src_nan[4] == 0.0))
                    assert bool(jnp.all(g_tgt_nan[4] == 0.0))
                    # Same sanitized active-row program -> exact derivative parity (cond=1).
                    assert_forward_error(
                        g_src_nan[:4],
                        g_src_ref[:4],
                        condition=1.0,
                        what=f"weighted_kabsch_align masked NaN dL/dsrc (sg={stop_grad})",
                    )
                    assert_forward_error(
                        g_tgt_nan[:4],
                        g_tgt_ref[:4],
                        condition=1.0,
                        what=f"weighted_kabsch_align masked NaN dL/dtgt (sg={stop_grad})",
                    )

                # Sanitize-before-cast works under debug_nans(True) for bfloat16 and mixed casts.
                rot_bf, trans_bf = kabsch_rotation(src_bf16_nan, tgt_bf16_nan, w_bool)
                aligned_bf = weighted_kabsch_align(src_bf16_nan, tgt_bf16_nan, w_bool)
                frames_bf = principal_axis_rotations(src_bf16_nan, w_bool)
                assert rot_bf.dtype == jnp.float32
                assert trans_bf.dtype == jnp.float32
                assert bool(jnp.all(jnp.isfinite(aligned_bf)))
                assert bool(jnp.all(jnp.isfinite(frames_bf)))

                # Strict dtype promotion across bfloat16/float32/float64 and bool/int32 weights.
                for coord_dt, expected_dt in (
                    (jnp.bfloat16, jnp.float32),
                    (jnp.float32, jnp.float32),
                    (jnp.float64, jnp.float64),
                ):
                    s_c = base_src[:4].astype(coord_dt)
                    t_c = base_tgt[:4].astype(coord_dt)
                    for w_c in (
                        None,
                        jnp.array([True, True, True, True]),
                        jnp.array([1, 2, 1, 1], dtype=jnp.int32),
                        jnp.array([1.0, 2.0, 1.0, 1.5], dtype=jnp.float32),
                    ):
                        rot, trans = kabsch_rotation(s_c, t_c, w_c)
                        assert rot.dtype == expected_dt
                        assert trans.dtype == expected_dt
                        aligned = weighted_kabsch_align(s_c, t_c, w_c)
                        assert aligned.dtype == expected_dt
                        frames = principal_axis_rotations(s_c, w_c)
                        assert frames.dtype == expected_dt

    def test_weighted_kabsch_align_masked_nan_jit_and_vmap(self) -> None:
        """Masked sanitization preserves finite masked rows under jit, vmap, and debug_nans."""
        with jax.enable_x64(True):
            base_src = jnp.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.2, 0.4, -0.3],
                    [-0.5, 1.4, 0.8],
                    [0.7, -0.9, 1.3],
                    [10.0, -20.0, 30.0],
                ],
                dtype=jnp.float64,
            )
            base_tgt = base_src + jnp.array([0.4, -0.6, 1.1], dtype=jnp.float64)
            weights_f = jnp.array([1.0, 2.0, 1.5, 0.5, 0.0], dtype=jnp.float64)
            src_nan = base_src.at[4].set(jnp.nan)
            tgt_nan = base_tgt.at[4].set(jnp.nan)
            src_batch = jnp.stack([src_nan, base_src])
            tgt_batch = jnp.stack([tgt_nan, base_tgt])

            with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
                aligned_clean = weighted_kabsch_align(base_src, base_tgt, weights_f)
                aligned_jit = jax.jit(weighted_kabsch_align)(base_src, base_tgt, weights_f)
                aligned_vm = jax.jit(jax.vmap(lambda s, t: weighted_kabsch_align(s, t, weights_f)))(
                    src_batch, tgt_batch
                )
                assert_forward_error(
                    aligned_jit,
                    aligned_clean,
                    condition=1.0,
                    what="weighted_kabsch_align jit parity",
                )
                assert_forward_error(
                    aligned_vm[0, :4],
                    aligned_clean[:4],
                    condition=1.0,
                    what="weighted_kabsch_align vmap masked NaN active rows",
                )
                assert_forward_error(
                    aligned_vm[1],
                    aligned_clean,
                    condition=1.0,
                    what="weighted_kabsch_align vmap finite rows",
                )

    def test_so3_random_element_batch_shape_and_dtypes(self) -> None:
        """SO3Group.random_element supports batch_shape and narrow/wide dtypes under strict mode."""
        so3 = SO3Group()
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            for dt in (jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64):
                rots = so3.random_element(jax.random.PRNGKey(42), batch_shape=(2, 3), dtype=dt)
                assert rots.shape == (2, 3, 3, 3)
                assert rots.dtype == dt
                assert bool(jnp.all(jnp.isfinite(rots)))
                if dt in (jnp.float32, jnp.float64):
                    eye = jnp.broadcast_to(jnp.eye(3, dtype=dt), rots.shape)
                    # Exact Gohberg-Koltracht mixed condition numbers: Q @ Q.T -> 2, det(Q) -> 3.
                    assert_forward_error(
                        jnp.matmul(rots, jnp.swapaxes(rots, -2, -1)),
                        eye,
                        condition=2.0,
                        what=f"batched SO3 random_element orthogonality ({dt})",
                    )
                    assert_forward_error(
                        jnp.linalg.det(rots),
                        jnp.ones((2, 3), dtype=dt),
                        condition=3.0,
                        what=f"batched SO3 random_element det=+1 ({dt})",
                    )
