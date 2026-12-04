"""Group theory for Lie groups in geometry.

This module implements common Lie groups used in geometric deep learning,
including SO(3) and SE(3) for rotations and rigid transformations, along with
proper principal-axis frame rotations for multi-start rigid alignment.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from substrax.math import safe_atan2, safe_norm, safe_sqrt


_KLEIN_V4_SIGNS: tuple[tuple[float, float, float], ...] = (
    (1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
)


def _skew_symmetric(v: jax.Array) -> jax.Array:
    """Convert 3D vector(s) ``(..., 3)`` into skew-symmetric matrices ``(..., 3, 3)``."""
    zero = jnp.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = jnp.stack([zero, -vz, vy], axis=-1)
    row1 = jnp.stack([vz, zero, -vx], axis=-1)
    row2 = jnp.stack([-vy, vx, zero], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


def _extract_pi_axis(R: jax.Array, skew_vec: jax.Array) -> jax.Array:
    """Extract a unit rotation axis for rotations near angle pi via ``R + I = 2 u u^T``.

    Aligns the sign with ``skew_vec`` when ``theta`` is strictly below ``pi`` so
    rotations near ``pi`` with negative axis components round-trip accurately.
    """
    eye = jnp.broadcast_to(jnp.eye(3, dtype=R.dtype), R.shape)
    sym = 0.5 * (R + eye)
    diag = jnp.diagonal(sym, axis1=-2, axis2=-1)
    best = jnp.argmax(diag, axis=-1)
    one_hot = jax.nn.one_hot(best, 3, dtype=R.dtype)
    col = jnp.einsum("...ij,...j->...i", sym, one_hot)
    col_norm = safe_norm(col, axis=-1, keepdims=True)
    default_axis = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0], dtype=R.dtype), col.shape)
    valid = col_norm > 1e-7
    safe_denom = jnp.where(valid, col_norm, jnp.ones_like(col_norm))
    axis = jnp.where(valid, col / safe_denom, default_axis)
    align = jnp.sum(axis * skew_vec, axis=-1, keepdims=True)
    return axis * jnp.where(align < 0.0, -1.0, 1.0)


def principal_axis_rotations(
    coords: jax.Array,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Compute the four proper SO(3) principal-axis alignment frames (Klein V4).

    Builds a right-handed orthonormal eigenvector frame from the (optionally
    weighted) covariance matrix of ``coords`` and generates the four proper
    rotations obtained by applying the Klein four-group sign flips
    ``{(+,+,+), (+,-,-), (-,+,-), (-,-,+)}``.

    Args:
        coords: Point cloud coordinates of shape ``(N, 3)``.
        weights: Optional non-negative per-point weights of shape ``(N,)``.

    Returns:
        Array of shape ``(4, 3, 3)`` whose slices are proper rotation matrices
        in SO(3) (``det == +1``, ``R @ R.T == I``).
    """
    pts = jnp.asarray(coords)
    dtype = pts.dtype
    if weights is None:
        w = jnp.ones(pts.shape[0], dtype=dtype)
    else:
        w = jnp.asarray(weights, dtype=dtype)
    w_sum = jnp.sum(w)
    safe_w_sum = jnp.where(w_sum > 0.0, w_sum, jnp.asarray(1.0, dtype=dtype))
    w_norm = jnp.where(w_sum > 0.0, w / safe_w_sum, jnp.full_like(w, 1.0 / max(pts.shape[0], 1)))

    center = jnp.sum(pts * w_norm[:, None], axis=0)
    centered = pts - center
    cov = centered.T @ (w_norm[:, None] * centered)
    _, eigvecs = jnp.linalg.eigh(cov)
    # Reverse column order to descending principal variance and enforce det = +1.
    frame = eigvecs[:, ::-1]
    det = jnp.linalg.det(frame)
    frame = frame.at[:, 0].set(frame[:, 0] * jnp.where(det < 0.0, -1.0, 1.0))

    signs = jnp.asarray(_KLEIN_V4_SIGNS, dtype=dtype)
    return frame[None, :, :] * signs[:, None, :]


class SO3Group:
    """Special Orthogonal Group SO(3) - 3D rotations.

    Represents rotation matrices in 3D space with determinant +1.
    """

    def __init__(self) -> None:
        """Initialize SO(3) group."""
        self.dimension = 3  # Manifold dimension
        self.matrix_size = 3  # 3x3 rotation matrices

    def identity(self) -> jax.Array:
        """Identity element of SO(3)."""
        return jnp.eye(3)

    def random_element(self, key: jax.Array) -> jax.Array:
        """Generate a Haar-uniform random rotation matrix on SO(3).

        Uses the Mezzadri (2007) QR sign-normalization procedure to draw a
        uniformly distributed orthogonal matrix in O(3) and maps reflections
        bijectively into SO(3).

        Args:
            key: JAX random key.

        Returns:
            Random 3x3 proper rotation matrix with ``det == +1``.
        """
        random_matrix = jax.random.normal(key, (3, 3))
        q, r = jnp.linalg.qr(random_matrix)
        diag = jnp.diag(r)
        signs = jnp.where(diag >= 0.0, 1.0, -1.0)
        q = q * signs[None, :]
        det_q = jnp.linalg.det(q)
        return q.at[:, 0].set(q[:, 0] * jnp.where(det_q < 0.0, -1.0, 1.0))

    def quaternion_to_matrix(self, q: jax.Array) -> jax.Array:
        """Convert quaternion(s) ``[w, x, y, z]`` to rotation matrix(es).

        Supports both unbatched ``(4,)`` and batched ``(..., 4)`` inputs. A
        zero quaternion maps cleanly to the identity rotation with finite
        gradients.

        Args:
            q: Quaternion array ``(..., 4)`` in scalar-first ``[w, x, y, z]`` order.

        Returns:
            Rotation matrix array of shape ``(..., 3, 3)``.
        """
        q_arr = jnp.asarray(q)
        norm = safe_norm(q_arr, axis=-1, keepdims=True)
        nonzero = norm > 0.0
        safe_denom = jnp.where(nonzero, norm, jnp.ones_like(norm))
        ident = jnp.zeros_like(q_arr).at[..., 0].set(1.0)
        unit_q = jnp.where(nonzero, q_arr / safe_denom, ident)

        w = unit_q[..., 0]
        x = unit_q[..., 1]
        y = unit_q[..., 2]
        z = unit_q[..., 3]

        row0 = jnp.stack(
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], axis=-1
        )
        row1 = jnp.stack(
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], axis=-1
        )
        row2 = jnp.stack(
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1
        )
        return jnp.stack([row0, row1, row2], axis=-2)

    def matrix_to_axis_angle(self, R: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Convert rotation matrix(es) to axis-angle representation.

        Computes the angle via ``atan2(||v||, (tr(R) - 1) / 2)`` to preserve
        precision near angle ``0`` and keep gradients finite at ``R = I`` and
        angle ``pi``.

        Args:
            R: Rotation matrix of shape ``(..., 3, 3)``.

        Returns:
            Tuple of ``(axis, angle)`` with shapes ``(..., 3)`` and ``(...,)``.
        """
        R_arr = jnp.asarray(R)
        v = 0.5 * jnp.stack(
            [
                R_arr[..., 2, 1] - R_arr[..., 1, 2],
                R_arr[..., 0, 2] - R_arr[..., 2, 0],
                R_arr[..., 1, 0] - R_arr[..., 0, 1],
            ],
            axis=-1,
        )
        sin_theta = safe_norm(v, axis=-1)
        cos_theta = 0.5 * (jnp.trace(R_arr, axis1=-2, axis2=-1) - 1.0)
        angle = safe_atan2(sin_theta, cos_theta)

        regular = sin_theta > 1e-6
        safe_sin = jnp.where(regular, sin_theta, jnp.ones_like(sin_theta))[..., None]
        regular_axis = v / safe_sin

        pi_axis = _extract_pi_axis(R_arr, v)
        default_axis = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0], dtype=R_arr.dtype), v.shape)
        singular_axis = jnp.where((cos_theta < 0.0)[..., None], pi_axis, default_axis)
        axis = jnp.where(regular[..., None], regular_axis, singular_axis)
        return axis, angle

    def compose(self, g1: jax.Array, g2: jax.Array) -> jax.Array:
        """Group composition (matrix multiplication).

        Args:
            g1: First rotation matrix ``(..., 3, 3)``.
            g2: Second rotation matrix ``(..., 3, 3)``.

        Returns:
            Composed rotation ``g1 @ g2``.
        """
        return g1 @ g2

    def inverse(self, g: jax.Array) -> jax.Array:
        """Group inverse (transpose for orthogonal matrices).

        Args:
            g: Rotation matrix ``(..., 3, 3)``.

        Returns:
            Inverse rotation (matrix transpose over the last two axes).
        """
        return jnp.swapaxes(g, -2, -1)

    def act_on_vector(self, g: jax.Array, v: jax.Array) -> jax.Array:
        """Group action on 3D vectors.

        Args:
            g: Rotation matrix ``(3, 3)`` or ``(..., 3, 3)``.
            v: 3D vector(s) ``(3,)`` or ``(..., 3)``.

        Returns:
            Rotated vector(s) ``g @ v``.
        """
        g_arr = jnp.asarray(g)
        v_arr = jnp.asarray(v)
        if g_arr.ndim == 2:
            return jnp.einsum("ij,...j->...i", g_arr, v_arr)
        if v_arr.ndim == g_arr.ndim - 1:
            return jnp.einsum("...ij,...j->...i", g_arr, v_arr)
        return jnp.einsum("...ij,...nj->...ni", g_arr, v_arr)

    def exp_map(self, tangent: jax.Array) -> jax.Array:
        """Exponential map from so(3) to SO(3) via Rodrigues' formula.

        Uses polynomial Taylor expansions of ``sin(theta) / theta`` and
        ``(1 - cos(theta)) / theta^2`` for small angles so both first- and
        second-order autodiff remain exact and finite at ``tangent = 0``.

        Args:
            tangent: Element(s) of so(3) with shape ``(..., 3)``.

        Returns:
            Rotation matrix(es) with shape ``(..., 3, 3)``.
        """
        omega = jnp.asarray(tangent)
        theta_sq = jnp.sum(omega * omega, axis=-1)
        small = theta_sq < 1e-4
        theta_sq_safe = jnp.where(small, jnp.ones_like(theta_sq), theta_sq)
        theta_safe = jnp.sqrt(theta_sq_safe)

        a_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0 - (theta_sq**3) / 5040.0
        b_taylor = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0 - (theta_sq**3) / 40320.0

        a_exact = jnp.sin(theta_safe) / theta_safe
        b_exact = (1.0 - jnp.cos(theta_safe)) / theta_sq_safe

        a = jnp.where(small, a_taylor, a_exact)[..., None, None]
        b = jnp.where(small, b_taylor, b_exact)[..., None, None]

        K = _skew_symmetric(omega)
        eye = jnp.broadcast_to(jnp.eye(3, dtype=omega.dtype), (*omega.shape[:-1], 3, 3))
        return eye + a * K + b * (K @ K)

    def log_map(self, R: jax.Array) -> jax.Array:
        """Logarithmic map from SO(3) to so(3).

        Uses a smooth small-angle series near ``R = I`` so gradients and
        Jacobians remain exact and finite at the identity, and falls back to
        the symmetric eigenvector axis near angle ``pi``.

        Args:
            R: Rotation matrix(es) of shape ``(..., 3, 3)``.

        Returns:
            Element(s) of so(3) (3D rotation vector) of shape ``(..., 3)``.
        """
        R_arr = jnp.asarray(R)
        v = 0.5 * jnp.stack(
            [
                R_arr[..., 2, 1] - R_arr[..., 1, 2],
                R_arr[..., 0, 2] - R_arr[..., 2, 0],
                R_arr[..., 1, 0] - R_arr[..., 0, 1],
            ],
            axis=-1,
        )
        sin_sq = jnp.sum(v * v, axis=-1)
        sin_theta = safe_sqrt(sin_sq)
        cos_theta = 0.5 * (jnp.trace(R_arr, axis1=-2, axis2=-1) - 1.0)
        angle = safe_atan2(sin_theta, cos_theta)

        small = (sin_sq < 1e-6) & (cos_theta > 0.0)
        near_pi = (sin_sq < 1e-6) & (cos_theta <= 0.0)

        # Near R = I: theta / sin(theta) = 1 + sin^2/6 + 3*sin^4/40
        small_scale = 1.0 + sin_sq / 6.0 + (3.0 / 40.0) * (sin_sq * sin_sq)
        safe_sin = jnp.where(small | near_pi, jnp.ones_like(sin_theta), sin_theta)
        regular_scale = angle / safe_sin
        scale = jnp.where(small, small_scale, regular_scale)[..., None]

        regular_vec = scale * v
        pi_vec = angle[..., None] * _extract_pi_axis(R_arr, v)
        return jnp.where(near_pi[..., None], pi_vec, regular_vec)

    def _skew_symmetric(self, v: jax.Array) -> jax.Array:
        """Convert 3D vector to skew-symmetric matrix."""
        return _skew_symmetric(v)


class SE3Group:
    """Special Euclidean Group SE(3) - 3D rotations and translations.

    Represents rigid body transformations in 3D space.
    """

    def __init__(self) -> None:
        """Initialize SE(3) group."""
        self.so3 = SO3Group()
        self.dimension = 6  # 3 for rotation + 3 for translation
        self.matrix_size = 4  # 4x4 homogeneous matrices

    def identity(self) -> jax.Array:
        """Identity element of SE(3)."""
        return jnp.eye(4)

    def from_rotation_translation(self, R: jax.Array, t: jax.Array) -> jax.Array:
        """Construct SE(3) element(s) from rotation(s) and translation(s).

        Supports both unbatched ``(3, 3)``/``(3,)`` and batched
        ``(..., 3, 3)``/``(..., 3)`` inputs.

        Args:
            R: Rotation matrix(es) of shape ``(..., 3, 3)``.
            t: Translation vector(s) of shape ``(..., 3)``.

        Returns:
            Homogeneous transformation matrix(es) of shape ``(..., 4, 4)``.
        """
        R_arr = jnp.asarray(R)
        t_arr = jnp.asarray(t, dtype=R_arr.dtype)
        batch_shape = R_arr.shape[:-2]
        transform = jnp.zeros((*batch_shape, 4, 4), dtype=R_arr.dtype)
        transform = transform.at[..., :3, :3].set(R_arr)
        transform = transform.at[..., :3, 3].set(t_arr)
        return transform.at[..., 3, 3].set(1.0)

    def from_quaternion_translation(self, q: jax.Array, t: jax.Array) -> jax.Array:
        """Construct SE(3) element(s) from quaternion(s) ``[w, x, y, z]`` and translation(s).

        Args:
            q: Quaternion array ``(..., 4)`` in scalar-first ``[w, x, y, z]`` order.
            t: Translation vector(s) ``(..., 3)``.

        Returns:
            Homogeneous transformation matrix(es) of shape ``(..., 4, 4)``.
        """
        R = self.so3.quaternion_to_matrix(q)
        return self.from_rotation_translation(R, t)

    def to_rotation_translation(self, T: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Extract rotation(s) and translation(s) from SE(3) element(s).

        Args:
            T: Transformation matrix(es) of shape ``(..., 4, 4)``.

        Returns:
            Tuple of ``(R, t)`` with shapes ``(..., 3, 3)`` and ``(..., 3)``.
        """
        T_arr = jnp.asarray(T)
        return T_arr[..., :3, :3], T_arr[..., :3, 3]

    def compose(self, g1: jax.Array, g2: jax.Array) -> jax.Array:
        """Group composition for SE(3).

        Args:
            g1: First transformation matrix ``(..., 4, 4)``.
            g2: Second transformation matrix ``(..., 4, 4)``.

        Returns:
            Composed transformation ``g1 @ g2``.
        """
        return g1 @ g2

    def inverse(self, g: jax.Array) -> jax.Array:
        """Group inverse for SE(3).

        Args:
            g: Transformation matrix ``(..., 4, 4)``.

        Returns:
            Inverse transformation ``(..., 4, 4)``.
        """
        R, t = self.to_rotation_translation(g)
        R_inv = jnp.swapaxes(R, -2, -1)
        t_inv = -jnp.einsum("...ij,...j->...i", R_inv, t)
        return self.from_rotation_translation(R_inv, t_inv)

    def act_on_point(self, g: jax.Array, p: jax.Array) -> jax.Array:
        """Apply rigid transformation ``g`` to single or batched 3D points.

        Supports:
        - unbatched ``g: (4, 4)`` with ``p: (3,)`` or ``p: (..., 3)``;
        - batched ``g: (..., 4, 4)`` with matching ``p: (..., 3)`` or point
          clouds ``p: (..., N, 3)``.

        Args:
            g: SE(3) transformation matrix(es) ``(..., 4, 4)``.
            p: 3D point(s) ``(..., 3)``.

        Returns:
            Transformed point(s) with the same shape as ``p``.
        """
        R, t = self.to_rotation_translation(g)
        p_arr = jnp.asarray(p)
        if R.ndim == 2:
            return jnp.einsum("ij,...j->...i", R, p_arr) + t
        if p_arr.ndim == R.ndim - 1:
            return jnp.einsum("...ij,...j->...i", R, p_arr) + t
        return jnp.einsum("...ij,...nj->...ni", R, p_arr) + t[..., None, :]

    def act_on_vector(self, g: jax.Array, v: jax.Array) -> jax.Array:
        """Apply only the rotational part of ``g`` to 3D vector(s) (no translation).

        Args:
            g: SE(3) transformation matrix(es) ``(..., 4, 4)``.
            v: 3D vector(s) ``(..., 3)``.

        Returns:
            Rotated vector(s) with the same shape as ``v``.
        """
        R, _ = self.to_rotation_translation(g)
        return self.so3.act_on_vector(R, v)

    def adjoint_action(self, g: jax.Array, xi: jax.Array) -> jax.Array:
        """Adjoint action of SE(3) on its Lie algebra se(3).

        Args:
            g: SE(3) group element ``(..., 4, 4)``.
            xi: se(3) algebra element ``(..., 6)`` ordered as ``[rho, phi]``.

        Returns:
            Transformed algebra element of shape ``(..., 6)``.
        """
        R, t = self.to_rotation_translation(g)
        rho = xi[..., :3]
        phi = xi[..., 3:]

        R_phi = jnp.einsum("...ij,...j->...i", R, phi)
        R_rho = jnp.einsum("...ij,...j->...i", R, rho)
        adj_rho = R_rho + jnp.cross(t, R_phi)
        return jnp.concatenate([adj_rho, R_phi], axis=-1)


# JAX pytree registration
def _so3_tree_flatten(_group):
    """Flatten an SO(3) group into empty pytree leaves (stateless)."""
    return (), None


def _so3_tree_unflatten(_aux_data, _children):
    """Reconstruct an SO(3) group from its empty pytree representation."""
    return SO3Group()


def _se3_tree_flatten(_group):
    """Flatten an SE(3) group into empty pytree leaves (stateless)."""
    return (), None


def _se3_tree_unflatten(_aux_data, _children):
    """Reconstruct an SE(3) group from its empty pytree representation."""
    return SE3Group()


# Register groups as JAX pytrees
jax.tree_util.register_pytree_node(SO3Group, _so3_tree_flatten, _so3_tree_unflatten)
jax.tree_util.register_pytree_node(SE3Group, _se3_tree_flatten, _se3_tree_unflatten)
