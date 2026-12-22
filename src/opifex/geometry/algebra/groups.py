"""Group theory for Lie groups in geometry.

This module implements common Lie groups used in geometric deep learning and
robotics state estimation, including SO(2), SE(2), SO(3), and SE(3) for 2D/3D
rotations and rigid transformations (Solà, Deray & Atchuthan 2018), along with
proper principal-axis frame rotations for multi-start rigid alignment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from substrax.math import safe_atan2, safe_norm, safe_sqrt


if TYPE_CHECKING:
    from jax.typing import DTypeLike


def _working_float_dtype(*dtypes: DTypeLike) -> jnp.dtype:
    """Promote ``dtypes`` to at least ``float32`` safely under strict dtype promotion."""
    with jax.numpy_dtype_promotion("standard"):
        return jnp.result_type(*dtypes, jnp.float32)


def _valid_mask_and_weights(
    weights: jax.Array | None,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Derive a boolean validity mask in native weight dtype and sanitized positive weights."""
    zero = jnp.asarray(0.0, dtype=dtype)
    if weights is None:
        return jnp.ones(shape, dtype=jnp.bool_), jnp.ones(shape, dtype=dtype)
    w_raw = _as_array(weights)
    if w_raw.dtype == jnp.bool_:
        valid = w_raw
        w_pos = w_raw.astype(dtype)
        return valid, w_pos
    valid = w_raw > jnp.asarray(0, dtype=w_raw.dtype)
    w_safe = jnp.where(valid, w_raw, jnp.zeros((), dtype=w_raw.dtype))
    w_pos = w_safe if w_safe.dtype == dtype else w_safe.astype(dtype)
    return valid, jnp.where(valid, w_pos, zero)


def _sanitize_and_cast(
    arr: jax.Array,
    valid_xyz: jax.Array,
    dtype: jnp.dtype,
    *,
    preserve_finite_masked: bool = False,
) -> jax.Array:
    """Sanitize masked non-finite entries in native dtype before any cast (debug_nans-safe)."""
    keep = (valid_xyz | jnp.isfinite(arr)) if preserve_finite_masked else valid_xyz
    safe_raw = jnp.where(keep, arr, jnp.zeros((), dtype=arr.dtype))
    return safe_raw if safe_raw.dtype == dtype else safe_raw.astype(dtype)


def _as_array(x: jax.Array) -> jax.Array:
    """Return ``x`` unchanged if already a ``jax.Array`` (avoids spurious debug_nans casts)."""
    return x if isinstance(x, jax.Array) else jnp.asarray(x)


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
    col = jnp.einsum("...ij,...j->...i", sym, one_hot, precision=jax.lax.Precision.HIGHEST)
    col_norm = safe_norm(col, axis=-1, keepdims=True)
    default_axis = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0], dtype=R.dtype), col.shape)
    valid = col_norm > 1e-7
    safe_denom = jnp.where(valid, col_norm, jnp.ones_like(col_norm))
    axis = jnp.where(valid, col / safe_denom, default_axis)
    align = jnp.sum(axis * skew_vec, axis=-1, keepdims=True)
    return axis * jnp.where(align < 0.0, -1.0, 1.0)


@jax.custom_jvp
def _safe_eigh_3x3(sym: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Symmetric 3x3 eigendecomposition with degeneracy-safe forward/reverse AD."""
    return jnp.linalg.eigh(sym)


def _safe_eigh_3x3_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Custom JVP zeroing singular ``1 / (w_j - w_i)`` couplings on repeated eigenvalues."""
    (sym,) = primals
    (sym_dot,) = tangents
    sym_clean = 0.5 * (sym + jnp.swapaxes(sym, -2, -1))
    sym_dot_clean = 0.5 * (sym_dot + jnp.swapaxes(sym_dot, -2, -1))
    w, v = jnp.linalg.eigh(sym_clean)

    dtype = w.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    n = sym_clean.shape[-1]
    eye_n = jnp.eye(n, dtype=jnp.bool_)
    delta_w = w[..., None, :] - w[..., :, None]
    scale = jnp.maximum(one, jnp.max(jnp.abs(w), axis=-1, keepdims=True))[..., None]
    tol = jnp.asarray(16.0 * float(jnp.finfo(dtype).eps), dtype=dtype) * scale
    non_deg = (~eye_n) & (jnp.abs(delta_w) > tol)
    safe_delta = jnp.where(non_deg, delta_w, one)
    f_mat = jnp.where(non_deg, one / safe_delta, zero)

    vt_adot = jnp.matmul(
        jnp.swapaxes(v, -2, -1), sym_dot_clean, precision=jax.lax.Precision.HIGHEST
    )
    vt_adot_v = jnp.matmul(vt_adot, v, precision=jax.lax.Precision.HIGHEST)
    dw = jnp.diagonal(vt_adot_v, axis1=-2, axis2=-1)
    dv = jnp.matmul(v, f_mat * vt_adot_v, precision=jax.lax.Precision.HIGHEST)
    return (w, v), (dw, dv)


_safe_eigh_3x3.defjvp(_safe_eigh_3x3_jvp)


@jax.custom_jvp
def _safe_svd_3x3(mat: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Square 3x3 SVD with degeneracy-safe forward and reverse autodiff."""
    u, s, vh = jnp.linalg.svd(mat, full_matrices=True)
    return u, s, vh


def _safe_svd_3x3_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """Custom JVP zeroing singular ``1 / (s_j^2 - s_i^2)`` couplings on repeated singular values."""
    (mat,) = primals
    (mat_dot,) = tangents
    u, s, vh = jnp.linalg.svd(mat, full_matrices=True)

    dtype = s.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    n = mat.shape[-1]
    eye_n = jnp.eye(n, dtype=jnp.bool_)

    # dP = U^T dA V
    ut_adot = jnp.matmul(jnp.swapaxes(u, -2, -1), mat_dot, precision=jax.lax.Precision.HIGHEST)
    dp = jnp.matmul(ut_adot, jnp.swapaxes(vh, -2, -1), precision=jax.lax.Precision.HIGHEST)
    dp_t = jnp.swapaxes(dp, -2, -1)
    ds = jnp.diagonal(dp, axis1=-2, axis2=-1)

    s_sq = s * s
    delta_s2 = s_sq[..., None, :] - s_sq[..., :, None]
    scale = jnp.maximum(one, jnp.max(s_sq, axis=-1, keepdims=True))[..., None]
    tol = jnp.asarray(16.0 * float(jnp.finfo(dtype).eps), dtype=dtype) * scale
    non_deg = (~eye_n) & (jnp.abs(delta_s2) > tol)
    safe_delta = jnp.where(non_deg, delta_s2, one)
    f_mat = jnp.where(non_deg, one / safe_delta, zero)

    s_row = s[..., None, :]
    s_col = s[..., :, None]
    omega_u = f_mat * (dp * s_row + s_col * dp_t)
    omega_v = f_mat * (s_col * dp + dp_t * s_row)

    du = jnp.matmul(u, omega_u, precision=jax.lax.Precision.HIGHEST)
    dvh = -jnp.matmul(omega_v, vh, precision=jax.lax.Precision.HIGHEST)
    return (u, s, vh), (du, ds, dvh)


_safe_svd_3x3.defjvp(_safe_svd_3x3_jvp)


def kabsch_rotation(
    source: jax.Array,
    target: jax.Array,
    weights: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute the optimal proper rigid transform ``(R, t)`` aligning ``source`` to ``target``.

    Solves the weighted orthogonal Procrustes problem (Kabsch 1976; Umeyama 1991)
    minimizing ``sum_i w_i || R @ source_i + t - target_i ||^2`` over ``R in SO(3)``
    with explicit reflection correction (``det(R) == +1``), double-``where``
    sanitization of zero-weighted rows (immune to masked ``NaN``/``Inf``), and
    degeneracy-safe forward/reverse autodiff.

    Args:
        source: Moving point coordinates of shape ``(..., N, 3)``.
        target: Reference point coordinates of shape ``(..., N, 3)``.
        weights: Optional non-negative per-point weights of shape ``(..., N)``.

    Returns:
        Tuple ``(R, t)`` where ``R`` has shape ``(..., 3, 3)`` (proper rotation
        in ``SO(3)``) and ``t`` has shape ``(..., 3)``, such that
        ``source @ swapaxes(R, -2, -1) + t[..., None, :]`` aligns ``source``
        onto ``target``.
    """
    src_raw = _as_array(source)
    tgt_raw = _as_array(target)
    dtype = _working_float_dtype(src_raw.dtype, tgt_raw.dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    valid, w_pos = _valid_mask_and_weights(weights, src_raw.shape[:-1], dtype)
    valid_xyz = valid[..., None]
    safe_src = _sanitize_and_cast(src_raw, valid_xyz, dtype)
    safe_tgt = _sanitize_and_cast(tgt_raw, valid_xyz, dtype)

    w_sum = jnp.sum(w_pos, axis=-1, keepdims=True)
    has_weight = w_sum > zero
    safe_w_sum = jnp.where(has_weight, w_sum, one)
    w_norm = jnp.where(has_weight, w_pos / safe_w_sum, zero)

    src_center = jnp.sum(safe_src * w_norm[..., None], axis=-2, keepdims=True)
    tgt_center = jnp.sum(safe_tgt * w_norm[..., None], axis=-2, keepdims=True)
    src_centered = jnp.where(valid_xyz, safe_src - src_center, zero)
    tgt_centered = jnp.where(valid_xyz, safe_tgt - tgt_center, zero)

    # Cross-covariance H = sum_i w_i * tgt_c_i @ src_c_i^T in (..., 3, 3).
    cov = jnp.matmul(
        jnp.swapaxes(tgt_centered, -2, -1),
        w_norm[..., None] * src_centered,
        precision=jax.lax.Precision.HIGHEST,
    )
    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=dtype), cov.shape)
    has_weight_mat = has_weight[..., None]
    cov_safe = jnp.where(has_weight_mat, cov, eye3)

    u, _, vh = _safe_svd_3x3(cov_safe)
    rot_raw = jnp.matmul(u, vh, precision=jax.lax.Precision.HIGHEST)
    det_sign = jnp.where(jnp.linalg.det(rot_raw) < zero, -one, one)
    diag = jnp.stack([jnp.ones_like(det_sign), jnp.ones_like(det_sign), det_sign], axis=-1)
    u_corr = u * diag[..., None, :]
    rot = jnp.matmul(u_corr, vh, precision=jax.lax.Precision.HIGHEST)
    rot = jnp.where(has_weight_mat, rot, eye3)

    src_mean = jnp.squeeze(src_center, axis=-2)
    tgt_mean = jnp.squeeze(tgt_center, axis=-2)
    rotated_src_mean = jnp.einsum(
        "...ij,...j->...i", rot, src_mean, precision=jax.lax.Precision.HIGHEST
    )
    trans = jnp.where(has_weight, tgt_mean - rotated_src_mean, zero)
    return rot, trans


def weighted_kabsch_align(
    source: jax.Array,
    target: jax.Array,
    weights: jax.Array | None = None,
    *,
    stop_gradient: bool = False,
) -> jax.Array:
    """Superimpose ``source`` onto ``target`` using the weighted Kabsch-Umeyama transform.

    Args:
        source: Moving point coordinates of shape ``(..., N, 3)``.
        target: Reference point coordinates of shape ``(..., N, 3)``.
        weights: Optional non-negative per-point weights of shape ``(..., N)``.
        stop_gradient: If ``True``, stops gradients through the fitted ``(R, t)``
            parameters while preserving linear gradients through ``source``
            (as in rigid-aligned coordinate diffusion losses).

    Returns:
        Aligned coordinates of shape ``(..., N, 3)``.
    """
    rot, trans = kabsch_rotation(source, target, weights)
    if stop_gradient:
        rot = jax.lax.stop_gradient(rot)
        trans = jax.lax.stop_gradient(trans)
    src_raw = _as_array(source)
    if weights is not None:
        w_raw = _as_array(weights)
        valid_xyz = (
            w_raw if w_raw.dtype == jnp.bool_ else (w_raw > jnp.asarray(0, dtype=w_raw.dtype))
        )[..., None]
        src = _sanitize_and_cast(src_raw, valid_xyz, rot.dtype, preserve_finite_masked=True)
    else:
        src = src_raw if src_raw.dtype == rot.dtype else src_raw.astype(rot.dtype)
    return (
        jnp.matmul(src, jnp.swapaxes(rot, -2, -1), precision=jax.lax.Precision.HIGHEST)
        + trans[..., None, :]
    )


def principal_axis_rotations(
    coords: jax.Array,
    weights: jax.Array | None = None,
) -> jax.Array:
    """Compute the four proper SO(3) principal-axis alignment frames (Klein V4).

    Builds a right-handed orthonormal eigenvector frame from the (optionally
    weighted) covariance matrix of ``coords`` and generates the four proper
    rotations obtained by applying the Klein four-group sign flips
    ``{(+,+,+), (+,-,-), (-,+,-), (-,-,+)}``. Zero-weighted rows are sanitized
    before centroid and covariance reductions, all-zero weights return canonical
    Klein-``V4`` identity frames, and degenerate eigenvalues yield finite
    forward- and reverse-mode derivatives.

    Args:
        coords: Point cloud coordinates of shape ``(N, 3)``.
        weights: Optional non-negative per-point weights of shape ``(N,)``.

    Returns:
        Array of shape ``(4, 3, 3)`` whose slices are proper rotation matrices
        in SO(3) (``det == +1``, ``R @ R.T == I``).
    """
    pts_raw = _as_array(coords)
    dtype = _working_float_dtype(pts_raw.dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    valid, w_pos = _valid_mask_and_weights(weights, (pts_raw.shape[0],), dtype)
    safe_pts = _sanitize_and_cast(pts_raw, valid[:, None], dtype)

    w_sum = jnp.sum(w_pos)
    has_weight = w_sum > zero
    safe_w_sum = jnp.where(has_weight, w_sum, one)
    w_norm = jnp.where(has_weight, w_pos / safe_w_sum, zero)

    center = jnp.sum(safe_pts * w_norm[:, None], axis=0)
    centered = jnp.where(valid[:, None], safe_pts - center, zero)
    cov = jnp.matmul(
        centered.T,
        w_norm[:, None] * centered,
        precision=jax.lax.Precision.HIGHEST,
    )
    _, eigvecs = _safe_eigh_3x3(cov)
    # Reverse column order to descending principal variance and enforce det = +1.
    raw_frame = eigvecs[:, ::-1]
    det = jnp.linalg.det(raw_frame)
    raw_frame = raw_frame.at[:, 0].set(raw_frame[:, 0] * jnp.where(det < zero, -one, one))
    frame = jnp.where(has_weight, raw_frame, jnp.eye(3, dtype=dtype))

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

    def random_element(
        self,
        key: jax.Array,
        batch_shape: tuple[int, ...] = (),
        dtype: DTypeLike | None = None,
    ) -> jax.Array:
        """Generate Haar-uniform random rotation matrix(es) on SO(3).

        Uses the Mezzadri (2007) QR sign-normalization procedure to draw
        uniformly distributed orthogonal matrices in O(3) and maps reflections
        bijectively into SO(3).

        Args:
            key: JAX random key.
            batch_shape: Optional leading batch dimensions (default ``()``).
            dtype: Optional floating-point output dtype (defaults to JAX's
                canonical float dtype).

        Returns:
            Random proper rotation matrix(es) of shape ``(*batch_shape, 3, 3)``
            with ``det == +1``.
        """
        target_dtype = jax.dtypes.canonicalize_dtype(jnp.float_ if dtype is None else dtype)
        work_dtype = _working_float_dtype(target_dtype)
        random_matrix = jax.random.normal(key, (*batch_shape, 3, 3), dtype=work_dtype)
        q, r = jnp.linalg.qr(random_matrix)
        zero = jnp.zeros((), dtype=q.dtype)
        one = jnp.ones((), dtype=q.dtype)
        diag = jnp.diagonal(r, axis1=-2, axis2=-1)
        signs = jnp.where(diag >= zero, one, -one)
        q = q * signs[..., None, :]
        det_q = jnp.linalg.det(q)
        flip = jnp.where(det_q < zero, -one, one)[..., None]
        rot = q.at[..., :, 0].set(q[..., :, 0] * flip)
        return rot if rot.dtype == target_dtype else rot.astype(target_dtype)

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
        return jnp.matmul(g1, g2, precision=jax.lax.Precision.HIGHEST)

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
            return jnp.einsum("ij,...j->...i", g_arr, v_arr, precision=jax.lax.Precision.HIGHEST)
        if v_arr.ndim == g_arr.ndim - 1:
            return jnp.einsum("...ij,...j->...i", g_arr, v_arr, precision=jax.lax.Precision.HIGHEST)
        return jnp.einsum("...ij,...nj->...ni", g_arr, v_arr, precision=jax.lax.Precision.HIGHEST)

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
        return eye + a * K + b * jnp.matmul(K, K, precision=jax.lax.Precision.HIGHEST)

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
        return jnp.matmul(g1, g2, precision=jax.lax.Precision.HIGHEST)

    def inverse(self, g: jax.Array) -> jax.Array:
        """Group inverse for SE(3).

        Args:
            g: Transformation matrix ``(..., 4, 4)``.

        Returns:
            Inverse transformation ``(..., 4, 4)``.
        """
        R, t = self.to_rotation_translation(g)
        R_inv = jnp.swapaxes(R, -2, -1)
        t_inv = -jnp.einsum("...ij,...j->...i", R_inv, t, precision=jax.lax.Precision.HIGHEST)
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
            return jnp.einsum("ij,...j->...i", R, p_arr, precision=jax.lax.Precision.HIGHEST) + t
        if p_arr.ndim == R.ndim - 1:
            return jnp.einsum("...ij,...j->...i", R, p_arr, precision=jax.lax.Precision.HIGHEST) + t
        return (
            jnp.einsum("...ij,...nj->...ni", R, p_arr, precision=jax.lax.Precision.HIGHEST)
            + t[..., None, :]
        )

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

        R_phi = jnp.einsum("...ij,...j->...i", R, phi, precision=jax.lax.Precision.HIGHEST)
        R_rho = jnp.einsum("...ij,...j->...i", R, rho, precision=jax.lax.Precision.HIGHEST)
        adj_rho = R_rho + jnp.cross(t, R_phi)
        return jnp.concatenate([adj_rho, R_phi], axis=-1)

    def exp_map(self, tangent: jax.Array) -> jax.Array:
        """Exponential map from se(3) to SE(3) via the exact left Jacobian.

        Tangent vectors use ``[rho, phi]`` ordering (3D translation velocity
        followed by 3D rotation vector), matching :meth:`adjoint_action`.
        Uses 4-term Taylor expansions for ``||phi||^2 < 1e-4`` so first- and
        second-order autodiff remain exact and finite at the identity.

        Args:
            tangent: Element(s) of se(3) with shape ``(..., 6)`` as ``[rho, phi]``.

        Returns:
            Homogeneous transformation matrix(es) of shape ``(..., 4, 4)``.
        """
        xi = jnp.asarray(tangent)
        rho = xi[..., :3]
        phi = xi[..., 3:]
        theta_sq = jnp.sum(phi * phi, axis=-1)
        small = theta_sq < 1e-4
        theta_sq_safe = jnp.where(small, jnp.ones_like(theta_sq), theta_sq)
        theta_safe = jnp.sqrt(theta_sq_safe)

        a_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0 - (theta_sq**3) / 5040.0
        b_taylor = 0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0 - (theta_sq**3) / 40320.0
        c_taylor = (
            1.0 / 6.0 - theta_sq / 120.0 + (theta_sq * theta_sq) / 5040.0 - (theta_sq**3) / 362880.0
        )

        a_exact = jnp.sin(theta_safe) / theta_safe
        b_exact = (1.0 - jnp.cos(theta_safe)) / theta_sq_safe
        c_exact = (theta_safe - jnp.sin(theta_safe)) / (theta_sq_safe * theta_safe)

        a = jnp.where(small, a_taylor, a_exact)[..., None, None]
        b = jnp.where(small, b_taylor, b_exact)[..., None, None]
        c = jnp.where(small, c_taylor, c_exact)[..., None, None]

        K = _skew_symmetric(phi)
        K2 = jnp.matmul(K, K, precision=jax.lax.Precision.HIGHEST)
        eye = jnp.broadcast_to(jnp.eye(3, dtype=xi.dtype), (*xi.shape[:-1], 3, 3))
        R = eye + a * K + b * K2
        V = eye + b * K + c * K2
        t = jnp.einsum("...ij,...j->...i", V, rho, precision=jax.lax.Precision.HIGHEST)
        return self.from_rotation_translation(R, t)

    def log_map(self, T: jax.Array) -> jax.Array:
        """Logarithmic map from SE(3) to se(3) via the exact inverse left Jacobian.

        Returns ``[rho, phi]`` tangent coordinates matching :meth:`exp_map` and
        :meth:`adjoint_action`, with smooth Taylor-series continuation near
        ``phi = 0`` and nonsingular half-angle evaluation near ``||phi|| = pi``.

        Args:
            T: Homogeneous transformation matrix(es) of shape ``(..., 4, 4)``.

        Returns:
            Element(s) of se(3) with shape ``(..., 6)`` as ``[rho, phi]``.
        """
        R, t = self.to_rotation_translation(T)
        phi = self.so3.log_map(R)
        theta_sq = jnp.sum(phi * phi, axis=-1)
        small = theta_sq < 1e-4
        theta_sq_safe = jnp.where(small, jnp.ones_like(theta_sq), theta_sq)
        theta_safe = jnp.sqrt(theta_sq_safe)
        half_theta = 0.5 * theta_safe

        d_taylor = 1.0 / 12.0 + theta_sq / 720.0 + (theta_sq * theta_sq) / 30240.0
        d_exact = (1.0 - half_theta * jnp.cos(half_theta) / jnp.sin(half_theta)) / theta_sq_safe
        d = jnp.where(small, d_taylor, d_exact)[..., None, None]

        K = _skew_symmetric(phi)
        eye = jnp.broadcast_to(jnp.eye(3, dtype=phi.dtype), (*phi.shape[:-1], 3, 3))
        V_inv = eye - 0.5 * K + d * jnp.matmul(K, K, precision=jax.lax.Precision.HIGHEST)
        rho = jnp.einsum("...ij,...j->...i", V_inv, t, precision=jax.lax.Precision.HIGHEST)
        return jnp.concatenate([rho, phi], axis=-1)


class SO2Group:
    """Special Orthogonal Group SO(2) - 2D planar rotations.

    Represents proper 2x2 rotation matrices with determinant +1.
    """

    def __init__(self) -> None:
        """Initialize SO(2) group."""
        self.dimension = 1  # Manifold dimension
        self.matrix_size = 2  # 2x2 rotation matrices

    def identity(self) -> jax.Array:
        """Identity element of SO(2)."""
        return jnp.eye(2)

    def random_element(self, key: jax.Array) -> jax.Array:
        """Generate a Haar-uniform random rotation matrix on SO(2).

        Args:
            key: JAX random key.

        Returns:
            Random 2x2 proper rotation matrix with ``det == +1``.
        """
        theta = jax.random.uniform(key, shape=(), minval=-jnp.pi, maxval=jnp.pi)
        return self.from_angle(theta)

    def from_angle(self, theta: jax.Array) -> jax.Array:
        """Construct SO(2) rotation matrix(es) from angle(s) in radians.

        Args:
            theta: Rotation angle(s) of shape ``(...)``.

        Returns:
            Rotation matrix(es) of shape ``(..., 2, 2)``.
        """
        angle = jnp.asarray(theta)
        c = jnp.cos(angle)
        s = jnp.sin(angle)
        row0 = jnp.stack([c, -s], axis=-1)
        row1 = jnp.stack([s, c], axis=-1)
        return jnp.stack([row0, row1], axis=-2)

    def to_angle(self, R: jax.Array) -> jax.Array:
        """Extract rotation angle(s) in ``[-pi, pi]`` from SO(2) matrix(es).

        Args:
            R: Rotation matrix(es) of shape ``(..., 2, 2)``.

        Returns:
            Rotation angle(s) in radians of shape ``(...)``.
        """
        R_arr = jnp.asarray(R)
        return safe_atan2(R_arr[..., 1, 0], R_arr[..., 0, 0])

    def compose(self, g1: jax.Array, g2: jax.Array) -> jax.Array:
        """Group composition (matrix multiplication).

        Args:
            g1: First rotation matrix ``(..., 2, 2)``.
            g2: Second rotation matrix ``(..., 2, 2)``.

        Returns:
            Composed rotation ``g1 @ g2``.
        """
        return jnp.matmul(g1, g2, precision=jax.lax.Precision.HIGHEST)

    def inverse(self, g: jax.Array) -> jax.Array:
        """Group inverse (transpose for orthogonal matrices).

        Args:
            g: Rotation matrix ``(..., 2, 2)``.

        Returns:
            Inverse rotation (matrix transpose over the last two axes).
        """
        return jnp.swapaxes(g, -2, -1)

    def act_on_vector(self, g: jax.Array, v: jax.Array) -> jax.Array:
        """Group action on 2D vectors.

        Args:
            g: Rotation matrix ``(2, 2)`` or ``(..., 2, 2)``.
            v: 2D vector(s) ``(2,)`` or ``(..., 2)``.

        Returns:
            Rotated vector(s) ``g @ v``.
        """
        g_arr = jnp.asarray(g)
        v_arr = jnp.asarray(v)
        if g_arr.ndim == 2:
            return jnp.einsum("ij,...j->...i", g_arr, v_arr, precision=jax.lax.Precision.HIGHEST)
        if v_arr.ndim == g_arr.ndim - 1:
            return jnp.einsum("...ij,...j->...i", g_arr, v_arr, precision=jax.lax.Precision.HIGHEST)
        return jnp.einsum("...ij,...nj->...ni", g_arr, v_arr, precision=jax.lax.Precision.HIGHEST)

    def exp_map(self, tangent: jax.Array) -> jax.Array:
        """Exponential map from so(2) to SO(2).

        Args:
            tangent: Element(s) of so(2) with shape ``(..., 1)`` or ``(...)``.

        Returns:
            Rotation matrix(es) with shape ``(..., 2, 2)``.
        """
        xi = jnp.asarray(tangent)
        theta = xi[..., 0] if xi.ndim > 0 and xi.shape[-1] == 1 else xi
        return self.from_angle(theta)

    def log_map(self, R: jax.Array) -> jax.Array:
        """Logarithmic map from SO(2) to so(2).

        Args:
            R: Rotation matrix(es) of shape ``(..., 2, 2)``.

        Returns:
            Element(s) of so(2) of shape ``(..., 1)``.
        """
        return self.to_angle(R)[..., None]


class SE2Group:
    """Special Euclidean Group SE(2) - 2D planar rotations and translations.

    Represents planar rigid body transformations as 3x3 homogeneous matrices
    with se(2) tangent ordering ``[vx, vy, theta]`` matching :class:`SE3Group`.
    """

    def __init__(self) -> None:
        """Initialize SE(2) group."""
        self.so2 = SO2Group()
        self.dimension = 3  # 2 for translation + 1 for rotation
        self.matrix_size = 3  # 3x3 homogeneous matrices

    def identity(self) -> jax.Array:
        """Identity element of SE(2)."""
        return jnp.eye(3)

    def from_rotation_translation(self, R: jax.Array, t: jax.Array) -> jax.Array:
        """Construct SE(2) element(s) from rotation(s) and translation(s).

        Args:
            R: Rotation matrix(es) of shape ``(..., 2, 2)``.
            t: Translation vector(s) of shape ``(..., 2)``.

        Returns:
            Homogeneous transformation matrix(es) of shape ``(..., 3, 3)``.
        """
        R_arr = jnp.asarray(R)
        t_arr = jnp.asarray(t, dtype=R_arr.dtype)
        batch_shape = R_arr.shape[:-2]
        transform = jnp.zeros((*batch_shape, 3, 3), dtype=R_arr.dtype)
        transform = transform.at[..., :2, :2].set(R_arr)
        transform = transform.at[..., :2, 2].set(t_arr)
        return transform.at[..., 2, 2].set(1.0)

    def from_angle_translation(self, theta: jax.Array, t: jax.Array) -> jax.Array:
        """Construct SE(2) element(s) from planar angle(s) and translation(s).

        Args:
            theta: Heading angle(s) in radians ``(...)``.
            t: Translation vector(s) ``(..., 2)``.

        Returns:
            Homogeneous transformation matrix(es) of shape ``(..., 3, 3)``.
        """
        return self.from_rotation_translation(self.so2.from_angle(theta), t)

    def to_rotation_translation(self, T: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Extract rotation(s) and translation(s) from SE(2) element(s).

        Args:
            T: Transformation matrix(es) of shape ``(..., 3, 3)``.

        Returns:
            Tuple of ``(R, t)`` with shapes ``(..., 2, 2)`` and ``(..., 2)``.
        """
        T_arr = jnp.asarray(T)
        return T_arr[..., :2, :2], T_arr[..., :2, 2]

    def to_angle_translation(self, T: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Extract heading angle(s) and translation(s) from SE(2) element(s).

        Args:
            T: Transformation matrix(es) of shape ``(..., 3, 3)``.

        Returns:
            Tuple of ``(theta, t)`` with shapes ``(...)`` and ``(..., 2)``.
        """
        R, t = self.to_rotation_translation(T)
        return self.so2.to_angle(R), t

    def compose(self, g1: jax.Array, g2: jax.Array) -> jax.Array:
        """Group composition for SE(2).

        Args:
            g1: First transformation matrix ``(..., 3, 3)``.
            g2: Second transformation matrix ``(..., 3, 3)``.

        Returns:
            Composed transformation ``g1 @ g2``.
        """
        return jnp.matmul(g1, g2, precision=jax.lax.Precision.HIGHEST)

    def inverse(self, g: jax.Array) -> jax.Array:
        """Group inverse for SE(2).

        Args:
            g: Transformation matrix ``(..., 3, 3)``.

        Returns:
            Inverse transformation ``(..., 3, 3)``.
        """
        R, t = self.to_rotation_translation(g)
        R_inv = jnp.swapaxes(R, -2, -1)
        t_inv = -jnp.einsum("...ij,...j->...i", R_inv, t, precision=jax.lax.Precision.HIGHEST)
        return self.from_rotation_translation(R_inv, t_inv)

    def act_on_point(self, g: jax.Array, p: jax.Array) -> jax.Array:
        """Apply planar rigid transformation ``g`` to single or batched 2D points.

        Args:
            g: SE(2) transformation matrix(es) ``(..., 3, 3)``.
            p: 2D point(s) ``(..., 2)``.

        Returns:
            Transformed point(s) with the same shape as ``p``.
        """
        R, t = self.to_rotation_translation(g)
        p_arr = jnp.asarray(p)
        if R.ndim == 2:
            return jnp.einsum("ij,...j->...i", R, p_arr, precision=jax.lax.Precision.HIGHEST) + t
        if p_arr.ndim == R.ndim - 1:
            return jnp.einsum("...ij,...j->...i", R, p_arr, precision=jax.lax.Precision.HIGHEST) + t
        return (
            jnp.einsum("...ij,...nj->...ni", R, p_arr, precision=jax.lax.Precision.HIGHEST)
            + t[..., None, :]
        )

    def act_on_vector(self, g: jax.Array, v: jax.Array) -> jax.Array:
        """Apply only the rotational part of ``g`` to 2D vector(s) (no translation).

        Args:
            g: SE(2) transformation matrix(es) ``(..., 3, 3)``.
            v: 2D vector(s) ``(..., 2)``.

        Returns:
            Rotated vector(s) with the same shape as ``v``.
        """
        R, _ = self.to_rotation_translation(g)
        return self.so2.act_on_vector(R, v)

    def adjoint_action(self, g: jax.Array, xi: jax.Array) -> jax.Array:
        """Adjoint action of SE(2) on its Lie algebra se(2).

        Satisfies ``T @ hat(xi) @ T^{-1} = hat(Ad_T xi)`` for ``xi = [vx, vy, theta]``.

        Args:
            g: SE(2) group element ``(..., 3, 3)``.
            xi: se(2) algebra element ``(..., 3)`` ordered as ``[vx, vy, theta]``.

        Returns:
            Transformed algebra element of shape ``(..., 3)``.
        """
        R, t = self.to_rotation_translation(g)
        rho = xi[..., :2]
        omega = xi[..., 2:3]
        R_rho = jnp.einsum("...ij,...j->...i", R, rho, precision=jax.lax.Precision.HIGHEST)
        t_perp = jnp.stack([t[..., 1], -t[..., 0]], axis=-1)
        adj_rho = R_rho + t_perp * omega
        return jnp.concatenate([adj_rho, omega], axis=-1)

    def exp_map(self, tangent: jax.Array) -> jax.Array:
        """Exponential map from se(2) to SE(2) via the closed-form left Jacobian.

        Uses 4-term Taylor expansions for ``theta^2 < 1e-4`` so first- and
        second-order autodiff remain exact and finite at ``theta = 0``.

        Args:
            tangent: Element(s) of se(2) with shape ``(..., 3)`` as ``[vx, vy, theta]``.

        Returns:
            Homogeneous transformation matrix(es) of shape ``(..., 3, 3)``.
        """
        xi = jnp.asarray(tangent)
        vx = xi[..., 0]
        vy = xi[..., 1]
        theta = xi[..., 2]
        theta_sq = theta * theta
        small = theta_sq < 1e-4
        theta_safe = jnp.where(small, jnp.ones_like(theta), theta)

        a_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0 - (theta_sq**3) / 5040.0
        b_taylor = theta * (
            0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0 - (theta_sq**3) / 40320.0
        )
        a = jnp.where(small, a_taylor, jnp.sin(theta_safe) / theta_safe)
        b = jnp.where(small, b_taylor, (1.0 - jnp.cos(theta_safe)) / theta_safe)

        tx = a * vx - b * vy
        ty = b * vx + a * vy
        t = jnp.stack([tx, ty], axis=-1)
        return self.from_angle_translation(theta, t)

    def log_map(self, T: jax.Array) -> jax.Array:
        """Logarithmic map from SE(2) to se(2) via the inverse left Jacobian.

        Uses a smooth Taylor expansion near ``theta = 0`` and nonsingular
        half-angle ``(theta/2) * cos(theta/2) / sin(theta/2)`` away from zero
        (exact up to ``|theta| = pi``).

        Args:
            T: Homogeneous transformation matrix(es) of shape ``(..., 3, 3)``.

        Returns:
            Element(s) of se(2) with shape ``(..., 3)`` as ``[vx, vy, theta]``.
        """
        theta, t = self.to_angle_translation(T)
        theta_sq = theta * theta
        small = theta_sq < 1e-4
        half_theta = 0.5 * theta
        sin_half_safe = jnp.where(small, jnp.ones_like(theta), jnp.sin(half_theta))

        alpha_taylor = (
            1.0 - theta_sq / 12.0 - (theta_sq * theta_sq) / 720.0 - (theta_sq**3) / 30240.0
        )
        alpha_exact = half_theta * jnp.cos(half_theta) / sin_half_safe
        alpha = jnp.where(small, alpha_taylor, alpha_exact)

        tx = t[..., 0]
        ty = t[..., 1]
        vx = alpha * tx + half_theta * ty
        vy = -half_theta * tx + alpha * ty
        return jnp.stack([vx, vy, theta], axis=-1)


# JAX pytree registration
def _so2_tree_flatten(_group: SO2Group) -> tuple[tuple[()], None]:
    """Flatten an SO(2) group into empty pytree leaves (stateless)."""
    return (), None


def _so2_tree_unflatten(_aux_data: None, _children: tuple[()]) -> SO2Group:
    """Reconstruct an SO(2) group from its empty pytree representation."""
    return SO2Group()


def _se2_tree_flatten(_group: SE2Group) -> tuple[tuple[()], None]:
    """Flatten an SE(2) group into empty pytree leaves (stateless)."""
    return (), None


def _se2_tree_unflatten(_aux_data: None, _children: tuple[()]) -> SE2Group:
    """Reconstruct an SE(2) group from its empty pytree representation."""
    return SE2Group()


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
jax.tree_util.register_pytree_node(SO2Group, _so2_tree_flatten, _so2_tree_unflatten)
jax.tree_util.register_pytree_node(SE2Group, _se2_tree_flatten, _se2_tree_unflatten)
jax.tree_util.register_pytree_node(SO3Group, _so3_tree_flatten, _so3_tree_unflatten)
jax.tree_util.register_pytree_node(SE3Group, _se3_tree_flatten, _se3_tree_unflatten)
