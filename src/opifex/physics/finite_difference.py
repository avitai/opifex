r"""High-order Summation-By-Parts (SBP) and symmetric finite-difference Laplacians.

Provides strictly domain-agnostic, JAX-native 4th-order 2D discrete Laplacian
operators and diagonal quadrature norm weights:

* :func:`sbp4_norm_weights` — diagonal quadrature norm :math:`H` for the
  Mattsson & Nordström (2004) 4th-order diagonal-norm SBP-4-2 operator.
* :func:`laplacian_sbp4` — 4th-order diagonal-norm SBP-4-2 homogeneous Neumann
  2D Laplacian :math:`L = -H^{-1} M / h^2` per dimension, implemented with a
  fused :math:`4 \times 6` boundary matrix-multiply and 3-way concatenation
  avoiding XLA CPU multi-way concat fusion overhead while preserving exact
  :math:`H`-self-adjointness (:math:`H L = (H L)^\top \le 0`), constant
  nullspace, and spectral radius :math:`\le 16 / 3` per dimension.
* :func:`laplacian_4th` — 4th-order central 2D Laplacian with symmetric 2-cell
  half-cell Neumann reflection, Euclidean self-adjoint (:math:`L = L^\top \le 0`)
  and constant-nullspace.

All operators preserve working precision under ``jax.numpy_dtype_promotion("strict")``,
remain clean under ``jax.debug_nans(True)``, and compose with ``jax.jit``,
``jax.vmap``, ``jax.grad``, and ``jax.jvp``.

References:
    * Mattsson, K., & Nordström, J. (2004). "Summation by parts operators for
      finite difference approximations of second derivatives." *J. Comput. Phys.*
      199(2), 503-540.
"""

import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike


_VALID_DIRICHLET_FACES: frozenset[str] = frozenset({"x-", "x+", "z-", "z+"})


# Mattsson & Nordström (2004) SBP-4-2 homogeneous Neumann boundary rows (4x6),
# stored as exact host-precision tuples and cast once to u.dtype during tracing.
_SBP4_LEFT_ROWS: tuple[tuple[float, ...], ...] = (
    (-54.0 / 17.0, 59.0 / 17.0, -4.0 / 17.0, -1.0 / 17.0, 0.0, 0.0),
    (1.0, -2.0, 1.0, 0.0, 0.0, 0.0),
    (-4.0 / 43.0, 59.0 / 43.0, -110.0 / 43.0, 59.0 / 43.0, -4.0 / 43.0, 0.0),
    (-1.0 / 49.0, 0.0, 59.0 / 49.0, -118.0 / 49.0, 64.0 / 49.0, -4.0 / 49.0),
)
_SBP4_LEFT_COLS: tuple[tuple[float, ...], ...] = tuple(zip(*_SBP4_LEFT_ROWS, strict=True))

# 4th-order half-cell symmetric Neumann boundary rows (2x4, scaled by 1/12).
_SYM4_LEFT_ROWS: tuple[tuple[float, ...], ...] = (
    (-14.0, 15.0, -1.0, 0.0),
    (15.0, -30.0, 16.0, -1.0),
)
_SYM4_LEFT_COLS: tuple[tuple[float, ...], ...] = tuple(zip(*_SYM4_LEFT_ROWS, strict=True))


def _validate_positive_spacing(name: str, spacing: float) -> None:
    """Validate that a grid spacing scalar is finite and strictly positive."""
    if not (math.isfinite(spacing) and spacing > 0.0):
        raise ValueError(f"{name} must be finite and > 0; got {spacing}.")


def sbp4_norm_weights(n: int, h: float, *, dtype: DTypeLike = jnp.float32) -> Array:
    """Return the 1D diagonal quadrature norm ``H`` for the Mattsson–Nordström SBP-4-2 operator.

    Weights are ``h * (17/48, 59/48, 43/48, 49/48, 1, ..., 1, 49/48, 43/48, 59/48, 17/48)``.

    Args:
        n: Number of grid nodes along the axis (must satisfy ``n >= 8``).
        h: Uniform positive grid spacing along the axis.
        dtype: Output real floating-point dtype.

    Returns:
        1D array of diagonal quadrature weights of shape ``(n,)``.

    Raises:
        TypeError: If ``dtype`` is not a real floating-point dtype.
        ValueError: If ``n < 8`` or ``h`` is non-positive/non-finite.
    """
    if isinstance(n, bool) or n < 8:
        raise ValueError(f"SBP-4-2 norm requires n >= 8 grid points; got {n}.")
    _validate_positive_spacing("h", h)
    target_dtype = jnp.dtype(dtype)
    if not jnp.issubdtype(target_dtype, jnp.floating):
        raise TypeError(f"sbp4_norm_weights requires a floating dtype, got {target_dtype}.")
    weights = jnp.ones((n,), dtype=target_dtype)
    edge = jnp.asarray(
        (17.0 / 48.0, 59.0 / 48.0, 43.0 / 48.0, 49.0 / 48.0),
        dtype=target_dtype,
    )
    weights = weights.at[:4].set(edge)
    weights = weights.at[-4:].set(edge[::-1])
    return weights * jnp.asarray(h, dtype=target_dtype)


def _d2_sbp4_axis0(u: Array, h: float) -> Array:
    """Apply Mattsson–Nordström (2004) SBP-4-2 Neumann 1D second derivative along axis 0."""
    dtype = u.dtype
    inv_h2 = jnp.asarray(1.0 / (h * h), dtype=dtype)
    inv_12 = jnp.asarray(1.0 / 12.0, dtype=dtype)
    c16 = jnp.asarray(16.0, dtype=dtype)
    c30 = jnp.asarray(30.0, dtype=dtype)
    b_left = jnp.asarray(_SBP4_LEFT_ROWS, dtype=dtype)
    b_right = b_left[::-1, ::-1]

    top = jnp.matmul(b_left, u[:6, :], precision=jax.lax.Precision.HIGHEST)
    interior = (-u[2:-6] + c16 * u[3:-5] - c30 * u[4:-4] + c16 * u[5:-3] - u[6:-2]) * inv_12
    bottom = jnp.matmul(b_right, u[-6:, :], precision=jax.lax.Precision.HIGHEST)
    return jnp.concatenate((top, interior, bottom), axis=0) * inv_h2


def _d2_sbp4_axis1(u: Array, h: float) -> Array:
    """Apply Mattsson–Nordström (2004) SBP-4-2 Neumann 1D second derivative along axis 1."""
    dtype = u.dtype
    inv_h2 = jnp.asarray(1.0 / (h * h), dtype=dtype)
    inv_12 = jnp.asarray(1.0 / 12.0, dtype=dtype)
    c16 = jnp.asarray(16.0, dtype=dtype)
    c30 = jnp.asarray(30.0, dtype=dtype)
    b_left_t = jnp.asarray(_SBP4_LEFT_COLS, dtype=dtype)
    b_right_t = b_left_t[::-1, ::-1]

    left = jnp.matmul(u[:, :6], b_left_t, precision=jax.lax.Precision.HIGHEST)
    interior = (
        -u[:, 2:-6] + c16 * u[:, 3:-5] - c30 * u[:, 4:-4] + c16 * u[:, 5:-3] - u[:, 6:-2]
    ) * inv_12
    right = jnp.matmul(u[:, -6:], b_right_t, precision=jax.lax.Precision.HIGHEST)
    return jnp.concatenate((left, interior, right), axis=1) * inv_h2


def _validate_dirichlet_faces(dirichlet_faces: tuple[str, ...]) -> frozenset[str]:
    """Validate static Dirichlet face names and return them as a frozenset."""
    if not isinstance(dirichlet_faces, tuple):
        raise TypeError(
            "dirichlet_faces must be a tuple of face names from ('x-', 'x+', 'z-', 'z+'); "
            f"got {type(dirichlet_faces).__name__}."
        )
    invalid = [face for face in dirichlet_faces if face not in _VALID_DIRICHLET_FACES]
    if invalid:
        raise ValueError(
            f"dirichlet_faces entries must be in {sorted(_VALID_DIRICHLET_FACES)}; got {invalid}."
        )
    return frozenset(dirichlet_faces)


def laplacian_sbp4(
    u: Array,
    dx: float,
    dz: float,
    *,
    dirichlet_faces: tuple[str, ...] = (),
) -> Array:
    """Compute the 4th-order Mattsson-Nordstrom (2004) SBP-4-2 2D Laplacian.

    Uses fused ``4 x 6`` boundary matrix multiplies with ``jax.lax.Precision.HIGHEST``
    and direct axis-1 slicing (zero full-grid transposes) while preserving exact
    ``H``-self-adjointness (``H L = (H L)^T <= 0`` for ``H`` from
    :func:`sbp4_norm_weights`), constant nullspace on Neumann faces, spectral radius
    ``<= 16/3`` per axis, and 4th-order global convergence even when ``u'''(x_b) != 0``.

    When ``dirichlet_faces`` is non-empty, homogeneous or held Dirichlet conditions
    are imposed strongly by injection (Gao 2023, SIAM J. Sci. Comput. 45(5) B731,
    Section 2.3, Eqs. 15-16): the SBP-4-2 boundary rows 1 to 3 remain intact acting
    on the held boundary values, while output rows/columns on the selected Dirichlet
    faces are zeroed so the reduced operator ``H L`` on non-Dirichlet nodes is
    symmetric negative definite without increasing the spectral radius.

    Args:
        u: 2D array of shape ``(nx, nz)`` with ``nx >= 8`` and ``nz >= 8``.
        dx: Positive grid spacing along axis 0.
        dz: Positive grid spacing along axis 1.
        dirichlet_faces: Static tuple of Dirichlet face identifiers chosen from
            ``"x-"`` (axis 0, index 0), ``"x+"`` (axis 0, index -1), ``"z-"``
            (axis 1, index 0), and ``"z+"`` (axis 1, index -1). Defaults to ``()``
            (homogeneous Neumann on all four faces).

    Returns:
        Discrete SBP-4-2 Laplacian with the same shape and dtype as ``u``.

    Raises:
        TypeError: If ``u`` does not have a floating or complex dtype, or if
            ``dirichlet_faces`` is not a tuple.
        ValueError: If ``u`` is not 2D, has any dimension ``< 8``, ``dx``/``dz`` <= 0,
            or ``dirichlet_faces`` contains an unknown face name.
    """
    if not jnp.issubdtype(u.dtype, jnp.inexact):
        raise TypeError(f"laplacian_sbp4 requires a floating or complex dtype, got {u.dtype}.")
    if u.ndim != 2:
        raise ValueError(f"laplacian_sbp4 expects a 2D array, got shape {u.shape}.")
    if u.shape[0] < 8 or u.shape[1] < 8:
        raise ValueError(f"laplacian_sbp4 requires shape >= (8, 8); got {u.shape}.")
    _validate_positive_spacing("dx", dx)
    _validate_positive_spacing("dz", dz)
    faces = _validate_dirichlet_faces(dirichlet_faces)
    lap = _d2_sbp4_axis0(u, dx) + _d2_sbp4_axis1(u, dz)
    if not faces:
        return lap
    zero = jnp.zeros((), dtype=u.dtype)
    if "x-" in faces:
        lap = lap.at[0, :].set(zero)
    if "x+" in faces:
        lap = lap.at[-1, :].set(zero)
    if "z-" in faces:
        lap = lap.at[:, 0].set(zero)
    if "z+" in faces:
        lap = lap.at[:, -1].set(zero)
    return lap


def _d2_symmetric_axis0(u: Array, h: float) -> Array:
    """Apply 4th-order central 1D second derivative with symmetric 2-cell ghosts along axis 0."""
    dtype = u.dtype
    inv_12h2 = jnp.asarray(1.0 / (12.0 * h * h), dtype=dtype)
    c16 = jnp.asarray(16.0, dtype=dtype)
    c30 = jnp.asarray(30.0, dtype=dtype)
    b_left = jnp.asarray(_SYM4_LEFT_ROWS, dtype=dtype)
    b_right = b_left[::-1, ::-1]

    top = jnp.matmul(b_left, u[:4, :], precision=jax.lax.Precision.HIGHEST)
    interior = -u[:-4] + c16 * u[1:-3] - c30 * u[2:-2] + c16 * u[3:-1] - u[4:]
    bottom = jnp.matmul(b_right, u[-4:, :], precision=jax.lax.Precision.HIGHEST)
    return jnp.concatenate((top, interior, bottom), axis=0) * inv_12h2


def _d2_symmetric_axis1(u: Array, h: float) -> Array:
    """Apply 4th-order central 1D second derivative with symmetric 2-cell ghosts along axis 1."""
    dtype = u.dtype
    inv_12h2 = jnp.asarray(1.0 / (12.0 * h * h), dtype=dtype)
    c16 = jnp.asarray(16.0, dtype=dtype)
    c30 = jnp.asarray(30.0, dtype=dtype)
    b_left_t = jnp.asarray(_SYM4_LEFT_COLS, dtype=dtype)
    b_right_t = b_left_t[::-1, ::-1]

    left = jnp.matmul(u[:, :4], b_left_t, precision=jax.lax.Precision.HIGHEST)
    interior = -u[:, :-4] + c16 * u[:, 1:-3] - c30 * u[:, 2:-2] + c16 * u[:, 3:-1] - u[:, 4:]
    right = jnp.matmul(u[:, -4:], b_right_t, precision=jax.lax.Precision.HIGHEST)
    return jnp.concatenate((left, interior, right), axis=1) * inv_12h2


def laplacian_4th(u: Array, dx: float, dz: float) -> Array:
    """Compute the 4th-order central 2D Laplacian with symmetric 2-cell rim ghosts.

    Uses half-cell homogeneous Neumann reflection (``u[-1] = u[0]``,
    ``u[-2] = u[1]``) via fused ``2 x 4`` boundary matrix multiplies with
    ``jax.lax.Precision.HIGHEST`` and direct axis-1 slicing (zero full-grid
    transposes), keeping the discrete operator Euclidean self-adjoint
    (``L = L^T <= 0``) and constant-nullspace.

    Args:
        u: 2D array of shape ``(nx, nz)`` with ``nx >= 5`` and ``nz >= 5``.
        dx: Positive grid spacing along axis 0.
        dz: Positive grid spacing along axis 1.

    Returns:
        Discrete 4th-order Laplacian with the same shape and dtype as ``u``.

    Raises:
        TypeError: If ``u`` does not have a floating or complex dtype.
        ValueError: If ``u`` is not 2D, has any dimension ``< 5``, or ``dx``/``dz`` <= 0.
    """
    if not jnp.issubdtype(u.dtype, jnp.inexact):
        raise TypeError(f"laplacian_4th requires a floating or complex dtype, got {u.dtype}.")
    if u.ndim != 2:
        raise ValueError(f"laplacian_4th expects a 2D array, got shape {u.shape}.")
    if u.shape[0] < 5 or u.shape[1] < 5:
        raise ValueError(f"laplacian_4th requires shape >= (5, 5); got {u.shape}.")
    _validate_positive_spacing("dx", dx)
    _validate_positive_spacing("dz", dz)
    return _d2_symmetric_axis0(u, dx) + _d2_symmetric_axis1(u, dz)


__all__ = [
    "laplacian_4th",
    "laplacian_sbp4",
    "sbp4_norm_weights",
]
