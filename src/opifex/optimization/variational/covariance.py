"""Square-root background error covariance operators for variational assimilation.

Variational data assimilation (3D-Var, strong- and weak-constraint 4D-Var) is
formulated in whitened control-variable space ``x = x_b + B^{1/2} z`` so the
background penalty reduces to ``0.5 * ||z||_2^2`` and the control-space Hessian
has identity prior curvature across scales (Courtier, Thepaut, & Hollingsworth
1994; Bannister 2008).

References:
    * Courtier, P., Thepaut, J.-N., & Hollingsworth, A. (1994). "A strategy for
      operational implementation of 4D-Var, using an incremental approach."
      *Q. J. R. Meteorol. Soc.* 120(519), 1367-1387.
    * Bannister, R. N. (2008). "A review of forecast error covariance statistics
      in atmospheric variational data assimilation. II: Modelling the forecast
      error covariance statistics." *Q. J. R. Meteorol. Soc.* 134(637), 1971-1996.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np


if TYPE_CHECKING:
    from jax.typing import ArrayLike


_HIGHEST = jax.lax.Precision.HIGHEST


def validate_channel_cholesky(channel_cholesky: ArrayLike | None) -> np.ndarray | None:
    """Validate optional ``(C, C)`` cross-channel Cholesky factor.

    Args:
        channel_cholesky: Optional square 2D cross-channel mixing matrix.

    Returns:
        Validated ``np.ndarray`` or ``None``.

    Raises:
        ValueError: When ``channel_cholesky`` is not a finite non-empty square 2D array.
    """
    if channel_cholesky is None:
        return None
    arr = np.asarray(channel_cholesky, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ValueError(f"channel_cholesky must be a non-empty square 2D array, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("channel_cholesky must contain only finite entries")
    return arr


def apply_channel_factor(
    state: jax.Array,
    factor: np.ndarray | None,
    *,
    transpose: bool,
    channel_axis: int = 1,
) -> jax.Array:
    """Contract ``(C, C)`` channel factor (or its transpose) along ``channel_axis``.

    Args:
        state: State or cotangent tensor with channel axis ``channel_axis``.
        factor: Optional ``(C, C)`` mixing matrix ``L_C``.
        transpose: If ``True``, apply ``L_C^T`` instead of ``L_C``.
        channel_axis: Axis index along which channels lie (negative indices allowed).

    Returns:
        Channel-mixed tensor matching ``state.shape`` and ``state.dtype``.

    Raises:
        ValueError: When ``channel_axis`` is out of bounds or its length mismatches ``factor``.
    """
    if factor is None:
        return state
    if state.ndim == 0:
        raise ValueError(f"Channel mixing requires ndim >= 1, got shape {state.shape}")
    axis = channel_axis % state.ndim if -state.ndim <= channel_axis < state.ndim else None
    if axis is None:
        raise ValueError(
            f"channel_axis {channel_axis} is out of bounds for state shape {state.shape}"
        )
    if state.shape[axis] != factor.shape[0]:
        raise ValueError(
            f"State channel axis {axis} (size {state.shape[axis]}) must match "
            f"channel_cholesky ({factor.shape[0]})"
        )
    mat = jnp.asarray(factor.T if transpose else factor, dtype=state.dtype)
    moved = jnp.moveaxis(state, axis, -1)
    contracted = jnp.matmul(moved, mat.T, precision=_HIGHEST)
    return jnp.moveaxis(contracted, -1, axis)


@runtime_checkable
class BackgroundCovariance(Protocol):
    """Square-root background covariance ``B = B^{1/2} (B^{1/2})^T``."""

    def zeros_control(self, reference: jax.Array) -> jax.Array:
        """Allocate a zero whitened control tensor matching ``reference``."""
        ...

    def apply_sqrt(self, control: jax.Array) -> jax.Array:
        """Map whitened control variable ``z`` to state increment ``B^{1/2} z``."""
        ...

    def apply_sqrt_transpose(self, cotangent: jax.Array) -> jax.Array:
        """Apply exact Euclidean adjoint ``(B^{1/2})^T`` to a state cotangent."""
        ...


class DiagonalCovariance:
    """Pointwise diagonal standard deviation with optional cross-channel Cholesky factor.

    Supports arbitrary state ranks (1D state vectors, 2D batched vectors, or N-D spatial
    fields) via ``channel_axis`` (default ``1`` for ``(B, C, *spatial)`` layouts).
    """

    def __init__(
        self,
        std: float | ArrayLike = 1.0,
        *,
        channel_cholesky: ArrayLike | None = None,
        channel_axis: int = 1,
    ) -> None:
        """Initialise diagonal standard deviation, channel factor, and channel axis.

        Args:
            std: Positive scalar or array broadcastable to the state tensor.
            channel_cholesky: Optional ``(C, C)`` matrix ``L_C`` coupling channels along
                ``channel_axis`` so ``B^{1/2} z = L_C (std * z)``.
            channel_axis: Axis along which ``channel_cholesky`` acts (default ``1``).

        Raises:
            TypeError: When ``channel_axis`` is a boolean.
            ValueError: When ``std`` is non-finite or non-positive, or ``channel_cholesky``
                is invalid.
        """
        std_np = np.asarray(std, dtype=np.float64)
        if not np.all(np.isfinite(std_np)) or bool(np.any(std_np <= 0.0)):
            raise ValueError("std must be finite and strictly positive")
        if isinstance(channel_axis, bool):
            raise TypeError(f"channel_axis must be an int, got {channel_axis!r}")
        self._std = std_np
        self._chol = validate_channel_cholesky(channel_cholesky)
        self._channel_axis = int(channel_axis)

    def zeros_control(self, reference: jax.Array) -> jax.Array:
        """Return a zero control array with the same shape and dtype as ``reference``.

        Args:
            reference: Template state tensor.

        Returns:
            Zero-initialized whitened control array.
        """
        return jnp.zeros_like(reference)

    def apply_sqrt(self, control: jax.Array) -> jax.Array:
        """Compute ``L_C (std * control)``.

        Args:
            control: Whitened control tensor ``z``.

        Returns:
            State increment ``B^{1/2} z``.
        """
        std_arr = jnp.asarray(self._std, dtype=control.dtype)
        scaled = std_arr * control
        return apply_channel_factor(
            scaled, self._chol, transpose=False, channel_axis=self._channel_axis
        )

    def apply_sqrt_transpose(self, cotangent: jax.Array) -> jax.Array:
        """Compute ``std * (L_C^T cotangent)``.

        Args:
            cotangent: State-space cotangent tensor.

        Returns:
            Control-space adjoint ``(B^{1/2})^T cotangent``.
        """
        unmixed = apply_channel_factor(
            cotangent, self._chol, transpose=True, channel_axis=self._channel_axis
        )
        std_arr = jnp.asarray(self._std, dtype=cotangent.dtype)
        return std_arr * unmixed


__all__ = [
    "BackgroundCovariance",
    "DiagonalCovariance",
    "apply_channel_factor",
    "validate_channel_cholesky",
]
