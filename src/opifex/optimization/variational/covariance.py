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

import dataclasses
from typing import Any, Protocol, runtime_checkable, TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import core as jax_core


if TYPE_CHECKING:
    from jax.typing import ArrayLike


_HIGHEST = jax.lax.Precision.HIGHEST
_NUMERIC_INPUT_TYPES = (int, float, np.number, np.ndarray, list, tuple)


def _coerce_numeric_leaf(value: Any, *, name: str = "value") -> Any:
    """Coerce concrete numeric inputs to floating JAX arrays while preserving PyTree sentinels."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric, not bool")
    if isinstance(value, jax.Array):
        if jnp.issubdtype(value.dtype, jnp.floating):
            return value
        return value.astype(jnp.float32)
    if isinstance(value, _NUMERIC_INPUT_TYPES):
        arr = jnp.asarray(value)
        return arr if jnp.issubdtype(arr.dtype, jnp.floating) else arr.astype(jnp.float32)
    return value


def _validate_concrete_positive_finite(arr: jax.Array, *, name: str) -> None:
    """Validate finite strictly-positive entries on concrete arrays without tracing jnp ops."""
    if isinstance(arr, jax_core.Tracer):
        return
    arr_np = np.asarray(arr)
    if not np.all(np.isfinite(arr_np)) or bool(np.any(arr_np <= 0.0)):
        raise ValueError(f"{name} must be finite and strictly positive")


def validate_channel_cholesky(channel_cholesky: Any) -> Any:
    """Validate optional ``(C, C)`` cross-channel Cholesky factor.

    Args:
        channel_cholesky: Optional square 2D cross-channel mixing matrix.

    Returns:
        Validated floating :class:`jax.Array`, ``None``, or PyTree sentinel.

    Raises:
        ValueError: When ``channel_cholesky`` is not a finite non-empty square 2D array.
    """
    if channel_cholesky is None:
        return None
    arr = _coerce_numeric_leaf(channel_cholesky, name="channel_cholesky")
    if not isinstance(arr, jax.Array):
        return arr
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ValueError(f"channel_cholesky must be a non-empty square 2D array, got {arr.shape}")
    if not isinstance(arr, jax_core.Tracer):
        arr_np = np.asarray(arr)
        if not np.all(np.isfinite(arr_np)):
            raise ValueError("channel_cholesky must contain only finite entries")
    return arr


def apply_channel_factor(
    state: jax.Array,
    factor: ArrayLike | None,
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
    mat = jnp.asarray(factor, dtype=state.dtype)
    if state.shape[axis] != mat.shape[0]:
        raise ValueError(
            f"State channel axis {axis} (size {state.shape[axis]}) must match "
            f"channel_cholesky ({mat.shape[0]})"
        )
    mat_eff = mat.T if transpose else mat
    moved = jnp.moveaxis(state, axis, -1)
    contracted = jnp.matmul(moved, mat_eff.T, precision=_HIGHEST)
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


@nnx.register_data_type
@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class DiagonalCovariance:
    """Pointwise diagonal standard deviation with optional cross-channel Cholesky factor.

    Registered as both a JAX PyTree and a Flax NNX data type (with ``tree_unflatten``
    bypassing eager value validation so cotangents, Jacobians, vmapped batches, and
    NNX transform sentinels compose cleanly under ``jax.jit``, ``jax.vmap``,
    ``jax.grad``, ``jax.eval_shape``, and ``nnx.jit``).

    Attributes:
        std: Positive scalar or array broadcastable to the state tensor (coerced to
            a floating :class:`jax.Array`).
        channel_cholesky: Optional ``(C, C)`` matrix ``L_C`` coupling channels along
            ``channel_axis`` so ``B^{1/2} z = L_C (std * z)``.
        channel_axis: Static axis along which ``channel_cholesky`` acts (default ``1``).
    """

    std: Any = 1.0
    channel_cholesky: Any = dataclasses.field(default=None, kw_only=True)
    channel_axis: int = dataclasses.field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        """Coerce dynamic fields to JAX arrays and validate concrete bounds.

        Raises:
            TypeError: When ``channel_axis`` is a boolean.
        """
        if isinstance(self.channel_axis, bool):
            raise TypeError(f"channel_axis must be an int, got {self.channel_axis!r}")
        std_arr = _coerce_numeric_leaf(self.std, name="std")
        if isinstance(std_arr, jax.Array):
            _validate_concrete_positive_finite(std_arr, name="std")
        chol_arr = validate_channel_cholesky(self.channel_cholesky)
        object.__setattr__(self, "std", std_arr)
        object.__setattr__(self, "channel_cholesky", chol_arr)
        object.__setattr__(self, "channel_axis", int(self.channel_axis))

    def tree_flatten(self) -> tuple[tuple[Any, Any], int]:
        """Flatten dynamic arrays and static ``channel_axis`` for JAX PyTree transforms."""
        return (self.std, self.channel_cholesky), self.channel_axis

    @classmethod
    def tree_unflatten(cls, aux_data: int, children: tuple[Any, Any]) -> DiagonalCovariance:
        """Reconstruct without re-running eager positivity/rank checks on transform leaves."""
        std, channel_cholesky = children
        obj = object.__new__(cls)
        object.__setattr__(obj, "std", std)
        object.__setattr__(obj, "channel_cholesky", channel_cholesky)
        object.__setattr__(obj, "channel_axis", aux_data)
        return obj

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
        std_arr = jnp.asarray(self.std, dtype=control.dtype)
        scaled = std_arr * control
        return apply_channel_factor(
            scaled, self.channel_cholesky, transpose=False, channel_axis=self.channel_axis
        )

    def apply_sqrt_transpose(self, cotangent: jax.Array) -> jax.Array:
        """Compute ``std * (L_C^T cotangent)``.

        Args:
            cotangent: State-space cotangent tensor.

        Returns:
            Control-space adjoint ``(B^{1/2})^T cotangent``.
        """
        unmixed = apply_channel_factor(
            cotangent, self.channel_cholesky, transpose=True, channel_axis=self.channel_axis
        )
        std_arr = jnp.asarray(self.std, dtype=cotangent.dtype)
        return std_arr * unmixed


__all__ = [
    "BackgroundCovariance",
    "DiagonalCovariance",
    "apply_channel_factor",
    "validate_channel_cholesky",
]
