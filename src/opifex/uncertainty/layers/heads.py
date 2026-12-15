"""Tree-mode predictive uncertainty heads (:class:`HeteroscedasticHead`, :class:`QuantileHead`).

Both layers are stateless-RNG, deterministic-call ``flax.nnx.Module`` heads carrying
static Python hyperparameters and pure ``nnx.Linear`` parameter state, so they work
transparently under ``nnx.jit``, ``nnx.vmap``, ``nnx.grad``, and Flax NNX Tree Mode
(``graph=False``).

* :class:`HeteroscedasticHead` — mean-variance estimation (MVE) head emitting
  ``(mean, std)`` with strictly positive ``softplus(raw_scale) + min_std`` standard
  deviation (Nix & Weigend 1994; Lakshminarayanan, Pritzel & Blundell, *NeurIPS* 2017).
* :class:`QuantileHead` — strictly non-crossing multi-quantile head parameterizing
  ordered quantiles via an anchor plus cumulative ``softplus`` increments
  (Gasthaus et al., *AISTATS* 2019; Park et al., *NeurIPS* 2022).
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import nnx


if TYPE_CHECKING:
    from collections.abc import Sequence

    from flax.typing import PrecisionLike
    from jax.typing import DTypeLike


def _inverse_softplus(value: float) -> float:
    """Compute ``log(expm1(value))`` stably for ``value > 0``."""
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


class HeteroscedasticHead(nnx.Module):
    """Mean-variance estimation (MVE) head emitting ``(mean, std)``.

    Maps hidden representations ``(..., in_features)`` to predictive means and strictly
    positive aleatoric standard deviations ``softplus(raw_scale) + min_std`` of shape
    ``(..., out_features)``. Initializing the scale bias to
    ``softplus^{-1}(initial_std - min_std)`` avoids early-training variance collapse.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        min_std: float = 1e-4,
        initial_std: float = 1.0,
        use_bias: bool = True,
        param_dtype: DTypeLike = jnp.float32,
        precision: PrecisionLike = None,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the mean and scale linear projections.

        Args:
            in_features: Input representation dimension.
            out_features: Number of scalar target outputs.
            min_std: Strictly positive lower floor added to ``softplus(raw_scale)``.
            initial_std: Target initial predictive standard deviation (``> min_std``).
            use_bias: Whether linear projections include bias parameters.
            param_dtype: Parameter storage dtype forwarded to ``nnx.Linear``.
            precision: Optional XLA matmul precision forwarded to ``nnx.Linear``.
            rngs: Parameter initialization RNGs (consumed at construction only).

        Raises:
            ValueError: If dimensions are non-positive, ``min_std <= 0``, or
                ``initial_std <= min_std``.
        """
        if in_features < 1 or out_features < 1:
            raise ValueError(
                f"in_features and out_features must be >= 1; got {in_features}, {out_features}."
            )
        if not (math.isfinite(min_std) and min_std > 0.0):
            raise ValueError(f"min_std must be finite and > 0; got {min_std!r}.")
        if not (math.isfinite(initial_std) and initial_std > min_std):
            raise ValueError(
                f"initial_std ({initial_std!r}) must be finite and > min_std ({min_std!r})."
            )

        self.in_features = in_features
        self.out_features = out_features
        self.min_std = float(min_std)
        self.initial_std = float(initial_std)
        self.use_bias = bool(use_bias)

        self.mean_proj = nnx.Linear(
            in_features,
            out_features,
            use_bias=use_bias,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )
        bias_value = _inverse_softplus(self.initial_std - self.min_std)
        self.scale_proj = nnx.Linear(
            in_features,
            out_features,
            use_bias=use_bias,
            param_dtype=param_dtype,
            precision=precision,
            bias_init=nnx.initializers.constant(bias_value),
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Predict ``(mean, std)`` from hidden features ``x``.

        Args:
            x: Input array of shape ``(..., in_features)``.

        Returns:
            Tuple ``(mean, std)``, each of shape ``(..., out_features)``, with
            ``std >= min_std`` strictly positive and dtype matching ``x``.
        """
        mean = self.mean_proj(x)
        raw_scale = self.scale_proj(x)
        std = jax.nn.softplus(raw_scale) + jnp.asarray(self.min_std, dtype=raw_scale.dtype)
        return mean, std


class QuantileHead(nnx.Module):
    """Strictly non-crossing multi-quantile regression head.

    Maps hidden features ``(..., in_features)`` to ordered quantile predictions of shape
    ``(..., out_features, num_quantiles)`` by predicting a base quantile anchor plus
    ``num_quantiles - 1`` positive increments ``softplus(delta) + min_gap`` accumulated
    via ``jnp.cumsum``, guaranteeing monotonic non-crossing quantiles for every input.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int = 1,
        *,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        min_gap: float = 0.0,
        use_bias: bool = True,
        param_dtype: DTypeLike = jnp.float32,
        precision: PrecisionLike = None,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the non-crossing quantile linear projection.

        Args:
            in_features: Input representation dimension.
            out_features: Number of scalar target tasks (default ``1``).
            quantiles: Strictly increasing nominal quantile levels in ``(0, 1)``.
            min_gap: Non-negative lower bound on spacing between adjacent quantiles.
            use_bias: Whether the linear projection includes a bias term.
            param_dtype: Parameter storage dtype forwarded to ``nnx.Linear``.
            precision: Optional XLA matmul precision forwarded to ``nnx.Linear``.
            rngs: Parameter initialization RNGs (consumed at construction only).

        Raises:
            ValueError: If dimensions are non-positive, ``quantiles`` is empty or not
                strictly increasing inside ``(0, 1)``, or ``min_gap < 0``.
        """
        if in_features < 1 or out_features < 1:
            raise ValueError(
                f"in_features and out_features must be >= 1; got {in_features}, {out_features}."
            )
        q_tuple = tuple(float(q) for q in quantiles)
        if not q_tuple or any(not (math.isfinite(q) and 0.0 < q < 1.0) for q in q_tuple):
            raise ValueError(
                f"quantiles must be a non-empty sequence of finite levels in (0, 1); got {q_tuple}."
            )
        if any(q_next <= q_curr for q_curr, q_next in itertools.pairwise(q_tuple)):
            raise ValueError(f"quantiles must be strictly increasing; got {q_tuple}.")
        if not (math.isfinite(min_gap) and min_gap >= 0.0):
            raise ValueError(f"min_gap must be finite and >= 0; got {min_gap!r}.")

        self.in_features = in_features
        self.out_features = out_features
        self.quantiles = q_tuple
        self.min_gap = float(min_gap)
        self.use_bias = bool(use_bias)

        self.proj = nnx.Linear(
            in_features,
            out_features * len(q_tuple),
            use_bias=use_bias,
            param_dtype=param_dtype,
            precision=precision,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Predict non-crossing quantiles of shape ``(..., out_features, num_quantiles)``.

        Args:
            x: Input array of shape ``(..., in_features)``.

        Returns:
            Monotone non-decreasing quantile array along the last axis.
        """
        num_q = len(self.quantiles)
        raw = self.proj(x).reshape((*x.shape[:-1], self.out_features, num_q))
        if num_q == 1:
            return raw
        anchor = raw[..., :1]
        increments = jax.nn.softplus(raw[..., 1:]) + jnp.asarray(self.min_gap, dtype=raw.dtype)
        return jnp.cumsum(jnp.concatenate([anchor, increments], axis=-1), axis=-1)


__all__ = [
    "HeteroscedasticHead",
    "QuantileHead",
]
