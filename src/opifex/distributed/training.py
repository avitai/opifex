"""Distributed training utilities for PDE solvers.

Provides functions to create sharded training steps, shard batches,
and initialize models in a mesh context using modern JAX SPMD patterns
(``nnx.jit`` + ``NamedSharding``).
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

import jax
from flax import nnx
from jax.sharding import Mesh  # noqa: TC002
from substrax.mesh import data_parallel_rules, MeshRules, partition_spec_for_names
from substrax.spmd import (
    create_data_parallel_sharding,
    place_batch_on_shards as substrax_place_batch_on_shards,
    spmd_train_step,
)


if TYPE_CHECKING:
    from collections.abc import Callable


logger = logging.getLogger(__name__)

# Re-export the substrax sharding utilities the trainer composes
__all__ = [
    "MeshRules",
    "create_distributed_train_step",
    "create_sharded_model",
    "data_parallel_rules",
    "partition_spec_for_names",
    "shard_batch",
]


def create_distributed_train_step(
    loss_fn: Callable[[nnx.Module, Any], jax.Array],
) -> Callable[..., jax.Array]:
    """Create a JIT-compiled, mesh-aware training step.

    Uses substrax's ``spmd_train_step`` under the hood, which leverages
    ``nnx.value_and_grad`` and relies on the XLA compiler for automatic
    gradient AllReduce based on input sharding.

    Args:
        loss_fn: A function ``(model, batch) -> loss_scalar``.

    Returns:
        A JIT-compiled training step function with signature
        ``(model, optimizer, batch) -> loss``.

    Example::

        mesh = jax.make_mesh((4,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
        train_step = create_distributed_train_step(my_loss_fn)

        with jax.set_mesh(mesh):
            loss = train_step(model, optimizer, sharded_batch)
    """

    @nnx.jit
    def train_step(
        model: nnx.Module,
        optimizer: nnx.Optimizer,
        batch: Any,
    ) -> jax.Array:
        return spmd_train_step(model, optimizer, loss_fn, batch)

    return train_step


def shard_batch(
    batch: Any,
    mesh: Mesh,
    data_axis: str = "data",
) -> Any:
    """Shard a batch of data across devices along the data axis.

    Args:
        batch: A pytree of JAX arrays (the training batch).
        mesh: The device mesh.
        data_axis: The mesh axis name for data parallelism.

    Returns:
        The batch with arrays sharded along the first dimension.
    """
    sharding = create_data_parallel_sharding(mesh, data_axis)
    return substrax_place_batch_on_shards(batch, sharding)


def create_sharded_model(
    init_fn: Callable[..., nnx.Module],
    mesh: Mesh,
    *init_args: Any,
    **init_kwargs: Any,
) -> nnx.Module:
    """Initialize a model within a mesh context for automatic sharding.

    When ``nnx.with_partitioning`` is used in the model definition,
    parameter sharding annotations are resolved against the active mesh.

    Args:
        init_fn: A callable that returns an ``nnx.Module`` (e.g., a class).
        mesh: The device mesh to use during initialization.
        *init_args: Positional arguments forwarded to ``init_fn``.
        **init_kwargs: Keyword arguments forwarded to ``init_fn``.

    Returns:
        The initialized model with sharding annotations applied.

    Example::

        mesh = jax.make_mesh((4,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
        model = create_sharded_model(MyPDEModel, mesh, features=64)
    """
    with jax.set_mesh(mesh):
        model = init_fn(*init_args, **init_kwargs)

    logger.info(
        "Initialized model %s under mesh with axes %s",
        type(model).__name__,
        mesh.axis_names,
    )
    return model
