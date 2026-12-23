r"""Linear multi-fidelity GP (Kennedy & O'Hagan 2000 AR(1)).

Models multiple fidelity levels through an auto-regressive linear chain

    f_0(x) = delta_0(x),
    f_i(x) = rho_i * f_{i-1}(x) + delta_i(x)    for i >= 1,

where each ``delta_i`` is an independent zero-mean GP with its own
length-scale and output-scale. The induced joint covariance between
fidelity levels ``i`` and ``j`` at inputs ``x``, ``x'`` is

    K_{ij}(x, x') = sum_{k=0}^{min(i, j)} [prod_{l=k+1}^{i} rho_l]
                                          [prod_{l=k+1}^{j} rho_l]
                                          k_k(x, x')

(Kennedy & O'Hagan §2.5).

Training data per fidelity level is supplied as the parallel tuples
``x_train_per_level`` and ``y_train_per_level``; the fit assembles the
augmented design matrix (input plus integer level column) and runs a
single Cholesky factorisation on the joint Gram matrix.

References:
----------
* Kennedy, O'Hagan 2000 — *Predicting the output from a complex
  computer code when fast approximations are available*, Biometrika
  87(1).
* Le Gratiet, Garnier 2014 — *Recursive co-kriging model for design
  of computer experiments with multiple levels of fidelity*,
  Int. J. Uncertainty Quantification.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import struct
from substrax.math import promote_dtypes, working_float_dtype

from opifex.core.capabilities import DefaultStrategy
from opifex.uncertainty._predictive import gaussian_process_predictive
from opifex.uncertainty.adapters.base import compose_method_metadata
from opifex.uncertainty.gp import kernel_diagonal, rbf_kernel
from opifex.uncertainty.gp._validation import nonpositive_message
from opifex.uncertainty.multi_fidelity._validation import validate_target_level
from opifex.uncertainty.types import PredictiveDistribution  # noqa: TC001 — eager per convention


_LINEAR_MF_SOURCE_PACKAGE = "opifex.uncertainty.multi_fidelity"


KernelFn = Callable[..., jax.Array]


def _product_scaling(
    scaling_factors: Sequence[float] | jax.Array,
    *,
    start: int,
    stop: int,
    dtype: jnp.dtype,
) -> jax.Array:
    r"""``prod_{l=start+1}^{stop} scaling_factors[l-1]`` (1.0 if range is empty).

    Indices follow the Kennedy-O'Hagan convention where
    ``scaling_factors[i-1]`` couples fidelity ``i-1`` into ``i``.
    """
    if stop <= start:
        return jnp.asarray(1.0, dtype=dtype)
    factors = jnp.asarray(scaling_factors, dtype=dtype)
    return jnp.prod(factors[start:stop])


def linear_multi_fidelity_kernel(
    x1: jax.Array,
    x2: jax.Array,
    *,
    lengthscales: Sequence[float | jax.Array] | jax.Array,
    output_scales: Sequence[float | jax.Array] | jax.Array,
    scaling_factors: Sequence[float | jax.Array] | jax.Array,
    base_kernel_fn: KernelFn = rbf_kernel,
) -> jax.Array:
    r"""Kennedy & O'Hagan AR(1) joint kernel block matrix.

    Args:
        x1: ``(n1, d+1)`` augmented inputs whose final column is the
            integer fidelity level in ``{0, 1, ..., L-1}``.
        x2: ``(n2, d+1)`` augmented inputs.
        lengthscales: One length-scale per fidelity level.
        output_scales: One output-scale per fidelity level.
        scaling_factors: ``(L-1,)`` AR(1) coupling factors ``rho_1``,
            ..., ``rho_{L-1}``. Empty tuple for a single fidelity.
        base_kernel_fn: Base kernel callable; defaults to
            :func:`opifex.uncertainty.gp.rbf_kernel`.

    Returns:
        ``(n1, n2)`` joint Gram matrix.
    """
    ls_arr = jnp.asarray(lengthscales)
    os_arr = jnp.asarray(output_scales)
    sf_arr = jnp.asarray(scaling_factors)
    num_levels = ls_arr.shape[0]
    if os_arr.shape[0] != num_levels:
        raise ValueError(
            f"output_scales / lengthscales length mismatch: {os_arr.shape[0]} vs {num_levels}."
        )
    if sf_arr.shape[0] != num_levels - 1:
        raise ValueError(
            "scaling_factors length must equal num_levels-1: got "
            f"{sf_arr.shape[0]} for {num_levels} levels."
        )
    dtype = working_float_dtype(x1.dtype, x2.dtype, ls_arr.dtype, os_arr.dtype)
    ls_typed = ls_arr.astype(dtype)
    os_typed = os_arr.astype(dtype)
    sf_typed = sf_arr.astype(dtype)
    levels_1 = x1[:, -1].astype(jnp.int32)
    levels_2 = x2[:, -1].astype(jnp.int32)
    inputs_1 = x1[:, :-1].astype(dtype)
    inputs_2 = x2[:, :-1].astype(dtype)
    zeros_block: jax.Array = jnp.zeros((x1.shape[0], x2.shape[0]), dtype=dtype)
    base_gram_per_level: list[jax.Array] = [
        jnp.asarray(
            base_kernel_fn(
                inputs_1,
                inputs_2,
                lengthscale=ls_typed[k],
                output_scale=os_typed[k],
            ),
            dtype=dtype,
        )
        for k in range(num_levels)
    ]
    gram: jax.Array = zeros_block
    for i in range(num_levels):
        mask_i = (levels_1 == i)[:, None]
        for j in range(num_levels):
            mask_j = (levels_2 == j)[None, :]
            mask_ij = mask_i & mask_j
            min_ij = min(i, j)
            block_value: jax.Array = zeros_block
            for k in range(min_ij + 1):
                coupling = _product_scaling(
                    sf_typed, start=k, stop=i, dtype=dtype
                ) * _product_scaling(sf_typed, start=k, stop=j, dtype=dtype)
                block_value = block_value + coupling * base_gram_per_level[k]
            gram = jnp.where(mask_ij, block_value, gram)
    return gram


@struct.dataclass(kw_only=True)
class LinearMultiFidelityGPState:
    """Fitted state for a linear (K&O AR(1)) multi-fidelity GP.

    All numerical hyperparameters are stored as traceable ``jax.Array`` PyTree
    leaves so :func:`fit_linear_multi_fidelity_gp` and
    :func:`predict_linear_multi_fidelity_gp` compose cleanly with :func:`jax.jit`
    and :func:`jax.grad`.

    Attributes:
        x_augmented: ``(n_total, d+1)`` augmented training inputs
            including the fidelity-level column.
        y_train: ``(n_total,)`` training targets (concatenated across
            levels in increasing fidelity order).
        cholesky: Lower-triangular Cholesky factor of the joint
            ``K + noise_std**2 I`` Gram matrix.
        alpha: Pre-solved ``(K + sigma**2 I)^{-1} y``.
        lengthscales: ``(L,)`` per-level length-scales used at fit time.
        output_scales: ``(L,)`` per-level output-scales used at fit time.
        scaling_factors: ``(L-1,)`` AR(1) coupling factors used at fit time.
        noise_std: Scalar observation noise scale.
        base_kernel_fn: Kernel used internally (defaults to RBF).
    """

    x_augmented: jax.Array
    y_train: jax.Array
    cholesky: jax.Array
    alpha: jax.Array
    lengthscales: jax.Array
    output_scales: jax.Array
    scaling_factors: jax.Array
    noise_std: jax.Array
    base_kernel_fn: KernelFn = struct.field(pytree_node=False, default=rbf_kernel)


def _augment_with_level(x: jax.Array, level: int) -> jax.Array:
    """Append a constant fidelity-level column to ``x`` preserving floating dtype."""
    dtype = working_float_dtype(x.dtype)
    level_column = jnp.full((x.shape[0], 1), float(level), dtype=dtype)
    return jnp.concatenate([x.astype(dtype), level_column], axis=1)


def fit_linear_multi_fidelity_gp(
    *,
    x_train_per_level: Sequence[jax.Array],
    y_train_per_level: Sequence[jax.Array],
    lengthscales: Sequence[float | jax.Array] | jax.Array,
    output_scales: Sequence[float | jax.Array] | jax.Array,
    scaling_factors: Sequence[float | jax.Array] | jax.Array,
    noise_std: float | jax.Array,
    base_kernel_fn: KernelFn = rbf_kernel,
) -> LinearMultiFidelityGPState:
    r"""Fit a linear (K&O AR(1)) multi-fidelity GP.

    Args:
        x_train_per_level: Per-fidelity training inputs (each ``(n_i, d)``).
        y_train_per_level: Per-fidelity training targets (each ``(n_i,)``).
        lengthscales: ``(L,)`` per-level length-scales.
        output_scales: ``(L,)`` per-level output-scales.
        scaling_factors: ``(L-1,)`` AR(1) coupling factors.
        noise_std: Observation noise scale (also acts as the joint
            jitter for Cholesky stability).
        base_kernel_fn: Optional base kernel; defaults to
            :func:`opifex.uncertainty.gp.rbf_kernel`.

    Returns:
        :class:`LinearMultiFidelityGPState` with Cholesky + ``alpha``.

    Raises:
        ValueError: If concrete ``noise_std <= 0`` or level sequence lengths mismatch.
    """
    if message := nonpositive_message("noise_std", noise_std):
        raise ValueError(message)
    if len(x_train_per_level) != len(y_train_per_level):
        raise ValueError(
            f"x_train_per_level and y_train_per_level must have equal length; got "
            f"{len(x_train_per_level)} vs {len(y_train_per_level)}."
        )
    augmented_per_level = [
        _augment_with_level(x_train_per_level[level], level)
        for level in range(len(x_train_per_level))
    ]
    x_augmented = jnp.concatenate(augmented_per_level, axis=0)
    y_train = jnp.concatenate(list(y_train_per_level), axis=0)
    gram = linear_multi_fidelity_kernel(
        x_augmented,
        x_augmented,
        lengthscales=lengthscales,
        output_scales=output_scales,
        scaling_factors=scaling_factors,
        base_kernel_fn=base_kernel_fn,
    )
    dtype = gram.dtype
    noise_arr = jnp.asarray(noise_std, dtype=dtype)
    gram_jittered = gram + (noise_arr * noise_arr) * jnp.eye(gram.shape[0], dtype=dtype)
    cholesky = jnp.linalg.cholesky(gram_jittered)
    alpha = jax.scipy.linalg.cho_solve((cholesky, True), y_train.astype(dtype))
    return LinearMultiFidelityGPState(
        x_augmented=x_augmented,
        y_train=y_train,
        cholesky=cholesky,
        alpha=alpha,
        lengthscales=jnp.asarray(lengthscales, dtype=dtype),
        output_scales=jnp.asarray(output_scales, dtype=dtype),
        scaling_factors=jnp.asarray(scaling_factors, dtype=dtype),
        noise_std=noise_arr,
        base_kernel_fn=base_kernel_fn,
    )


def _linear_mf_diagonal(
    x_test: jax.Array,
    *,
    target_level: int,
    lengthscales: Sequence[float | jax.Array] | jax.Array,
    output_scales: Sequence[float | jax.Array] | jax.Array,
    scaling_factors: Sequence[float | jax.Array] | jax.Array,
    base_kernel_fn: KernelFn,
) -> jax.Array:
    """Evaluate marginal prior variances ``K_{ii}(x_q, x_q)`` in ``O(m * L)`` without ``(m, m)``."""
    ls_arr = jnp.asarray(lengthscales)
    os_arr = jnp.asarray(output_scales)
    sf_arr = jnp.asarray(scaling_factors)
    validate_target_level(target_level, ls_arr.shape[0])
    dtype = working_float_dtype(x_test.dtype, ls_arr.dtype, os_arr.dtype)
    inputs = x_test.astype(dtype)
    ls_typed = ls_arr.astype(dtype)
    os_typed = os_arr.astype(dtype)
    sf_typed = sf_arr.astype(dtype)
    diag = jnp.zeros((inputs.shape[0],), dtype=dtype)
    for k in range(target_level + 1):
        coupling = _product_scaling(sf_typed, start=k, stop=target_level, dtype=dtype)
        k_diag = jnp.asarray(
            kernel_diagonal(
                base_kernel_fn,
                inputs,
                lengthscale=ls_typed[k],
                output_scale=os_typed[k],
            ),
            dtype=dtype,
        )
        diag = diag + (coupling * coupling) * k_diag
    return diag


def predict_linear_multi_fidelity_gp(
    *,
    state: LinearMultiFidelityGPState,
    x_test: jax.Array,
    target_level: int,
) -> PredictiveDistribution:
    r"""Predict the GP posterior at ``x_test`` for the given fidelity level.

    Args:
        state: Fitted linear-MF state.
        x_test: ``(m, d)`` test inputs (without level column).
        target_level: Integer fidelity level in ``[0, num_levels - 1]`` (validated via
            ``validate_target_level``, raising ``ValueError`` if out of bounds or ``bool``).

    Returns:
        :class:`PredictiveDistribution` with mean and variance clamped at ``0.0``.
    """
    validate_target_level(target_level, state.lengthscales.shape[0])
    augmented_test = _augment_with_level(x_test, target_level)
    k_cross = linear_multi_fidelity_kernel(
        augmented_test,
        state.x_augmented,
        lengthscales=state.lengthscales,
        output_scales=state.output_scales,
        scaling_factors=state.scaling_factors,
        base_kernel_fn=state.base_kernel_fn,
    )
    k_test_diag = _linear_mf_diagonal(
        x_test,
        target_level=target_level,
        lengthscales=state.lengthscales,
        output_scales=state.output_scales,
        scaling_factors=state.scaling_factors,
        base_kernel_fn=state.base_kernel_fn,
    )
    out_dtype = working_float_dtype(x_test.dtype)
    solve_dtype = promote_dtypes(k_cross.dtype, state.cholesky.dtype)
    mean = (k_cross.astype(solve_dtype) @ state.alpha.astype(solve_dtype)).astype(out_dtype)
    v_solve = jax.scipy.linalg.solve_triangular(
        state.cholesky.astype(solve_dtype), k_cross.T.astype(solve_dtype), lower=True
    )
    variance = (k_test_diag.astype(solve_dtype) - jnp.sum(v_solve**2, axis=0)).astype(out_dtype)
    variance = jnp.maximum(variance, jnp.asarray(0.0, dtype=out_dtype))
    return gaussian_process_predictive(
        mean,
        variance,
        epistemic=variance,
        total_uncertainty=variance,
        metadata=compose_method_metadata(
            method=DefaultStrategy.GAUSSIAN_PROCESS.value,
            source_package=_LINEAR_MF_SOURCE_PACKAGE,
            extra=(
                ("estimator", "linear_multi_fidelity_gp"),
                (
                    "paper",
                    "Kennedy & O'Hagan 2000 AR(1) multi-fidelity GP",
                ),
                ("target_level", str(target_level)),
            ),
        ),
    )


__all__ = [
    "LinearMultiFidelityGPState",
    "fit_linear_multi_fidelity_gp",
    "linear_multi_fidelity_kernel",
    "predict_linear_multi_fidelity_gp",
]
