"""Pure-JAX sampling helpers for classical UQ workflows.

Four families covered:

* :func:`random_sample` — independent uniform Monte Carlo (caller-owned
  PRNG key — no hidden fixed seed).
* :func:`latin_hypercube_sample` — stratified Latin-hypercube design
  per McKay, Beckman, Conover (1979), Technometrics 21(2).
* :func:`halton_sequence` — deterministic low-discrepancy Halton
  sequence (Halton 1960) across the first 64 prime bases with overflow-free
  reciprocal radical-inverse accumulation and caller dtype preservation.
* :func:`sobol_sequence` — Joe & Kuo (2008, 2010) digital ``(t, m, s)``-net
  Sobol' sequence (up to ``21,201`` dimensions via ``scipy.stats.qmc.Sobol``)
  with optional pure-JAX base-2 digital shift randomization
  (Dick & Pillichshammer 2010, Theorem 13.7), fully compatible with
  ``jax.jit`` and ``jax.vmap`` for traced ``rng_key``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc
from substrax.math import working_float_dtype


_HALTON_PRIMES: tuple[int, ...] = (
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
    101,
    103,
    107,
    109,
    113,
    127,
    131,
    137,
    139,
    149,
    151,
    157,
    163,
    167,
    173,
    179,
    181,
    191,
    193,
    197,
    199,
    211,
    223,
    227,
    229,
    233,
    239,
    241,
    251,
    257,
    263,
    269,
    271,
    277,
    281,
    283,
    293,
    307,
    311,
)


def _validate_bounds(lower: jax.Array, upper: jax.Array, num_samples: int) -> int:
    """Validate matching 1-D bounds shapes and a positive count; return the dimension."""
    if lower.ndim != 1 or lower.shape != upper.shape or lower.shape[0] < 1:
        raise ValueError(
            f"lower and upper must share non-empty 1-D shape; got {lower.shape} vs {upper.shape}."
        )
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive; got {num_samples}.")
    return int(lower.shape[0])


def random_sample(
    *,
    num_samples: int,
    lower: jax.Array,
    upper: jax.Array,
    rng_key: jax.Array,
) -> jax.Array:
    """Independent uniform samples on the box ``[lower, upper]``.

    Args:
        num_samples: Number of samples ``N``.
        lower: Lower box bounds, shape ``(d,)``.
        upper: Upper box bounds, shape ``(d,)``.
        rng_key: Caller-owned JAX PRNG key.

    Returns:
        ``(N, d)`` uniform samples preserving the promoted floating dtype of
        ``(lower, upper)``.

    Raises:
        ValueError: On mismatched bounds or ``num_samples <= 0``.
    """
    dim = _validate_bounds(lower, upper, num_samples)
    dtype = working_float_dtype(lower, upper)
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)
    unit = jax.random.uniform(rng_key, (num_samples, dim), dtype=dtype)
    return unit * (hi - lo) + lo


def latin_hypercube_sample(
    *,
    num_samples: int,
    lower: jax.Array,
    upper: jax.Array,
    rng_key: jax.Array,
) -> jax.Array:
    """Latin-hypercube samples on ``[lower, upper]`` (McKay et al. 1979).

    Each dimension is partitioned into ``N`` equal strata, and one sample
    is drawn uniformly from each stratum with an independent random
    permutation per dimension.

    Args:
        num_samples: Number of samples ``N``.
        lower: Lower box bounds, shape ``(d,)``.
        upper: Upper box bounds, shape ``(d,)``.
        rng_key: Caller-owned JAX PRNG key.

    Returns:
        ``(N, d)`` Latin-hypercube samples preserving the promoted floating dtype of
        ``(lower, upper)``.

    Raises:
        ValueError: On mismatched bounds or ``num_samples <= 0``.
    """
    dim = _validate_bounds(lower, upper, num_samples)
    dtype = working_float_dtype(lower, upper)
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)
    perm_key, jitter_key = jax.random.split(rng_key)
    perm_keys = jax.random.split(perm_key, dim)
    perms = jnp.stack([jax.random.permutation(k, num_samples) for k in perm_keys], axis=1).astype(
        dtype
    )
    jitter = jax.random.uniform(jitter_key, (num_samples, dim), dtype=dtype)
    unit = (perms + jitter) / jnp.asarray(num_samples, dtype=dtype)
    return unit * (hi - lo) + lo


def _halton_van_der_corput(
    index: jax.Array,
    base: int,
    *,
    dtype: jnp.dtype,
    num_digits: int,
) -> jax.Array:
    """Overflow-free van der Corput radical-inverse sequence in ``base``."""
    inv_base = jnp.asarray(1.0 / base, dtype=dtype)
    base_int = jnp.asarray(base, dtype=index.dtype)

    def body(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        """Accumulate one radical-inverse digit using decaying factor ``base^{-k}``."""
        idx, value, factor = carry
        digit = (idx % base_int).astype(dtype)
        value = value + digit * factor
        idx = idx // base_int
        factor = factor * inv_base
        return (idx, value, factor), None

    init = (
        index,
        jnp.zeros(index.shape, dtype=dtype),
        jnp.full(index.shape, inv_base, dtype=dtype),
    )
    (_, value, _), _ = jax.lax.scan(body, init, None, length=num_digits)
    return value


def halton_sequence(
    *,
    num_samples: int,
    lower: jax.Array,
    upper: jax.Array,
    skip: int = 0,
) -> jax.Array:
    """Deterministic low-discrepancy Halton sequence on ``[lower, upper]``.

    Evaluates the van der Corput radical-inverse sequence in the first ``d`` prime bases
    using reciprocal-power accumulation (``factor *= 1 / base``) so large prime bases
    never overflow ``float32`` or ``float64``.

    Args:
        num_samples: Number of samples ``N``.
        lower: Lower box bounds, shape ``(d,)`` with ``d <= 64``.
        upper: Upper box bounds, shape ``(d,)`` with ``d <= 64``.
        skip: Number of leading sequence elements to skip (default ``0``).

    Returns:
        ``(N, d)`` Halton points preserving the promoted floating dtype of
        ``(lower, upper)``.

    Raises:
        ValueError: On mismatched bounds, ``num_samples <= 0``,
            ``skip < 0``, or ``d > 64``.
    """
    dim = _validate_bounds(lower, upper, num_samples)
    if skip < 0:
        raise ValueError(f"skip must be >= 0; got {skip}.")
    if dim > len(_HALTON_PRIMES):
        raise ValueError(
            f"Halton table covers up to {len(_HALTON_PRIMES)} dimensions; got d={dim}."
        )

    dtype = working_float_dtype(lower, upper)
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)
    max_index = skip + num_samples - 1
    int_dtype = jnp.int64 if max_index >= (1 << 31) else jnp.int32
    indices = jnp.arange(skip, skip + num_samples, dtype=int_dtype)

    columns = [
        _halton_van_der_corput(
            indices,
            _HALTON_PRIMES[i],
            dtype=dtype,
            num_digits=max(1, math.ceil(math.log(max(max_index + 1, 2), _HALTON_PRIMES[i])) + 1),
        )
        for i in range(dim)
    ]
    unit = jnp.stack(columns, axis=1)
    return unit * (hi - lo) + lo


def sobol_sequence(
    *,
    num_samples: int,
    lower: jax.Array,
    upper: jax.Array,
    rng_key: jax.Array | None = None,
    skip: int = 0,
) -> jax.Array:
    """Low-discrepancy Joe & Kuo Sobol' sequence on ``[lower, upper]``.

    Uses the public :class:`scipy.stats.qmc.Sobol` Joe & Kuo (2008, 2010) direction
    numbers (supporting up to ``21,201`` dimensions) to construct the exact dyadic
    integer lattice statically at trace time, then applies an optional pure-JAX
    per-dimension base-2 digital XOR shift using ``rng_key`` (Dick & Pillichshammer
    2010, Theorem 13.7). The base-2 digital shift preserves every elementary dyadic
    interval of the ``(t, m, s)``-net while making every point marginally uniform on
    ``[lower, upper)`` and keeping the call ``jax.jit``- and ``jax.vmap``-compatible
    with traced ``rng_key``.

    Args:
        num_samples: Positive number of samples ``N`` (powers of two preserve exact
            ``(t, m, s)``-net balance).
        lower: Lower box bounds, shape ``(d,)`` with ``d <= 21201``.
        upper: Upper box bounds, shape ``(d,)`` with ``d <= 21201``.
        rng_key: Optional caller-owned JAX PRNG key for unbiased base-2 digital-shift
            randomization. When ``None``, returns the deterministic unscrambled sequence.
        skip: Non-negative number of leading sequence points to skip (default ``0``).

    Returns:
        ``(N, d)`` Sobol' points preserving the promoted floating dtype of
        ``(lower, upper)``.

    Raises:
        ValueError: On mismatched bounds, ``num_samples <= 0``, ``skip < 0``, or
            unsupported dimension.
    """
    dim = _validate_bounds(lower, upper, num_samples)
    if skip < 0:
        raise ValueError(f"skip must be >= 0; got {skip}.")

    dtype = working_float_dtype(lower, upper)
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)

    # 30-bit dyadic lattice fits exact uint32 arithmetic (2^30 exact in float64 and within
    # SciPy's default 30-bit Sobol precision; 24 bits fit float32 significand cleanly).
    bits = 30
    scale_int = 1 << bits
    engine = qmc.Sobol(d=dim, scramble=False, bits=bits)
    if skip > 0:
        engine.fast_forward(skip)
    raw_unit = engine.random(num_samples)
    base_ints = jnp.asarray(np.rint(raw_unit * scale_int).astype(np.uint32), dtype=jnp.uint32)

    if rng_key is not None:
        shift_ints = jax.random.randint(
            rng_key, shape=(1, dim), minval=0, maxval=scale_int, dtype=jnp.int32
        ).astype(jnp.uint32)
        shifted_ints = jnp.bitwise_xor(base_ints, shift_ints)
    else:
        shifted_ints = base_ints

    unit = shifted_ints.astype(dtype) * jnp.asarray(1.0 / scale_int, dtype=dtype)
    return unit * (hi - lo) + lo


__all__ = ["halton_sequence", "latin_hypercube_sample", "random_sample", "sobol_sequence"]
