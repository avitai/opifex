r"""Shared solver termination criteria, noise cushion, and ECNoise estimation.

Provides a single cited stopping, stagnation, and noise-cushion policy shared by
:class:`~opifex.solvers.proximal_gradient.ProximalGradient`,
:class:`~opifex.solvers.panoc.PANOCPlus`,
:class:`~opifex.optimization.second_order.lbfgs.LBFGSSolver`,
:class:`~opifex.optimization.second_order.wrappers.BFGSSolver`, and variational
assimilation loops in :mod:`opifex.optimization.variational.assimilation`:

* **Relative + absolute stationarity** (:func:`stationarity_threshold`,
  :func:`is_stationary`): compares the current stationarity residual against
  :math:`\text{atol} + \text{rtol}\,\|\rho(x_0)\|_\infty` with fixed initial scale
  :math:`\|\rho(x_0)\|_\infty` (matching the ``RegularizedOptimization.jl`` stopping form
  at ``R2_alg.jl:391-393`` and ``jaxopt``'s gradient-norm L-BFGS criterion). While
  ``RegularizedOptimization.jl`` defaults ``rtol = eps^(1/3)`` (``R2_alg.jl:289-290``),
  this repository defaults ``rtol=None`` uniformly across all solvers so absolute
  tolerances are not silently loosened unless relative scaling is explicitly requested.
* **No-progress stagnation detection** (:func:`update_no_progress_count`,
  :func:`is_no_progress_stalled`, :func:`termination_status`): counts consecutive
  bitwise-unchanged iterates and terminates with :attr:`~substrax.solver.Status.STALLED`
  (never success) once the count exceeds ``max_no_progress`` (default ``10``, following
  alpaqa ``PANOCParams::max_no_progress``, ``panoc.hpp:52``). Whereas alpaqa compares
  consecutive iterates ``curr->x == next->x`` starting on every ``max_no_progress``-th
  iteration (``panoc.tpp:434-435``), checking consecutive iterates every iteration detects
  exact stagnation in ``max_no_progress`` steps and fuses into one :math:`O(n)`
  elementwise comparison inside XLA.
* **Noise-aware quasi-Newton Armijo cushion** (:func:`sufficient_decrease_cushion`):
  evaluates the signed error-absorbing term of Hamaguchi, Marumo & Takeda (2026,
  arXiv:2603.10642v2, Eq. (3); reference ``HirokiHamaguchi/qnlab``
  ``qnlab/solver/qn_ntrqn.py:110``, MIT):

  .. math::

      \Delta_k = \frac{2\,\varepsilon_f\,\max(1, \bar{f}(x_k), -\bar{f}(x_k + \alpha d_k))}
                      {1 - \varepsilon_f},

  with optional traced ``eps_f`` (``None`` by default, yielding exact zero cushion),
  used exclusively in the quasi-Newton Strong Wolfe / Armijo line search.
* **Computational noise estimation** (:func:`ecnoise`): loop-free pure-JAX difference
  table estimator of Moré & Wild (2011, *SIAM J. Sci. Comput.* 33(3), 1292-1314,
  doi:10.1137/100786125), matching the MIT-licensed ``POptUS/CNoise`` reference
  implementation.

References:
    * Moré, J. J., & Wild, S. M. (2011). "Estimating computational noise."
      *SIAM J. Sci. Comput.* 33(3), 1292-1314. doi:10.1137/100786125.
    * Hamaguchi, H., Marumo, N., & Takeda, A. (2026). "Practical regularized
      quasi-Newton methods with inexact function values." arXiv:2603.10642v2,
      Eqs. (2) and (3); ``HirokiHamaguchi/qnlab`` ``qnlab/solver/qn_ntrqn.py:110``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from substrax.math import scaled_norm
from substrax.solver import Status


DEFAULT_MAX_NO_PROGRESS: int = 10
_ECNOISE_SPREAD_LIMIT: float = 0.1
_ECNOISE_RATIO_LIMIT: float = 4.0
_ECNOISE_MIN_POINTS: int = 4


def validate_traced_tolerance(
    name: str,
    value: float | jax.Array,
    *,
    allow_zero: bool = True,
    upper_bound: float | None = None,
) -> None:
    """Validate a host or concrete array scalar tolerance; skip traced JAX values.

    Args:
        name: Parameter name used in error messages.
        value: Scalar tolerance or noise bound.
        allow_zero: When ``True``, ``0.0`` is accepted; otherwise ``value > 0`` is required.
        upper_bound: Optional strict upper bound (e.g. ``1.0`` for ``eps_f``).

    Raises:
        TypeError: If ``value`` is a ``bool``.
        ValueError: If a concrete value is non-finite, negative (or non-positive when
            ``allow_zero=False``), or at/above ``upper_bound``.
    """
    if isinstance(value, bool):
        msg = f"{name} must be a finite scalar float, got bool"
        raise TypeError(msg)
    if isinstance(value, (int, float)):
        val_f = float(value)
        low_ok = val_f >= 0.0 if allow_zero else val_f > 0.0
        high_ok = True if upper_bound is None else val_f < upper_bound
        if not (math.isfinite(val_f) and low_ok and high_ok):
            bound_desc = (
                f"in [0, {upper_bound})"
                if upper_bound is not None and allow_zero
                else (
                    f"in (0, {upper_bound})"
                    if upper_bound is not None
                    else (">= 0" if allow_zero else "> 0")
                )
            )
            msg = f"{name} must be finite and {bound_desc}; got {value}"
            raise ValueError(msg)
        return

    arr = jnp.asarray(value)
    if arr.ndim != 0:
        msg = f"{name} must be a scalar, got shape {arr.shape}"
        raise ValueError(msg)
    try:
        is_fin = bool(jnp.isfinite(arr))
        low_ok = bool(arr >= 0.0) if allow_zero else bool(arr > 0.0)
        high_ok = True if upper_bound is None else bool(arr < upper_bound)
    except jax.errors.TracerBoolConversionError:
        return
    if not (is_fin and low_ok and high_ok):
        msg = f"{name} is outside its valid domain; got {value}"
        raise ValueError(msg)


def validate_max_no_progress(max_no_progress: int) -> None:
    """Validate the static consecutive-stagnation threshold.

    Args:
        max_no_progress: Maximum consecutive bitwise-unchanged iterations allowed before
            reporting :attr:`~substrax.solver.Status.STALLED`.

    Raises:
        ValueError: If ``max_no_progress`` is a ``bool`` or less than ``1``.
    """
    if isinstance(max_no_progress, bool) or max_no_progress < 1:
        msg = f"max_no_progress must be >= 1; got {max_no_progress}"
        raise ValueError(msg)


def stationarity_threshold(
    *,
    atol: float | jax.Array,
    initial_residual: jax.Array,
    rtol: float | jax.Array | None = None,
) -> jax.Array:
    r"""Compute ``atol + rtol * initial_residual`` in ``initial_residual.dtype``.

    Follows the ``RegularizedOptimization.jl`` stopping convention: the initial
    stationarity scale :math:`\|\rho(x_0)\|_\infty` is fixed at step 0, and ``rtol=None``
    reduces the threshold to pure absolute tolerance ``atol``.

    Args:
        atol: Traced or Python scalar absolute tolerance.
        initial_residual: Fixed initial stationarity residual :math:`\|\rho(x_0)\|_\infty`.
        rtol: Optional traced or Python scalar relative tolerance (``None`` disables the
            relative term).

    Returns:
        Scalar threshold array with the same dtype as ``initial_residual``.
    """
    dtype = initial_residual.dtype
    atol_arr = jnp.asarray(atol, dtype=dtype)
    if rtol is None:
        return atol_arr
    rtol_arr = jnp.asarray(rtol, dtype=dtype)
    return atol_arr + rtol_arr * initial_residual


def is_stationary(
    residual: jax.Array,
    *,
    atol: float | jax.Array,
    initial_residual: jax.Array,
    rtol: float | jax.Array | None = None,
) -> jax.Array:
    r"""Return ``True`` when ``residual`` is finite and within the stationarity threshold.

    Args:
        residual: Current stationarity residual :math:`\|\rho(x_k)\|_\infty`.
        atol: Traced or Python scalar absolute tolerance.
        initial_residual: Fixed initial stationarity residual :math:`\|\rho(x_0)\|_\infty`.
        rtol: Optional traced or Python scalar relative tolerance.

    Returns:
        Boolean scalar array indicating whether the stationarity criterion holds.
    """
    thresh = stationarity_threshold(atol=atol, initial_residual=initial_residual, rtol=rtol)
    return jnp.isfinite(residual) & (residual <= thresh)


def update_no_progress_count(
    x_prev: jax.Array,
    x_next: jax.Array,
    count: jax.Array,
    *,
    active: jax.Array,
) -> jax.Array:
    """Update the consecutive bitwise-unchanged iterate counter on active lanes.

    Alpaqa compares consecutive iterates ``curr->x == next->x`` starting on every
    ``max_no_progress``-th iteration (``panoc.tpp:434-435``, ``panoc.hpp:52``). Checking
    consecutive iterates every iteration detects exact stagnation after ``max_no_progress``
    steps and fuses into one elementwise comparison inside XLA.

    Args:
        x_prev: Previous iterate array.
        x_next: Candidate/next iterate array.
        count: Current ``int32`` consecutive no-progress counter.
        active: Boolean scalar indicating whether this lane executed an unconverged step.

    Returns:
        Updated ``int32`` counter (incremented when bitwise unchanged, reset to ``0`` on
        any change, preserved when inactive).
    """
    unchanged = jnp.all(x_next == x_prev) if x_prev.size > 0 else jnp.bool_(False)
    next_count = jnp.where(unchanged, count + jnp.int32(1), jnp.int32(0))
    return jnp.where(active, next_count, count)


def is_no_progress_stalled(
    count: jax.Array,
    max_no_progress: int = DEFAULT_MAX_NO_PROGRESS,
) -> jax.Array:
    """Return ``True`` once consecutive unchanged iterates exceed ``max_no_progress``.

    Args:
        count: Consecutive bitwise-unchanged iterate count (``int32``).
        max_no_progress: Maximum consecutive unchanged iterations permitted before stall.

    Returns:
        Boolean scalar array (``count > max_no_progress``).
    """
    return count > jnp.int32(max_no_progress)


def termination_status(
    *,
    has_nonfinite: jax.Array,
    converged: jax.Array,
    stalled: jax.Array,
) -> jax.Array:
    """Map loop termination flags to ``NONFINITE``, ``SUCCESS``, ``STALLED``, or ``MAX_ITERS``.

    Stagnation always maps to :attr:`~substrax.solver.Status.STALLED` and never to a
    success code.

    Args:
        has_nonfinite: Boolean scalar indicating non-finite objective, gradient, or iterate.
        converged: Boolean scalar indicating stationarity convergence.
        stalled: Boolean scalar indicating no-progress or line-search stagnation.

    Returns:
        Scalar ``int32`` :class:`~substrax.solver.Status` code.
    """
    return jnp.where(
        has_nonfinite,
        jnp.asarray(int(Status.NONFINITE), dtype=jnp.int32),
        jnp.where(
            converged,
            jnp.asarray(int(Status.SUCCESS), dtype=jnp.int32),
            jnp.where(
                stalled,
                jnp.asarray(int(Status.STALLED), dtype=jnp.int32),
                jnp.asarray(int(Status.MAX_ITERS), dtype=jnp.int32),
            ),
        ),
    )


def sufficient_decrease_cushion(
    f_curr: jax.Array,
    f_cand: jax.Array,
    eps_f: float | jax.Array | None = None,
) -> jax.Array:
    r"""Evaluate the Hamaguchi, Marumo & Takeda (2026) signed Armijo noise cushion :math:`\Delta_k`.

    Implements Eq. (3) of arXiv:2603.10642v2 (reference ``HirokiHamaguchi/qnlab``
    ``qnlab/solver/qn_ntrqn.py:110``, MIT):

    .. math::

        \Delta_k = \frac{2\,\varepsilon_f\,\max(1, \bar{f}(x_k), -\bar{f}(x_k + \alpha d_k))}
                        {1 - \varepsilon_f}.

    Using the signed terms ``f_curr`` and ``-f_cand`` ensures that an increase in the
    trial objective value never enlarges the relaxation (Section 3 of arXiv:2603.10642v2).
    When ``eps_f is None`` (the default), returns an exact zero scalar in ``f_curr.dtype``
    with no noise relaxation.

    Args:
        f_curr: Computed objective value at the current iterate :math:`x_k`.
        f_cand: Computed objective value at the trial iterate :math:`x_k + \alpha d_k`.
        eps_f: Optional traced mixed relative/absolute objective noise bound in ``[0, 1)``
            satisfying Eq. (2) (``|f(x) - fbar(x)| <= eps_f * max(1, |f(x)|)``).

    Returns:
        Non-negative scalar cushion :math:`\Delta_k` in ``f_curr.dtype``.
    """
    dtype = f_curr.dtype
    zero = jnp.zeros((), dtype=dtype)
    if eps_f is None:
        return zero
    one = jnp.ones((), dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    eps_arr = jnp.asarray(eps_f, dtype=dtype)
    safe_curr = jnp.where(jnp.isfinite(f_curr), f_curr, zero)
    safe_neg_cand = jnp.where(jnp.isfinite(f_cand), -f_cand, zero)
    scale = jnp.maximum(one, jnp.maximum(safe_curr, safe_neg_cand))
    return (two * eps_arr * scale) / (one - eps_arr)


def ecnoise(fval: jax.Array) -> tuple[jax.Array, jax.Array]:
    r"""Estimate objective noise from equally spaced samples via Moré & Wild (2011) ECNoise.

    Implements Algorithm ECNoise (Moré & Wild 2011, *SIAM J. Sci. Comput.* 33(3),
    1292-1314, doi:10.1137/100786125; reference ``POptUS/CNoise``) in pure, loop-free
    JAX over static-length 1-D sample arrays (``nf >= 4``, typically ``nf = 7``).

    ``ecnoise`` returns Moré & Wild's absolute noise level :math:`\sigma`, whereas
    :func:`sufficient_decrease_cushion` expects the mixed bound :math:`\varepsilon_f` of
    Hamaguchi, Marumo & Takeda (2026, Eq. (2):
    ``|f(x) - fbar(x)| <= eps_f * max(1, |f(x)|)``). Any absolute level
    ``noise_level < 1`` satisfies Eq. (2) directly with ``eps_f = noise_level``
    (conservative wherever ``|f(x)| > 1``).

    Return codes in ``inform`` follow Moré & Wild (2011):
    * ``1``: noise estimate accepted (first difference order with sign change and a
      3-column consistency ratio ``max / min <= 4``);
    * ``2``: at least ``nf / 2`` first differences vanish (sampling step ``h`` too small);
    * ``3``: sample spread exceeds ``0.1 * max(|fmin|, |fmax|)``, input is non-finite, or
      no difference order passes consistency (sampling step ``h`` too large).

    Args:
        fval: 1-D floating array of ``nf`` function values sampled at equally spaced points
            along a line (``nf >= 4``, typically ``nf = 7``).

    Returns:
        Tuple ``(noise_level, inform)`` where ``noise_level`` is the scalar estimated
        absolute noise level in ``fval.dtype`` (``0.0`` when ``inform != 1``) and
        ``inform`` is a scalar ``int32`` status code in ``{1, 2, 3}``.

    Raises:
        ValueError: If ``fval`` is not 1-D or has fewer than 4 elements.
    """
    arr = jnp.asarray(fval)
    if arr.ndim != 1 or arr.shape[0] < _ECNOISE_MIN_POINTS:
        msg = (
            f"fval must be a 1-D array with at least {_ECNOISE_MIN_POINTS} points, got {arr.shape}"
        )
        raise ValueError(msg)
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)

    nf = arr.shape[0]
    dtype = arr.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)

    all_finite = jnp.all(jnp.isfinite(arr))
    safe_arr = jnp.where(all_finite, arr, jnp.zeros_like(arr))
    fmin = jnp.min(safe_arr)
    fmax = jnp.max(safe_arr)
    scale = jnp.maximum(jnp.abs(fmax), jnp.abs(fmin))
    safe_scale = jnp.where(scale > zero, scale, one)
    spread_too_large = (scale > zero) & (
        ((fmax - fmin) / safe_scale) > jnp.asarray(_ECNOISE_SPREAD_LIMIT, dtype=dtype)
    )

    diffs = safe_arr
    gamma = 1.0
    levels_list: list[jax.Array] = []
    dsgn_list: list[jax.Array] = []
    too_many_zeros = jnp.bool_(False)

    for j in range(1, nf):
        count = nf - j
        diffs = diffs[1:] - diffs[:-1]
        if j == 1:
            too_many_zeros = (jnp.sum(diffs == zero, dtype=jnp.int32) * jnp.int32(2)) >= jnp.int32(
                nf
            )
        gamma = 0.5 * (j / (2 * j - 1)) * gamma
        coeff = jnp.asarray(math.sqrt(gamma / count), dtype=dtype)
        # Overflow/underflow-safe RMS via power-of-two scaled Euclidean norm.
        levels_list.append(coeff * scaled_norm(diffs))
        dsgn_list.append((jnp.min(diffs) < zero) & (jnp.max(diffs) > zero))

    levels = jnp.stack(levels_list)
    dsgn = jnp.stack(dsgn_list)

    ratio_limit = jnp.asarray(_ECNOISE_RATIO_LIMIT, dtype=dtype)
    ok_list: list[jax.Array] = []
    for k in range(nf - 3):
        window = levels[k : k + 3]
        ok_list.append((jnp.max(window) <= ratio_limit * jnp.min(window)) & dsgn[k])
    ok_vec = jnp.stack(ok_list)

    any_ok = jnp.any(ok_vec)
    first_k = jnp.argmax(ok_vec)
    fnoise_cand = levels[first_k]

    invalid_or_spread = (~all_finite) | spread_too_large
    inform = jnp.where(
        invalid_or_spread,
        jnp.int32(3),
        jnp.where(
            too_many_zeros,
            jnp.int32(2),
            jnp.where(any_ok, jnp.int32(1), jnp.int32(3)),
        ),
    )
    noise_level = jnp.where(inform == jnp.int32(1), fnoise_cand, zero)
    return noise_level, inform


__all__ = [
    "DEFAULT_MAX_NO_PROGRESS",
    "ecnoise",
    "is_no_progress_stalled",
    "is_stationary",
    "stationarity_threshold",
    "sufficient_decrease_cushion",
    "termination_status",
    "update_no_progress_count",
    "validate_max_no_progress",
    "validate_traced_tolerance",
]
