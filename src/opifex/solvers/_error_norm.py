"""Shared Hairer-Wanner weighted RMS local error norm for ODE solvers."""

import math

import jax
import jax.numpy as jnp


def validate_error_tolerances(
    rtol: float | None,
    atol: float | None,
) -> tuple[float, float] | None:
    """Validate an optional ``(rtol, atol)`` pair for embedded error norm reporting.

    Args:
        rtol: Optional relative tolerance.
        atol: Optional absolute tolerance.

    Returns:
        ``(float(rtol), float(atol))`` when both are set, or ``None`` when both are ``None``.

    Raises:
        TypeError: If either tolerance is a ``bool``.
        ValueError: If only one tolerance is provided or either is non-positive / non-finite.
    """
    if rtol is None and atol is None:
        return None
    if rtol is None or atol is None:
        msg = f"rtol and atol must both be set or both be None; got rtol={rtol}, atol={atol}."
        raise ValueError(msg)
    if isinstance(rtol, bool) or isinstance(atol, bool):
        msg = (
            "rtol and atol must be finite positive floats, not bool; "
            f"got rtol={rtol!r}, atol={atol!r}."
        )
        raise TypeError(msg)
    if not (rtol > 0.0 and math.isfinite(rtol) and atol > 0.0 and math.isfinite(atol)):
        msg = f"rtol and atol must be finite and strictly positive; got rtol={rtol}, atol={atol}."
        raise ValueError(msg)
    return float(rtol), float(atol)


def weighted_rms_error_norm(
    err: jax.Array,
    y_prev: jax.Array,
    y_next: jax.Array,
    *,
    rtol: float | jax.Array,
    atol: float | jax.Array,
) -> jax.Array:
    """Compute the Hairer-Wanner weighted RMS local error norm behind ``lax.stop_gradient``.

    Evaluates ``sqrt(mean(|err / (atol + rtol * max(|y_prev|, |y_next|))|^2))``
    (Hairer & Wanner 1996, §II.4, Eq. 4.11; complex-state scaling and real norm matching
    SciPy ``solve_ivp``, ``scipy/integrate/_ivp/ivp.py:177-180``, ``_ivp/rk.py:146``, and
    ``_ivp/common.py:63-65``) behind :func:`jax.lax.stop_gradient` (matching diffrax
    ``PIDController``).

    Uses the plain (unscaled) RMS form rather than a max-scaled reduction to save one
    reduction and one division per step: both forms agree unless a component ratio exceeds
    ``sqrt(finfo(real_dtype).max)`` (~``1.3e154`` in ``float64``, ~``1.8e19`` in
    ``float32``), above which squaring overflows to ``+inf`` and already signals rejection
    under the ``norm <= 1`` acceptance test. Non-finite inputs map to real ``+inf`` before
    squaring so the norm never produces ``NaN``.

    Args:
        err: Local truncation error estimate array (real or complex).
        y_prev: State at the start of the step.
        y_next: Candidate state at the end of the step.
        rtol: Strictly positive relative tolerance.
        atol: Strictly positive absolute tolerance.

    Returns:
        Scalar real weighted RMS error norm of dtype ``jnp.finfo(y_next.dtype).dtype``,
        with zero gradient through all inputs.
    """
    dtype = y_next.dtype
    real_dtype = jnp.finfo(dtype).dtype
    err_sg = jax.lax.stop_gradient(err)
    y_prev_sg = jax.lax.stop_gradient(y_prev)
    y_next_sg = jax.lax.stop_gradient(y_next)
    nonfinite = (
        ~jnp.all(jnp.isfinite(y_prev_sg))
        | ~jnp.all(jnp.isfinite(y_next_sg))
        | ~jnp.all(jnp.isfinite(err_sg))
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    one_real = jnp.asarray(1.0, dtype=real_dtype)
    safe_prev = jnp.where(nonfinite, zero, y_prev_sg)
    safe_next = jnp.where(nonfinite, zero, y_next_sg)
    safe_err = jnp.where(nonfinite, zero, err_sg)
    scale = jnp.asarray(atol, dtype=real_dtype) + jnp.asarray(rtol, dtype=real_dtype) * jnp.maximum(
        jnp.abs(safe_prev), jnp.abs(safe_next)
    )
    safe_scale = jnp.where(nonfinite, one_real, scale)
    abs_ratio = jnp.abs(safe_err) / safe_scale
    wrms = jnp.sqrt(jnp.mean(abs_ratio * abs_ratio))
    return jnp.where(
        nonfinite | ~jnp.isfinite(wrms),
        jnp.asarray(jnp.inf, dtype=real_dtype),
        wrms,
    )


__all__ = ["validate_error_tolerances", "weighted_rms_error_norm"]
