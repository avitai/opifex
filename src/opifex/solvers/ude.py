"""Universal Differential Equation (UDE) and pure-JAX adaptive Tsit5 ODE solver.

Implements the UDE grey-box modelling framework of Rackauckas et al. (2020,
``arXiv:2001.04385``) together with a pure-JAX adaptive 7-stage FSAL Tsitouras
5(4) Runge-Kutta integrator (:func:`tsit5_solve`) with in-step pointer-driven
4th-degree continuous-extension dense output (:math:`O(h^5)` global dense accuracy),
Hairer-Nørsett-Wanner (§II.4) deadbeat I-controller step-size adaptation, and
discretize-then-optimize automatic differentiation in the mode ``UDEConfig.adjoint`` names
(checkpointed reverse mode by default; diffrax's ``RecursiveCheckpointAdjoint``,
``DirectAdjoint`` and ``ForwardMode``).

References:
    * Rackauckas, C., et al. (2020). "Universal Differential Equations for
      Scientific Machine Learning." ``arXiv:2001.04385``.
    * Tsitouras, Ch. (2011). "Runge-Kutta pairs of order 5(4) satisfying only
      the first column simplifying assumption." *Comput. Math. Appl.* 62(2),
      770-775.
    * Hairer, E., Nørsett, S. P., & Wanner, G. (2008). *Solving Ordinary
      Differential Equations I: Nonstiff Problems* (2nd rev. ed.), §II.4, Eq. (4.13).
    * Chen, R. T. Q., et al. (2018). "Neural Ordinary Differential Equations."
      *NeurIPS*.
"""

# ruff: noqa: F821  # jaxtyping dimension names (dim, n_times, etc.)

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

import jax
import jax.numpy as jnp
from flax import nnx, struct
from jaxtyping import Array, Float
from substrax.solver import is_successful, Status

from opifex.core.solver.adjoint import DirectAdjoint, ForwardMode, RecursiveCheckpointAdjoint
from opifex.core.solver.implicit import infer_inexact_dtype
from opifex.core.solver.solution import Solution


# Tsitouras (2011, Table 1) 7-stage FSAL 5(4) explicit Runge-Kutta tableau.
_TSIT5_C: Final[tuple[float, ...]] = (
    0.161,
    0.327,
    0.9,
    0.9800255409045097,
    1.0,
    1.0,
)

_TSIT5_A2: Final[tuple[float, ...]] = (0.161,)
_TSIT5_A3: Final[tuple[float, ...]] = (
    -0.008480655492356989,
    0.335480655492357,
)
_TSIT5_A4: Final[tuple[float, ...]] = (
    2.8971530571054935,
    -6.359448489975075,
    4.3622954328695815,
)
_TSIT5_A5: Final[tuple[float, ...]] = (
    5.325864828439257,
    -11.748883564062828,
    7.4955393428898365,
    -0.09249506636175525,
)
_TSIT5_A6: Final[tuple[float, ...]] = (
    5.86145544294642,
    -12.92096931784711,
    8.159367898576159,
    -0.071584973281401,
    -0.028269050394068383,
)
_TSIT5_B_SOL: Final[tuple[float, ...]] = (
    0.09646076681806523,
    0.01,
    0.4798896504144996,
    1.3790085741037418,
    -3.2900695154360807,
    2.324710524099774,
)
_TSIT5_B_ERR: Final[tuple[float, ...]] = (
    0.0017800110522257771,
    0.0008164344596567469,
    -0.007880878010261996,
    0.1447110071732629,
    -0.5823571654525552,
    0.45808210592918697,
    -1.0 / 66.0,
)


@dataclass(frozen=True)
class UDEConfig:
    """Configuration for Tsit5 UDE / NeuralODE integration.

    Attributes:
        dt0: Initial step size (or constant step size when ``adaptive=False``).
        rtol: Relative tolerance for local truncation error control.
        atol: Absolute tolerance for local truncation error control.
        max_steps: Maximum integration step attempts.
        dtmin: Optional minimum step size ``> 0`` for adaptive control.
        force_dtmin: When ``True`` (default), clamp ``|dt|`` to ``dtmin`` and accept
            steps taken at ``dtmin``; when ``False``, halt with
            :attr:`~substrax.solver.Status.STEP_TOO_SMALL` if ``|dt| < dtmin``.
        adaptive: When ``True`` (default), adapt step sizes via the
            Hairer-Nørsett-Wanner (§II.4) deadbeat I-controller; when ``False``,
            advance with constant step size ``dt0`` (clamping the final step to ``t1``).
        adjoint: How the solve is differentiated, as in diffrax:
            :class:`~opifex.core.solver.RecursiveCheckpointAdjoint` (default; reverse mode,
            memory bounded by its ``checkpoints``),
            :class:`~opifex.core.solver.DirectAdjoint` (forward and reverse mode) or
            :class:`~opifex.core.solver.ForwardMode` (forward mode).
    """

    dt0: float = 0.01
    rtol: float = 1e-5
    atol: float = 1e-5
    max_steps: int = 4096
    dtmin: float | None = None
    force_dtmin: bool = True
    adaptive: bool = True
    adjoint: RecursiveCheckpointAdjoint | DirectAdjoint | ForwardMode = field(
        default_factory=RecursiveCheckpointAdjoint
    )


class _Tsit5Carry(struct.PyTreeNode):
    """Internal carry threaded through the Tsit5 step loop."""

    t: Array
    y: Array
    f: Array
    dt: Array
    at_dtmin: Array
    step_attempts: Array
    accepted_steps: Array
    save_idx: Array
    done: Array
    has_nonfinite: Array
    step_too_small: Array
    ys: Array
    dt_buf: Any = None
    accept_buf: Any = None


class _StepTapeCarry(struct.PyTreeNode):
    """Lightweight carry for recording accepted adaptive step sizes prior to replay."""

    t: Array
    y: Array
    f: Array
    dt: Array
    at_dtmin: Array
    step_attempts: Array
    accepted_steps: Array
    done: Array
    has_nonfinite: Array
    step_too_small: Array
    dt_tape: Any


def _validate_ude_config(config: UDEConfig) -> None:
    """Validate static adaptive-integration parameters before tracing.

    Args:
        config: Solver configuration.

    Raises:
        TypeError: When ``force_dtmin`` or ``adaptive`` is not a ``bool``, or ``adjoint`` is not
            one of the three ODE adjoints.
        ValueError: When ``max_steps < 1`` or ``dt0`` / ``rtol`` / ``atol`` / ``dtmin``
            are non-positive or non-finite.
    """
    if config.max_steps < 1:
        raise ValueError(f"max_steps must be at least 1; got {config.max_steps}.")
    if not all(x > 0.0 and math.isfinite(x) for x in (config.dt0, config.rtol, config.atol)):
        raise ValueError(
            "dt0, rtol, and atol must be finite and strictly positive; got "
            f"dt0={config.dt0}, rtol={config.rtol}, atol={config.atol}."
        )
    if config.dtmin is not None and (config.dtmin <= 0.0 or not math.isfinite(config.dtmin)):
        raise ValueError(f"dtmin must be finite and strictly positive; got dtmin={config.dtmin}.")
    if not isinstance(config.force_dtmin, bool):
        raise TypeError(f"force_dtmin must be a bool; got {type(config.force_dtmin).__name__}.")
    if not isinstance(config.adaptive, bool):
        raise TypeError(f"adaptive must be a bool; got {type(config.adaptive).__name__}.")
    if not isinstance(config.adjoint, (RecursiveCheckpointAdjoint, DirectAdjoint, ForwardMode)):
        raise TypeError(
            "adjoint must be RecursiveCheckpointAdjoint, DirectAdjoint or ForwardMode; "
            f"got {type(config.adjoint).__name__}."
        )


def _tsit5_single_step(
    rhs_fn: Callable[[Array, Array], Array],
    t_c: Array,
    y_c: Array,
    f1: Array,
    dt: Array,
) -> tuple[Array, Array, Array, Array]:
    """Advance one 7-stage FSAL Tsit5 step (6 RHS evaluations)."""
    dtype = y_c.dtype
    c = tuple(jnp.asarray(val, dtype=dtype) for val in _TSIT5_C)

    y2 = y_c + dt * (_TSIT5_A2[0] * f1)
    f2 = rhs_fn(t_c + c[0] * dt, y2)

    y3 = y_c + dt * (_TSIT5_A3[0] * f1 + _TSIT5_A3[1] * f2)
    f3 = rhs_fn(t_c + c[1] * dt, y3)

    y4 = y_c + dt * (_TSIT5_A4[0] * f1 + _TSIT5_A4[1] * f2 + _TSIT5_A4[2] * f3)
    f4 = rhs_fn(t_c + c[2] * dt, y4)

    y5 = y_c + dt * (_TSIT5_A5[0] * f1 + _TSIT5_A5[1] * f2 + _TSIT5_A5[2] * f3 + _TSIT5_A5[3] * f4)
    f5 = rhs_fn(t_c + c[3] * dt, y5)

    y6 = y_c + dt * (
        _TSIT5_A6[0] * f1
        + _TSIT5_A6[1] * f2
        + _TSIT5_A6[2] * f3
        + _TSIT5_A6[3] * f4
        + _TSIT5_A6[4] * f5
    )
    f6 = rhs_fn(t_c + c[4] * dt, y6)

    y_cand = y_c + dt * (
        _TSIT5_B_SOL[0] * f1
        + _TSIT5_B_SOL[1] * f2
        + _TSIT5_B_SOL[2] * f3
        + _TSIT5_B_SOL[3] * f4
        + _TSIT5_B_SOL[4] * f5
        + _TSIT5_B_SOL[5] * f6
    )
    f7 = rhs_fn(t_c + c[5] * dt, y_cand)

    fs = jnp.stack([f1, f2, f3, f4, f5, f6, f7], axis=0)
    b_err = jnp.asarray(_TSIT5_B_ERR, dtype=dtype)
    y_err = dt * jnp.einsum("s,s...->...", b_err, fs)
    ks = dt * fs
    return y_cand, f7, y_err, ks


def _tsit5_poly_eval_one(
    seg_t0: Array,
    seg_t1: Array,
    seg_y0: Array,
    seg_ks: Array,
    t_query: Array,
) -> Array:
    """Evaluate Tsitouras (2011) 4th-degree continuous extension at scalar ``t_query``."""
    dtype = seg_y0.dtype
    span = seg_t1 - seg_t0
    has_span = jnp.abs(span) > 0.0
    safe_span = jnp.where(has_span, span, jnp.ones_like(span))
    theta = jnp.where(has_span, (t_query - seg_t0) / safe_span, jnp.zeros_like(t_query))
    theta2 = theta * theta

    b1 = (
        -1.0530884977290216
        * theta
        * (theta - 1.3299890189751412)
        * (theta2 - 1.4364028541716351 * theta + 0.7139816917074209)
    )
    b2 = 0.1017 * theta2 * (theta2 - 2.1966568338249754 * theta + 1.2949852507374631)
    b3 = 2.4906272856512528 * theta2 * (theta2 - 2.3853564547206166 * theta + 1.5780346820809249)
    b4 = -16.548102889244903 * (theta - 1.2171292729553324) * (theta - 0.6162040603780009) * theta2
    b5 = 47.37952196281928 * (theta - 1.2030712083723626) * (theta - 0.6580472926535474) * theta2
    b6 = -34.87065786149661 * (theta - 1.2) * (theta - 2.0 / 3.0) * theta2
    b7 = 2.5 * (theta - 1.0) * (theta - 0.6) * theta2

    weights = jnp.stack([b1, b2, b3, b4, b5, b6, b7], axis=0).astype(dtype)
    return seg_y0 + jnp.matmul(weights, seg_ks)


def _spacing_min_step(t_val: Array, direction: Array) -> Array:
    """Floating-point number-spacing floor ``10 * |nextafter(t, dir * inf) - t|``."""
    t_clean = jax.lax.stop_gradient(t_val)
    target = direction * jnp.asarray(jnp.inf, dtype=t_val.dtype)
    return 10.0 * jnp.abs(jnp.nextafter(t_clean, target) - t_clean)


def _i_controller_adapt_step(
    y_c: Array,
    y_cand: Array,
    y_err: Array,
    at_dtmin: Array,
    *,
    rtol: float,
    atol: float,
) -> tuple[Array, Array]:
    """Compute step acceptance and Hairer-Nørsett-Wanner (§II.4, Eq. 4.13) step factor."""
    dtype = y_c.dtype
    nan_cand = ~jnp.all(jnp.isfinite(y_cand)) | ~jnp.all(jnp.isfinite(y_err))
    safe_cand = jnp.where(nan_cand, y_c, y_cand)
    scale = jnp.asarray(atol, dtype=dtype) + jnp.asarray(rtol, dtype=dtype) * jnp.maximum(
        jnp.abs(y_c), jnp.abs(safe_cand)
    )
    ratio = jnp.where(nan_cand, jnp.inf, y_err / scale)
    scaled_err = jnp.sqrt(jnp.mean(ratio * ratio))
    accept = (~nan_cand) & ((scaled_err <= 1.0) | at_dtmin)

    inv_err = jax.lax.stop_gradient(1.0 / jnp.maximum(scaled_err, jnp.asarray(1e-10, dtype=dtype)))
    # Hairer, Nørsett & Wanner (2008, §II.4, Eq. 4.13) deadbeat I-controller:
    # safety = 0.9, exponent = 1 / 5 for the 5(4) pair, factor floor 1.0 on accepted
    # steps (never shrinking an accepted step) and ceiling 0.9 on rejected steps.
    raw_factor = 0.9 * (inv_err ** (1.0 / 5.0))
    f_min = jnp.where(accept, jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.2, dtype=dtype))
    f_max = jnp.where(accept, jnp.asarray(10.0, dtype=dtype), jnp.asarray(0.9, dtype=dtype))
    factor = jax.lax.stop_gradient(jnp.clip(raw_factor, f_min, f_max))
    return accept, factor


def _update_step_size(
    carry: _Tsit5Carry | _StepTapeCarry,
    step_dt: Array,
    factor: Array,
    accept: Array,
    next_done: Array,
    next_t: Array,
    direction: Array,
    cfg: UDEConfig,
) -> tuple[Array, Array, Array]:
    """Update ``(next_dt, next_at_dtmin, step_too_small)`` with ``dtmin`` and spacing guards."""
    dtype = step_dt.dtype
    dt_next_abs = jnp.abs(jax.lax.stop_gradient(step_dt)) * factor
    hit_dtmin_err = jnp.asarray(False)
    next_at_dtmin = jnp.asarray(False)

    if cfg.dtmin is not None:
        dtmin_val = jnp.asarray(cfg.dtmin, dtype=dtype)
        if not cfg.force_dtmin:
            hit_dtmin_err = (~next_done) & (dt_next_abs < dtmin_val)
        dt_next_abs = jnp.where(carry.at_dtmin & (factor == 1.0), dtmin_val, dt_next_abs)
        dt_next_abs = jnp.maximum(dt_next_abs, dtmin_val)

    min_step_curr = _spacing_min_step(carry.t, direction)
    min_step_next = _spacing_min_step(next_t, direction)
    hit_spacing = (~next_done) & (~accept) & (dt_next_abs < min_step_curr)
    dt_next_abs = jnp.where(accept, jnp.maximum(dt_next_abs, min_step_next), dt_next_abs)
    if cfg.dtmin is not None:
        next_at_dtmin = jnp.asarray(cfg.force_dtmin) & (
            dt_next_abs <= jnp.asarray(cfg.dtmin, dtype=dtype)
        )
    return direction * dt_next_abs, next_at_dtmin, hit_dtmin_err | hit_spacing


def _lane_is_active(carry: _Tsit5Carry | _StepTapeCarry, max_steps: int) -> Array:
    """Return ``True`` while a trajectory lane still has integration steps to take."""
    return (
        (~carry.done)
        & (~carry.has_nonfinite)
        & (~carry.step_too_small)
        & (carry.step_attempts < max_steps)
    )


def _advance_saved_points_in_step(
    c: _Tsit5Carry,
    t_cand: Array,
    ks: Array,
    ts_f: Array,
    direction: Array,
    step_accepted: Array,
    cfg: UDEConfig,
) -> tuple[Array, Array]:
    """Interpolate only the ``ts_f`` entries falling inside the accepted step ``(c.t, t_cand]``."""
    n_times = ts_f.shape[0]
    dir_t_cand = jax.lax.stop_gradient(direction * t_cand)

    def _in_step_at_pointer(idx: Array) -> Array:
        """Return ``True`` when the current ``ts_f`` pointer lies within the accepted step."""
        safe_idx = jnp.minimum(idx, n_times - 1)
        t_target = ts_f[safe_idx]
        return (
            step_accepted
            & (idx < n_times)
            & (jax.lax.stop_gradient(direction * t_target) <= dir_t_cand)
        )

    def save_cond(save_state: tuple[Array, Array]) -> Array:
        """Continue saving while the active ``ts_f`` pointer lies inside the accepted step."""
        idx, _ys_curr = save_state
        return _in_step_at_pointer(idx)

    def save_body(save_state: tuple[Array, Any]) -> tuple[Array, Any]:
        """Evaluate the dense 4th-degree interpolant at ``ts_f[idx]`` and advance ``idx``."""
        idx, ys_curr = save_state
        in_range = _in_step_at_pointer(idx)
        safe_idx = jnp.minimum(idx, n_times - 1)
        y_interp = _tsit5_poly_eval_one(c.t, t_cand, c.y, ks, ts_f[safe_idx])
        return idx + in_range.astype(jnp.int32), ys_curr.at[safe_idx].set(y_interp, pred=in_range)

    return cfg.adjoint.inner_while_loop(
        save_cond,
        save_body,
        (c.save_idx, c.ys),
        max_steps=n_times,
        buffers=lambda s: s[1],
    )


def _record_adaptive_step_tape(
    rhs_fn: Callable[[Array, Array], Array],
    init_tape: _StepTapeCarry,
    t1: Array,
    direction: Array,
    cfg: UDEConfig,
) -> tuple[Array, Array, Array, Array, Array]:
    """Record accepted adaptive step sizes in an undifferentiated ``lax.while_loop``.

    Separating adaptive step selection from rematerialized differentiation (Zhang et al.
    2022, PETSc TSAdjoint; Zhuang et al. 2020, ACA) prevents compiler floating-point
    contraction differences between forward and recomputed passes from drifting the step grid.
    """
    dtype = init_tape.y.dtype
    eps = float(jnp.finfo(dtype).eps)

    def tape_body(c: _StepTapeCarry) -> _StepTapeCarry:
        """Advance one adaptive step and store accepted ``step_dt`` into ``dt_tape``."""
        active = _lane_is_active(c, cfg.max_steps)
        rem = t1 - c.t
        rem_abs = jnp.abs(rem)
        dt_abs = jnp.abs(c.dt)
        hitting_end = dt_abs >= rem_abs * (1.0 - 10.0 * eps)
        step_dt = jnp.where(hitting_end, rem, c.dt)
        t_cand = jnp.where(hitting_end, t1, c.t + step_dt)

        y_cand, f7, y_err, _ks = _tsit5_single_step(rhs_fn, c.t, c.y, c.f, step_dt)
        nonfinite_step = ~jnp.all(jnp.isfinite(y_cand)) | ~jnp.all(jnp.isfinite(f7))
        accept, factor = _i_controller_adapt_step(
            c.y, y_cand, y_err, c.at_dtmin, rtol=cfg.rtol, atol=cfg.atol
        )
        next_t = jnp.where(accept, t_cand, c.t)
        next_y = jnp.where(accept, y_cand, c.y)
        next_f = jnp.where(accept, f7, c.f)
        next_done = accept & hitting_end
        next_dt, next_at_dtmin, hit_small = _update_step_size(
            c, step_dt, factor, accept, next_done, next_t, direction, cfg
        )
        write_idx = jnp.minimum(c.accepted_steps, cfg.max_steps - 1)
        next_tape = c.dt_tape.at[write_idx].set(step_dt, pred=active & accept)
        return _StepTapeCarry(
            t=next_t,
            y=next_y,
            f=next_f,
            dt=next_dt,
            at_dtmin=next_at_dtmin,
            step_attempts=c.step_attempts + active.astype(jnp.int32),
            accepted_steps=c.accepted_steps + (active & accept).astype(jnp.int32),
            done=c.done | (active & next_done),
            has_nonfinite=c.has_nonfinite | (active & nonfinite_step & c.at_dtmin),
            step_too_small=c.step_too_small | (active & hit_small),
            dt_tape=next_tape,
        )

    final_tape = ForwardMode().while_loop(
        lambda c: _lane_is_active(c, cfg.max_steps),
        tape_body,
        init_tape,
        max_steps=cfg.max_steps,
        buffers=lambda c: c.dt_tape,
    )
    return (
        jax.lax.stop_gradient(final_tape.dt_tape),
        jax.lax.stop_gradient(final_tape.accepted_steps),
        jax.lax.stop_gradient(final_tape.done),
        jax.lax.stop_gradient(final_tape.has_nonfinite),
        jax.lax.stop_gradient(final_tape.step_too_small),
    )


def _make_tsit5_replay_body(
    rhs_fn: Callable[[Array, Array], Array],
    ts_f: Array,
    t1: Array,
    direction: Array,
    dt_tape: Array,
    n_accepted: Array,
    tape_done: Array,
    cfg: UDEConfig,
) -> Callable[[_Tsit5Carry], _Tsit5Carry]:
    """Build a fixed-grid Tsit5 replay step body following a recorded adaptive ``dt_tape``."""

    def body_fn(c: _Tsit5Carry) -> _Tsit5Carry:
        """Advance one recorded accepted step, preserving exact endpoint derivatives."""
        active = _lane_is_active(c, cfg.max_steps) & (c.step_attempts < n_accepted)
        safe_idx = jnp.minimum(c.step_attempts, cfg.max_steps - 1)
        hitting_end = tape_done & (c.step_attempts == n_accepted - 1)
        step_dt = jnp.where(hitting_end, t1 - c.t, dt_tape[safe_idx])
        t_cand = jnp.where(hitting_end, t1, c.t + step_dt)

        y_cand, f7, _y_err, ks = _tsit5_single_step(rhs_fn, c.t, c.y, c.f, step_dt)
        nonfinite_step = ~jnp.all(jnp.isfinite(y_cand)) | ~jnp.all(jnp.isfinite(f7))
        accept = ~nonfinite_step
        next_t = jnp.where(accept, t_cand, c.t)
        next_y = jnp.where(accept, y_cand, c.y)
        next_f = jnp.where(accept, f7, c.f)
        next_done = accept & hitting_end

        next_save_idx, cand_ys = _advance_saved_points_in_step(
            c, t_cand, ks, ts_f, direction, active & accept, cfg
        )
        return _Tsit5Carry(
            t=next_t,
            y=next_y,
            f=next_f,
            dt=c.dt,
            at_dtmin=c.at_dtmin,
            step_attempts=c.step_attempts + active.astype(jnp.int32),
            accepted_steps=c.accepted_steps + (active & accept).astype(jnp.int32),
            save_idx=next_save_idx,
            done=c.done | (active & next_done),
            has_nonfinite=c.has_nonfinite | (active & nonfinite_step),
            step_too_small=c.step_too_small,
            ys=cand_ys,
        )

    return body_fn


def _make_tsit5_step_body(
    rhs_fn: Callable[[Array, Array], Array],
    ts_f: Array,
    t1: Array,
    direction: Array,
    cfg: UDEConfig,
) -> Callable[[_Tsit5Carry], _Tsit5Carry]:
    """Build the per-lane-freezing adaptive Tsit5 step body with pointer ``ts`` saving."""
    dtype = ts_f.dtype

    def body_fn(c: _Tsit5Carry) -> _Tsit5Carry:
        """Advance or reject one Tsit5 step on active lanes and freeze finished lanes."""
        active = _lane_is_active(c, cfg.max_steps)
        rem = t1 - c.t
        rem_abs = jax.lax.stop_gradient(jnp.abs(rem))
        dt_abs = jax.lax.stop_gradient(jnp.abs(c.dt))
        hitting_end = dt_abs >= rem_abs * (1.0 - 10.0 * float(jnp.finfo(dtype).eps))
        step_dt = jnp.where(hitting_end, rem, c.dt)
        t_cand = jnp.where(hitting_end, t1, c.t + step_dt)

        y_cand, f7, y_err, ks = _tsit5_single_step(rhs_fn, c.t, c.y, c.f, step_dt)
        nonfinite_step = ~jnp.all(jnp.isfinite(y_cand)) | ~jnp.all(jnp.isfinite(f7))
        next_dt_buf = c.dt_buf
        next_acc_buf = c.accept_buf
        if cfg.adaptive:
            calc_accept, factor = _i_controller_adapt_step(
                c.y,
                y_cand,
                y_err,
                c.at_dtmin,
                rtol=cfg.rtol,
                atol=cfg.atol,
            )
            calc_next_t = jnp.where(calc_accept, t_cand, c.t)
            calc_next_done = calc_accept & hitting_end
            calc_next_dt, next_at_dtmin, hit_small = _update_step_size(
                c,
                step_dt,
                factor,
                calc_accept,
                calc_next_done,
                calc_next_t,
                direction,
                cfg,
            )
            if c.dt_buf is not None and c.accept_buf is not None:
                # Record (next_dt, accept) once during the forward pass; during checkpointed
                # reverse-mode recomputation, filled_buffers provides the exact forward decisions
                # so compiler FMA contraction differences cannot drift the step sequence.
                k_idx = jnp.minimum(c.step_attempts, cfg.max_steps - 1)
                rec_dt = jax.lax.stop_gradient(c.dt_buf[k_idx])
                rec_acc_code = jax.lax.stop_gradient(c.accept_buf[k_idx])
                has_rec = jnp.isfinite(rec_dt)
                accept = jnp.where(has_rec, rec_acc_code > 0, calc_accept)
                next_dt = jnp.where(has_rec, rec_dt, calc_next_dt)
                write_pred = active & (~has_rec)
                next_dt_buf = c.dt_buf.at[k_idx].set(
                    jax.lax.stop_gradient(next_dt), pred=write_pred
                )
                next_acc_buf = c.accept_buf.at[k_idx].set(
                    jnp.where(accept, jnp.int8(1), jnp.int8(-1)), pred=write_pred
                )
            else:
                accept = calc_accept
                next_dt = calc_next_dt
            next_t = jnp.where(accept, t_cand, c.t)
            next_y = jnp.where(accept, y_cand, c.y)
            next_f = jnp.where(accept, f7, c.f)
            next_done = accept & hitting_end
            terminal_nonfinite = nonfinite_step & c.at_dtmin
        else:
            accept = ~nonfinite_step
            next_t = jnp.where(accept, t_cand, c.t)
            next_y = jnp.where(accept, y_cand, c.y)
            next_f = jnp.where(accept, f7, c.f)
            next_done = accept & hitting_end
            next_dt = c.dt
            next_at_dtmin = jnp.asarray(False)
            hit_small = jnp.asarray(False)
            terminal_nonfinite = nonfinite_step

        next_save_idx, cand_ys = _advance_saved_points_in_step(
            c, t_cand, ks, ts_f, direction, active & accept, cfg
        )

        return _Tsit5Carry(
            t=next_t,
            y=next_y,
            f=next_f,
            dt=next_dt,
            at_dtmin=next_at_dtmin,
            step_attempts=c.step_attempts + active.astype(jnp.int32),
            accepted_steps=c.accepted_steps + (active & accept).astype(jnp.int32),
            save_idx=next_save_idx,
            done=c.done | (active & next_done),
            has_nonfinite=c.has_nonfinite | (active & terminal_nonfinite),
            step_too_small=c.step_too_small | (active & hit_small),
            ys=cand_ys,
            dt_buf=next_dt_buf,
            accept_buf=next_acc_buf,
        )

    return body_fn


def _run_tsit5_integration(
    rhs_fn: Callable[[Array, Array], Array],
    init_carry: _Tsit5Carry,
    ts_f: Array,
    direction: Array,
    cfg: UDEConfig,
) -> tuple[_Tsit5Carry, Array, Array, Array]:
    """Dispatch the Tsit5 step loop according to ``cfg.adaptive`` and ``cfg.adjoint``."""
    t1 = ts_f[-1]
    dtype = ts_f.dtype
    if cfg.adaptive and isinstance(cfg.adjoint, DirectAdjoint):
        init_tape = _StepTapeCarry(
            t=jax.lax.stop_gradient(init_carry.t),
            y=jax.lax.stop_gradient(init_carry.y),
            f=jax.lax.stop_gradient(init_carry.f),
            dt=jax.lax.stop_gradient(init_carry.dt),
            at_dtmin=jnp.asarray(False),
            step_attempts=jnp.asarray(0, dtype=jnp.int32),
            accepted_steps=jnp.asarray(0, dtype=jnp.int32),
            done=jax.lax.stop_gradient(init_carry.done),
            has_nonfinite=jax.lax.stop_gradient(init_carry.has_nonfinite),
            step_too_small=jnp.asarray(False),
            dt_tape=jnp.zeros((cfg.max_steps,), dtype=dtype),
        )
        dt_tape, n_accepted, tape_done, tape_nonfinite, tape_step_too_small = (
            _record_adaptive_step_tape(rhs_fn, init_tape, t1, direction, cfg)
        )
        replay_body = _make_tsit5_replay_body(
            rhs_fn, ts_f, t1, direction, dt_tape, n_accepted, tape_done, cfg
        )
        final_carry = cfg.adjoint.while_loop(
            lambda c: _lane_is_active(c, cfg.max_steps) & (c.step_attempts < n_accepted),
            replay_body,
            init_carry,
            max_steps=cfg.max_steps,
            buffers=lambda c: c.ys,
        )
        return (
            final_carry,
            final_carry.done | (init_carry.done & tape_done),
            final_carry.has_nonfinite | tape_nonfinite,
            final_carry.step_too_small | tape_step_too_small,
        )

    record_in_buffers = cfg.adaptive and isinstance(cfg.adjoint, RecursiveCheckpointAdjoint)
    if record_in_buffers:
        init_carry = init_carry.replace(
            dt_buf=jnp.full((cfg.max_steps,), jnp.nan, dtype=dtype),
            accept_buf=jnp.zeros((cfg.max_steps,), dtype=jnp.int8),
        )
    step_body = _make_tsit5_step_body(rhs_fn, ts_f, t1, direction, cfg)
    final_carry = cfg.adjoint.while_loop(
        lambda c: _lane_is_active(c, cfg.max_steps),
        step_body,
        init_carry,
        max_steps=cfg.max_steps,
        buffers=(
            (lambda c: (c.ys, c.dt_buf, c.accept_buf)) if record_in_buffers else (lambda c: c.ys)
        ),
    )
    return final_carry, final_carry.done, final_carry.has_nonfinite, final_carry.step_too_small


def _is_monotone_ts(ts: Array) -> Array:
    """Return boolean scalar array indicating whether 1-D ``ts`` is monotone."""
    if ts.shape[0] < 2:
        return jnp.asarray(True)
    diffs = jnp.diff(jax.lax.stop_gradient(ts))
    return jnp.all(diffs >= 0) | jnp.all(diffs <= 0)


def _validate_tsit5_inputs(y0: Array, ts: Array) -> None:
    """Validate 1-D initial state and concrete monotone 1-D save-time grid."""
    if y0.ndim != 1 or y0.shape[0] < 1:
        raise ValueError(
            "y0 must be a non-empty 1-D state vector (use jax.vmap for batches); "
            f"got shape {y0.shape}."
        )
    if ts.ndim != 1 or ts.shape[0] < 1:
        raise ValueError(f"ts must be a non-empty 1-D array; got shape {ts.shape}.")
    try:
        is_monotone = bool(_is_monotone_ts(ts))
    except jax.errors.TracerBoolConversionError:
        is_monotone = True
    if not is_monotone:
        raise ValueError("ts must be monotonically non-decreasing or non-increasing.")


def tsit5_solve(
    vector_field: Callable[[Array, Array, Any], Array],
    y0: Array,
    ts: Array,
    *,
    config: UDEConfig | None = None,
    args: Any = None,
) -> Solution:
    """Integrate ``dy/dt = vector_field(t, y, args)`` with pure-JAX FSAL Tsit5.

    Args:
        vector_field: Callable ``(t, y, args) -> dy/dt``.
        y0: Initial state vector of shape ``(state_dim,)``.
        ts: Monotone 1-D save times ``(n_times,)`` spanning ``[ts[0], ts[-1]]``.
        config: Optional :class:`UDEConfig` (uses defaults when ``None``).
        args: Optional pytree forwarded as the third argument to ``vector_field``.

    Returns:
        :class:`~opifex.core.solver.solution.Solution` with ``fields={"y": ..., "t": ...}``,
        ``status`` (``SUCCESS``, ``INITIAL_FAILURE``, ``STEP_TOO_SMALL``, ``MAX_ITERS``,
        or ``NONFINITE``), and ``stats={"num_steps": ...}``.
    """
    cfg = config or UDEConfig()
    _validate_ude_config(cfg)
    _validate_tsit5_inputs(y0, ts)

    dtype = infer_inexact_dtype(y0, ts, args)
    y0_f = jnp.asarray(y0, dtype=dtype)
    ts_f = jnp.asarray(ts, dtype=dtype)
    t0 = ts_f[0]
    t1 = ts_f[-1]
    total_span = t1 - t0
    direction = jnp.where(
        jax.lax.stop_gradient(total_span) >= 0.0,
        jnp.asarray(1.0, dtype=dtype),
        jnp.asarray(-1.0, dtype=dtype),
    )
    ts_valid = _is_monotone_ts(ts_f)

    span_abs = jax.lax.stop_gradient(jnp.abs(total_span))
    trivial_span = span_abs == 0.0
    tiny = jnp.asarray(float(jnp.finfo(dtype).tiny), dtype=dtype)
    raw_dt0 = jnp.asarray(cfg.dt0, dtype=dtype)
    if cfg.adaptive and cfg.dtmin is not None:
        raw_dt0 = jnp.maximum(raw_dt0, jnp.asarray(cfg.dtmin, dtype=dtype))
    raw_dt0 = jnp.maximum(raw_dt0, _spacing_min_step(t0, direction))
    dt0_abs = jnp.minimum(raw_dt0, jnp.maximum(span_abs, tiny))
    dt_init = direction * dt0_abs

    def rhs_fn(t_val: Array, y_val: Array) -> Array:
        """Evaluate the vector field in the promoted working floating dtype."""
        return jnp.asarray(vector_field(t_val, y_val, args), dtype=dtype)

    f0 = rhs_fn(t0, y0_f)
    init_save_idx = jnp.sum(
        (jax.lax.stop_gradient(ts_f) == jax.lax.stop_gradient(t0)).astype(jnp.int32)
    )
    init_ys = jnp.where(
        trivial_span,
        y0_f[None, :] + (ts_f - t0)[:, None] * f0[None, :],
        jnp.repeat(y0_f[None, :], ts_f.shape[0], axis=0),
    )
    # A loop buffer location is written at most once, before the loop included, or reverse mode
    # also sends the overwritten value a cotangent (substrax.control_flow.while_loop's buffer
    # contract). The save loop writes every slot from init_save_idx on, so those slots start as
    # constants for differentiation, as diffrax allocates its output buffer
    # (diffrax/_integrate.py:1296-1300, v0.7.2); the saves at t0, and every slot of an empty span,
    # are never written by the loop and keep y0's derivative.
    written_by_loop = (jnp.arange(ts_f.shape[0]) >= init_save_idx) & ~trivial_span
    init_ys = jnp.where(written_by_loop[:, None], jax.lax.stop_gradient(init_ys), init_ys)
    init_carry = _Tsit5Carry(
        t=t0,
        y=y0_f,
        f=f0,
        dt=dt_init,
        at_dtmin=jnp.asarray(False),
        step_attempts=jnp.asarray(0, dtype=jnp.int32),
        accepted_steps=jnp.asarray(0, dtype=jnp.int32),
        save_idx=init_save_idx,
        done=trivial_span | (~ts_valid),
        has_nonfinite=~jnp.all(jnp.isfinite(y0_f)) | ~jnp.all(jnp.isfinite(f0)),
        step_too_small=jnp.asarray(False),
        ys=init_ys,
    )
    final_carry, final_done, final_has_nonfinite, final_step_too_small = _run_tsit5_integration(
        rhs_fn, init_carry, ts_f, direction, cfg
    )
    raw_ys = final_carry.ys
    has_bad_output = final_has_nonfinite | ~jnp.all(jnp.isfinite(raw_ys))
    valid_ts_status = jnp.where(
        has_bad_output,
        jnp.asarray(int(Status.NONFINITE), dtype=jnp.int32),
        jnp.where(
            final_done,
            jnp.asarray(int(Status.SUCCESS), dtype=jnp.int32),
            jnp.where(
                final_step_too_small,
                jnp.asarray(int(Status.STEP_TOO_SMALL), dtype=jnp.int32),
                jnp.asarray(int(Status.MAX_ITERS), dtype=jnp.int32),
            ),
        ),
    )
    status = jnp.where(
        ts_valid,
        valid_ts_status,
        jnp.asarray(int(Status.INITIAL_FAILURE), dtype=jnp.int32),
    )
    ys = jnp.where(ts_valid, raw_ys, jnp.full_like(raw_ys, jnp.nan))
    return Solution(
        fields={"y": ys, "t": ts_f},
        metrics={},
        status=status,
        stats={"num_steps": final_carry.accepted_steps},
    )


def _validate_ode_module_mode(module: nnx.Module) -> None:
    """Reject active stochastic Dropout or batch-statistics BatchNorm in ODE vector fields."""
    for _path, sub in nnx.iter_graph(module):
        if not isinstance(sub, nnx.Module):
            continue
        det = getattr(sub, "deterministic", None)
        if det is False and not (isinstance(sub, nnx.Dropout) and sub.rate == 0.0):
            raise ValueError(
                "Adaptive ODE integration requires a deterministic vector field; found "
                f"{type(sub).__name__} with deterministic=False (call .eval() first)."
            )
        if getattr(sub, "use_running_average", None) is False:
            raise ValueError(
                "Adaptive ODE integration evaluates single state vectors (batch=1) and "
                f"cannot compute batch statistics; found {type(sub).__name__} with "
                "use_running_average=False (call .eval() first)."
            )


class NeuralODE(nnx.Module):
    """Neural ODE wrapping an ``nnx.Module`` vector field integrated via pure-JAX Tsit5."""

    def __init__(
        self,
        net: nnx.Module,
        state_dim: int,
        *,
        config: UDEConfig | None = None,
        rngs: nnx.Rngs,  # noqa: ARG002 - nnx.Module constructor contract
    ) -> None:
        """Initialize NeuralODE.

        Args:
            net: Neural network mapping ``(batch, state_dim) -> (batch, state_dim)``.
            state_dim: Dimensionality of the state vector.
            config: Solver configuration.
            rngs: Random number generators.
        """
        self.net = net
        self.state_dim = state_dim
        self.config = config or UDEConfig()

    def vector_field(
        self,
        t: float | Array,  # noqa: ARG002 - autonomous vector-field signature (t, y, args)
        y: Array,
        args: object = None,  # noqa: ARG002 - ODE vector-field signature (t, y, args)
    ) -> Array:
        """Evaluate ``dy/dt = net(y)``.

        Args:
            t: Current time (unused for autonomous systems, kept for interface parity).
            y: Current state vector ``(state_dim,)``.
            args: Optional auxiliary arguments (unused).

        Returns:
            State derivative ``(state_dim,)``.
        """
        return self.net(y[None, :])[0]  # type: ignore[reportCallIssue]

    def solve(
        self,
        y0: Float[Array, "dim"],
        ts: Float[Array, "n_times"],
        config: UDEConfig | None = None,
    ) -> Solution:
        """Integrate the Neural ODE from ``y0`` over ``ts`` and return a :class:`Solution`.

        Args:
            y0: Initial state ``(state_dim,)``.
            ts: Monotone save time points ``(n_times,)``.
            config: Optional override configuration.

        Returns:
            :class:`Solution` carrying ``fields["y"]``, ``fields["t"]``, ``status``,
            and ``stats["num_steps"]``.
        """
        return _solve_nnx_ode(self, y0, ts, config)


class UDESolver(nnx.Module):
    """Universal Differential Equation solver combining known physics and a neural residual."""

    def __init__(
        self,
        known_dynamics_fn: Callable[[Any, Array], Array],
        neural_residual: nnx.Module,
        state_dim: int,
        *,
        config: UDEConfig | None = None,
        rngs: nnx.Rngs,  # noqa: ARG002 - nnx.Module constructor contract
    ) -> None:
        """Initialize UDE Solver.

        Args:
            known_dynamics_fn: Pure physics function ``(t, y) -> dy/dt``.
            neural_residual: ``nnx.Module`` mapping ``(batch, state_dim) -> (batch, state_dim)``.
            state_dim: Dimensionality of the state vector.
            config: Solver configuration.
            rngs: Random number generators.
        """
        self.known_dynamics_fn = known_dynamics_fn
        self.neural_residual = neural_residual
        self.state_dim = state_dim
        self.config = config or UDEConfig()

    def vector_field(
        self,
        t: float | Array,
        y: Array,
        args: object = None,  # noqa: ARG002 - ODE vector-field signature (t, y, args)
    ) -> Array:
        """Evaluate ``du/dt = known(t, y) + neural(y)``.

        Args:
            t: Current time.
            y: Current state ``(state_dim,)``.
            args: Optional auxiliary arguments (unused).

        Returns:
            Combined dynamics ``(state_dim,)``.
        """
        known = self.known_dynamics_fn(t, y)
        neural = self.neural_residual(y[None, :])[0]  # type: ignore[reportCallIssue]
        return known + neural

    def solve(
        self,
        y0: Float[Array, "dim"],
        ts: Float[Array, "n_times"],
        config: UDEConfig | None = None,
    ) -> Solution:
        """Integrate the UDE from ``y0`` over ``ts`` and return a :class:`Solution`.

        Args:
            y0: Initial state ``(state_dim,)``.
            ts: Monotone save time points ``(n_times,)``.
            config: Optional override configuration.

        Returns:
            :class:`Solution` carrying ``fields["y"]``, ``fields["t"]``, ``status``,
            and ``stats["num_steps"]``.
        """
        return _solve_nnx_ode(self, y0, ts, config)

    def trajectory_loss(
        self,
        y0: Float[Array, "dim"],
        t_obs: Float[Array, "n_obs"],
        y_obs: Float[Array, "n_obs dim"],
    ) -> Float[Array, ""]:
        """Compute MSE trajectory loss, returning ``NaN`` if integration fails.

        Args:
            y0: Initial state ``(state_dim,)``.
            t_obs: Observation times ``(n_obs,)``.
            y_obs: Observed states ``(n_obs, state_dim)``.

        Returns:
            Scalar MSE loss when ``is_successful(sol.status)``, else ``NaN``.
        """
        sol = self.solve(y0, t_obs)
        y_pred = sol.fields["y"]
        mse = jnp.mean((y_pred - jnp.asarray(y_obs, dtype=y_pred.dtype)) ** 2)
        return jnp.where(
            is_successful(sol.status),
            mse,
            jnp.asarray(jnp.nan, dtype=y_pred.dtype),
        )


def _solve_nnx_ode(
    module: NeuralODE | UDESolver,
    y0: Array,
    ts: Array,
    config: UDEConfig | None,
) -> Solution:
    """Validate NNX mode, split trainable parameters, and integrate ``module.vector_field``."""
    cfg = config or module.config
    _validate_ode_module_mode(module)
    graphdef, params, rest_state = nnx.split(module, nnx.Param, ...)

    def rhs(t_val: Array, y_val: Array, mod_params: nnx.State) -> Array:
        """Reconstruct ``module`` with traced parameters and dispatch ``vector_field``."""
        merged = nnx.merge(graphdef, mod_params, rest_state)
        return merged.vector_field(t_val, y_val)

    return tsit5_solve(rhs, y0, ts, config=cfg, args=params)


class _ResidualMLP(nnx.Module):
    """Multi-layer perceptron for the neural residual term in :func:`create_ude`."""

    def __init__(
        self,
        layers: list[nnx.Linear],
        activation: Callable[[Array], Array],
    ) -> None:
        """Store residual linear layers inside an ``nnx.List`` container."""
        self.layers = nnx.List(layers)
        self.activation = activation

    def __call__(self, x: Array) -> Array:
        """Evaluate the residual MLP on batched states ``(batch, state_dim)``."""
        h = x
        for layer in list(self.layers)[:-1]:
            h = self.activation(layer(h))
        return list(self.layers)[-1](h)


def create_ude(
    known_dynamics_fn: Callable[[Any, Array], Array],
    state_dim: int,
    hidden_dims: list[int],
    *,
    config: UDEConfig | None = None,
    activation: Callable[[Array], Array] = jnp.tanh,
    rngs: nnx.Rngs,
) -> UDESolver:
    """Create a UDE solver with an MLP residual network.

    Args:
        known_dynamics_fn: Known physics function ``(t, y) -> dy/dt``.
        state_dim: State vector dimensionality.
        hidden_dims: List of hidden layer sizes for the neural residual.
        config: Solver configuration.
        activation: Activation function for hidden layers.
        rngs: Random number generators.

    Returns:
        Configured :class:`UDESolver` instance.
    """
    layers: list[nnx.Linear] = []
    in_features = state_dim
    for h in hidden_dims:
        layers.append(nnx.Linear(in_features, h, rngs=rngs))
        in_features = h
    layers.append(nnx.Linear(in_features, state_dim, rngs=rngs))
    net = _ResidualMLP(layers, activation)
    return UDESolver(
        known_dynamics_fn=known_dynamics_fn,
        neural_residual=net,
        state_dim=state_dim,
        config=config,
        rngs=rngs,
    )


__all__ = [
    "NeuralODE",
    "UDEConfig",
    "UDESolver",
    "create_ude",
    "tsit5_solve",
]
