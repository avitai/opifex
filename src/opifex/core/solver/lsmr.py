"""Matrix-free least-squares and linear solves by the LSMR recurrence.

Solves the damped least-squares problem

    min_x || A x - b ||^2  +  damping^2 || x ||^2

where ``A`` is reached only through ``matvec`` and ``matvec_transpose``, by the LSMR
recurrence of Fong and Saunders: a Golub-Kahan bidiagonalisation whose growing system is kept
factorised by two Givens rotations per step, so each iterate minimises the residual over the
Krylov subspace built so far and no normal-equation matrix is ever formed. Forming one, as a
projected solve does, squares the condition number and costs half the digits.

Both the bounded-budget differentiable solver :func:`lsmr` (:func:`jax.lax.fori_loop`, which
freezes its iterate once working-precision stopping criteria S1 or S2 hold) and the
stopping-criterion driver :func:`solve_unit_lsmr_stopping` (:func:`jax.lax.while_loop` inside
:func:`jax.lax.custom_linear_solve`) advance the same single-step recurrence and residual monitor.

References:
----------
* Fong, D. C.-L., & Saunders, M. (2011). *LSMR: An iterative algorithm for sparse
  least-squares problems*, SIAM J. Sci. Comput. 33(5), 2950-2971 (§2, §3.5-3.6, §7.3).
* Paige, C. C., & Saunders, M. A. (1982). *LSQR: An algorithm for sparse linear equations
  and sparse least squares*, ACM Trans. Math. Softw. 8(1), 43-71 (§6).
* Meurant, G., & Strakoš, Z. (2006). *The Lanczos and conjugate gradient algorithms in
  finite precision arithmetic*, Acta Numerica 15, 471-542.
* Choi, S.-C. T. (2006). *Iterative Methods for Singular Linear Equations and
  Least-Squares Problems*, PhD thesis, Stanford University.
* Roy, F., Hauberg, S., & Krämer, N. (2025). *Matrix-free least squares
  solvers: values, gradients, and what to do with them*, arXiv:2510.19634.
"""

from __future__ import annotations

from collections.abc import Callable  # noqa: TC003 — imported at runtime by design
from typing import NamedTuple

import jax
import jax.numpy as jnp


class _Rotation(NamedTuple):
    """A Givens rotation, and the length it leaves on the diagonal."""

    cosine: jax.Array
    sine: jax.Array
    radius: jax.Array


def _rotate(first: jax.Array, second: jax.Array) -> _Rotation:
    """The rotation annihilating ``second`` against ``first``; the zero vector stays put."""
    is_zero = (first == 0.0) & (second == 0.0)
    safe_first = jnp.where(is_zero, jnp.ones_like(first), first)
    safe_second = jnp.where(is_zero, jnp.zeros_like(second), second)
    raw_radius = jnp.hypot(safe_first, safe_second)
    radius = jnp.where(is_zero, jnp.zeros_like(raw_radius), raw_radius)
    safe = jnp.where(is_zero, jnp.ones_like(raw_radius), raw_radius)
    return _Rotation(
        cosine=jnp.where(is_zero, jnp.ones_like(first), first / safe),
        sine=jnp.where(is_zero, jnp.zeros_like(second), second / safe),
        radius=radius,
    )


def _normalise(vector: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The vector's real Euclidean norm and unit direction; an exhausted direction stays zero.

    Scales ``vector`` by ``stop_gradient(max(|vector|))`` before ``jnp.linalg.norm`` so
    ``||scaled||_2 >= 1`` everywhere: subnormal/near-exhausted vectors cannot square-underflow
    to ``0`` (which would divide by zero and produce ``NaN`` tangents/cotangents), large
    vectors cannot overflow in ``float32``, and exact zero vectors substitute a unit dummy
    inside the untaken branch so reverse- and forward-mode AD carry no ``0 / 0``.
    """
    real_dtype = jnp.finfo(vector.dtype).dtype
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(vector)).astype(real_dtype))
    exhausted = scale == 0.0
    safe_scale = jnp.where(exhausted, jnp.ones((), dtype=real_dtype), scale)
    scaled = jnp.where(exhausted, jnp.ones_like(vector), vector / safe_scale.astype(vector.dtype))
    scaled_norm = jnp.linalg.norm(scaled).astype(real_dtype)
    norm = jnp.where(exhausted, jnp.zeros((), dtype=real_dtype), scale * scaled_norm)
    direction = jnp.where(
        exhausted,
        jnp.zeros_like(vector),
        scaled / scaled_norm.astype(vector.dtype),
    )
    return norm, direction


def _divide(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
    """``numerator / denominator``, reading zero where the denominator has run out.

    The rotations leave zero on the diagonal once the Krylov space is exhausted, which a
    zero right-hand side reaches immediately and an exactly solvable one after ``rank``
    steps. The iterate has converged there, so the step is zero rather than ``0 / 0``. The
    denominator is substituted inside the division as well as outside it, so the branch not
    taken holds no division by zero for reverse-mode to differentiate.
    """
    exhausted = denominator == 0.0
    safe = jnp.where(exhausted, jnp.ones_like(denominator), denominator)
    return jnp.where(exhausted, jnp.zeros_like(numerator), numerator / safe)


class _CoreState(NamedTuple):
    """One LSMR iterate, in the notation of Fong and Saunders (2011, section 2)."""

    left: jax.Array
    right: jax.Array
    alpha: jax.Array
    alpha_bar: jax.Array
    zeta_bar: jax.Array
    rho: jax.Array
    rho_bar: jax.Array
    cosine_bar: jax.Array
    sine_bar: jax.Array
    direction: jax.Array
    direction_bar: jax.Array
    solution: jax.Array


class _ReorthState(NamedTuple):
    """Fixed-shape ring buffer of right Golub-Kahan vectors ``V`` (Fong & Saunders 2011, §7.3)."""

    buffer: jax.Array
    stored: jax.Array
    pointer: jax.Array


class _StepTransition(NamedTuple):
    """Updated core iterate plus real bidiagonal scalars needed by stopping rules."""

    state: _CoreState
    reorth: _ReorthState
    damped: _Rotation
    beta_next: jax.Array
    alpha_next: jax.Array
    rotation: _Rotation
    theta_bar: jax.Array
    rho_temp: jax.Array
    zeta: jax.Array


class _ResidualMonitor(NamedTuple):
    """Fong & Saunders (2011, §3.1-3.4) scalars estimating ``||r_k||`` and ``||A||_k``."""

    betadd: jax.Array
    betad: jax.Array
    rhodold: jax.Array
    tautildeold: jax.Array
    thetatilde: jax.Array
    zeta: jax.Array
    d_sq: jax.Array
    norm_a2: jax.Array
    norm_a: jax.Array
    normr: jax.Array


def _is_valid_reorthogonalize(reorthogonalize: int) -> bool:
    """Return ``True`` when ``reorthogonalize`` is a non-boolean non-negative integer."""
    return not isinstance(reorthogonalize, bool) and reorthogonalize >= 0


def validate_reorthogonalize(reorthogonalize: int) -> None:
    """Reject boolean or negative ``reorthogonalize`` window sizes."""
    if not _is_valid_reorthogonalize(reorthogonalize):
        raise ValueError(
            f"reorthogonalize must be a non-negative integer; got {reorthogonalize!r}."
        )


def _init_reorth_state(
    dim_rows: int,
    dim_cols: int,
    dtype: jnp.dtype,
    reorthogonalize: int,
) -> _ReorthState:
    """Allocate a static ``(eff_reorth, dim_cols)`` ring buffer (0 bytes when ``0``)."""
    eff_reorth = min(reorthogonalize, dim_rows, dim_cols)
    return _ReorthState(
        buffer=jnp.zeros((eff_reorth, dim_cols), dtype=dtype),
        stored=jnp.int32(0),
        pointer=jnp.int32(0),
    )


def _reorthogonalize_right_cgs2(
    v_raw: jax.Array,
    current_right: jax.Array,
    push_gate: jax.Array,
    reorth: _ReorthState,
) -> tuple[jax.Array, _ReorthState]:
    """Store ``current_right`` in-place and apply two-pass Gram-Schmidt against ``V``."""
    window, dim_cols = reorth.buffer.shape
    if window == 0:
        return v_raw, reorth

    push = push_gate & jnp.any(current_right != 0)
    row_to_write = jnp.where(push, current_right, reorth.buffer[reorth.pointer])
    buf_next = reorth.buffer.at[reorth.pointer].set(row_to_write)
    stored_next = jnp.where(
        push,
        jnp.minimum(reorth.stored + jnp.int32(1), jnp.int32(window)),
        reorth.stored,
    )
    ptr_next = jnp.where(
        push,
        (reorth.pointer + jnp.int32(1)) % jnp.int32(window),
        reorth.pointer,
    )
    active_1d = jnp.arange(window) < stored_next
    zero_proj = jnp.zeros((window,), dtype=v_raw.dtype)
    buf_conj = jnp.conj(buf_next)
    proj1 = jnp.where(active_1d, buf_conj @ v_raw, zero_proj)
    v_mid = v_raw - proj1 @ buf_next
    proj2 = jnp.where(active_1d, buf_conj @ v_mid, zero_proj)
    v_orth = v_mid - proj2 @ buf_next
    if window >= dim_cols:
        v_orth = jnp.where(stored_next >= jnp.int32(dim_cols), jnp.zeros_like(v_orth), v_orth)
    return v_orth, _ReorthState(buffer=buf_next, stored=stored_next, pointer=ptr_next)


def _init_core_state(
    matvec_transpose: Callable[[jax.Array], jax.Array],
    rhs: jax.Array,
    dim_cols: int | None = None,
) -> tuple[_CoreState, jax.Array, int]:
    """Initialise Golub-Kahan bidiagonalisation and return ``(state0, beta0, ncols)``."""
    ncols = jax.eval_shape(matvec_transpose, rhs).shape[0] if dim_cols is None else dim_cols
    real_dtype = jnp.finfo(rhs.dtype).dtype
    beta, left = _normalise(rhs)
    v_raw = jnp.where(
        beta == 0.0,
        jnp.zeros((ncols,), dtype=rhs.dtype),
        matvec_transpose(left),
    )
    alpha, right = _normalise(v_raw)
    zero = jnp.zeros((), dtype=real_dtype)
    one = jnp.ones((), dtype=real_dtype)
    state = _CoreState(
        left=left,
        right=right,
        alpha=alpha,
        alpha_bar=alpha,
        zeta_bar=alpha * beta,
        rho=one,
        rho_bar=one,
        cosine_bar=one,
        sine_bar=zero,
        direction=right,
        direction_bar=jnp.zeros((ncols,), dtype=rhs.dtype),
        solution=jnp.zeros((ncols,), dtype=rhs.dtype),
    )
    return state, beta, ncols


def _advance_core_step(
    current: _CoreState,
    reorth: _ReorthState,
    matvec: Callable[[jax.Array], jax.Array],
    matvec_transpose: Callable[[jax.Array], jax.Array],
    damping_value: jax.Array,
    active: jax.Array | None = None,
) -> _StepTransition:
    """Advance one Golub-Kahan bidiagonalisation and double-QR step."""
    vec_dtype = current.solution.dtype
    u_cand = matvec(current.right) - current.alpha.astype(vec_dtype) * current.left
    beta_next, left_raw = _normalise(u_cand)
    has_b = beta_next > 0.0
    push_gate = has_b if active is None else (active & has_b)
    left = jnp.where(has_b, left_raw, u_cand)
    v_raw = matvec_transpose(left) - beta_next.astype(vec_dtype) * current.right
    v_orth, reorth_next = _reorthogonalize_right_cgs2(v_raw, current.right, push_gate, reorth)
    v_cand = jnp.where(has_b, v_orth, current.right)
    alpha_raw, right_raw = _normalise(v_cand)
    alpha_next = jnp.where(has_b, alpha_raw, current.alpha)
    right = jnp.where(has_b & (alpha_raw > 0.0), right_raw, v_cand)

    # Damping enters as an extra row, annihilated before the bidiagonal one.
    damped = _rotate(current.alpha_bar, damping_value)
    rotation = _rotate(damped.radius, beta_next)
    theta_next = rotation.sine * alpha_next
    alpha_bar = rotation.cosine * alpha_next

    theta_bar = current.sine_bar * rotation.radius
    rho_temp = current.cosine_bar * rotation.radius
    rotation_bar = _rotate(rho_temp, theta_next)
    zeta = rotation_bar.cosine * current.zeta_bar
    zeta_bar = -rotation_bar.sine * current.zeta_bar

    scale = _divide(theta_bar * rotation.radius, current.rho * current.rho_bar)
    direction_bar = current.direction - scale.astype(vec_dtype) * current.direction_bar
    step_length = _divide(zeta, rotation.radius * rotation_bar.radius)
    solution = current.solution + step_length.astype(vec_dtype) * direction_bar
    dir_scale = _divide(theta_next, rotation.radius)
    direction = right - dir_scale.astype(vec_dtype) * current.direction

    next_state = _CoreState(
        left=left,
        right=right,
        alpha=alpha_next,
        alpha_bar=alpha_bar,
        zeta_bar=zeta_bar,
        rho=rotation.radius,
        rho_bar=rotation_bar.radius,
        cosine_bar=rotation_bar.cosine,
        sine_bar=rotation_bar.sine,
        direction=direction,
        direction_bar=direction_bar,
        solution=solution,
    )
    return _StepTransition(
        state=next_state,
        reorth=reorth_next,
        damped=damped,
        beta_next=beta_next,
        alpha_next=alpha_next,
        rotation=rotation,
        theta_bar=theta_bar,
        rho_temp=rho_temp,
        zeta=zeta,
    )


def _init_residual_monitor(beta0: jax.Array, alpha0: jax.Array) -> _ResidualMonitor:
    """Initialise the Fong & Saunders (2011, §3.1-3.4) residual and ``||A||_k`` monitor."""
    real_dtype = beta0.dtype
    zero = jnp.zeros((), dtype=real_dtype)
    one = jnp.ones((), dtype=real_dtype)
    return _ResidualMonitor(
        betadd=beta0,
        betad=zero,
        rhodold=one,
        tautildeold=zero,
        thetatilde=zero,
        zeta=zero,
        d_sq=zero,
        norm_a2=alpha0 * alpha0,
        norm_a=alpha0,
        normr=beta0,
    )


def _advance_residual_monitor(
    mon: _ResidualMonitor,
    trans: _StepTransition,
) -> _ResidualMonitor:
    """Update ``||r_k||`` and ``||A||_k`` estimates for damped or undamped LSMR."""
    beta_acute = trans.damped.cosine * mon.betadd
    beta_check = -trans.damped.sine * mon.betadd
    betahat = trans.rotation.cosine * beta_acute
    betadd = -trans.rotation.sine * beta_acute
    rot_tilde = _rotate(mon.rhodold, trans.theta_bar)
    thetatilde = rot_tilde.sine * trans.state.rho_bar
    rhodold = rot_tilde.cosine * trans.state.rho_bar
    betad = -rot_tilde.sine * mon.betad + rot_tilde.cosine * betahat
    tautilde = _divide(mon.zeta - mon.thetatilde * mon.tautildeold, rot_tilde.radius)
    taud = _divide(trans.zeta - thetatilde * tautilde, rhodold)
    d_sq = mon.d_sq + beta_check * beta_check
    normr = jnp.sqrt(d_sq + (betad - taud) ** 2 + betadd * betadd)
    norm_a2_mid = mon.norm_a2 + trans.beta_next * trans.beta_next
    norm_a = jnp.sqrt(norm_a2_mid)
    norm_a2_next = norm_a2_mid + trans.alpha_next * trans.alpha_next
    return _ResidualMonitor(
        betadd=betadd,
        betad=betad,
        rhodold=rhodold,
        tautildeold=tautilde,
        thetatilde=thetatilde,
        zeta=trans.zeta,
        d_sq=d_sq,
        norm_a2=norm_a2_next,
        norm_a=norm_a,
        normr=normr,
    )


def _stopping_tests(
    mon: _ResidualMonitor,
    solution: jax.Array,
    zeta_bar: jax.Array,
    beta0: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute Fong & Saunders (2011, §3.5) / SciPy ``(test1, test2, t1, scaled_x)``."""
    real_dtype = beta0.dtype
    one = jnp.ones((), dtype=real_dtype)
    sol_norm = jnp.linalg.norm(solution).astype(real_dtype)
    scaled_x = _divide(mon.norm_a * sol_norm, beta0)
    test1 = _divide(mon.normr, beta0)
    test2 = _divide(jnp.abs(zeta_bar), mon.norm_a * mon.normr)
    t1 = _divide(test1, one + scaled_x)
    return test1, test2, t1, scaled_x


def _is_machine_precision_converged(t1: jax.Array, test2: jax.Array) -> jax.Array:
    """Return ``True`` when working-precision S1 (``istop=4``) or S2 (``istop=5``) holds."""
    one = jnp.ones_like(t1)
    return ((one + t1) <= one) | ((one + test2) <= one)


def lsmr(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    matvec_transpose: Callable[[jax.Array], jax.Array],
    rhs: jax.Array,
    dim_cols: int,
    num_matvecs: int,
    damping: float = 0.0,
    reorthogonalize: int = 0,
) -> jax.Array:
    """Solve ``min ||A x - rhs||^2 + damping^2 ||x||^2`` by the LSMR recurrence.

    Supports square, overdetermined, and underdetermined (minimum-norm) linear and damped
    least-squares problems through ``matvec`` and ``matvec_transpose`` alone. Freezes the
    solution iterate once Fong & Saunders' (2011, §3.5-3.6) working-precision stopping
    criteria S1 (``1 + t_1 <= 1``, ``istop = 4``) or S2 (``1 + test_2 <= 1``, ``istop = 5``)
    hold, so ``num_matvecs`` acts as a static iteration budget and steps past ``rank(A)`` do
    not drift out of ``range(A^H)`` into ``ker(A)``.

    Args:
        matvec: Callable computing ``A @ v`` for ``v`` of length ``dim_cols``.
        matvec_transpose: Callable computing ``A^H @ u`` for ``u`` of
            length ``len(rhs)``.
        rhs: Right-hand-side vector ``b``.
        dim_cols: Number of columns of ``A`` (static); ``x`` has this length.
        num_matvecs: Static iteration budget (:func:`jax.lax.fori_loop`). Each active
            iterate minimises the residual over the Krylov subspace built so far and freezes
            once working-precision S1 or S2 convergence is reached. Without reorthogonalization
            (``reorthogonalize=0``), rounding costs the short-recurrence Golub-Kahan
            bidiagonalisation its orthogonality and delays or prevents float32 convergence
            on ill-conditioned systems (Fong & Saunders 2011, §7.3); pass
            ``reorthogonalize=min(len(rhs), dim_cols)`` to keep ``V`` orthonormal.
        damping: Tikhonov damping coefficient, ``0`` for plain least squares.
        reorthogonalize: Static sliding-window size for two-pass classical Gram-Schmidt
            reorthogonalization of right Golub-Kahan vectors ``V`` (Fong & Saunders 2011,
            §7.3). ``0`` (default) uses the three-term short recurrence with zero extra
            memory; ``reorthogonalize >= min(len(rhs), dim_cols)`` performs full
            reorthogonalization of ``V`` at ``O(min(m, n) * n)`` memory.

    Returns:
        Minimum-norm least-squares solution ``x`` of shape ``(dim_cols,)``.

    Raises:
        ValueError: When ``reorthogonalize`` is negative or a ``bool``.
    """
    if not _is_valid_reorthogonalize(reorthogonalize):
        raise ValueError(
            f"reorthogonalize must be a non-negative integer; got {reorthogonalize!r}."
        )
    real_dtype = jnp.finfo(rhs.dtype).dtype
    damping_value = jnp.asarray(damping, dtype=real_dtype)
    start, beta0, ncols = _init_core_state(matvec_transpose, rhs, dim_cols)
    reorth0 = _init_reorth_state(rhs.shape[0], ncols, rhs.dtype, reorthogonalize)
    beta0_sg = jax.lax.stop_gradient(beta0)
    alpha0_sg = jax.lax.stop_gradient(start.alpha)
    mon0 = _init_residual_monitor(beta0_sg, alpha0_sg)
    halted0 = (beta0_sg == 0.0) | (alpha0_sg == 0.0)

    def step(
        _index: jax.Array,
        carry: tuple[_CoreState, _ReorthState, _ResidualMonitor, jax.Array],
    ) -> tuple[_CoreState, _ReorthState, _ResidualMonitor, jax.Array]:
        """Advance one Golub-Kahan and QR step until machine-precision S1 or S2 holds."""
        current, reorth_curr, mon_curr, halted = carry
        active = ~halted
        cur_in = jax.tree.map(
            lambda x: jnp.where(active, x, jax.lax.stop_gradient(x)),
            current,
        )
        trans = _advance_core_step(
            cur_in, reorth_curr, matvec, matvec_transpose, damping_value, active
        )
        trans_sg = jax.tree.map(jax.lax.stop_gradient, trans)
        mon_cand = _advance_residual_monitor(mon_curr, trans_sg)
        _, test2, t1, _ = _stopping_tests(
            mon_cand, trans_sg.state.solution, trans_sg.state.zeta_bar, beta0_sg
        )
        hit_mp = _is_machine_precision_converged(t1, test2)
        next_core = jax.tree.map(lambda old, new: jnp.where(active, new, old), current, trans.state)
        next_mon = jax.tree.map(lambda old, new: jnp.where(active, new, old), mon_curr, mon_cand)
        return next_core, trans.reorth, next_mon, halted | hit_mp

    final_core, _, _, _ = jax.lax.fori_loop(0, num_matvecs, step, (start, reorth0, mon0, halted0))
    return final_core.solution


class _StoppingState(NamedTuple):
    """Adaptive Fong & Saunders (2011, §3.5-3.6) residual and condition monitors."""

    core: _CoreState
    reorth: _ReorthState
    monitor: _ResidualMonitor
    itn: jax.Array
    maxrbar: jax.Array
    minrbar: jax.Array
    cond_a: jax.Array
    istop: jax.Array


def solve_unit_lsmr_stopping(
    matvec: Callable[[jax.Array], jax.Array],
    matvec_transpose: Callable[[jax.Array], jax.Array],
    unit_b: jax.Array,
    *,
    btol: float,
    atol: float = 0.0,
    max_steps: int,
    conlim: float,
    reorthogonalize: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run undamped LSMR with Fong & Saunders (2011, §3.5-3.6) / SciPy ``istop`` codes.

    Supports square and rectangular ``(m, n)`` operators (inferring ``n`` from
    ``matvec_transpose`` via :func:`jax.eval_shape`) and evaluates the Paige & Saunders
    (1982, §6) and Fong & Saunders (2011, §3.5-3.6) stopping criteria using the exact status
    codes ``1..7`` of ``scipy.sparse.linalg.lsmr``:

    * ``1``: compatible-system criterion S1
      (``||r_k|| <= btol * ||b|| + atol * ||A||_k * ||x_k||``) or exact ``b = 0``.
    * ``2``: least-squares / incompatible normal-equation criterion S2
      (``||A^H r_k|| <= atol * ||A||_k * ||r_k||``, using ``atol`` alone).
    * ``3``: bidiagonal condition ceiling S3 (``cond_k >= conlim``).
    * ``4``: S1 met at working precision
      (``1 + (||r_k|| / ||b||) / (1 + ||A||_k * ||x_k|| / ||b||) <= 1``).
    * ``5``: S2 met at working precision (``1 + ||A^H r_k|| / (||A||_k * ||r_k||) <= 1``).
    * ``6``: S3 met at working precision (``1 + 1 / cond_k <= 1``).
    * ``7``: iteration limit ``max_steps`` reached without meeting S1-S3.

    Args:
        matvec: Forward linear operator ``v -> A v`` mapping ``(n,) -> (m,)``.
        matvec_transpose: Hermitian-adjoint operator ``u -> A^H u`` mapping ``(m,) -> (n,)``.
        unit_b: 1-D right-hand side vector ``b`` of shape ``(m,)``.
        btol: Relative right-hand-side residual tolerance in criterion S1.
        atol: Relative operator perturbation tolerance in criteria S1 and S2.
        max_steps: Maximum Golub-Kahan bidiagonalization iterations.
        conlim: Upper bound on the bidiagonal condition estimate ``acond`` (criterion S3).
        reorthogonalize: Static sliding-window size for two-pass classical Gram-Schmidt
            reorthogonalization of right Golub-Kahan vectors ``V`` (Fong & Saunders 2011,
            §7.3). ``0`` (default) uses no reorthogonalization; ``>= min(m, n)`` performs
            full reorthogonalization of ``V``.

    Returns:
        Tuple ``(solution, istop, frobenius_norm_est, cond_est)`` where ``istop`` is a
        scalar ``int32`` status code in ``1..7``.

    Raises:
        ValueError: When ``reorthogonalize`` is negative or a ``bool``.
    """
    if not _is_valid_reorthogonalize(reorthogonalize):
        raise ValueError(
            f"reorthogonalize must be a non-negative integer; got {reorthogonalize!r}."
        )
    real_dtype = jnp.finfo(unit_b.dtype).dtype
    core0, beta0, dim_cols = _init_core_state(matvec_transpose, unit_b)
    reorth0 = _init_reorth_state(unit_b.shape[0], dim_cols, unit_b.dtype, reorthogonalize)
    alpha0 = core0.alpha
    one = jnp.ones((), dtype=real_dtype)
    zero = jnp.zeros((), dtype=real_dtype)
    ctol = (1.0 / conlim) if conlim > 0.0 else 0.0
    istop0 = jnp.where(
        beta0 == 0.0,
        jnp.int32(1),
        jnp.where(
            alpha0 == 0.0,
            jnp.int32(2),
            jnp.where(max_steps <= 0, jnp.int32(7), jnp.int32(0)),
        ),
    )
    init = _StoppingState(
        core=core0,
        reorth=reorth0,
        monitor=_init_residual_monitor(beta0, alpha0),
        itn=jnp.int32(0),
        maxrbar=zero,
        minrbar=jnp.asarray(jnp.finfo(real_dtype).max, dtype=real_dtype),
        cond_a=one,
        istop=istop0,
    )

    def body_fn(st: _StoppingState) -> _StoppingState:
        """Advance one undamped LSMR iteration and evaluate ``istop`` criteria 1..7."""
        itn = st.itn + jnp.int32(1)
        trans = _advance_core_step(st.core, st.reorth, matvec, matvec_transpose, zero)
        nxt = trans.state
        mon_next = _advance_residual_monitor(st.monitor, trans)

        maxrbar = jnp.maximum(st.maxrbar, st.core.rho_bar)
        minrbar = jnp.where(itn > 1, jnp.minimum(st.minrbar, st.core.rho_bar), st.minrbar)
        denom_c = jnp.minimum(minrbar, trans.rho_temp)
        cond_a = jnp.maximum(maxrbar, trans.rho_temp) / jnp.where(denom_c > 0.0, denom_c, one)

        test1, test2, t1, scaled_x = _stopping_tests(mon_next, nxt.solution, nxt.zeta_bar, beta0)
        test3 = _divide(one, cond_a)
        rtol_s1 = btol + atol * scaled_x

        istop = jnp.where(itn >= max_steps, jnp.int32(7), st.istop)
        istop = jnp.where((one + test3) <= one, jnp.int32(6), istop)
        istop = jnp.where((one + test2) <= one, jnp.int32(5), istop)
        istop = jnp.where((one + t1) <= one, jnp.int32(4), istop)
        istop = jnp.where(test3 <= ctol, jnp.int32(3), istop)
        istop = jnp.where(test2 <= atol, jnp.int32(2), istop)
        istop = jnp.where(test1 <= rtol_s1, jnp.int32(1), istop)

        return _StoppingState(
            core=nxt,
            reorth=trans.reorth,
            monitor=mon_next,
            itn=itn,
            maxrbar=maxrbar,
            minrbar=minrbar,
            cond_a=cond_a,
            istop=istop,
        )

    final = jax.lax.while_loop(lambda s: s.istop == 0, body_fn, init)
    return final.core.solution, final.istop, jnp.sqrt(final.monitor.norm_a2), final.cond_a


__all__ = ["lsmr", "solve_unit_lsmr_stopping", "validate_reorthogonalize"]
