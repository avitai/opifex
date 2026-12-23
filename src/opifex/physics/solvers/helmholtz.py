r"""Clean-room frequency-domain inhomogeneous Helmholtz solvers (CBS and CSLP-GMRES).

Solves the N-D scalar inhomogeneous Helmholtz equation

.. math::

    \mathcal{H}\psi \equiv \left(-\nabla^2 - k^2(\mathbf{r})\right)\psi(\mathbf{r}) = S(\mathbf{r}),
    \qquad \operatorname{Im} k^2(\mathbf{r}) \ge 0

using two complementary matrix-free, FFT-accelerated, transformation-compatible methods:

* :func:`helmholtz_cbs_solve` — Convergent Born Series (Osnabrugge, Leedumrongwatthanakun
  & Vellekoop 2016, *J. Comput. Phys.* 322, 113-124, Eqs. 1-16) using the 1-FFT/1-IFFT
  residual update with ``pow2_divisor`` source scaling, Higham S1 backward-error stopping,
  and :func:`jax.lax.custom_linear_solve` (``symmetric=True``) for exact :math:`O(1)`-memory
  reverse-mode differentiation.
* :func:`helmholtz_cslp_solve` — Complex Shifted-Laplacian Preconditioned GMRES
  (Erlangga, Oosterlee & Vuik 2004/2006) built directly on
  :func:`opifex.core.solver.implicit.gmres_tangent_solve` with right preconditioning
  :math:`M_\beta = (-\nabla^2 - (1 + i\beta) k_0^2)^{-1}`, inheriting two-pass ICGS,
  Givens-QR, ``Precision.HIGHEST``, defect-correction restarts, and exact unconjugated
  complex VJP.

References:
    * Osnabrugge, G., Leedumrongwatthanakun, S., & Vellekoop, I. M. (2016). "A convergent
      Born series for solving the inhomogeneous Helmholtz equation in arbitrarily large
      media." *J. Comput. Phys.* 322, 113-124.
    * Erlangga, Y. A., Vuik, C., & Oosterlee, C. W. (2004). "On a class of preconditioners
      for solving the Helmholtz equation." *Appl. Numer. Math.* 50(3-4), 409-425.
    * Erlangga, Y. A., Oosterlee, C. W., & Vuik, C. (2006). "A novel multigrid based
      preconditioner for heterogeneous Helmholtz problems." *SIAM J. Sci. Comput.* 27(4),
      1471-1492.
"""

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from substrax.math import pow2_divisor, promote_dtypes
from substrax.solver import nan_when_false

from opifex.core.solver.implicit import gmres_tangent_solve


def _fft_wavenumber_sq(
    shape: tuple[int, ...],
    spacing: Sequence[float],
    real_dtype: jnp.dtype,
) -> jax.Array:
    """Build full-FFT squared angular wavenumber ``|p|^2`` for an N-D grid."""
    if len(shape) != len(spacing):
        raise ValueError(
            f"Grid shape rank {len(shape)} does not match spacing length {len(spacing)}."
        )
    if any(dx <= 0.0 for dx in spacing):
        raise ValueError(f"All grid spacings must be strictly positive; got {tuple(spacing)}.")

    two_pi = jnp.asarray(2.0 * math.pi, dtype=real_dtype)
    axes_p = [
        two_pi * jnp.fft.fftfreq(n_pts, d=jnp.asarray(dx, dtype=real_dtype)).astype(real_dtype)
        for n_pts, dx in zip(shape, spacing, strict=True)
    ]
    grids = jnp.meshgrid(*axes_p, indexing="ij")
    return sum((g * g for g in grids), jnp.zeros_like(grids[0]))


def _complex_dtype_for(dtype: jnp.dtype) -> jnp.dtype:
    """Return complex dtype for ``dtype`` (``float32 -> complex64``, ``float64 -> complex128``)."""
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return dtype
    if dtype == jnp.float64:
        return jnp.dtype(jnp.complex128)
    return jnp.dtype(jnp.complex64)


def helmholtz_apply(
    field: jax.Array,
    k_sq: jax.Array,
    spacing: Sequence[float],
) -> jax.Array:
    r"""Apply spectral inhomogeneous Helmholtz operator :math:`(-\nabla^2 - k^2(\mathbf{r}))\psi`.

    Args:
        field: Complex (or real) N-D wavefield :math:`\psi` of shape ``(n_1, ..., n_d)``.
        k_sq: Spatially varying complex squared wavenumber :math:`k^2(\mathbf{r})`
            broadcastable to ``field.shape`` (passive media: :math:`\operatorname{Im} k^2 \ge 0`).
        spacing: Grid spacing ``(dx_1, ..., dx_d)``.

    Returns:
        Complex array :math:`(-\nabla^2 - k^2(\mathbf{r}))\psi` matching ``field.shape``.
    """
    c_dtype = _complex_dtype_for(field.dtype)
    r_dtype = jnp.finfo(c_dtype).dtype
    psi = field.astype(c_dtype)
    k2 = jnp.asarray(k_sq, dtype=c_dtype)
    p_sq = _fft_wavenumber_sq(psi.shape, spacing, r_dtype).astype(c_dtype)
    neg_lap = jnp.fft.ifftn(jnp.fft.fftn(psi) * p_sq)
    return neg_lap - k2 * psi


def _cbs_operators(
    k_sq: jax.Array,
    p_sq: jax.Array,
    *,
    epsilon_scale: float,
    r_dtype: jnp.dtype,
    c_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build centered CBS potential, preconditioner ``gamma``, Green ``g0_hat``, and ``eps``."""
    one_r = jnp.ones((), dtype=r_dtype)
    zero_r = jnp.zeros((), dtype=r_dtype)
    half_r = jnp.asarray(0.5, dtype=r_dtype)
    imag_i = jax.lax.complex(zero_r, one_r)

    k2_re, k2_im = jnp.real(k_sq), jnp.imag(k_sq)
    k0_sq = jax.lax.complex(
        half_r * (jnp.min(k2_re) + jnp.max(k2_re)),
        jnp.maximum(zero_r, jnp.min(k2_im)),
    )
    diff_k2 = k_sq - k0_sq
    max_dev = jnp.max(jnp.abs(diff_k2)).astype(r_dtype)
    eps_floor = jnp.maximum(
        jnp.asarray(1e-6, dtype=r_dtype) * jnp.maximum(jnp.max(jnp.abs(k_sq)), one_r),
        jnp.asarray(1e-6, dtype=r_dtype),
    )
    eps = jnp.maximum(jnp.asarray(epsilon_scale, dtype=r_dtype) * max_dev, eps_floor)
    eps_c = eps.astype(c_dtype)
    v_pot = diff_k2 - imag_i * eps_c
    gamma = one_r.astype(c_dtype) + (imag_i / eps_c) * diff_k2
    g0_hat = one_r.astype(c_dtype) / (p_sq.astype(c_dtype) - k0_sq - imag_i * eps_c)
    return v_pot, gamma, g0_hat, eps


def _cbs_primal_solve(
    source: jax.Array,
    k_sq: jax.Array,
    p_sq: jax.Array,
    *,
    max_iters: int,
    rtol: float | None,
    atol: float | None,
    epsilon_scale: float,
) -> jax.Array:
    """Solve ``(-lap - k^2) psi = source`` via Osnabrugge et al. (2016) Convergent Born Series."""
    c_dtype = source.dtype
    r_dtype = jnp.finfo(c_dtype).dtype
    u_round = float(jnp.finfo(r_dtype).eps)
    eff_rtol = max(16.0 * u_round, 1e-6) if rtol is None else rtol
    eff_atol = (4.0 * u_round if rtol is None else 0.0) if atol is None else atol
    one_r = jnp.ones((), dtype=r_dtype)
    zero_r = jnp.zeros((), dtype=r_dtype)

    # Radix-2 source rescaling prevents underflow/overflow across extreme source amplitudes.
    max_s = jnp.max(jnp.abs(source)).astype(r_dtype)
    nonzero_s = max_s > zero_r
    scale_s = pow2_divisor(jnp.where(nonzero_s, max_s, one_r)).astype(r_dtype)
    s_scaled = jnp.where(nonzero_s, source / scale_s.astype(c_dtype), jnp.zeros_like(source))
    s_norm = jnp.linalg.norm(s_scaled).astype(r_dtype)
    h_norm = (jnp.max(p_sq) + jnp.max(jnp.abs(k_sq))).astype(r_dtype)
    rtol_r = jnp.asarray(eff_rtol, dtype=r_dtype)
    atol_r = jnp.asarray(eff_atol, dtype=r_dtype)
    v_pot, gamma, g0_hat, eps = _cbs_operators(
        k_sq, p_sq, epsilon_scale=epsilon_scale, r_dtype=r_dtype, c_dtype=c_dtype
    )

    def _s1_tol(u_norm: jax.Array) -> jax.Array:
        """Higham (2002, §17.5) backward-error tolerance ``rtol * ||s|| + atol * ||H|| * ||u||``."""
        return rtol_r * jnp.maximum(s_norm, one_r) + atol_r * h_norm * u_norm

    def _cond(carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        """Continue while iteration budget remains and residual exceeds S1 tolerance."""
        _psi, res_norm, tol_curr, step = carry
        return (step < jnp.int32(max_iters)) & (res_norm > tol_curr) & jnp.isfinite(res_norm)

    def _body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Perform one CBS fixed-point iteration."""
        psi, _res_norm, _tol_curr, step = carry
        g0_rhs = jnp.fft.ifftn(g0_hat * jnp.fft.fftn(v_pot * psi + s_scaled))
        precond_diff = g0_rhs - psi
        next_psi = psi + gamma * precond_diff
        u_norm = jnp.linalg.norm(next_psi).astype(r_dtype)
        tol_next = _s1_tol(u_norm)
        # Exact spectral lower bound: ||H psi - s||_2 = ||G_0^{-1} precond_diff||_2
        # >= eps * ||precond_diff||_2. Skip the residual FFT until this necessary condition holds.
        lower_bound = eps * jnp.linalg.norm(precond_diff).astype(r_dtype)

        def _exact_res(u: jax.Array) -> jax.Array:
            """Evaluate exact Helmholtz residual norm."""
            neg_lap = jnp.fft.ifftn(jnp.fft.fftn(u) * p_sq.astype(c_dtype))
            return jnp.linalg.norm((neg_lap - k_sq * u) - s_scaled).astype(r_dtype)

        res_norm = jax.lax.cond(
            lower_bound <= tol_next,
            _exact_res,
            lambda _u: lower_bound,
            next_psi,
        )
        return next_psi, res_norm, tol_next, step + jnp.int32(1)

    init_carry = (
        jnp.zeros_like(s_scaled),
        jnp.where(nonzero_s, s_norm, zero_r),
        _s1_tol(zero_r),
        jnp.int32(0),
    )
    psi_fin, final_res, final_tol, _ = jax.lax.while_loop(_cond, _body, init_carry)
    converged = (~nonzero_s) | ((final_res <= final_tol) & jnp.isfinite(final_res))
    raw_out = jnp.where(nonzero_s, psi_fin * scale_s.astype(c_dtype), jnp.zeros_like(source))
    return nan_when_false(converged, raw_out)


def helmholtz_cbs_solve(
    source: jax.Array,
    k_sq: jax.Array,
    spacing: Sequence[float],
    *,
    max_iters: int = 500,
    rtol: float | None = None,
    atol: float | None = None,
    epsilon_scale: float = 1.05,
) -> jax.Array:
    r"""Solve the inhomogeneous Helmholtz equation via the Convergent Born Series.

    Uses :func:`jax.lax.custom_linear_solve` (``symmetric=True``) so reverse-mode AD
    differentiates through both ``source`` and ``k_sq`` in :math:`O(1)` memory without
    unrolling the fixed-point loop. Convergence is verified against the Higham (2002,
    §17.5) backward-error criterion
    :math:`\|\mathcal{H}\psi - S\|_2 \le \text{rtol}\,\|S\|_2 +`
    :math:`\text{atol}\,\|\mathcal{H}\|_2\,\|\psi\|_2`,
    returning ``NaN`` if the iteration budget is exhausted before reaching tolerance.

    Args:
        source: Complex (or real) N-D source field :math:`S(\mathbf{r})`.
        k_sq: Spatially varying complex squared wavenumber :math:`k^2(\mathbf{r})` with
            :math:`\operatorname{Im} k^2 \ge 0` (passive / absorbing medium).
        spacing: Physical grid spacing ``(dx_1, ..., dx_d)``.
        max_iters: Maximum CBS iterations (default ``500``).
        rtol: Optional relative residual tolerance (defaults to ``max(16 * u, 1e-6)``
            from the working real precision ``u``).
        atol: Optional operator-norm backward-error tolerance (defaults to ``8 * u``;
            pass ``0.0`` for pure relative residual).
        epsilon_scale: Safety multiplier ``> 1.0`` on :math:`\max |k^2 - k_0^2|` (default ``1.05``).

    Returns:
        Complex wavefield :math:`\psi` solving :math:`(-\nabla^2 - k^2)\psi = S`
        (``NaN`` when unconverged).

    Raises:
        ValueError: If ``max_iters < 1``, ``rtol <= 0``, ``atol < 0``, or ``epsilon_scale <= 1.0``.
    """
    if max_iters < 1:
        raise ValueError(f"max_iters must be at least 1; got {max_iters}.")
    if rtol is not None and rtol <= 0.0:
        raise ValueError(f"rtol must be positive; got {rtol}.")
    if atol is not None and atol < 0.0:
        raise ValueError(f"atol must be non-negative; got {atol}.")
    if epsilon_scale <= 1.0:
        raise ValueError(f"epsilon_scale must be strictly greater than 1.0; got {epsilon_scale}.")

    c_dtype = _complex_dtype_for(promote_dtypes(source.dtype, jnp.asarray(k_sq).dtype))
    r_dtype = jnp.finfo(c_dtype).dtype
    src_c = source.astype(c_dtype)
    k2_c = jnp.broadcast_to(jnp.asarray(k_sq, dtype=c_dtype), src_c.shape)
    p_sq = _fft_wavenumber_sq(src_c.shape, spacing, r_dtype)

    def _matvec(u: jax.Array) -> jax.Array:
        """Apply spectral Helmholtz operator."""
        neg_lap = jnp.fft.ifftn(jnp.fft.fftn(u) * p_sq.astype(c_dtype))
        return neg_lap - k2_c * u

    def _solve(_mv: object, rhs: jax.Array) -> jax.Array:
        """Solve linear system via primal CBS iteration."""
        return _cbs_primal_solve(
            rhs,
            k2_c,
            p_sq,
            max_iters=max_iters,
            rtol=rtol,
            atol=atol,
            epsilon_scale=epsilon_scale,
        )

    # Spectral Laplacian and pointwise k^2 are unconjugated-symmetric: H^T == H.
    return jax.lax.custom_linear_solve(_matvec, src_c, solve=_solve, symmetric=True)


def helmholtz_cslp_solve(
    source: jax.Array,
    k_sq: jax.Array,
    spacing: Sequence[float],
    *,
    shift_beta: float = 0.5,
    restart: int = 32,
    max_cycles: int | None = None,
    rtol: float | None = None,
    atol: float | None = None,
) -> jax.Array:
    r"""Solve the inhomogeneous Helmholtz equation via CSLP right-preconditioned GMRES.

    Uses the homogeneous Complex Shifted-Laplacian Preconditioner
    :math:`M_\beta = (-\nabla^2 - (1 + i\beta) k_0^2)^{-1}` (Erlangga, Oosterlee & Vuik
    2004/2006) as a right preconditioner inside
    :func:`opifex.core.solver.implicit.gmres_tangent_solve`, minimizing the true
    unpreconditioned residual and preserving exact complex VJP transposition.

    Args:
        source: Complex (or real) N-D source field :math:`S(\mathbf{r})`.
        k_sq: Spatially varying complex squared wavenumber :math:`k^2(\mathbf{r})`.
        spacing: Physical grid spacing ``(dx_1, ..., dx_d)``.
        shift_beta: Positive imaginary damping shift :math:`\beta > 0` in the CSLP
            preconditioner (default ``0.5``; Erlangga et al. 2006).
        restart: GMRES Krylov subspace size per cycle (default ``32``).
        max_cycles: Optional maximum GMRES restart cycles.
        rtol: Optional relative residual tolerance forwarded to :func:`gmres_tangent_solve`.
        atol: Optional operator-norm backward-error tolerance forwarded to
            :func:`gmres_tangent_solve` (defaults to ``8 * u`` so FFT rounding floor is
            respected in ``complex64``).

    Returns:
        Complex wavefield :math:`\psi` solving :math:`(-\nabla^2 - k^2)\psi = S`.

    Raises:
        ValueError: If ``shift_beta <= 0``.
    """
    if shift_beta <= 0.0:
        raise ValueError(f"shift_beta must be strictly positive; got {shift_beta}.")

    c_dtype = _complex_dtype_for(promote_dtypes(source.dtype, jnp.asarray(k_sq).dtype))
    r_dtype = jnp.finfo(c_dtype).dtype
    u_round = float(jnp.finfo(r_dtype).eps)
    src_c = source.astype(c_dtype)
    k2_c = jnp.broadcast_to(jnp.asarray(k_sq, dtype=c_dtype), src_c.shape)
    p_sq_r = _fft_wavenumber_sq(src_c.shape, spacing, r_dtype)
    p_sq = p_sq_r.astype(c_dtype)
    h_norm = (jnp.max(p_sq_r) + jnp.max(jnp.abs(k2_c))).astype(r_dtype)

    k0_sq_re = jnp.asarray(0.5, dtype=r_dtype) * (jnp.min(jnp.real(k2_c)) + jnp.max(jnp.real(k2_c)))
    k0_floor = jnp.maximum(k0_sq_re, jnp.asarray(1e-6, dtype=r_dtype))
    shift_k2 = jax.lax.complex(k0_sq_re, jnp.asarray(shift_beta, dtype=r_dtype) * k0_floor)
    m_hat = jnp.ones((), dtype=c_dtype) / (p_sq - shift_k2)

    def _helmholtz_mv(u: jax.Array) -> jax.Array:
        """Apply spectral Helmholtz operator."""
        neg_lap = jnp.fft.ifftn(jnp.fft.fftn(u) * p_sq)
        return neg_lap - k2_c * u

    def _cslp_precond(v: jax.Array) -> jax.Array:
        """Apply homogeneous CSLP spectral inverse."""
        return jnp.fft.ifftn(jnp.fft.fftn(v) * m_hat)

    eff_atol = (4.0 * u_round if rtol is None else 0.0) if atol is None else atol
    return gmres_tangent_solve(
        _helmholtz_mv,
        src_c,
        restart=restart,
        max_cycles=max_cycles,
        rtol=rtol,
        atol=eff_atol,
        right_preconditioner=_cslp_precond,
        operator_norm_floor=h_norm,
    )


__all__ = [
    "helmholtz_apply",
    "helmholtz_cbs_solve",
    "helmholtz_cslp_solve",
]


__all__ = [
    "helmholtz_apply",
    "helmholtz_cbs_solve",
    "helmholtz_cslp_solve",
]
