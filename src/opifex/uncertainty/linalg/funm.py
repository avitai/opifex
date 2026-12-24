"""Matrix-function-vector products via Krylov projection and Chebyshev expansion.

Given a symmetric (or general square) operator ``A`` accessed only through
``matvec`` and a scalar or dense matrix function analytic on the spectrum of
``A``, these routines approximate ``f(A) @ v`` without ever materialising
``A`` or ``f(A)``.

Algorithms
----------
* ``dense_funm_sym_eigh`` — apply a scalar ``matfun`` to a small dense symmetric
  matrix via eigendecomposition with a first-order Daleckii-Krein JVP.
* ``dense_funm_pade_exp`` — dense matrix exponential via Padé scaling-and-squaring
  (:func:`jax.scipy.linalg.expm`); lowers on CPU, CUDA, and TPU and stays exact on
  defective matrices and arbitrary AD orders.
* ``dense_funm_schur`` — general dense ``f(H)`` via Schur–Parlett
  (:func:`jax.scipy.linalg.funm`); **CPU-only** because XLA's ``schur`` primitive
  has no CUDA/TPU lowering.
* ``funm_lanczos_sym`` — symmetric Krylov projection: Lanczos →
  tridiagonal ``T`` → dense ``f(T)`` → lift via ``length * Q @ f(T) @ e_1``.
* ``funm_arnoldi`` — non-symmetric Krylov projection via Arnoldi accepting a
  pluggable ``dense_funm`` (defaulting to :func:`dense_funm_pade_exp`, following
  matfree's design).
* ``funm_chebyshev`` — Chebyshev polynomial expansion on a spectrum
  contained in ``(-1, 1)``. Cheaper than Lanczos / Arnoldi when ``matfun``
  is analytic on a bounded interval and the spectrum is known a priori.

References:
----------
* Higham — *Functions of Matrices: Theory and Computation* (2008).
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices*.
"""

import functools
import math
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np

from opifex.core.quadrature import gauss_kronrod_nodes_weights
from opifex.linalg import safe_eigh
from opifex.uncertainty.linalg.krylov import arnoldi_hessenberg, lanczos_tridiag


_BERNSTEIN_RHO_TWO_TO_ONE = 3.0 + 2.0 * math.sqrt(2.0)


@functools.lru_cache(maxsize=8)
def _gauss_order_for_unit_roundoff(unit_roundoff_val: float) -> int:
    """Derive base Gauss-Legendre order ``n`` from Trefethen ATAP Theorem 19.3 on ``[1, 2]``.

    For ``f'(x) = 1/x`` on a 2:1 pole-adjacent interval ``[1, 2]`` (affine-mapped to
    ``[-1, 1]`` as ``g(t) = 1 / (3 + t)`` with pole at ``t = -3`` and critical Bernstein
    ellipse parameter ``rho_max = 3 + 2 sqrt(2)``), Trefethen (*Approximation Theory and
    Approximation Practice*, Theorem 19.3) bounds the Gauss-Legendre error by

        ``|I - G_n| <= (64 / (15 * (1 - rho^-2))) * M(rho) * rho^(-2n)``

    for every ``1 < rho < rho_max``, where ``M(rho) = max_{z in E_rho} |1 / (3 + z)|
    = 1 / (3 - (rho + rho^-1) / 2)`` and ``I = log(2)``. Returning the smallest ``n`` whose
    minimized relative bound is ``<= u`` yields ``n = 3`` (bfloat16), ``4`` (float16),
    ``6`` (float32), and ``12`` (float64), guaranteeing that the embedded Gauss rule ``G_n``
    in the ``(G_n, K_{2n+1})`` Gauss-Kronrod pair reaches dtype precision on 2:1 pairs so
    ``|Q_K - Q_G|`` does not falsely reject ``Q_K``.
    """
    rhos = np.linspace(1.1, _BERNSTEIN_RHO_TWO_TO_ONE - 1e-4, 2000)
    m_rho = 1.0 / (3.0 - 0.5 * (rhos + 1.0 / rhos))
    prefactor = (64.0 / (15.0 * (1.0 - rhos**-2))) * m_rho / math.log(2.0)
    for n in range(1, 32):
        if float(np.min(prefactor * (rhos ** (-2 * n)))) <= unit_roundoff_val:
            return n
    return 32


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _sym_funm_impl(matrix: jax.Array, matfun: Callable[[jax.Array], jax.Array]) -> jax.Array:
    """Apply ``matfun`` to symmetric ``matrix`` with Daleckii-Krein divided-difference JVP."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = safe_eigh(sym)
    transformed = matfun(eigvals)
    return jnp.matmul(
        eigvecs * transformed[None, :], eigvecs.T, precision=jax.lax.Precision.HIGHEST
    )


def _loewner_log(eigvals: jax.Array, a: jax.Array, b: jax.Array, diff_lam: jax.Array) -> jax.Array:
    """Three-region cancellation-free Loewner divided difference for ``jnp.log``."""
    dtype = eigvals.dtype
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    log_e = jnp.log(eigvals)
    eig_sum = a + b
    t = diff_lam / eig_sum
    abs_t = jnp.abs(t)
    small = abs_t < jnp.asarray(1e-3, dtype=dtype)
    wide = abs_t >= jnp.asarray(0.5, dtype=dtype)
    mid = (~small) & (~wide)
    t2 = t * t
    poly = one + t2 * (
        jnp.asarray(1.0 / 3.0, dtype=dtype)
        + t2 * (jnp.asarray(1.0 / 5.0, dtype=dtype) + t2 * jnp.asarray(1.0 / 7.0, dtype=dtype))
    )
    t_mid = jnp.where(mid, t, zero)
    t_mid_safe = jnp.where(mid, t, one)
    phi_mid = (two * jnp.arctanh(t_mid) / t_mid_safe) / eig_sum
    phi_small = (two * poly) / eig_sum
    diff_safe = jnp.where(wide, diff_lam, one)
    phi_wide = (log_e[:, None] - log_e[None, :]) / diff_safe
    return jnp.where(small, phi_small, jnp.where(wide, phi_wide, phi_mid))


def _loewner_exp(a: jax.Array, b: jax.Array) -> jax.Array:
    """Overflow- and cancellation-free Loewner divided difference for ``jnp.exp``."""
    dtype = a.dtype
    one = jnp.ones((), dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    lo = jnp.minimum(a, b)
    hi = jnp.maximum(a, b)
    delta = hi - lo
    eps_qtrt = jnp.asarray(float(jnp.finfo(dtype).eps) ** 0.25, dtype=dtype)
    small = delta < eps_qtrt
    safe_d = jnp.where(small, one, delta)
    # (-expm1(-delta)) / delta = 1 - delta/2 + delta^2/6 - delta^3/24 + O(delta^4/120).
    poly = one - delta * (
        half
        - delta
        * (jnp.asarray(1.0 / 6.0, dtype=dtype) - delta * jnp.asarray(1.0 / 24.0, dtype=dtype))
    )
    ratio = jnp.where(small, poly, -jnp.expm1(-delta) / safe_d)
    return jnp.exp(hi) * ratio


def _loewner_kernel(
    eigvals: jax.Array,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Build the Daleckii-Krein Loewner divided-difference matrix for ``matfun``.

    Uses cancellation-free analytic closed forms for :func:`jax.numpy.log` (three-region
    ``arctanh`` / Taylor kernel), :func:`jax.numpy.sqrt` (``1 / (sqrt(a) + sqrt(b))``),
    and :func:`jax.numpy.exp` (``exp(hi) * (-expm1(-(hi - lo))) / (hi - lo)``).

    For arbitrary user-supplied scalar functions, evaluates both the direct divided
    difference ``(f(a) - f(b)) / (a - b)`` and the Hermite-Genocchi integral
    ``f[a, b] = integral_0^1 f'(a + s(b - a)) ds`` via a cached ``float64`` Gauss-Kronrod
    ``(G_n, K_{2n+1})`` rule on ``jax.grad(matfun)``, with ``n`` derived from ``dtype``'s
    unit roundoff via Trefethen (ATAP, Theorem 19.3) on ``1/x`` over ``[1, 2]``
    (``n = 3, 4, 6, 12`` for ``bfloat16, float16, float32, float64``). Per pair, selects
    the candidate with the smaller a-posteriori error estimate (QUADPACK; Piessens et al.
    1983): the quotient rounding estimate ``e_d = u * (|f(a)| + |f(b)|) / |a - b|`` versus
    the embedded Gauss-Kronrod error estimate ``e_q = |Q_K - Q_G|``, returning ``Q_K`` on
    diagonal/equal pairs (where ``Q_K = f'(a)`` exactly).
    """
    dtype = eigvals.dtype
    u_val = 0.5 * float(jnp.finfo(dtype).eps)
    u = jnp.asarray(u_val, dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    a = eigvals[:, None]
    b = eigvals[None, :]
    diff_lam = a - b

    if matfun is jnp.log:
        return _loewner_log(eigvals, a, b, diff_lam)
    if matfun is jnp.sqrt:
        sw = jnp.sqrt(eigvals)
        return one / (sw[:, None] + sw[None, :])
    if matfun is jnp.exp:
        return _loewner_exp(a, b)

    f_vals = matfun(eigvals)
    f_diff = f_vals[:, None] - f_vals[None, :]
    nonzero = diff_lam != zero
    safe_diff = jnp.where(nonzero, diff_lam, one)
    div_diff = f_diff / safe_diff
    e_d = u * (jnp.abs(f_vals[:, None]) + jnp.abs(f_vals[None, :])) / jnp.abs(safe_diff)

    n_gauss = _gauss_order_for_unit_roundoff(u_val)
    xk_np, wk_np, wge_np = gauss_kronrod_nodes_weights(n_gauss)
    s_nodes = jnp.asarray(0.5 * (xk_np + 1.0), dtype=dtype)
    w_kronrod = jnp.asarray(0.5 * wk_np, dtype=dtype)
    w_err = jnp.asarray(0.5 * (wk_np - wge_np), dtype=dtype)
    scalar_grad = jax.grad(lambda s: jnp.sum(matfun(s)))
    pts = a[..., None] + (b - a)[..., None] * s_nodes[None, None, :]
    f_prime = jax.vmap(jax.vmap(jax.vmap(scalar_grad)))(pts)
    q_kronrod = jnp.sum(f_prime * w_kronrod[None, None, :], axis=-1)
    e_q = jnp.abs(jnp.sum(f_prime * w_err[None, None, :], axis=-1))
    return jnp.where(nonzero & (e_d < e_q), div_diff, q_kronrod)


def _sym_funm_jvp(
    matfun: Callable[[jax.Array], jax.Array],
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """First-order Daleckii-Krein JVP with closed-form and cancellation-balanced kernels."""
    (matrix,) = primals
    (dmatrix,) = tangents
    sym = 0.5 * (matrix + matrix.T)
    dsym = 0.5 * (dmatrix + dmatrix.T)
    # Delegate primal solve to jnp.linalg.eigh (matching safe_eigh's first-order contract)
    # so second-order AD at repeated eigenvalues fails loudly (NaN) instead of silently
    # dropping degenerate-block eigenvector rotations.
    eigvals, eigvecs = jnp.linalg.eigh(sym)
    f_vals = matfun(eigvals)
    f_mat = jnp.matmul(eigvecs * f_vals[None, :], eigvecs.T, precision=jax.lax.Precision.HIGHEST)
    loewner = _loewner_kernel(eigvals, matfun)

    vt_da_v = jnp.matmul(
        jnp.matmul(eigvecs.T, dsym, precision=jax.lax.Precision.HIGHEST),
        eigvecs,
        precision=jax.lax.Precision.HIGHEST,
    )
    df = jnp.matmul(
        jnp.matmul(eigvecs, loewner * vt_da_v, precision=jax.lax.Precision.HIGHEST),
        eigvecs.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    return f_mat, df


_sym_funm_impl.defjvp(_sym_funm_jvp)


def dense_funm_sym_eigh(
    *,
    matrix: jax.Array,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Apply ``matfun`` to a dense symmetric matrix via eigendecomposition.

    Computes ``U @ diag(matfun(eigvals)) @ U.T`` where ``eigvals, U`` are
    the eigenvalues and orthonormal eigenvectors of ``matrix``, using a
    first-order Daleckii-Krein divided-difference custom JVP with closed-form
    kernels for ``jnp.log``, ``jnp.sqrt``, and ``jnp.exp`` and an a-posteriori
    Gauss-Kronrod versus direct divided-difference selector for arbitrary
    scalar functions so first-order derivatives stay accurate across close,
    repeated, and wide cancelling eigenvalue pairs. For arbitrary-order
    derivatives of ``exp(A)``, use :func:`dense_funm_pade_exp`.
    """
    return _sym_funm_impl(matrix, matfun)


def dense_funm_pade_exp(matrix: jax.Array) -> jax.Array:
    """Compute the dense matrix exponential ``exp(matrix)`` via Padé scaling-and-squaring.

    Wraps :func:`jax.scipy.linalg.expm`, which lowers natively on CPU, CUDA, and TPU,
    handles defective/non-normal matrices accurately, and supports arbitrary-order AD.
    """
    return jsp_linalg.expm(matrix)


def dense_funm_schur(
    matfun: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], jax.Array]:
    """Build a dense matrix-function evaluator via Schur–Parlett (**CPU-only**).

    Wraps :func:`jax.scipy.linalg.funm`. Because XLA's ``schur`` primitive has a CPU
    lowering only, functions built with this helper cannot lower to CUDA or TPU;
    for matrix exponentials on GPU/TPU, prefer :func:`dense_funm_pade_exp`.
    """

    def _apply(matrix: jax.Array) -> jax.Array:
        return cast("jax.Array", jsp_linalg.funm(matrix, matfun, disp=True))

    return _apply


def funm_lanczos_sym(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Compute ``matfun(A) @ init_vec`` via Lanczos for symmetric ``A``.

    Pipeline: Lanczos → tridiagonal ``T`` → dense ``f(T)`` → lift.

    Args:
        matvec: symmetric matvec callable.
        init_vec: vector ``v`` such that the function returns ``f(A) @ v``.
        num_matvecs: number of Lanczos iterations. Static.
        matfun: scalar function applied to eigenvalues of the tridiagonal
            projection. Must broadcast over a 1-D array.

    Returns:
        The approximation of ``matfun(A) @ init_vec`` as a ``(dim,)`` array.
    """
    length = jnp.linalg.norm(init_vec)
    basis, diag, off_diag = lanczos_tridiag(
        matvec=matvec, init_vec=init_vec, num_matvecs=num_matvecs
    )
    tridiagonal = jnp.diag(diag) + jnp.diag(off_diag, k=1) + jnp.diag(off_diag, k=-1)
    transformed = dense_funm_sym_eigh(matrix=tridiagonal, matfun=matfun)
    return length * jnp.matmul(
        basis,
        transformed[:, 0],
        precision=jax.lax.Precision.HIGHEST,
    )


def funm_arnoldi(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
    dense_funm: Callable[[jax.Array], jax.Array] = dense_funm_pade_exp,
) -> jax.Array:
    """Compute ``f(A) @ init_vec`` via Arnoldi for general square ``A``.

    Pipeline: Arnoldi → Hessenberg ``H`` → dense ``dense_funm(H)`` → lift.
    Defaults to :func:`dense_funm_pade_exp` (Padé matrix exponential), which lowers
    on CPU, CUDA, and TPU and stays exact on defective matrices; pass
    :func:`dense_funm_schur` for general analytic scalar functions on CPU.

    Note:
        Forward values remain exact through lucky/exact Krylov breakdown (including
        ``num_matvecs == dim``). Both forward-mode (:func:`jax.jvp`) and reverse-mode
        (:func:`jax.grad`) differentiation require no invariant-subspace breakdown
        (``num_matvecs`` strictly below the breakdown dimension): at exact breakdown,
        forward-mode tangents drop the zero-residual branch (producing inaccurate
        tangents) and reverse-mode VJP hits a ``0 / 0`` norm derivative (``NaN``). On
        non-breakdown inputs (including full-rank ``num_matvecs == dim``), both forward
        and reverse derivatives remain exact.

    Args:
        matvec: callable mapping ``(dim,)`` to ``(dim,)``.
        init_vec: vector ``v`` such that the function returns ``f(A) @ v``.
        num_matvecs: number of Arnoldi iterations. Static.
        dense_funm: dense matrix-function callable ``(m, m) -> (m, m)`` applied to the
            upper Hessenberg projection (default :func:`dense_funm_pade_exp`).

    Returns:
        The approximation of ``f(A) @ init_vec`` matching ``init_vec.dtype``.
    """
    length = jnp.linalg.norm(init_vec)
    basis, hessenberg = arnoldi_hessenberg(
        matvec=matvec, init_vec=init_vec, num_matvecs=num_matvecs
    )
    transformed = dense_funm(hessenberg)
    result = length * jnp.matmul(
        basis.astype(transformed.dtype),
        transformed[:, 0],
        precision=jax.lax.Precision.HIGHEST,
    )
    if jnp.iscomplexobj(init_vec):
        return result.astype(init_vec.dtype)
    return jnp.real(result).astype(init_vec.dtype)


def funm_chebyshev(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
    matfun: Callable[[jax.Array], jax.Array],
) -> jax.Array:
    """Compute ``matfun(A) @ init_vec`` via Chebyshev polynomial expansion.

    Assumes the spectrum of ``A`` is contained in ``(-1, 1)`` and
    ``matfun`` is analytic on that interval. Faster than Lanczos / Arnoldi
    when both conditions hold because no Krylov basis is built.

    Args:
        matvec: callable mapping ``(dim,)`` to ``(dim,)``.
        init_vec: vector ``v`` such that the function returns ``f(A) @ v``.
        num_matvecs: degree of the Chebyshev expansion (static).
        matfun: scalar function broadcasting over the Chebyshev nodes.

    Returns:
        Approximation of ``matfun(A) @ init_vec``.
    """
    indices = jnp.arange(num_matvecs, dtype=init_vec.dtype) + 1
    nodes = jnp.cos((2 * indices - 1) / (2 * num_matvecs) * jnp.pi)
    fx_nodes = matfun(nodes)

    t2_n = nodes
    t1_n = jnp.ones_like(nodes)
    c1 = jnp.mean(fx_nodes * t1_n)
    c2 = 2.0 * jnp.mean(fx_nodes * t2_n)

    t2_x = matvec(init_vec)
    t1_x = init_vec
    value = c1 * t1_x + c2 * t2_x

    def body(
        _step: int,
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Advance the Chebyshev recurrence by one term, accumulating the result."""
        value_state, t2_n_state, t1_n_state, t2_x_state, t1_x_state = state
        next_t2_n = 2.0 * nodes * t2_n_state - t1_n_state
        next_t1_n = t2_n_state
        next_c2 = 2.0 * jnp.mean(fx_nodes * next_t2_n)
        next_t2_x = 2.0 * matvec(t2_x_state) - t1_x_state
        next_t1_x = t2_x_state
        next_value = value_state + next_c2 * next_t2_x
        return next_value, next_t2_n, next_t1_n, next_t2_x, next_t1_x

    final = jax.lax.fori_loop(0, num_matvecs - 1, body, (value, t2_n, t1_n, t2_x, t1_x))
    return final[0]


__all__ = [
    "dense_funm_pade_exp",
    "dense_funm_schur",
    "dense_funm_sym_eigh",
    "funm_arnoldi",
    "funm_chebyshev",
    "funm_lanczos_sym",
]
