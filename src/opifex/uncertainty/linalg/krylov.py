"""Matrix-free Krylov decompositions.

Algorithms
----------
* ``lanczos_tridiag`` — Lanczos 1950. Builds an orthonormal basis ``V`` of
  the Krylov subspace ``span{v, A v, A^2 v, ...}`` for a symmetric or
  Hermitian operator ``A`` together with a real tridiagonal matrix ``T``
  such that ``A V ≈ V T``.
  Forward pass uses ``jax.lax.fori_loop`` so the iteration count is static
  but the loop runs in a single XLA kernel.
* ``arnoldi_hessenberg`` — Arnoldi 1951. The non-symmetric analogue:
  ``V`` is orthonormal, ``H`` is upper Hessenberg, ``A V ≈ V H``.
* ``golub_kahan_bidiag`` — Golub & Kahan 1965. Bidiagonalises a general
  rectangular operator with both ``matvec`` and ``matvec_transpose``,
  yielding left/right orthonormal bases and a bidiagonal matrix whose
  singular values match those of ``A``.

Degenerate / lucky-breakdown handling
-------------------------------------
When the iterate produces a residual whose norm is at or below
``finfo(dtype).eps * _BREAKDOWN_EPS_SCALE * max_j ||A v_j||``,
the Krylov subspace is A-invariant and the algorithm has found an exact
decomposition for the steps completed (Saad, *Iterative Methods*, §6.5;
Golub & Van Loan, §10.1.4 — *lucky breakdown*; PROPACK ``dlanbpro.F`` running
operator-norm bound). Because static loop bounds forbid early termination
under ``jax.jit``, we mask via ``jnp.where``:

* the off-diagonal (or sub-Hessenberg) entry is set to zero;
* the next basis vector is set to the zero vector;
* the remaining steps continue with zeros, yielding a block-diagonal
  projection past the breakdown point.

Callers detect lucky breakdown by checking for zero entries in the
off-diagonal / sub-Hessenberg.

References:
----------
* Lanczos 1950 — *An iteration method for the solution of the eigenvalue
  problem of linear differential and integral operators*.
* Arnoldi 1951 — *The principle of minimized iterations*.
* Golub & Kahan 1965 — *Calculating the singular values and pseudo-inverse
  of a matrix*.
* Saad — *Iterative Methods for Sparse Linear Systems*, §6.5 (lucky
  breakdown).
* Golub & Van Loan — *Matrix Computations*, §10.1.4.
* Krämer, Moreno-Muñoz, Roy, Hauberg arXiv:2405.17277 — *Gradients of
  functions of large matrices* (differentiable Lanczos / Arnoldi).
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from substrax.math import scaled_norm

from opifex.linalg import orthogonalize_icgs2


_BREAKDOWN_EPS_SCALE = 100.0
"""Multiplicative slack above the dtype's machine epsilon for relative breakdown.

The breakdown threshold is ``finfo(dtype).eps * _BREAKDOWN_EPS_SCALE * max_image_norm``,
where ``max_image_norm`` is the running maximum Euclidean norm of the operator
images seen across steps so far (following PROPACK ``dlanbpro.F``). Scaling by the
running maximum keeps Krylov factorisations invariant under operator rescaling
while detecting breakdown even when the current basis vector lies near the null
space and ``||A v_k||`` is itself rounding noise.
"""


def _resolve_krylov_dtype(
    init_vec: jax.Array,
    matvec: Callable[[jax.Array], jax.Array],
    matvec_transpose: Callable[[jax.Array], jax.Array] | None = None,
) -> jnp.dtype:
    """Resolve the working dtype from ``init_vec`` and operator image dtypes without evaluating."""
    image_struct = jax.eval_shape(matvec, init_vec)
    dtypes = [init_vec.dtype, image_struct.dtype]
    if matvec_transpose is not None:
        transpose_struct = jax.eval_shape(matvec_transpose, image_struct)
        dtypes.append(transpose_struct.dtype)
    return jnp.result_type(*dtypes)


def _safe_normalise(
    vector: jax.Array,
    *,
    image_norm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Normalise a vector with scale-relative lucky-breakdown handling.

    Returns ``(unit, norm)``. When ``image_norm`` is provided, breakdown is declared
    whenever ``norm <= finfo(dtype).eps * _BREAKDOWN_EPS_SCALE * image_norm``,
    returning a zero unit vector and zero norm. When ``image_norm`` is ``None``
    (starting vectors and unsubtracted initial images), the vector is treated as
    zero only when ``norm == 0``.

    This pattern keeps the function ``jax.jit`` compatible (no Python-side
    branching) while propagating zero entries that downstream code can
    detect as breakdown markers.
    """
    norm = jnp.asarray(scaled_norm(vector))
    if image_norm is None:
        tol = jnp.zeros((), dtype=norm.dtype)
    else:
        tol = (
            jnp.asarray(jnp.finfo(norm.dtype).eps * _BREAKDOWN_EPS_SCALE, dtype=norm.dtype)
            * image_norm
        )
    is_nonzero = norm > tol
    safe_norm = jnp.where(is_nonzero, norm, jnp.asarray(1.0, dtype=norm.dtype))
    unit = jnp.where(is_nonzero, vector / safe_norm, jnp.zeros_like(vector))
    reported_norm = jnp.where(is_nonzero, norm, jnp.zeros_like(norm))
    return unit, reported_norm


def lanczos_tridiag(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
    reortho: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Lanczos tridiagonalisation of a symmetric or Hermitian matrix-free operator.

    Args:
        matvec: callable mapping ``(dim,)`` to ``(dim,)``. Must be symmetric
            or Hermitian for the tridiagonal output to be accurate; non-Hermitian
            inputs yield a still-orthogonal basis but the projection is no longer
            tridiagonal.
        init_vec: starting vector of shape ``(dim,)``. Normalised internally.
        num_matvecs: number of Lanczos iterations. Static.
        reortho: if ``True``, apply full two-pass ICGS reorthogonalisation
            (:func:`opifex.linalg.orthogonalize_icgs2`) against all prior basis
            vectors at every step so converged Ritz values do not reappear as
            ghost copies (needed by :func:`eigh_partial`; left ``False`` by
            default for quadratic-form and matrix-function callers such as
            :func:`funm_lanczos_sym` and :func:`slq_logdet`). Static.

    Returns:
        ``(basis, diag, off_diag)`` where ``basis`` is ``(dim, num_matvecs)``
        orthonormal, ``diag`` is ``(num_matvecs,)`` containing the real main
        diagonal of the tridiagonal projection, and ``off_diag`` is
        ``(num_matvecs - 1,)`` containing the real sub/super-diagonal.
    """
    work_dtype = _resolve_krylov_dtype(init_vec, matvec)
    init_vec = jnp.asarray(init_vec, dtype=work_dtype)
    dim = init_vec.shape[0]
    init_unit, _ = _safe_normalise(init_vec)
    first_image = matvec(init_unit)
    first_alpha = jnp.real(jnp.vdot(init_unit, first_image, precision=jax.lax.Precision.HIGHEST))
    residual = first_image - first_alpha * init_unit
    if reortho:
        residual = (
            residual
            - jnp.vdot(init_unit, residual, precision=jax.lax.Precision.HIGHEST) * init_unit
        )
    first_image_norm = jnp.asarray(scaled_norm(first_image))
    second_unit, first_beta = _safe_normalise(residual, image_norm=first_image_norm)

    basis = jnp.zeros((num_matvecs, dim), dtype=work_dtype)
    basis = basis.at[0].set(init_unit)
    diag = jnp.zeros((num_matvecs,), dtype=first_alpha.dtype).at[0].set(first_alpha)
    off_diag = jnp.zeros((num_matvecs - 1,), dtype=first_beta.dtype).at[0].set(first_beta)
    if num_matvecs > 1:
        basis = basis.at[1].set(second_unit)

    def body(
        step: int,
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Perform one Lanczos iteration, extending the tridiagonal factorisation."""
        basis_state, diag_state, off_diag_state, current_unit, previous_unit, max_img_norm = state
        image = matvec(current_unit)
        max_img_norm = jnp.maximum(max_img_norm, jnp.asarray(scaled_norm(image)))
        alpha = jnp.real(jnp.vdot(current_unit, image, precision=jax.lax.Precision.HIGHEST))
        previous_beta = off_diag_state[step - 1]
        residual = image - alpha * current_unit - previous_beta * previous_unit
        if reortho:
            active_mask = jnp.arange(num_matvecs) <= step
            _, residual = orthogonalize_icgs2(basis_state, residual, active_mask)
        next_unit, beta = _safe_normalise(residual, image_norm=max_img_norm)
        diag_state = diag_state.at[step].set(alpha)
        off_diag_state = jax.lax.cond(
            step < num_matvecs - 1,
            lambda od: od.at[step].set(beta),
            lambda od: od,
            off_diag_state,
        )
        basis_state = jax.lax.cond(
            step < num_matvecs - 1,
            lambda b: b.at[step + 1].set(next_unit),
            lambda b: b,
            basis_state,
        )
        return basis_state, diag_state, off_diag_state, next_unit, current_unit, max_img_norm

    basis, diag, off_diag, _, _, _ = jax.lax.fori_loop(
        1,
        num_matvecs,
        body,
        (basis, diag, off_diag, second_unit, init_unit, first_image_norm),
    )
    return basis.T, diag, off_diag


def arnoldi_hessenberg(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
) -> tuple[jax.Array, jax.Array]:
    """Arnoldi process — non-symmetric Krylov decomposition.

    Args:
        matvec: callable mapping ``(dim,)`` to ``(dim,)``.
        init_vec: starting vector of shape ``(dim,)``. Normalised internally.
        num_matvecs: number of Arnoldi iterations. Static.

    Returns:
        ``(basis, hessenberg)`` where ``basis`` is ``(dim, num_matvecs)``
        orthonormal and ``hessenberg`` is ``(num_matvecs, num_matvecs)``
        upper Hessenberg.
    """
    work_dtype = _resolve_krylov_dtype(init_vec, matvec)
    init_vec = jnp.asarray(init_vec, dtype=work_dtype)
    dim = init_vec.shape[0]
    init_unit, _ = _safe_normalise(init_vec)

    basis = jnp.zeros((num_matvecs, dim), dtype=work_dtype).at[0].set(init_unit)
    hessenberg = jnp.zeros((num_matvecs, num_matvecs), dtype=work_dtype)
    init_max_img_norm = jnp.zeros((), dtype=jnp.real(init_unit).dtype)

    def body(
        step: int, state: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Perform one Arnoldi iteration with two-pass ICGS reorthogonalisation."""
        basis_state, hessenberg_state, max_img_norm = state
        current_unit = basis_state[step]
        image = matvec(current_unit)
        max_img_norm = jnp.maximum(max_img_norm, jnp.asarray(scaled_norm(image)))
        index_mask = jnp.arange(num_matvecs) <= step
        # Two-pass iterated classical Gram-Schmidt (ICGS) at Precision.HIGHEST.
        masked_coeffs, residual = orthogonalize_icgs2(basis_state, image, index_mask)
        next_unit, beta = _safe_normalise(residual, image_norm=max_img_norm)
        hessenberg_state = hessenberg_state.at[:, step].set(masked_coeffs)
        hessenberg_state = jax.lax.cond(
            step < num_matvecs - 1,
            lambda h: h.at[step + 1, step].set(beta.astype(work_dtype)),
            lambda h: h,
            hessenberg_state,
        )
        basis_state = jax.lax.cond(
            step < num_matvecs - 1,
            lambda b: b.at[step + 1].set(next_unit),
            lambda b: b,
            basis_state,
        )
        return basis_state, hessenberg_state, max_img_norm

    basis, hessenberg, _ = jax.lax.fori_loop(
        0, num_matvecs, body, (basis, hessenberg, init_max_img_norm)
    )
    return basis.T, hessenberg


def golub_kahan_bidiag(
    *,
    matvec: Callable[[jax.Array], jax.Array],
    matvec_transpose: Callable[[jax.Array], jax.Array],
    init_vec: jax.Array,
    num_matvecs: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Golub-Kahan bidiagonalisation of a general (possibly non-symmetric) operator.

    Args:
        matvec: callable mapping ``(dim,)`` to ``(dim,)`` (``A @ v``).
        matvec_transpose: callable mapping ``(dim_rows,)`` to ``(dim_cols,)``
            computing the conjugate transpose (``A.conj().T @ v``, equal to
            ``A.T @ v`` for real operators). Required because
            bidiagonalisation alternates between primal and adjoint
            applications.
        init_vec: starting vector of shape ``(dim,)``. Normalised internally.
        num_matvecs: number of bidiagonal iterations. Static.

    Returns:
        ``(left_basis, right_basis, bidiag)`` where ``left_basis`` and
        ``right_basis`` are ``(dim, num_matvecs)`` orthonormal and
        ``bidiag`` is ``(num_matvecs, num_matvecs)`` upper bidiagonal.
        The singular values of ``bidiag`` match those of ``A``.
    """
    work_dtype = _resolve_krylov_dtype(init_vec, matvec, matvec_transpose)
    init_vec = jnp.asarray(init_vec, dtype=work_dtype)
    dim_cols = init_vec.shape[0]
    right_init, _ = _safe_normalise(init_vec)
    left_unnorm = matvec(right_init)
    dim_rows = left_unnorm.shape[0]
    left_init, first_alpha = _safe_normalise(left_unnorm)

    left_basis = jnp.zeros((num_matvecs, dim_rows), dtype=work_dtype).at[0].set(left_init)
    right_basis = jnp.zeros((num_matvecs, dim_cols), dtype=work_dtype).at[0].set(right_init)
    diag = jnp.zeros((num_matvecs,), dtype=work_dtype).at[0].set(first_alpha)
    off_diag = jnp.zeros((num_matvecs,), dtype=work_dtype)

    def body(
        step: int, state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Perform one Golub-Kahan iteration with full two-pass ICGS reorthogonalisation."""
        left_state, right_state, diag_state, off_diag_state, max_img_norm = state
        previous_right = right_state[step - 1]
        previous_left = left_state[step - 1]
        previous_alpha = diag_state[step - 1]
        active_mask = jnp.arange(num_matvecs) < step
        at_left = matvec_transpose(previous_left)
        max_img_norm = jnp.maximum(max_img_norm, jnp.asarray(scaled_norm(at_left)))
        right_unnorm = at_left - previous_alpha * previous_right
        _, right_unnorm = orthogonalize_icgs2(right_state, right_unnorm, active_mask)
        new_right, beta = _safe_normalise(right_unnorm, image_norm=max_img_norm)
        a_right = matvec(new_right)
        max_img_norm = jnp.maximum(max_img_norm, jnp.asarray(scaled_norm(a_right)))
        left_unnorm = a_right - beta * previous_left
        _, left_unnorm = orthogonalize_icgs2(left_state, left_unnorm, active_mask)
        new_left, alpha = _safe_normalise(left_unnorm, image_norm=max_img_norm)
        off_diag_state = off_diag_state.at[step - 1].set(beta)
        diag_state = diag_state.at[step].set(alpha)
        right_state = right_state.at[step].set(new_right)
        left_state = left_state.at[step].set(new_left)
        return left_state, right_state, diag_state, off_diag_state, max_img_norm

    left_basis, right_basis, diag, off_diag, _ = jax.lax.fori_loop(
        1, num_matvecs, body, (left_basis, right_basis, diag, off_diag, first_alpha)
    )
    bidiag = jnp.diag(diag) + jnp.diag(off_diag[:-1], k=1)
    return left_basis.T, right_basis.T, bidiag


def complete_krylov_projection(projection: jax.Array) -> jax.Array:
    """Complete inactive trailing rows of a broken-down Krylov projection.

    When Lanczos or Arnoldi hits an A-invariant subspace at step ``k``
    (signalled by a zero subdiagonal entry ``projection[k + 1, k] == 0``),
    trailing rows are zero-padded and would introduce spurious eigenvalues at
    ``0`` outside the domain of functions singular at zero (such as ``log``,
    ``1 / x``, or ``sqrt``'s derivative). Because matrix functions act
    independently on diagonal blocks (Higham, *Functions of Matrices*,
    Theorem 1.13), filling the inactive diagonal entries with
    ``projection[0, 0]`` (the Rayleigh quotient ``v_0^H A v_0``, which lies
    inside the numerical range of ``A``) or falling back to
    ``scaled_norm(projection[:, 0])`` (and ``1`` if zero) when
    ``projection[0, 0]`` vanishes up to rounding noise (for example, orthogonal
    rotations with zero diagonal) removes the spurious zero eigenvalues without
    changing the active leading block or ``f(H)[:, 0]``.

    Args:
        projection: Square ``(m, m)`` tridiagonal or upper Hessenberg Krylov
            projection matrix.

    Returns:
        Completed ``(m, m)`` projection matrix with inactive trailing diagonal
        entries replaced by the non-singular block fill.
    """
    m = projection.shape[0]
    if m <= 1:
        return projection
    subdiag = jnp.diag(projection, k=-1)
    connected_prefix = jnp.cumprod(
        (subdiag != jnp.asarray(0, dtype=subdiag.dtype)).astype(jnp.int32)
    )
    active_mask = jnp.concatenate([jnp.ones((1,), dtype=jnp.int32), connected_prefix]) > 0
    diag = jnp.diag(projection)
    h00 = projection[0, 0]
    real_dtype = jnp.real(h00).dtype
    col0_norm = jnp.asarray(scaled_norm(projection[:, 0]), dtype=real_dtype)
    tol = jnp.asarray(jnp.finfo(real_dtype).eps * 100.0, dtype=real_dtype) * col0_norm
    one = jnp.ones((), dtype=projection.dtype)
    nonzero_norm = jnp.where(
        col0_norm > jnp.asarray(0, dtype=real_dtype),
        col0_norm.astype(projection.dtype),
        one,
    )
    fill = jax.lax.stop_gradient(jnp.where(jnp.abs(h00) > tol, h00, nonzero_norm))
    completed_diag = jnp.where(active_mask, diag, fill)
    indices = jnp.arange(m)
    return projection.at[indices, indices].set(completed_diag)


__all__ = [
    "arnoldi_hessenberg",
    "complete_krylov_projection",
    "golub_kahan_bidiag",
    "lanczos_tridiag",
]
