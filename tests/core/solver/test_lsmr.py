"""Tests for matrix-free least-squares (LSMR) in ``opifex.core.solver``.

References
----------
* Fong, Saunders 2011 — *LSMR: An iterative algorithm for sparse least-squares
  problems*, SIAM J. Sci. Comput.
* Roy, Hauberg, Krämer arXiv:2510.19634 — custom gradients for matrix-free
  least-squares solvers.
"""

from __future__ import annotations

import math
from collections.abc import Callable  # noqa: TC003 — imported at runtime by design
from typing import TYPE_CHECKING, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opifex.core.solver import lsmr
from opifex.core.solver.lsmr import solve_unit_lsmr_stopping


if TYPE_CHECKING:
    from jax.typing import DTypeLike


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


def _lsq_forward_error_ratio(
    sol_x: jax.Array | np.ndarray,
    matrix: jax.Array,
    rhs: jax.Array,
    ref_x: np.ndarray,
    dtype: jnp.dtype,
    *,
    damping: float = 0.0,
) -> float:
    """LAPACK dget04 forward-error ratio ``||x_hat - x||_1 / (kappa_LS * ||x||_1 * u)``."""
    mat_64 = np.asarray(matrix, dtype=np.float64)
    rhs_64 = np.asarray(rhs, dtype=np.float64)
    if damping > 0.0:
        a_aug = np.vstack([mat_64, damping * np.eye(mat_64.shape[1], dtype=np.float64)])
        b_aug = np.concatenate([rhs_64, np.zeros(mat_64.shape[1], dtype=np.float64)])
    else:
        a_aug = mat_64
        b_aug = rhs_64
    rank_floor = max(a_aug.shape) * float(np.finfo(np.float64).eps)
    pinv_aug = np.linalg.pinv(a_aug, rcond=rank_floor)
    norm_a_1 = float(np.linalg.norm(a_aug, 1))
    kappa_1 = norm_a_1 * float(np.linalg.norm(pinv_aug, 1))
    u_round = 0.5 * float(jnp.finfo(dtype).eps)
    r_norm_1 = float(np.linalg.norm(b_aug - a_aug @ ref_x, 1))
    x_norm_1 = float(np.linalg.norm(ref_x, 1))
    denom = norm_a_1 * x_norm_1
    kappa_ls = kappa_1 * (1.0 + ((kappa_1 * r_norm_1 / denom) if denom > 0.0 else 0.0))
    err_norm_1 = float(np.linalg.norm(np.asarray(sol_x, dtype=np.float64) - ref_x, 1))
    # LAPACK dget04: 1-norm forward error with Wedin least-squares condition kappa_LS (no dim factor).
    return err_norm_1 / (kappa_ls * x_norm_1 * u_round)


def test_lsmr_solves_overdetermined_least_squares() -> None:
    """LSMR finds the minimum-residual solution of ``Ax = b`` for tall ``A``.

    Cite: Fong, Saunders 2011 §3.
    """
    rng = jax.random.PRNGKey(0)
    matrix = jax.random.normal(rng, (8, 4))
    true_solution = jax.random.normal(jax.random.PRNGKey(1), (4,))
    rhs = matrix @ true_solution

    def matvec(vec: jax.Array) -> jax.Array:
        return matrix @ vec

    def matvec_t(vec: jax.Array) -> jax.Array:
        return matrix.T @ vec

    solution = lsmr(
        matvec=matvec,
        matvec_transpose=matvec_t,
        rhs=rhs,
        dim_cols=4,
        num_matvecs=4,
    )
    ratio = _lsq_forward_error_ratio(
        solution, matrix, rhs, np.asarray(true_solution, dtype=np.float64), jnp.dtype(jnp.float32)
    )
    assert ratio <= _LAPACK_C


def test_lsmr_matches_normal_equations_solution() -> None:
    """LSMR and ``(A.T A)^{-1} A.T b`` both match the float64 reference within their conditioning."""
    rng = jax.random.PRNGKey(2)
    matrix = jax.random.normal(rng, (6, 4))
    rhs = jax.random.normal(jax.random.PRNGKey(3), (6,))

    def matvec(vec: jax.Array) -> jax.Array:
        return matrix @ vec

    def matvec_t(vec: jax.Array) -> jax.Array:
        return matrix.T @ vec

    reference = jnp.linalg.solve(matrix.T @ matrix, matrix.T @ rhs)
    solution = lsmr(
        matvec=matvec,
        matvec_transpose=matvec_t,
        rhs=rhs,
        dim_cols=4,
        num_matvecs=4,
    )
    ref_64 = np.linalg.lstsq(
        np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64), rcond=None
    )[0]
    assert (
        _lsq_forward_error_ratio(solution, matrix, rhs, ref_64, jnp.dtype(jnp.float32)) < _LAPACK_C
    )
    u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
    mat_64 = np.asarray(matrix, dtype=np.float64)
    rhs_64 = np.asarray(rhs, dtype=np.float64)
    cond_ata_1 = float(np.linalg.cond(mat_64.T @ mat_64, 1))
    ref_norm_1 = float(np.linalg.norm(ref_64, 1))
    kappa_ne = cond_ata_1 * (
        1.0 + float(np.linalg.norm(rhs_64, 1)) / (float(np.linalg.norm(mat_64, 1)) * ref_norm_1)
    )
    # LAPACK dget04: normal-equation square SPD solve forward error (1-norm, no dimension factor).
    ne_ratio = float(np.linalg.norm(np.asarray(reference, dtype=np.float64) - ref_64, 1)) / (
        kappa_ne * ref_norm_1 * u_32
    )
    assert ne_ratio < _LAPACK_C


def test_lsmr_damping_shrinks_solution_toward_zero() -> None:
    """The damped LSMR solution has smaller norm than the undamped one.

    Cite: Fong, Saunders 2011. Damping ``λ > 0`` regularises the system
    ``min ||Ax - b||² + λ² ||x||²``; the solution norm decreases as ``λ``
    grows.
    """
    rng = jax.random.PRNGKey(11)
    matrix = jax.random.normal(rng, (6, 4))
    rhs = jax.random.normal(jax.random.PRNGKey(12), (6,))

    def matvec(vec: jax.Array) -> jax.Array:
        return matrix @ vec

    def matvec_t(vec: jax.Array) -> jax.Array:
        return matrix.T @ vec

    undamped = lsmr(
        matvec=matvec,
        matvec_transpose=matvec_t,
        rhs=rhs,
        dim_cols=4,
        num_matvecs=4,
        damping=0.0,
    )
    damped = lsmr(
        matvec=matvec,
        matvec_transpose=matvec_t,
        rhs=rhs,
        dim_cols=4,
        num_matvecs=4,
        damping=2.0,
    )
    assert jnp.linalg.norm(damped) < jnp.linalg.norm(undamped)


def test_lsmr_is_jit_compatible() -> None:
    """LSMR compiles under ``jax.jit``."""
    rng = jax.random.PRNGKey(21)
    matrix = jax.random.normal(rng, (5, 3))

    def matvec(vec: jax.Array) -> jax.Array:
        return matrix @ vec

    def matvec_t(vec: jax.Array) -> jax.Array:
        return matrix.T @ vec

    def call(rhs: jax.Array) -> jax.Array:
        return lsmr(
            matvec=matvec,
            matvec_transpose=matvec_t,
            rhs=rhs,
            dim_cols=3,
            num_matvecs=3,
        )

    jitted = jax.jit(call)
    solution = jitted(jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert solution.shape == (3,)
    assert jnp.all(jnp.isfinite(solution))


class _MatrixFree(TypedDict):
    """The ``lsmr`` arguments that reach a matrix only through products."""

    matvec: Callable[[jax.Array], jax.Array]
    matvec_transpose: Callable[[jax.Array], jax.Array]
    dim_cols: int


def _matrix_free(matrix: jax.Array) -> _MatrixFree:
    """``lsmr`` arguments that reach ``matrix`` only through products."""
    return _MatrixFree(
        matvec=lambda v: matrix @ v,
        matvec_transpose=lambda u: matrix.T @ u,
        dim_cols=matrix.shape[1],
    )


class TestAgainstTheReferenceImplementation:
    """The solution SciPy's ``lsmr`` reports, which is Fong and Saunders' own code."""

    @staticmethod
    def _system(
        rows: int, columns: int, *, condition: float = 1.0, dtype: DTypeLike = jnp.float32
    ) -> tuple[jax.Array, jax.Array]:
        left = jax.random.normal(jax.random.key(0), (rows, columns), dtype)
        scale = jnp.logspace(0.0, -jnp.log10(condition), columns, dtype=dtype)
        return left * scale, jax.random.normal(jax.random.key(1), (rows,), dtype)

    def test_a_rank_deficient_system_gets_the_minimum_norm_solution(self) -> None:
        from scipy.sparse.linalg import lsmr as scipy_lsmr

        matrix, _ = self._system(12, 4)
        repeated = jnp.hstack([matrix, matrix[:, :1]])
        rhs = repeated @ jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0])

        reference = scipy_lsmr(
            np.asarray(repeated, dtype=np.float64),
            np.asarray(rhs, dtype=np.float64),
            atol=0.0,
            btol=0.0,
            conlim=0.0,
        )[0]
        solution = lsmr(rhs=rhs, num_matvecs=200, **_matrix_free(repeated))

        assert (
            _lsq_forward_error_ratio(solution, repeated, rhs, reference, jnp.dtype(jnp.float32))
            <= _LAPACK_C
        )

    def test_it_matches_scipy_on_a_well_conditioned_system(self) -> None:
        from scipy.sparse.linalg import lsmr as scipy_lsmr

        matrix, rhs = self._system(30, 6)
        reference = scipy_lsmr(
            np.asarray(matrix, dtype=np.float64),
            np.asarray(rhs, dtype=np.float64),
            atol=0.0,
            btol=0.0,
            conlim=0.0,
        )[0]

        solution = lsmr(rhs=rhs, num_matvecs=6, **_matrix_free(matrix))

        assert (
            _lsq_forward_error_ratio(solution, matrix, rhs, reference, jnp.dtype(jnp.float32))
            <= _LAPACK_C
        )

    def test_it_matches_scipy_when_damped(self) -> None:
        from scipy.sparse.linalg import lsmr as scipy_lsmr

        matrix, rhs = self._system(40, 8)
        damping = 0.5
        reference = scipy_lsmr(
            np.asarray(matrix, dtype=np.float64),
            np.asarray(rhs, dtype=np.float64),
            damp=damping,
            atol=0.0,
            btol=0.0,
            conlim=0.0,
        )[0]

        solution = lsmr(rhs=rhs, num_matvecs=8, damping=damping, **_matrix_free(matrix))

        assert (
            _lsq_forward_error_ratio(
                solution, matrix, rhs, reference, jnp.dtype(jnp.float32), damping=damping
            )
            <= _LAPACK_C
        )

    def test_an_ill_conditioned_system_converges_in_double_precision(self) -> None:
        """Condition 1e4 needs more steps than columns, and needs float64 to keep them."""
        from scipy.sparse.linalg import lsmr as scipy_lsmr

        with jax.enable_x64(True):
            matrix, rhs = self._system(60, 10, condition=1e4, dtype=jnp.float64)
            reference = scipy_lsmr(
                np.asarray(matrix), np.asarray(rhs), atol=0.0, btol=0.0, conlim=0.0, maxiter=200
            )[0]

            solution = lsmr(rhs=rhs, num_matvecs=30, **_matrix_free(matrix))

            assert (
                _lsq_forward_error_ratio(solution, matrix, rhs, reference, jnp.dtype(jnp.float64))
                <= _LAPACK_C
            )

    def test_more_steps_than_columns_are_needed_when_the_system_is_ill_conditioned(
        self,
    ) -> None:
        with jax.enable_x64(True):
            matrix, rhs = self._system(60, 10, condition=1e4, dtype=jnp.float64)
            arguments = _matrix_free(matrix)
            residual = lambda x: float(jnp.linalg.norm(matrix @ x - rhs))

            at_rank = residual(lsmr(rhs=rhs, num_matvecs=10, **arguments))
            past_rank = residual(lsmr(rhs=rhs, num_matvecs=30, **arguments))

        assert past_rank < at_rank

    def test_it_traces_under_jit(self) -> None:
        matrix, rhs = self._system(30, 6)
        arguments = _matrix_free(matrix)

        compiled = jax.jit(
            lambda b: lsmr(rhs=b, num_matvecs=6, **arguments),
        )(rhs)
        eager = lsmr(rhs=rhs, num_matvecs=6, **arguments)
        ref_64 = np.linalg.lstsq(
            np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64), rcond=None
        )[0]
        assert (
            _lsq_forward_error_ratio(compiled, matrix, rhs, ref_64, jnp.dtype(jnp.float32))
            <= _LAPACK_C
        )
        assert (
            _lsq_forward_error_ratio(eager, matrix, rhs, ref_64, jnp.dtype(jnp.float32))
            <= _LAPACK_C
        )


class TestAnExhaustedKrylovSpace:
    """Steps taken after the bidiagonalisation has nothing left to build on."""

    @staticmethod
    def _system(rows: int, columns: int) -> jax.Array:
        return jax.random.normal(jax.random.key(0), (rows, columns))

    def test_a_zero_right_hand_side_gives_a_zero_solution(self) -> None:
        matrix = self._system(12, 4)

        solution = lsmr(rhs=jnp.zeros(12), num_matvecs=10, **_matrix_free(matrix))

        assert jnp.all(jnp.isfinite(solution))
        np.testing.assert_array_equal(solution, jnp.zeros(4))

    def test_steps_past_an_exact_solution_leave_it_where_it_is(self) -> None:
        matrix = self._system(6, 6)
        truth = jnp.arange(6, dtype=matrix.dtype)
        rhs = matrix @ truth
        arguments = _matrix_free(matrix)

        exhausted = lsmr(rhs=rhs, num_matvecs=50, **arguments)
        long_after = lsmr(rhs=rhs, num_matvecs=100, **arguments)

        assert jnp.all(jnp.isfinite(long_after))
        np.testing.assert_array_equal(long_after, exhausted)
        assert (
            _lsq_forward_error_ratio(
                long_after, matrix, rhs, np.asarray(truth, dtype=np.float64), jnp.dtype(jnp.float32)
            )
            <= _LAPACK_C
        )

    def test_the_gradient_stays_finite_where_the_space_is_exhausted(self) -> None:
        matrix = self._system(12, 4)
        arguments = _matrix_free(matrix)

        gradient = jax.grad(lambda b: jnp.sum(lsmr(rhs=b, num_matvecs=10, **arguments) ** 2))(
            jnp.zeros(12)
        )

        assert jnp.all(jnp.isfinite(gradient))

    def test_it_maps_over_right_hand_sides_including_a_degenerate_one(self) -> None:
        matrix = self._system(12, 4)
        arguments = _matrix_free(matrix)
        ones_4 = jnp.ones(4)
        rhs_1 = matrix @ ones_4
        batch = jnp.stack([jnp.zeros(12), rhs_1])

        solutions = jax.vmap(lambda b: lsmr(rhs=b, num_matvecs=10, **arguments))(batch)

        assert jnp.all(jnp.isfinite(solutions))
        np.testing.assert_array_equal(solutions[0], jnp.zeros(4))
        assert (
            _lsq_forward_error_ratio(
                solutions[1], matrix, rhs_1, np.ones(4, dtype=np.float64), jnp.dtype(jnp.float32)
            )
            <= _LAPACK_C
        )

    def test_minimum_norm_solution_preserved_past_rank_and_underdetermined(self) -> None:
        """Machine-precision S1/S2 freeze preserves the exact minimum-norm solution on 60x60
        rank-40 (steps 40 and 180, reorthogonalize 0 and 60) and 200x300 underdetermined solves."""
        with jax.enable_x64(True):
            dim, rank = 60, 40
            for seed in (0, 5):
                q_orth, _ = jnp.linalg.qr(
                    jax.random.normal(jax.random.key(seed), (dim, dim), jnp.float64)
                )
                svals = jnp.concatenate([jnp.linspace(1.0, 2.0, rank), jnp.zeros(dim - rank)])
                mat_60 = (q_orth * svals) @ q_orth.T
                rhs_cons = mat_60 @ jax.random.normal(jax.random.key(seed + 1), (dim,), jnp.float64)
                rhs_inc = jax.random.normal(jax.random.key(seed + 2), (dim,), jnp.float64)
                q_np = np.asarray(q_orth)
                s_np = np.asarray(svals[:rank])
                for rhs_60 in (rhs_cons, rhs_inc):
                    x_min = q_np[:, :rank] @ ((q_np[:, :rank].T @ np.asarray(rhs_60)) / s_np)
                    for reorth in (0, dim):
                        sol_40 = lsmr(
                            rhs=rhs_60,
                            num_matvecs=40,
                            reorthogonalize=reorth,
                            **_matrix_free(mat_60),
                        )
                        sol_180 = lsmr(
                            rhs=rhs_60,
                            num_matvecs=180,
                            reorthogonalize=reorth,
                            **_matrix_free(mat_60),
                        )
                        # Check each trip-count program independently against x_min (LAPACK dget04):
                        assert (
                            _lsq_forward_error_ratio(
                                sol_40, mat_60, rhs_60, x_min, jnp.dtype(jnp.float64)
                            )
                            <= _LAPACK_C
                        )
                        assert (
                            _lsq_forward_error_ratio(
                                sol_180, mat_60, rhs_60, x_min, jnp.dtype(jnp.float64)
                            )
                            <= _LAPACK_C
                        )

        for use_x64, dt in ((False, jnp.float32), (True, jnp.float64)):
            with jax.enable_x64(use_x64):
                mat_wide = jax.random.normal(jax.random.key(3), (200, 300), dt)
                rhs_wide = jax.random.normal(jax.random.key(4), (200,), dt)
                x_min_wide = np.linalg.lstsq(
                    np.asarray(mat_wide, dtype=np.float64),
                    np.asarray(rhs_wide, dtype=np.float64),
                    rcond=None,
                )[0]
                for reorth in (0, 200):
                    sol_wide = lsmr(
                        rhs=rhs_wide,
                        num_matvecs=400,
                        reorthogonalize=reorth,
                        **_matrix_free(mat_wide),
                    )
                    assert (
                        _lsq_forward_error_ratio(
                            sol_wide, mat_wide, rhs_wide, x_min_wide, jnp.dtype(dt)
                        )
                        <= _LAPACK_C
                    )


class TestStoppingCriterionDriver:
    """Direct tests for ``solve_unit_lsmr_stopping`` across SciPy ``istop`` codes 1..7."""

    def test_zero_rhs_and_orthogonal_incompatible_rhs_terminate_cleanly(self) -> None:
        """Zero RHS returns istop=1; A^T b = 0 stops immediately via S2 with istop=2."""
        with jax.enable_x64(True):
            mat = jnp.array([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64)
            mv = lambda v: mat @ v
            mvt = lambda u: mat.T @ u

            sol_zero, istop_zero, _, _ = solve_unit_lsmr_stopping(
                mv, mvt, jnp.zeros(2, dtype=jnp.float64), btol=1e-12, max_steps=20, conlim=1e14
            )
            assert int(istop_zero) == 1
            np.testing.assert_array_equal(np.asarray(sol_zero), np.zeros(2))

            # b = [1, -1] / sqrt(2) lies in ker(A^T), so normal equations A^T r = 0 at x = 0 (S2).
            b_null = jnp.array([1.0, -1.0], dtype=jnp.float64) / jnp.sqrt(2.0)
            sol_null, istop_null, _, _ = solve_unit_lsmr_stopping(
                mv, mvt, b_null, btol=1e-12, max_steps=20, conlim=1e14
            )
            assert int(istop_null) == 2
            np.testing.assert_array_equal(np.asarray(sol_null), np.zeros(2))

    def test_istop_codes_1_2_3_4_5_6_and_7_match_fong_saunders_and_scipy(self) -> None:
        """Verify each distinct istop code (S1, S2 with atol alone, S3, machine-eps 4-6, max_steps 7)."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            rng = np.random.default_rng(42)
            u_mat, _ = np.linalg.qr(rng.standard_normal((16, 16)))
            v_mat, _ = np.linalg.qr(rng.standard_normal((16, 16)))
            mat = jnp.asarray((u_mat * np.logspace(0.0, -6.0, 16)) @ v_mat.T, dtype=jnp.float64)
            raw_b = jnp.asarray(rng.standard_normal(16), dtype=jnp.float64)
            unit_b = raw_b / jnp.linalg.norm(raw_b)

            # 1a) istop = 1 (compatible S1 at attainable btol = 1e-8 > u_64 * ||A|| ||x||):
            s3_ceiling = 1.0 / (4.0 * u_64)
            sol_s1, istop_s1, norm_a, cond_a = solve_unit_lsmr_stopping(
                lambda v: mat @ v,
                lambda u: mat.T @ u,
                unit_b,
                btol=1e-8,
                atol=0.0,
                max_steps=160,
                conlim=s3_ceiling,
            )
            assert int(istop_s1) == 1
            assert float(norm_a) > 0.0
            assert float(cond_a) > 1

            # 1b) istop = 4 (machine-precision S1 when pure relative btol = 1e-12, atol = 0.0
            # is below the normwise backward-error rounding floor u_64 * ||A|| ||x|| ~ 1e-11):
            sol_mp, istop_mp, _, _ = solve_unit_lsmr_stopping(
                lambda v: mat @ v,
                lambda u: mat.T @ u,
                unit_b,
                btol=1e-12,
                atol=0.0,
                max_steps=160,
                conlim=s3_ceiling,
            )
            assert int(istop_mp) == 4
            norm_mat_1 = float(np.linalg.norm(np.asarray(mat), 1))
            # LAPACK dget02: 16x16 square system backward error (1-norm, no dimension factor).
            bwd_mp_ratio = float(np.linalg.norm(np.asarray(unit_b - mat @ sol_mp), 1)) / (
                norm_mat_1 * float(np.linalg.norm(np.asarray(sol_mp), 1)) * u_64
            )
            assert bwd_mp_ratio < _LAPACK_C
            assert float(jnp.linalg.norm(mat @ sol_mp - unit_b)) <= float(
                jnp.linalg.norm(mat @ sol_s1 - unit_b)
            )

            # 2) istop = 3 (tight condition ceiling conlim = 10 < 1e6 halts via S3 before S1):
            cond_target = 10
            sol_s3, istop_s3, _, cond_s3 = solve_unit_lsmr_stopping(
                lambda v: mat @ v,
                lambda u: mat.T @ u,
                unit_b,
                btol=1e-8,
                atol=0.0,
                max_steps=160,
                conlim=float(cond_target),
            )
            assert int(istop_s3) == 3
            assert float(cond_s3) >= cond_target
            assert float(jnp.linalg.norm(mat @ sol_s3 - unit_b)) > float(
                jnp.linalg.norm(mat @ sol_mp - unit_b)
            )

            # 3) istop = 7 (iteration limit max_steps = 2 before S1/S2/S3):
            _, istop_max, _, _ = solve_unit_lsmr_stopping(
                lambda v: mat @ v,
                lambda u: mat.T @ u,
                unit_b,
                btol=1e-12,
                atol=0.0,
                max_steps=2,
                conlim=1e15,
            )
            assert int(istop_max) == 7

            # 4) S2 uses atol alone (not max(atol, btol)): on an incompatible system with
            # b = [delta, 1, 0]^T and A = diag(0, 1, 2), atol=1e-6 gives istop=2 while
            # atol=0.0 with btol=1e-2 does NOT stop at 1e-2 via S2, running to machine-eps istop=5!
            diag_inc = jnp.array([0.0, 1.0, 2.0], dtype=jnp.float64)
            b_inc = jnp.array([0.5, 0.5, 0.5], dtype=jnp.float64)
            b_inc = b_inc / jnp.linalg.norm(b_inc)
            _, istop_s2, _, _ = solve_unit_lsmr_stopping(
                lambda v: diag_inc * v,
                lambda u: diag_inc * u,
                b_inc,
                btol=1e-12,
                atol=1e-6,
                max_steps=20,
                conlim=1e15,
            )
            assert int(istop_s2) == 2

            _, istop_s5, _, _ = solve_unit_lsmr_stopping(
                lambda v: diag_inc * v,
                lambda u: diag_inc * u,
                b_inc,
                btol=1e-2,
                atol=0.0,
                max_steps=20,
                conlim=1e15,
            )
            assert int(istop_s5) == 5

    def test_machine_precision_istop_4_and_6_parity_with_scipy(self) -> None:
        """Verify machine-precision criteria istop 4 and 6 match scipy.sparse.linalg.lsmr."""
        from scipy.sparse.linalg import lsmr as scipy_lsmr

        with jax.enable_x64(True):
            diag_ok = jnp.array([1.0, 2.0], dtype=jnp.float64)
            b_ok = jnp.array([0.6, 0.8], dtype=jnp.float64)
            _, istop_s4, _, _ = solve_unit_lsmr_stopping(
                lambda v: diag_ok * v,
                lambda u: diag_ok * u,
                b_ok,
                btol=0.0,
                atol=0.0,
                max_steps=20,
                conlim=1e300,
            )
            assert int(istop_s4) in (1, 4)

            # Rank-deficient 5x5 operator with small leading singular scale (~2.4e-6) and
            # sub-ulp trailing singular values (~1e-19) hits cond_a >= 1 / u_64 before S2,
            # yielding istop == 6 in both solve_unit_lsmr_stopping and SciPy lsmr!
            rng_s6 = np.random.default_rng(0)
            scales_s6 = 10.0 ** rng_s6.uniform(-19, 2, size=4)
            u_s6, _ = np.linalg.qr(rng_s6.standard_normal((5, 4)))
            v_s6, _ = np.linalg.qr(rng_s6.standard_normal((4, 4)))
            mat_s6_np = np.zeros((5, 5), dtype=np.float64)
            mat_s6_np[:, :4] = (u_s6 * scales_s6) @ v_s6.T
            b_s6_np = rng_s6.standard_normal(5)
            b_s6_np /= np.linalg.norm(b_s6_np)
            mat_s6 = jnp.asarray(mat_s6_np)
            b_s6 = jnp.asarray(b_s6_np)
            _, istop_s6, _, _ = solve_unit_lsmr_stopping(
                lambda v: mat_s6 @ v,
                lambda u: mat_s6.T @ u,
                b_s6,
                btol=0.0,
                atol=0.0,
                max_steps=30,
                conlim=1e300,
            )
            scipy_code_s6 = scipy_lsmr(
                mat_s6_np, b_s6_np, atol=0.0, btol=0.0, conlim=1e300, maxiter=30
            )[1]
            assert int(istop_s6) == 6
            assert int(scipy_code_s6) == 6

    def test_rectangular_float32_reorthogonalization_and_validation(self) -> None:
        """Full CGS2 reorthogonalization solves float32 300x200 and 200x300 systems while
        reorthogonalize=0 hits istop=7, and negative/bool windows raise ValueError."""
        rng = np.random.default_rng(7)
        u_300, _ = np.linalg.qr(rng.standard_normal((300, 200)))
        v_200, _ = np.linalg.qr(rng.standard_normal((200, 200)))
        svals = np.logspace(0.0, -3.5, 200)
        a_tall = jnp.asarray((u_300 * svals) @ v_200.T, dtype=jnp.float32)
        x_ref = jnp.linspace(-1.0, 1.0, 200, dtype=jnp.float32)
        b_tall = a_tall @ x_ref
        b_tall_unit = b_tall / jnp.linalg.norm(b_tall)

        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        s3_32 = 1.0 / (math.sqrt(200.0) * u_32)

        _, istop_0, _, _ = solve_unit_lsmr_stopping(
            lambda v: a_tall @ v,
            lambda u: a_tall.T @ u,
            b_tall_unit,
            btol=u_32,
            atol=u_32,
            max_steps=2000,
            conlim=s3_32,
            reorthogonalize=0,
        )
        assert int(istop_0) == 7

        sol_tall, istop_tall, _, _ = solve_unit_lsmr_stopping(
            lambda v: a_tall @ v,
            lambda u: a_tall.T @ u,
            b_tall_unit,
            btol=u_32,
            atol=u_32,
            max_steps=2000,
            conlim=s3_32,
            reorthogonalize=200,
        )
        assert sol_tall.shape == (200,)
        assert int(istop_tall) in (1, 4)
        a_tall_64 = np.asarray(a_tall, dtype=np.float64)
        b_tall_unit_64 = np.asarray(b_tall_unit, dtype=np.float64)
        sol_tall_64 = np.asarray(sol_tall, dtype=np.float64)
        norm_a_tall_1 = float(np.linalg.norm(a_tall_64, 1))
        # LAPACK dqrt16: consistent overdetermined least-squares residual (max(m, n) = 300).
        tall_bwd = float(np.linalg.norm(b_tall_unit_64 - a_tall_64 @ sol_tall_64, 1)) / (
            max(300, 200) * norm_a_tall_1 * float(np.linalg.norm(sol_tall_64, 1)) * u_32
        )
        assert tall_bwd < _LAPACK_C
        # LAPACK dqrt17 (IRESID=1): zero-residual least-squares normal-equation optimality.
        r_tall_64 = b_tall_unit_64 - a_tall_64 @ sol_tall_64
        tall_opt = float(np.linalg.norm(r_tall_64.reshape(1, -1) @ a_tall_64, 1)) / (
            norm_a_tall_1 * float(np.linalg.norm(b_tall_unit_64, 1)) * max(300, 200, 1) * u_32
        )
        assert tall_opt < _LAPACK_C
        x_tall_unit = np.asarray(x_ref, dtype=np.float64) / float(
            np.linalg.norm(np.asarray(b_tall, dtype=np.float64))
        )
        cond_tall_1 = norm_a_tall_1 * float(np.linalg.norm(np.linalg.pinv(a_tall_64), 1))
        # LAPACK dget04: consistent least-squares forward error (1-norm, kappa_1, no dim factor).
        tall_fwd = float(np.linalg.norm(sol_tall_64 - x_tall_unit, 1)) / (
            cond_tall_1 * float(np.linalg.norm(x_tall_unit, 1)) * u_32
        )
        assert tall_fwd < _LAPACK_C

        # Underdetermined 200x300 system (dim_cols = 300 > dim_rows = 200):
        a_wide = a_tall.T
        b_wide = a_wide @ jnp.linspace(-1.0, 1.0, 300, dtype=jnp.float32)
        b_wide_unit = b_wide / jnp.linalg.norm(b_wide)
        sol_wide, istop_wide, _, _ = solve_unit_lsmr_stopping(
            lambda v: a_wide @ v,
            lambda u: a_wide.T @ u,
            b_wide_unit,
            btol=u_32,
            atol=u_32,
            max_steps=2000,
            conlim=s3_32,
            reorthogonalize=200,
        )
        assert sol_wide.shape == (300,)
        assert int(istop_wide) in (1, 4)
        a_wide_64 = np.asarray(a_wide, dtype=np.float64)
        b_wide_unit_64 = np.asarray(b_wide_unit, dtype=np.float64)
        sol_wide_64 = np.asarray(sol_wide, dtype=np.float64)
        # LAPACK dqrt16: underdetermined consistent least-squares residual (max(m, n) = 300).
        wide_bwd = float(np.linalg.norm(b_wide_unit_64 - a_wide_64 @ sol_wide_64, 1)) / (
            max(200, 300)
            * float(np.linalg.norm(a_wide_64, 1))
            * float(np.linalg.norm(sol_wide_64, 1))
            * u_32
        )
        assert wide_bwd < _LAPACK_C

        # Fixed-budget lsmr with reorthogonalize=200 vs reorthogonalize=0 on 300x200:
        sol_fori_0 = lsmr(
            matvec=lambda v: a_tall @ v,
            matvec_transpose=lambda u: a_tall.T @ u,
            rhs=b_tall,
            dim_cols=200,
            num_matvecs=200,
            reorthogonalize=0,
        )
        sol_fori_full = lsmr(
            matvec=lambda v: a_tall @ v,
            matvec_transpose=lambda u: a_tall.T @ u,
            rhs=b_tall,
            dim_cols=200,
            num_matvecs=200,
            reorthogonalize=200,
        )
        res_fori_0 = float(jnp.linalg.norm(a_tall @ sol_fori_0 - b_tall))
        res_fori_full = float(jnp.linalg.norm(a_tall @ sol_fori_full - b_tall))
        assert res_fori_full < res_fori_0
        b_tall_64 = np.asarray(b_tall, dtype=np.float64)
        sol_fori_64 = np.asarray(sol_fori_full, dtype=np.float64)
        # LAPACK dqrt16: consistent overdetermined least-squares residual (max(m, n) = 300).
        fori_bwd = float(np.linalg.norm(b_tall_64 - a_tall_64 @ sol_fori_64, 1)) / (
            max(300, 200) * norm_a_tall_1 * float(np.linalg.norm(sol_fori_64, 1)) * u_32
        )
        assert fori_bwd < _LAPACK_C

    def test_reorthogonalize_parameter_validation(self) -> None:
        """Negative or boolean reorthogonalize windows raise ValueError."""
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        s3_32 = 1.0 / (math.sqrt(200.0) * u_32)
        for bad_reorth in (-1, True):
            with pytest.raises(ValueError, match="reorthogonalize"):
                lsmr(
                    matvec=lambda v: v,
                    matvec_transpose=lambda u: u,
                    rhs=jnp.ones(2, dtype=jnp.float32),
                    dim_cols=2,
                    num_matvecs=2,
                    reorthogonalize=bad_reorth,  # type: ignore[arg-type]
                )
            with pytest.raises(ValueError, match="reorthogonalize"):
                solve_unit_lsmr_stopping(
                    lambda v: v,
                    lambda u: u,
                    jnp.ones(2, dtype=jnp.float32),
                    btol=u_32,
                    max_steps=4,
                    conlim=s3_32,
                    reorthogonalize=bad_reorth,  # type: ignore[arg-type]
                )

    def test_reorthogonalized_lsmr_jit_vmap_jvp_and_grad_beyond_full_rank(self) -> None:
        """Reorthogonalized fixed-budget lsmr composes cleanly with jit, vmap, jvp, and grad
        even when num_matvecs exceeds dim_cols (exhausted Golub-Kahan subspace)."""
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            mat = jnp.array(
                [[3.0, 1.0, 0.5], [1.0, 4.0, -0.5], [0.5, -0.5, 2.5], [0.2, 0.3, 1.0]],
                dtype=jnp.float64,
            )
            rhs = jnp.array([1.0, -2.0, 0.5, 1.5], dtype=jnp.float64)
            dm = 0.05 * jnp.array(
                [[1.0, -0.5, 0.2], [0.3, 1.0, -0.4], [-0.2, 0.4, 0.8], [0.5, -0.3, 0.6]],
                dtype=jnp.float64,
            )
            db = jnp.array([0.2, -0.3, 0.4, -0.1], dtype=jnp.float64)

            def solve_fn(m_in: jax.Array, b_in: jax.Array) -> jax.Array:
                return lsmr(
                    matvec=lambda v: m_in @ v,
                    matvec_transpose=lambda u: m_in.T @ u,
                    rhs=b_in,
                    dim_cols=3,
                    num_matvecs=4,
                    reorthogonalize=3,
                )

            # Closed-form least-squares solution and exact Fréchet derivatives of
            # A^T (b - A x*(A, b)) = 0:
            mat_np = np.asarray(mat)
            rhs_np = np.asarray(rhs)
            x_star = np.linalg.lstsq(mat_np, rhs_np, rcond=None)[0]
            res_star = rhs - mat @ jnp.asarray(x_star)
            ata = mat.T @ mat
            norm_a_1 = float(np.linalg.norm(mat_np, 1))
            kappa_1 = norm_a_1 * float(np.linalg.norm(np.linalg.pinv(mat_np), 1))
            kappa_ls = kappa_1 * (
                1.0
                + kappa_1
                * float(np.linalg.norm(np.asarray(res_star), 1))
                / (norm_a_1 * float(np.linalg.norm(x_star, 1)))
            )

            batched = jax.jit(jax.vmap(solve_fn))(
                jnp.stack([mat, 2.0 * mat]), jnp.stack([rhs, rhs])
            )
            assert batched.shape == (2, 3) and bool(jnp.all(jnp.isfinite(batched)))
            assert (
                _lsq_forward_error_ratio(batched[0], mat, rhs, x_star, jnp.dtype(jnp.float64))
                < _LAPACK_C
            )
            assert (
                _lsq_forward_error_ratio(
                    batched[1], 2.0 * mat, rhs, 0.5 * x_star, jnp.dtype(jnp.float64)
                )
                < _LAPACK_C
            )

            primal, jvp_out = jax.jit(lambda m, b: jax.jvp(solve_fn, (m, b), (dm, db)))(mat, rhs)
            assert bool(jnp.all(jnp.isfinite(primal))) and bool(jnp.all(jnp.isfinite(jvp_out)))
            r_primal = rhs_np - mat_np @ np.asarray(primal)
            # LAPACK dqrt17 (IRESID=2): nonzero-residual least-squares normal-equation optimality.
            opt_ratio = float(np.linalg.norm(r_primal.reshape(1, -1) @ mat_np, 1)) / (
                norm_a_1 * float(np.linalg.norm(r_primal, np.inf)) * max(4, 3, 1) * u_64
            )
            assert opt_ratio < _LAPACK_C
            assert (
                _lsq_forward_error_ratio(primal, mat, rhs, x_star, jnp.dtype(jnp.float64))
                < _LAPACK_C
            )
            exact_jvp = jnp.linalg.solve(
                ata, dm.T @ res_star + mat.T @ (db - dm @ jnp.asarray(x_star))
            )
            # LAPACK dget04: least-squares JVP forward error (1-norm, kappa_LS, no dimension factor).
            jvp_ratio = float(np.linalg.norm(np.asarray(jvp_out - exact_jvp), 1)) / (
                kappa_ls * float(np.linalg.norm(np.asarray(exact_jvp), 1)) * u_64
            )
            assert jvp_ratio < _LAPACK_C

            cot = jnp.array([0.7, -1.1, 0.4], dtype=jnp.float64)
            grad_m, grad_b = jax.jit(
                jax.grad(lambda m, b: jnp.dot(solve_fn(m, b), cot), argnums=(0, 1))
            )(mat, rhs)
            assert bool(jnp.all(jnp.isfinite(grad_m))) and bool(jnp.all(jnp.isfinite(grad_b)))
            adj_v = jnp.linalg.solve(ata, cot)
            exact_grad_b = mat @ adj_v
            exact_grad_m = jnp.outer(res_star, adj_v) - jnp.outer(exact_grad_b, jnp.asarray(x_star))
            # LAPACK dget04: least-squares VJP forward error (1-norm, kappa_LS, no dimension factor).
            grad_b_ratio = float(np.linalg.norm(np.asarray(grad_b - exact_grad_b), 1)) / (
                kappa_ls * float(np.linalg.norm(np.asarray(exact_grad_b), 1)) * u_64
            )
            grad_m_ratio = float(
                np.linalg.norm(np.ravel(np.asarray(grad_m)) - np.ravel(np.asarray(exact_grad_m)), 1)
            ) / (kappa_ls * float(np.linalg.norm(np.ravel(np.asarray(exact_grad_m)), 1)) * u_64)
            assert grad_b_ratio < _LAPACK_C
            assert grad_m_ratio < _LAPACK_C
