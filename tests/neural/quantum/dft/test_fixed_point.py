"""Tests for the pure-JAX Anderson-accelerated fixed-point solver.

Validates convergence on a stiff scalar map, the exact implicit-function-theorem
gradient through :func:`anderson_fixed_point`, and robust convergence of the
water/LDA Kohn-Sham density where plain Roothaan iteration diverges.
"""

from __future__ import annotations

import functools
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.solver import Status
from substrax.testing import TraceCounter
from tests.core.solver._import_isolation import assert_allowed_imports
from tests.unrolled_differentiation_support import unrolled_fd_defect_check

import opifex.neural.quantum.dft._fixed_point as fp_mod
from opifex.core.quantum.molecular_system import MolecularSystem
from opifex.core.solver import (
    dense_tangent_solve,
    ForwardMode,
    gmres_tangent_solve,
    ImplicitAdjoint,
    lsmr_tangent_solve,
    RecursiveCheckpointAdjoint,
)
from opifex.neural.quantum.dft._energy import _density_from_fock, _scf_step
from opifex.neural.quantum.dft._fixed_point import (
    anderson_fixed_point,
    AndersonAcceleration,
)
from opifex.neural.quantum.dft.grid import build_molecular_grid_traceable
from opifex.neural.quantum.dft.scf import SCFSolver


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


def test_converges_scalar_fixed_point() -> None:
    """Recovers the cos fixed point ``x = cos(x)`` to high precision."""
    with jax.enable_x64(True):
        solver = AndersonAcceleration(rtol=1e-12, atol=1e-12, history_size=5)
        solution = anderson_fixed_point(
            lambda x, _: jnp.cos(x), solver, jnp.array(0.0), max_steps=64
        )
    assert float(solution.value) == pytest.approx(0.7390851332151607, abs=1e-9)


def test_converges_oscillatory_map() -> None:
    """Anderson stabilises an oscillatory map ``f(x) = sqrt(2) cos(x)``.

    The derivative at the fixed point has magnitude ``> 0`` and the iteration
    spirals; Anderson mixing damps the oscillation to convergence.
    """
    with jax.enable_x64(True):

        def stiff(x: jax.Array, _: None) -> jax.Array:
            return jnp.sqrt(2.0) * jnp.cos(x)

        solver = AndersonAcceleration(rtol=1e-10, atol=1e-10, history_size=6)
        solution = anderson_fixed_point(stiff, solver, jnp.array(0.5), max_steps=64)
        residual = float(jnp.abs(stiff(solution.value, None) - solution.value))
    assert residual < 1e-9


def test_implicit_gradient_is_exact() -> None:
    r"""IFT gradient through Anderson matches the analytic ``dy*/dtheta``.

    For ``f(y, theta) = 0.5 y + theta`` the fixed point is ``y* = 2 theta`` so
    ``dy*/dtheta = 2``, independent of the forward solver. Confirms that using
    Anderson as the forward iterator leaves the ``jax.lax.custom_root`` +
    ``dense_tangent_solve`` implicit gradient exact.
    """
    with jax.enable_x64(True):

        def solve(theta: jax.Array) -> jax.Array:
            solver = AndersonAcceleration(rtol=1e-12, atol=1e-12, history_size=4)
            return anderson_fixed_point(
                lambda y, t: 0.5 * y + t, solver, jnp.array(0.0), args=theta, max_steps=64
            ).value

        value = solve(jnp.array(1.5))
        gradient = jax.grad(solve)(jnp.array(1.5))
    assert float(value) == pytest.approx(3.0, abs=1e-9)
    assert float(gradient) == pytest.approx(2.0, abs=1e-9)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_nonlinear_contraction_banach_step_bound_and_analytic_ift(dtype: jnp.dtype) -> None:
    r"""Verify nonlinear contraction fixed point against the stopping-rule Banach bound and IFT.

    For ``g(x, s) = M x + 0.1 * sin(x - c) + (I - M) c + s`` with ``c = theta / 1.1`` and
    non-symmetric ``||M||_2 <= 0.35``, ``g(., 0)`` is a global Banach contraction with
    Lipschitz constant ``L = ||M||_2 + 0.1 < 0.45 < 1`` and unique fixed point ``x*(0) = c``.

    Under the default supremum norm ``AndersonAcceleration.norm = _max_norm``, a solve
    returning ``Status.SUCCESS`` keeps the iterate ``y = sol.value`` satisfying
    ``max_i |g_i(y) - y_i| / (atol + rtol * max(|g_i(y)|, |y_i|)) < 1``. Since
    ``|g_i(y)| <= |y_i| + |g_i(y) - y_i|``, componentwise algebra gives
    ``||g(y) - y||_2 <= (sqrt(d) * atol + rtol * ||y||_2) / (1 - rtol)``, and Banach's
    contraction inequality ``||y - x*||_2 <= ||g(y) - y||_2 / (1 - L)`` with
    ``||y||_2 <= ||x*||_2 + ||y - x*||_2`` yields the non-vacuous a-priori bound
    ``||y - x*||_2 <= (sqrt(d) * atol + rtol * ||x*||_2) / ((1 - L)(1 - rtol) - rtol)``
    (plus working-precision evaluation rounding of ``g``). At ``s = 0`` the exact IFT
    Jacobian is ``dx*/ds = (I - J)^{-1} = (0.9 * I - M)^{-1}``.
    """

    enable_x64 = dtype == jnp.float64
    with jax.enable_x64(enable_x64):
        mat_m = jnp.array(
            [
                [0.20, -0.08, 0.04, 0.02],
                [0.10, -0.15, 0.05, -0.03],
                [-0.04, 0.09, 0.18, 0.06],
                [0.03, -0.02, -0.07, -0.12],
            ],
            dtype=dtype,
        )
        theta = jnp.array([1.3, -2.1, 0.7, -3.4], dtype=dtype)
        c_star = theta / jnp.asarray(1.1, dtype=dtype)
        eye = jnp.eye(4, dtype=dtype)
        s_zero = jnp.zeros(4, dtype=dtype)

        with jax.enable_x64(True):
            m_64 = np.asarray(mat_m, dtype=np.float64)
            mod_g = float(np.linalg.svd(m_64, compute_uv=False)[0]) + 0.1
            assert 2 * mod_g < 1
            a_ift_64 = 0.9 * np.eye(4, dtype=np.float64) - m_64
            norm_jf_1 = float(np.linalg.norm(a_ift_64, 1))
            cond_jf_1 = float(np.linalg.cond(a_ift_64, 1))
            exact_ift_64 = np.linalg.inv(a_ift_64)
            exact_ift_norm_1 = float(np.linalg.norm(np.ravel(exact_ift_64), 1))
            c_star_64 = np.asarray(c_star, dtype=np.float64)
            c_star_norm_1 = float(np.linalg.norm(c_star_64, 1))

        u_round = 0.5 * float(jnp.finfo(dtype).eps)
        anderson = AndersonAcceleration(rtol=4.0 * u_round, atol=4.0 * u_round, history_size=5)
        assert anderson.norm is fp_mod._max_norm

        def g_map(x: jax.Array, s_in: jax.Array) -> jax.Array:
            return (
                mat_m @ x
                + jnp.asarray(0.1, dtype=dtype) * jnp.sin(x - c_star)
                + (eye - mat_m) @ c_star
                + s_in
            )

        tangent_solvers = (
            dense_tangent_solve,
            functools.partial(lsmr_tangent_solve, rtol=4.0 * u_round),
            functools.partial(gmres_tangent_solve, rtol=4.0 * u_round),
        )
        for t_solver in tangent_solvers:
            sol = anderson_fixed_point(
                g_map,
                anderson,
                jnp.zeros(4, dtype=dtype),
                args=s_zero,
                max_steps=64,
                adjoint=ImplicitAdjoint(linear_solver=t_solver),
            )
            assert int(sol.status) == int(Status.SUCCESS)
            res_fp_64 = np.asarray(g_map(sol.value, s_zero) - sol.value, dtype=np.float64)
            sol_64 = np.asarray(sol.value, dtype=np.float64)
            # LAPACK dget02: square fixed-point residual backward error (1-norm, no dimension factor).
            bwd_fp = float(np.linalg.norm(res_fp_64, 1)) / (
                norm_jf_1 * float(np.linalg.norm(sol_64, 1)) * u_round
            )
            assert bwd_fp < _LAPACK_C

            # LAPACK dget04: square fixed-point forward error (1-norm, kappa_1, no dimension factor).
            fwd_fp = float(np.linalg.norm(sol_64 - c_star_64, 1)) / (
                cond_jf_1 * c_star_norm_1 * u_round
            )
            assert fwd_fp < _LAPACK_C

            jac_rev = jax.jacrev(
                lambda s_arg, ts=t_solver: (
                    anderson_fixed_point(
                        g_map,
                        anderson,
                        jnp.zeros(4, dtype=dtype),
                        args=s_arg,
                        max_steps=64,
                        adjoint=ImplicitAdjoint(linear_solver=ts),
                    ).value
                )
            )(s_zero)
            ift_err_1 = float(
                np.linalg.norm(
                    np.ravel(np.asarray(jac_rev, dtype=np.float64)) - np.ravel(exact_ift_64), 1
                )
            )
            # LAPACK dget04: implicit Jacobian forward error (1-norm, kappa_1, no dimension factor).
            ift_ratio = ift_err_1 / (cond_jf_1 * exact_ift_norm_1 * u_round)
            assert ift_ratio < _LAPACK_C


def test_mixing_coefficients_sum_to_one() -> None:
    """The Pulay/DIIS coefficients are an affine combination (sum to one)."""
    with jax.enable_x64(True):
        solver = AndersonAcceleration(rtol=1e-10, atol=1e-10, history_size=4)
        residuals = jnp.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.0, 0.0]], dtype=jnp.float64)
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        coefficients = solver._mixing_coefficients(residuals, jnp.array(3))
        # Normalized affine weights satisfy sum_i c_i(R) == 1 identically, so the mixed condition
        # over R is kappa = max(1, 0) = 1.0 (Gohberg & Koltracht 1993, Eq. 2.7; Beltrán, Noferini &
        # Vannieuwenhoven 2024, Theorem 5.11). The sum is identically 1, so it has no sensitivity
        # to any input: kappa = max(1, 0) = 1.
        cond_sum_1 = 1.0
        sum_ratio = abs(float(jnp.sum(coefficients)) - 1.0) / (cond_sum_1 * 1.0 * u_64)
        assert sum_ratio < _LAPACK_C
        # The unfilled fourth slot is masked to exact zero.
        assert float(coefficients[3]) == 0.0


def test_is_jit_and_vmap_compatible() -> None:
    """The full solve jits and vmaps over a batch of fixed-point problems in one trace."""
    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        solver_vmap = AndersonAcceleration(rtol=4.0 * u_64, atol=4.0 * u_64, history_size=4)

        def solve(theta: jax.Array) -> jax.Array:
            return anderson_fixed_point(
                lambda y, t: 0.5 * y + t, solver_vmap, jnp.array(0.0), args=theta, max_steps=64
            ).value

        thetas = jnp.array([1.0, 2.0, 3.0])
        counter = TraceCounter()
        jitted_vmap = jax.jit(counter.wrap(jax.vmap(solve)))
        with counter.expect(new_traces=1):
            batched = jitted_vmap(thetas)
        with counter.expect(new_traces=0):
            batched_shifted = jitted_vmap(thetas + 0.5)
        expected_b = np.asarray(2.0 * thetas)
        expected_bs = np.asarray(2.0 * (thetas + 0.5))
        kappa_half = 2.0
        # LAPACK dget04: scalar contraction forward error (1-norm, kappa_1 = 2).
        b_ratio = float(np.linalg.norm(np.asarray(batched) - expected_b, 1)) / (
            kappa_half * float(np.linalg.norm(expected_b, 1)) * u_64
        )
        bs_ratio = float(np.linalg.norm(np.asarray(batched_shifted) - expected_bs, 1)) / (
            kappa_half * float(np.linalg.norm(expected_bs, 1)) * u_64
        )
        assert b_ratio < _LAPACK_C
        assert bs_ratio < _LAPACK_C


def test_nested_vmap_second_order_ad_and_nnx_bilevel() -> None:
    """Nested vmap(vmap), jvp(grad), and @nnx.jit bi-level training compose across tangent solvers."""

    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        solver_64 = AndersonAcceleration(rtol=4.0 * u_64, atol=4.0 * u_64, history_size=4)
        grid_th = jnp.array([[0.5, 1.0, 1.5], [-0.5, -1.0, 2.0]], dtype=jnp.float64)
        expected_grid = np.ravel(np.asarray(2.0 * grid_th))
        for t_solver in (
            dense_tangent_solve,
            functools.partial(lsmr_tangent_solve, rtol=4.0 * u_64),
            functools.partial(gmres_tangent_solve, rtol=4.0 * u_64),
        ):
            nested_out = jax.jit(
                jax.vmap(
                    jax.vmap(
                        lambda th, ts=t_solver: (
                            anderson_fixed_point(
                                lambda y, t: 0.5 * y + t,
                                solver_64,
                                jnp.zeros_like(th),
                                args=th,
                                max_steps=32,
                                adjoint=ImplicitAdjoint(linear_solver=ts),
                            ).value
                        )
                    )
                )
            )(grid_th)
            # LAPACK dget04: nested vmap scaled-identity 0.5*I forward error (1-norm, kappa_1 = 1).
            nested_ratio = float(
                np.linalg.norm(np.ravel(np.asarray(nested_out)) - expected_grid, 1)
            ) / (float(np.linalg.norm(expected_grid, 1)) * u_64)
            assert nested_ratio < _LAPACK_C

            def quad_root_loss(th: jax.Array, ts=t_solver) -> jax.Array:
                ystar = anderson_fixed_point(
                    lambda y, t: 0.5 * y + t,
                    solver_64,
                    jnp.zeros_like(th),
                    args=th,
                    max_steps=32,
                    adjoint=ImplicitAdjoint(linear_solver=ts),
                ).value
                return 0.5 * jnp.sum(ystar * ystar)

            th0 = jnp.array([1.2, -0.8], dtype=jnp.float64)
            v0 = jnp.array([0.3, -0.5], dtype=jnp.float64)
            # y* = 2 * th => 0.5 * ||y*||^2 = 2 * ||th||^2 => grad = 4 * th, HVP = 4 * v
            g_val, hvp_val = jax.jvp(jax.grad(quad_root_loss), (th0,), (v0,))
            ref_g = np.asarray(4.0 * th0)
            ref_hvp = np.asarray(4.0 * v0)
            # LAPACK dget04: 1st/2nd-order implicit tangent on 0.5*I (1-norm, kappa_1 = 1).
            g_ratio = float(np.linalg.norm(np.asarray(g_val) - ref_g, 1)) / (
                float(np.linalg.norm(ref_g, 1)) * u_64
            )
            hvp_ratio = float(np.linalg.norm(np.asarray(hvp_val) - ref_hvp, 1)) / (
                float(np.linalg.norm(ref_hvp, 1)) * u_64
            )
            assert g_ratio < _LAPACK_C
            assert hvp_ratio < _LAPACK_C

    # @nnx.jit + nnx.value_and_grad bi-level training through anderson_fixed_point
    net = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    solver_32 = AndersonAcceleration(rtol=1e-6, atol=1e-6, history_size=4)
    x_feat = jnp.array([1.0, -0.5], dtype=jnp.float32)
    target_fp = jnp.array([2.0, -1.0], dtype=jnp.float32)

    @nnx.jit
    def fp_grad_norm(model: nnx.Linear) -> jax.Array:
        def loss_fn(m: nnx.Linear) -> jax.Array:
            shift = m(x_feat)
            fp = anderson_fixed_point(
                lambda y, s: 0.4 * y + s,
                solver_32,
                jnp.zeros(2, dtype=jnp.float32),
                args=shift,
                max_steps=32,
            ).value
            return jnp.sum((fp - target_fp) ** 2)

        _, grads = nnx.value_and_grad(loss_fn)(model)
        return jnp.linalg.norm(grads["kernel"][...])

    gnorm = fp_grad_norm(net)
    assert bool(jnp.isfinite(gnorm)) and float(gnorm) > 0.0


def test_fixed_point_import_isolation_and_status_codes() -> None:
    """_fixed_point imports only declared JAX/Flax/Opifex foundations and emits Status codes."""

    assert_allowed_imports(
        fp_mod,
        {
            "__future__",
            "collections",
            "dataclasses",
            "flax",
            "jax",
            "jaxtyping",
            "math",
            "opifex",
            "substrax",
            "typing",
        },
    )

    solver = AndersonAcceleration(rtol=1e-10, atol=1e-10, history_size=4)
    starved = anderson_fixed_point(
        lambda x, _: jnp.cos(x), solver, jnp.array(0.0, dtype=jnp.float32), max_steps=1
    )
    assert int(starved.status) == int(Status.MAX_ITERS)
    assert not bool(starved.is_converged)

    nonfinite = anderson_fixed_point(
        lambda x, _: x * jnp.nan, solver, jnp.array(1.0, dtype=jnp.float32), max_steps=4
    )
    assert int(nonfinite.status) == int(Status.NONFINITE)

    with pytest.raises(ValueError, match="max_steps"):
        anderson_fixed_point(lambda x, _: x, solver, jnp.array(0.0), max_steps=0)


def test_exact_fixed_point_atol_zero_unconverged_ift_and_gmres_pytree() -> None:
    """Exact fixed points avoid 0/0 Gram NaNs, atol=0 converges at y*=0, unconverged solves
    poison forward/reverse tangents, and gmres_tangent_solve handles PyTrees, dim>128, and vmap."""

    # 1) Starting directly at the exact fixed point y0 = 2 * theta (residual == 0, scale == 0)
    def solve_at_root(theta: jax.Array) -> jax.Array:
        solver = AndersonAcceleration(rtol=1e-10, atol=1e-10, history_size=4)
        return anderson_fixed_point(
            lambda y, t: 0.5 * y + t,
            solver,
            2.0 * theta,
            args=theta,
            max_steps=16,
        ).value

    u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
    theta0 = jnp.array(1.5, dtype=jnp.float32)
    assert float(solve_at_root(theta0)) == 3.0
    # Scalar Jacobian 0.5 and RHS 1.0 are exact powers of two: 1.0 / 0.5 == 2.0 exact in IEEE-754.
    assert float(jax.grad(solve_at_root)(theta0)) == 2.0
    assert float(jax.jacfwd(solve_at_root)(theta0)) == 2.0

    # 2) atol == 0.0 converging to y* = 0.0
    zero_solver = AndersonAcceleration(rtol=1e-6, atol=0.0, history_size=4)
    zero_sol = anderson_fixed_point(
        lambda y, _: jnp.zeros_like(y),
        zero_solver,
        jnp.array([1.0, -2.0], dtype=jnp.float32),
        max_steps=8,
    )
    assert int(zero_sol.status) == int(Status.SUCCESS)
    np.testing.assert_array_equal(np.asarray(zero_sol.value), np.zeros(2, dtype=np.float32))

    # 3) Unconverged solve (MAX_ITERS): finite primal, NaN forward and reverse tangents
    def starved_solve(theta: jax.Array) -> jax.Array:
        solver = AndersonAcceleration(rtol=1e-10, atol=1e-10, history_size=4)
        return anderson_fixed_point(
            lambda y, t: jnp.cos(y) + 0.2 * t,
            solver,
            jnp.array(0.0, dtype=jnp.float32),
            args=theta,
            max_steps=1,
        ).value

    assert bool(jnp.isfinite(starved_solve(jnp.float32(0.5))))
    assert bool(jnp.isnan(jax.grad(starved_solve)(jnp.float32(0.5))))
    assert bool(jnp.isnan(jax.jacfwd(starved_solve)(jnp.float32(0.5))))

    # 4) gmres_tangent_solve on PyTree rhs, size=160 (> 128), and vmap mixed zero/non-zero/NaN
    rhs_tree = {
        "a": jnp.array([2.0, -4.0], dtype=jnp.float32),
        "b": jnp.array([6.0], dtype=jnp.float32),
    }
    sol_tree = gmres_tangent_solve(lambda t: jax.tree.map(lambda x: 2.0 * x, t), rhs_tree)
    expected_a = np.array([1.0, -2.0], dtype=np.float64)
    sol_tree_vec = np.asarray(jnp.concatenate([sol_tree["a"], sol_tree["b"]]), dtype=np.float64)
    expected_tree_vec = np.array([1.0, -2.0, 3.0], dtype=np.float64)
    # LAPACK dget04: scaled-identity PyTree square solve forward error (1-norm, kappa_1 = 1).
    tree_ratio = float(np.linalg.norm(sol_tree_vec - expected_tree_vec, 1)) / (
        float(np.linalg.norm(expected_tree_vec, 1)) * u_32
    )
    assert tree_ratio < _LAPACK_C

    diag_160 = jnp.linspace(1.0, 5.0, 160, dtype=jnp.float32)
    b_160 = jnp.ones(160, dtype=jnp.float32)
    x_160 = gmres_tangent_solve(lambda v: diag_160 * v, b_160)
    expected_160 = 1.0 / np.asarray(diag_160, dtype=np.float64)
    cond_160_1 = float(np.max(diag_160) / np.min(diag_160))
    # LAPACK dget04: diagonal square solve forward error (1-norm, kappa_1 = 5, no dimension factor).
    ratio_160 = float(np.linalg.norm(np.asarray(x_160, dtype=np.float64) - expected_160, 1)) / (
        cond_160_1 * float(np.linalg.norm(expected_160, 1)) * u_32
    )
    assert ratio_160 < _LAPACK_C

    batch_rhs = jnp.array(
        [[0.0, 0.0], [3.0, -6.0], [jnp.nan, 1.0]],
        dtype=jnp.float32,
    )
    vmapped_sol = jax.vmap(lambda b: gmres_tangent_solve(lambda v: 3.0 * v, b))(batch_rhs)
    assert jnp.array_equal(vmapped_sol[0], jnp.zeros(2, dtype=jnp.float32))
    # LAPACK dget04: scaled-identity square solve forward error (1-norm, kappa_1 = 1).
    vmap_ratio = float(
        np.linalg.norm(np.asarray(vmapped_sol[1], dtype=np.float64) - expected_a, 1)
    ) / (float(np.linalg.norm(expected_a, 1)) * u_32)
    assert vmap_ratio < _LAPACK_C
    assert bool(jnp.all(jnp.isnan(vmapped_sol[2])))


@pytest.mark.slow
def test_converges_water_lda_density() -> None:
    """Anderson converges the water/LDA SCF density that plain Roothaan cannot.

    Plain Roothaan iteration stalls at a density residual of ~0.9 for water/LDA;
    Anderson drives it below 1e-9 in a few iterations.
    """

    with jax.enable_x64(True):
        positions = jnp.array([[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]])
        system = MolecularSystem(
            atomic_numbers=jnp.array([8, 1, 1]), positions=positions, basis_set="sto-3g"
        )
        grid = build_molecular_grid_traceable(system, n_radial=8, n_theta=6, n_phi=8)
        solver_obj = SCFSolver(system, grid_template=grid)
        integrals = solver_obj._integrals(positions)
        functional = solver_obj._functional
        n_occupied = solver_obj._n_occupied

        initial = _density_from_fock(
            integrals.core_hamiltonian, integrals.orthogonaliser, n_occupied
        )[0]
        anderson = AndersonAcceleration(rtol=1e-10, atol=1e-10, history_size=6)
        solution = anderson_fixed_point(
            lambda density, _: _scf_step(density, integrals, functional, n_occupied, None),
            anderson,
            initial,
            max_steps=100,
        )
        converged = solution.value
        residual = jnp.max(
            jnp.abs(_scf_step(converged, integrals, functional, n_occupied, None) - converged)
        )
    assert float(residual) < 1e-9


class TestTheMixingSolveAtDefaultPrecision:
    """The Tikhonov scale has to be measured in the arithmetic that runs.

    Every test above enables x64, so the default-precision path was never exercised.
    In float32 the residuals of a converging SCF reach the arithmetic's own noise floor
    (~1e-7) while the tolerance is still unmet, and the Gram matrix of near-identical
    noise vectors is numerically singular: a stabiliser too small to perturb it leaves
    the mixing solve to return non-finite coefficients.
    """

    @staticmethod
    def _rank_deficient_history(dtype: jnp.dtype) -> jax.Array:
        """Six residuals differing only at the last representable digit."""
        base = jnp.linspace(0.1, 0.9, 16).astype(dtype)
        noise = jnp.finfo(dtype).eps * jnp.arange(1, 7, dtype=dtype)[:, None]
        return (base[None, :] * (1.0 + noise)).astype(dtype)

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_coefficients_stay_finite_on_a_rank_deficient_history(self, dtype: jnp.dtype) -> None:
        with jax.enable_x64(True):
            solver = AndersonAcceleration(rtol=1e-8, atol=1e-8, history_size=6)
            residuals = self._rank_deficient_history(dtype)

            coefficients = solver._mixing_coefficients(residuals, jnp.array(6))
            assert bool(jnp.all(jnp.isfinite(coefficients)))
            # Normalized affine weights satisfy sum_i c_i(R) == 1 identically, so mixed condition
            # over R is kappa = max(1, 0) = 1.0 (Gohberg & Koltracht 1993, Eq. 2.7; Beltrán,
            # Noferini & Vannieuwenhoven 2024, Theorem 5.11). The sum is identically 1, so it has
            # no sensitivity to any input: kappa = max(1, 0) = 1.
            kappa_sum_1 = 1.0
            u_dt = 0.5 * float(jnp.finfo(dtype).eps)
            sum_rd_ratio = abs(float(np.asarray(jnp.sum(coefficients), dtype=np.float64)) - 1.0) / (
                kappa_sum_1 * 1.0 * u_dt
            )
            assert sum_rd_ratio < _LAPACK_C

    def test_the_scale_comes_from_the_residuals_not_the_empty_slots(self) -> None:
        # Unfilled slots are masked into the Gram as the identity, whose entries are 1
        # while a converging residual's are ~1e-12. A scale taken from the padded trace
        # therefore regularises by many times the data while the history fills.
        #
        # The two residuals are orthogonal with very different norms, so the exact
        # regularized coefficients are (1 / (a + reg), 1 / (b + reg)) normalized.
        with jax.enable_x64(True):
            u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
            solver = AndersonAcceleration(rtol=1e-8, atol=1e-8, history_size=6)
            residuals = jnp.zeros((6, 4), jnp.float64)
            residuals = residuals.at[0, 0].set(1e-6).at[1, 1].set(1e-7)

            coefficients = solver._mixing_coefficients(residuals, jnp.array(2))
            with localcontext() as ctx:
                ctx.prec = 60
                d_a = Decimal(float(residuals[0, 0])) ** 2
                d_b = Decimal(float(residuals[1, 1])) ** 2
                d_eps = Decimal(float(jnp.finfo(jnp.float64).eps))
                d_reg = d_eps.sqrt() * Decimal("0.5") * (d_a + d_b)
                d_w0 = Decimal(1) / (d_a + d_reg)
                d_w1 = Decimal(1) / (d_b + d_reg)
                c_ex = np.array(
                    [float(d_w0 / (d_w0 + d_w1)), float(d_w1 / (d_w0 + d_w1))],
                    dtype=np.float64,
                )
                cond_gram_1 = float((d_a + d_reg) / (d_b + d_reg))
            # LAPACK dget04: 2x2 diagonal regularized Gram forward error (1-norm, ||c_ex||_1 = 1).
            scale_ratio = float(
                np.linalg.norm(np.asarray(coefficients[:2], dtype=np.float64) - c_ex, 1)
            ) / (cond_gram_1 * 1.0 * u_64)
            assert scale_ratio < _LAPACK_C
            assert jnp.array_equal(coefficients[2:], jnp.zeros(4, dtype=jnp.float64))

    def test_an_oscillatory_map_converges_without_x64(self) -> None:
        # x = sqrt(2) cos(x), whose root is 0.8900586117066737 to float64 precision
        # (Brent, residual 4e-16). At default precision the old fixed stabiliser left
        # this solve returning NaN after nine steps.
        def stiff(x: jax.Array, _: None) -> jax.Array:
            return jnp.sqrt(2.0) * jnp.cos(x)

        solver = AndersonAcceleration(rtol=1e-5, atol=1e-6, history_size=5)

        solution = anderson_fixed_point(stiff, solver, jnp.array(0.0, jnp.float32), max_steps=128)
        residual = float(jnp.abs(stiff(solution.value, None) - solution.value))

        assert float(solution.value) == pytest.approx(0.8900586117066737, abs=1e-5)
        assert residual < 1e-5

    def test_the_scf_density_converges_without_x64(self) -> None:
        # The default-precision H2 solve: the Fock build itself is accurate to seven
        # digits in float32, so a non-finite energy can only come from the mixing.

        bohr_per_angstrom = 1.0 / 0.52917721067
        system = MolecularSystem(
            atomic_numbers=jnp.array([1, 1]),
            positions=jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74 * bohr_per_angstrom]]),
            basis_set="sto-3g",
        )

        result = SCFSolver(system, convergence_tolerance=1e-6).solve()

        assert bool(jnp.isfinite(result.total_energy))
        assert float(result.total_energy) == pytest.approx(-1.1212060, abs=1e-4)


def test_the_adjoint_defaults_to_implicit_with_a_dense_tangent_solve() -> None:
    """With no adjoint, the fixed point is differentiated implicitly, as optimistix's default."""
    with jax.enable_x64(True):
        solver = AndersonAcceleration(rtol=1e-12, atol=1e-12, history_size=5)

        def implicit(theta: jax.Array, adjoint: ImplicitAdjoint | None) -> jax.Array:
            return anderson_fixed_point(
                lambda y, t: 0.5 * y + t, solver, jnp.zeros(2), args=theta, adjoint=adjoint
            ).value

        theta = jnp.array([0.3, -0.7])
        default = jax.jacrev(lambda t: implicit(t, None))(theta)
        explicit = jax.jacrev(
            lambda t: implicit(t, ImplicitAdjoint(linear_solver=dense_tangent_solve))
        )(theta)
    np.testing.assert_array_equal(np.asarray(default), np.asarray(explicit))


def test_recursive_checkpoint_differentiates_the_executed_iterations() -> None:
    """RecursiveCheckpointAdjoint gives the reverse-mode derivative of the executed Anderson
    iterations, checked by finite differences of that map, and refuses forward mode."""
    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        mat_m = jnp.array([[0.20, -0.08], [0.10, -0.15]])
        solver = AndersonAcceleration(rtol=1e-10, atol=1e-10, history_size=3)

        def executed(theta: jax.Array) -> jax.Array:
            return anderson_fixed_point(
                lambda y, t: mat_m @ y + 0.1 * jnp.sin(y) + t,
                solver,
                jnp.zeros(2),
                args=theta,
                max_steps=40,
                adjoint=RecursiveCheckpointAdjoint(),
            ).value

        theta = jnp.array([0.6, -0.4])
        jac_rev = jax.jit(jax.jacrev(executed))(theta)
        assert bool(jnp.all(jnp.isfinite(jac_rev)))
        assert unrolled_fd_defect_check(executed, theta, jac_rev, u_64) < _LAPACK_C
        with pytest.raises(TypeError, match="custom_vjp"):
            jax.jacfwd(executed)(theta)


def test_an_ode_adjoint_is_refused() -> None:
    """Only ImplicitAdjoint and RecursiveCheckpointAdjoint differentiate a fixed point."""
    solver = AndersonAcceleration(rtol=1e-6, atol=1e-6)
    with pytest.raises(TypeError, match="ImplicitAdjoint or RecursiveCheckpointAdjoint"):
        anderson_fixed_point(
            lambda y, _: 0.5 * y,
            solver,
            jnp.ones(2),
            adjoint=ForwardMode(),  # pyright: ignore[reportArgumentType]
        )
