"""Tests for tableau-driven IMEX-ARK solvers in ``opifex.solvers.imex_ark``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import is_successful, Status

from opifex.solvers.imex_ark import (
    _ARS343_TABLEAU,
    _KENCARP3_TABLEAU,
    _KENCARP4_TABLEAU,
    _SIL3_TABLEAU,
    ARS343,
    ImexArkTableau,
    KenCarp3,
    KenCarp4,
    SIL3,
    solve_imex_ode,
)


def _tableau_matrices(
    tab: ImexArkTableau,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack a compact ImexArkTableau into dense float64 ``(Ae, Ai, be, bi, c)``."""
    s = len(tab.c_nodes)
    ae = np.zeros((s, s), dtype=np.float64)
    ai = np.zeros((s, s), dtype=np.float64)
    for i in range(s):
        for j, val in enumerate(tab.a_explicit[i]):
            ae[i, j] = val
        for j, val in enumerate(tab.a_implicit[i]):
            ai[i, j] = val
        ai[i, i] = tab.diag_implicit[i]
    return (
        ae,
        ai,
        np.asarray(tab.b_explicit, dtype=np.float64),
        np.asarray(tab.b_implicit, dtype=np.float64),
        np.asarray(tab.c_nodes, dtype=np.float64),
    )


@pytest.mark.parametrize(
    ("tableau", "order"),
    [
        (_ARS343_TABLEAU, 3),
        (_KENCARP3_TABLEAU, 3),
        (_KENCARP4_TABLEAU, 4),
        (_SIL3_TABLEAU, 2),
    ],
)
def test_imex_tableaux_order_coupling_and_stiff_accuracy(
    tableau: ImexArkTableau, order: int
) -> None:
    """Published IMEX-ARK tableaux satisfy order, coupling, and L-stability conditions to < 2e-15."""
    ae, ai, be, bi, c = _tableau_matrices(tableau)
    np.testing.assert_allclose(ae.sum(axis=1), c, atol=2e-15, rtol=0.0)
    np.testing.assert_allclose(ai.sum(axis=1), c, atol=2e-15, rtol=0.0)
    assert abs(be.sum() - 1.0) < 2e-15
    assert abs(bi.sum() - 1.0) < 2e-15
    assert abs(float(be @ c) - 0.5) < 2e-15
    assert abs(float(bi @ c) - 0.5) < 2e-15
    # Stiff accuracy (bi == last row of Ai) guarantees R_I(inf) = 0 (L-stability).
    np.testing.assert_allclose(bi, ai[-1], atol=2e-15, rtol=0.0)
    if order >= 3:
        assert abs(float(be @ (c**2)) - 1.0 / 3.0) < 2e-15
        assert abs(float(bi @ (c**2)) - 1.0 / 3.0) < 2e-15
        for b_vec in (be, bi):
            for a_mat in (ae, ai):
                assert abs(float(b_vec @ (a_mat @ c)) - 1.0 / 6.0) < 2e-15
    if order >= 4:
        assert abs(float(be @ (c**3)) - 0.25) < 2e-15
        assert abs(float(bi @ (c**3)) - 0.25) < 2e-15
        for b_vec in (be, bi):
            for a_mat in (ae, ai):
                assert abs(float(b_vec @ (c * (a_mat @ c))) - 1.0 / 8.0) < 2e-15
                assert abs(float(b_vec @ (a_mat @ (c**2))) - 1.0 / 12.0) < 2e-15
                for b_mat in (ae, ai):
                    assert abs(float(b_vec @ (a_mat @ (b_mat @ c))) - 1.0 / 24.0) < 2e-15


@pytest.mark.parametrize(
    ("method_cls", "expected_order"),
    [
        (ARS343, 3.0),
        (KenCarp3, 3.0),
        (KenCarp4, 4.0),
        (SIL3, 2.0),
    ],
)
def test_imex_empirical_convergence_order_coupled_problem(
    method_cls: type[ARS343 | KenCarp3 | KenCarp4 | SIL3],
    expected_order: float,
) -> None:
    """Each IMEX-ARK solver attains its classical order on a coupled nonlinear ODE."""
    with jax.enable_x64(True):

        def f_exp(_t: jax.Array, y: jax.Array, _args: object) -> jax.Array:
            return jnp.array([-0.3 * y[0] + 0.2 * jnp.sin(y[1]), 0.0], dtype=y.dtype)

        def f_imp(t: jax.Array, y: jax.Array, _args: object) -> jax.Array:
            return jnp.array([0.0, -10.0 * (y[1] - jnp.cos(t)) - jnp.sin(t)], dtype=y.dtype)

        y0 = jnp.array([1.2, 1.0], dtype=jnp.float64)
        ref = solve_imex_ode(
            f_exp, f_imp, y0, t0=0.0, t1=1.0, method=KenCarp4(num_steps=512, newton_iterations=6)
        ).fields["y"][-1]

        err_coarse = float(
            jnp.linalg.norm(
                solve_imex_ode(
                    f_exp, f_imp, y0, t0=0.0, t1=1.0, method=method_cls(num_steps=64)
                ).fields["y"][-1]
                - ref
            )
        )
        err_fine = float(
            jnp.linalg.norm(
                solve_imex_ode(
                    f_exp, f_imp, y0, t0=0.0, t1=1.0, method=method_cls(num_steps=128)
                ).fields["y"][-1]
                - ref
            )
        )
        observed_order = float(np.log2(err_coarse / err_fine))
        assert observed_order >= expected_order - 0.15


def test_imex_stiff_prothero_robinson_and_newton_max_iters_reporting() -> None:
    """Stiff Prothero-Robinson (lambda=-1e4) stays accurate and unconverged Newton sets MAX_ITERS."""
    with jax.enable_x64(True):
        # 1. Genuinely stiff Prothero-Robinson: y' = -1e4 * (y - cos(t)) - sin(t), y(0) = 1.
        lam = -1.0e4
        sol_pr = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            lambda t, y, _a: lam * (y - jnp.cos(t)) - jnp.sin(t),
            jnp.array([1.0], dtype=jnp.float64),
            t0=0.0,
            t1=1.0,
            method=KenCarp3(num_steps=64, newton_iterations=4),
        )
        assert bool(is_successful(sol_pr.status))
        assert abs(float(sol_pr.fields["y"][-1, 0]) - float(np.cos(1.0))) < 1e-4

        # 2. Stiff van der Pol (eps=1e-3) with newton_iterations=1 fails to converge -> MAX_ITERS.
        eps = 1.0e-3

        def vdp_exp(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return jnp.array([y[1], 0.0], dtype=y.dtype)

        def vdp_imp(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return jnp.array([0.0, ((1.0 - y[0] ** 2) * y[1] - y[0]) / eps], dtype=y.dtype)

        sol_unconv = solve_imex_ode(
            vdp_exp,
            vdp_imp,
            jnp.array([2.0, 0.0], dtype=jnp.float64),
            t0=0.0,
            t1=0.5,
            method=KenCarp3(num_steps=32, newton_iterations=1),
        )
        assert int(sol_unconv.status) == int(Status.MAX_ITERS)


def test_imex_matrix_free_gmres_matches_dense_on_1d_heat_reaction() -> None:
    """Matrix-free ``linear_solver='gmres'`` matches ``linear_solver='dense'`` on a PDE grid."""
    with jax.enable_x64(True):
        n = 64
        dx = 1.0 / n
        x = jnp.arange(n, dtype=jnp.float64) * dx
        y0 = jnp.sin(2.0 * np.pi * x)

        def f_exp(_t: jax.Array, u: jax.Array, _a: object) -> jax.Array:
            return 0.5 * u * (1.0 - u)

        def f_imp(_t: jax.Array, u: jax.Array, _a: object) -> jax.Array:
            return 0.05 * (jnp.roll(u, -1) - 2.0 * u + jnp.roll(u, 1)) / (dx * dx)

        sol_dense = solve_imex_ode(
            f_exp,
            f_imp,
            y0,
            t0=0.0,
            t1=0.1,
            method=KenCarp3(num_steps=16, linear_solver="dense"),
        )
        sol_gmres = solve_imex_ode(
            f_exp,
            f_imp,
            y0,
            t0=0.0,
            t1=0.1,
            method=KenCarp3(num_steps=16, linear_solver="gmres"),
        )
        assert bool(is_successful(sol_dense.status))
        assert bool(is_successful(sol_gmres.status))
        np.testing.assert_allclose(
            np.asarray(sol_gmres.fields["y"][-1]),
            np.asarray(sol_dense.fields["y"][-1]),
            rtol=1e-9,
            atol=1e-10,
        )


def test_imex_jit_vmap_grad_strict_and_debug_nans() -> None:
    """IMEX-ARK composes cleanly with jit, vmap, grad, strict promotion, and debug_nans."""

    def loss(rate: jax.Array) -> jax.Array:
        sol = solve_imex_ode(
            lambda _t, y, k: -k * y,
            lambda _t, y, _k: -5.0 * y,
            jnp.array([1.0, 2.0], dtype=jnp.float32),
            t0=jnp.asarray(0.0, dtype=jnp.float32),
            t1=jnp.asarray(0.5, dtype=jnp.float32),
            args=rate,
            method=ARS343(num_steps=12),
        )
        return jnp.sum(sol.fields["y"][-1] ** 2)

    rates = jnp.array([0.2, 0.5, 1.0], dtype=jnp.float32)
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        vals = jax.jit(jax.vmap(loss))(rates)
        grads = jax.jit(jax.vmap(jax.grad(loss)))(rates)
    assert vals.dtype == jnp.float32
    assert grads.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(vals)))
    assert bool(jnp.all(jnp.isfinite(grads)))
    expected_grads = -2.0 * 0.5 * vals
    np.testing.assert_allclose(np.asarray(grads), np.asarray(expected_grads), rtol=1e-4, atol=1e-5)


def test_imex_complex_nonholomorphic_state_keeps_physical_time_real() -> None:
    """Real-split chord-Newton handles non-holomorphic complex ``-200 |y|^2 y`` accurately."""
    with jax.enable_x64(True):
        y0 = jnp.array([1.0 + 0.5j, -0.25 + 1.0j], dtype=jnp.complex128)
        sol = jax.jit(
            lambda u0: solve_imex_ode(
                lambda t, y, _a: (-1j * (1.0 + 0.1 * t).astype(y.dtype)) * y,
                lambda _t, y, _a: -200.0 * (jnp.abs(y) ** 2).astype(y.dtype) * y,
                u0,
                t0=jnp.float64(0.0),
                t1=jnp.float64(0.1),
                method=KenCarp3(num_steps=64, newton_iterations=10),
            )
        )(y0)
        assert bool(is_successful(sol.status))
        assert sol.fields["y"].dtype == jnp.complex128
        assert sol.fields["t"].dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(sol.fields["y"])))
