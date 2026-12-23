"""Tests for tableau-driven IMEX-ARK solvers in ``opifex.solvers.imex_ark``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import is_successful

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
def test_imex_empirical_convergence_order_coupled_stiff_problem(
    method_cls: type[ARS343 | KenCarp3 | KenCarp4 | SIL3],
    expected_order: float,
) -> None:
    """Each IMEX-ARK solver attains its theoretical order on a coupled nonlinear stiff ODE."""
    with jax.enable_x64(True):
        # Coupled stiff/non-stiff system:
        # y0' = -0.3 * y0 + 0.2 * sin(y1)  (explicit)
        # y1' = -10.0 * (y1 - cos(t)) - sin(t) (implicit stiff relaxation to cos(t))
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


def test_imex_neumaier_carry_prevents_float32_long_horizon_stalling() -> None:
    """Neumaier compensated carry prevents float32 stalling when dy < 0.5 * ulp(y)."""
    # y0 = 1000.0 has ulp(1000.0) = 6.1e-5 in float32; per-step dy = 1e-6 stalls completely
    # without compensation over 10_000 steps (exact delta = 0.01).
    y0 = jnp.array([1000.0], dtype=jnp.float32)

    def f_exp(_t: jax.Array, y: jax.Array, _args: object) -> jax.Array:
        return jnp.full_like(y, 1.0e-3)

    def f_imp(_t: jax.Array, y: jax.Array, _args: object) -> jax.Array:
        return jnp.zeros_like(y)

    sol_comp = jax.jit(
        lambda u0: solve_imex_ode(
            f_exp,
            f_imp,
            u0,
            t0=0.0,
            t1=10.0,
            method=KenCarp3(num_steps=10_000, newton_iterations=1, compensated=True),
        )
    )(y0)
    sol_plain = jax.jit(
        lambda u0: solve_imex_ode(
            f_exp,
            f_imp,
            u0,
            t0=0.0,
            t1=10.0,
            method=KenCarp3(num_steps=10_000, newton_iterations=1, compensated=False),
        )
    )(y0)

    assert bool(is_successful(sol_comp.status))
    delta_comp = float(sol_comp.fields["y"][-1, 0]) - 1000.0
    delta_plain = float(sol_plain.fields["y"][-1, 0]) - 1000.0
    assert abs(delta_comp - 0.01) < 1e-4
    # Positive control: uncompensated float32 stalls to zero increment.
    assert delta_plain == 0.0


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
    # Analytical check for y(t) = y0 * exp(-(k + 5) t): d/dk sum(y^2) = -2 t sum(y^2).
    expected_grads = -2.0 * 0.5 * vals
    np.testing.assert_allclose(np.asarray(grads), np.asarray(expected_grads), rtol=1e-4, atol=1e-5)


def test_imex_complex_state_keeps_physical_time_real() -> None:
    """Complex ODE states integrate cleanly while keeping physical time ``t`` real."""
    y0 = jnp.array([1.0 + 0.5j, -0.25 + 1.0j], dtype=jnp.complex64)
    sol = jax.jit(
        lambda u0: solve_imex_ode(
            lambda t, y, _a: (-1j * (1.0 + 0.1 * t).astype(y.dtype)) * y,
            lambda _t, y, _a: (-0.5 + 0.0j) * y,
            u0,
            t0=jnp.float32(0.0),
            t1=jnp.float32(1.0),
            method=KenCarp3(num_steps=32, grid="geometric"),
        )
    )(y0)
    assert bool(is_successful(sol.status))
    assert sol.fields["y"].dtype == jnp.complex64
    assert sol.fields["t"].dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(sol.fields["y"])))
