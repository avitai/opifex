"""Tests for tableau-driven IMEX-ARK solvers in ``opifex.solvers.imex_ark``."""

from __future__ import annotations

import typing

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.solver import is_successful, Status
from substrax.testing import TraceCounter

from opifex.solvers import ImexLinearSolverKind, LinearSolverKind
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
        # Default GMRES enforces CVODE weighted absolute tolerance 0.05 * kappa * (atol + rtol |y|)
        # per stage (16 steps * 3 stages = 48 stages -> weighted RMS well below 1.0 tolerance unit).
        scale = 1e-8 + 1e-6 * jnp.abs(sol_dense.fields["y"][-1])
        wrms_diff = float(
            jnp.sqrt(
                jnp.mean(((sol_gmres.fields["y"][-1] - sol_dense.fields["y"][-1]) / scale) ** 2)
            )
        )
        assert wrms_diff <= 48.0 * 0.05 * 1e-2

        # Tight explicit gmres_rtol recovers tight dense parity.
        sol_gmres_tight = solve_imex_ode(
            f_exp,
            f_imp,
            y0,
            t0=0.0,
            t1=0.1,
            method=KenCarp3(num_steps=16, linear_solver="gmres", gmres_rtol=1e-12),
        )
        assert bool(is_successful(sol_gmres_tight.status))
        np.testing.assert_allclose(
            np.asarray(sol_gmres_tight.fields["y"][-1]),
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


def test_imex_float32_stiff_status_and_prothero_robinson_extreme_stiffness() -> None:
    """y-space chord-Newton check reports SUCCESS on float32 stiff ODEs and extreme PR stiffness."""
    # (1) float32 van der Pol (mu=100) across all four IMEX-ARK methods
    mu = jnp.float32(100.0)
    y0_vdp = jnp.array([2.0, 0.0], dtype=jnp.float32)
    for cls in (ARS343, KenCarp3, KenCarp4, SIL3):
        sol_vdp = solve_imex_ode(
            lambda _t, y, _a: jnp.array([y[1], jnp.float32(0.0)], dtype=jnp.float32),
            lambda _t, y, _a: jnp.array(
                [jnp.float32(0.0), mu * ((jnp.float32(1.0) - y[0] ** 2) * y[1] - y[0])],
                dtype=jnp.float32,
            ),
            y0_vdp,
            t0=jnp.float32(0.0),
            t1=jnp.float32(0.5),
            method=cls(num_steps=64, newton_iterations=6),
        )
        assert bool(is_successful(sol_vdp.status))
        assert bool(jnp.all(jnp.isfinite(sol_vdp.fields["y"])))

    # (2) float32 1D heat equation (n=64)
    n_grid = 64
    dx = jnp.float32(1.0 / n_grid)
    x = jnp.linspace(0.0, 1.0, n_grid, endpoint=False, dtype=jnp.float32)
    y0_heat = jnp.sin(jnp.float32(2.0 * np.pi) * x)
    sol_heat = solve_imex_ode(
        lambda _t, y, _a: jnp.zeros_like(y),
        lambda _t, y, _a: (jnp.roll(y, -1) - jnp.float32(2.0) * y + jnp.roll(y, 1)) / (dx * dx),
        y0_heat,
        t0=jnp.float32(0.0),
        t1=jnp.float32(0.05),
        method=KenCarp3(num_steps=32, newton_iterations=4),
    )
    assert bool(is_successful(sol_heat.status))

    # (3) float64 Prothero-Robinson with extreme stiffness lambda = -1e12
    with jax.enable_x64(True):
        lam = jnp.float64(-1e12)
        sol_pr = solve_imex_ode(
            lambda t, _y, _a: -jnp.sin(t),
            lambda t, y, _a: lam * (y - jnp.cos(t)),
            jnp.array([1.0], dtype=jnp.float64),
            t0=jnp.float64(0.0),
            t1=jnp.float64(1.0),
            method=KenCarp3(num_steps=64, newton_iterations=4),
        )
        assert bool(is_successful(sol_pr.status))
        assert float(jnp.abs(sol_pr.fields["y"][-1, 0] - jnp.cos(1.0))) < 1e-4


def test_imex_gmres_preconditioner_and_refused_solve_reports_max_iters() -> None:
    """Exposed GMRES options precondition stiff upwind advection; refused GMRES gives MAX_ITERS."""
    with jax.enable_x64(True):
        n_pts = 256
        dx = 1.0 / n_pts
        speed = 200.0
        x = jnp.linspace(0.0, 1.0, n_pts, endpoint=False, dtype=jnp.float64)
        y0 = jnp.exp(-(((x - 0.5) / 0.1) ** 2))
        freqs = jnp.fft.fftfreq(n_pts, d=dx)
        upwind_symbol = -speed * (1.0 - jnp.exp(-2j * np.pi * freqs * dx)) / dx

        def _upwind_implicit(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return -speed * (y - jnp.roll(y, 1)) / dx

        def _fft_precond(dt_diag: jax.Array, rhs: jax.Array) -> jax.Array:
            return jnp.real(jnp.fft.ifft(jnp.fft.fft(rhs) / (1.0 - dt_diag * upwind_symbol)))

        sol_dense = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            _upwind_implicit,
            y0,
            t0=0.0,
            t1=0.02,
            method=KenCarp3(num_steps=4, newton_iterations=2, linear_solver="dense"),
        )
        sol_gmres = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            _upwind_implicit,
            y0,
            t0=0.0,
            t1=0.02,
            method=KenCarp3(
                num_steps=4,
                newton_iterations=2,
                linear_solver="gmres",
                gmres_restart=16,
                gmres_max_cycles=10,
                gmres_rtol=1e-10,
                gmres_preconditioner=_fft_precond,
            ),
        )
        assert bool(is_successful(sol_dense.status))
        assert bool(is_successful(sol_gmres.status))
        np.testing.assert_allclose(
            np.asarray(sol_gmres.fields["y"][-1]),
            np.asarray(sol_dense.fields["y"][-1]),
            rtol=1e-8,
            atol=1e-9,
        )

        # Unpreconditioned GMRES with severely truncated budget reports LINEAR_SOLVE_FAILED
        # while retaining the last finite iterate.
        sol_refused = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            _upwind_implicit,
            y0,
            t0=0.0,
            t1=0.02,
            method=KenCarp3(
                num_steps=4,
                newton_iterations=2,
                linear_solver="gmres",
                gmres_restart=2,
                gmres_max_cycles=1,
            ),
        )
        assert int(sol_refused.status) == int(Status.LINEAR_SOLVE_FAILED)
        assert bool(jnp.all(jnp.isfinite(sol_refused.fields["y"])))

        # Default GMRES (no preconditioner) on upwind advection at CFL 1e3 reports SUCCESS
        # and matches dense solves (skipping roundoff-level residuals via CVODE rule).
        y0_sin = jnp.sin(2.0 * np.pi * x)
        cfl_dt = 1000.0 * dx / speed
        sol_dense_cfl = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            _upwind_implicit,
            y0_sin,
            t0=0.0,
            t1=cfl_dt,
            method=KenCarp3(num_steps=1, newton_iterations=4, linear_solver="dense"),
        )
        sol_gmres_cfl = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            _upwind_implicit,
            y0_sin,
            t0=0.0,
            t1=cfl_dt,
            method=KenCarp3(num_steps=1, newton_iterations=4, linear_solver="gmres"),
        )
        assert int(sol_gmres_cfl.status) == int(Status.SUCCESS)
        # Default GMRES enforces CVODE weighted linear tolerance 0.05 * kappa * (atol + rtol |y|)
        # per implicit stage (3 stages in 1 KenCarp3 step).
        cfl_scale = 1e-8 + 1e-6 * jnp.abs(sol_dense_cfl.fields["y"][-1])
        cfl_wrms = float(
            jnp.sqrt(
                jnp.mean(
                    ((sol_gmres_cfl.fields["y"][-1] - sol_dense_cfl.fields["y"][-1]) / cfl_scale)
                    ** 2
                )
            )
        )
        assert cfl_wrms <= 3.0 * 0.05 * 1e-2


def test_chord_newton_rate_decay_nonfinite_and_divergence_contracts() -> None:
    """Verify slow-rate rejection, extreme linear decay, non-finite f, and theta > 2 divergence."""
    assert typing.get_args(ImexLinearSolverKind) == ("dense", "gmres")
    assert typing.get_args(LinearSolverKind) == ("qr", "cholesky", "lsmr")

    # 1. Slow contraction (y' = 1000 - 100 atan(y), dt=0.2065): must NOT report SUCCESS at iter 96.
    with jax.enable_x64(True):
        sol_atan_96 = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            lambda _t, y, _a: 1000.0 - 100.0 * jnp.arctan(y),
            jnp.array([0.0], dtype=jnp.float64),
            t0=0.0,
            t1=0.2065,
            method=KenCarp3(num_steps=1, newton_iterations=96),
        )
        assert not bool(is_successful(sol_atan_96.status))
        assert int(sol_atan_96.status) == int(Status.MAX_ITERS)

    # 2. Stiff linear decay y' = -lambda y (16 steps) succeeds up to lambda = 1e12 in f32 and f64.
    for dtype in (jnp.float32, jnp.float64):
        with jax.enable_x64(dtype == jnp.float64):
            for lam in (1e4, 1e8, 1e12):
                lam_arr = jnp.asarray(lam, dtype=dtype)
                sol_dec = solve_imex_ode(
                    lambda _t, y, _a: jnp.zeros_like(y),
                    lambda _t, y, _a, k=lam_arr: -k * y,
                    jnp.array([1.0], dtype=dtype),
                    t0=jnp.asarray(0.0, dtype=dtype),
                    t1=jnp.asarray(1.0, dtype=dtype),
                    method=KenCarp3(num_steps=16, newton_iterations=4),
                )
                assert int(sol_dec.status) == int(Status.SUCCESS)
                assert bool(jnp.all(jnp.isfinite(sol_dec.fields["y"])))

    # 3. Non-finite user f (-50 sqrt(y)) must propagate NaN and report NONFINITE (dense & gmres).
    with jax.enable_x64(True):
        for lin_kind in ("dense", "gmres"):
            sol_nf = solve_imex_ode(
                lambda _t, y, _a: jnp.zeros_like(y),
                lambda _t, y, _a: -50.0 * jnp.sqrt(y),
                jnp.array([1.0], dtype=jnp.float64),
                t0=0.0,
                t1=1.0,
                method=KenCarp3(num_steps=1, newton_iterations=4, linear_solver=lin_kind),
            )
            assert int(sol_nf.status) == int(Status.NONFINITE)
            assert bool(jnp.any(jnp.isnan(sol_nf.fields["y"])))

    # 4. Diverging chord-Newton (theta > 2) reports Status.CONVERGENCE_FAILURE.
    with jax.enable_x64(True):
        sol_div = solve_imex_ode(
            lambda _t, y, _a: jnp.zeros_like(y),
            lambda _t, y, _a: 50.0 * (y**2) + 10.0,
            jnp.array([0.0], dtype=jnp.float64),
            t0=0.0,
            t1=0.2,
            method=KenCarp3(num_steps=1, newton_iterations=6),
        )
        assert int(sol_div.status) == int(Status.CONVERGENCE_FAILURE)


def test_chord_newton_equilibrium_tangent_matches_off_equilibrium_exactly() -> None:
    """IFT stage differentiation gives identical tangents at and away from exact equilibrium."""
    from opifex.solvers.stiff_ode import Kvaerno3, solve_stiff_ode

    with jax.enable_x64(True), jax.debug_nans(True):

        def rhs(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return -2.0 * (y - 1.0)

        def f_kv(y: jax.Array) -> jax.Array:
            return solve_stiff_ode(rhs, y, t0=0.0, t1=1.0, method=Kvaerno3(num_steps=4)).fields[
                "y"
            ][-1]

        def f_im_dense(y: jax.Array) -> jax.Array:
            return solve_imex_ode(
                lambda _t, u, _a: jnp.zeros_like(u),
                rhs,
                y,
                t0=0.0,
                t1=1.0,
                method=KenCarp3(num_steps=4, linear_solver="dense"),
            ).fields["y"][-1]

        def f_im_gmres(y: jax.Array) -> jax.Array:
            return solve_imex_ode(
                lambda _t, u, _a: jnp.zeros_like(u),
                rhs,
                y,
                t0=0.0,
                t1=1.0,
                method=KenCarp3(num_steps=4, linear_solver="gmres"),
            ).fields["y"][-1]

        y_eq = jnp.full((2,), 1.0, dtype=jnp.float64)
        y_off = jnp.full((2,), 2.0, dtype=jnp.float64)
        ones = jnp.ones_like(y_eq)

        for fn in (f_kv, f_im_dense, f_im_gmres):
            jvp_fn = jax.jit(lambda y, f=fn: jax.jvp(f, (y,), (ones,))[1])
            t_eq = jvp_fn(y_eq)
            t_off = jvp_fn(y_off)
            assert jnp.array_equal(t_eq, t_off)

            grad_fn = jax.jit(jax.grad(lambda y, f=fn: jnp.sum(f(y))))
            assert jnp.array_equal(grad_fn(y_eq), grad_fn(y_off))

            vmapped = jax.jit(jax.vmap(lambda y, f=fn: jax.jvp(f, (y,), (ones,))[1]))(
                jnp.stack([y_eq, y_off])
            )
            assert jnp.array_equal(vmapped[0], vmapped[1])


def test_chord_newton_rate_weight_consistency_and_no_unweighted_skip() -> None:
    """Zero-start multi-scale stages reject false SUCCESS in both float64 and float32."""
    from opifex.solvers.stiff_ode import Kvaerno3, solve_stiff_ode

    with jax.enable_x64(True):

        def rhs_f64(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return jnp.stack([-1e3 * (y[0] - 1e9), 1000.0 - 100.0 * jnp.arctan(y[1])])

        y0_64 = jnp.zeros((2,), dtype=jnp.float64)
        for n_it in (16, 128):
            sol_kv = solve_stiff_ode(
                rhs_f64,
                y0_64,
                t0=0.0,
                t1=0.2065,
                method=Kvaerno3(num_steps=1, newton_iterations=n_it),
            )
            sol_im = solve_imex_ode(
                lambda _t, u, _a: jnp.zeros_like(u),
                rhs_f64,
                y0_64,
                t0=0.0,
                t1=0.2065,
                method=KenCarp3(num_steps=1, newton_iterations=n_it),
            )
            assert int(sol_kv.status) == int(Status.MAX_ITERS)
            assert int(sol_im.status) == int(Status.MAX_ITERS)

    def rhs_f32(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
        return jnp.stack(
            [
                jnp.float32(-1e3) * (y[0] - jnp.float32(1e5)),
                jnp.float32(1000.0) - jnp.float32(100.0) * jnp.arctan(y[1]),
            ]
        )

    sol_f32 = solve_stiff_ode(
        rhs_f32,
        jnp.zeros((2,), dtype=jnp.float32),
        t0=jnp.float32(0.0),
        t1=jnp.float32(0.2065),
        method=Kvaerno3(num_steps=1, newton_iterations=16),
    )
    assert int(sol_f32.status) == int(Status.MAX_ITERS)


def test_imex_gmres_cfl_1e4_uses_newton_weighted_tolerance() -> None:
    """Default unpreconditioned GMRES at CFL=1e4, n=256 uses CVODE weighted absolute tolerance."""
    with jax.enable_x64(True):
        n = 256
        dx = 1.0 / n
        dt = 0.1
        speed = 1e4 * dx / dt
        grid_x = jnp.linspace(0.0, 1.0, n, endpoint=False, dtype=jnp.float64)
        y0 = jnp.sin(2.0 * jnp.pi * grid_x)

        def upwind(_t: jax.Array, u: jax.Array, _a: object) -> jax.Array:
            return -speed * (u - jnp.roll(u, 1)) / dx

        sol_gmres = solve_imex_ode(
            lambda _t, u, _a: jnp.zeros_like(u),
            upwind,
            y0,
            t0=0.0,
            t1=dt,
            method=KenCarp3(num_steps=1, linear_solver="gmres"),
        )
        sol_dense = solve_imex_ode(
            lambda _t, u, _a: jnp.zeros_like(u),
            upwind,
            y0,
            t0=0.0,
            t1=dt,
            method=KenCarp3(num_steps=1, linear_solver="dense"),
        )
        assert int(sol_gmres.status) == int(Status.SUCCESS)
        assert int(sol_dense.status) == int(Status.SUCCESS)
        # CVODE linear tolerance is 0.05 * kappa * (atol + rtol * |y|) per stage (~5e-10).
        diff = jnp.abs(sol_gmres.fields["y"][-1] - sol_dense.fields["y"][-1])
        scale = 1e-8 + 1e-6 * jnp.abs(sol_dense.fields["y"][-1])
        assert float(jnp.sqrt(jnp.mean((diff / scale) ** 2))) <= 1.0


def test_default_newton_iterations_van_der_pol_and_chord_config_zero_retrace() -> None:
    """Default newton_iterations=10 converges van der Pol and ChordNewtonConfig never retraces."""
    from opifex.solvers.stiff_ode import ChordNewtonConfig, Kvaerno3, solve_stiff_ode

    assert ChordNewtonConfig().max_iterations == 10
    assert Kvaerno3().newton_iterations == 10
    for cls in (KenCarp3, KenCarp4, ARS343, SIL3):
        assert cls().newton_iterations == 10

    with jax.enable_x64(True):
        eps = 1e-3
        y0 = jnp.array([2.0, 0.0], dtype=jnp.float64)

        def f_exp(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return jnp.array([y[1], 0.0], dtype=y.dtype)

        def f_imp(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return jnp.array([0.0, ((1.0 - y[0] ** 2) * y[1] - y[0]) / eps], dtype=y.dtype)

        for cls in (KenCarp3, ARS343, SIL3):
            sol = solve_imex_ode(f_exp, f_imp, y0, t0=0.0, t1=0.2, method=cls(num_steps=32))
            assert int(sol.status) == int(Status.SUCCESS)

        counter = TraceCounter()

        @jax.jit
        def run_kv(y_in: jax.Array) -> jax.Array:
            return counter.wrap(
                lambda u: solve_stiff_ode(
                    lambda t, y, a: f_exp(t, y, a) + f_imp(t, y, a),
                    u,
                    t0=0.0,
                    t1=0.2,
                    method=Kvaerno3(num_steps=16),
                ).fields["y"][-1]
            )(y_in)

        out1 = run_kv(y0)
        out2 = run_kv(y0 + jnp.array([0.1, -0.05], dtype=jnp.float64))
        assert counter.count == 1
        assert bool(jnp.all(jnp.isfinite(out1))) and bool(jnp.all(jnp.isfinite(out2)))
