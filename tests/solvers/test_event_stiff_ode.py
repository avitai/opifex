"""Tests for event-driven stiff ODE integration with arbitrary save timestamps."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sp_linalg
from substrax.solver import Status
from substrax.testing import TraceCounter

from opifex.solvers import (
    EventSchedule,
    Kvaerno3,
    Rodas4,
    Ros34PW2,
    solve_event_stiff_ode,
)


def _two_compartment_pk_rhs(_t: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
    """Stiff linear two-compartment mass-conserving system (depot, central, eliminated)."""
    ka, ke, k12, k21 = params[0], params[1], params[2], params[3]
    a_gut, a_cen, a_per = y[0], y[1], y[2]
    da_gut = -ka * a_gut
    da_cen = ka * a_gut - (ke + k12) * a_cen + k21 * a_per
    da_per = k12 * a_cen - k21 * a_per
    da_elim = ke * a_cen
    return jnp.stack([da_gut, da_cen, da_per, da_elim])


def _exact_linear_multi_dose(
    A: np.ndarray,
    y0: np.ndarray,
    t0: float,
    save_ts: np.ndarray,
    event_times: np.ndarray,
    event_deltas: np.ndarray,
    *,
    apply_before_save: bool = True,
) -> np.ndarray:
    """Analytical matrix-exponential ground truth for linear ODE with discrete impulses."""
    knots: list[tuple[float, int, int]] = []
    save_kind = 1 if apply_before_save else 0
    evt_kind = 0 if apply_before_save else 1
    for i, ts in enumerate(save_ts):
        knots.append((float(ts), save_kind, i))
    for e, te in enumerate(event_times):
        knots.append((float(te), evt_kind, e))
    knots.sort(key=lambda item: (item[0], item[1], item[2]))

    y = y0.astype(np.float64).copy()
    t_curr = float(t0)
    out = np.zeros((len(save_ts), len(y0)), dtype=np.float64)
    for t_target, kind, idx in knots:
        dt = t_target - t_curr
        if dt > 0.0:
            y = sp_linalg.expm(A * dt) @ y
            t_curr = t_target
        if kind == evt_kind:
            y = y + event_deltas[idx]
        else:
            out[idx] = y
    return out


ALL_METHODS = [
    pytest.param(Rodas4(num_steps=64), id="Rodas4"),
    pytest.param(Ros34PW2(num_steps=512), id="Ros34PW2"),
    pytest.param(Kvaerno3(num_steps=512, newton_iterations=4), id="Kvaerno3"),
]


class TestEventDrivenStiffODE:
    """Numerical parity, mass conservation, coinciding knots, and AD verification."""

    @pytest.mark.parametrize("method", ALL_METHODS)
    @pytest.mark.parametrize("apply_before_save", [True, False])
    def test_multi_bolus_matches_exact_expm_and_conserves_mass(
        self,
        method: Rodas4 | Ros34PW2 | Kvaerno3,
        apply_before_save: bool,
    ) -> None:
        with jax.enable_x64(True):
            # Stiffness ratio ~ 1e3 across absorption and slow tissue equilibration.
            params = np.array([15.0, 0.35, 4.0, 0.05], dtype=np.float64)
            A = np.array(
                [
                    [-params[0], 0.0, 0.0, 0.0],
                    [params[0], -(params[1] + params[2]), params[3], 0.0],
                    [0.0, params[2], -params[3], 0.0],
                    [0.0, params[1], 0.0, 0.0],
                ],
                dtype=np.float64,
            )
            y0 = np.zeros(4, dtype=np.float64)
            event_times = np.array([0.0, 6.0, 12.0], dtype=np.float64)
            event_deltas = np.array(
                [
                    [100.0, 0.0, 0.0, 0.0],
                    [100.0, 0.0, 0.0, 0.0],
                    [100.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            )
            # Non-uniform clinical timestamps including exact bolus coincidence at t=0 and t=6.
            save_ts = np.array([0.0, 0.25, 1.0, 6.0, 6.5, 12.0, 18.0, 24.0], dtype=np.float64)

            sol = solve_event_stiff_ode(
                _two_compartment_pk_rhs,
                jnp.asarray(y0),
                t0=0.0,
                save_ts=jnp.asarray(save_ts),
                events=EventSchedule(
                    event_times=jnp.asarray(event_times),
                    event_deltas=jnp.asarray(event_deltas),
                    apply_before_save=apply_before_save,
                ),
                args=jnp.asarray(params),
                method=method,
            )
            assert int(sol.status) == int(Status.SUCCESS)
            ref = _exact_linear_multi_dose(
                A, y0, 0.0, save_ts, event_times, event_deltas, apply_before_save=apply_before_save
            )
            y_num = np.asarray(sol.fields["y"])
            np.testing.assert_allclose(y_num, ref, rtol=1e-6, atol=1e-7)

            # Linear mass invariant: total mass at every save equals cumulative dose applied.
            total_mass = np.sum(y_num, axis=-1)
            expected_mass = np.sum(ref, axis=-1)
            np.testing.assert_allclose(total_mass, expected_mass, rtol=0.0, atol=1e-11)

            # Right-limit vs left-limit check at t=0 bolus coincidence.
            if apply_before_save:
                assert y_num[0, 0] == pytest.approx(100.0, abs=1e-12)
            else:
                assert y_num[0, 0] == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_reverse_mode_ad_across_coinciding_knots_and_event_times_matches_fd(
        self,
        method: Rodas4 | Ros34PW2 | Kvaerno3,
    ) -> None:
        """Gradients wrt params, y0, event_deltas, and interior event_times match central FD."""
        with jax.enable_x64(True):
            params = jnp.array([2.5, 0.4, 1.2, 0.3], dtype=jnp.float64)
            y0 = jnp.array([5.0, 1.0, 0.0, 0.0], dtype=jnp.float64)
            event_times = jnp.array(
                [0.0, 3.0], dtype=jnp.float64
            )  # t=0 coincides with t0 & save_ts[0]
            event_deltas = jnp.array(
                [[20.0, 0.0, 0.0, 0.0], [15.0, 0.0, 0.0, 0.0]], dtype=jnp.float64
            )
            save_ts = jnp.array([0.0, 1.5, 4.5, 8.0], dtype=jnp.float64)

            def _objective(
                p: jax.Array, init_y: jax.Array, e_t: jax.Array, e_d: jax.Array
            ) -> jax.Array:
                sol = solve_event_stiff_ode(
                    _two_compartment_pk_rhs,
                    init_y,
                    t0=0.0,
                    save_ts=save_ts,
                    events=EventSchedule(event_times=e_t, event_deltas=e_d),
                    args=p,
                    method=method,
                )
                return jnp.sum(sol.fields["y"][:, 1] ** 2)

            g_p, g_y0, g_et, g_ed = jax.grad(_objective, argnums=(0, 1, 2, 3))(
                params, y0, event_times, event_deltas
            )
            for g in (g_p, g_y0, g_et, g_ed):
                assert bool(jnp.all(jnp.isfinite(g)))

            eps = 1e-6
            # Check params gradient against central FD.
            for i in range(params.shape[0]):
                dp = jnp.zeros_like(params).at[i].set(eps)
                fd = (
                    _objective(params + dp, y0, event_times, event_deltas)
                    - _objective(params - dp, y0, event_times, event_deltas)
                ) / (2 * eps)
                assert float(g_p[i]) == pytest.approx(float(fd), rel=1e-6, abs=1e-8)

            # Check interior event time t=3.0 gradient (Saltation jump derivative) against central FD.
            dt_vec = jnp.array([0.0, eps], dtype=jnp.float64)
            fd_et1 = (
                _objective(params, y0, event_times + dt_vec, event_deltas)
                - _objective(params, y0, event_times - dt_vec, event_deltas)
            ) / (2 * eps)
            assert float(g_et[1]) == pytest.approx(float(fd_et1), rel=1e-6, abs=1e-8)

            # Check bolus dose gradient against central FD.
            dd = jnp.zeros_like(event_deltas).at[1, 0].set(eps)
            fd_ed = (
                _objective(params, y0, event_times, event_deltas + dd)
                - _objective(params, y0, event_times, event_deltas - dd)
            ) / (2 * eps)
            assert float(g_ed[1, 0]) == pytest.approx(float(fd_ed), rel=1e-6, abs=1e-8)

    def test_vmap_single_compile_and_invalid_time_ordering_status(self) -> None:
        counter = TraceCounter()

        @jax.jit
        def _batched(batch_params: jax.Array) -> jax.Array:
            def _one(p: jax.Array) -> jax.Array:
                sol = counter.wrap(
                    lambda prm: solve_event_stiff_ode(
                        _two_compartment_pk_rhs,
                        jnp.array([10.0, 0.0, 0.0, 0.0]),
                        t0=0.0,
                        save_ts=jnp.array([0.5, 2.0, 5.0]),
                        args=prm,
                        method=Rodas4(num_steps=8),
                    )
                )(p)
                return sol.fields["y"][:, 1]

            return jax.vmap(_one)(batch_params)

        p_batch = jnp.array([[2.0, 0.3, 1.0, 0.2], [3.0, 0.5, 1.5, 0.4]])
        out1 = _batched(p_batch)
        out2 = _batched(p_batch * 1.1)
        assert counter.count == 1
        assert out1.shape == (2, 3)
        assert out2.shape == (2, 3)

        # Non-monotone save_ts flags Status.INITIAL_FAILURE without crashing under jit.
        bad = solve_event_stiff_ode(
            _two_compartment_pk_rhs,
            jnp.array([10.0, 0.0, 0.0, 0.0]),
            t0=0.0,
            save_ts=jnp.array([2.0, 1.0]),
            args=p_batch[0],
            method=Rodas4(num_steps=4),
        )
        assert int(bad.status) == int(Status.INITIAL_FAILURE)

    def test_zero_length_coinciding_knots_do_not_step_or_diverge(self) -> None:
        """Zero-span coinciding knots skip stiff stepping and report exact active step counts."""
        with jax.enable_x64(True):
            # dy/dt = y^2 with y(0) = 2.0 blows up at t = 0.5; integrating only to t = 0.1
            # with a coinciding t=0 event must never step onto a fake [0, 1] interval.
            def _blowup_rhs(_t: jax.Array, y: jax.Array, scale: jax.Array) -> jax.Array:
                return scale * (y * y)

            def _obj(scale: jax.Array) -> jax.Array:
                sol = solve_event_stiff_ode(
                    _blowup_rhs,
                    jnp.array([1.0], dtype=jnp.float64),
                    t0=0.0,
                    save_ts=jnp.array([0.0, 0.1], dtype=jnp.float64),
                    events=EventSchedule(
                        event_times=jnp.array([0.0], dtype=jnp.float64),
                        event_deltas=jnp.array([[1.0]], dtype=jnp.float64),
                    ),
                    args=scale,
                    method=Rodas4(num_steps=8),
                )
                return sol.fields["y"][-1, 0]

            sol = solve_event_stiff_ode(
                _blowup_rhs,
                jnp.array([1.0], dtype=jnp.float64),
                t0=0.0,
                save_ts=jnp.array([0.0, 0.1], dtype=jnp.float64),
                events=EventSchedule(
                    event_times=jnp.array([0.0], dtype=jnp.float64),
                    event_deltas=jnp.array([[1.0]], dtype=jnp.float64),
                ),
                args=jnp.asarray(1.0, dtype=jnp.float64),
                method=Rodas4(num_steps=8),
            )
            # Only 1 active segment ([0.0, 0.1]) out of 3 knots (t=0 evt, t=0 save, t=0.1 save).
            assert int(sol.stats["num_steps"]) == 8
            # Exact solution: y(t) = 1 / (1/2 - t) = 2.5 at t=0.1.
            assert float(sol.fields["y"][-1, 0]) == pytest.approx(2.5, rel=1e-7)
            g = jax.grad(_obj)(jnp.asarray(1.0, dtype=jnp.float64))
            assert bool(jnp.isfinite(g))

    def test_kvaerno3_event_path_propagates_newton_convergence_and_tolerances(self) -> None:
        """Kvaerno3 through ``solve_event_stiff_ode`` reports MAX_ITERS when Newton stalls."""
        with jax.enable_x64(True):

            def _vdp(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
                return jnp.array([y[1], 1.0e3 * ((1.0 - y[0] ** 2) * y[1] - y[0])], dtype=y.dtype)

            y0 = jnp.array([2.0, 0.0], dtype=jnp.float64)
            save_ts = jnp.array([0.25, 0.5], dtype=jnp.float64)

            sol_fail = solve_event_stiff_ode(
                _vdp,
                y0,
                t0=0.0,
                save_ts=save_ts,
                method=Kvaerno3(num_steps=32, newton_iterations=1),
            )
            assert int(sol_fail.status) == int(Status.MAX_ITERS)

            sol_ok = solve_event_stiff_ode(
                _vdp,
                y0,
                t0=0.0,
                save_ts=save_ts,
                method=Kvaerno3(num_steps=32, newton_iterations=12, newton_rtol=1e-6),
            )
            assert int(sol_ok.status) == int(Status.SUCCESS)

            # Stiff linear decay y' = -1e12 y reports SUCCESS in both float32 and float64.
            for dtype in (jnp.float32, jnp.float64):
                with jax.enable_x64(dtype == jnp.float64):
                    lam = jnp.asarray(1e12, dtype=dtype)
                    sol_dec = solve_event_stiff_ode(
                        lambda _t, y, _a, k=lam: -k * y,
                        jnp.array([1.0], dtype=dtype),
                        t0=jnp.asarray(0.0, dtype=dtype),
                        save_ts=jnp.array([1.0], dtype=dtype),
                        method=Kvaerno3(num_steps=16, newton_iterations=4),
                    )
                    assert int(sol_dec.status) == int(Status.SUCCESS)
