"""Verification suite for pure-JAX stiff Rosenbrock-Wanner and ESDIRK ODE solvers.

Covers three verification pillars across ``Rodas4``, ``Ros34PW2``, and ``Kvaerno3``:
1. Numerical and theoretical accuracy in ``float32`` and ``float64`` for both primal
   trajectories and reverse-mode gradients (bit-exact steady-state invariance,
   Robertson chemical kinetics mass conservation over ``[0, 1e5]`` in ``float32`` &
   ``float64``, exact matrix-exponential ``expm(A) y0`` trajectories and analytical
   rate/initial-state gradients, empirical convergence orders via
   ``calibrax.analysis.scaling_fit`` on smooth non-autonomous, Kaps ``eps=1e-3``, and
   Prothero-Robinson ``lam=-1e4`` benchmarks, pyadjoint Taylor remainder rate >= 1.9,
   ``checkpoint=True`` vs ``checkpoint=False`` adjoint parity, and ``float32``-vs-``float64``
   value + gradient bounds).
2. JAX and ``flax.nnx`` transformation compatibility (``jit``/``vmap`` ULP gradient
   agreement, ``expect_compiles`` single-trace caching, ``check_input_gradients``, and
   end-to-end ``@nnx.jit`` + ``nnx.Optimizer`` Neural Stiff UDE training).
3. Speed, FLOP accounting, and architectural contracts (batched ``vmap`` ensemble
   simulation timed via ``calibrax.profiling.time_calls`` + ``FlopsCounter``, declared
   import isolation, and ``opifex.core.solver`` integration).
"""

import math
import typing
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from calibrax.analysis import scaling_fit
from calibrax.profiling import FlopsCounter, time_calls
from flax import nnx
from jax.test_util import check_grads
from jax.typing import DTypeLike
from substrax.solver import Status
from substrax.testing.compiles import expect_compiles
from substrax.testing.gradients import check_input_gradients, check_parameter_gradients
from tests.core.solver._import_isolation import assert_allowed_imports
from tests.fields.staggered_support import (
    gradient_transform_agreement,
    gradient_versus_central_difference,
    JIT_GRADIENT_ULP,
    TAYLOR_RATE_FLOOR,
    taylor_remainder_rates,
    VMAP_GRADIENT_ULP,
)

import opifex.solvers.stiff_ode as stiff_mod
from opifex.capabilities import UQ_CAPABILITIES
from opifex.core.solver import IncompatibleProblemError, Method, Problem, Snapshots, solve
from opifex.core.solver.report import timed_solve
from opifex.solvers import (
    InitialValueProblem,
    Kvaerno3,
    Rodas4,
    Ros34PW2,
    solve_stiff_ode,
    SOLVER_CAPABILITIES,
)
from opifex.uncertainty.scientific.solutions import aggregate_solver_solutions


class _ForeignProblem(Problem):
    """Unrelated problem type used to verify runtime problem-family rejection."""

    x: jax.Array


def _robertson_rhs(_t: jax.Array, y: jax.Array, rates: jax.Array) -> jax.Array:
    """Classic Robertson (1966) autocatalytic reaction kinetics (stiffness ~ 1e11)."""
    k1, k2, k3 = rates[0], rates[1], rates[2]
    y1, y2, y3 = y[0], y[1], y[2]
    dy1 = -k1 * y1 + k3 * y2 * y3
    dy2 = k1 * y1 - k2 * (y2 * y2) - k3 * y2 * y3
    dy3 = k2 * (y2 * y2)
    return jnp.stack([dy1, dy2, dy3])


class _StiffNeuralResidual(nnx.Module):
    """Neural residual coupled to a stiff linear sink for Neural Stiff UDE tests."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.fc1 = nnx.Linear(2, 8, rngs=rngs)
        self.fc2 = nnx.Linear(8, 2, rngs=rngs)

    def __call__(self, y: jax.Array) -> jax.Array:
        return self.fc2(nnx.tanh(self.fc1(y)))


ALL_STIFF_FACTORIES = [
    pytest.param(Rodas4, id="Rodas4"),
    pytest.param(Ros34PW2, id="Ros34PW2"),
    pytest.param(Kvaerno3, id="Kvaerno3"),
]


def test_stiff_ode_import_isolation_and_capability_contracts() -> None:
    """Module imports only declared JAX/Flax/Optax/Opifex foundations and registers capabilities."""
    source = Path(stiff_mod.__file__).read_text(encoding="utf-8")
    allowed_roots = {
        "__future__",
        "collections",
        "dataclasses",
        "flax",
        "jax",
        "opifex",
        "substrax",
        "optax",
        "typing",
    }
    assert_allowed_imports(stiff_mod, allowed_roots)
    assert "TYPE_CHECKING" not in source
    for obj in (InitialValueProblem, Rodas4, Ros34PW2, Kvaerno3, solve_stiff_ode):
        assert typing.get_type_hints(obj)
    for key in ("solver:Rodas4", "solver:Ros34PW2", "solver:Kvaerno3"):
        assert key in SOLVER_CAPABILITIES
        assert key in UQ_CAPABILITIES

    with pytest.raises(IncompatibleProblemError, match="InitialValueProblem"):
        solve(_ForeignProblem(x=jnp.ones((2,))), Rodas4())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("method", "pattern"),
    [
        (Rodas4(num_steps=0), "at least 1"),
        (Ros34PW2(grid="chebyshev"), "grid"),  # type: ignore[arg-type]
        (Rodas4(grid="geometric", geometric_ratio=0.0), "geometric_ratio"),
        (Kvaerno3(newton_iterations=0), "newton_iterations"),
    ],
)
def test_invalid_schedule_rejected_eagerly(
    method: Method[InitialValueProblem],
    pattern: str,
) -> None:
    """Invalid static schedule parameters fail fast before tracing."""
    prob = InitialValueProblem(
        vector_field=lambda _t, y, _a: -y,
        y0=jnp.ones((2,)),
        t0=jnp.array(0.0),
        t1=jnp.array(1.0),
    )
    with pytest.raises(ValueError, match=pattern):
        solve(prob, method)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_steady_state_preserved_bit_exactly(dtype: DTypeLike, factory: type) -> None:
    """Zero vector field preserves any initial pytree bit-for-bit across steps."""
    with jax.enable_x64(dtype == jnp.float64):
        y0 = {"fast": jnp.array([1.25, -3.5], dtype=dtype), "slow": jnp.array([0.75], dtype=dtype)}
        sol = solve_stiff_ode(
            lambda _t, y, _a: jax.tree.map(jnp.zeros_like, y),
            y0,
            t0=jnp.asarray(0.0, dtype=dtype),
            t1=jnp.asarray(2.0, dtype=dtype),
            method=factory(num_steps=8, save=Snapshots(count=4, include_initial=True)),
        )
        assert int(sol.status) == int(Status.SUCCESS)
        assert sol.fields["y"]["fast"].shape == (5, 2)
        for step_idx in range(5):
            assert bool(jnp.array_equal(sol.fields["y"]["fast"][step_idx], y0["fast"]))
            assert bool(jnp.array_equal(sol.fields["y"]["slow"][step_idx], y0["slow"]))


def test_empirical_convergence_orders_via_calibrax_scaling_fit() -> None:
    """Verify Rodas4 classical order >= 3.9 and Ros34PW2/Kvaerno3 stiff orders."""
    with jax.enable_x64(True):
        # 1. Pre-existing non-autonomous coupled fixture on N in {8, 16, 32, 64}, kept under
        # baseline empirical slope bound >= 3.9 (no derived truncation basis; field practice
        # surveyed across Rackauckas & Nie 2017; Kidger 2022; Ranocha et al. 2022; Permann et al.
        # 2020; Balay et al. 2024; Ham et al. 2023; Celik et al. 2008; Rider et al. 2016):
        def smooth_rhs(t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            return jnp.stack(
                [
                    -y[0] * (y[1] - jnp.sin(t)),
                    jnp.cos(t) - 5.0 * (y[0] - jnp.exp(-2.0 * t)),
                ]
            )

        y0_smooth = jnp.array([1.0, 2.0], dtype=jnp.float64)
        y_exact_smooth = jnp.array([jnp.exp(-2.0), jnp.sin(1.0) + 2.0], dtype=jnp.float64)
        ns_rodas = [8, 16, 32, 64]
        errs_rodas = [
            float(
                jnp.linalg.norm(
                    solve_stiff_ode(
                        smooth_rhs,
                        y0_smooth,
                        t0=0.0,
                        t1=1.0,
                        method=Rodas4(num_steps=n),
                    ).fields["y"][-1]
                    - y_exact_smooth
                )
            )
            for n in ns_rodas
        ]
        fit_rodas = scaling_fit([float(n) for n in ns_rodas], errs_rodas)
        assert -fit_rodas.exponent >= 3.9

        # 2. Ros34PW2 & Kvaerno3 3rd-order on Kaps stiff singular perturbation (eps = 1e-3)
        eps_kaps = 1e-3

        def kaps_rhs(_t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            inv_e = 1.0 / eps_kaps
            return jnp.stack(
                [
                    -(inv_e + 2.0) * y[0] + inv_e * (y[1] * y[1]),
                    y[0] - y[1] - y[1] * y[1],
                ]
            )

        y0_kaps = jnp.array([1.0, 1.0], dtype=jnp.float64)
        y_exact_kaps = jnp.array([jnp.exp(-2.0), jnp.exp(-1.0)], dtype=jnp.float64)
        ns_stiff = [16, 32, 64, 128]
        for factory in (Ros34PW2, Kvaerno3):
            errs = [
                float(
                    jnp.linalg.norm(
                        solve_stiff_ode(
                            kaps_rhs,
                            y0_kaps,
                            t0=0.0,
                            t1=1.0,
                            method=factory(num_steps=n),
                        ).fields["y"][-1]
                        - y_exact_kaps
                    )
                )
                for n in ns_stiff
            ]
            fit_stiff = scaling_fit([float(n) for n in ns_stiff], errs)
            assert -fit_stiff.exponent >= 2.85

        # 3. Prothero-Robinson stiff non-autonomous order >= 1.95 (lam = -1e4)
        def prothero_rhs(t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            return -1e4 * (y - jnp.sin(t)) + jnp.cos(t)

        for factory in (Ros34PW2, Kvaerno3):
            errs_pr = [
                float(
                    jnp.linalg.norm(
                        solve_stiff_ode(
                            prothero_rhs,
                            jnp.array([0.0], dtype=jnp.float64),
                            t0=0.0,
                            t1=1.0,
                            method=factory(num_steps=n),
                        ).fields["y"][-1]
                        - jnp.array([jnp.sin(1.0)], dtype=jnp.float64)
                    )
                )
                for n in ns_stiff
            ]
            fit_pr = scaling_fit([float(n) for n in ns_stiff], errs_pr)
            assert -fit_pr.exponent >= 1.95


def test_rodas4_nonautonomous_manufactured_order_and_rounding_admission() -> None:
    """Rodas4 meets order 4 on a smooth non-autonomous nonlinear fixture satisfying Roy (2005)."""
    with jax.enable_x64(True):
        # Salari & Knupp (2000, p. 23) / Roy (2005, p. 137) manufactured smooth non-autonomous
        # coupled nonlinear problem exercising df/dt, off-diagonal df/dy, and d^2f/dy^2 with
        # strictly monotone positive derivatives on [0, 1]: y_1(t) = 1 / (1 + 0.5 t), y_2(t) = e^{-0.4 t}.
        def mms_rhs(t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            inv_t = 1.0 / (1.0 + 0.5 * t)
            return jnp.stack(
                [
                    -0.5 * (y[0] * y[0]) + 0.2 * (y[1] - jnp.exp(-0.4 * t)),
                    -0.4 * y[0] * y[1] - 0.4 * (1.0 - inv_t) * y[1],
                ]
            )

        y0_mms = jnp.array([1.0, 1.0], dtype=jnp.float64)
        y_exact_mms = jnp.array([1.0 / 1.5, jnp.exp(-0.4)], dtype=jnp.float64)
        ns_mms = [8, 16, 32, 64]
        errs_mms = [
            float(
                jnp.linalg.norm(
                    solve_stiff_ode(
                        mms_rhs, y0_mms, t0=0.0, t1=1.0, method=Rodas4(num_steps=n)
                    ).fields["y"][-1]
                    - y_exact_mms
                )
            )
            for n in ns_mms
        ]
        # Roy (2005, J. Comput. Phys. 205, p. 136) admission: F = e(4 * N_finest) bounds rounding
        # (Croci & Rosilho de Souza 2022, §3.1) and stays > 100x below every e(N) used.
        f_mms = float(
            jnp.linalg.norm(
                solve_stiff_ode(
                    mms_rhs, y0_mms, t0=0.0, t1=1.0, method=Rodas4(num_steps=4 * ns_mms[-1])
                ).fields["y"][-1]
                - y_exact_mms
            )
        )
        for err_n in errs_mms:
            assert 100 * f_mms < err_n
        rates_mms = [math.log2(errs_mms[k] / errs_mms[k + 1]) for k in range(len(errs_mms) - 1)]
        bars_mms = [
            f"r_{k}={rates_mms[k]:.4f}+-"
            f"{(f_mms / errs_mms[k] + f_mms / errs_mms[k + 1]) / math.log(2.0):.4f}"
            for k in range(len(rates_mms))
        ]
        msg_mms = ", ".join(bars_mms)
        # Empirical acceptance bounds >= 3.9 and finest pairwise rate >= 3.95 have no derived
        # truncation basis (field practice surveyed across Rackauckas & Nie 2017; Kidger 2022;
        # Ranocha et al. 2022; Permann et al. 2020; Balay et al. 2024; Ham et al. 2023;
        # Celik et al. 2008; Rider et al. 2016):
        fit_mms = scaling_fit([float(n) for n in ns_mms], errs_mms)
        assert -fit_mms.exponent >= 3.9, msg_mms
        assert rates_mms[-1] >= 3.95, msg_mms


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_robertson_mass_conservation_and_nonnegativity(
    dtype: DTypeLike,
    factory: type,
) -> None:
    """Robertson stiff benchmark conserves exact invariant sum(y_i) == 1 in float32 & float64."""
    enable_x64 = dtype == jnp.float64
    num_steps = 256
    with jax.enable_x64(enable_x64):
        y0 = jnp.array([1.0, 0.0, 0.0], dtype=dtype)
        rates = jnp.array([0.04, 3e7, 1e4], dtype=dtype)
        method = factory(
            num_steps=num_steps,
            grid="geometric",
            geometric_ratio=1e9,
            save=Snapshots(count=16, include_initial=True),
        )
        sol = solve_stiff_ode(
            _robertson_rhs,
            y0,
            t0=jnp.asarray(0.0, dtype=dtype),
            t1=jnp.asarray(1e5, dtype=dtype),
            args=rates,
            method=method,
        )
        traj = sol.fields["y"]
        assert int(sol.status) == int(Status.SUCCESS)
        assert bool(jnp.all(traj >= -1e-7))

        eps = float(jnp.finfo(dtype).eps)
        mass_drift = float(jnp.max(jnp.abs(jnp.sum(traj, axis=-1) - 1.0)))
        # Keep the acceptance bound this test replaced on main; multi-step stiff invariant
        # roundoff has no closed-form worst-case window (Hairer, McLachlan & Razakarivony 2008, §4).
        assert mass_drift <= 16.0 * num_steps * eps


def _eval_stiff_stability_scalar(factory: type, z_pos: jax.Array) -> jax.Array:
    """Evaluate rational stability function ``R(-z_pos)`` via the normalized stage recurrence.

    Evaluates the lower-triangular stage recurrence directly rather than the closed form
    ``1 - z b^T (I + z A)^{-1} 1``, which loses ``O(eps * z)`` precision to cancellation
    at stiff ``z >> 1`` (Hairer & Wanner 1996, §IV.3 & §IV.7).
    """
    if factory in (Rodas4, Ros34PW2):
        tab = stiff_mod._RODAS4_TABLEAU if factory is Rodas4 else stiff_mod._ROS34PW2_TABLEAU
        inv_gamma = 1.0 / tab.gamma
        denom = inv_gamma + z_pos
        ks: list[jax.Array] = []
        for j in range(len(tab.b_weights)):
            a_sum = sum(
                (tab.a_rows[j][ell] * ks[ell] for ell in range(j)),
                start=jnp.zeros_like(z_pos),
            )
            c_sum = sum(
                (tab.c_rows[j][ell] * ks[ell] for ell in range(j)),
                start=jnp.zeros_like(z_pos),
            )
            ks.append((-z_pos * (1.0 + a_sum) + c_sum) / denom)
        return 1.0 + sum(
            (tab.b_weights[j] * ks[j] for j in range(len(tab.b_weights))),
            start=jnp.zeros_like(z_pos),
        )

    gamma = stiff_mod._KV_GAMMA
    denom = 1.0 + gamma * z_pos
    fs: list[jax.Array] = [-z_pos]
    for imp_idx in range(3):
        partial = 1.0 + sum(
            (stiff_mod._KV_LOWER[imp_idx][ell] * fs[ell] for ell in range(imp_idx + 1)),
            start=jnp.zeros_like(z_pos),
        )
        fs.append(-z_pos * partial / denom)
    return 1.0 + sum(
        (stiff_mod._KV_WEIGHTS[j] * fs[j] for j in range(4)),
        start=jnp.zeros_like(z_pos),
    )


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_robertson_mazzia_magherini_published_endpoint_convergence(factory: type) -> None:
    """Verify ROBER on [0, 1e11] against Mazzia & Magherini (2008, Table II.10.3).

    Checks status SUCCESS, componentwise relative error < 1 in all three species (ruling out
    early-stopped trajectories by ~5e7), and strictly decreasing maximum relative error across
    N in (256, 512, 1024).
    """
    with jax.enable_x64(True):
        y0 = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        rates = jnp.array([0.04, 3e7, 1e4], dtype=jnp.float64)
        # Mazzia & Magherini, "Test Set for Initial Value Problem Solvers", Release 2.4
        # (Feb. 2008), Problem ROBER, Table II.10.3 at t = 1e11:
        y_ref = jnp.array(
            [0.2083340149701255e-7, 0.8333360770334713e-13, 0.9999999791665050],
            dtype=jnp.float64,
        )
        max_rel_errs: list[float] = []

        for grid_count in (256, 512, 1024):
            sol = solve_stiff_ode(
                _robertson_rhs,
                y0,
                t0=0.0,
                t1=1e11,
                args=rates,
                method=factory(
                    num_steps=grid_count,
                    grid="geometric",
                    geometric_ratio=1e16,
                ),
            )
            assert int(sol.status) == int(Status.SUCCESS)
            yf = sol.fields["y"][-1]
            # Sign-and-magnitude gate across all 3 species (including y_2 ~ 8.33e-14):
            # |yf - y_ref| < y_ref ensures 0 < yf < 2 * y_ref before checking monotone refinement.
            assert bool(jnp.all(jnp.abs(yf - y_ref) < y_ref))
            rel_vec = jnp.abs(yf - y_ref) / y_ref
            max_rel_errs.append(float(jnp.max(rel_vec)))

        assert max_rel_errs[2] < max_rel_errs[1] < max_rel_errs[0]


def _stiff_linear_propagator_oracles(
    factory: type,
    hs_actual: jax.Array,
    dtype: DTypeLike,
) -> dict[str, jax.Array | float]:
    """Evaluate exact discrete stability propagator and continuous expm reference in float64."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(5)
        q_np, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        q_64 = jnp.asarray(q_np, dtype=jnp.float64)
        q_work_64 = q_64.astype(dtype).astype(jnp.float64)
        rates_64 = jnp.array([1e4, 1e2, 1.0], dtype=jnp.float64)
        y0_64 = jnp.array([1.2, -0.7, 0.9], dtype=jnp.float64)
        y0_work_64 = y0_64.astype(dtype).astype(jnp.float64)
        w_64 = jnp.array([0.6, -1.1, 0.8], dtype=jnp.float64)
        w_work_64 = w_64.astype(dtype).astype(jnp.float64)

        a_64 = (q_64 * (-rates_64)) @ q_64.T
        expm_ref = jax.scipy.linalg.expm(a_64) @ y0_64
        y_exact_64 = q_64 @ (jnp.exp(-rates_64) * (q_64.T @ y0_64))
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        y_exact_1 = float(np.linalg.norm(np.asarray(y_exact_64), 1))
        cond_expm = (
            float(np.linalg.norm(np.asarray(a_64), 1))
            * float(np.linalg.norm(np.asarray(y0_64), 1))
            / y_exact_1
        )
        # LAPACK dget04: matrix-exponential action forward error (1-norm, no dimension factor).
        expm_ratio = float(np.linalg.norm(np.asarray(expm_ref - y_exact_64), 1)) / (
            cond_expm * y_exact_1 * u_64
        )
        assert expm_ratio < 30

        # L-stable s-stage rational stability function satisfies |R(-z)| <= s / (gamma * z) + O(u_64)
        gamma_diag = (
            stiff_mod._KV_GAMMA
            if factory is Kvaerno3
            else (
                stiff_mod._RODAS4_TABLEAU.gamma
                if factory is Rodas4
                else stiff_mod._ROS34PW2_TABLEAU.gamma
            )
        )
        z_asymptotic = 10**12
        stage_ceiling = 6 / (gamma_diag * z_asymptotic) + 30 * u_64
        assert abs(float(_eval_stiff_stability_scalar(factory, jnp.float64(z_asymptotic)))) <= (
            stage_ceiling
        )
        hs_64 = hs_actual.astype(jnp.float64)
        r_and_dr = jax.vmap(jax.value_and_grad(lambda z: _eval_stiff_stability_scalar(factory, z)))

        disc_modes: list[float] = []
        disc_drates: list[float] = []

        for i in range(3):
            r_val = float(rates_64[i])
            z_steps = hs_64 * r_val
            r_vals, dr_dz = r_and_dr(z_steps)
            assert float(jnp.max(jnp.abs(r_vals))) <= 1.0 + 30 * u_64
            r_np = np.asarray(r_vals, dtype=np.float64)
            dr_np = np.asarray(dr_dz, dtype=np.float64)
            h_np = np.asarray(hs_64, dtype=np.float64)
            prefix = np.concatenate([[1.0], np.cumprod(r_np[:-1])])
            suffix = np.concatenate([np.cumprod(r_np[:0:-1])[::-1], [1.0]])
            disc_modes.append(float(np.prod(r_np)))
            disc_drates.append(float(np.sum(prefix * (dr_np * h_np) * suffix)))

        p_vec = jnp.asarray(disc_modes, dtype=jnp.float64)
        dp_vec = jnp.asarray(disc_drates, dtype=jnp.float64)
        m_disc_64 = q_work_64 @ (p_vec[:, None] * q_work_64.T)
        return {
            "q_64": q_64,
            "q_work_64": q_work_64,
            "rates_64": rates_64,
            "y0_64": y0_64,
            "w_64": w_64,
            "dp_vec": dp_vec,
            "m_disc_64": m_disc_64,
            "y_exact_64": y_exact_64,
            "grad_y0_exact_64": q_64 @ (jnp.exp(-rates_64) * (q_64.T @ w_64)),
            "grad_rates_exact_64": -(q_64.T @ w_64) * (q_64.T @ y0_64) * jnp.exp(-rates_64),
            "y_disc_64": q_work_64 @ (p_vec * (q_work_64.T @ y0_work_64)),
            "grad_y0_disc_64": q_work_64 @ (p_vec * (q_work_64.T @ w_work_64)),
            "grad_r_disc_64": (q_work_64.T @ w_work_64) * (q_work_64.T @ y0_work_64) * dp_vec,
            "y0_norm": float(jnp.linalg.norm(y0_64)),
            "w_norm": float(jnp.linalg.norm(w_64)),
        }


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_stiff_linear_system_exact_expm_values_and_analytical_gradients(
    dtype: DTypeLike,
    factory: type,
) -> None:
    r"""Verify coupled stiff linear IVP ``y' = Q diag(-rates) Q^T y`` against both its
    exact discrete rational stability propagator and continuous ``expm(A)``.
    """
    enable_x64 = dtype == jnp.float64
    grid_count = 64
    ratio = 1e5

    with jax.enable_x64(enable_x64):
        idx_arr = jnp.arange(grid_count + 1, dtype=jnp.int32)
        grid_ts = jax.vmap(
            lambda idx: stiff_mod.grid_time_at_index(
                idx,
                jnp.asarray(0.0, dtype=dtype),
                jnp.asarray(1.0, dtype=dtype),
                num_steps=grid_count,
                grid="geometric",
                geometric_ratio=ratio,
            )
        )(idx_arr)
        hs_actual = jnp.diff(grid_ts)

    oracles = _stiff_linear_propagator_oracles(factory, hs_actual, dtype)
    u_round = 0.5 * float(jnp.finfo(dtype).eps)

    with jax.enable_x64(enable_x64):
        q_mat = jnp.asarray(oracles["q_64"]).astype(dtype)
        rates = jnp.asarray(oracles["rates_64"]).astype(dtype)
        y0 = jnp.asarray(oracles["y0_64"]).astype(dtype)
        w_vec = jnp.asarray(oracles["w_64"]).astype(dtype)
        method = factory(num_steps=grid_count, grid="geometric", geometric_ratio=ratio)

        def linear_rhs(_t: jax.Array, y: jax.Array, r_in: jax.Array) -> jax.Array:
            return (q_mat * (-r_in)) @ (q_mat.T @ y)

        def scalar_obj(y_in: jax.Array, r_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            sol = solve_stiff_ode(
                linear_rhs,
                y_in,
                t0=jnp.asarray(0.0, dtype=dtype),
                t1=jnp.asarray(1.0, dtype=dtype),
                args=r_in,
                method=method,
            )
            yf = sol.fields["y"][-1]
            return jnp.dot(yf, w_vec), yf

        (_, y_num), (g_y0, g_rates) = jax.value_and_grad(scalar_obj, argnums=(0, 1), has_aux=True)(
            y0, rates
        )

    with jax.enable_x64(True):
        y_num_64 = np.asarray(y_num, dtype=np.float64)
        gy0_64 = np.asarray(g_y0, dtype=np.float64)
        gr_64 = np.asarray(g_rates, dtype=np.float64)
        y_disc_ref = np.asarray(oracles["y_disc_64"], dtype=np.float64)
        gy0_disc_ref = np.asarray(oracles["grad_y0_disc_64"], dtype=np.float64)
        gr_disc_ref = np.asarray(oracles["grad_r_disc_64"], dtype=np.float64)

        m_disc_np = np.asarray(oracles["m_disc_64"], dtype=np.float64)
        q_work_np = np.asarray(oracles["q_work_64"], dtype=np.float64)
        dp_np = np.asarray(oracles["dp_vec"], dtype=np.float64)
        y0_np = np.asarray(y0, dtype=np.float64)
        w_np = np.asarray(w_vec, dtype=np.float64)
        y0_norm_1 = float(np.linalg.norm(y0_np, 1))
        w_norm_1 = float(np.linalg.norm(w_np, 1))
        cond_disc_val = (
            float(np.linalg.norm(m_disc_np, 1)) * y0_norm_1 / float(np.linalg.norm(y_disc_ref, 1))
        )
        cond_disc_gy0 = (
            float(np.linalg.norm(m_disc_np.T, 1))
            * w_norm_1
            / float(np.linalg.norm(gy0_disc_ref, 1))
        )
        # Normwise 1-norm condition over z = (y_0, w) for g_r(y_0, w) = (Q^T w) * (Q^T y_0) * dp_vec:
        # kappa_1 = ||[d g_r / d y_0, d g_r / d w]||_1 * (||y_0||_1 + ||w||_1) / ||g_r||_1.
        # Since grad_r_disc_64 already uses dtype-rounded (q_work, y0, w), kappa_1 models internal
        # rounding as a relative backward perturbation of (y_0, w), matching dget04.
        j_gr_y0 = (dp_np * (q_work_np.T @ w_np))[:, None] * q_work_np.T
        j_gr_w = (dp_np * (q_work_np.T @ y0_np))[:, None] * q_work_np.T
        j_gr_zw = np.hstack([j_gr_y0, j_gr_w])
        cond_disc_gr = (
            float(np.linalg.norm(j_gr_zw, 1))
            * (y0_norm_1 + w_norm_1)
            / float(np.linalg.norm(gr_disc_ref, 1))
        )

        # LAPACK dget04: discrete propagator matrix-vector action forward error (1-norm, no dim factor).
        disc_val_ratio = float(np.linalg.norm(y_num_64 - y_disc_ref, 1)) / (
            cond_disc_val * float(np.linalg.norm(y_disc_ref, 1)) * u_round
        )
        disc_gy0_ratio = float(np.linalg.norm(gy0_64 - gy0_disc_ref, 1)) / (
            cond_disc_gy0 * float(np.linalg.norm(gy0_disc_ref, 1)) * u_round
        )
        disc_gr_ratio = float(np.linalg.norm(gr_64 - gr_disc_ref, 1)) / (
            cond_disc_gr * float(np.linalg.norm(gr_disc_ref, 1)) * u_round
        )
        assert disc_val_ratio < 30
        assert disc_gy0_ratio < 30
        assert disc_gr_ratio < 30


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_stiff_linear_system_expm_refinement_monotonicity(factory: type) -> None:
    """Primal and adjoint errors against continuous ``expm(A)`` decrease monotonically."""
    grid_count = 64
    ratio = 1e5
    with jax.enable_x64(True):
        idx_arr = jnp.arange(grid_count + 1, dtype=jnp.int32)
        grid_ts = jax.vmap(
            lambda idx: stiff_mod.grid_time_at_index(
                idx,
                jnp.float64(0.0),
                jnp.float64(1.0),
                num_steps=grid_count,
                grid="geometric",
                geometric_ratio=ratio,
            )
        )(idx_arr)
        oracles = _stiff_linear_propagator_oracles(factory, jnp.diff(grid_ts), jnp.float64)
        y0_norm = float(oracles["y0_norm"])
        w_norm = float(oracles["w_norm"])
        q_64 = jnp.asarray(oracles["q_64"], dtype=jnp.float64)
        r_64 = jnp.asarray(oracles["rates_64"], dtype=jnp.float64)
        y0_ref = jnp.asarray(oracles["y0_64"], dtype=jnp.float64)
        w_ref = jnp.asarray(oracles["w_64"], dtype=jnp.float64)
        val_errs: list[float] = []
        gy0_errs: list[float] = []
        gr_errs: list[float] = []
        for res_n in (64, 128, 256):
            m_res = factory(num_steps=res_n, grid="geometric", geometric_ratio=ratio)

            def obj_res(
                yi: jax.Array, ri: jax.Array, mr: object = m_res
            ) -> tuple[jax.Array, jax.Array]:
                yf_r = solve_stiff_ode(
                    lambda _t, y, rv: (q_64 * (-rv)) @ (q_64.T @ y),
                    yi,
                    t0=0.0,
                    t1=1.0,
                    args=ri,
                    method=mr,  # type: ignore[arg-type]
                ).fields["y"][-1]
                return jnp.dot(yf_r, w_ref), yf_r

            (_, yf_r), (gy0_r, gr_r) = jax.value_and_grad(obj_res, argnums=(0, 1), has_aux=True)(
                y0_ref, r_64
            )
            val_errs.append(float(jnp.linalg.norm(yf_r - oracles["y_exact_64"])))
            gy0_errs.append(float(jnp.linalg.norm(gy0_r - oracles["grad_y0_exact_64"])))
            gr_errs.append(float(jnp.linalg.norm(gr_r - oracles["grad_rates_exact_64"])))

        assert val_errs[2] < val_errs[1] < val_errs[0] < y0_norm
        assert gy0_errs[2] < gy0_errs[1] < gy0_errs[0] < w_norm
        assert gr_errs[2] < gr_errs[1] < gr_errs[0] < w_norm * y0_norm


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_robertson_taylor_remainder_central_diff_and_checkpoint_parity(factory: type) -> None:
    """Adjoint passes Taylor O(eps^2) rate >= 1.9, central diff, and checkpoint parity."""
    with jax.enable_x64(True):
        # Parameterize perturbations multiplicative-positively so y_i(0) > 0 strictly holds
        # (negative y_2(0) triggers finite-time Riccati blow-up in -k_2 y_2^2).
        base_y0 = jnp.array([0.9, 1e-4, 0.1], dtype=jnp.float64)
        rates = jnp.array([0.04, 3e7, 1e4], dtype=jnp.float64)
        weights = jnp.array([0.7, 1e4, 1.3], dtype=jnp.float64)

        def _make_method(*, checkpoint: bool):
            if factory is Kvaerno3:
                # Implicit stage differentiation differentiates the exact stage fixed point;
                # solve stages tighter than 1e-8 so central FD of the primal matches IFT < 1e-8.
                return Kvaerno3(
                    num_steps=96,
                    grid="geometric",
                    geometric_ratio=1e5,
                    checkpoint=checkpoint,
                    newton_iterations=10,
                    newton_rtol=1e-11,
                    newton_atol=1e-11,
                )
            return factory(
                num_steps=96,
                grid="geometric",
                geometric_ratio=1e5,
                checkpoint=checkpoint,
            )

        def loss_ckpt(inputs: tuple[jax.Array, ...]) -> jax.Array:
            log_y, log_scale = inputs
            sol = solve_stiff_ode(
                _robertson_rhs,
                base_y0 * jnp.exp(log_y),
                t0=0.0,
                t1=10.0,
                args=rates * jnp.exp(log_scale),
                method=_make_method(checkpoint=True),
            )
            return jnp.dot(sol.fields["y"][-1], weights)

        def loss_no_ckpt(inputs: tuple[jax.Array, ...]) -> jax.Array:
            log_y, log_scale = inputs
            sol = solve_stiff_ode(
                _robertson_rhs,
                base_y0 * jnp.exp(log_y),
                t0=0.0,
                t1=10.0,
                args=rates * jnp.exp(log_scale),
                method=_make_method(checkpoint=False),
            )
            return jnp.dot(sol.fields["y"][-1], weights)

        zeros = jnp.zeros((3,), dtype=jnp.float64)
        _, taylor_rates = taylor_remainder_rates(loss_ckpt, (zeros, zeros), seed=23)
        assert min(taylor_rates) >= TAYLOR_RATE_FLOOR

        rel_gap = gradient_versus_central_difference(
            loss_ckpt,
            (zeros, zeros),
            step=1e-5,
            seed=29,
        )
        assert rel_gap < 1e-8

        g_ckpt = jax.grad(loss_ckpt)((zeros, zeros))
        g_no_ckpt = jax.grad(loss_no_ckpt)((zeros, zeros))
        # Rematerializing 96 stiff LU-solve steps allows XLA to reassociate per-step cotangents
        # within O(num_steps * eps64).
        for left, right in zip(g_ckpt, g_no_ckpt, strict=True):
            scale = max(float(jnp.max(jnp.abs(left))), 1.0)
            assert float(jnp.max(jnp.abs(left - right))) <= 96.0 * scale * float(
                jnp.finfo(jnp.float64).eps
            )

        check_grads(lambda s: loss_ckpt((zeros, s)), (zeros,), order=1, modes=("rev",))


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_float32_value_and_gradient_accuracy_against_float64_oracle(factory: type) -> None:
    """float32 Robertson state and rate gradients match float64 AD reference cleanly."""
    weights_np = np.array([0.8, 1e3, 1.2], dtype=np.float64)

    def make_loss(dtype: DTypeLike):
        y0 = jnp.array([1.0, 0.0, 0.0], dtype=dtype)
        base_rates = jnp.array([0.04, 3e7, 1e4], dtype=dtype)
        w = jnp.asarray(weights_np, dtype=dtype)
        method = factory(num_steps=96, grid="geometric", geometric_ratio=1e5)

        def loss(log_scale: jax.Array) -> tuple[jax.Array, jax.Array]:
            sol = solve_stiff_ode(
                _robertson_rhs,
                y0,
                t0=jnp.asarray(0.0, dtype=dtype),
                t1=jnp.asarray(10.0, dtype=dtype),
                args=base_rates * jnp.exp(log_scale),
                method=method,
            )
            yf = sol.fields["y"][-1]
            return jnp.dot(yf, w), yf

        return loss

    with jax.enable_x64(True):
        (_, yf_64), grad_64 = jax.value_and_grad(make_loss(jnp.float64), has_aux=True)(
            jnp.zeros((3,), dtype=jnp.float64)
        )

    with jax.enable_x64(False):
        (_, yf_32), grad_32 = jax.value_and_grad(make_loss(jnp.float32), has_aux=True)(
            jnp.zeros((3,), dtype=jnp.float32)
        )

    val_rel = float(np.linalg.norm(np.asarray(yf_32) - np.asarray(yf_64)) / np.linalg.norm(yf_64))
    grad_rel = float(
        np.linalg.norm(np.asarray(grad_32) - np.asarray(grad_64)) / np.linalg.norm(grad_64)
    )
    assert val_rel < 5e-5
    assert grad_rel < 2e-4


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_jit_and_vmap_gradient_ulp_agreement(dtype: DTypeLike, factory: type) -> None:
    """jit(grad) vs eager grad and vmap(grad) vs loop grad agree within ULP budgets."""
    with jax.enable_x64(dtype == jnp.float64):
        y0 = jnp.array([1.0, 1e-4, 0.05], dtype=dtype)
        rates = jnp.array([0.04, 1e5, 1e3], dtype=dtype)
        method = factory(num_steps=64, grid="geometric", geometric_ratio=1e4)

        def loss(components: tuple[jax.Array, ...]) -> jax.Array:
            (y_in,) = components
            sol = solve_stiff_ode(
                _robertson_rhs,
                y_in,
                t0=jnp.asarray(0.0, dtype=dtype),
                t1=jnp.asarray(1.0, dtype=dtype),
                args=rates,
                method=method,
            )
            return jnp.sum(sol.fields["y"][-1] ** 2)

        jit_ulp, vmap_ulp = gradient_transform_agreement(loss, (y0,))
        assert jit_ulp <= JIT_GRADIENT_ULP
        assert vmap_ulp <= VMAP_GRADIENT_ULP


@pytest.mark.parametrize("factory", [Rodas4, Kvaerno3])
def test_nnx_neural_stiff_ude_training_single_compile(factory: type) -> None:
    """An nnx.Module inside a stiff UDE vector field trains under @nnx.jit with 1 compile."""
    y0 = jnp.array([1.0, 0.5], dtype=jnp.float32)
    method = factory(num_steps=24, save=Snapshots(count=6, include_initial=False))

    def true_stiff_ude(_t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
        stiff_linear = jnp.stack([-250.0 * (y[0] - y[1]), -0.8 * y[1]])
        nonlinear_source = jnp.stack([0.0, 0.6 * jnp.tanh(y[0])])
        return stiff_linear + nonlinear_source

    target_traj = solve_stiff_ode(true_stiff_ude, y0, t0=0.0, t1=1.0, method=method).fields["y"]

    residual_net = _StiffNeuralResidual(rngs=nnx.Rngs(3))

    def ude_loss_for_module(mod: _StiffNeuralResidual, y_init: jax.Array) -> jax.Array:
        graphdef, state = nnx.split(mod)

        def rhs(_t: jax.Array, y: jax.Array, s: nnx.State) -> jax.Array:
            merged = nnx.merge(graphdef, s)
            return jnp.stack([-250.0 * (y[0] - y[1]), -0.8 * y[1]]) + merged(y)

        sol = solve_stiff_ode(rhs, y_init, t0=0.0, t1=1.0, args=state, method=method)
        return jnp.mean((sol.fields["y"] - target_traj) ** 2)

    check_parameter_gradients(residual_net, lambda m: ude_loss_for_module(m, y0), modes=("rev",))
    check_input_gradients(residual_net, ude_loss_for_module, y0, modes=("rev",))
    optimizer = nnx.Optimizer(residual_net, optax.adam(2e-2), wrt=nnx.Param)

    @nnx.jit
    def train_step(net: _StiffNeuralResidual, opt: nnx.Optimizer) -> jax.Array:
        graphdef, state = nnx.split(net)

        def loss_from_state(st: nnx.State) -> jax.Array:
            def learned_rhs(_t: jax.Array, y: jax.Array, s: nnx.State) -> jax.Array:
                mod = nnx.merge(graphdef, s)
                stiff_linear = jnp.stack([-250.0 * (y[0] - y[1]), -0.8 * y[1]])
                return stiff_linear + mod(y)

            sol = solve_stiff_ode(
                learned_rhs,
                y0,
                t0=0.0,
                t1=1.0,
                args=st,
                method=method,
            )
            return jnp.mean((sol.fields["y"] - target_traj) ** 2)

        loss_val, grads = jax.value_and_grad(loss_from_state)(state)
        opt.update(net, grads)
        return loss_val

    with expect_compiles(1):
        first_loss = train_step(residual_net, optimizer)
    with expect_compiles(0):
        later_losses = [train_step(residual_net, optimizer) for _ in range(10)]

    assert bool(jnp.isfinite(first_loss))
    assert float(later_losses[-1]) < float(first_loss)


def test_batched_ensemble_profile_report_and_solution_distribution() -> None:
    """256 Robertson trajectories compile once under jit(vmap), report, and aggregate."""
    batch_size = 256
    scales = jnp.linspace(0.8, 1.2, batch_size, dtype=jnp.float32)[:, None]
    rates_a = jnp.array([0.04, 3e7, 1e4], dtype=jnp.float32)[None, :] * scales
    rates_b = rates_a * 1.03
    y0 = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    method = Ros34PW2(num_steps=64, grid="geometric", geometric_ratio=1e6)

    @jax.jit
    def simulate_batch(rate_batch: jax.Array):
        return jax.vmap(
            lambda r: solve_stiff_ode(_robertson_rhs, y0, t0=0.0, t1=100.0, args=r, method=method)
        )(rate_batch)

    with expect_compiles(1):
        sols_a = simulate_batch(rates_a)
    with expect_compiles(0):
        sols_b = simulate_batch(rates_b)

    assert bool(jnp.all(sols_a.is_converged))
    assert sols_b.fields["y"].shape == (batch_size, 1, 3)

    flops = FlopsCounter().count(simulate_batch, rates_a)
    timing = time_calls(lambda: simulate_batch(rates_a), warmup=1, iterations=2)
    assert flops.total_flops > 0
    assert timing.median_sec > 0.0

    rep = timed_solve(
        lambda: solve_stiff_ode(
            _robertson_rhs, y0, t0=0.0, t1=100.0, args=rates_a[0], method=method
        ),
        warmup=1,
        iterations=2,
    )
    assert rep.converged
    sol_1 = solve_stiff_ode(_robertson_rhs, y0, t0=0.0, t1=100.0, args=rates_a[0], method=method)
    sol_2 = solve_stiff_ode(_robertson_rhs, y0, t0=0.0, t1=100.0, args=rates_a[-1], method=method)
    agg = aggregate_solver_solutions([sol_1, sol_2])
    assert agg.fields["y"].shape == (1, 3)
    assert agg.auxiliary_data["uq"]["variance"]["y"].shape == (1, 3)


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_three_group_y0_params_teval_central_finite_difference_parity(factory: type) -> None:
    """3-group (y0, params, t_eval) float64 AD matches central finite differences."""
    with jax.enable_x64(True):

        def nonauto_stiff_rhs(t: jax.Array, y: jax.Array, params: jax.Array) -> jax.Array:
            k_fast, k_slow, forcing = params[0], params[1], params[2]
            return jnp.stack(
                [
                    -k_fast * (y[0] - jnp.cos(forcing * t)) + 0.25 * y[1],
                    -k_slow * y[1] + 0.4 * jnp.sin(forcing * t) * y[0],
                ]
            )

        y0 = jnp.array([1.15, -0.65], dtype=jnp.float64)
        params = jnp.array([40.0, 1.5, 0.9], dtype=jnp.float64)
        t_bounds = jnp.array([0.05, 1.25], dtype=jnp.float64)
        weights = jnp.array(
            [[0.3, -0.2], [0.5, 0.4], [-0.6, 0.8], [0.9, -0.5], [1.1, 0.7]],
            dtype=jnp.float64,
        )
        method = factory(num_steps=64, save=Snapshots(count=4, include_initial=True))

        def loss_three_groups(inputs: tuple[jax.Array, ...]) -> jax.Array:
            y_in, p_in, tb_in = inputs
            sol = solve_stiff_ode(
                nonauto_stiff_rhs,
                y_in,
                t0=tb_in[0],
                t1=tb_in[1],
                args=p_in,
                method=method,
            )
            return jnp.sum(sol.fields["y"] * weights) + 0.1 * jnp.sum(sol.fields["t"] ** 2)

        ad_y0, ad_p, ad_tb = jax.grad(loss_three_groups)((y0, params, t_bounds))
        assert bool(jnp.all(jnp.isfinite(ad_y0)))
        assert bool(jnp.all(jnp.isfinite(ad_p)))

        # Roy (2005, p. 136) admission: for p = 2 central FD, (1/4)^2 = 1/16 > 0.01 whereas
        # h_finest / 16 gives (1/16)^2 = 1/256 < 0.01 while subtraction rounding O(u/h) is
        # nondecreasing in 1/h; empirical Richardson band 1.9 <= r <= 2.15 has no derived
        # truncation basis (field practice surveyed across Rackauckas & Nie 2017; Kidger 2022;
        # Ranocha et al. 2022; Permann et al. 2020; Balay et al. 2024; Ham et al. 2023;
        # Celik et al. 2008; Rider et al. 2016).
        hs_3g = [1.6e-2, 8e-3]
        gaps_3g = [
            gradient_versus_central_difference(
                loss_three_groups,
                (y0, params, t_bounds),
                step=h_val,
                seed=41,
            )
            for h_val in hs_3g
        ]
        f_3g = gradient_versus_central_difference(
            loss_three_groups, (y0, params, t_bounds), step=hs_3g[-1] / 16.0, seed=41
        )
        for gap_h in gaps_3g:
            assert 100 * f_3g < gap_h
        r_3g = math.log2(gaps_3g[0] / gaps_3g[1])
        bar_3g = (f_3g / gaps_3g[0] + f_3g / gaps_3g[1]) / math.log(2.0)
        assert 1.9 <= r_3g <= 2.15, f"r_3g={r_3g:.4f}+-{bar_3g:.4f}"

        def _central_tb(delta_t: float) -> jax.Array:
            return jnp.stack(
                [
                    (
                        loss_three_groups((y0, params, t_bounds.at[idx].add(delta_t)))
                        - loss_three_groups((y0, params, t_bounds.at[idx].add(-delta_t)))
                    )
                    / (2.0 * delta_t)
                    for idx in range(t_bounds.shape[0])
                ]
            )

        errs_tb = [float(jnp.max(jnp.abs(ad_tb - _central_tb(h_val)))) for h_val in hs_3g]
        f_tb = float(jnp.max(jnp.abs(ad_tb - _central_tb(hs_3g[-1] / 16.0))))
        for err_h in errs_tb:
            assert 100 * f_tb < err_h
        r_tb = math.log2(errs_tb[0] / errs_tb[1])
        bar_tb = (f_tb / errs_tb[0] + f_tb / errs_tb[1]) / math.log(2.0)
        assert 1.9 <= r_tb <= 2.15, f"r_tb={r_tb:.4f}+-{bar_tb:.4f}"


def test_kvaerno3_reports_max_iters_with_insufficient_newton_iterations() -> None:
    """Kvaerno3 reports ``Status.MAX_ITERS`` when chord-Newton fails to converge."""
    with jax.enable_x64(True):
        y0 = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        rates = jnp.array([0.04, 3e7, 1e4], dtype=jnp.float64)
        sol_under = solve_stiff_ode(
            _robertson_rhs,
            y0,
            t0=0.0,
            t1=1.0,
            args=rates,
            method=Kvaerno3(num_steps=64, grid="geometric", newton_iterations=1),
        )
        assert int(sol_under.status) == int(Status.MAX_ITERS)
        assert bool(jnp.all(jnp.isfinite(sol_under.fields["y"])))

        sol_ok = solve_stiff_ode(
            _robertson_rhs,
            y0,
            t0=0.0,
            t1=1.0,
            args=rates,
            method=Kvaerno3(num_steps=64, grid="geometric", newton_iterations=8),
        )
        assert int(sol_ok.status) == int(Status.SUCCESS)


def test_stiff_ode_final_norm_at_zero_is_nan_free_under_debug_nans() -> None:
    """``final_norm`` metric at ``y0 = 0`` stays NaN-free under ``jax.debug_nans(True)``."""
    with jax.enable_x64(True), jax.debug_nans(True):

        def rhs(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return -2.0 * y

        def loss_main(y0: jax.Array) -> jax.Array:
            sol = solve_stiff_ode(rhs, y0, t0=0.0, t1=0.5, method=Kvaerno3(num_steps=4))
            return sol.metrics["final_norm"]

        y_zero = jnp.zeros((2,), dtype=jnp.float64)
        _, t_main = jax.jvp(loss_main, (y_zero,), (jnp.ones_like(y_zero),))
        assert bool(jnp.isfinite(t_main))
        g_main = jax.grad(loss_main)(y_zero)
        assert bool(jnp.all(jnp.isfinite(g_main)))


def test_chord_newton_default_atol_floored_by_dtype_and_explicit_atol_preserved() -> None:
    """Default ``atol`` is ``max(1e-8, 100 * eps)`` while explicit ``atol`` is never floored."""
    eps32 = float(jnp.finfo(jnp.float32).eps)
    rtol32, atol32 = stiff_mod.ChordNewtonConfig().resolve_tolerances(jnp.dtype(jnp.float32))
    assert rtol32 == jnp.float32(100.0 * eps32)
    assert atol32 == jnp.float32(100.0 * eps32)
    with jax.enable_x64(True):
        rtol64, atol64 = stiff_mod.ChordNewtonConfig().resolve_tolerances(jnp.dtype(jnp.float64))
        assert rtol64 == jnp.float64(1e-6)
        assert atol64 == jnp.float64(1e-8)
    _, explicit_atol32 = stiff_mod.ChordNewtonConfig(atol=1e-12).resolve_tolerances(
        jnp.dtype(jnp.float32)
    )
    assert explicit_atol32 == jnp.float32(1e-12)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_kvaerno3_unconverged_stage_isolates_nan_tangent_under_vmap(dtype: jnp.dtype) -> None:
    """Every unconverged lane returns non-SUCCESS with NaN JVP; converged lanes stay finite."""
    with jax.enable_x64(True):

        def rhs(_t: jax.Array, y: jax.Array, _a: object) -> jax.Array:
            return -10.0 * (y**3 - y)

        y0_batch = jnp.array([[1.0], [1.05], [2.0]], dtype=dtype)
        tangents = jnp.ones_like(y0_batch)

        def _run_batch(n_iters: int) -> tuple[jax.Array, jax.Array]:
            def _single(y0: jax.Array) -> tuple[jax.Array, jax.Array]:
                sol = solve_stiff_ode(
                    rhs,
                    y0,
                    t0=0.0,
                    t1=0.04,
                    method=Kvaerno3(num_steps=4, newton_iterations=n_iters),
                )
                return sol.fields["y"][-1, 0], sol.status

            (_, statuses), (jvps, _) = jax.vmap(lambda y0, v: jax.jvp(_single, (y0,), (v,)))(
                y0_batch, tangents
            )
            return statuses, jvps

        statuses_tight, jvps_tight = _run_batch(2)
        failed = statuses_tight != int(Status.SUCCESS)
        succeeded = statuses_tight == int(Status.SUCCESS)
        # Liveness: batch contains both converging and non-converging lanes.
        assert bool(jnp.any(failed))
        assert bool(jnp.any(succeeded))
        # Property: NaN tangent occurs if and only if that lane failed to converge.
        assert bool(jnp.array_equal(jnp.isnan(jvps_tight), failed))
        assert bool(jnp.array_equal(jnp.isfinite(jvps_tight), succeeded))

        statuses_full, jvps_full = _run_batch(10)
        assert bool(jnp.all(statuses_full == int(Status.SUCCESS)))
        assert bool(jnp.all(jnp.isfinite(jvps_full)))


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_embedded_error_norm_omitted_by_default_and_validates_tolerances(factory: type) -> None:
    """Default ``rtol=None, atol=None`` omits ``max_error_norm``; invalid tolerances raise."""
    with jax.enable_x64(True):

        def linear_rhs(_t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            return -y

        y0 = jnp.array([1.0], dtype=jnp.float64)
        sol = solve_stiff_ode(linear_rhs, y0, t0=0.0, t1=1.0, method=factory(num_steps=8))
        assert "max_error_norm" not in sol.stats

        with pytest.raises(ValueError, match="both be set or both be None"):
            solve_stiff_ode(linear_rhs, y0, t0=0.0, t1=1.0, method=factory(num_steps=8, rtol=1e-4))
        with pytest.raises(ValueError, match="both be set or both be None"):
            solve_stiff_ode(linear_rhs, y0, t0=0.0, t1=1.0, method=factory(num_steps=8, atol=1e-6))
        with pytest.raises(ValueError, match="finite and strictly positive"):
            solve_stiff_ode(
                linear_rhs, y0, t0=0.0, t1=1.0, method=factory(num_steps=8, rtol=-1e-4, atol=1e-6)
            )
        with pytest.raises(ValueError, match="finite and strictly positive"):
            solve_stiff_ode(
                linear_rhs,
                y0,
                t0=0.0,
                t1=1.0,
                method=factory(num_steps=8, rtol=1e-4, atol=float("inf")),
            )
        with pytest.raises(TypeError, match="not bool"):
            solve_stiff_ode(
                linear_rhs, y0, t0=0.0, t1=1.0, method=factory(num_steps=8, rtol=True, atol=1e-6)
            )


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_embedded_error_norm_flags_robertson_uniform_vs_geometric(factory: type) -> None:
    """Robertson uniform 64-step fails the Hairer-Wanner acceptance test (``> 1``); geometric passes."""
    with jax.enable_x64(True):
        rates = jnp.array([0.04, 3.0e7, 1.0e4], dtype=jnp.float64)
        y0 = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        rtol, atol = 1e-4, 1e-6

        sol_uniform = solve_stiff_ode(
            _robertson_rhs,
            y0,
            t0=0.0,
            t1=40.0,
            args=rates,
            method=factory(num_steps=64, grid="uniform", rtol=rtol, atol=atol),
        )
        assert "max_error_norm" in sol_uniform.stats
        uniform_err = float(sol_uniform.stats["max_error_norm"])
        assert not math.isnan(uniform_err)
        assert uniform_err > 1.0

        sol_geom = solve_stiff_ode(
            _robertson_rhs,
            y0,
            t0=0.0,
            t1=40.0,
            args=rates,
            method=factory(
                num_steps=256, grid="geometric", geometric_ratio=1e6, rtol=rtol, atol=atol
            ),
        )
        assert int(sol_geom.status) == int(Status.SUCCESS)
        geom_err = float(sol_geom.stats["max_error_norm"])
        assert math.isfinite(geom_err)
        assert geom_err < 1.0


@pytest.mark.parametrize(
    ("factory", "expected_order"),
    [
        pytest.param(Ros34PW2, 3.0, id="Ros34PW2-order3"),
        pytest.param(Kvaerno3, 3.0, id="Kvaerno3-order3"),
        pytest.param(Rodas4, 4.0, id="Rodas4-order4"),
    ],
)
def test_embedded_error_estimate_scales_as_h_to_the_p(
    factory: type,
    expected_order: float,
) -> None:
    """Per-step embedded error norm scales as ``h^p`` (p=3 for 3(2), p=4 for 4(3)) on smooth ODE."""
    with jax.enable_x64(True):

        def smooth_rhs(t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            return -y + jnp.sin(t)

        y0 = jnp.array([1.0], dtype=jnp.float64)
        rtol, atol = 1e-4, 1e-6
        step_counts = [8, 16, 32, 64]
        norms = [
            float(
                solve_stiff_ode(
                    smooth_rhs,
                    y0,
                    t0=0.0,
                    t1=1.0,
                    method=factory(num_steps=n, grid="uniform", rtol=rtol, atol=atol),
                ).stats["max_error_norm"]
            )
            for n in step_counts
        ]
        assert all(math.isfinite(v) and v > 0.0 for v in norms)
        assert norms[3] < norms[2] < norms[1] < norms[0]
        # Pairwise halving orders r_k = log2(e(N_k) / e(2 N_k)) approach p at O(h).
        # Verify asymptotic-range contraction first (Roache 1998, V&V in CSE) so an erratic
        # run cannot widen its own bound, then check Richardson's successive-difference bound
        # 2 * |r_last - r_prev| plus the float64 unit-roundoff propagation term.
        rates = [math.log2(norms[k] / norms[k + 1]) for k in range(len(norms) - 1)]
        assert abs(rates[-1] - rates[-2]) < abs(rates[-2] - rates[-3]), (
            f"{factory.__name__}: pairwise orders not contracting asymptotically: rates={rates}"
        )
        u_f64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        round_term = u_f64 * (1.0 / norms[-2] + 1.0 / norms[-1]) / math.log(2.0)
        derived_bound = 2.0 * abs(rates[-1] - rates[-2]) + round_term
        assert abs(rates[-1] - expected_order) <= derived_bound, (
            f"{factory.__name__}: rates={rates}, expected={expected_order}, "
            f"derived_bound={derived_bound:.4f}, norms={norms}"
        )


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_embedded_error_norm_stop_gradient_jit_vmap_and_checkpoint(factory: type) -> None:
    """``max_error_norm`` has zero gradient, leaves state gradients bitwise identical, and traces."""
    with jax.enable_x64(True):

        def linear_rhs(_t: jax.Array, y: jax.Array, rate: jax.Array) -> jax.Array:
            return -rate * y

        y0 = jnp.array([1.0, 2.0], dtype=jnp.float64)
        rate = jnp.array(2.5, dtype=jnp.float64)
        rtol, atol = 1e-4, 1e-6
        method_plain = factory(num_steps=16, checkpoint=True)
        method_ckpt = factory(num_steps=16, checkpoint=True, rtol=rtol, atol=atol)
        method_nockpt = factory(num_steps=16, checkpoint=False, rtol=rtol, atol=atol)

        def err_only(y_in: jax.Array, r_in: jax.Array) -> jax.Array:
            return solve_stiff_ode(
                linear_rhs, y_in, t0=0.0, t1=1.0, args=r_in, method=method_ckpt
            ).stats["max_error_norm"]

        g_y0, g_r = jax.jit(jax.grad(err_only, argnums=(0, 1)))(y0, rate)
        assert bool(jnp.array_equal(g_y0, jnp.zeros_like(y0)))
        assert bool(jnp.array_equal(g_r, jnp.zeros_like(rate)))

        # State gradients with rtol/atol enabled are bitwise identical to rtol=None, atol=None.
        def final_sum(
            y_in: jax.Array, r_in: jax.Array, method_obj: Rodas4 | Ros34PW2 | Kvaerno3
        ) -> jax.Array:
            return jnp.sum(
                solve_stiff_ode(
                    linear_rhs, y_in, t0=0.0, t1=1.0, args=r_in, method=method_obj
                ).fields["y"][-1]
            )

        gp_y0, gp_r = jax.jit(
            jax.grad(lambda y_in, r_in: final_sum(y_in, r_in, method_plain), argnums=(0, 1))
        )(y0, rate)
        ge_y0, ge_r = jax.jit(
            jax.grad(lambda y_in, r_in: final_sum(y_in, r_in, method_ckpt), argnums=(0, 1))
        )(y0, rate)
        assert bool(jnp.array_equal(gp_y0, ge_y0))
        assert bool(jnp.array_equal(gp_r, ge_r))

        # Checkpoint vs non-checkpoint parity and vmap over batch of rates.
        sol_c = jax.jit(
            lambda y_in, r_in: solve_stiff_ode(
                linear_rhs, y_in, t0=0.0, t1=1.0, args=r_in, method=method_ckpt
            )
        )(y0, rate)
        sol_nc = jax.jit(
            lambda y_in, r_in: solve_stiff_ode(
                linear_rhs, y_in, t0=0.0, t1=1.0, args=r_in, method=method_nockpt
            )
        )(y0, rate)
        assert float(sol_c.stats["max_error_norm"]) == float(sol_nc.stats["max_error_norm"])

        rates_batch = jnp.array([1.0, 2.5, 5.0], dtype=jnp.float64)
        vmapped_errs = jax.jit(
            jax.vmap(
                lambda r_in: solve_stiff_ode(
                    linear_rhs, y0, t0=0.0, t1=1.0, args=r_in, method=method_ckpt
                ).stats["max_error_norm"]
            )
        )(rates_batch)
        assert vmapped_errs.shape == (3,)
        assert bool(jnp.all(jnp.isfinite(vmapped_errs)))
        assert float(vmapped_errs[2]) > float(vmapped_errs[0]) > 0.0


@pytest.mark.parametrize(
    ("dtype", "real_dtype"),
    [
        pytest.param(jnp.complex64, jnp.float32, id="complex64"),
        pytest.param(jnp.complex128, jnp.float64, id="complex128"),
    ],
)
def test_weighted_rms_error_norm_complex_matches_scipy_and_is_real(
    dtype: DTypeLike,
    real_dtype: DTypeLike,
) -> None:
    """Complex states produce a real weighted RMS norm matching SciPy's ``solve_ivp`` formula."""
    with jax.enable_x64(dtype == jnp.complex128), jax.numpy_dtype_promotion("strict"):
        err_np = np.array([3.0e-5 - 4.0e-5j, -1.0e-5 + 2.0e-5j, 0.0 + 5.0e-5j], dtype=np.complex128)
        y_prev_np = np.array([1.0 + 0.5j, -0.25 + 1.5j, 0.2 - 0.1j], dtype=np.complex128)
        y_next_np = np.array([0.8 + 0.6j, -0.3 + 1.4j, 0.25 - 0.05j], dtype=np.complex128)
        rtol, atol = 1e-6, 1e-9

        # SciPy reference: scipy/integrate/_ivp/rk.py:146 and _ivp/common.py:63-65.
        scale_ref = atol + np.maximum(np.abs(y_prev_np), np.abs(y_next_np)) * rtol
        expected = float(np.linalg.norm(err_np / scale_ref) / math.sqrt(err_np.size))

        err = jnp.asarray(err_np, dtype=dtype)
        y_prev = jnp.asarray(y_prev_np, dtype=dtype)
        y_next = jnp.asarray(y_next_np, dtype=dtype)

        norm_val = jax.jit(
            lambda e, yp, yn: stiff_mod.weighted_rms_error_norm(e, yp, yn, rtol=rtol, atol=atol)
        )(err, y_prev, y_next)
        assert norm_val.dtype == jnp.dtype(real_dtype)
        assert norm_val.shape == ()
        u_real = 0.5 * float(jnp.finfo(real_dtype).eps)
        # Forward rounding across abs, scale, division, mean of squares, and sqrt is O(10 u).
        assert abs(float(norm_val) - expected) <= 30.0 * u_real * expected

        # Non-finite complex input maps to real +inf without NaN.
        nan_norm = stiff_mod.weighted_rms_error_norm(
            err.at[0].set(jnp.asarray(complex(float("nan"), 1.0), dtype=dtype)),
            y_prev,
            y_next,
            rtol=rtol,
            atol=atol,
        )
        assert nan_norm.dtype == jnp.dtype(real_dtype)
        assert bool(jnp.isposinf(nan_norm))

        # stop_gradient gives zero real/complex gradient through complex inputs.
        g_err = jax.grad(
            lambda e: stiff_mod.weighted_rms_error_norm(e, y_prev, y_next, rtol=rtol, atol=atol)
        )(err)
        assert bool(jnp.array_equal(g_err, jnp.zeros_like(err)))


@pytest.mark.parametrize("factory", ALL_STIFF_FACTORIES)
def test_complex_stiff_ode_preserves_real_time_grid_and_real_max_error_norm(factory: type) -> None:
    """Complex ODEs keep real ``fields['t']`` and real ``max_error_norm`` under strict promotion."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
        lam = jnp.asarray(-1.0 + 2.0j, dtype=jnp.complex128)
        y0 = jnp.array([1.0 + 0.5j], dtype=jnp.complex128)

        def linear_complex_rhs(_t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            return lam * y

        def nonauto_complex_rhs(t: jax.Array, y: jax.Array, _a: None) -> jax.Array:
            assert t.dtype == jnp.float64
            return lam * y + jnp.sin(t).astype(jnp.complex128)

        save = Snapshots(count=4, include_initial=True)
        sol_plain = jax.jit(
            lambda y_in: solve_stiff_ode(
                linear_complex_rhs,
                y_in,
                t0=0.0,
                t1=1.0,
                method=factory(num_steps=64, save=save),
            )
        )(y0)
        assert sol_plain.fields["t"].dtype == jnp.float64
        expected_ts = jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64)
        assert bool(jnp.array_equal(sol_plain.fields["t"], expected_ts))
        assert "max_error_norm" not in sol_plain.stats
        y_exact = y0 * jnp.exp(lam)
        # 64 steps of a >=3rd-order method with |h*lam| < 0.04 achieves < 1e-5 global error.
        assert float(jnp.abs(sol_plain.fields["y"][-1, 0] - y_exact[0])) < 1e-5

        sol_err = jax.jit(
            lambda y_in: solve_stiff_ode(
                nonauto_complex_rhs,
                y_in,
                t0=0.0,
                t1=1.0,
                method=factory(num_steps=64, rtol=1e-6, atol=1e-9),
            )
        )(y0)
        assert sol_err.fields["t"].dtype == jnp.float64
        assert int(sol_err.status) == int(Status.SUCCESS)
        err_norm = sol_err.stats["max_error_norm"]
        assert err_norm.dtype == jnp.float64
        assert math.isfinite(float(err_norm))
        assert float(err_norm) > 0.0

        g_y0 = jax.jit(
            jax.grad(
                lambda y_in: solve_stiff_ode(
                    linear_complex_rhs,
                    y_in,
                    t0=0.0,
                    t1=1.0,
                    method=factory(num_steps=64, rtol=1e-6, atol=1e-9),
                ).stats["max_error_norm"]
            )
        )(y0)
        assert bool(jnp.array_equal(g_y0, jnp.zeros_like(y0)))

        # Event-driven driver also keeps real time grid and real max_error_norm for complex y0.
        sol_evt = jax.jit(
            lambda y_in: stiff_mod.solve_event_stiff_ode(
                linear_complex_rhs,
                y_in,
                t0=0.0,
                save_ts=jnp.array([0.5, 1.0], dtype=jnp.float64),
                method=factory(num_steps=16, rtol=1e-6, atol=1e-9),
            )
        )(y0)
        assert sol_evt.fields["t"].dtype == jnp.float64
        assert sol_evt.stats["max_error_norm"].dtype == jnp.float64
        assert math.isfinite(float(sol_evt.stats["max_error_norm"]))
        assert float(sol_evt.stats["max_error_norm"]) > 0.0
