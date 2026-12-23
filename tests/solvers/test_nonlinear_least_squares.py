"""Verification suite for pure-JAX Levenberg-Marquardt nonlinear least squares.

Covers three verification pillars:
1. Numerical and theoretical accuracy in ``float32`` and ``float64`` for both primal
   solutions and reverse-mode gradients (closed-form weighted linear least squares,
   exact ``1 / 1.1`` nonzero-residual strong-convexity minimiser and full-Hessian IFT
   sensitivity bounds, pyadjoint Taylor remainder convergence rate >= 1.9 on
   non-zero-residual nonlinear curves, ill-conditioned ``float32`` QR vs Cholesky
   comparison, and ``float32``-vs-``float64`` accuracy).
2. JAX and ``flax.nnx`` transformation compatibility (``jit``/``vmap`` ULP gradient
   agreement, ``expect_compiles`` single-trace caching, ``check_input_gradients``, and
   end-to-end ``@nnx.jit`` + ``nnx.Optimizer`` bi-level module training).
3. Speed, FLOP accounting, and architectural contracts (10,000-curve batched ``vmap``
   fit timed via ``calibrax.profiling.time_calls`` + ``FlopsCounter``, declared import
   isolation, and ``opifex.core.solver`` / ``SolutionDistribution`` integration).
"""

import typing
from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from calibrax.profiling import FlopsCounter, time_calls
from flax import nnx
from jax.test_util import check_grads
from substrax.jacobians import JacobianMode
from substrax.solver import is_successful, Status
from substrax.testing.compiles import expect_compiles
from substrax.testing.gradients import check_input_gradients, check_parameter_gradients
from tests.core.solver._import_isolation import assert_allowed_imports
from tests.fields.staggered_support import (
    gradient_transform_agreement,
    gradient_versus_central_difference,
    JIT_GRADIENT_ULP,
    TAYLOR_RATE_FLOOR,
    taylor_remainder_rates,
)
from tests.jaxpr_intermediates import intermediate_shapes
from tests.unrolled_differentiation_support import unrolled_fd_defect_check

import opifex.solvers.nonlinear_least_squares as nls_mod
from opifex.capabilities import UQ_CAPABILITIES
from opifex.core.solver import (
    dense_tangent_solve,
    ForwardMode,
    ImplicitAdjoint,
    IncompatibleProblemError,
    Problem,
    RecursiveCheckpointAdjoint,
    Solution,
    solve,
)
from opifex.core.solver.report import timed_solve
from opifex.optimization.second_order.config import GaussNewtonConfig
from opifex.optimization.second_order.wrappers import (
    BFGSSolver,
    create_gauss_newton_solver,
    create_levenberg_marquardt_solver,
)
from opifex.solvers import (
    levenberg_marquardt,
    LevenbergMarquardt,
    NonlinearLeastSquaresProblem,
    SOLVER_CAPABILITIES,
)
from opifex.solvers.nonlinear_least_squares import LinearSolverKind
from opifex.uncertainty.scientific.solutions import aggregate_solver_solutions


class _ForeignProblem(Problem):
    """Unrelated problem type used to verify runtime problem-family rejection."""

    x: jax.Array


def _hill_4pl(params: jax.Array, log_conc: jax.Array) -> jax.Array:
    """Evaluate 4-parameter Hill curve ``bottom + (top - bottom) / (1 + 10^((ec50 - x) * h))``."""
    bottom, top, log_ec50, hill = params[0], params[1], params[2], params[3]
    exponent = jnp.clip((log_ec50 - log_conc) * hill, -30.0, 30.0)
    return bottom + (top - bottom) / (1.0 + jnp.power(10.0, exponent))


def _hill_residual(params: jax.Array, data: tuple[jax.Array, jax.Array]) -> jax.Array:
    """Residual vector ``model(params, log_conc) - y_obs``."""
    log_conc, y_obs = data
    return _hill_4pl(params, log_conc) - y_obs


class _ObservationWeightNet(nnx.Module):
    """Small NNX module predicting positive observation weights for bi-level fitting."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.hidden = nnx.Linear(1, 8, rngs=rngs)
        self.head = nnx.Linear(8, 1, rngs=rngs)

    def __call__(self, log_conc: jax.Array) -> jax.Array:
        features = nnx.tanh(self.hidden(log_conc[:, None]))
        return jax.nn.softplus(self.head(features).squeeze(-1)) + 0.1


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


def test_nls_import_isolation_and_capability_contracts() -> None:
    """Module imports only declared JAX/Flax/Optax/substrax/Opifex foundations and registers
    capabilities. substrax builds its Jacobians, as it runs the adjoints' loops."""
    source = Path(nls_mod.__file__).read_text(encoding="utf-8")
    allowed_roots = {
        "__future__",
        "collections",
        "flax",
        "jax",
        "opifex",
        "optax",
        "substrax",
        "typing",
    }
    assert_allowed_imports(nls_mod, allowed_roots)
    assert "TYPE_CHECKING" not in source
    for obj in (NonlinearLeastSquaresProblem, LevenbergMarquardt, levenberg_marquardt):
        assert typing.get_type_hints(obj)
    assert "solver:LevenbergMarquardt" in SOLVER_CAPABILITIES
    assert "solver:LevenbergMarquardt" in UQ_CAPABILITIES

    with pytest.raises(IncompatibleProblemError, match="NonlinearLeastSquaresProblem"):
        solve(_ForeignProblem(x=jnp.ones((2,))), LevenbergMarquardt())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"max_iterations": 0}, "at least 1"),
        ({"lsmr_iterations": 0}, "at least 1"),
        ({"gtol": 0.0}, "strictly positive"),
        ({"xtol": -1e-6}, "strictly positive"),
        ({"ftol": 0.0}, "strictly positive"),
        ({"initial_damping": 0.0}, "strictly positive"),
        ({"damping_up": 1.0}, "damping_up"),
        ({"damping_down": 1.0}, "damping_down"),
        ({"linear_solver": "svd"}, "linear_solver"),
        ({"scaling": "none"}, "scaling"),
        ({"jacobian_mode": "sideways"}, "jacobian_mode"),
        ({"jacobian_batch_size": 0}, "jacobian_batch_size"),
    ],
)
def test_invalid_configuration_rejected_eagerly(kwargs: dict[str, object], pattern: str) -> None:
    """Invalid static hyperparameters fail fast before tracing."""
    prob = NonlinearLeastSquaresProblem(
        residual_fn=lambda th: th - 1.0,
        initial_params=jnp.zeros((2,)),
    )
    method = LevenbergMarquardt(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=pattern):
        solve(prob, method)


class _Build(typing.NamedTuple):
    """How the solver builds J: per point (``blockwise``) or over the whole residual."""

    blockwise: bool
    mode: JacobianMode = "auto"
    batch_size: int | None = None
    groups: int = 1


_BUILDS = {
    "whole": _Build(blockwise=False),
    "whole-chunked": _Build(blockwise=False, batch_size=2),
    "blockwise": _Build(blockwise=True),
    "blockwise-forward-chunked": _Build(blockwise=True, mode="forward", batch_size=4),
    "blockwise-reverse-chunked": _Build(blockwise=True, mode="reverse", batch_size=4),
    "two-groups": _Build(blockwise=True, groups=2),
    "two-groups-reverse-chunked": _Build(blockwise=True, mode="reverse", batch_size=1, groups=2),
}


def _fit_linear(
    design: jax.Array,
    y_obs: jax.Array,
    weights: jax.Array | None,
    method: LevenbergMarquardt,
    build: _Build,
) -> Solution:
    """Fit ``design @ theta = y`` with J built as ``build`` says: whole or one row per block."""
    method = method.replace(jacobian_mode=build.mode, jacobian_batch_size=build.batch_size)
    theta0 = jnp.zeros((design.shape[1],), dtype=design.dtype)
    if build.blockwise and build.groups == 2:
        # Rows 0-1 one per block, rows 2-5 two per block: groups of different block sizes.
        return levenberg_marquardt(
            (
                lambda th, row_y: jnp.atleast_1d(row_y[0] @ th - row_y[1]),
                lambda th, rows_y: rows_y[0] @ th - rows_y[1],
            ),
            theta0,
            data=((design[:2], y_obs[:2]), (design[2:].reshape(2, 2, -1), y_obs[2:].reshape(2, 2))),
            weights=weights,
            blockwise=True,
            method=method,
        )
    if build.blockwise:
        return levenberg_marquardt(
            (lambda th, row_y: jnp.atleast_1d(row_y[0] @ th - row_y[1]),),
            theta0,
            data=((design, y_obs),),
            weights=weights,
            blockwise=True,
            method=method,
        )
    return levenberg_marquardt(
        lambda th, y_t: design @ th - y_t, theta0, data=y_obs, weights=weights, method=method
    )


@pytest.mark.parametrize("build", list(_BUILDS.values()), ids=list(_BUILDS))
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("linear_solver", ["qr", "cholesky", "lsmr"])
def test_exact_weighted_linear_least_squares_values_and_jacobians(
    dtype: jnp.dtype,
    linear_solver: LinearSolverKind,
    build: _Build,
) -> None:
    """Linear WLS matches closed-form normal equations for both values and d(theta*)/dy,
    whichever way J is built."""
    enable_x64 = dtype == jnp.float64
    with jax.enable_x64(enable_x64):
        design = jnp.asarray(
            [
                [1.0, -0.8, 0.64],
                [1.0, -0.4, 0.16],
                [1.0, 0.0, 0.0],
                [1.0, 0.3, 0.09],
                [1.0, 0.7, 0.49],
                [1.0, 1.1, 1.21],
            ],
            dtype=dtype,
        )
        weights = jnp.asarray([1.0, 2.0, 0.5, 1.5, 3.0, 1.2], dtype=dtype)
        y_obs = jnp.asarray([2.1, 1.3, 0.9, 1.2, 2.4, 4.1], dtype=dtype)
        xtw = design.T * weights[None, :]
        xtwx = xtw @ design
        u_work = 0.5 * float(jnp.finfo(dtype).eps)

        method = LevenbergMarquardt(
            max_iterations=50,
            gtol=u_work,
            xtol=u_work,
            ftol=u_work,
            initial_damping=1e-6,
            linear_solver=linear_solver,
            lsmr_iterations=24,
        )

        def fit_params(y_in: jax.Array) -> jax.Array:
            return _fit_linear(design, y_in, weights, method, build).fields["params"]

        sol_primal = _fit_linear(design, y_obs, weights, method, build)
        assert bool(sol_primal.is_converged)
        assert int(sol_primal.stats["num_iterations"]) >= 1
        theta_hat = sol_primal.fields["params"]
        jac_hat = jax.jacrev(fit_params)(y_obs)

        with jax.enable_x64(True):
            design_64 = np.asarray(design, dtype=np.float64)
            w_sqrt_64 = np.sqrt(np.asarray(weights, dtype=np.float64))
            a_w_64 = w_sqrt_64[:, None] * design_64
            y_64 = np.asarray(y_obs, dtype=np.float64)
            b_w_64 = w_sqrt_64 * y_64
            xtw_64 = np.asarray(xtw, dtype=np.float64)
            xtwx_64 = np.asarray(xtwx, dtype=np.float64)
            th_64 = np.asarray(theta_hat, dtype=np.float64)
            exact_th_64 = np.linalg.solve(xtwx_64, xtw_64 @ y_64)
            exact_jac_64 = np.linalg.solve(xtwx_64, xtw_64)
            cond_xtwx_1 = float(np.linalg.cond(xtwx_64, 1))
            r_w_64 = b_w_64 - a_w_64 @ th_64

        # LAPACK dqrt17 (IRESID=2): nonzero-residual weighted least-squares optimality (max(6, 3, 1)).
        bwd_ratio = float(np.linalg.norm(r_w_64.reshape(1, -1) @ a_w_64, 1)) / (
            float(np.linalg.norm(a_w_64, 1))
            * float(np.linalg.norm(r_w_64, np.inf))
            * max(6, 3, 1)
            * u_work
        )
        # LAPACK dget04: weighted least-squares forward error (1-norm, kappa_1, no dim factor).
        fwd_ratio = float(np.linalg.norm(th_64 - exact_th_64, 1)) / (
            cond_xtwx_1 * float(np.linalg.norm(exact_th_64, 1)) * u_work
        )
        jac_ratio = float(
            np.linalg.norm(
                np.ravel(np.asarray(jac_hat, dtype=np.float64)) - np.ravel(exact_jac_64), 1
            )
        ) / (cond_xtwx_1 * float(np.linalg.norm(np.ravel(exact_jac_64), 1)) * u_work)
        assert bwd_ratio < _LAPACK_C
        assert fwd_ratio < _LAPACK_C
        assert jac_ratio < _LAPACK_C


def test_qr_outperforms_cholesky_on_ill_conditioned_float32_jacobian() -> None:
    """Householder QR solves the Lauchli (1961) matrix in 1 step where J^T J rounds singular."""
    with jax.enable_x64(False):
        # Lauchli (1961) / Golub & Van Loan Example 5.3.2: delta = 2e-4 has delta^2 = 4e-8
        # < 0.5 * eps32, so A^T A rounds to [[1, 1], [1, 1]] (rank 1) in float32 while QR
        # preserves delta in A directly on a single Gauss-Newton step.
        delta = jnp.float32(2e-4)
        a_32 = jnp.array([[1.0, 1.0], [delta, 0.0], [0.0, delta]], dtype=jnp.float32)
        theta_true_32 = jnp.array([2.0, -1.0], dtype=jnp.float32)
        b_32 = jnp.array([1.0, 2.0 * delta, -delta], dtype=jnp.float32)
        init_32 = jnp.zeros((2,), dtype=jnp.float32)

        sol_qr = levenberg_marquardt(
            lambda th, rhs: a_32 @ th - rhs,
            init_32,
            data=b_32,
            method=LevenbergMarquardt(
                max_iterations=1,
                gtol=1e-12,
                xtol=1e-12,
                ftol=1e-12,
                initial_damping=1e-12,
                linear_solver="qr",
                scaling="identity",
            ),
        )
        sol_cho = levenberg_marquardt(
            lambda th, rhs: a_32 @ th - rhs,
            init_32,
            data=b_32,
            method=LevenbergMarquardt(
                max_iterations=1,
                gtol=1e-12,
                xtol=1e-12,
                ftol=1e-12,
                initial_damping=1e-12,
                linear_solver="cholesky",
                scaling="identity",
            ),
        )
        err_cho = float(jnp.linalg.norm(sol_cho.fields["params"] - theta_true_32))
        u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
        a_lauchli_64 = np.asarray(a_32, dtype=np.float64)
        cond_a_1 = float(
            np.linalg.norm(a_lauchli_64, 1) * np.linalg.norm(np.linalg.pinv(a_lauchli_64), 1)
        )
        theta_true_64 = np.asarray(theta_true_32, dtype=np.float64)
        err_qr_1 = float(
            np.linalg.norm(np.asarray(sol_qr.fields["params"], dtype=np.float64) - theta_true_64, 1)
        )
        # LAPACK dget04: consistent least-squares forward error (1-norm, kappa_1, no dim factor).
        qr_ratio = err_qr_1 / (cond_a_1 * float(np.linalg.norm(theta_true_64, 1)) * u_32)
        assert qr_ratio < _LAPACK_C
        assert err_cho > 1.0


def _verify_1_over_1_1_method(
    method: LevenbergMarquardt,
    residual_fn: typing.Callable[[jax.Array, tuple[jax.Array, jax.Array]], jax.Array],
    theta0: jax.Array,
    a_vec: jax.Array,
    b_vec: jax.Array,
    c_vec: jax.Array,
    s_zero: jax.Array,
    dtype: jnp.dtype,
) -> None:
    """Assert LAPACK dqrt17 optimality and dget04 forward/IFT bounds."""
    u_round = 0.5 * float(jnp.finfo(dtype).eps)
    sol = levenberg_marquardt(residual_fn, theta0, data=(c_vec, s_zero), method=method)
    assert bool(sol.is_converged)
    assert int(sol.stats["num_iterations"]) >= 1

    th_64 = np.asarray(sol.fields["params"], dtype=np.float64)
    c_64 = np.asarray(c_vec, dtype=np.float64)
    a_64 = np.asarray(a_vec, dtype=np.float64)
    b_64 = np.asarray(b_vec, dtype=np.float64)
    th_star_64 = c_64 / 1.1
    u_64_vec = 1.1 * th_64 - c_64
    r_top_64 = np.sqrt(2.0 * a_64) * u_64_vec
    r_bot_64 = np.sqrt(2.0) * (0.1 * (u_64_vec**2) + b_64)
    r_64 = np.concatenate([r_top_64, r_bot_64])
    j_top_64 = np.diag(1.1 * np.sqrt(2.0 * a_64))
    j_bot_64 = np.diag(1.1 * np.sqrt(2.0) * 0.2 * u_64_vec)
    j_64 = np.vstack([j_top_64, j_bot_64])
    dist_1 = float(np.linalg.norm(th_64 - th_star_64, 1))
    with localcontext() as ctx:
        ctx.prec = 60
        exact_cost = float(sum(Decimal(float(x)) ** 2 for x in b_64))
    # At the minimiser 1.1 theta = c the minimum cost is sum_i b_i^2 for any a, c and s
    # (the residual above), so a, c and s have zero partials and kappa over b is 2.
    with jax.enable_x64(True):
        b_in_64 = jnp.asarray(b_64, dtype=jnp.float64)
        cost_grad = jax.grad(lambda b_in: jnp.sum(b_in * b_in))(b_in_64)
        cond_cost_1 = max(1.0, float(jnp.sum(jnp.abs(cost_grad) * jnp.abs(b_in_64))) / exact_cost)
    th_star_norm_1 = float(np.linalg.norm(th_star_64, 1))
    hess_star_diag = 2.0 * (1.1**2) * (a_64 + b_64 / 5.0)
    cond_h = float(np.max(hess_star_diag) / np.min(hess_star_diag))
    exact_jac_c_64 = np.eye(3, dtype=np.float64) / 1.1
    exact_jac_s_64 = np.diag(1.0 / (2.2 * (a_64 + b_64 / 5.0)))

    # Mixed condition of the minimum cost sum(b_i^2) is kappa = 2.0, derived above (Gohberg &
    # Koltracht 1993, Eq. 2.7; Beltrán, Noferini & Vannieuwenhoven 2024, Thm. 5.11).
    cost_ratio = abs(float(np.asarray(sol.metrics["cost"], dtype=np.float64)) - exact_cost) / (
        cond_cost_1 * exact_cost * u_round
    )
    assert cost_ratio < _LAPACK_C
    # LAPACK dqrt17 (IRESID=2): nonzero-residual least-squares optimality (max(6, 3, 1)).
    opt_ratio = float(np.linalg.norm(r_64.reshape(1, -1) @ j_64, 1)) / (
        float(np.linalg.norm(j_64, 1))
        * float(np.linalg.norm(r_64, np.inf))
        * max(6, 3, 1)
        * u_round
    )
    assert opt_ratio < _LAPACK_C
    # LAPACK dget04: nonlinear least-squares minimizer forward error (1-norm, kappa_1, no dim factor).
    assert dist_1 / (cond_h * th_star_norm_1 * u_round) < _LAPACK_C

    jac_c, jac_s = jax.jacrev(
        lambda c_in, s_in, m=method: levenberg_marquardt(
            residual_fn, theta0, data=(c_in, s_in), method=m
        ).fields["params"],
        argnums=(0, 1),
    )(c_vec, s_zero)

    for jac_num, jac_ref_np in ((jac_c, exact_jac_c_64), (jac_s, exact_jac_s_64)):
        jac_num_flat = np.ravel(np.asarray(jac_num, dtype=np.float64))
        jac_ref_flat = np.ravel(jac_ref_np)
        ref_norm_1 = float(np.linalg.norm(jac_ref_flat, 1))
        err_norm_1 = float(np.linalg.norm(jac_num_flat - jac_ref_flat, 1))
        # LAPACK dget04: full-Hessian IFT Jacobian forward error (1-norm, kappa_1, no dim factor).
        assert err_norm_1 / (cond_h * ref_norm_1 * u_round) < _LAPACK_C


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("linear_solver", ["qr", "cholesky", "lsmr"])
def test_nonzero_residual_exact_1_over_1_1_minimiser_and_full_hessian_ift(
    dtype: jnp.dtype,
    linear_solver: LinearSolverKind,
) -> None:
    r"""Verify nonzero-residual nonlinear least squares against exact closed-form solution.

    Consider residual ``r(theta, c, s)`` in ``R^{2d}`` with ``u = 1.1 * theta - c``:
      ``r_top = sqrt(2 a) * u - s / sqrt(2 a)``,
      ``r_bot = sqrt(2) * (0.1 * u^2 + b)``  (with ``a_i, b_i > 0``).
    At ``s = 0``, ``0.5 * ||r||_2^2 = sum_i a_i u_i^2 + sum_i (0.1 u_i^2 + b_i)^2`` is
    strictly strongly convex with global modulus ``mu = 2 * 1.1^2 * min_i(a_i + b_i / 5)``,
    unique minimiser ``theta*(c, 0) = c / 1.1`` with strictly nonzero residual cost
    ``sum_i b_i^2``, exact ``d(theta*)/dc = (1 / 1.1) I``, and exact full-Hessian IFT
    sensitivity ``d(theta*)/ds|_{s=0} = diag(1 / (2.2 * (a_i + b_i / 5)))`` (which differs
    from the Gauss-Newton ``J^T J`` inverse ``diag(1 / (2.2 * a_i))`` whenever ``b_i > 0``).
    """
    enable_x64 = dtype == jnp.float64
    with jax.enable_x64(enable_x64):
        u_round = 0.5 * float(jnp.finfo(dtype).eps)
        a_vec = jnp.array([1.0, 2.0, 1.5], dtype=dtype)
        b_vec = jnp.array([2.5, 1.5, 2.0], dtype=dtype)
        c_vec = jnp.array([1.3, -2.1, 0.8], dtype=dtype)
        s_zero = jnp.zeros(3, dtype=dtype)
        theta0 = jnp.zeros(3, dtype=dtype)

        def residual_fn(theta: jax.Array, data: tuple[jax.Array, jax.Array]) -> jax.Array:
            c_in, s_in = data
            u = jnp.asarray(1.1, dtype=dtype) * theta - c_in
            sqrt_2a = jnp.sqrt(2.0 * a_vec)
            r_top = sqrt_2a * u - s_in / sqrt_2a
            r_bot = jnp.sqrt(jnp.asarray(2.0, dtype=dtype)) * (
                jnp.asarray(0.1, dtype=dtype) * (u * u) + b_vec
            )
            return jnp.concatenate([r_top, r_bot])

        methods = [
            LevenbergMarquardt(
                max_iterations=80,
                gtol=u_round,
                xtol=u_round,
                ftol=u_round,
                linear_solver=linear_solver,
                lsmr_iterations=48,
            )
        ]
        if linear_solver == "qr":
            gn_cfg = GaussNewtonConfig(max_iterations=80, rtol=u_round, atol=u_round)
            methods.append(create_gauss_newton_solver(gn_cfg))
            methods.append(create_levenberg_marquardt_solver(gn_cfg))

        for method in methods:
            _verify_1_over_1_1_method(
                method, residual_fn, theta0, a_vec, b_vec, c_vec, s_zero, dtype
            )


@pytest.mark.parametrize("linear_solver", ["qr", "cholesky", "lsmr"])
def test_nonzero_residual_implicit_diff_taylor_test_and_central_diff(
    linear_solver: LinearSolverKind,
) -> None:
    """Taylor remainder must converge at O(eps^2) (rate >= 1.9) on noisy nonlinear fits."""
    with jax.enable_x64(True):
        log_conc = jnp.linspace(-8.5, -4.5, 10, dtype=jnp.float64)
        true_params = jnp.array([8.0, 92.0, -6.4, 1.25], dtype=jnp.float64)
        perturbation = jnp.array([1.8, -2.1, 1.4, -1.9, 2.2, -1.5, 1.1, -2.0, 1.7, -1.3])
        y_obs = _hill_4pl(true_params, log_conc) + perturbation
        weights = jnp.linspace(0.7, 1.4, 10, dtype=jnp.float64)
        init_params = jnp.array([5.0, 95.0, -6.2, 1.0], dtype=jnp.float64)
        probe = jnp.array([0.3, -0.2, 1.4, 0.7], dtype=jnp.float64)

        method = LevenbergMarquardt(
            max_iterations=100,
            gtol=1e-13,
            xtol=1e-14,
            ftol=1e-14,
            linear_solver=linear_solver,
            lsmr_iterations=64,
            adjoint=ImplicitAdjoint(),
        )

        def scalar_loss(inputs: tuple[jax.Array, ...]) -> jax.Array:
            (y_in, w_in) = inputs
            sol = levenberg_marquardt(
                _hill_residual,
                init_params,
                data=(log_conc, y_in),
                weights=w_in,
                method=method,
            )
            return jnp.dot(sol.fields["params"], probe)

        _, rates = taylor_remainder_rates(scalar_loss, (y_obs, weights), seed=13)
        assert min(rates) >= TAYLOR_RATE_FLOOR

        rel_gap = gradient_versus_central_difference(
            scalar_loss,
            (y_obs, weights),
            step=1e-4,
            seed=19,
        )
        assert rel_gap < 1e-8
        check_grads(
            lambda y_in: scalar_loss((y_in, weights)), (y_obs,), order=1, modes=("fwd", "rev")
        )


def test_float32_value_and_gradient_accuracy_against_float64_oracle() -> None:
    """float32 primal fit and implicit gradient agree with float64 oracle within cond*eps32."""
    log_conc_64 = np.linspace(-8.5, -4.5, 12, dtype=np.float64)
    y_64 = (
        10.0
        + 80.0 / (1.0 + 10.0 ** ((-6.5 - log_conc_64) * 1.2))
        + np.array([0.8, -0.9, 0.5, -0.7, 1.1, -0.6, 0.4, -0.8, 0.9, -0.5, 0.6, -0.7])
    )
    init_64 = np.array([5.0, 90.0, -6.2, 1.0], dtype=np.float64)
    probe_64 = np.array([0.2, -0.1, 1.5, 0.8], dtype=np.float64)

    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        method_64 = LevenbergMarquardt(max_iterations=80, gtol=u_64, xtol=u_64, ftol=u_64)
        sol_64 = levenberg_marquardt(
            _hill_residual,
            jnp.asarray(init_64),
            data=(jnp.asarray(log_conc_64), jnp.asarray(y_64)),
            method=method_64,
        )
        grad_64 = jax.grad(
            lambda y_in: jnp.dot(
                levenberg_marquardt(
                    _hill_residual,
                    jnp.asarray(init_64),
                    data=(jnp.asarray(log_conc_64), y_in),
                    method=method_64,
                ).fields["params"],
                jnp.asarray(probe_64),
            )
        )(jnp.asarray(y_64))
        hess_64 = jax.hessian(
            lambda th: (
                0.5
                * jnp.sum(_hill_residual(th, (jnp.asarray(log_conc_64), jnp.asarray(y_64))) ** 2)
            )
        )(sol_64.fields["params"])
        cond_h_1 = float(np.linalg.cond(np.asarray(hess_64), 1))

    u_32 = 0.5 * float(jnp.finfo(jnp.float32).eps)
    with jax.enable_x64(False):
        log_conc_32 = jnp.asarray(log_conc_64, dtype=jnp.float32)
        y_32 = jnp.asarray(y_64, dtype=jnp.float32)
        init_32 = jnp.asarray(init_64, dtype=jnp.float32)
        probe_32 = jnp.asarray(probe_64, dtype=jnp.float32)
        method_32 = LevenbergMarquardt(max_iterations=80, gtol=u_32, xtol=u_32, ftol=u_32)

        sol_32 = levenberg_marquardt(
            _hill_residual,
            init_32,
            data=(log_conc_32, y_32),
            method=method_32,
        )
        grad_32 = jax.grad(
            lambda y_in: jnp.dot(
                levenberg_marquardt(
                    _hill_residual,
                    init_32,
                    data=(log_conc_32, y_in),
                    method=method_32,
                ).fields["params"],
                probe_32,
            )
        )(y_32)

    with jax.enable_x64(True):
        th_64 = np.asarray(sol_64.fields["params"], dtype=np.float64)
        th_32_64_jax = sol_32.fields["params"].astype(jnp.float64)
        data_64 = (jnp.asarray(log_conc_64), jnp.asarray(y_64))
        r_hill_64 = np.asarray(_hill_residual(th_32_64_jax, data_64))
        j_hill_64 = np.asarray(jax.jacfwd(lambda th: _hill_residual(th, data_64))(th_32_64_jax))
    val_err_1 = float(
        np.linalg.norm(np.asarray(sol_32.fields["params"], dtype=np.float64) - th_64, 1)
    )
    grad_64_np = np.asarray(grad_64, dtype=np.float64)
    grad_err_1 = float(np.linalg.norm(np.asarray(grad_32, dtype=np.float64) - grad_64_np, 1))
    assert bool(sol_32.is_converged)
    # LAPACK dqrt17 (IRESID=2): nonzero-residual least-squares optimality (max(12, 4, 1)).
    bwd_32_ratio = float(np.linalg.norm(r_hill_64.reshape(1, -1) @ j_hill_64, 1)) / (
        float(np.linalg.norm(j_hill_64, 1))
        * float(np.linalg.norm(r_hill_64, np.inf))
        * max(12, 4, 1)
        * u_32
    )
    # LAPACK dget04: nonlinear least-squares parameter and gradient forward error (1-norm, kappa_1).
    fwd_32_ratio = val_err_1 / (cond_h_1 * float(np.linalg.norm(th_64, 1)) * u_32)
    grad_32_ratio = grad_err_1 / (cond_h_1 * float(np.linalg.norm(grad_64_np, 1)) * u_32)
    assert bwd_32_ratio < _LAPACK_C
    assert fwd_32_ratio < _LAPACK_C
    assert grad_32_ratio < _LAPACK_C


def test_singular_tangent_consistency_and_both_loop_modes_ad() -> None:
    """Singular Hessian r = th0 + th1 - y returns [nan, nan] tangents in both jacrev and
    jacfwd across LM (qr, cholesky, lsmr), Gauss-Newton, and BFGSSolver, while well-posed
    fits differentiate under each adjoint in the modes it supports."""
    y_val = jnp.float32(2.0)
    th_init = jnp.array([0.5, 0.5], dtype=jnp.float32)

    for method in (
        LevenbergMarquardt(linear_solver="qr"),
        LevenbergMarquardt(linear_solver="cholesky"),
        LevenbergMarquardt(linear_solver="lsmr"),
        create_gauss_newton_solver(),
        create_levenberg_marquardt_solver(),
    ):
        sing_fn = lambda y, m=method: levenberg_marquardt(
            lambda th, rhs: jnp.atleast_1d(th[0] + th[1] - rhs),
            th_init,
            data=y,
            method=m,
        ).fields["params"]
        jac_rev_y = jax.jacrev(sing_fn)(y_val)
        jac_fwd_y = jax.jacfwd(sing_fn)(y_val)
        assert jac_rev_y.shape == (2,)
        assert bool(jnp.all(jnp.isnan(jac_rev_y)))
        assert bool(jnp.all(jnp.isnan(jac_fwd_y)))

    bfgs_sing_fn = lambda y: (
        BFGSSolver()
        .minimise(lambda th, rhs: 0.5 * (th[0] + th[1] - rhs) ** 2, th_init, args=y)
        .fields["params"]
    )
    assert bool(jnp.all(jnp.isnan(jax.jacrev(bfgs_sing_fn)(y_val))))
    assert bool(jnp.all(jnp.isnan(jax.jacfwd(bfgs_sing_fn)(y_val))))

    # Early exit, and AD in the modes each adjoint supports: ImplicitAdjoint both, the
    # checkpointed unrolled loop reverse only (it refuses forward mode, as optimistix's does):
    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        target = jnp.array([1.5, -0.8], dtype=jnp.float64)
        init_p = jnp.zeros(2, dtype=jnp.float64)
        half_eye_flat = np.ravel(0.5 * np.eye(2, dtype=np.float64))
        half_norm_1 = float(np.linalg.norm(half_eye_flat, 1))
        for adjoint in (ImplicitAdjoint(), RecursiveCheckpointAdjoint()):
            m = LevenbergMarquardt(
                max_iterations=40, gtol=u_64, xtol=u_64, ftol=u_64, adjoint=adjoint
            )
            sol = levenberg_marquardt(lambda th, t: 2.0 * th - t, init_p, data=target, method=m)
            assert bool(sol.is_converged)
            assert int(sol.stats["num_iterations"]) <= 5

            def fit_fn(t_in: jax.Array, method_i=m) -> jax.Array:
                return levenberg_marquardt(
                    lambda th, t: 2.0 * th - t, init_p, data=t_in, method=method_i
                ).fields["params"]

            jacobians = [jax.jacrev(fit_fn)(target)]
            if isinstance(adjoint, ImplicitAdjoint):
                jacobians.append(jax.jacfwd(fit_fn)(target))
            else:
                with pytest.raises(TypeError, match="custom_vjp"):
                    jax.jacfwd(fit_fn)(target)
            for jacobian_ad in jacobians:
                # LAPACK dget04: scaled-identity Jacobian forward error (1-norm, kappa_1 = 1).
                assert (
                    float(np.linalg.norm(np.ravel(np.asarray(jacobian_ad)) - half_eye_flat, 1))
                    / (1.0 * half_norm_1 * u_64)
                    < _LAPACK_C
                )


def test_stationary_initial_guess_and_dict_pytree_params() -> None:
    """Dict pytree params: implicit mode recovers exact J* = I / 1.1 at d in {0, 1e-12}."""
    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        w_obs = jnp.array([1.0, 2.5, 4.0], dtype=jnp.float64)
        kappa_h = 4.0
        exact_j_flat = np.ravel(np.eye(3, dtype=np.float64) / 1.1)
        j_norm_1 = float(np.linalg.norm(exact_j_flat, 1))

        def dict_residual(params: dict[str, jax.Array], c_vec: jax.Array) -> jax.Array:
            p_flat = jnp.concatenate([jnp.atleast_1d(params["offset"]), params["slope"]])
            u = 1.1 * p_flat - c_vec
            return jnp.sqrt(w_obs) * (u + 0.05 * (u * u))

        def pack_dict(vec: jax.Array) -> dict[str, jax.Array]:
            return {"offset": vec[0], "slope": vec[1:]}

        def unpack_dict(params: dict[str, jax.Array]) -> jax.Array:
            return jnp.concatenate([jnp.atleast_1d(params["offset"]), params["slope"]])

        c0 = jnp.array([1.65, -0.55, 2.2], dtype=jnp.float64)
        u_dir = jnp.array([0.6, -0.6, 0.5], dtype=jnp.float64)

        imp_method = LevenbergMarquardt(
            max_iterations=40, gtol=u_64, xtol=u_64, ftol=u_64, adjoint=ImplicitAdjoint()
        )
        x_star = c0 / 1.1
        x_star_norm_1 = float(np.linalg.norm(np.asarray(x_star), 1))
        for d_off in (0.0, 1e-12):
            init_dict = pack_dict(x_star + d_off * u_dir)
            sol0 = levenberg_marquardt(dict_residual, init_dict, data=c0, method=imp_method)
            assert bool(sol0.is_converged)
            if d_off == 0.0:
                assert int(sol0.status) == int(Status.SUCCESS)
                assert int(sol0.stats["num_iterations"]) == 0
            th_hat = unpack_dict(sol0.fields["params"])
            x_err_1 = float(np.linalg.norm(np.asarray(th_hat - x_star), 1))
            # LAPACK dget04: square minimizer & Jacobian forward error (1-norm, kappa_1 = 4).
            assert x_err_1 / (kappa_h * x_star_norm_1 * u_64) < _LAPACK_C
            fn_imp = lambda c, p0=init_dict: unpack_dict(
                levenberg_marquardt(dict_residual, p0, data=c, method=imp_method).fields["params"]
            )
            assert (
                float(
                    np.linalg.norm(np.ravel(np.asarray(jax.jacfwd(fn_imp)(c0))) - exact_j_flat, 1)
                )
                / (kappa_h * j_norm_1 * u_64)
                < _LAPACK_C
            )
            assert (
                float(
                    np.linalg.norm(np.ravel(np.asarray(jax.jacrev(fn_imp)(c0))) - exact_j_flat, 1)
                )
                / (kappa_h * j_norm_1 * u_64)
                < _LAPACK_C
            )


def test_unrolled_recursive_checkpoint_dict_pytree_params() -> None:
    """Unrolled LM (RecursiveCheckpointAdjoint) differentiates the executed map in reverse mode
    (0 steps -> 0; >0 -> FD) and refuses forward mode."""
    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        w_obs = jnp.array([1.0, 2.5, 4.0], dtype=jnp.float64)

        def dict_residual(params: dict[str, jax.Array], c_vec: jax.Array) -> jax.Array:
            p_flat = jnp.concatenate([jnp.atleast_1d(params["offset"]), params["slope"]])
            u = 1.1 * p_flat - c_vec
            return jnp.sqrt(w_obs) * (u + 0.05 * (u * u))

        def pack_dict(vec: jax.Array) -> dict[str, jax.Array]:
            return {"offset": vec[0], "slope": vec[1:]}

        def unpack_dict(params: dict[str, jax.Array]) -> jax.Array:
            return jnp.concatenate([jnp.atleast_1d(params["offset"]), params["slope"]])

        c0 = jnp.array([1.65, -0.55, 2.2], dtype=jnp.float64)
        unr_method = LevenbergMarquardt(
            max_iterations=4,
            gtol=1e-12,
            xtol=1e-12,
            ftol=1e-12,
            adjoint=RecursiveCheckpointAdjoint(),
        )
        # At d = 0 (0 steps executed), output equals init_dict independent of c: dx_0/dc == 0
        exact_init = pack_dict(c0 / 1.1)
        sol_unr0 = levenberg_marquardt(dict_residual, exact_init, data=c0, method=unr_method)
        assert int(sol_unr0.stats["num_iterations"]) == 0
        fn_unr_zero = lambda c: unpack_dict(
            levenberg_marquardt(dict_residual, exact_init, data=c, method=unr_method).fields[
                "params"
            ]
        )
        np.testing.assert_array_equal(np.asarray(jax.jacrev(fn_unr_zero)(c0)), np.zeros((3, 3)))
        with pytest.raises(TypeError, match="custom_vjp"):
            jax.jacfwd(fn_unr_zero)(c0)

        # Away from stationary start (fixed 4-step executed trajectory):
        cold_init = pack_dict(jnp.zeros(3, dtype=jnp.float64))
        fn_unr_cold = lambda c: unpack_dict(
            levenberg_marquardt(dict_residual, cold_init, data=c, method=unr_method).fields[
                "params"
            ]
        )
        j_unr_rev = jax.jit(jax.jacrev(fn_unr_cold))(c0)
        # Labelled numerical-differentiation defect detector: piecewise trust-region trajectory
        # has no closed-form or complex-step derivative.
        assert unrolled_fd_defect_check(fn_unr_cold, c0, j_unr_rev, u_64) < _LAPACK_C


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jit_and_vmap_gradient_ulp_agreement(dtype: jnp.dtype) -> None:
    """jit(grad) vs eager grad and vmap(grad) vs loop grad agree within ULP budgets."""
    enable_x64 = dtype == jnp.float64
    with jax.enable_x64(enable_x64):
        log_conc = jnp.linspace(-8.5, -4.5, 10, dtype=dtype)
        y_obs = _hill_4pl(jnp.array([8.0, 88.0, -6.4, 1.2], dtype=dtype), log_conc)
        init_params = jnp.array([4.0, 92.0, -6.1, 1.0], dtype=dtype)
        tol = 1e-11 if enable_x64 else 1e-5
        method = LevenbergMarquardt(max_iterations=45, gtol=tol, xtol=tol, ftol=tol)

        def loss(components: tuple[jax.Array, ...]) -> jax.Array:
            (y_in,) = components
            sol = levenberg_marquardt(
                _hill_residual,
                init_params,
                data=(log_conc, y_in),
                method=method,
            )
            return jnp.sum(sol.fields["params"] ** 2)

        jit_ulp, vmap_ulp = gradient_transform_agreement(loss, (y_obs,))
        assert jit_ulp <= JIT_GRADIENT_ULP
        # On CUDA, batched cuSOLVER geqrf/syevd under vmap uses distinct kernels from
        # single-matrix cuSOLVER (~14.5 ULP Householder reflection reassociation in float64).
        assert vmap_ulp <= JIT_GRADIENT_ULP


def test_nnx_module_bilevel_training_through_levenberg_marquardt() -> None:
    """An nnx.Module trains cleanly through LevenbergMarquardt under @nnx.jit with 1 compile."""
    log_conc = jnp.linspace(-8.5, -4.5, 10, dtype=jnp.float32)
    true_params = jnp.array([10.0, 90.0, -6.5, 1.3], dtype=jnp.float32)
    clean_y = _hill_4pl(true_params, log_conc)
    # Corrupt endpoint observations so learned weights can downweight outliers and reduce error.
    corrupted_y = clean_y.at[0].add(8.0).at[-1].add(-8.0)
    init_params = jnp.array([8.0, 88.0, -6.3, 1.1], dtype=jnp.float32)
    lm = LevenbergMarquardt(max_iterations=40, gtol=1e-5, xtol=1e-5, ftol=1e-5)

    model = _ObservationWeightNet(rngs=nnx.Rngs(0))
    lm_64 = LevenbergMarquardt(max_iterations=80, gtol=1e-13, xtol=1e-13, ftol=1e-13)
    check_parameter_gradients(
        model,
        lambda m: jnp.mean(
            (
                levenberg_marquardt(
                    _hill_residual,
                    init_params,
                    data=(log_conc, corrupted_y),
                    weights=m(log_conc),
                    method=lm_64,
                ).fields["params"]
                - true_params
            )
            ** 2
        ),
    )
    check_input_gradients(
        model,
        lambda m, y_in: jnp.mean(
            (
                levenberg_marquardt(
                    _hill_residual,
                    init_params,
                    data=(log_conc, y_in),
                    weights=m(log_conc),
                    method=lm_64,
                ).fields["params"]
                - true_params
            )
            ** 2
        ),
        corrupted_y,
    )
    optimizer = nnx.Optimizer(model, optax.adam(3e-2), wrt=nnx.Param)

    @nnx.jit
    def train_step(net: _ObservationWeightNet, opt: nnx.Optimizer) -> jax.Array:
        def outer_loss(m: _ObservationWeightNet) -> jax.Array:
            w = m(log_conc)
            sol = levenberg_marquardt(
                _hill_residual,
                init_params,
                data=(log_conc, corrupted_y),
                weights=w,
                method=lm,
            )
            return jnp.mean((sol.fields["params"] - true_params) ** 2)

        loss_val, grads = nnx.value_and_grad(outer_loss)(net)
        opt.update(net, grads)
        return loss_val

    with expect_compiles(1):
        first_loss = train_step(model, optimizer)
    with expect_compiles(0):
        losses = [train_step(model, optimizer) for _ in range(12)]

    assert bool(jnp.isfinite(first_loss))
    assert float(losses[-1]) < float(first_loss)


def test_batched_statuses_report_and_solution_distribution() -> None:
    """Non-finite inputs isolate per-element Status codes; Solutions aggregate cleanly."""
    log_conc = jnp.linspace(-8.0, -5.0, 8, dtype=jnp.float32)
    good_y = _hill_4pl(jnp.array([10.0, 90.0, -6.5, 1.2], dtype=jnp.float32), log_conc)
    nan_y = good_y.at[3].set(jnp.nan)
    y_batch = jnp.stack([good_y, nan_y], axis=0)
    init_params = jnp.array([5.0, 95.0, -6.2, 1.0], dtype=jnp.float32)
    method = LevenbergMarquardt(max_iterations=35, gtol=1e-5, xtol=1e-5, ftol=1e-5)

    batched = jax.jit(
        jax.vmap(
            lambda y_i: levenberg_marquardt(
                _hill_residual, init_params, data=(log_conc, y_i), method=method
            )
        )
    )(y_batch)
    assert bool(is_successful(batched.status[0]))
    assert int(batched.status[1]) == int(Status.NONFINITE)

    sol_a = levenberg_marquardt(_hill_residual, init_params, data=(log_conc, good_y), method=method)
    sol_b = levenberg_marquardt(
        _hill_residual,
        init_params,
        data=(log_conc, good_y + 0.2),
        method=method,
    )
    rep = timed_solve(
        lambda: levenberg_marquardt(
            _hill_residual, init_params, data=(log_conc, good_y), method=method
        ),
        warmup=1,
        iterations=2,
    )
    assert rep.converged
    assert rep.execution_time >= 0.0

    agg = aggregate_solver_solutions([sol_a, sol_b])
    assert agg.fields["params"].shape == (4,)
    assert agg.auxiliary_data["uq"]["variance"]["params"].shape == (4,)


def test_vmap_10000_hill_curves_single_compile_and_profile() -> None:
    """10,000 synthetic 4PL Hill curves compile once under jit(vmap) and profile cleanly."""
    num_curves = 10_000
    key = jax.random.key(42)
    k_b, k_t, k_e, k_h, k_n = jax.random.split(key, 5)

    log_conc = jnp.linspace(-9.0, -4.0, 8, dtype=jnp.float32)
    bottoms = jax.random.uniform(k_b, (num_curves,), minval=2.0, maxval=15.0, dtype=jnp.float32)
    tops = jax.random.uniform(k_t, (num_curves,), minval=80.0, maxval=105.0, dtype=jnp.float32)
    ec50s = jax.random.uniform(k_e, (num_curves,), minval=-7.5, maxval=-5.5, dtype=jnp.float32)
    hills = jax.random.uniform(k_h, (num_curves,), minval=0.8, maxval=1.8, dtype=jnp.float32)
    true_batch = jnp.stack([bottoms, tops, ec50s, hills], axis=-1)

    clean = jax.vmap(_hill_4pl, in_axes=(0, None))(true_batch, log_conc)
    y_batch_a = clean + 0.25 * jax.random.normal(k_n, clean.shape, dtype=jnp.float32)
    y_batch_b = y_batch_a + 0.05
    init_guess = jnp.array([8.0, 92.0, -6.5, 1.2], dtype=jnp.float32)

    method = LevenbergMarquardt(
        max_iterations=25,
        gtol=1e-4,
        xtol=1e-5,
        ftol=1e-5,
        linear_solver="cholesky",
    )

    @jax.jit
    def fit_batch(y_all: jax.Array):
        return jax.vmap(
            lambda y_one: levenberg_marquardt(
                _hill_residual,
                init_guess,
                data=(log_conc, y_one),
                method=method,
            )
        )(y_all)

    with expect_compiles(1):
        sols_a = fit_batch(y_batch_a)
    with expect_compiles(0):
        sols_b = fit_batch(y_batch_b)

    conv_fraction = float(jnp.mean(sols_a.is_converged.astype(jnp.float32)))
    assert conv_fraction >= 0.995
    assert sols_b.fields["params"].shape == (num_curves, 4)

    flops = FlopsCounter().count(fit_batch, y_batch_a)
    timing = time_calls(lambda: fit_batch(y_batch_a), warmup=1, iterations=2)
    assert flops.total_flops > 0
    assert timing.median_sec > 0.0


def test_the_adjoint_defaults_to_implicit_with_a_dense_tangent_solve() -> None:
    """The default differentiates the solution, as optimistix's default does."""
    adjoint = LevenbergMarquardt().adjoint
    assert isinstance(adjoint, ImplicitAdjoint)
    assert adjoint.linear_solver is dense_tangent_solve


def test_an_ode_adjoint_is_refused() -> None:
    """Only ImplicitAdjoint and RecursiveCheckpointAdjoint differentiate a least-squares fit."""
    with pytest.raises(TypeError, match="ImplicitAdjoint or RecursiveCheckpointAdjoint"):
        levenberg_marquardt(
            lambda th, t: th - t,
            jnp.zeros(2),
            data=jnp.ones(2),
            method=LevenbergMarquardt(adjoint=ForwardMode()),  # pyright: ignore[reportArgumentType]
        )


_LINEAR_DESIGN = (
    (1.0, -0.8, 0.64),
    (1.0, -0.4, 0.16),
    (1.0, 0.0, 0.0),
    (1.0, 0.3, 0.09),
    (1.0, 0.7, 0.49),
    (1.0, 1.1, 1.21),
)
_LINEAR_Y = (2.1, 1.3, 0.9, 1.2, 2.4, 4.1)


@pytest.mark.parametrize(
    "build",
    [_BUILDS["whole-chunked"], _BUILDS["blockwise-reverse-chunked"], _BUILDS["two-groups"]],
    ids=["whole-chunked", "blockwise-reverse-chunked", "two-groups"],
)
@pytest.mark.parametrize(
    "adjoint", [ImplicitAdjoint(), RecursiveCheckpointAdjoint()], ids=["implicit", "checkpointed"]
)
def test_every_build_differentiates_under_each_adjoint_jit_and_vmap(
    build: _Build, adjoint: ImplicitAdjoint | RecursiveCheckpointAdjoint
) -> None:
    """d(theta*)/dy of a linear fit equals the closed form under each adjoint, in each mode it
    supports, compiled and batched over problems, whichever way J is built (LAPACK dget04)."""
    with jax.enable_x64(True):
        design = jnp.asarray(_LINEAR_DESIGN, dtype=jnp.float64)
        y_obs = jnp.asarray(_LINEAR_Y, dtype=jnp.float64)
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        method = LevenbergMarquardt(
            max_iterations=50, gtol=u_64, xtol=u_64, ftol=u_64, adjoint=adjoint
        )

        def fit_params(y_in: jax.Array) -> jax.Array:
            return _fit_linear(design, y_in, None, method, build).fields["params"]

        exact_jac = np.linalg.pinv(np.asarray(design))
        cond_1 = float(np.linalg.cond(np.asarray(design.T @ design), 1))

        def dget04(jacobian: jax.Array) -> float:
            error = np.linalg.norm(np.ravel(np.asarray(jacobian)) - np.ravel(exact_jac), 1)
            return float(error) / (cond_1 * float(np.linalg.norm(np.ravel(exact_jac), 1)) * u_64)

        jacobians = [jax.jacrev(fit_params)(y_obs), jax.jit(jax.jacrev(fit_params))(y_obs)]
        if not isinstance(adjoint, RecursiveCheckpointAdjoint):  # reverse mode only
            jacobians.append(jax.jacfwd(fit_params)(y_obs))
        for jacobian in jacobians:
            assert dget04(jacobian) < _LAPACK_C

        y_batch = jnp.stack([y_obs, 2.0 * y_obs, y_obs - 1.0])
        batched = jax.vmap(fit_params)(y_batch)
        exact_batch = np.asarray(y_batch) @ exact_jac.T
        for got, want in zip(np.asarray(batched), exact_batch, strict=True):
            error = np.linalg.norm(got - want, 1)
            assert error / (cond_1 * np.linalg.norm(want, 1) * u_64) < _LAPACK_C


def test_a_blockwise_fit_trains_an_nnx_module_under_nnx_jit() -> None:
    """An nnx.Module shifting the observations trains through a blockwise, chunked fit, and its
    gradient equals the closed form 2 theta*^T P 1 with P = pinv(design) (LAPACK dget04)."""

    class _Shift(nnx.Module):
        def __init__(self) -> None:
            self.shift = nnx.Param(jnp.asarray(0.25, dtype=jnp.float64))

        def __call__(self, y: jax.Array) -> jax.Array:
            return y + self.shift[...]

    with jax.enable_x64(True):
        design = jnp.asarray(_LINEAR_DESIGN, dtype=jnp.float64)
        y_obs = jnp.asarray(_LINEAR_Y, dtype=jnp.float64)
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        method = LevenbergMarquardt(max_iterations=50, gtol=u_64, xtol=u_64, ftol=u_64)
        build = _BUILDS["blockwise-reverse-chunked"]
        model = _Shift()

        @nnx.jit
        def loss_and_grad(module: _Shift) -> tuple[jax.Array, typing.Any]:
            def loss(m: _Shift) -> jax.Array:
                theta = _fit_linear(design, m(y_obs), None, method, build).fields["params"]
                return jnp.sum(theta**2)

            return nnx.value_and_grad(loss)(module)

        _, grads = loss_and_grad(model)
        pinv = np.linalg.pinv(np.asarray(design))
        theta_exact = pinv @ (np.asarray(y_obs) + 0.25)
        grad_exact = 2.0 * theta_exact @ pinv @ np.ones(design.shape[0])
        cond_1 = float(np.linalg.cond(np.asarray(design.T @ design), 1))
        error = abs(float(grads["shift"][...]) - grad_exact)
        assert error / (cond_1 * abs(grad_exact) * u_64) < _LAPACK_C


def test_jacobian_options_are_refused_where_they_do_not_apply() -> None:
    """A Jacobian mode needs a blockwise residual; a blockwise residual is a tuple of groups,
    each a block function with its data."""
    whole = NonlinearLeastSquaresProblem(
        residual_fn=lambda th, y: th - y, initial_params=jnp.zeros(2), data=jnp.ones(2)
    )
    with pytest.raises(ValueError, match="blockwise"):
        solve(whole, LevenbergMarquardt(jacobian_mode="reverse"))
    grouped_without_flag = NonlinearLeastSquaresProblem(
        residual_fn=(lambda th, y: th - y,), initial_params=jnp.zeros(2), data=(jnp.ones(2),)
    )
    with pytest.raises(TypeError, match="blockwise=True"):
        solve(grouped_without_flag, LevenbergMarquardt())

    def block(th: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.atleast_1d(th[0] - y)

    for residual_fn, data, error, match in (
        ((block,), None, ValueError, "data"),
        (block, (jnp.ones(3),), TypeError, "tuple"),
        ((block,), jnp.ones(3), TypeError, "tuple"),
        ((block, block), (jnp.ones(3),), ValueError, "one data"),
        ((), (), ValueError, "at least one"),
    ):
        problem = NonlinearLeastSquaresProblem(
            residual_fn=residual_fn, initial_params=jnp.zeros(2), data=data, blockwise=True
        )
        with pytest.raises(error, match=match):
            solve(problem, LevenbergMarquardt())


@pytest.mark.parametrize("batch_size", [None, 1])
def test_residual_groups_of_different_block_sizes_fit_as_the_whole_residual(
    batch_size: int | None,
) -> None:
    """Two groups, one residual per block and two per block, concatenated in order, fit
    exactly as the stacked whole residual does: J is exact either way on a linear model
    (jaxls batches each cost group separately, ``src/jaxls/_problem.py:286-296``)."""
    with jax.enable_x64(True):
        design = jnp.asarray(_LINEAR_DESIGN, dtype=jnp.float64)
        y_obs = jnp.asarray(_LINEAR_Y, dtype=jnp.float64)
        weights = jnp.asarray([1.0, 2.0, 0.5, 1.5, 3.0, 1.25], dtype=jnp.float64)
        method = LevenbergMarquardt(max_iterations=50, jacobian_batch_size=batch_size)
        theta0 = jnp.zeros((3,), dtype=jnp.float64)
        whole = levenberg_marquardt(
            lambda th, y_t: design @ th - y_t,
            theta0,
            data=y_obs,
            weights=weights,
            method=method.replace(jacobian_batch_size=None),
        )
        singles = (design[:2], y_obs[:2])
        pairs = (design[2:].reshape(2, 2, 3), y_obs[2:].reshape(2, 2))
        grouped = levenberg_marquardt(
            (
                lambda th, row_y: jnp.atleast_1d(row_y[0] @ th - row_y[1]),
                lambda th, rows_y: rows_y[0] @ th - rows_y[1],
            ),
            theta0,
            data=(singles, pairs),
            weights=weights,
            blockwise=True,
            method=method,
        )
    np.testing.assert_array_equal(
        np.asarray(grouped.fields["residuals"]), np.asarray(whole.fields["residuals"])
    )
    np.testing.assert_array_equal(
        np.asarray(grouped.fields["params"]), np.asarray(whole.fields["params"])
    )


_WIDTH = 64  # inner width of the network residual, larger than any J row count below


def _network_point(theta: jax.Array, x: jax.Array) -> jax.Array:
    """One point's residual: the second derivative of a width-``_WIDTH`` network, minus 1."""
    slopes = jnp.linspace(-1.0, 1.0, _WIDTH, dtype=theta.dtype)

    def u(z: jax.Array) -> jax.Array:
        return jnp.sum(jnp.tanh(slopes * z + theta[0]) * jnp.mean(theta[1:]))

    return jnp.atleast_1d(jax.grad(jax.grad(u))(x[0]) - 1.0)


def _largest_value_in_a_solve(n_params: int, build: _Build) -> int:
    """Element count of the largest value in one traced LM solve of the network residual."""
    points = jnp.linspace(0.0, 1.0, 512, dtype=jnp.float32)[:, None]
    method = LevenbergMarquardt(
        max_iterations=3,
        adjoint=RecursiveCheckpointAdjoint(),
        jacobian_mode=build.mode,
        jacobian_batch_size=build.batch_size,
    )

    def run(theta0: jax.Array) -> jax.Array:
        if build.blockwise:
            sol = levenberg_marquardt(
                (_network_point,), theta0, data=(points,), blockwise=True, method=method
            )
        else:
            sol = levenberg_marquardt(
                lambda th, xs: jax.vmap(_network_point, in_axes=(None, 0))(th, xs).reshape(-1),
                theta0,
                data=points,
                method=method,
            )
        return sol.fields["params"]

    theta0 = jnp.linspace(0.1, 0.9, n_params, dtype=jnp.float32)
    shapes = intermediate_shapes(jax.make_jaxpr(run)(theta0))
    return max(int(np.prod(shape)) for _, shape in shapes)


def test_a_blockwise_chunked_build_does_not_grow_with_the_parameter_count() -> None:
    """Built per point and chunked, the solve's largest value is set by the points and the inner
    width, not by n: J (512 x n) stays below the residual's own 512 x _WIDTH values here. Forward
    mode over every basis vector of the whole residual holds n x 512 x _WIDTH (the control)."""
    blockwise = _BUILDS["blockwise-reverse-chunked"]
    assert _largest_value_in_a_solve(4, blockwise) == _largest_value_in_a_solve(8, blockwise)
    whole = _BUILDS["whole"]
    assert _largest_value_in_a_solve(8, whole) > _largest_value_in_a_solve(4, whole)


def test_box_bounds_recursive_checkpoint_adjoint_nan_free_at_active_bound() -> None:
    """Active box bounds with RecursiveCheckpointAdjoint stay NaN-free under jax.debug_nans."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        solver = LevenbergMarquardt(
            linear_solver="lsmr",
            adjoint=RecursiveCheckpointAdjoint(),
            max_iterations=20,
        )

        def loss(target: jax.Array) -> jax.Array:
            prob = NonlinearLeastSquaresProblem(
                residual_fn=lambda x, t: x - t,
                initial_params=jnp.array([0.0, 0.0], dtype=jnp.float64),
                data=target,
                lower_bounds=jnp.array([0.0, 0.0], dtype=jnp.float64),
                upper_bounds=jnp.array([1.0, 1.0], dtype=jnp.float64),
            )
            return jnp.sum(solver.solve(prob).fields["params"] ** 2)

        grad_val = jax.grad(loss)(jnp.array([-0.5, 0.5], dtype=jnp.float64))
        assert bool(jnp.all(jnp.isfinite(grad_val)))
        assert float(jnp.abs(grad_val[0])) < 1e-12
        assert float(jnp.abs(grad_val[1] - 1.0)) < 1e-6


def test_levenberg_marquardt_zero_origin_and_step_nan_free_under_debug_nans() -> None:
    """LM step/residual norms at zero stay NaN-free under jax.debug_nans(True) during AD."""
    with jax.enable_x64(True), jax.debug_nans(True):
        solver_rc = LevenbergMarquardt(adjoint=RecursiveCheckpointAdjoint(), max_iterations=5)
        solver_imp = LevenbergMarquardt(adjoint=ImplicitAdjoint(), max_iterations=5)

        def loss_rc(target: jax.Array) -> jax.Array:
            prob = NonlinearLeastSquaresProblem(
                residual_fn=lambda x, t: x - t,
                initial_params=jnp.zeros_like(target),
                data=target,
            )
            return jnp.sum(solver_rc.solve(prob).fields["params"] ** 2)

        def loss_imp(target: jax.Array) -> jax.Array:
            prob = NonlinearLeastSquaresProblem(
                residual_fn=lambda x, t: x - t,
                initial_params=jnp.zeros_like(target),
                data=target,
            )
            return jnp.sum(solver_imp.solve(prob).fields["params"] ** 2)

        g_zero = jax.jit(jax.grad(loss_rc))(jnp.zeros((2,), dtype=jnp.float64))
        assert bool(jnp.all(jnp.isfinite(g_zero)))
        g_nonzero = jax.jit(jax.grad(loss_rc))(jnp.array([0.5, -0.5], dtype=jnp.float64))
        assert bool(jnp.all(jnp.isfinite(g_nonzero)))
        _, jvp_zero = jax.jvp(
            loss_imp,
            (jnp.zeros((2,), dtype=jnp.float64),),
            (jnp.ones((2,), dtype=jnp.float64),),
        )
        assert bool(jnp.isfinite(jvp_zero))
