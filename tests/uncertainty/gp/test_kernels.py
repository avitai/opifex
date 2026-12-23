r"""Tests for the direct-evaluation Matern kernel family + ICM multi-output.

The Matern family in *direct* (kernel-evaluation) form complements the
existing SDE state-space matern kernels at
``opifex.uncertainty.statespace.kernels`` (which return ``(F, L, Q_c,
H, P_∞)`` quadruples for Kalman filtering). For the exact-conjugate GP
fit/predict driver we need the direct evaluation
``k(r) = σ² (1 + …) exp(-c r/ℓ)`` instead.

Multi-output ICM (Intrinsic Coregionalisation Model, Alvarez et al.
2012 *Kernels for Vector-Valued Functions: A Review*, Foundations and
Trends in Machine Learning, vol. 4 no. 3) factorises the multi-output
kernel as a scalar base kernel times a coregionalisation matrix
``B ∈ R^{T × T}`` between ``T`` tasks: ``k_ICM((x, i), (x', j)) =
k_base(x, x') · B[i, j]``.

References
----------
* Rasmussen, C. E., Williams, C. K. I. 2006 — *Gaussian Processes for
  Machine Learning*, MIT Press; §4.2 (Matern family, PRIMARY).
* Alvarez, M. A., Rosasco, L., Lawrence, N. D. 2012 — *Kernels for
  Vector-Valued Functions: A Review*, arXiv:1106.6251 (ICM, PRIMARY).
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.differentiate import derivative

from opifex.uncertainty.gp import (
    fit_exact_gp,
    matern12_kernel,
    matern32_kernel,
    matern52_kernel,
    multi_output_icm_kernel,
    predict_exact_gp,
    rbf_kernel,
)


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


def test_matern12_matches_closed_form_at_unit_distance() -> None:
    r"""``Matern12(r=1, ℓ=1, σ=1) = exp(-1)``."""
    x = jnp.asarray([[0.0]])
    x_far = jnp.asarray([[1.0]])
    k = matern12_kernel(x, x_far, lengthscale=1.0, output_scale=1.0)
    assert jnp.allclose(k[0, 0], jnp.exp(-1.0), atol=1e-6)


def test_matern32_matches_closed_form_at_unit_distance() -> None:
    r"""``Matern32(r=1, ℓ=1, σ=1) = (1 + √3) exp(-√3)``."""
    x = jnp.asarray([[0.0]])
    x_far = jnp.asarray([[1.0]])
    k = matern32_kernel(x, x_far, lengthscale=1.0, output_scale=1.0)
    expected = (1.0 + jnp.sqrt(3.0)) * jnp.exp(-jnp.sqrt(3.0))
    assert jnp.allclose(k[0, 0], expected, atol=1e-6)


def test_matern52_matches_closed_form_at_unit_distance() -> None:
    r"""``Matern52(r=1, ℓ=1, σ=1) = (1 + √5 + 5/3) exp(-√5)``."""
    x = jnp.asarray([[0.0]])
    x_far = jnp.asarray([[1.0]])
    k = matern52_kernel(x, x_far, lengthscale=1.0, output_scale=1.0)
    expected = (1.0 + jnp.sqrt(5.0) + 5.0 / 3.0) * jnp.exp(-jnp.sqrt(5.0))
    assert jnp.allclose(k[0, 0], expected, atol=1e-6)


def test_matern_family_diagonal_equals_output_scale_squared() -> None:
    """At zero separation every Matern kernel returns ``σ_f²``."""
    x = jnp.linspace(-1.0, 1.0, 4).reshape(-1, 1)
    for kernel_fn in (matern12_kernel, matern32_kernel, matern52_kernel):
        k = kernel_fn(x, x, lengthscale=0.4, output_scale=1.5)
        assert jnp.allclose(jnp.diag(k), jnp.full(4, 1.5**2), atol=1e-6), kernel_fn.__name__


def test_fit_exact_gp_accepts_matern32_kernel_via_kernel_fn() -> None:
    """The fit / predict driver routes through ``kernel_fn`` for any kernel."""
    x_train = jnp.linspace(-1.0, 1.0, 6).reshape(-1, 1)
    y_train = jnp.sin(2.0 * x_train.squeeze(-1))
    state = fit_exact_gp(
        x_train=x_train,
        y_train=y_train,
        lengthscale=0.4,
        output_scale=1.0,
        noise_std=0.05,
        kernel_fn=matern32_kernel,
    )
    predictive = predict_exact_gp(state=state, x_test=x_train)
    assert predictive.variance is not None
    # Matern32 GP also interpolates training points within a few noise scales.
    assert jnp.max(jnp.abs(predictive.mean - y_train)) < 5.0 * 0.05


def test_multi_output_icm_kernel_factorises_base_times_coregionalisation() -> None:
    r"""``k_ICM((x, i), (x', j)) = k_base(x, x') · B[i, j]``."""
    icm = multi_output_icm_kernel(
        base_kernel_fn=rbf_kernel,
        coregionalisation=jnp.asarray([[1.0, 0.3], [0.3, 0.5]]),
    )
    x1 = jnp.asarray([[0.0, 0], [0.5, 0], [0.0, 1], [0.5, 1]])  # last col = task index
    k = icm(x1, x1, lengthscale=1.0, output_scale=1.0)
    base = rbf_kernel(x1[:, :1], x1[:, :1], lengthscale=1.0, output_scale=1.0)
    expected = base * jnp.asarray(
        [[1.0, 1.0, 0.3, 0.3], [1.0, 1.0, 0.3, 0.3], [0.3, 0.3, 0.5, 0.5], [0.3, 0.3, 0.5, 0.5]]
    )
    assert jnp.allclose(k, expected, atol=1e-6)


def test_multi_output_icm_kernel_is_jit_compatible() -> None:
    """The ICM kernel compiles inside ``jax.jit``."""
    icm = multi_output_icm_kernel(
        base_kernel_fn=rbf_kernel,
        coregionalisation=jnp.asarray([[1.0, 0.1], [0.1, 0.8]]),
    )

    @jax.jit
    def evaluate(x: jax.Array) -> jax.Array:
        return icm(x, x, lengthscale=0.7, output_scale=1.2)

    x = jnp.asarray([[0.0, 0], [0.4, 1]])
    k = evaluate(x)
    assert k.shape == (2, 2)
    assert jnp.all(jnp.isfinite(k))


def test_multi_output_icm_gp_fit_predict_uses_task_aware_inputs() -> None:
    """Exact GP fit/predict via ICM kernel returns calibrated multi-output predictive."""
    x_train = jnp.asarray([[-1.0, 0], [-0.5, 0], [0.0, 0], [0.5, 0], [1.0, 0], [-0.5, 1], [0.5, 1]])
    y_train = jnp.asarray([0.0, 1.0, 0.0, -1.0, 0.0, 2.0, -2.0])
    icm = multi_output_icm_kernel(
        base_kernel_fn=rbf_kernel,
        coregionalisation=jnp.asarray([[1.0, 0.0], [0.0, 1.0]]),
    )
    state = fit_exact_gp(
        x_train=x_train,
        y_train=y_train,
        lengthscale=0.5,
        output_scale=1.0,
        noise_std=0.05,
        kernel_fn=icm,
    )
    predictive = predict_exact_gp(state=state, x_test=x_train)
    assert predictive.variance is not None
    # Independent tasks (B=I): predictions interpolate within noise.
    assert jnp.max(jnp.abs(predictive.mean - y_train)) < 5.0 * 0.05


def test_carma_float64_and_coinciding_closed_form_kernel_gradients() -> None:
    """Verify float64 CARMA(1, 0) stationary variance and closed-form coinciding
    predictive-variance gradients and subgradients."""
    from opifex.uncertainty.gp import carma_kernel

    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        x_tr_1d = jnp.array([[-0.6], [-0.1], [0.35], [0.8]], dtype=jnp.float64)
        y_tr_1d = jnp.sin(2.0 * x_tr_1d[:, 0])
        x_away_1d = jnp.array([[0.12]], dtype=jnp.float64)
        ls = 0.55
        os = 1.1
        ns = 0.08

        # 1) CARMA(1, 0) float64 stationary variance sigma_f^2 * beta_0^2 / (2 * alpha_0):
        # mixed condition kappa = max(1, sum_i |df/dx_i| |x_i| / |f|) over all real inputs
        # (x_1, x_2, alpha_0, beta_0, ell, sigma_f) (Gohberg & Koltracht 1993, Eq. 2.7;
        # Beltrán, Noferini & Vannieuwenhoven 2024, Theorem 5.11):
        a0_car1, b0_car1 = 1.3, 0.7
        car1 = carma_kernel(
            alpha=jnp.array([a0_car1], dtype=jnp.float64),
            beta=jnp.array([b0_car1], dtype=jnp.float64),
        )
        k_car1 = car1(x_away_1d, x_away_1d, lengthscale=1.0, output_scale=1.0)
        assert k_car1.dtype == jnp.float64
        with localcontext() as ctx:
            ctx.prec = 60
            expected_car1 = float((Decimal(b0_car1) ** 2) / (Decimal(2) * Decimal(a0_car1)))
        car1_in = (
            x_away_1d,
            x_away_1d,
            jnp.float64(a0_car1),
            jnp.float64(b0_car1),
            jnp.float64(1.0),
            jnp.float64(1.0),
        )
        car1_grads = jax.grad(
            lambda x1, x2, a0, b0, ell, sig: (
                (sig**2)
                * (b0**2)
                / (2.0 * a0)
                * jnp.exp(-a0 * optax.safe_norm(x1 - x2, min_norm=0.0) / ell)
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )(*car1_in)
        cond_car1_1 = max(
            1.0,
            sum(
                float(jnp.sum(jnp.abs(g) * jnp.abs(x)))
                for g, x in zip(car1_grads, car1_in, strict=True)
            )
            / abs(expected_car1),
        )
        car1_ratio = abs(float(k_car1[0, 0]) - expected_car1) / (cond_car1_1 * expected_car1 * u_64)
        assert car1_ratio < _LAPACK_C

        # 2) Closed-form coinciding predictive-variance gradients for C^1 kernels
        #    g_exact = -2 * (dk_*/dx_*)^T (K + sigma_n^2 I)^{-1} k_*:
        n_tr = x_tr_1d.shape[0]
        x_q0 = x_tr_1d[:1]
        diff_0 = x_q0[0, 0] - x_tr_1d[:, 0]  # 0 at index 0, nonzero at j >= 1
        r_0 = jnp.abs(diff_0)

        dk_rbf = -(os**2) * (diff_0 / (ls**2)) * jnp.exp(-0.5 * (r_0 / ls) ** 2)
        dk_m32 = -3.0 * (os**2) * (diff_0 / (ls**2)) * jnp.exp(-jnp.sqrt(3.0) * r_0 / ls)
        dk_m52 = (
            -(5.0 * (os**2) / (3.0 * (ls**2)))
            * (1.0 + jnp.sqrt(5.0) * r_0 / ls)
            * diff_0
            * jnp.exp(-jnp.sqrt(5.0) * r_0 / ls)
        )

        def _var_sum(dist: object) -> jax.Array:
            var = getattr(dist, "variance", None)
            assert var is not None
            return jnp.sum(var)

        for c1_name, c1_fn, dk_vec in (
            ("rbf", rbf_kernel, dk_rbf),
            ("matern32", matern32_kernel, dk_m32),
            ("matern52", matern52_kernel, dk_m52),
        ):
            st_c1 = fit_exact_gp(
                x_train=x_tr_1d,
                y_train=y_tr_1d,
                lengthscale=ls,
                output_scale=os,
                noise_std=ns,
                kernel_fn=c1_fn,
            )
            gram_c1 = c1_fn(x_tr_1d, x_tr_1d, lengthscale=ls, output_scale=os) + (ns**2) * jnp.eye(
                n_tr, dtype=jnp.float64
            )
            k_star_0 = c1_fn(x_q0, x_tr_1d, lengthscale=ls, output_scale=os)[0]
            g_exact_0 = float(-2.0 * jnp.dot(dk_vec, jnp.linalg.solve(gram_c1, k_star_0)))
            g_ad_0 = float(
                jax.grad(lambda xq, st=st_c1: _var_sum(predict_exact_gp(state=st, x_test=xq)))(
                    x_q0
                )[0, 0]
            )
            cond_gram_1 = float(np.linalg.cond(np.asarray(gram_c1), 1))
            # LAPACK dget04: SPD Gram tangent forward error (1-norm, kappa_1, no dim factor).
            grad_ratio = abs(g_ad_0 - g_exact_0) / (cond_gram_1 * abs(g_exact_0) * u_64)
            assert grad_ratio < _LAPACK_C, c1_name


def test_matern12_one_sided_slopes_and_rbf_zero_lag_second_derivative() -> None:
    """Verify Matern-1/2 zero subgradient / left-right slopes and RBF mixed second derivative."""
    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        x_q0 = jnp.array([[-0.6]], dtype=jnp.float64)
        ls = 0.55
        os = 1.1

        # Matern-1/2 at r = 0: AD returns minimum-norm subgradient 0.0; away from r = 0
        # on the right/left branches, AD matches closed-form -/+ (sigma_f^2 / ell) exp(-|dx|/ell):
        g_m12_zero = float(
            jax.grad(lambda xq: matern12_kernel(xq, x_q0, lengthscale=ls, output_scale=os)[0, 0])(
                x_q0
            )[0, 0]
        )
        assert g_m12_zero == 0.0
        dx_m12 = 0.25
        g_m12_right = float(
            jax.grad(lambda xq: matern12_kernel(xq, x_q0, lengthscale=ls, output_scale=os)[0, 0])(
                x_q0 + dx_m12
            )[0, 0]
        )
        g_m12_left = float(
            jax.grad(lambda xq: matern12_kernel(xq, x_q0, lengthscale=ls, output_scale=os)[0, 0])(
                x_q0 - dx_m12
            )[0, 0]
        )
        with localcontext() as ctx:
            ctx.prec = 60
            d_ls = Decimal(ls)
            d_os = Decimal(os)
            exact_m12_mag = float((d_os * d_os / d_ls) * (-Decimal(dx_m12) / d_ls).exp())
            exact_d2_rbf = float((d_os * d_os) / (d_ls * d_ls))
        # Mixed condition kappa = max(1, sum_i |df/dx_i| |x_i| / |f|) over all real inputs
        # (x_q, x_0, ls, os) (Gohberg & Koltracht 1993, Eq. 2.7; Beltrán, Noferini &
        # Vannieuwenhoven 2024, Theorem 5.11):
        x0_val = float(x_q0[0, 0])
        m12_r_in = (
            jnp.float64(x0_val + dx_m12),
            jnp.float64(x0_val),
            jnp.float64(ls),
            jnp.float64(os),
        )
        m12_r_grads = jax.grad(
            lambda xq, x0, ell, sig: -(sig**2 / ell) * jnp.exp(-(xq - x0) / ell),
            argnums=(0, 1, 2, 3),
        )(*m12_r_in)
        cond_m12_r = max(
            1.0,
            sum(float(jnp.abs(g) * jnp.abs(x)) for g, x in zip(m12_r_grads, m12_r_in, strict=True))
            / exact_m12_mag,
        )
        m12_l_in = (
            jnp.float64(x0_val - dx_m12),
            jnp.float64(x0_val),
            jnp.float64(ls),
            jnp.float64(os),
        )
        m12_l_grads = jax.grad(
            lambda xq, x0, ell, sig: (sig**2 / ell) * jnp.exp(-(x0 - xq) / ell),
            argnums=(0, 1, 2, 3),
        )(*m12_l_in)
        cond_m12_l = max(
            1.0,
            sum(float(jnp.abs(g) * jnp.abs(x)) for g, x in zip(m12_l_grads, m12_l_in, strict=True))
            / exact_m12_mag,
        )
        assert abs(g_m12_right - (-exact_m12_mag)) / (cond_m12_r * exact_m12_mag * u_64) < _LAPACK_C
        assert abs(g_m12_left - exact_m12_mag) / (cond_m12_l * exact_m12_mag * u_64) < _LAPACK_C

        # RBF mixed second derivative at r = 0 equals sigma_f^2 / ell^2. -d2k/dx1dx2 is even in
        # d = x1 - x2 and flat at d = 0 (zero one-sided slope), so x1 and x2 contribute 0; the
        # factor sig^2 / ell^2 contributes 2 (ell) + 2 (sig): kappa = 4 (Gohberg & Koltracht 1993,
        # Eq. 2.7; Beltrán, Noferini & Vannieuwenhoven 2024, Theorem 5.11):
        d2_rbf = float(
            jax.grad(
                lambda x1: jax.grad(
                    lambda x2: rbf_kernel(x1, x2, lengthscale=ls, output_scale=os)[0, 0]
                )(x_q0)[0, 0]
            )(x_q0)[0, 0]
        )
        d2_rbf_in = (jnp.float64(ls), jnp.float64(os))
        d2_rbf_grads = jax.grad(lambda ell, sig: sig**2 / ell**2, argnums=(0, 1))(*d2_rbf_in)
        cond_d2_rbf = max(
            1.0,
            sum(
                float(jnp.abs(g) * jnp.abs(x)) for g, x in zip(d2_rbf_grads, d2_rbf_in, strict=True)
            )
            / exact_d2_rbf,
        )
        assert abs(d2_rbf - exact_d2_rbf) / (cond_d2_rbf * exact_d2_rbf * u_64) < _LAPACK_C


def test_all_gp_kernels_have_finite_predictive_variance_gradients_at_zero_and_nonzero_lags() -> (
    None
):
    """Every kernel in ``opifex.uncertainty.gp.kernels`` has finite coinciding gradients and
    matches central finite differences within derived truncation + rounding bounds away from 0."""

    from opifex.uncertainty.gp import (
        additive_kernel,
        carma_kernel,
        celerite_complex_kernel,
        constrained_rbf_kernel,
        damped_oscillator_kernel,
        deep_kernel,
        graph_diffusion_kernel,
        kernel_sum,
        multi_output_lcm_kernel,
        orthogonal_additive_kernel,
    )

    def _var_sum(dist: object) -> jax.Array:
        var = getattr(dist, "variance", None)
        assert var is not None
        return jnp.sum(var)

    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        x_tr_1d = jnp.array([[-0.6], [-0.1], [0.35], [0.8]], dtype=jnp.float64)
        y_tr_1d = jnp.sin(2.0 * x_tr_1d[:, 0])
        x_away_1d = jnp.array([[0.12]], dtype=jnp.float64)
        ls = 0.55
        os = 1.1
        ns = 0.08

        univariate_kernels = (
            ("rbf", rbf_kernel),
            ("matern12", matern12_kernel),
            ("matern32", matern32_kernel),
            ("matern52", matern52_kernel),
            ("damped_oscillator", damped_oscillator_kernel(quality_factor=1.2)),
            ("celerite_complex", celerite_complex_kernel(sine_amplitude=0.15, frequency=1.5)),
            (
                "carma",
                carma_kernel(
                    alpha=jnp.array([1.2, 1.5], dtype=jnp.float64),
                    beta=jnp.array([0.8, 0.2], dtype=jnp.float64),
                ),
            ),
            ("constrained_rbf", constrained_rbf_kernel(input_mean=0.0, input_std=1.0)),
            ("kernel_sum", kernel_sum(kernel_fns=(rbf_kernel, matern32_kernel))),
            ("additive_1d", additive_kernel(component_kernel_fns=(matern52_kernel,))),
            (
                "orthogonal_additive_1d",
                orthogonal_additive_kernel(
                    base_kernel_fns=(matern32_kernel,),
                    max_order=1,
                    order_variances=jnp.array([0.2, 0.8], dtype=jnp.float64),
                ),
            ),
            (
                "deep_matern32",
                deep_kernel(
                    feature_map=lambda x: jnp.tanh(1.3 * x), base_kernel_fn=matern32_kernel
                ),
            ),
        )

        def _fd_defect_check(fn, x_pt: jax.Array, label: str) -> None:
            """Labelled numerical-differentiation defect detector via 8th-order adaptive SciPy stencil."""
            ad_val = float(jax.grad(fn)(x_pt)[0, 0])
            vec_fn = np.vectorize(
                lambda s: float(fn(jnp.array([[float(s)]], dtype=jnp.float64))),
                otypes=[np.float64],
            )
            res = derivative(vec_fn, float(x_pt[0, 0]), initial_step=5e-3)
            assert bool(res.success), label
            defect_scale = max(abs(float(res.df)), 1.0) * math.cbrt(u_64)
            assert abs(ad_val - float(res.df)) / defect_scale <= _LAPACK_C, label

        for name, k_fn in univariate_kernels:
            state = fit_exact_gp(
                x_train=x_tr_1d,
                y_train=y_tr_1d,
                lengthscale=ls,
                output_scale=os,
                noise_std=ns,
                kernel_fn=k_fn,
            )
            var_fn = lambda xq, st=state: _var_sum(predict_exact_gp(state=st, x_test=xq))
            g_coincide = jax.grad(var_fn)(x_tr_1d[:1])
            assert bool(jnp.all(jnp.isfinite(g_coincide))), name
            g_away = jax.grad(var_fn)(x_away_1d)
            assert bool(jnp.all(jnp.isfinite(g_away))), name
            _fd_defect_check(var_fn, x_away_1d, name)

        # Multi-output task-indexed ICM and LCM with Matern base kernels:
        b_mat = jnp.array([[1.0, 0.25], [0.25, 0.9]], dtype=jnp.float64)
        icm_matern = multi_output_icm_kernel(
            base_kernel_fn=matern32_kernel, coregionalisation=b_mat
        )
        lcm_matern = multi_output_lcm_kernel(
            components=(
                (matern32_kernel, b_mat),
                (matern52_kernel, jnp.array([[0.6, -0.1], [-0.1, 0.7]], dtype=jnp.float64)),
            )
        )
        x_tr_mo = jnp.array(
            [[-0.5, 0.0], [0.1, 0.0], [0.6, 0.0], [-0.3, 1.0], [0.4, 1.0]], dtype=jnp.float64
        )
        y_tr_mo = jnp.array([0.3, -0.2, 0.7, -0.5, 0.4], dtype=jnp.float64)
        for mo_name, mo_k in (("icm", icm_matern), ("lcm", lcm_matern)):
            st_mo = fit_exact_gp(
                x_train=x_tr_mo,
                y_train=y_tr_mo,
                lengthscale=0.5,
                output_scale=1.0,
                noise_std=0.08,
                kernel_fn=mo_k,
            )
            mo_var = lambda feat, st=st_mo: _var_sum(
                predict_exact_gp(
                    state=st,
                    x_test=jnp.concatenate([feat, jnp.zeros((1, 1), dtype=jnp.float64)], axis=1),
                )
            )
            assert bool(jnp.all(jnp.isfinite(jax.grad(mo_var)(x_tr_mo[:1, :1])))), mo_name
            _fd_defect_check(mo_var, x_away_1d, mo_name)

        # Graph diffusion kernel (discrete node indices; differentiable w.r.t. hyperparameters):
        eigvals = jnp.array([0.0, 1.0, 2.0], dtype=jnp.float64)
        eigvecs = jnp.eye(3, dtype=jnp.float64)
        g_diff_k = graph_diffusion_kernel(
            laplacian_eigenvalues=eigvals, laplacian_eigenvectors=eigvecs
        )
        nodes_tr = jnp.array([[0], [1]], dtype=jnp.int32)
        y_nodes = jnp.array([0.5, -0.4], dtype=jnp.float64)
        g_hp = jax.grad(
            lambda ls_in: _var_sum(
                predict_exact_gp(
                    state=fit_exact_gp(
                        x_train=nodes_tr,
                        y_train=y_nodes,
                        lengthscale=ls_in,
                        output_scale=1.0,
                        noise_std=0.1,
                        kernel_fn=g_diff_k,
                    ),
                    x_test=nodes_tr[:1],
                )
            )
        )(jnp.float64(0.7))
        assert bool(jnp.isfinite(g_hp))


def test_matern32_and_matern52_second_derivatives_at_zero_lag() -> None:
    """Mixed second derivatives d^2k/(dx1 dx2) at r = 0 match Rasmussen & Williams (2006, §9.4,
    Eq. 9.1): 3*sigma^2/ell^2 for Matérn-3/2 and 5*sigma^2/(3*ell^2) for Matérn-5/2."""
    with jax.enable_x64(True):
        x0 = jnp.array([[0.25]], dtype=jnp.float64)
        ls = 0.5
        os = 2.0
        d2_m32 = jax.grad(
            lambda x1: jax.grad(
                lambda x2: matern32_kernel(x1, x2, lengthscale=ls, output_scale=os)[0, 0]
            )(x0)[0, 0]
        )(x0)[0, 0]
        d2_m52 = jax.grad(
            lambda x1: jax.grad(
                lambda x2: matern52_kernel(x1, x2, lengthscale=ls, output_scale=os)[0, 0]
            )(x0)[0, 0]
        )(x0)[0, 0]
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        with localcontext() as ctx:
            ctx.prec = 60
            expected_m32 = float(Decimal(3) * (Decimal(os) ** 2) / (Decimal(ls) ** 2))
            expected_m52 = float(
                Decimal(5) * (Decimal(os) ** 2) / (Decimal(3) * (Decimal(ls) ** 2))
            )
        d2_mat_in = (jnp.float64(ls), jnp.float64(os))
        d2_m32_grads = jax.grad(lambda ell, sig: 3.0 * sig**2 / ell**2, argnums=(0, 1))(*d2_mat_in)
        # -d2k/dx1dx2 for Matern-3/2 is sig^2 a^2 (1 - a|d|) exp(-a|d|), a = sqrt(3) / ell,
        # d = x1 - x2. It has a kink at d = 0 with relative one-sided slope 2a, and
        # |delta d| <= eta (|x1| + |x2|), so kappa = 4 + 2a(|x1| + |x2|), which equals Rice's
        # value here (Gohberg & Koltracht 1993, Eq. 2.7; Beltrán, Noferini & Vannieuwenhoven 2024,
        # Theorem 5.11).
        a_m32 = math.sqrt(3.0) / ls
        x_m = float(x0[0, 0])
        cond_d2_m32 = max(
            1.0,
            sum(
                float(jnp.abs(g) * jnp.abs(x)) for g, x in zip(d2_m32_grads, d2_mat_in, strict=True)
            )
            / expected_m32,
        ) + 2.0 * a_m32 * (abs(x_m) + abs(x_m))
        # -d2k/dx1dx2 for Matern-5/2 is flat at d = 0 (zero one-sided slope), so x1 and x2
        # contribute 0; the factor sig^2 / ell^2 contributes 2 (ell) + 2 (sig): kappa = 4.
        d2_m52_grads = jax.grad(lambda ell, sig: (5.0 / 3.0) * sig**2 / ell**2, argnums=(0, 1))(
            *d2_mat_in
        )
        cond_d2_m52 = max(
            1.0,
            sum(
                float(jnp.abs(g) * jnp.abs(x)) for g, x in zip(d2_m52_grads, d2_mat_in, strict=True)
            )
            / expected_m52,
        )
        # Mixed condition over (x_1, x_2, ls, os), derived above (LAPACK dget04):
        assert abs(float(d2_m32) - expected_m32) / (cond_d2_m32 * expected_m32 * u_64) < _LAPACK_C
        assert abs(float(d2_m52) - expected_m52) / (cond_d2_m52 * expected_m52 * u_64) < _LAPACK_C


def test_matern_variance_gradients_across_exact_laplace_svgp_and_multi_fidelity_models() -> None:
    """Matern predictive-variance gradients w.r.t. x_test are finite across all 6 GP estimators."""
    from opifex.uncertainty.gp import (
        bernoulli_log_likelihood,
        fit_bernoulli_laplace_gp,
        fit_svgp,
        init_stochastic_svgp_state,
        predict_laplace_latent_moments,
        predict_stochastic_svgp,
        predict_svgp,
    )
    from opifex.uncertainty.multi_fidelity import (
        fit_linear_multi_fidelity_gp,
        fit_nonlinear_multi_fidelity_gp,
        predict_linear_multi_fidelity_gp,
        predict_nonlinear_multi_fidelity_gp,
    )

    def _var_sum(dist: object) -> jax.Array:
        var = getattr(dist, "variance", None)
        assert var is not None
        return jnp.sum(var)

    x_tr = jnp.array([[-0.8, 0.2], [-0.2, -0.4], [0.3, 0.5], [0.7, -0.1]], dtype=jnp.float32)
    y_reg = jnp.array([0.4, -0.3, 0.7, -0.2], dtype=jnp.float32)
    y_cls = jnp.array([1.0, -1.0, 1.0, -1.0], dtype=jnp.float32)

    st_ex = fit_exact_gp(
        x_train=x_tr,
        y_train=y_reg,
        lengthscale=0.6,
        output_scale=1.0,
        noise_std=0.1,
        kernel_fn=matern32_kernel,
    )
    st_lap = fit_bernoulli_laplace_gp(
        x_train=x_tr,
        y_train=y_cls,
        lengthscale=0.6,
        output_scale=1.0,
        kernel_fn=matern32_kernel,
    )
    st_svgp = fit_svgp(
        x_train=x_tr,
        y_train=y_reg,
        x_inducing=x_tr[:3],
        lengthscale=0.6,
        output_scale=1.0,
        noise_std=0.1,
        kernel_fn=matern52_kernel,
    )
    st_ssvgp = init_stochastic_svgp_state(
        x_inducing=x_tr[:3],
        lengthscale=0.6,
        output_scale=1.0,
        log_likelihood_fn=bernoulli_log_likelihood,
        kernel_fn=matern12_kernel,
    )
    st_lmf = fit_linear_multi_fidelity_gp(
        x_train_per_level=(x_tr, x_tr[:2]),
        y_train_per_level=(y_reg, y_reg[:2]),
        lengthscales=(0.6, 0.6),
        output_scales=(1.0, 0.5),
        scaling_factors=(0.9,),
        noise_std=0.1,
        base_kernel_fn=matern32_kernel,
    )
    st_nmf = fit_nonlinear_multi_fidelity_gp(
        x_train_per_level=(x_tr, x_tr[:2]),
        y_train_per_level=(y_reg, y_reg[:2]),
        lengthscales=(0.6, 0.6),
        output_scales=(1.0, 0.5),
        noise_std=0.1,
        base_kernel_fn=matern32_kernel,
    )

    for q_pt in (x_tr[:1], jnp.array([[0.1, 0.15]], dtype=jnp.float32)):
        assert bool(
            jnp.all(
                jnp.isfinite(
                    jax.grad(lambda x: _var_sum(predict_exact_gp(state=st_ex, x_test=x)))(q_pt)
                )
            )
        )
        assert bool(
            jnp.all(
                jnp.isfinite(
                    jax.grad(
                        lambda x: jnp.sum(predict_laplace_latent_moments(state=st_lap, x_test=x)[1])
                    )(q_pt)
                )
            )
        )
        assert bool(
            jnp.all(
                jnp.isfinite(
                    jax.grad(lambda x: _var_sum(predict_svgp(state=st_svgp, x_test=x)))(q_pt)
                )
            )
        )
        assert bool(
            jnp.all(
                jnp.isfinite(
                    jax.grad(lambda x: _var_sum(predict_stochastic_svgp(state=st_ssvgp, x_test=x)))(
                        q_pt
                    )
                )
            )
        )
        assert bool(
            jnp.all(
                jnp.isfinite(
                    jax.grad(
                        lambda x: _var_sum(
                            predict_linear_multi_fidelity_gp(state=st_lmf, x_test=x, target_level=1)
                        )
                    )(q_pt)
                )
            )
        )
        assert bool(
            jnp.all(
                jnp.isfinite(
                    jax.grad(
                        lambda x: _var_sum(
                            predict_nonlinear_multi_fidelity_gp(
                                state=st_nmf,
                                x_test=x,
                                target_level=1,
                                num_samples=16,
                                rng_key=jax.random.key(0),
                            )
                        )
                    )(q_pt)
                )
            )
        )


def test_matern52_fourth_order_zero_lag_derivative_is_exact() -> None:
    """Verify exact 2nd- and 4th-order zero-lag AD on Matern-5/2 (no 0.5 subgradient bias)."""
    with jax.enable_x64(True):
        u_64 = 0.5 * float(jnp.finfo(jnp.float64).eps)
        x0 = jnp.float64(0.37)
        ls = 0.65
        os = 1.25

        def k_scalar(a: jax.Array, b: jax.Array) -> jax.Array:
            return matern52_kernel(
                a.reshape(1, 1), b.reshape(1, 1), lengthscale=ls, output_scale=os
            )[0, 0]

        d1 = jax.grad(k_scalar, argnums=0)
        d2 = jax.grad(d1, argnums=0)
        d3 = jax.grad(d2, argnums=0)
        d4 = jax.grad(d3, argnums=0)
        d4_mixed = jax.grad(jax.grad(d2, argnums=1), argnums=1)

        val_d2 = float(d2(x0, x0))
        val_d4 = float(d4(x0, x0))
        val_d4_mixed = float(d4_mixed(x0, x0))

        with localcontext() as ctx:
            ctx.prec = 60
            d_ls = Decimal(ls)
            d_os = Decimal(os)
            exact_d2 = float(-(Decimal(5) * d_os * d_os) / (Decimal(3) * d_ls * d_ls))
            exact_d4 = float((Decimal(25) * d_os * d_os) / (d_ls**4))

        # Condition numbers w.r.t. (ls, os): 2 + 2 = 4 for d2, 4 + 2 = 6 for d4.
        assert abs(val_d2 - exact_d2) / (4.0 * abs(exact_d2) * u_64) < _LAPACK_C
        assert abs(val_d4 - exact_d4) / (6.0 * abs(exact_d4) * u_64) < _LAPACK_C
        assert abs(val_d4_mixed - exact_d4) / (6.0 * abs(exact_d4) * u_64) < _LAPACK_C


def test_matern12_coinciding_pair_grad_nan_free_under_debug_nans() -> None:
    """Coinciding inputs in matern12_kernel stay NaN-free under jax.debug_nans(True) during AD."""
    with jax.debug_nans(True):
        x = jnp.array([[0.25, -0.5]], dtype=jnp.float32)

        def obj(inp: jax.Array) -> jax.Array:
            return jnp.sum(matern12_kernel(inp, inp, lengthscale=1.0, output_scale=1.0))

        g = jax.jit(jax.grad(obj))(x)
        assert bool(jnp.all(jnp.isfinite(g)))
        np.testing.assert_array_equal(np.asarray(g), np.zeros((1, 2), dtype=np.float32))
        _, t = jax.jvp(obj, (x,), (jnp.ones_like(x),))
        assert bool(jnp.isfinite(t))
