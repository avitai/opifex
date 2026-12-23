"""Tests for Taylor (2024 GMD) conservative baseline-shifted grid remapping."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opifex.fields.remapping import (
    conservative_remap,
    ELLPACKRemapper,
    RemapCorrection,
    SeparableRemapper,
)


def _make_ellpack_remapper(
    n_src: int = 256, n_dst: int = 128, k: int = 8, seed: int = 11
) -> tuple[ELLPACKRemapper, np.ndarray, np.ndarray, np.ndarray]:
    """Build a row-consistent float32 ELLPACK remapper with perturbed true areas."""
    rng = np.random.default_rng(seed)
    # Build sparse overlap weights in float64 with exact row-sum = 1, then cast to float32.
    base_idx = np.linspace(0, n_src - k, n_dst, dtype=np.int32)
    indices = base_idx[:, None] + np.arange(k, dtype=np.int32)[None, :]
    raw_w = rng.dirichlet(np.ones(k), size=n_dst)
    # Approximate areas vs true areas (slightly differing spherical area formulas per Taylor 2024).
    src_areas_64 = 1.0 + 0.15 * np.sin(np.linspace(0.0, np.pi, n_src))
    dst_areas_64 = np.full(n_dst, src_areas_64.sum() / n_dst, dtype=np.float64)
    dst_areas_64 *= 1.0 + 0.05 * np.cos(np.linspace(0.0, 2.0 * np.pi, n_dst))
    dst_areas_64 *= src_areas_64.sum() / dst_areas_64.sum()

    remapper = ELLPACKRemapper(
        indices=jnp.asarray(indices, dtype=jnp.int32),
        weights=jnp.asarray(raw_w, dtype=jnp.float32),
        src_areas=jnp.asarray(src_areas_64, dtype=jnp.float32),
        dst_areas=jnp.asarray(dst_areas_64, dtype=jnp.float32),
    )
    return remapper, raw_w, src_areas_64, dst_areas_64


@pytest.mark.parametrize("correction", ["anomaly", "uniform", "multiplicative", "monotone"])
def test_bit_exact_constant_preservation_in_float32(correction: RemapCorrection) -> None:
    """Baseline-shifted remapping preserves constant fields bit-exactly in float32."""
    remapper, _, _, _ = _make_ellpack_remapper()
    const_val = np.float32(101325.0)
    field = jnp.full((256,), const_val, dtype=jnp.float32)

    out = jax.jit(lambda u: conservative_remap(remapper, u, correction=correction))(field)
    assert out.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(out - const_val))) == 0.0


def test_perturbation_space_float32_accuracy_beats_direct_matvec() -> None:
    """Shifted perturbation remapping recovers 4+ decimal digits on large-baseline float32 fields."""
    remapper, raw_w_64, src_a_64, _ = _make_ellpack_remapper(n_src=256, n_dst=128, k=16, seed=3)
    rng = np.random.default_rng(7)
    pert_true = rng.uniform(-1.0, 1.0, size=256).astype(np.float32)
    field_32 = jnp.asarray(np.float32(101325.0) + pert_true, dtype=jnp.float32)

    # Exact float64 perturbation reference from the actual float32 input.
    field_64 = np.asarray(field_32, dtype=np.float64)
    mean_64 = float(np.sum(field_64 * src_a_64) / np.sum(src_a_64))
    idx_np = np.asarray(remapper.indices)
    ref_pert = np.sum(raw_w_64 * (field_64[idx_np] - mean_64), axis=-1)

    baseline, got_pert = conservative_remap(
        remapper, field_32, correction="anomaly", return_perturbation=True
    )
    assert baseline.dtype == jnp.float32
    assert got_pert.dtype == jnp.float32
    shifted_err = float(np.max(np.abs(np.asarray(got_pert, dtype=np.float64) - ref_pert)))
    # Positive control: unshifted W @ u in float32 loses precision to row-sum roundoff * 101325.
    raw_out = remapper.apply_raw(field_32)
    direct_err = float(np.max(np.abs((np.asarray(raw_out, dtype=np.float64) - mean_64) - ref_pert)))
    assert shifted_err < 1e-5
    assert shifted_err * 100.0 < direct_err


@pytest.mark.parametrize("correction", ["uniform", "multiplicative", "monotone"])
def test_true_area_conservation_and_monotone_bounds_taylor_2024(
    correction: RemapCorrection,
) -> None:
    """Uniform, multiplicative, and monotone post-corrections conserve true-area global mean."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(29)
        n_src, n_dst, k = 64, 32, 4
        idx = np.linspace(0, n_src - k, n_dst, dtype=np.int32)[:, None] + np.arange(k)[None, :]
        w = rng.dirichlet(np.ones(k), size=n_dst)
        src_a = 1.0 + 0.2 * rng.random(n_src)
        dst_a = 1.0 + 0.3 * rng.random(n_dst)
        dst_a *= src_a.sum() / dst_a.sum()

        remapper = ELLPACKRemapper(
            indices=jnp.asarray(idx, dtype=jnp.int32),
            weights=jnp.asarray(w, dtype=jnp.float64),
            src_areas=jnp.asarray(src_a, dtype=jnp.float64),
            dst_areas=jnp.asarray(dst_a, dtype=jnp.float64),
        )
        # Positive field with a sharp peak near max to stress monotone bounds preservation.
        field = jnp.asarray(1.0 + 9.0 * (np.linspace(0.0, 1.0, n_src) ** 4), dtype=jnp.float64)

        remapped = conservative_remap(remapper, field, correction=correction)
        src_int = float(jnp.sum(field * remapper.src_areas))
        dst_int = float(jnp.sum(remapped * remapper.dst_areas))
        assert abs(dst_int - src_int) / abs(src_int) < 1e-12
        if correction == "monotone":
            assert float(jnp.min(remapped)) >= float(jnp.min(field)) - 1e-15
            assert float(jnp.max(remapped)) <= float(jnp.max(field)) + 1e-15


@pytest.mark.parametrize(
    ("field_vals", "dst_areas"),
    [
        ([0.98, 0.99, 0.5, 0.0], [0.2, 0.8, 1.0, 2.0]),
        ([1.0, 0.95, 0.5, 0.0], [0.2, 0.8, 1.0, 2.0]),
        ([1.0, 0.5, 0.5, 0.0], [0.8, 1.0, 1.0, 1.2]),
        ([0.0, 0.02, 0.5, 1.0], [2.0, 1.0, 0.8, 0.2]),
    ],
)
def test_monotone_nonuniform_newton_path_conserves_mean_and_bounds(
    field_vals: list[float], dst_areas: list[float]
) -> None:
    """When uniform shift violates bounds, safeguarded Newton preserves both bounds and integral."""
    with jax.enable_x64(True):
        field = jnp.asarray(field_vals, dtype=jnp.float64)
        src_a = jnp.ones((4,), dtype=jnp.float64)
        dst_a = jnp.asarray(dst_areas, dtype=jnp.float64)
        remapper = SeparableRemapper(
            axis_weights=(jnp.eye(4, dtype=jnp.float64),),
            src_areas=src_a,
            dst_areas=dst_a,
        )
        # Positive control: uniform correction violates [f_min, f_max] on every case here.
        unif = conservative_remap(remapper, field, correction="uniform")
        assert (
            float(jnp.max(unif)) > float(jnp.max(field)) + 1e-6
            or float(jnp.min(unif)) < float(jnp.min(field)) - 1e-6
        )

        mono = conservative_remap(remapper, field, correction="monotone")
        src_int = float(jnp.sum(field * src_a))
        dst_int = float(jnp.sum(mono * dst_a))
        assert abs(dst_int - src_int) / max(abs(src_int), 1.0) < 1e-13
        assert float(jnp.min(mono)) >= float(jnp.min(field)) - 1e-15
        assert float(jnp.max(mono)) <= float(jnp.max(field)) + 1e-15


def test_default_correction_conserves_true_area_and_infeasible_monotone_signals_nan() -> None:
    """Default remapping conserves true-area mean and infeasible monotone targets return NaN."""
    with jax.enable_x64(True):
        remapper, _, _, _ = _make_ellpack_remapper(n_src=64, n_dst=32, k=4, seed=5)
        remapper64 = ELLPACKRemapper(
            indices=remapper.indices,
            weights=remapper.weights.astype(jnp.float64),
            src_areas=remapper.src_areas.astype(jnp.float64),
            dst_areas=remapper.dst_areas.astype(jnp.float64),
        )
        field = jnp.linspace(0.0, 1.0, 64, dtype=jnp.float64)
        out_default = conservative_remap(remapper64, field)
        src_int = float(jnp.sum(field * remapper64.src_areas))
        dst_int = float(jnp.sum(out_default * remapper64.dst_areas))
        assert abs(dst_int - src_int) / abs(src_int) < 1e-12

        infeasible = conservative_remap(remapper64, field, correction="monotone", area_scale=3.0)
        assert bool(jnp.all(jnp.isnan(infeasible)))


def test_separable_remapper_2d_masks_and_jax_transforms() -> None:
    """SeparableRemapper supports 2D fields, partial masks, jit, vmap, grad, and strict promotion."""
    rng = np.random.default_rng(42)
    wx = jnp.asarray(rng.dirichlet(np.ones(8), size=5), dtype=jnp.float32)
    wy = jnp.asarray(rng.dirichlet(np.ones(6), size=4), dtype=jnp.float32)
    src_areas = jnp.ones((8, 6), dtype=jnp.float32)
    dst_areas = jnp.full((5, 4), 48.0 / 20.0, dtype=jnp.float32)
    remapper = SeparableRemapper(axis_weights=(wx, wy), src_areas=src_areas, dst_areas=dst_areas)

    fields = jnp.asarray(rng.uniform(250.0, 310.0, size=(3, 8, 6)), dtype=jnp.float32)
    src_mask = jnp.ones((8, 6), dtype=jnp.float32).at[0, 0].set(0.0)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        out = jax.jit(
            jax.vmap(
                lambda u: conservative_remap(remapper, u, correction="uniform", src_mask=src_mask)
            )
        )(fields)
        grad_u = jax.jit(
            jax.grad(
                lambda u: jnp.sum(
                    conservative_remap(remapper, u, correction="uniform", src_mask=src_mask) ** 2
                )
            )
        )(fields[0])
    assert out.shape == (3, 5, 4)
    assert out.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(out)))
    assert bool(jnp.all(jnp.isfinite(grad_u)))


@pytest.mark.parametrize("span", [5e-8, 5e-6, 5e-2, 5.0])
def test_monotone_remap_conserves_mean_on_small_spans(span: float) -> None:
    """Exact box-and-mean projection conserves small-span float32 fields within COMPOSE tol."""
    eps32 = float(jnp.finfo(jnp.float32).eps)
    idx = jnp.arange(4, dtype=jnp.int32)[:, None]
    wts = jnp.ones((4, 1), dtype=jnp.float32)
    src_a = jnp.ones((4,), dtype=jnp.float32)
    dst_a = jnp.asarray([1.0, 1.0, 3.0, 1.0], dtype=jnp.float32)
    remapper = ELLPACKRemapper(indices=idx, weights=wts, src_areas=src_a, dst_areas=dst_a)
    field = jnp.asarray([0.0, 0.0, span, 0.0], dtype=jnp.float32)

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        out = conservative_remap(remapper, field, correction="monotone")
    b = 6.0 * float(field[2]) / 4.0
    got_b = float(np.sum(np.asarray(out, dtype=np.float64) * np.asarray(dst_a, dtype=np.float64)))
    max_term = float(
        np.max(np.abs(np.asarray(dst_a, dtype=np.float64) * np.asarray(out, np.float64)))
    )
    assert abs(got_b - b) <= 10.0 * eps32 * max(abs(b), max_term)
    assert bool(jnp.all((out >= 0.0) & (out <= field[2])))


@pytest.mark.parametrize("span", [1e-9, 1e-7])
def test_monotone_remap_near_upper_bound_and_transforms(span: float) -> None:
    """Monotone remap stays accurate near f_max and composes with jit/vmap/grad/jvp/scan."""
    eps32 = float(jnp.finfo(jnp.float32).eps)
    remapper, _, _, _ = _make_ellpack_remapper(n_src=48, n_dst=32, k=4, seed=19)
    rng = np.random.default_rng(19)
    base = 3e-6
    field = jnp.asarray(base + span * rng.uniform(0.0, 1.0, size=48), dtype=jnp.float32)
    # Choose area_scale pushing target near the upper bound f_max.
    f_min = float(jnp.min(field))
    f_max = float(jnp.max(field))
    src_mean = float(jnp.sum(field * remapper.src_areas) / jnp.sum(remapper.src_areas))
    target = src_mean + 0.8 * (f_max - src_mean)
    area_scale = target / src_mean

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        out = jax.jit(
            lambda u: conservative_remap(remapper, u, correction="monotone", area_scale=area_scale)
        )(field)
        got_b = float(
            np.sum(
                np.asarray(out, dtype=np.float64) * np.asarray(remapper.dst_areas, dtype=np.float64)
            )
        )
        w_sum = float(np.sum(np.asarray(remapper.dst_areas, dtype=np.float64)))
        b = w_sum * target
        max_term = float(
            np.max(
                np.abs(
                    np.asarray(remapper.dst_areas, dtype=np.float64)
                    * np.asarray(out, dtype=np.float64)
                )
            )
        )
        assert abs(got_b - b) <= 10.0 * eps32 * max(abs(b), max_term)
        assert bool(jnp.all((out >= f_min) & (out <= f_max)))

        # Verify vmap, grad, jvp, and lax.scan composability.
        batch = jnp.stack([field, field], axis=0)
        vmapped = jax.jit(
            jax.vmap(
                lambda u: conservative_remap(
                    remapper, u, correction="monotone", area_scale=area_scale
                )
            )
        )(batch)
        assert vmapped.shape == (2, 32)
        assert bool(jnp.all(jnp.isfinite(vmapped)))

        g = jax.jit(
            jax.grad(
                lambda u: jnp.sum(
                    conservative_remap(remapper, u, correction="monotone", area_scale=area_scale)
                    ** 2
                )
            )
        )(field)
        assert bool(jnp.all(jnp.isfinite(g)))

        _, tang = jax.jvp(
            lambda u: conservative_remap(remapper, u, correction="monotone", area_scale=area_scale),
            (field,),
            (jnp.ones_like(field),),
        )
        assert bool(jnp.all(jnp.isfinite(tang)))

        _, scanned = jax.jit(
            lambda xs: jax.lax.scan(
                lambda c, u: (
                    c,
                    conservative_remap(remapper, u, correction="monotone", area_scale=area_scale),
                ),
                jnp.int32(0),
                xs,
            )
        )(batch)
        assert scanned.shape == (2, 32)
        assert bool(jnp.all(jnp.isfinite(scanned)))
