"""Characterization tests for ConservationLawEnforcer dispatch (Task 12.3.11 B).

``conservation.py`` is the single source of truth for conservation-law
violation functions. ``ConservationLawEnforcer`` previously reimplemented
"simplified/for demonstration" bodies inline.

Only ``_compute_symmetry_conservation`` has an exact equivalent in
``conservation.py`` (``symmetry_violation``): both compute the reflection
residual ``mean((f - flip(f))**2)``. The other laws (mass / momentum /
energy / particle_number / charge) use a *different* single-state
self-consistency formulation with no two-argument ``(y_pred, y_true)``
counterpart in ``conservation.py``, so they are retained unchanged.

These tests pin:
  * symmetry == the VETTED ``conservation.symmetry_violation`` result
    (tolerance gating now applied -- a deliberate correctness fix), and
  * the remaining five laws keep their existing numeric behaviour.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from opifex.core.physics import conservation as conservation_module
from opifex.core.physics.losses import (
    ConservationLawEnforcer,
    PhysicsInformedLoss,
    PhysicsLossConfig,
)
from opifex.fields import Box, CenteredGrid, Extrapolation


class TestSymmetryDispatch:
    """Symmetry must match conservation.symmetry_violation exactly."""

    def test_symmetric_field_matches_vetted(self) -> None:
        """A perfectly symmetric field yields the vetted (zero) violation."""
        enforcer = ConservationLawEnforcer(["symmetry"], tolerance=1e-6)
        field = jnp.array([1.0, 2.0, 3.0, 2.0, 1.0])

        residual = enforcer.compute_residual("symmetry", field)
        vetted = conservation_module.symmetry_violation(field, tolerance=1e-6)

        assert jnp.allclose(residual, vetted)
        assert jnp.allclose(residual, 0.0, atol=1e-6)

    def test_asymmetric_field_matches_vetted(self) -> None:
        """An asymmetric field matches the vetted violation value."""
        enforcer = ConservationLawEnforcer(["symmetry"], tolerance=1e-6)
        field = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])

        residual = enforcer.compute_residual("symmetry", field)
        vetted = conservation_module.symmetry_violation(field, tolerance=1e-6)

        assert jnp.allclose(residual, vetted)
        # Strong asymmetry sits well above tolerance, so it passes through.
        assert float(residual) > 0.1

    def test_batched_field_matches_vetted(self) -> None:
        """Batched 2D fields dispatch with identical results."""
        enforcer = ConservationLawEnforcer(["symmetry"], tolerance=1e-6)
        x = jnp.linspace(-1.0, 1.0, 32)
        field = jnp.tile(jnp.exp(-(x**2)), (64, 1))

        residual = enforcer.compute_residual("symmetry", field)
        vetted = conservation_module.symmetry_violation(field, tolerance=1e-6)

        assert jnp.allclose(residual, vetted)

    def test_tolerance_gating_is_honoured(self) -> None:
        """Sub-tolerance asymmetry is gated to zero by the vetted function.

        This pins the deliberate correctness change: the previous inline body
        returned the raw (tiny) residual; the vetted function zeroes any value
        below ``tolerance``.
        """
        enforcer = ConservationLawEnforcer(["symmetry"], tolerance=1e-3)
        # Asymmetry magnitude ~5e-9, far below tolerance 1e-3.
        field = jnp.array([1.0, 1.0, 1.0, 1.0 + 1e-4])

        residual = enforcer.compute_residual("symmetry", field)
        vetted = conservation_module.symmetry_violation(field, tolerance=1e-3)

        assert jnp.allclose(residual, vetted)
        assert float(residual) == 0.0


class TestMassAndRetainedLaws:
    """Mass dispatches to discrete continuity/divergence; remaining laws keep their values."""

    def test_mass_penalizes_divergence_and_vanishes_on_solenoidal_flow(self) -> None:
        """Explicit grids use Cartesian stencils while scattered collocation points use autodiff."""
        enforcer = ConservationLawEnforcer(["mass"], tolerance=1e-6)
        uniform_velocity = jnp.full((4, 1), 0.5)
        assert float(enforcer.compute_residual("mass", uniform_velocity, cell_sizes=1.0)) == 0.0

        # Linear 1D ramp v_i = 0.1 * i on unit grid has interior central difference 0.1 -> MSE = 0.01.
        diverging_velocity = jnp.array([[0.1], [0.2], [0.3]])
        residual = enforcer.compute_residual(
            "mass", diverging_velocity, cell_sizes=1.0, boundary="interior"
        )
        assert jnp.allclose(residual, 0.01)

        # CenteredGrid provides its own explicit grid spacing and boundary contract.
        box = Box(lower=(0.0, 0.0), upper=(1.0, 1.0))
        coords_grid = CenteredGrid(jnp.zeros((8, 8)), box, Extrapolation.NEUMANN).cell_centers()
        vel_grid = CenteredGrid(
            jnp.stack([2.0 * coords_grid[..., 0], -2.0 * coords_grid[..., 1]], axis=-1),
            box,
            Extrapolation.NEUMANN,
        )
        # Interior divergence of (2x, -2y) vanishes; only Neumann wall cells are non-zero, while
        # a constant flow vanishes everywhere including Neumann walls.
        const_grid = CenteredGrid(
            jnp.broadcast_to(jnp.array([0.4, -0.25]), (8, 8, 2)),
            box,
            Extrapolation.NEUMANN,
        )
        assert float(enforcer.compute_residual("mass", const_grid)) == 0.0
        assert float(enforcer.compute_residual("mass", vel_grid)) > 0.0

        # Space-time (density, velocity) tuple requires explicit dt and cell_sizes.
        rho = jnp.ones((3, 5, 5))
        solenoidal_vel = jnp.broadcast_to(jnp.array([0.4, -0.25]), (3, 5, 5, 2))
        assert (
            float(
                enforcer.compute_residual(
                    "mass",
                    (rho, solenoidal_vel),
                    dt=0.1,
                    cell_sizes=(0.25, 0.25),
                    boundary="interior",
                )
            )
            == 0.0
        )
        with pytest.raises(ValueError, match="dt"):
            enforcer.compute_residual("mass", (rho, solenoidal_vel), cell_sizes=0.25)
        with pytest.raises(ValueError, match="cell_sizes"):
            enforcer.compute_residual("mass", (rho, solenoidal_vel), dt=0.1)

        # CenteredGrid pair or mixed grid/array tuple raises TypeError (CenteredGrid stores
        # spatial axes first without a leading time axis; callers pass raw arrays + grid.dx).
        rho_cg = CenteredGrid(
            values=jnp.ones((4, 16, 16)), box=box, extrapolation=Extrapolation.NEUMANN
        )
        vel_cg = CenteredGrid(
            values=jnp.ones((4, 16, 16, 2)), box=box, extrapolation=Extrapolation.NEUMANN
        )
        with pytest.raises(TypeError, match="CenteredGrid"):
            enforcer.compute_residual("mass", (rho_cg, vel_cg), dt=0.1)
        with pytest.raises(TypeError, match="CenteredGrid"):
            enforcer.compute_residual("mass", (rho_cg, solenoidal_vel), dt=0.1)
        with pytest.raises(ValueError, match="Vector CenteredGrid"):
            enforcer.compute_residual("mass", vel_cg)

    def test_mass_collocation_points_are_permutation_invariant(self) -> None:
        """Collocation mass conservation requires explicit velocity/spatial indices and ignores non-velocity/time columns."""
        enforcer = ConservationLawEnforcer(["mass"], tolerance=1e-6)
        pts_1d = jnp.array([[0.1], [0.8], [0.3], [0.95]])
        preds_1d = jnp.sin(2.0 * jnp.pi * pts_1d)

        # Fail fast when neither a grid contract nor a complete collocation contract is supplied.
        with pytest.raises(ValueError, match="Mass conservation requires"):
            enforcer.compute_residual("mass", preds_1d, pts_1d)
        with pytest.raises(ValueError, match="Mass conservation requires"):
            enforcer.compute_residual("mass", preds_1d, pts_1d, model=jnp.sin)

        # With explicit spatial_indices and velocity_indices, divergence is permutation-invariant.
        def field_2d(xy: jax.Array) -> jax.Array:
            return jnp.stack([2.0 * xy[..., 0] + xy[..., 1], 3.0 * xy[..., 1]], axis=-1)

        pts_2d = jax.random.uniform(jax.random.key(7), (16, 2))
        perm_2d = jax.random.permutation(jax.random.key(8), 16)
        res_orig = enforcer.compute_residual(
            "mass",
            field_2d(pts_2d),
            pts_2d,
            model=field_2d,
            spatial_indices=(0, 1),
            velocity_indices=(0, 1),
        )
        res_perm = enforcer.compute_residual(
            "mass",
            field_2d(pts_2d[perm_2d]),
            pts_2d[perm_2d],
            model=field_2d,
            spatial_indices=(0, 1),
            velocity_indices=(0, 1),
        )
        assert jnp.allclose(res_orig, 25.0)
        assert jnp.allclose(res_perm, 25.0)

        # Unsteady Navier-Stokes (x, y, t) -> (u = x, v = -y, p = t) has du/dx + dv/dy == 0
        # despite dp/dt == 1, and steady (x, y) -> (u = x, v = -y, p = 2) also evaluates to 0.
        def unsteady_ns(xyt: jax.Array) -> jax.Array:
            return jnp.stack([xyt[..., 0], -xyt[..., 1], xyt[..., 2]], axis=-1)

        def steady_stokes(xy: jax.Array) -> jax.Array:
            return jnp.stack([xy[..., 0], -xy[..., 1], jnp.full_like(xy[..., 0], 2.0)], axis=-1)

        pts_xyt = jnp.array([[0.2, 0.3, 0.5], [0.7, -0.4, 1.0]])
        assert (
            float(
                enforcer.compute_residual(
                    "mass",
                    unsteady_ns(pts_xyt),
                    pts_xyt,
                    model=unsteady_ns,
                    spatial_indices=(0, 1),
                    velocity_indices=(0, 1),
                )
            )
            == 0.0
        )
        assert (
            float(
                enforcer.compute_residual(
                    "mass",
                    steady_stokes(pts_2d),
                    pts_2d,
                    model=steady_stokes,
                    spatial_indices=(0, 1),
                    velocity_indices=(0, 1),
                )
            )
            == 0.0
        )

        # PhysicsInformedLoss does not forward the PDE model into single-state conservation
        # laws: scattered collocation predictions fail fast when "mass" lacks a grid contract,
        # while CenteredGrid predictions evaluate structured-grid divergence.
        pi_loss = PhysicsInformedLoss(
            PhysicsLossConfig(
                data_loss_weight=1.0,
                physics_loss_weight=0.0,
                conservation_weights={"mass": 1.0},
            ),
            equation_type="poisson",
            domain_type="2d",
        )
        with pytest.raises(ValueError, match="Mass conservation requires"):
            pi_loss.compute_loss(
                unsteady_ns(pts_xyt), unsteady_ns(pts_xyt), pts_xyt, model=unsteady_ns
            )
        with pytest.raises(ValueError, match="Mass conservation requires"):
            pi_loss.compute_loss(preds_1d, preds_1d, pts_1d, model=jnp.sin)

        box_2d = Box(lower=(0.0, 0.0), upper=(1.0, 1.0))
        solenoidal_grid = CenteredGrid(
            jnp.broadcast_to(jnp.array([0.4, -0.25]), (8, 8, 2)),
            box_2d,
            Extrapolation.NEUMANN,
        )
        _, comps_grid = pi_loss.compute_loss(solenoidal_grid, solenoidal_grid, pts_2d)
        assert float(comps_grid["mass"]) == 0.0

    def test_momentum_value_unchanged(self) -> None:
        """Momentum residual stays mean(v**2)."""
        enforcer = ConservationLawEnforcer(["momentum"], tolerance=1e-6)
        velocity = jnp.array([1.0, 2.0, 3.0])

        residual = enforcer.compute_residual("momentum", velocity, None)

        assert jnp.allclose(residual, jnp.mean(velocity**2))

    def test_energy_value_unchanged(self) -> None:
        """Energy residual stays the Hamiltonian-variance formulation."""
        enforcer = ConservationLawEnforcer(["energy"], tolerance=1e-6)
        q = jnp.array([1.0, 0.0])
        p = jnp.array([0.0, 1.0])

        residual = enforcer.compute_residual("energy", (q, p))

        kinetic = jnp.mean(p**2) / 2
        potential = jnp.mean(q**2) / 2
        expected = jnp.var(kinetic + potential)
        assert jnp.allclose(residual, expected)

    def test_particle_number_value_unchanged(self) -> None:
        """Particle-number residual stays var(trace(density_matrix))."""
        enforcer = ConservationLawEnforcer(["particle_number"], tolerance=1e-6)
        density_matrix = jax.random.normal(jax.random.PRNGKey(0), (8, 4, 4))

        residual = enforcer.compute_residual("particle_number", density_matrix)

        expected = jnp.var(jnp.trace(density_matrix, axis1=-2, axis2=-1))
        assert jnp.allclose(residual, expected)

    def test_charge_value_unchanged(self) -> None:
        """Charge residual stays var(abs(trace(density_matrix)))."""
        enforcer = ConservationLawEnforcer(["charge"], tolerance=1e-6)
        density_matrix = jax.random.normal(jax.random.PRNGKey(1), (8, 4, 4))

        residual = enforcer.compute_residual("charge", density_matrix)

        expected = jnp.var(jnp.abs(jnp.trace(density_matrix, axis1=-2, axis2=-1)))
        assert jnp.allclose(residual, expected)

    def test_unknown_law_returns_zero(self) -> None:
        """Unknown laws still return zero."""
        enforcer = ConservationLawEnforcer(["unknown"], tolerance=1e-6)

        residual = enforcer.compute_residual("unknown", jnp.array([1.0, 2.0]))

        assert jnp.allclose(residual, 0.0)
