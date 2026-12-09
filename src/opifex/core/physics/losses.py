"""Physics loss composition and PDE residual computation.

This module provides the core functionality for composing physics-informed
losses, including PDE residuals, boundary conditions, and conservation laws.

Single source of truth for ALL physics loss functionality, extracted from
opifex/training/physics_losses.py as part of full refactoring.

Key Features:
    - Hierarchical loss composition with adaptive weighting
    - Conservation law enforcement for physical constraints
    - Residual computation for various physics equations
    - Quantum mechanical extensions for DFT applications
    - Full JAX compatibility (JIT, vmap, grad)

Classes:
    PhysicsLossConfig: Configuration for physics-informed losses
    PhysicsLossComposer: Hierarchical loss composition system
    AdaptiveWeightScheduler: Dynamic weight scheduling algorithms
    ConservationLawEnforcer: Conservation law constraint enforcement
    ResidualComputer: Physics equation residual computation
    PhysicsInformedLoss: Integrated physics-informed loss system
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from opifex.core.physics.autodiff_engine import AutoDiffEngine
from opifex.core.physics.conservation import symmetry_violation
from opifex.core.physics.continuity import (
    BoundaryMode,
    continuity_residual_loss as _continuity_residual_loss,
    extrapolation_to_boundary,
    spatial_divergence as _spatial_divergence,
)
from opifex.core.physics.pde_registry import PDEResidualRegistry


@runtime_checkable
class PhysicsResidualReporter(Protocol):
    """Structural interface for physics losses that report residuals.

    A physics loss is residual-reporting when it exposes
    ``compute_residuals(predictions, targets, inputs)`` returning a mapping
    of named residual scalars (e.g. ``{"data_loss": ..., "physics_residual":
    ...}``). Trainers use this Protocol to optionally collect residual
    diagnostics without guessing the interface via ``hasattr``.
    """

    def compute_residuals(
        self,
        predictions: jax.Array,
        targets: jax.Array,
        inputs: jax.Array,
    ) -> dict[str, jax.Array]:
        """Return named physics residual scalars for the given batch."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class PhysicsLossConfig:
    """Configuration for physics-informed loss functions.

    This configuration class defines all parameters for physics-informed
    loss computation including weights, adaptive scheduling, and quantum
    mechanical extensions.

    Attributes:
        data_loss_weight: Weight for data fidelity loss term
        physics_loss_weight: Weight for physics residual loss term
        boundary_loss_weight: Weight for boundary condition loss term
        conservation_weights: Dictionary of conservation law weights
        adaptive_weighting: Enable adaptive weight scheduling
        weight_schedule: Type of weight schedule ('linear', 'exponential', 'step')
        quantum_constraints: Enable quantum mechanical constraints
        density_positivity_weight: Weight for density positivity constraint
        wavefunction_normalization_weight: Weight for wavefunction normalization
        step_milestones: Milestones for step scheduling (optional)
    """

    data_loss_weight: float = 1.0
    physics_loss_weight: float = 0.1
    boundary_loss_weight: float = 1.0
    conservation_weights: dict[str, float] = field(default_factory=dict)
    adaptive_weighting: bool = False
    weight_schedule: str = "exponential"
    quantum_constraints: bool = False
    density_positivity_weight: float = 0.0
    wavefunction_normalization_weight: float = 0.0
    step_milestones: list[int] | None = None

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        valid_schedules = ["linear", "exponential", "step"]
        if self.weight_schedule not in valid_schedules:
            raise ValueError(
                f"Invalid weight schedule '{self.weight_schedule}'. "
                f"Must be one of: {valid_schedules}"
            )

        if self.weight_schedule == "step" and self.step_milestones is None:
            object.__setattr__(self, "step_milestones", [])


class PhysicsLossComposer:
    """Hierarchical physics loss composition system.

    This class implements a hierarchical approach to composing different
    physics-informed loss terms including data fidelity, physics residuals,
    boundary conditions, and conservation laws.

    Attributes:
        config: Physics loss configuration
    """

    def __init__(self, config: PhysicsLossConfig) -> None:
        """Initialize the physics loss composer.

        Args:
            config: Physics loss configuration
        """
        self.config = config

    def compose_loss(
        self,
        data_loss: jax.Array,
        physics_residual: jax.Array,
        boundary_residual: jax.Array,
        conservation_residuals: dict[str, jax.Array] | None = None,
        quantum_residuals: dict[str, jax.Array] | None = None,
    ) -> jax.Array:
        """Compose all loss terms into a single scalar loss.

        Args:
            data_loss: Data fidelity loss term
            physics_residual: Physics equation residual
            boundary_residual: Boundary condition residual
            conservation_residuals: Conservation law residuals
            quantum_residuals: Quantum mechanical constraint residuals

        Returns:
            Composed total loss as scalar
        """
        # Base loss components
        total_loss = (
            self.config.data_loss_weight * data_loss
            + self.config.physics_loss_weight * physics_residual
            + self.config.boundary_loss_weight * boundary_residual
        )

        # Add conservation law terms
        if conservation_residuals is not None:
            for law, residual in conservation_residuals.items():
                weight = self.config.conservation_weights.get(law, 1.0)
                total_loss += weight * residual

        # Add quantum constraint terms
        if quantum_residuals is not None and self.config.quantum_constraints:
            for constraint, residual in quantum_residuals.items():
                if constraint == "density_positivity":
                    total_loss += self.config.density_positivity_weight * residual
                elif constraint == "wavefunction_normalization":
                    total_loss += self.config.wavefunction_normalization_weight * residual

        return total_loss

    def compute_residuals(
        self,
        predictions: jax.Array,
        targets: jax.Array,
        inputs: jax.Array,  # noqa: ARG002 - residual interface takes network inputs
    ) -> dict[str, jax.Array]:
        """Compute basic residuals for loss composition.

        Args:
            predictions: Model predictions
            targets: Target values
            inputs: Input data

        Returns:
            Dictionary of computed residuals
        """
        # Data loss (MSE)
        data_loss = jnp.mean((predictions - targets) ** 2)

        # Physics residual (placeholder - to be computed by ResidualComputer)
        physics_residual = jnp.array(0.0)

        # Boundary residual (placeholder)
        boundary_residual = jnp.array(0.0)

        return {
            "data_loss": data_loss,
            "physics_residual": physics_residual,
            "boundary_residual": boundary_residual,
        }


class AdaptiveWeightScheduler:
    """Dynamic weight scheduling for physics-informed losses.

    This class implements various scheduling algorithms for dynamically
    adjusting physics loss weights during training to improve convergence
    and balance between data fidelity and physics constraints.

    Attributes:
        schedule_type: Type of scheduling algorithm
        initial_physics_weight: Initial physics weight
        final_physics_weight: Final physics weight
        transition_epochs: Number of epochs for transition
        step_milestones: Milestones for step scheduling
    """

    def __init__(
        self,
        schedule_type: str = "exponential",
        initial_physics_weight: float = 0.01,
        final_physics_weight: float = 1.0,
        transition_epochs: int = 1000,
        step_milestones: list[int] | None = None,
    ) -> None:
        """Initialize the adaptive weight scheduler.

        Args:
            schedule_type: Scheduling algorithm type
            initial_physics_weight: Initial weight value
            final_physics_weight: Final weight value
            transition_epochs: Epochs for complete transition
            step_milestones: Milestones for step scheduling
        """
        self.schedule_type = schedule_type
        self.initial_physics_weight = initial_physics_weight
        self.final_physics_weight = final_physics_weight
        self.transition_epochs = transition_epochs
        self.step_milestones = step_milestones or []

    def get_weight(self, epoch: int) -> jax.Array:
        """Get physics weight for given epoch.

        Args:
            epoch: Current training epoch

        Returns:
            Physics weight for current epoch
        """
        epoch_arr = jnp.array(epoch)
        transition_epochs = jnp.array(self.transition_epochs)

        # Clamp epoch to transition range
        t = jnp.clip(epoch_arr / transition_epochs, 0.0, 1.0)

        if self.schedule_type == "linear":
            weight = (
                self.initial_physics_weight
                + (self.final_physics_weight - self.initial_physics_weight) * t
            )
        elif self.schedule_type == "exponential":
            # Exponential schedule: w(t) = w_0 * (w_f/w_0)^t
            ratio = self.final_physics_weight / self.initial_physics_weight
            weight = self.initial_physics_weight * (ratio**t)
        elif self.schedule_type == "step":
            weight = self._compute_step_schedule(epoch_arr)
        else:
            # Default to constant weight
            weight = jnp.array(self.initial_physics_weight)

        return weight

    def _compute_step_schedule(self, epoch: jax.Array) -> jax.Array:
        """Compute step-wise weight schedule.

        Args:
            epoch: Current epoch

        Returns:
            Current weight based on step schedule
        """
        if not self.step_milestones:
            return jnp.array(self.initial_physics_weight)

        weight = jnp.array(self.initial_physics_weight)
        total_steps = len(self.step_milestones)
        weight_increment = (self.final_physics_weight - self.initial_physics_weight) / total_steps

        for milestone in self.step_milestones:
            weight = jnp.where(epoch >= milestone, weight + weight_increment, weight)

        return weight


@runtime_checkable
class CartesianGridField(Protocol):
    """Structural protocol for uniform-Cartesian cell-centered grid fields.

    Satisfied by :class:`opifex.fields.CenteredGrid` without introducing an
    upward import from ``opifex.core`` to ``opifex.fields``.
    """

    @property
    def values(self) -> jax.Array:
        """Grid cell-center tensor."""
        ...

    @property
    def box(self) -> Any:
        """Physical domain bounding box."""
        ...

    @property
    def spatial_dim(self) -> int:
        """Number of spatial dimensions."""
        ...

    @property
    def extrapolation(self) -> Any:
        """Boundary extrapolation mode."""
        ...


def _validate_index_pair(
    spatial_indices: Sequence[int],
    velocity_indices: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate paired spatial-input and velocity-output column index tuples."""
    s_tuple = tuple(spatial_indices)
    v_tuple = tuple(velocity_indices)
    if not s_tuple or len(s_tuple) != len(v_tuple):
        raise ValueError(
            "spatial_indices and velocity_indices must be non-empty sequences of equal length; "
            f"got {s_tuple!r} and {v_tuple!r}."
        )
    for label, seq in (("spatial_indices", s_tuple), ("velocity_indices", v_tuple)):
        if any(isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 for idx in seq):
            raise ValueError(f"{label} must contain non-negative integers; got {seq!r}.")
        if len(set(seq)) != len(seq):
            raise ValueError(f"{label} must not contain duplicate indices; got {seq!r}.")
    return s_tuple, v_tuple


def _extract_grid_contract(
    grid: CartesianGridField,
) -> tuple[tuple[jax.Array, ...], BoundaryMode]:
    """Derive per-axis spacings from leading spatial axes and map boundary mode."""
    boundary = extrapolation_to_boundary(grid.extrapolation)
    d = grid.spatial_dim
    if grid.values.ndim != d + 1 or grid.values.shape[-1] != d:
        raise ValueError(
            f"Vector CenteredGrid values shape {grid.values.shape} must match (*resolution, {d}) "
            f"with {d} leading spatial axes."
        )
    spatial_res = grid.values.shape[:d]
    dtype = jnp.result_type(grid.values, 0.0)
    box_size = jnp.asarray(grid.box.size, dtype=dtype)
    dx_vec = box_size / jnp.asarray(spatial_res, dtype=dtype)
    spacings = tuple(dx_vec[idx] for idx in range(d))
    return spacings, boundary


def _collocation_mass_divergence_mse(
    model: Callable[[jax.Array], jax.Array],
    coordinates: jax.Array,
    *,
    spatial_indices: tuple[int, ...],
    velocity_indices: tuple[int, ...],
    dtype: jnp.dtype,
) -> jax.Array:
    """Point-wise analytical divergence MSE ``mean((Σ_k ∂u_{vel[k]} / ∂x_{spatial[k]})²)``."""
    coords = jnp.asarray(coordinates)
    coords = coords if jnp.issubdtype(coords.dtype, jnp.floating) else coords.astype(dtype)
    if coords.ndim == 0:
        raise ValueError("Collocation coordinates must be at least 1D.")
    pts = coords[:, None] if coords.ndim == 1 else coords.reshape(-1, coords.shape[-1])
    div_vals = AutoDiffEngine.compute_divergence(
        model,
        pts,
        output_indices=velocity_indices,
        input_indices=spatial_indices,
    )
    return jnp.mean(div_vals * div_vals)


def _tuple_continuity_residual_mse(
    rho_item: Any,
    vel_item: Any,
    *,
    dt: float | ArrayLike | None,
    cell_sizes: float | ArrayLike | Sequence[float | ArrayLike] | None,
    boundary: BoundaryMode,
) -> jax.Array:
    """Evaluate time-dependent ``(density, velocity)`` continuity MSE on raw grid arrays."""
    if isinstance(rho_item, CartesianGridField) or isinstance(vel_item, CartesianGridField):
        raise TypeError(
            "CenteredGrid stores spatial axes first without a time axis; pass raw "
            "(density, velocity) arrays of shape (..., T, *spatial) and (..., T, *spatial, D) "
            "with explicit cell_sizes=tuple(grid.dx) and dt."
        )
    if dt is None:
        raise ValueError(
            "Time-dependent (density, velocity) mass conservation requires explicit dt."
        )
    if cell_sizes is None:
        raise ValueError(
            "Time-dependent (density, velocity) mass conservation requires explicit cell_sizes."
        )
    return _continuity_residual_loss(
        rho_item,
        vel_item,
        dt=dt,
        cell_sizes=cell_sizes,
        boundary=boundary,
    )


def _grid_mass_residual_mse(
    state: Any,
    *,
    dt: float | ArrayLike | None,
    cell_sizes: float | ArrayLike | Sequence[float | ArrayLike] | None,
    boundary: BoundaryMode,
) -> jax.Array:
    """Evaluate uniform-Cartesian continuity or divergence MSE under an explicit grid contract."""
    if isinstance(state, CartesianGridField):
        spacings, grid_boundary = _extract_grid_contract(state)
        div_v = _spatial_divergence(state.values, cell_sizes=spacings, boundary=grid_boundary)
        return jnp.mean(div_v * div_v)

    if isinstance(state, tuple):
        if len(state) == 0:
            raise ValueError("Mass conservation requires a non-empty state.")
        if len(state) >= 2:
            return _tuple_continuity_residual_mse(
                state[0],
                state[1],
                dt=dt,
                cell_sizes=cell_sizes,
                boundary=boundary,
            )
        state = state[0]

    if cell_sizes is None:
        raise ValueError("Uniform-grid mass conservation requires explicit cell_sizes.")
    div_v = _spatial_divergence(state, cell_sizes=cell_sizes, boundary=boundary)
    return jnp.mean(div_v * div_v)


class ConservationLawEnforcer:
    """Conservation law enforcement for physics constraints.

    Enforces single-state conservation residuals: discrete continuity / velocity
    divergence for ``"mass"`` (via :mod:`opifex.core.physics.continuity`),
    momentum/energy variation, quantum particle-number/charge trace variation,
    and reflection symmetry (via
    :func:`opifex.core.physics.conservation.symmetry_violation`).

    Attributes:
        conservation_laws: List of conservation laws to enforce
        tolerance: Numerical tolerance for conservation violations
    """

    def __init__(
        self,
        conservation_laws: list[str],
        tolerance: float = 1e-6,
        *,
        spatial_indices: Sequence[int] | None = None,
        velocity_indices: Sequence[int] | None = None,
    ) -> None:
        """Initialize conservation law enforcer.

        Args:
            conservation_laws: List of laws to enforce
            tolerance: Numerical tolerance for violations
            spatial_indices: Optional spatial input-column indices for collocation
                ``"mass"`` autodiff divergence
            velocity_indices: Optional velocity output-column indices paired with
                ``spatial_indices`` for collocation ``"mass"`` autodiff divergence

        Raises:
            ValueError: If only one of ``spatial_indices`` / ``velocity_indices`` is
                provided or if the index tuples are empty, negative, or mismatched.
        """
        if (spatial_indices is None) != (velocity_indices is None):
            raise ValueError(
                "spatial_indices and velocity_indices must either both be provided "
                "or both be omitted."
            )
        self.spatial_indices: tuple[int, ...] | None = None
        self.velocity_indices: tuple[int, ...] | None = None
        if spatial_indices is not None and velocity_indices is not None:
            self.spatial_indices, self.velocity_indices = _validate_index_pair(
                spatial_indices, velocity_indices
            )
        self.conservation_laws = conservation_laws
        self.tolerance = tolerance

    def _extract_state_component(
        self, state: jax.Array | tuple[jax.Array, ...], default_shape=None
    ) -> jax.Array:
        """Extract first component from state tuple or return state directly."""
        if isinstance(state, tuple) and len(state) > 0:
            return state[0]
        if isinstance(state, tuple):
            # Empty tuple - return appropriate default
            if default_shape == "matrix":
                return jnp.zeros((1, 1))
            return jnp.array(0.0)
        return state

    def compute_residual(
        self,
        law: str,
        state: Any,
        coordinates: jax.Array | None = None,
        *,
        model: Callable[[jax.Array], jax.Array] | None = None,
        spatial_indices: Sequence[int] | None = None,
        velocity_indices: Sequence[int] | None = None,
        dt: float | ArrayLike | None = None,
        cell_sizes: float | ArrayLike | Sequence[float | ArrayLike] | None = None,
        boundary: BoundaryMode = "interior",
    ) -> jax.Array:
        """Compute conservation law residual.

        Args:
            law: Conservation law name
            state: System state (grid field, array, or ``(density, velocity)`` tuple)
            coordinates: Collocation coordinates (used with ``model``)
            model: Optional callable field ``R^{D_in} -> R^{D_out}`` for exact autodiff
                divergence at unstructured collocation ``coordinates``
            spatial_indices: Spatial input-column indices paired with ``velocity_indices``
                for collocation ``"mass"`` enforcement (overrides instance defaults)
            velocity_indices: Velocity output-column indices paired with
                ``spatial_indices`` for collocation ``"mass"`` enforcement
            dt: Explicit positive time step for ``(density, velocity)`` grid tuples
            cell_sizes: Explicit scalar or per-axis grid spacing enabling the uniform
                Cartesian finite-difference stencil on raw array ``state`` inputs
            boundary: Boundary stencil mode for uniform-Cartesian array inputs when
                ``cell_sizes`` is provided

        Returns:
            Conservation law violation residual
        """
        # Dispatch table for conservation law handlers
        handlers = {
            "mass": lambda: self._compute_mass_conservation(
                state,
                coordinates,
                model=model,
                spatial_indices=spatial_indices,
                velocity_indices=velocity_indices,
                dt=dt,
                cell_sizes=cell_sizes,
                boundary=boundary,
            ),
            "momentum": lambda: self._compute_momentum_conservation(state, coordinates),
            "energy": lambda: self._compute_energy_conservation(state, coordinates),
            "particle_number": lambda: self._compute_particle_number_conservation(
                self._extract_state_component(state, default_shape="matrix")
            ),
            "charge": lambda: self._compute_charge_conservation(
                self._extract_state_component(state, default_shape="matrix")
            ),
            "symmetry": lambda: symmetry_violation(
                self._extract_state_component(state), tolerance=self.tolerance
            ),
        }

        # Execute handler or return zero for unknown laws
        handler = handlers.get(law, lambda: jnp.array(0.0))
        return handler()

    def _compute_mass_conservation(
        self,
        state: Any,
        coordinates: jax.Array | None,
        *,
        model: Callable[[jax.Array], jax.Array] | None = None,
        spatial_indices: Sequence[int] | None = None,
        velocity_indices: Sequence[int] | None = None,
        dt: float | ArrayLike | None = None,
        cell_sizes: float | ArrayLike | Sequence[float | ArrayLike] | None = None,
        boundary: BoundaryMode = "interior",
    ) -> jax.Array:
        """Compute mass-conservation residual under an explicit grid or collocation contract.

        Structured uniform-Cartesian grids evaluate :mod:`opifex.core.physics.continuity`
        under an explicit grid contract (:class:`CartesianGridField` such as
        ``CenteredGrid``, or explicit ``cell_sizes`` — plus explicit ``dt`` for a
        ``(density, velocity)`` tuple). Unstructured collocation points evaluate exact
        permutation-invariant directional JVPs ``Σ_k ∂u_{vel[k]} / ∂x_{spatial[k]}`` when
        ``model``, ``coordinates``, ``spatial_indices``, and ``velocity_indices`` are
        supplied, and fail fast with ``ValueError`` when neither contract is given.

        Args:
            state: Grid field, velocity array, or ``(density, velocity)`` tuple.
            coordinates: Collocation coordinates ``(N, D_in)`` paired with ``model``.
            model: Differentiable field ``R^{D_in} -> R^{D_out}`` for collocation autodiff.
            spatial_indices: Spatial input-column indices paired with ``velocity_indices``.
            velocity_indices: Velocity output-column indices paired with ``spatial_indices``.
            dt: Positive time step required for ``(density, velocity)`` grid tuples.
            cell_sizes: Explicit grid spacing activating the Cartesian stencil on arrays.
            boundary: Cartesian stencil boundary mode when ``cell_sizes`` is provided.

        Returns:
            Tolerance-gated scalar mean-squared continuity or divergence residual.

        Raises:
            ValueError: If neither a structured grid contract nor a complete collocation
                contract (``model``, ``coordinates``, ``spatial_indices``,
                ``velocity_indices``) is supplied.
        """
        has_grid_contract = (
            isinstance(state, CartesianGridField)
            or (isinstance(state, tuple) and len(state) >= 2)
            or cell_sizes is not None
        )
        if has_grid_contract:
            mse = _grid_mass_residual_mse(
                state,
                dt=dt,
                cell_sizes=cell_sizes,
                boundary=boundary,
            )
            return jnp.where(mse > self.tolerance, mse, jnp.zeros((), dtype=mse.dtype))

        eff_spatial = self.spatial_indices if spatial_indices is None else spatial_indices
        eff_velocity = self.velocity_indices if velocity_indices is None else velocity_indices
        if (eff_spatial is None) != (eff_velocity is None):
            raise ValueError(
                "spatial_indices and velocity_indices must either both be provided "
                "or both be omitted."
            )
        if model is None or coordinates is None or eff_spatial is None or eff_velocity is None:
            raise ValueError(
                "Mass conservation requires either an explicit structured-grid contract "
                "(CenteredGrid or cell_sizes, plus dt for (density, velocity) tuples) or an "
                "explicit collocation contract (model, coordinates, spatial_indices, and "
                "velocity_indices)."
            )
        s_tuple, v_tuple = _validate_index_pair(eff_spatial, eff_velocity)
        raw = jnp.asarray(state[0] if isinstance(state, tuple) and len(state) > 0 else state)
        dtype = jnp.result_type(raw, 0.0)
        mse = _collocation_mass_divergence_mse(
            model,
            coordinates,
            spatial_indices=s_tuple,
            velocity_indices=v_tuple,
            dtype=dtype,
        )
        return jnp.where(mse > self.tolerance, mse, jnp.zeros((), dtype=mse.dtype))

    def _compute_momentum_conservation(
        self,
        state: jax.Array | tuple[jax.Array, ...],
        coordinates: jax.Array | None,  # noqa: ARG002 - conservation-term interface takes coordinates
    ) -> jax.Array:
        """Compute momentum conservation residual.

        Args:
            state: System state
            coordinates: Spatial coordinates

        Returns:
            Momentum conservation residual
        """
        # Simplified momentum conservation check
        if isinstance(state, tuple):
            velocity = state[0] if len(state) > 0 else jnp.array(0.0)
        else:
            velocity = state

        # Compute momentum residual (simplified)
        return jnp.mean(velocity**2)

    def _compute_energy_conservation(
        self,
        state: jax.Array | tuple[jax.Array, ...],
        coordinates: jax.Array | None,  # noqa: ARG002 - conservation-term interface takes coordinates
    ) -> jax.Array:
        """Compute energy conservation residual.

        Args:
            state: System state (position, momentum)
            coordinates: Time coordinates

        Returns:
            Energy conservation residual
        """
        if isinstance(state, tuple) and len(state) >= 2:
            q, p = state[0], state[1]
            # Simple Hamiltonian: H = p²/2 + q²/2
            kinetic = jnp.mean(p**2) / 2
            potential = jnp.mean(q**2) / 2
            total_energy = kinetic + potential

            # Energy should be conserved - compute variation
            return jnp.var(total_energy)
        return jnp.array(0.0)

    def _compute_particle_number_conservation(self, density_matrix: jax.Array) -> jax.Array:
        """Compute particle number conservation for quantum systems.

        Args:
            density_matrix: Electronic density matrix

        Returns:
            Particle number conservation residual
        """
        # Particle number = Tr(density_matrix)
        # Should be conserved during quantum evolution
        if density_matrix.ndim >= 2:
            particle_number = jnp.trace(density_matrix, axis1=-2, axis2=-1)
            # Compute variation in particle number
            return jnp.var(particle_number)
        return jnp.array(0.0)

    def _compute_charge_conservation(self, density_matrix: jax.Array) -> jax.Array:
        """Compute charge conservation for quantum systems.

        Args:
            density_matrix: Electronic density matrix

        Returns:
            Charge conservation residual
        """
        # Simplified charge conservation check
        # In practice, this would involve proper charge density computation
        if density_matrix.ndim >= 2:
            charge_density = jnp.abs(jnp.trace(density_matrix, axis1=-2, axis2=-1))
            return jnp.var(charge_density)
        return jnp.array(0.0)


class ResidualComputer:
    """Physics equation residual computation system using PDEResidualRegistry.

    This class now serves as a wrapper around PDEResidualRegistry, providing
    backward-compatible API while using proper autodiff-based implementations.

    REFACTORED: Previously had mock implementations. Now uses:
    - PDEResidualRegistry for extensible PDE registration
    - AutoDiffEngine for proper derivative computation
    - Zero code duplication (DRY principle)

    Attributes:
        equation_type: Type of physics equation
        domain_type: Type of computational domain
        equation_params: Additional equation parameters
    """

    def __init__(
        self,
        equation_type: str,
        domain_type: str,
        **equation_params,
    ) -> None:
        """Initialize residual computer.

        Args:
            equation_type: Physics equation type (must be registered in
                PDEResidualRegistry)
            domain_type: Computational domain type (maintained for backward
                compatibility)
            **equation_params: Additional equation parameters passed to PDE
                residual function
        """
        self.equation_type = equation_type
        self.domain_type = domain_type
        self.equation_params = equation_params

    def compute_residual(
        self,
        model: Callable[[jax.Array], jax.Array],
        inputs: jax.Array,
        source: jax.Array | None = None,
        **kwargs,
    ) -> jax.Array:
        """Compute physics equation residual using PDEResidualRegistry.

        REFACTORED API: Now expects a model function instead of predictions.
        This enables proper autodiff-based derivative computation.

        Args:
            model: Callable model function that maps inputs to predictions
                   (e.g., lambda x: x[..., 0]**2 + x[..., 1]**2)
            inputs: Input coordinates where to evaluate the residual
            source: Source term (if applicable, for Poisson equation)
            **kwargs: Additional parameters passed to PDE residual function

        Returns:
            Physics equation residual computed using proper autodiff (per-point)

        Raises:
            KeyError: If equation_type is not registered in PDEResidualRegistry

        Examples:
            >>> # Define solution function
            >>> def u(x):
            ...     return x[..., 0]**2 + x[..., 1]**2
            >>> computer = ResidualComputer("poisson", "2d")
            >>> x = jnp.array([[1.0, 1.0]])
            >>> residual = computer.compute_residual(u, x, source=jnp.array([4.0]))
        """
        # Get PDE residual function from registry
        pde_residual_fn = PDEResidualRegistry.get(self.equation_type)

        # Merge kwargs with equation_params
        params = {**self.equation_params, **kwargs}

        # Special handling for source term (Poisson equation)
        if source is not None:
            params["source_term"] = source

        # Compute residual using registry function with real autodiff
        return pde_residual_fn(model, inputs, AutoDiffEngine, **params)


class PhysicsInformedLoss:
    """Integrated physics-informed loss system.

    This class provides a complete physics-informed loss system that
    integrates all components: loss composition, adaptive weighting,
    conservation law enforcement, and residual computation.

    Attributes:
        config: Physics loss configuration
        composer: Loss composition system
        weight_scheduler: Adaptive weight scheduler
        conservation_enforcer: Conservation law enforcer
        residual_computer: Physics residual computer
        current_epoch: Current training epoch
    """

    def __init__(
        self,
        config: PhysicsLossConfig,
        equation_type: str,
        domain_type: str,
        *,
        spatial_indices: Sequence[int] | None = None,
        velocity_indices: Sequence[int] | None = None,
        cell_sizes: float | ArrayLike | Sequence[float | ArrayLike] | None = None,
        dt: float | ArrayLike | None = None,
        boundary: BoundaryMode = "interior",
        **equation_params,
    ) -> None:
        """Initialize integrated physics-informed loss system.

        Args:
            config: Physics loss configuration
            equation_type: Physics equation type
            domain_type: Computational domain type
            spatial_indices: Optional spatial input-column indices forwarded to
                :class:`ConservationLawEnforcer` for collocation ``"mass"`` enforcement
            velocity_indices: Optional velocity output-column indices paired with
                ``spatial_indices`` for collocation ``"mass"`` enforcement
            cell_sizes: Optional scalar or per-axis grid spacing forwarded to
                :class:`ConservationLawEnforcer` for raw-array grid ``"mass"`` enforcement
            dt: Optional positive time step for ``(density, velocity)`` grid ``"mass"``
            boundary: Uniform-Cartesian boundary stencil mode when ``cell_sizes`` is used
            **equation_params: Additional equation parameters

        Raises:
            ValueError: If both ``cell_sizes`` (grid contract) and
                ``spatial_indices``/``velocity_indices`` (collocation contract) are supplied,
                or if only one of ``spatial_indices`` and ``velocity_indices`` is supplied.
        """
        if cell_sizes is not None and (spatial_indices is not None or velocity_indices is not None):
            raise ValueError(
                "PhysicsInformedLoss cannot combine structured grid cell_sizes with "
                "collocation spatial_indices/velocity_indices; configure one contract."
            )
        self.config = config
        self.current_epoch = 0
        self.cell_sizes = cell_sizes
        self.dt = dt
        self.boundary: BoundaryMode = boundary

        # Initialize components
        self.composer = PhysicsLossComposer(config)

        if config.adaptive_weighting:
            self.weight_scheduler: AdaptiveWeightScheduler | None = AdaptiveWeightScheduler(
                schedule_type=config.weight_schedule,
                initial_physics_weight=config.physics_loss_weight,
                final_physics_weight=1.0,
                transition_epochs=1000,
                step_milestones=config.step_milestones,
            )
        else:
            self.weight_scheduler: AdaptiveWeightScheduler | None = None

        if config.conservation_weights:
            self.conservation_enforcer: ConservationLawEnforcer | None = ConservationLawEnforcer(
                conservation_laws=list(config.conservation_weights.keys()),
                tolerance=1e-6,
                spatial_indices=spatial_indices,
                velocity_indices=velocity_indices,
            )
        else:
            if spatial_indices is not None or velocity_indices is not None:
                _validate_index_pair(spatial_indices or (), velocity_indices or ())
            self.conservation_enforcer: ConservationLawEnforcer | None = None

        self.residual_computer = ResidualComputer(
            equation_type=equation_type,
            domain_type=domain_type,
            **equation_params,
        )

    def compute_loss(
        self,
        predictions: jax.Array | CartesianGridField,
        targets: jax.Array | CartesianGridField,
        inputs: jax.Array,
        model: Callable[[jax.Array], jax.Array] | None = None,
        boundary_predictions: jax.Array | None = None,
        boundary_targets: jax.Array | None = None,
        boundary_inputs: jax.Array | None = None,
        density_matrix: jax.Array | None = None,
        n_electrons: int | None = None,
        epoch: int = 0,
        rngs: Any = None,  # noqa: ARG002 - loss-evaluation interface receives rngs (nnx pattern)
        **kwargs,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Compute complete physics-informed loss.

        REFACTORED: Now accepts optional model function for physics residuals.

        Args:
            predictions: Model predictions
            targets: Target values
            inputs: Input data
            model: Optional model function for computing physics residuals via autodiff
                   If None, physics residual will be set to zero
            boundary_predictions: Boundary predictions
            boundary_targets: Boundary targets
            boundary_inputs: Boundary input coordinates
            density_matrix: Quantum density matrix
            n_electrons: Number of electrons (quantum systems)
            epoch: Current training epoch
            rngs: RNGs for NNX patterns
            **kwargs: Additional parameters

        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        return self._execute_loss_computation(
            predictions=predictions,
            targets=targets,
            inputs=inputs,
            model=model,
            boundary_predictions=boundary_predictions,
            boundary_targets=boundary_targets,
            boundary_inputs=boundary_inputs,
            density_matrix=density_matrix,
            n_electrons=n_electrons,
            epoch=epoch,
            **kwargs,
        )

    def _execute_loss_computation(
        self,
        predictions: jax.Array | CartesianGridField,
        targets: jax.Array | CartesianGridField,
        inputs: jax.Array,
        model: Callable[[jax.Array], jax.Array] | None,
        boundary_predictions: jax.Array | None,
        boundary_targets: jax.Array | None,
        boundary_inputs: jax.Array | None,  # noqa: ARG002 - loss-evaluation interface receives boundary inputs
        density_matrix: jax.Array | None,
        n_electrons: int | None,
        epoch: int,
        **kwargs,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Execute the complete loss computation workflow."""
        self.current_epoch = epoch

        # Compute basic loss components
        basic_losses = self._compute_basic_losses(
            predictions,
            targets,
            inputs,
            model,
            boundary_predictions,
            boundary_targets,
            **kwargs,
        )

        # Compute conservation law residuals (forwarding model into "mass" only when an
        # explicit collocation index contract was configured on PhysicsInformedLoss).
        conservation_residuals = self._compute_conservation_residuals(
            predictions, inputs, density_matrix, model=model
        )

        # Compute quantum constraint residuals
        quantum_residuals = self._compute_quantum_residuals(density_matrix, n_electrons)

        # Get effective composer with updated weights
        composer = self._get_effective_composer(epoch)

        # Compose total loss
        total_loss = composer.compose_loss(
            data_loss=basic_losses["data_loss"],
            physics_residual=basic_losses["physics_residual"],
            boundary_residual=basic_losses["boundary_residual"],
            conservation_residuals=conservation_residuals,
            quantum_residuals=quantum_residuals,
        )

        # Prepare loss components dictionary
        loss_components = self._prepare_loss_components(
            basic_losses, conservation_residuals, quantum_residuals, total_loss
        )

        return total_loss, loss_components

    def _compute_basic_losses(
        self,
        predictions: jax.Array | CartesianGridField,
        targets: jax.Array | CartesianGridField,
        inputs: jax.Array,
        model: Callable[[jax.Array], jax.Array] | None,
        boundary_predictions: jax.Array | None,
        boundary_targets: jax.Array | None,
        **kwargs,
    ) -> dict[str, jax.Array]:
        """Compute basic loss components (data, physics, boundary)."""
        pred_values = (
            predictions.values if isinstance(predictions, CartesianGridField) else predictions
        )
        target_values = targets.values if isinstance(targets, CartesianGridField) else targets
        data_loss = jnp.mean((pred_values - target_values) ** 2)

        # Compute physics residual only if model function is provided
        if model is not None:
            residual_per_point = self.residual_computer.compute_residual(model, inputs, **kwargs)
            # Average over batch to get scalar physics_residual for loss composition
            physics_residual = jnp.mean(residual_per_point**2)
        else:
            # No model provided - skip physics residual computation
            physics_residual = jnp.array(0.0)

        if boundary_predictions is not None and boundary_targets is not None:
            boundary_residual = jnp.mean((boundary_predictions - boundary_targets) ** 2)
        else:
            boundary_residual = jnp.array(0.0)

        return {
            "data_loss": data_loss,
            "physics_residual": physics_residual,
            "boundary_residual": boundary_residual,
        }

    def _compute_conservation_residuals(
        self,
        predictions: jax.Array | CartesianGridField,
        inputs: jax.Array,
        density_matrix: jax.Array | None,
        *,
        model: Callable[[jax.Array], jax.Array] | None = None,
    ) -> dict[str, jax.Array] | None:
        """Compute conservation law residuals."""
        if self.conservation_enforcer is None:
            return None

        conservation_residuals = {}
        mass_model = model if self.conservation_enforcer.spatial_indices is not None else None
        for law in self.conservation_enforcer.conservation_laws:
            if law in ["particle_number", "charge"] and density_matrix is not None:
                residual = self.conservation_enforcer.compute_residual(law, density_matrix)
            elif law == "mass":
                residual = self.conservation_enforcer.compute_residual(
                    law,
                    predictions,
                    inputs,
                    model=mass_model,
                    dt=self.dt,
                    cell_sizes=self.cell_sizes,
                    boundary=self.boundary,
                )
            else:
                residual = self.conservation_enforcer.compute_residual(
                    law,
                    predictions,
                    inputs,
                )
            conservation_residuals[law] = residual

        return conservation_residuals

    def _compute_quantum_residuals(
        self,
        density_matrix: jax.Array | None,
        n_electrons: int | None,
    ) -> dict[str, jax.Array] | None:
        """Compute quantum constraint residuals."""
        if not self.config.quantum_constraints or density_matrix is None:
            return None

        quantum_residuals = {}

        # Density positivity constraint
        if self.config.density_positivity_weight > 0:
            density_positivity_violation = jnp.mean(jnp.maximum(0.0, -jnp.real(density_matrix)))
            quantum_residuals["density_positivity"] = density_positivity_violation

        # Wavefunction normalization constraint
        if self.config.wavefunction_normalization_weight > 0:
            trace_dm = jnp.trace(density_matrix, axis1=-2, axis2=-1)
            if n_electrons is not None:
                normalization_violation = jnp.mean((trace_dm - n_electrons) ** 2)
            else:
                normalization_violation = jnp.mean((trace_dm - 1.0) ** 2)
            quantum_residuals["wavefunction_normalization"] = normalization_violation

        return quantum_residuals

    def _get_effective_composer(self, epoch: int) -> PhysicsLossComposer:
        """Get effective composer with updated weights for current epoch."""
        if self.weight_scheduler is None:
            return self.composer

        current_physics_weight = self.weight_scheduler.get_weight(epoch)
        # Convert JAX array to float for config
        current_physics_weight_float = float(current_physics_weight)

        # Update config for this computation
        effective_config = PhysicsLossConfig(
            data_loss_weight=self.config.data_loss_weight,
            physics_loss_weight=current_physics_weight_float,
            boundary_loss_weight=self.config.boundary_loss_weight,
            conservation_weights=self.config.conservation_weights,
            quantum_constraints=self.config.quantum_constraints,
            density_positivity_weight=self.config.density_positivity_weight,
            wavefunction_normalization_weight=self.config.wavefunction_normalization_weight,
        )
        return PhysicsLossComposer(effective_config)

    def _prepare_loss_components(
        self,
        basic_losses: dict[str, jax.Array],
        conservation_residuals: dict[str, jax.Array] | None,
        quantum_residuals: dict[str, jax.Array] | None,
        total_loss: jax.Array,
    ) -> dict[str, jax.Array]:
        """Prepare full loss components dictionary."""
        loss_components = {
            "data_loss": basic_losses["data_loss"],
            "physics_loss": basic_losses["physics_residual"],
            "boundary_loss": basic_losses["boundary_residual"],
            "total_loss": total_loss,
        }

        if conservation_residuals is not None:
            loss_components.update(conservation_residuals)

        if quantum_residuals is not None:
            loss_components.update(quantum_residuals)
            # Add combined quantum constraints key for consistency with
            # test expectations
            quantum_total = jnp.array(0.0)
            for residual in quantum_residuals.values():
                quantum_total = quantum_total + residual
            loss_components["quantum_constraints"] = quantum_total

        return loss_components

    def update_weights(self, epoch: int) -> None:
        """Update adaptive weights for given epoch.

        Args:
            epoch: Current training epoch
        """
        self.current_epoch = epoch

    def get_current_physics_weight(self) -> jax.Array:
        """Get current physics loss weight.

        Returns:
            Current physics weight
        """
        if self.weight_scheduler is not None:
            return self.weight_scheduler.get_weight(self.current_epoch)
        return jnp.array(self.config.physics_loss_weight)


__all__ = [
    "AdaptiveWeightScheduler",
    "ConservationLawEnforcer",
    "PhysicsInformedLoss",
    "PhysicsLossComposer",
    "PhysicsLossConfig",
    "PhysicsResidualReporter",
    "ResidualComputer",
]
