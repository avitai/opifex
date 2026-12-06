"""UQ capability declarations for the solver surfaces.

Static, module-level constants, collected into
:data:`opifex.capabilities.UQ_CAPABILITIES`; importing this module changes no global state.

Two categories:

* **Model-family entries** — the standard deterministic neural model
  family (``PINNSolver`` / ``NeuralOperatorSolver``) declared as a single
  ``deterministic_baseline()`` with the three adapter strategies composed
  via :meth:`UQCapability.with_adapter`, plus ``additive_hybrid``, which
  combines a classical and a neural solver as a function over arrays.
* **Solver-side aggregation utilities** — capability declarations for
  ``opifex.uncertainty.scientific.solutions.aggregate_solver_solutions``
  and ``summarize_stacked_sample_solution``. Per Phase 6 Task 6.2 the
  four legacy wrapper classes (``BayesianWrapper``, ``ConformalWrapper``,
  ``EnsembleWrapper``, ``GenerativeWrapper``) were deleted in favour of
  these two utility functions; capability metadata therefore points at
  the surviving entry points, not the deleted classes.
"""

from __future__ import annotations

from opifex.core.capabilities import DefaultStrategy, UQCapability


def _adapter_baseline_with_notes(notes: str) -> UQCapability:
    """Return a deterministic baseline + 3 adapter strategies with ``notes``."""
    return (
        UQCapability(
            default_strategy=DefaultStrategy.DETERMINISTIC,
            native_nnx_module=True,
            notes=notes,
        )
        .with_adapter("ensemble")
        .with_adapter("conformal")
        .with_adapter("calibration")
    )


def _jax_kernel_solver_with_notes(notes: str) -> UQCapability:
    """Return a pure-JAX classical solver capability + 3 adapter strategies."""
    return (
        UQCapability(
            default_strategy=DefaultStrategy.DETERMINISTIC,
            native_jax_kernel=True,
            source_package="opifex",
            notes=notes,
        )
        .with_adapter("ensemble")
        .with_adapter("conformal")
        .with_adapter("calibration")
    )


# Standard deterministic neural model family — covers the three
# entry-point solvers in ``opifex.solvers``. All three are deterministic
# trainers; UQ is layered on through the canonical adapter strategies.
_SOLVER_MODEL_CAPABILITIES: dict[str, UQCapability] = {
    "model:deterministic_baseline": _adapter_baseline_with_notes(
        "Standard deterministic neural model family. The solver entry "
        "points (PINNSolver / NeuralOperatorSolver) "
        "train a point-prediction NNX module; uncertainty is supplied "
        "by the ensemble / conformal / calibration adapter strategies."
    ),
    "solver:PINNSolver": _adapter_baseline_with_notes(
        "PINNSolver trains a deterministic PINN against a physics residual; UQ is adapter-mediated."
    ),
    "solver:additive_hybrid": UQCapability(
        default_strategy=DefaultStrategy.DETERMINISTIC,
        native_jax_kernel=True,
        notes=(
            "additive_hybrid adds a neural solver's fields to a classical "
            "solver's as a function over arrays, owning no parameters; UQ is "
            "adapter-mediated on the neural component."
        ),
    )
    .with_adapter("ensemble")
    .with_adapter("conformal")
    .with_adapter("calibration"),
    "solver:NeuralOperatorSolver": _adapter_baseline_with_notes(
        "NeuralOperatorSolver wraps a deterministic neural operator; "
        "UQ is adapter-mediated (or supplied by UQNO when used as the "
        "underlying operator)."
    ),
    "solver:LevenbergMarquardt": _jax_kernel_solver_with_notes(
        "Pure-JAX Madsen-Nielsen / More damped Gauss-Newton nonlinear least-squares "
        "solver (QR, Cholesky, or matrix-free LSMR) with jax.lax.custom_root implicit "
        "differentiation; UQ over ensemble solves aggregates via SolutionDistribution."
    ),
    "solver:ProximalGradient": _jax_kernel_solver_with_notes(
        "Pure-JAX adaptive-restart FISTA / proximal-gradient solver for composite "
        "optimization and regularized fractional-logit GLMs with jax.lax.custom_root "
        "implicit differentiation; UQ over ensemble solves aggregates via SolutionDistribution."
    ),
    "solver:PrimalDualQP": _jax_kernel_solver_with_notes(
        "Pure-JAX restarted primal-dual QP and LP solver with Ruiz equilibration, reduced "
        "(n + m) active-set KKT polish, optional MPAX LP backend, and jax.lax.custom_root "
        "implicit differentiation; UQ over ensemble solves aggregates via SolutionDistribution."
    ),
    "solver:Rodas4": _jax_kernel_solver_with_notes(
        "Pure-JAX Hairer & Wanner (1996) 6-stage, 4th-order stiffly accurate L-stable "
        "Rosenbrock ODE solver built on opifex.core.solver.integrate with jax.checkpoint."
    ),
    "solver:Ros34PW2": _jax_kernel_solver_with_notes(
        "Pure-JAX Rang & Angermann (2005) 4-stage, 3rd-order L-stable Rosenbrock-Wanner "
        "W-method built on opifex.core.solver.integrate with jax.checkpoint."
    ),
    "solver:Kvaerno3": _jax_kernel_solver_with_notes(
        "Pure-JAX Kvaerno (2004) 4-stage, 3rd-order A-L stable stiffly accurate ESDIRK "
        "ODE solver built on opifex.core.solver.integrate with jax.checkpoint."
    ),
    "solver:NeuralODE": _adapter_baseline_with_notes(
        "NeuralODE wraps an nnx.Module vector field integrated via pure-JAX adaptive "
        "FSAL Tsit5 with 4th-degree continuous-extension dense output and jax.checkpoint."
    ),
    "solver:UDESolver": _adapter_baseline_with_notes(
        "UDESolver combines a known physics vector field with an nnx.Module residual "
        "integrated via pure-JAX adaptive FSAL Tsit5 with jax.checkpoint."
    ),
}


# Solver-side UQ aggregation utilities. These are pure-JAX functions
# that take a stack of ``Solution`` objects and emit a moment summary;
# they propagate probabilistic-numerics uncertainty (caller-owned RNG
# draws across the stack) without owning a posterior themselves.
_SOLVER_AGGREGATION_CAPABILITIES: dict[str, UQCapability] = {
    "solver:aggregate_solver_solutions": UQCapability(
        supports_solver_uncertainty=True,
        native_jax_kernel=True,
        default_strategy=DefaultStrategy.PROBABILISTIC_NUMERICS,
        source_package="opifex",
        notes=(
            "Stacks a sequence of opifex.core.solver.solution.Solution "
            "objects and returns a SolutionDistribution carrying "
            "per-trajectory mean / std summaries. Pure JAX over arrays."
        ),
    ),
    "solver:summarize_stacked_sample_solution": UQCapability(
        supports_solver_uncertainty=True,
        native_jax_kernel=True,
        default_strategy=DefaultStrategy.PROBABILISTIC_NUMERICS,
        source_package="opifex",
        notes=(
            "Reduces a stacked-sample Solution into a SolutionDistribution "
            "moment summary. Companion to aggregate_solver_solutions."
        ),
    ),
}


SOLVER_CAPABILITIES: dict[str, UQCapability] = {
    **_SOLVER_MODEL_CAPABILITIES,
    **_SOLVER_AGGREGATION_CAPABILITIES,
}


__all__ = ["SOLVER_CAPABILITIES"]
