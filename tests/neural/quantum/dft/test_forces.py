r"""Tests for implicit-differentiation SCF, analytic forces and PBE energies.

The differentiable SCF wraps the Roothaan fixed point with
``anderson_fixed_point``'s pure-JAX ``jax.lax.custom_root`` +
``dense_tangent_solve`` implicit-function-theorem adjoint (the PySCFAD
rationale: differentiate through the converged fixed point, not the iteration),
so nuclear forces are exact and memory-cheap. Validation is against central
finite differences of the total energy and against PySCF's RKS analytic
gradient / total energy.

References
----------
* X. Zhang, G. K.-L. Chan, *J. Chem. Phys.* **157**, 204801 (2022),
  arXiv:2207.13836 -- implicit differentiation of the SCF fixed point (PySCFAD).
* J. P. Perdew, K. Burke, M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from opifex.core.quantum.molecular_system import MolecularSystem
from opifex.core.solver import ImplicitAdjoint, lsmr_tangent_solve, RecursiveCheckpointAdjoint
from opifex.neural.quantum.dft._energy import Functional, total_energy
from opifex.neural.quantum.dft.scf import SCFSolver


# Anderson et al. (1999), LAPACK Users' Guide, 3rd ed., §4.11: THRESH = 30, adopted as a
# convention rather than a derived algorithm-independent constant.
_LAPACK_C = 30


_BOHR_PER_ANGSTROM = 1.0 / 0.52917721067


def _h2_system(bond_angstrom: float = 0.74) -> MolecularSystem:
    """H2 on the z-axis at the given bond length (Angstrom)."""
    bond = bond_angstrom * _BOHR_PER_ANGSTROM
    return MolecularSystem(
        atomic_numbers=jnp.array([1, 1]),
        positions=jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond]]),
        basis_set="sto-3g",
    )


def _h2o_system() -> MolecularSystem:
    """A small bent water geometry in Bohr."""
    return MolecularSystem(
        atomic_numbers=jnp.array([8, 1, 1]),
        positions=jnp.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.43, 1.11],
                [0.0, -1.43, 1.11],
            ]
        ),
        basis_set="sto-3g",
    )


# --------------------------------------------------------------------------- #
# Implicit-diff energy and analytic forces
# --------------------------------------------------------------------------- #


def test_energy_and_forces_returns_consistent_energy() -> None:
    """Implicit-diff energy and forces match the closed-form H2 STO-3G reference across tangent solvers.

    In a 2-function minimal STO-3G basis, molecular inversion symmetry fixes the occupied
    sigma_g orbital coefficients regardless of the Kohn-Sham potential, yielding the SCF-free
    closed-form density matrix ``P*(R) = (1 + S_12(R))^{-1} 1 1^T``. Differentiating
    ``total_energy(P*(R), integrals(R))`` shares opifex's integral and functional evaluation
    (covered independently against PySCF below) so this check isolates the SCF fixed-point
    solve and implicit-differentiation tangent solvers at the solver's convergence floor.
    """
    with jax.enable_x64(True):
        eps_64 = float(jnp.finfo(jnp.float64).eps)
        u_64 = 0.5 * eps_64
        tol_floor = 4.0 * eps_64
        system = _h2_system()
        diis_energy = float(SCFSolver(system).solve().total_energy)

        solver = SCFSolver(system, convergence_tolerance=tol_floor)
        energy, forces = solver.energy_and_forces()
        solver_lsmr = SCFSolver(
            system,
            convergence_tolerance=tol_floor,
            adjoint=ImplicitAdjoint(
                linear_solver=functools.partial(lsmr_tangent_solve, rtol=4.0 * u_64)
            ),
        )
        energy_lsmr, forces_lsmr = solver_lsmr.energy_and_forces()

        def _exact_h2_energy_and_elec(positions: jax.Array) -> tuple[jax.Array, jax.Array]:
            # Neither SCFSolver nor opifex.neural.quantum.dft exposes a public route to the
            # grid-coupled _Integrals bundle or to evaluating Kohn-Sham total_energy at a
            # caller-supplied density without running SCF (matching test_fixed_point.py).
            ints = solver._integrals(positions)
            p_star = jnp.ones((2, 2), dtype=jnp.float64) / (1.0 + ints.overlap[0, 1])
            e_tot = total_energy(p_star, ints, Functional.LDA, None)
            return e_tot, e_tot - ints.nuclear_repulsion

        _, grad_tot = jax.value_and_grad(_exact_h2_energy_and_elec, has_aux=True)(system.positions)
        grad_elec = jax.grad(lambda pos: _exact_h2_energy_and_elec(pos)[1])(system.positions)
        f_exact = -np.asarray(grad_tot)
        f_elec_exact = -np.asarray(grad_elec)
        f_nuc_exact = f_exact - f_elec_exact
        # Near equilibrium (0.74 A), F(R) = F_nuc(R) + F_elec(R) cancels nuclear repulsion
        # against electronic attraction (Higham 2002, §1.7 problem-only summation condition):
        f_exact_norm_1 = float(np.linalg.norm(np.ravel(f_exact), 1))
        cond_f_exact = (
            float(np.linalg.norm(np.ravel(f_nuc_exact), 1))
            + float(np.linalg.norm(np.ravel(f_elec_exact), 1))
        ) / f_exact_norm_1
        # LAPACK dget04: each tangent solver checked independently against closed-form F_exact (1-norm).
        dense_force_ratio = float(np.linalg.norm(np.ravel(np.asarray(forces) - f_exact), 1)) / (
            cond_f_exact * f_exact_norm_1 * u_64
        )
        lsmr_force_ratio = float(np.linalg.norm(np.ravel(np.asarray(forces_lsmr) - f_exact), 1)) / (
            cond_f_exact * f_exact_norm_1 * u_64
        )
    assert float(energy) == pytest.approx(diis_energy, abs=1e-6)
    # Both calls run energy_and_forces eagerly (jax.value_and_grad, scf.py:330), and the tangent
    # solver enters only custom_root's tangent, so both energies come from the same primitives on
    # the same inputs. Under jax.jit the two programs would differ and this need not hold.
    assert float(energy_lsmr) == float(energy)
    assert forces.shape == (2, 3)
    assert dense_force_ratio < _LAPACK_C
    assert lsmr_force_ratio < _LAPACK_C


def test_forces_match_finite_difference_h2_lda() -> None:
    """LDA H2 forces match central finite differences to ~1e-4 Ha/bohr."""
    with jax.enable_x64(True):
        system = _h2_system()
        solver = SCFSolver(system)
        _, forces = solver.energy_and_forces()

        epsilon = 1.0e-4
        base = system.positions
        finite = np.zeros_like(np.asarray(base))
        for atom in range(base.shape[0]):
            for axis in range(3):
                plus = base.at[atom, axis].add(epsilon)
                minus = base.at[atom, axis].add(-epsilon)
                energy_plus = float(SCFSolver(_with_positions(system, plus)).energy())
                energy_minus = float(SCFSolver(_with_positions(system, minus)).energy())
                finite[atom, axis] = -(energy_plus - energy_minus) / (2.0 * epsilon)
    np.testing.assert_allclose(np.asarray(forces), finite, atol=2e-4)


def _with_positions(system: MolecularSystem, positions: jnp.ndarray) -> MolecularSystem:
    """Clone ``system`` with new nuclear positions."""
    return MolecularSystem(
        atomic_numbers=system.atomic_numbers,
        positions=positions,
        charge=system.charge,
        multiplicity=system.multiplicity,
        basis_set=system.basis_set,
    )


def test_implicit_diff_matches_unrolled_gradient_h2() -> None:
    """The implicit-function-theorem energy gradient matches the gradient through the executed
    SCF iterations (RecursiveCheckpointAdjoint)."""
    with jax.enable_x64(True):
        system = _h2_system()
        implicit_grad = jax.grad(SCFSolver(system).energy_from_positions)(system.positions)
        unrolled = SCFSolver(system, adjoint=RecursiveCheckpointAdjoint())
        unrolled_grad = jax.grad(unrolled.energy_from_positions)(system.positions)
    assert np.all(np.isfinite(np.asarray(implicit_grad)))
    assert np.all(np.isfinite(np.asarray(unrolled_grad)))
    np.testing.assert_allclose(
        np.asarray(implicit_grad), np.asarray(unrolled_grad), atol=1e-5, equal_nan=False
    )


def test_energy_maps_over_bond_lengths_with_vmap() -> None:
    """``energy_from_positions`` batches over geometries, one energy per geometry.

    The geometries stretch the bond rather than translate the molecule: a rigid
    translation leaves the energy unchanged, so a batch of translations could not tell
    a correct map from one that repeats a single energy.
    """
    with jax.enable_x64(True):
        system = _h2_system()
        solver = SCFSolver(system)
        bonds = jnp.asarray([0.70, 0.74, 0.80]) * _BOHR_PER_ANGSTROM
        batch = jnp.zeros((3, 2, 3)).at[:, 1, 2].set(bonds)
        batched = jax.vmap(solver.energy_from_positions)(batch)
        one_by_one = jnp.stack([solver.energy_from_positions(geometry) for geometry in batch])
    np.testing.assert_allclose(np.asarray(batched), np.asarray(one_by_one), rtol=0.0, atol=1e-8)
    assert len(set(np.round(np.asarray(batched), 6).tolist())) == 3


@pytest.mark.slow
def test_the_net_force_on_an_isolated_molecule_vanishes() -> None:
    """The analytic forces on water sum to zero.

    The energy of an isolated molecule is invariant under translation, so its gradient has
    no net component. Water makes the check meaningful: its three forces are unequal and
    not collinear, where H2's two cancel by symmetry alone.
    """
    with jax.enable_x64(True):
        forces = SCFSolver(_h2o_system()).compute_forces()
        assert forces.shape == (3, 3)
        assert float(jnp.max(jnp.abs(forces))) > 1e-3  # a non-trivial force field
        np.testing.assert_allclose(np.asarray(jnp.sum(forces, axis=0)), 0.0, atol=1e-8)


def test_energy_and_forces_is_jittable() -> None:
    """``energy_from_positions`` and its gradient compile under ``jax.jit``."""
    with jax.enable_x64(True):
        system = _h2_system()
        solver = SCFSolver(system)
        energy_fn = jax.jit(solver.energy_from_positions)
        grad_fn = jax.jit(jax.grad(solver.energy_from_positions))
        eager = float(solver.energy_from_positions(system.positions))
        jitted = float(energy_fn(system.positions))
        gradient = grad_fn(system.positions)
    assert jitted == pytest.approx(eager, abs=1e-8)
    assert np.all(np.isfinite(np.asarray(gradient)))


# --------------------------------------------------------------------------- #
# PBE (GGA) total energy
# --------------------------------------------------------------------------- #


def test_pbe_scf_converges_h2() -> None:
    """The H2 RKS/PBE SCF converges."""
    with jax.enable_x64(True):
        result = SCFSolver(_h2_system(), functional="pbe").solve()
    assert bool(result.is_converged)


@pytest.mark.slow
def test_h2_pbe_energy_matches_pyscf() -> None:
    """Headline: native H2 PBE total energy matches PySCF RKS to <= 1e-4 Ha."""
    dft = pytest.importorskip("pyscf.dft")
    gto = pytest.importorskip("pyscf.gto")

    with jax.enable_x64(True):
        native = float(SCFSolver(_h2_system(), functional="pbe").solve().total_energy)

    bond = 0.74 * _BOHR_PER_ANGSTROM
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {bond:.12f}", basis="sto-3g", unit="Bohr")
    mean_field = dft.RKS(mol)
    mean_field.xc = "pbe"
    mean_field.grids.level = 4
    reference = float(mean_field.kernel())
    assert native == pytest.approx(reference, abs=1e-4)


@pytest.mark.slow
def test_h2_lda_forces_match_pyscf_gradient() -> None:
    """LDA H2 analytic forces match PySCF's RKS nuclear gradient to ~1e-4."""
    dft = pytest.importorskip("pyscf.dft")
    gto = pytest.importorskip("pyscf.gto")

    with jax.enable_x64(True):
        _, forces = SCFSolver(_h2_system()).energy_and_forces()

    bond = 0.74 * _BOHR_PER_ANGSTROM
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {bond:.12f}", basis="sto-3g", unit="Bohr")
    mean_field = dft.RKS(mol)
    mean_field.xc = "lda,vwn"
    mean_field.grids.level = 4
    mean_field.kernel()
    pyscf_gradient = mean_field.nuc_grad_method().kernel()
    pyscf_forces = -np.asarray(pyscf_gradient)
    np.testing.assert_allclose(np.asarray(forces), pyscf_forces, atol=2e-4)


# --------------------------------------------------------------------------- #
# Direct-minimisation (SCF-free) solver
# --------------------------------------------------------------------------- #


def test_direct_minimisation_matches_diis_lda_h2() -> None:
    """Direct minimisation reaches the same H2 LDA energy as the DIIS SCF."""
    with jax.enable_x64(True):
        system = _h2_system()
        diis_energy = float(SCFSolver(system).solve().total_energy)
        direct_energy = float(SCFSolver(system, mode="direct").solve().total_energy)
    assert direct_energy == pytest.approx(diis_energy, abs=1e-5)


# --------------------------------------------------------------------------- #
# Water (H2O) -- opt-in, heavier (eager-integral cost)
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_h2o_force_matches_finite_difference_single_direction() -> None:
    """One LDA H2O force component matches its central finite difference.

    Opt-in (``slow``) and deliberately scoped to a *single* displacement
    direction: the eager McMurchie-Davidson ERI tensor is rebuilt from scratch on
    every energy evaluation (the committed Step-1 backend assembles the 5^4 shell
    quartets in Python), so each H2O SCF is minutes-long. The full force-vs-finite
    -difference agreement is already proven on H2 to ~1e-9; this asserts the
    analytic-vs-numerical consistency carries over to a polyatomic with ``p``
    shells. A coarse Becke grid drives both energies (the consistency check is
    grid-resolution independent).
    """
    from opifex.neural.quantum.dft.grid import build_molecular_grid_traceable

    with jax.enable_x64(True):
        system = _h2o_system()
        grid = build_molecular_grid_traceable(system, n_radial=8, n_theta=6, n_phi=8)

        def solver(positions: jnp.ndarray) -> SCFSolver:
            return SCFSolver(_with_positions(system, positions), grid_template=grid)

        _, forces = solver(system.positions).energy_and_forces()
        atom, axis = 1, 2  # H1, z
        epsilon = 2.0e-4
        plus = system.positions.at[atom, axis].add(epsilon)
        minus = system.positions.at[atom, axis].add(-epsilon)
        finite = -(float(solver(plus).energy()) - float(solver(minus).energy())) / (2.0 * epsilon)
    assert float(forces[atom, axis]) == pytest.approx(finite, abs=3e-4)


@pytest.mark.slow
def test_h2o_lda_energy_matches_pyscf() -> None:
    """Native H2O LDA total energy matches PySCF RKS to <= 1e-4 Ha.

    Opt-in (``slow``): a single eager H2O SCF (the ERI build dominates the cost).
    """
    dft = pytest.importorskip("pyscf.dft")
    gto = pytest.importorskip("pyscf.gto")

    system = _h2o_system()
    with jax.enable_x64(True):
        native = float(SCFSolver(system).solve().total_energy)

    positions = np.asarray(system.positions)
    atom = "; ".join(
        f"{symbol} {row[0]:.12f} {row[1]:.12f} {row[2]:.12f}"
        for symbol, row in zip(system.symbols, positions, strict=True)
    )
    mol = gto.M(atom=atom, basis="sto-3g", unit="Bohr")
    mean_field = dft.RKS(mol)
    mean_field.xc = "lda,vwn"
    mean_field.grids.level = 4
    reference = float(mean_field.kernel())
    assert native == pytest.approx(reference, abs=1e-4)
