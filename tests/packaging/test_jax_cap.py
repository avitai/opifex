"""The jax cap below 0.12.2 stands only while flax imports the removed private registry.

``jax`` 0.12.2 removed ``jax._src.tree_util._registry``, which ``flax`` 0.12.12 imports at
module load in ``flax.nnx.graphlib``, causing ``from flax import nnx`` to raise
``ImportError`` on fresh installs. This test fails the day the locked ``flax`` stops
importing ``_registry`` from ``jax._src.tree_util``: lift the ``<0.12.2`` cap, bump the
``flax`` floor to that release, and replace this cap check with a no-upper-bound check.
"""

from __future__ import annotations

import ast
import inspect
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx import graphlib
from packaging.requirements import Requirement
from packaging.version import Version


REPO_ROOT = Path(__file__).resolve().parents[2]


def _jax_requirements() -> list[Requirement]:
    """Return all declared ``jax`` requirements across base deps and ``cuda12``."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    declared = [*project["dependencies"], *project["optional-dependencies"]["cuda12"]]
    return [parsed for parsed in map(Requirement, declared) if parsed.name == "jax"]


def _flax_imports_private_pytree_registry() -> bool:
    """Return True if ``flax.nnx.graphlib`` imports ``_registry`` from ``jax._src.tree_util``."""
    tree = ast.parse(inspect.getsource(graphlib))
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "jax._src.tree_util"
        and any(alias.name == "_registry" for alias in node.names)
        for node in ast.walk(tree)
    )


def test_jax_cap_matches_flax_private_registry_import() -> None:
    """Every ``jax`` requirement caps below 0.12.2 iff installed ``flax`` needs ``_registry``."""
    flax_needs_registry = _flax_imports_private_pytree_registry()
    requirements = _jax_requirements()
    assert len(requirements) == 2

    for requirement in requirements:
        excludes_0_12_2 = Version("0.12.2") not in requirement.specifier
        assert excludes_0_12_2 == flax_needs_registry, (
            f"{requirement!r}: jax cap below 0.12.2 must stand iff flax.nnx.graphlib "
            f"imports jax._src.tree_util._registry (currently {flax_needs_registry})"
        )
        assert Version("0.12.1") in requirement.specifier


def test_flax_nnx_runs_on_resolved_jax() -> None:
    """Smoke check that ``flax.nnx`` graph traversal and JIT work on the resolved JAX pair."""
    counter = nnx.Variable(jnp.zeros(()))

    @nnx.jit
    def increment(variable: nnx.Variable[jax.Array]) -> None:
        variable[...] = variable[...] + 1.0

    increment(counter)
    assert float(counter[...]) == 1.0
