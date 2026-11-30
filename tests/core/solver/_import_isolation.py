"""Shared AST import-isolation assertion helper for pure-JAX solver modules."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from types import ModuleType


def assert_allowed_imports(module: ModuleType, allowed_roots: set[str]) -> None:
    """Assert that every top-level import in ``module`` belongs to ``allowed_roots``."""
    module_file = module.__file__
    if module_file is None:
        raise RuntimeError(f"Module {module.__name__!r} has no __file__ path.")
    source = Path(module_file).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])
    disallowed = imported_roots - allowed_roots
    assert not disallowed, f"Disallowed imports in {module.__name__}: {sorted(disallowed)}"
