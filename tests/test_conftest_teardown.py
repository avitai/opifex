"""The per-test teardown leaves garbage to CPython and clears JAX caches at module boundaries.

A full ``gc.collect()`` walks the whole heap, which the JAX JIT caches kept across tests make
larger as a session runs, so collecting after every test costs time that grows with the session
and triggers macOS VM compressor thrashing. ``pytest_runtest_teardown`` clears caches and
collects only at module boundaries once ``_CACHE_CLEAR_THRESHOLD`` tests have run, preserving
intra-module JIT reuse while bounding memory. End-of-session cleanup is left to
``cleanup_test_session``.
"""

from __future__ import annotations

import types
from pathlib import Path

import jax
import pytest

from tests import conftest


class _Item:
    """A minimal test item carrying a module path."""

    def __init__(self, path: Path = Path("tests/test_a.py")) -> None:
        self.path = path


@pytest.fixture
def teardown_events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record ``clear_caches`` and ``gc.collect`` calls made by ``tests.conftest`` in order."""
    events: list[str] = []

    def record_collect(*_generation: int) -> int:
        events.append("collect")
        return 0

    def record_clear() -> None:
        events.append("clear_caches")

    monkeypatch.setattr(conftest, "gc", types.SimpleNamespace(collect=record_collect))
    monkeypatch.setattr(jax, "clear_caches", record_clear)
    monkeypatch.setattr(conftest, "_tests_since_cache_clear", 0)
    return events


def test_an_unmarked_test_is_not_followed_by_a_collection(
    teardown_events: list[str],
) -> None:
    """An ordinary test does not trigger ``gc.collect()`` or cache clearing."""
    conftest.pytest_runtest_teardown(
        _Item(path=Path("tests/test_a.py")), _Item(path=Path("tests/test_a.py"))
    )

    assert teardown_events == []


def test_module_boundary_below_threshold_does_not_clear(
    teardown_events: list[str],
) -> None:
    """Crossing a module boundary before the threshold does not clear or collect."""
    mod_a = Path("tests/test_a.py")
    mod_b = Path("tests/test_b.py")
    for _ in range(conftest._CACHE_CLEAR_THRESHOLD - 2):
        conftest.pytest_runtest_teardown(_Item(path=mod_a), _Item(path=mod_a))
    conftest.pytest_runtest_teardown(_Item(path=mod_a), _Item(path=mod_b))

    assert teardown_events == []


def test_module_boundary_clears_caches_and_collects_once_threshold_reached(
    teardown_events: list[str],
) -> None:
    """Once the threshold is reached, clearing waits for the module boundary and resets."""
    mod_a = Path("tests/test_a.py")
    mod_b = Path("tests/test_b.py")
    mod_c = Path("tests/test_c.py")

    # Reaching and exceeding the threshold inside one module must not clear mid-module.
    for _ in range(conftest._CACHE_CLEAR_THRESHOLD + 2):
        conftest.pytest_runtest_teardown(_Item(path=mod_a), _Item(path=mod_a))
    assert teardown_events == []

    # Crossing into the next module clears caches then collects, and resets the counter.
    conftest.pytest_runtest_teardown(_Item(path=mod_a), _Item(path=mod_b))
    assert teardown_events == ["clear_caches", "collect"]
    assert conftest._tests_since_cache_clear == 0

    # A subsequent module boundary below threshold does not clear again.
    conftest.pytest_runtest_teardown(_Item(path=mod_b), _Item(path=mod_c))
    assert teardown_events == ["clear_caches", "collect"]


def test_session_end_does_not_clear_caches_when_nextitem_is_none(
    teardown_events: list[str],
) -> None:
    """``nextitem=None`` does not clear; ``cleanup_test_session`` clears at session end."""
    mod_a = Path("tests/test_a.py")
    for _ in range(conftest._CACHE_CLEAR_THRESHOLD - 1):
        conftest.pytest_runtest_teardown(_Item(path=mod_a), _Item(path=mod_a))
    assert teardown_events == []

    conftest.pytest_runtest_teardown(_Item(path=mod_a), None)
    assert teardown_events == []
