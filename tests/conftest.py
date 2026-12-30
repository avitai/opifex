"""Opifex Testing Configuration.

Lightweight pytest configuration that defers JAX initialization and device
probing to test execution time, keeping test collection fast and side-effect
free.  Environment variables are managed by activate.sh / .opifex.env / .env
and pytest-env in pyproject.toml — this module does NOT mutate them.
"""

import gc
import os
import sys
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Project root on sys.path (needed for editable installs to resolve)
# ---------------------------------------------------------------------------
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Lazy imports — resolved at first use, not at collection time
# ---------------------------------------------------------------------------
_dependency_manager = None


def get_dependency_manager():
    """Get the global dependency manager, initializing lazily."""
    global _dependency_manager  # noqa: PLW0603
    if _dependency_manager is None:
        try:
            from opifex.core.testing_infrastructure import DependencyManager

            _dependency_manager = DependencyManager()
        except ImportError:
            pass
    return _dependency_manager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def device():
    """Provide a device fixture that works with both CPU and GPU."""
    try:
        devices = jax.devices()
        gpu_devices = [d for d in devices if d.platform == "gpu"]
        if gpu_devices:
            return gpu_devices[0]
        return jax.devices("cpu")[0]
    except Exception:  # JAX backend errors are unpredictable (RuntimeError, XlaError)
        return jax.devices("cpu")[0]


@pytest.fixture
def rngs():
    """Provide RNG fixture for tests."""
    try:
        from flax import nnx

        return nnx.Rngs(0)
    except ImportError:
        return jax.random.PRNGKey(0)


@pytest.fixture(scope="session")
def dependency_manager():
    """Provide the dependency manager for tests."""
    return get_dependency_manager()


@pytest.fixture(scope="session")
def test_environment():
    """Provide a minimal test environment description."""
    from opifex.core.testing_infrastructure import (
        BackendType,
        CUDAEnvironment,
        DependencyStatus,
        EnvironmentType,
        TestEnvironment,
    )

    has_gpu = any(d.platform == "gpu" for d in jax.devices())
    return TestEnvironment(
        backend=BackendType.GPU if has_gpu else BackendType.CPU,
        environment_type=EnvironmentType.GPU_SAFE if has_gpu else EnvironmentType.CPU_ONLY,
        gpu_available=has_gpu,
        gpu_safe=has_gpu,
        cuda_env=CUDAEnvironment(),
        dependencies={
            name: DependencyStatus.AVAILABLE
            for name in ("prometheus_client", "psutil")
            if (mgr := get_dependency_manager()) and mgr.is_available(name)
        },
    )


@pytest.fixture
def mock_prometheus_metrics():
    """Provide a mock Prometheus metrics implementation."""
    from opifex.core.testing_infrastructure import MockMetricsImplementation

    return MockMetricsImplementation()


@pytest.fixture
def safe_context():
    """Provide a safe JAX context for tests (no-op)."""
    from contextlib import nullcontext

    return nullcontext()


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------

# Bound JAX compilation-cache growth at module boundaries rather than after
# every module: on macos-15 one clear+collect averages 1.7 to 2.7 s, and a
# single xdist worker runs ~248 modules per shard (clearing every module would
# cost about 7 minutes, against ~21 s for 13 clears at threshold 50).
_CACHE_CLEAR_THRESHOLD = 50
_tests_since_cache_clear = 0


def pytest_runtest_setup(item):
    """Skip GPU/CUDA-marked tests when no GPU device is available.

    Note: the XLA compilation cache is intentionally NOT cleared here. Clearing
    it per test forces every test to recompile its jitted functions from
    scratch; cache clearing happens at module boundaries in
    ``pytest_runtest_teardown``. Leaving it intact lets compiled executables be
    reused within a module.
    """
    if not hasattr(item, "get_closest_marker"):
        return

    if item.get_closest_marker("gpu") or item.get_closest_marker("cuda"):
        gc.collect()
        try:
            gpu_devices = jax.devices("gpu")
        except RuntimeError:
            pytest.skip("GPU test skipped: GPU not accessible")
        else:
            if not gpu_devices:
                pytest.skip("GPU test skipped: No GPU devices available")


def pytest_runtest_teardown(item, nextitem):
    """Bound JAX compilation-cache growth at module boundaries.

    Tests leave ordinary garbage to CPython's own collector instead of calling
    ``gc.collect()`` after every test. The JAX compilation cache retains most of
    the Python objects walked by a full collection, so per-test collection costs
    time that grows with the session and triggers macOS VM compressor thrashing.
    Caches are cleared and collected only at module boundaries
    (``nextitem is not None`` and ``nextitem.path != item.path``) once
    ``_CACHE_CLEAR_THRESHOLD`` tests have run since the previous clear, bounding
    host and device memory while preserving intra-module JIT reuse. End-of-session
    cleanup is handled by ``cleanup_test_session``.
    """
    global _tests_since_cache_clear  # noqa: PLW0603

    _tests_since_cache_clear += 1
    at_module_boundary = nextitem is not None and getattr(nextitem, "path", None) != getattr(
        item, "path", None
    )
    if _tests_since_cache_clear >= _CACHE_CLEAR_THRESHOLD and at_module_boundary:
        jax.clear_caches()
        gc.collect()
        _tests_since_cache_clear = 0


@pytest.fixture(autouse=True)
def setup_test_logging(caplog):
    """Configure logging for individual tests."""
    import logging

    logging.getLogger("opifex").setLevel(logging.WARNING)
    logging.getLogger("jax").setLevel(logging.ERROR)
    logging.getLogger("tensorflow").setLevel(logging.ERROR)


@pytest.fixture
def sample_data():
    """Provide sample data for testing using JAX's default device selection."""
    return {
        "x_1d": jnp.linspace(0, 1, 100),
        "x_2d": jnp.meshgrid(jnp.linspace(0, 1, 10), jnp.linspace(0, 1, 10)),
        "y_simple": jnp.sin(jnp.linspace(0, 2 * jnp.pi, 100)),
        "matrix_small": jnp.ones((10, 10)),
        "matrix_medium": jnp.ones((100, 100)),
    }


@pytest.fixture
def temp_directory(tmp_path):
    """Provide a temporary directory for test files."""
    return tmp_path


@pytest.fixture
def mock_matplotlib():
    """Mock matplotlib for visualization tests."""
    from unittest.mock import MagicMock, patch

    with patch("matplotlib.pyplot.subplots") as mock_subplots:
        mock_fig = MagicMock()
        mock_ax = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)
        yield {"fig": mock_fig, "ax": mock_ax, "subplots": mock_subplots}


@pytest.fixture
def benchmark_result():
    """Sample BenchmarkResult for testing."""
    from calibrax.core.models import Metric

    from opifex.benchmarking.evaluation_engine import BenchmarkResult

    return BenchmarkResult(
        name="TestModel",
        tags={"dataset": "TestDataset"},
        metrics={
            "mse": Metric(value=0.001),
            "mae": Metric(value=0.01),
            "relative_error": Metric(value=0.05),
        },
        metadata={
            "execution_time": 1.5,
            "framework_version": "flax_nnx",
        },
    )


@pytest.fixture
def sample_field_data():
    """Sample field data for visualization tests."""
    return {
        "field_2d": jnp.sin(jnp.linspace(0, 2 * jnp.pi, 64).reshape(8, 8)),
        "field_3d": jnp.ones((8, 8, 3)),
        "field_sequence": jnp.ones((10, 16, 16)),
        "ground_truth": jnp.ones((16, 16)),
        "prediction": jnp.ones((16, 16)) * 1.01,
    }


@pytest.fixture
def mock_registry_service():
    """Mock registry for scalability tests."""
    from unittest.mock import AsyncMock, MagicMock

    mock = MagicMock()
    mock.retrieve_functional = AsyncMock(return_value=None)
    mock.search_functionals = AsyncMock(return_value=[])
    return mock


def pytest_collection_finish(session: pytest.Session) -> None:
    """Fail collection when a test module switched x64 on at import.

    Modules are imported in collection order, so a module-level
    ``jax.config.update("jax_enable_x64", True)`` makes every module collected
    after it build float64 constants, which then meet the per-test x64-off
    bookend (``jnp.log10`` on such an array raises ``TypeError``). Enable x64
    inside a fixture instead (``tests/uncertainty/conftest.py``).
    """
    if jax.config.jax_enable_x64:
        session.shouldfail = (
            "jax_enable_x64 is on after collection: a test module enabled it at "
            "import time; enable it in a fixture instead"
        )


def pytest_runtest_makereport(item, call):
    """Log CUDA-related test failures via logging instead of print."""
    if call.when == "call" and call.excinfo and "CUDA" in str(call.excinfo.value):
        import logging

        test_logger = logging.getLogger("opifex.tests")
        test_logger.warning(
            "CUDA-related test failure: %s (JAX_PLATFORMS=%s)",
            item.nodeid,
            os.environ.get("JAX_PLATFORMS", "cpu"),
        )


@pytest.fixture(scope="function", autouse=True)
def reset_jax_config():
    """Reset ``jax_enable_x64`` around every test.

    Defensive bookend against x64 leakage when ``with jax.enable_x64(True):`` contexts
    are reordered across files by pytest-randomly. Matmul precision is deliberately left
    at JAX's platform default so GPU tests exercise real user precision and catch missing
    product-code precision guards.
    """
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", False)


@pytest.fixture(scope="session", autouse=True)
def cleanup_test_session():
    """Clean up test session resources."""
    yield
    jax.clear_caches()
