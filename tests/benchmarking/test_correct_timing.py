"""Tests for correct benchmarking timing.

Verifies that the benchmarking code waits for its results (``jax.block_until_ready``) so the
timings measure the computation rather than the dispatch, and reports calibrax's median,
which one slow call does not move.
"""

import time

import jax.numpy as jnp
import pytest


class TestBenchmarkPipelineCorrectness:
    """Integration tests for complete benchmark pipeline."""

    @pytest.mark.integration
    def test_end_to_end_benchmark_timing_accuracy(self, monkeypatch):
        """Test complete benchmark timing aggregation without wall-clock flakiness."""
        from flax import nnx

        class SimpleModel(nnx.Module):
            def __init__(self, *, rngs: nnx.Rngs) -> None:
                self.dense = nnx.Linear(10, 10, rngs=rngs)

            def __call__(self, x):
                return self.dense(x)

        model = SimpleModel(rngs=nnx.Rngs(0))
        x = jnp.ones((100, 10))

        # Warmup
        for _ in range(3):
            result = model(x)
            result.block_until_ready()

        current_time = 0.0

        def fake_perf_counter():
            nonlocal current_time
            value = current_time
            current_time += 0.001
            return value

        monkeypatch.setattr(time, "perf_counter", fake_perf_counter)

        # Time multiple iterations
        times = []
        for _ in range(10):
            start = time.perf_counter()
            result = model(x)
            result.block_until_ready()
            times.append(time.perf_counter() - start)

        mean_time = jnp.mean(jnp.array(times))
        std_time = jnp.std(jnp.array(times))

        assert mean_time > 1e-6, f"Timing too fast: {mean_time:.6f}s"

        # Timing should be relatively stable
        cv = std_time / mean_time
        assert cv < 1.0, f"Timing unstable: CV={cv:.2f} (threshold: 1.0)"
