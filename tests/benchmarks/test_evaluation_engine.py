"""Tests for the benchmarking evaluation engine.

This module contains tests for the core benchmarking evaluation engine,
following test-driven development principles. Tests cover PDEBench compatibility,
statistical analysis, automated evaluation pipelines, and result management.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from calibrax.core import read_metadata_entry
from calibrax.core.models import Metric
from calibrax.metrics import calculate_all
from calibrax.metrics.functional import mae, mse, r_squared, relative_error
from calibrax.statistics import welch_t_test
from flax import nnx

from opifex.benchmarking.evaluation_engine import (
    BenchmarkEvaluator,
    BenchmarkResult,
)
from opifex.neural.operators.foundations import (
    DeepONet,
    FourierNeuralOperator,
)


def _mse_result(model_name: str, dataset: str, value: float) -> BenchmarkResult:
    """A stored evaluation holding one MSE, as ``evaluate_model`` records it."""
    return BenchmarkResult(
        name=model_name,
        metrics={"mse": Metric(value=value)},
        tags={"dataset": dataset},
    )


class TestBenchmarkResult:
    """Test BenchmarkResult data structure."""

    def test_benchmark_result_initialization(self) -> None:
        """Test BenchmarkResult initialization with all required fields."""
        metrics = {
            "mse": Metric(value=0.001),
            "mae": Metric(value=0.02),
            "relative_error": Metric(value=0.05),
            "r2_score": Metric(value=0.98),
        }

        result = BenchmarkResult(
            name="test_fno",
            tags={"dataset": "burgers_1d"},
            metrics=metrics,
            metadata={
                "execution_time": 120.5,
                "memory_usage": 1024,
                "gpu_memory_usage": 512,
                "framework_version": "1.0.0",
            },
        )

        assert result.name == "test_fno"
        assert result.tags.get("dataset") == "burgers_1d"
        assert result.metrics["mse"].value == 0.001
        assert result.metadata.get("execution_time") == 120.5
        assert result.metadata.get("memory_usage") == 1024
        assert result.metadata.get("gpu_memory_usage") == 512
        assert result.metadata.get("framework_version") == "1.0.0"


class TestCalibrationMetrics:
    """Test calibrax metrics functions."""

    def test_available_metrics(self) -> None:
        """Test that standard metric functions are importable and callable."""
        assert callable(mse)
        assert callable(mae)
        assert callable(relative_error)
        assert callable(r_squared)

    def test_mse_calculation(self) -> None:
        """Test MSE calculation."""
        predictions = jnp.array([1.0, 2.0, 3.0, 4.0])
        targets = jnp.array([1.1, 1.9, 3.2, 3.8])

        mse_val = mse(predictions, targets)
        expected_mse = float(jnp.mean((predictions - targets) ** 2))

        assert abs(mse_val - expected_mse) < 1e-6
        assert mse_val > 0.0

    def test_mae_calculation(self) -> None:
        """Test MAE calculation."""
        predictions = jnp.array([1.0, 2.0, 3.0, 4.0])
        targets = jnp.array([1.1, 1.9, 3.2, 3.8])

        mae_val = mae(predictions, targets)
        expected_mae = float(jnp.mean(jnp.abs(predictions - targets)))

        assert abs(mae_val - expected_mae) < 1e-6
        assert mae_val > 0.0

    def test_relative_error_calculation(self) -> None:
        """Test relative error calculation."""
        predictions = jnp.array([1.0, 2.0, 3.0, 4.0])
        targets = jnp.array([1.1, 1.9, 3.2, 3.8])

        rel_error = relative_error(predictions, targets)

        assert rel_error > 0.0
        assert jnp.ndim(rel_error) == 0  # scalar (JAX array or float)

    def test_r2_score_calculation(self) -> None:
        """Test R-squared score calculation."""
        predictions = jnp.array([1.0, 2.0, 3.0, 4.0])
        targets = jnp.array([1.1, 1.9, 3.2, 3.8])

        r2 = r_squared(predictions, targets)

        # R-squared should be between 0 and 1 for reasonable predictions
        assert 0.0 <= r2 <= 1.0

    def test_calculate_all(self) -> None:
        """Test batch metric calculation via calculate_all."""
        predictions = jnp.array([1.0, 2.0, 3.0, 4.0])
        targets = jnp.array([1.1, 1.9, 3.2, 3.8])

        all_metrics = calculate_all(predictions, targets)

        assert "mse" in all_metrics
        assert "mae" in all_metrics
        assert "r_squared" in all_metrics
        assert "relative_error" in all_metrics
        assert all(jnp.ndim(v) == 0 for v in all_metrics.values())


class TestBenchmarkEvaluator:
    """Test the main benchmark evaluator."""

    def test_benchmark_evaluator_initialization(self, tmp_path: Path) -> None:
        """Test BenchmarkEvaluator initialization."""
        evaluator = BenchmarkEvaluator(
            output_dir=tmp_path / "benchmark_results",
            save_detailed_results=True,
            enable_gpu_profiling=True,
        )

        assert evaluator.output_dir == tmp_path / "benchmark_results"
        assert evaluator.save_detailed_results is True
        assert evaluator.enable_gpu_profiling is True

    def test_evaluate_model_with_fno(self) -> None:
        """Test model evaluation with FourierNeuralOperator."""
        evaluator = BenchmarkEvaluator()

        # Create a simple FNO model
        rngs = nnx.Rngs(42)
        model = FourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=32,
            modes=8,
            num_layers=2,
            spatial_dims=1,
            rngs=rngs,
        )

        # Generate synthetic test data
        key = jax.random.PRNGKey(0)
        batch_size = 4
        # FNO expects (batch, in_channels, *spatial_dims)
        input_data = jax.random.normal(key, (batch_size, 1, 64))
        target_data = jax.random.normal(key, (batch_size, 1, 64))

        # Evaluate model
        result = evaluator.evaluate_model(
            model=model,
            model_name="test_fno",
            input_data=input_data,
            target_data=target_data,
            dataset_name="synthetic_1d",
        )

        assert isinstance(result, BenchmarkResult)
        assert result.name == "test_fno"
        assert result.tags.get("dataset") == "synthetic_1d"
        assert "mse" in result.metrics
        assert "mae" in result.metrics
        assert read_metadata_entry(float, result.metadata, "execution_time", default=0.0) > 0.0

    def test_evaluate_model_with_deeponet(self) -> None:
        """Test model evaluation with DeepONet."""
        evaluator = BenchmarkEvaluator()

        # Create a simple DeepONet model
        rngs = nnx.Rngs(42)
        model = DeepONet(
            branch_sizes=[64, 32, 16],
            trunk_sizes=[1, 32, 16],
            rngs=rngs,
        )

        # Generate synthetic test data for DeepONet
        key = jax.random.PRNGKey(0)
        key1, key2 = jax.random.split(key, 2)

        batch_size = 4
        num_locations = 20
        branch_data = jax.random.normal(key1, (batch_size, 64))
        trunk_data = jax.random.normal(key2, (batch_size, num_locations, 1))
        target_data = jax.random.normal(key, (batch_size, num_locations))

        # Evaluate model with custom forward function
        def forward_fn(model, inputs):
            branch_input, trunk_input = inputs
            return model(branch_input, trunk_input)

        result = evaluator.evaluate_model(
            model=model,
            model_name="test_deeponet",
            input_data=(branch_data, trunk_data),
            target_data=target_data,
            dataset_name="synthetic_deeponet",
            forward_fn=forward_fn,
        )

        assert isinstance(result, BenchmarkResult)
        assert result.name == "test_deeponet"
        assert result.tags.get("dataset") == "synthetic_deeponet"
        assert "mse" in result.metrics
        assert read_metadata_entry(float, result.metadata, "execution_time", default=0.0) > 0.0

    def test_batch_evaluation(self) -> None:
        """Test batch evaluation of multiple models."""
        evaluator = BenchmarkEvaluator()

        # Create multiple models
        rngs = nnx.Rngs(42)

        fno_model = FourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=16,
            modes=4,
            num_layers=1,
            spatial_dims=1,
            rngs=rngs,
        )

        deeponet_model = DeepONet(
            branch_sizes=[32, 16],
            trunk_sizes=[1, 16],
            rngs=rngs,
        )

        models = [
            ("small_fno", fno_model),
            ("small_deeponet", deeponet_model),
        ]

        # Generate test datasets
        key = jax.random.PRNGKey(0)

        # FNO dataset - format: (batch, in_channels, *spatial_dims)
        fno_input = jax.random.normal(key, (2, 1, 32))
        fno_target = jax.random.normal(key, (2, 1, 32))

        # DeepONet dataset
        branch_input = jax.random.normal(key, (2, 32))
        trunk_input = jax.random.normal(key, (2, 10, 1))
        deeponet_target = jax.random.normal(key, (2, 10))

        datasets = [
            ("fno_dataset", fno_input, fno_target, None),
            (
                "deeponet_dataset",
                (branch_input, trunk_input),
                deeponet_target,
                lambda model, inputs: model(inputs[0], inputs[1]),
            ),
        ]

        # Run batch evaluation
        results = evaluator.batch_evaluate(models, datasets)

        # Note: We expect only 2 results because FNO and DeepONet have
        # incompatible input formats
        # FNO works with single tensors, DeepONet works with tuple inputs
        assert len(results) == 2  # Only compatible model-dataset pairs
        assert all(isinstance(result, BenchmarkResult) for result in results)

        # Check that compatible combinations are covered
        model_names = {result.name for result in results}
        dataset_names = {result.tags.get("dataset", "") for result in results}

        # Each model should be evaluated on its compatible dataset
        assert "small_fno" in model_names or "small_deeponet" in model_names
        assert "fno_dataset" in dataset_names or "deeponet_dataset" in dataset_names

    def test_performance_profiling(self) -> None:
        """Test performance profiling functionality."""
        evaluator = BenchmarkEvaluator(enable_gpu_profiling=True)

        # Create a model for profiling
        rngs = nnx.Rngs(42)
        model = FourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=32,
            modes=8,
            num_layers=2,
            spatial_dims=1,
            rngs=rngs,
        )

        # Generate test data
        key = jax.random.PRNGKey(0)
        # FNO expects (batch, in_channels, *spatial_dims)
        input_data = jax.random.normal(key, (8, 1, 64))

        # Profile model performance
        profile_result = evaluator.profile_model_performance(
            model=model,
            input_data=input_data,
            num_runs=10,
        )

        assert "mean_execution_time" in profile_result
        assert "std_execution_time" in profile_result
        assert "memory_usage" in profile_result
        assert profile_result["mean_execution_time"] > 0.0
        assert profile_result["std_execution_time"] >= 0.0
        assert (
            profile_result["min_execution_time"]
            <= profile_result["mean_execution_time"]
            <= profile_result["max_execution_time"]
        )
        assert all(isinstance(value, float) for value in profile_result.values())

    def test_summary_report_ranks_each_model_with_a_bootstrap_interval(
        self, tmp_path: Path
    ) -> None:
        """Each model's average MSE is the mean of its runs, bracketed by a keyed interval."""
        evaluator = BenchmarkEvaluator(output_dir=tmp_path)
        evaluator.results = [
            _mse_result("small_fno", "burgers", value) for value in (0.10, 0.12, 0.14, 0.16)
        ] + [_mse_result("large_fno", "darcy", value) for value in (0.30, 0.34)]

        report = evaluator.generate_summary_report(key=jax.random.key(0))

        small = report["model_rankings"]["small_fno"]
        assert small["average_mse"] == pytest.approx(0.13)
        assert small["num_evaluations"] == 4
        lower, upper = small["confidence_interval"]
        assert lower <= small["average_mse"] <= upper
        assert report["unique_models"] == 2
        assert report["dataset_difficulty_rankings"]["darcy"]["average_mse"] == pytest.approx(0.32)

    def test_summary_report_depends_only_on_the_key(self, tmp_path: Path) -> None:
        evaluator = BenchmarkEvaluator(output_dir=tmp_path)
        evaluator.results = [
            _mse_result("fno", "burgers", value) for value in (0.1, 0.2, 0.15, 0.4, 0.05, 0.3)
        ]

        first = evaluator.generate_summary_report(key=jax.random.key(1))
        again = evaluator.generate_summary_report(key=jax.random.key(1))
        from_stream = evaluator.generate_summary_report(key=nnx.Rngs(sample=1).sample())

        interval = first["model_rankings"]["fno"]["confidence_interval"]
        assert again["model_rankings"]["fno"]["confidence_interval"] == interval
        assert all(isinstance(bound, float) for bound in interval)
        assert from_stream["model_rankings"]["fno"]["num_evaluations"] == 6
        with pytest.raises(TypeError, match="key must be one JAX key"):
            evaluator.generate_summary_report(key=nnx.Rngs(sample=1))  # type: ignore[arg-type]

    def test_summary_report_without_results_reports_the_absence(self, tmp_path: Path) -> None:
        evaluator = BenchmarkEvaluator(output_dir=tmp_path)

        assert evaluator.generate_summary_report(key=jax.random.key(0)) == {
            "error": "No benchmark results available"
        }

    def test_result_saving_and_loading(self) -> None:
        """Test saving and loading benchmark results."""
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            evaluator = BenchmarkEvaluator(
                output_dir=temp_dir,
                save_detailed_results=True,
            )

            # Create a benchmark result using calibrax API
            metrics = {
                "mse": Metric(value=0.001),
                "mae": Metric(value=0.02),
            }
            result = BenchmarkResult(
                name="test_model",
                tags={"dataset": "test_dataset"},
                metrics=metrics,
                metadata={"execution_time": 10.0},
            )

            # Save result (private method in refactored API)
            evaluator._save_result(result)

            # Check that file was created in the raw_evaluations subdirectory
            raw_results_dir = Path(temp_dir) / "raw_evaluations"
            result_files = [f for f in raw_results_dir.iterdir() if f.suffix == ".json"]
            assert len(result_files) > 0

            # Load results
            loaded_results = evaluator.load_results()
            assert len(loaded_results) == 1
            assert loaded_results[0].name == "test_model"
            assert loaded_results[0].tags.get("dataset") == "test_dataset"
            assert loaded_results[0].metrics["mse"].value == pytest.approx(0.001)


class TestBenchmarkIntegration:
    """Test integration between different benchmarking components."""

    def test_end_to_end_benchmark_workflow(self) -> None:
        """Test complete benchmark workflow from model to analysis."""
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            # Initialize components
            evaluator = BenchmarkEvaluator(output_dir=temp_dir)

            # Create test model
            rngs = nnx.Rngs(42)
            model = FourierNeuralOperator(
                in_channels=1,
                out_channels=1,
                hidden_channels=16,
                modes=4,
                num_layers=1,
                spatial_dims=1,
                rngs=rngs,
            )

            # Generate multiple test runs
            results = []
            for run_id in range(5):
                key = jax.random.PRNGKey(run_id)
                # FNO expects (batch, in_channels, *spatial_dims)
                input_data = jax.random.normal(key, (4, 1, 32))
                target_data = jax.random.normal(key, (4, 1, 32))

                result = evaluator.evaluate_model(
                    model=model,
                    model_name="fno",
                    input_data=input_data,
                    target_data=target_data,
                    dataset_name="multiple_runs",
                )
                results.append(result)

            # The evaluator's own report analyzes the five runs of the one model.
            ranking = evaluator.generate_summary_report(key=jax.random.key(0))["model_rankings"][
                "fno"
            ]
            ci_lower, ci_upper = ranking["confidence_interval"]
            assert ranking["num_evaluations"] == 5

            assert len(results) == 5
            assert all(result.metrics["mse"].value > 0 for result in results)
            assert ci_lower < ci_upper

            # Test that all results were saved
            loaded_results = evaluator.load_results()
            assert len(loaded_results) == 5

    def test_cross_model_comparison(self) -> None:
        """Test statistical comparison between different models."""
        evaluator = BenchmarkEvaluator()

        # Create two different models
        rngs = nnx.Rngs(42)

        model1 = FourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=16,
            modes=4,
            num_layers=1,
            spatial_dims=1,
            rngs=rngs,
        )

        model2 = FourierNeuralOperator(
            in_channels=1,
            out_channels=1,
            hidden_channels=32,
            modes=8,
            num_layers=2,
            spatial_dims=1,
            rngs=rngs,
        )

        # Evaluate both models on same dataset multiple times
        key = jax.random.PRNGKey(0)
        # FNO expects (batch, in_channels, *spatial_dims)
        input_data = jax.random.normal(key, (4, 1, 32))
        target_data = jax.random.normal(key, (4, 1, 32))

        model1_results = []
        model2_results = []

        for run_id in range(10):
            # Add small noise to create variation
            noise_key = jax.random.PRNGKey(run_id)
            noise = jax.random.normal(noise_key, input_data.shape) * 0.01
            noisy_input = input_data + noise

            result1 = evaluator.evaluate_model(
                model=model1,
                model_name="small_fno",
                input_data=noisy_input,
                target_data=target_data,
                dataset_name="comparison",
            )

            result2 = evaluator.evaluate_model(
                model=model2,
                model_name="large_fno",
                input_data=noisy_input,
                target_data=target_data,
                dataset_name="comparison",
            )

            model1_results.append(result1.metrics["mse"].value)
            model2_results.append(result2.metrics["mse"].value)

        # Statistical comparison via welch_t_test
        _statistic, p_value = welch_t_test(model1_results, model2_results)
        is_significant = p_value < 0.05

        assert 0.0 <= p_value <= 1.0
        assert isinstance(is_significant, bool)
        assert len(model1_results) == 10
        assert len(model2_results) == 10


class TestPDEBenchIntegration:
    """Test PDEBench dataset integration and evaluation."""

    def test_pdebench_dataset_loader_initialization(self) -> None:
        """Test PDEBench dataset loader initialization."""
        # Import the module we're about to implement
        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader()
        assert loader.supported_datasets is not None
        assert isinstance(loader.supported_datasets, list)
        assert len(loader.supported_datasets) > 0

    def test_pdebench_load_dataset_fails_fast_without_real_data(self, tmp_path) -> None:
        """Default load must fail fast when no dataset file is present."""
        import pytest

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader(data_root=str(tmp_path / "empty_pdebench"))
        with pytest.raises(FileNotFoundError, match="synthetic_key"):
            loader.load_dataset(dataset_name="advection", subset_size=4, resolution="low")

    def test_pdebench_reads_a_real_file_as_pdebenchs_first_training_step(self, tmp_path) -> None:
        """A real file gives PDEBench's first autoregressive pair, channels first.

        PDEBench's FNO training (``pdebench/models/fno/train.py``) stacks the ``initial_step``
        input frames as channels and predicts frame ``initial_step``; the test split is the
        first tenth of the samples.
        """
        import h5py
        import numpy as np

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        data_root = tmp_path / "pdebench"
        data_root.mkdir()
        tensor = np.arange(20 * 12 * 8, dtype=np.float32).reshape(20, 12, 8)  # (N, T, X)
        with h5py.File(data_root / "1D_Advection_Sols_beta0.1.hdf5", "w") as f:
            f["tensor"] = tensor
            f["x-coordinate"] = np.linspace(0.0, 1.0, 8, dtype=np.float32)
            f["t-coordinate"] = np.linspace(0.0, 1.0, 13, dtype=np.float32)
        dataset = PDEBenchLoader(data_root=str(data_root)).load_dataset("advection", split="test")
        assert dataset["metadata"]["is_synthetic"] is False
        assert dataset["input_data"].shape == (2, 10, 8)
        assert dataset["target_data"].shape == (2, 1, 8)
        assert jnp.array_equal(dataset["input_data"][1], tensor[1, :10])
        assert jnp.array_equal(dataset["target_data"][1, 0], tensor[1, 10])

    def test_pdebench_darcy_flow_maps_the_coefficient_to_the_solution(self, tmp_path) -> None:
        import h5py
        import numpy as np

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        data_root = tmp_path / "pdebench"
        data_root.mkdir()
        rng = np.random.default_rng(0)
        nu = rng.random((10, 8, 8), dtype=np.float32)
        solution = rng.random((10, 1, 8, 8), dtype=np.float32)
        with h5py.File(data_root / "2D_DarcyFlow_beta1.0_Train.hdf5", "w") as f:
            f["nu"], f["tensor"] = nu, solution
            f["x-coordinate"] = np.linspace(0.0, 1.0, 8, dtype=np.float32)
            f["y-coordinate"] = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        dataset = PDEBenchLoader(data_root=str(data_root)).load_dataset("darcy_flow", split="train")
        assert jnp.array_equal(dataset["input_data"][:, 0], nu[1:])
        assert jnp.array_equal(dataset["target_data"][:, 0], solution[1:, 0])

    def test_pdebench_refuses_several_matching_files_unless_one_is_named(self, tmp_path) -> None:
        import pytest

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        data_root = tmp_path / "pdebench"
        data_root.mkdir()
        for beta in ("0.1", "0.4"):
            (data_root / f"1D_Advection_Sols_beta{beta}.hdf5").write_bytes(b"")
        with pytest.raises(ValueError, match=r"beta0\.1.*beta0\.4"):
            PDEBenchLoader(data_root=str(data_root)).load_dataset("advection")

    def test_pdebench_refuses_incompressible_navier_stokes_files(self, tmp_path) -> None:
        import pytest

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        data_root = tmp_path / "pdebench"
        data_root.mkdir()
        (data_root / "ns_incom_inhom_2d_512-0.h5").write_bytes(b"")
        with pytest.raises(ValueError, match="no reader"):
            PDEBenchLoader(data_root=str(data_root)).load_dataset("navier_stokes")

    def test_pdebench_loader_creates_no_directories(self, tmp_path, monkeypatch) -> None:
        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        monkeypatch.chdir(tmp_path)
        PDEBenchLoader()
        assert list(tmp_path.iterdir()) == []

    def test_pdebench_synthetic_data_differs_per_dataset_for_one_key(self, tmp_path) -> None:
        """One synthetic key is folded by the dataset's name, so two datasets share no draw.

        Shallow water and incompressible Navier-Stokes have the same synthetic shape, so one
        key used as it is would give both the same arrays.
        """
        import pytest

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader(data_root=str(tmp_path / "empty"))
        with pytest.warns(UserWarning, match="SYNTHETIC"):
            water = loader.load_dataset(
                "shallow_water", subset_size=3, synthetic_key=jax.random.key(0)
            )
        with pytest.warns(UserWarning, match="SYNTHETIC"):
            flow = loader.load_dataset(
                "navier_stokes", subset_size=3, synthetic_key=jax.random.key(0)
            )
        assert water["input_data"].shape == flow["input_data"].shape
        assert not jnp.array_equal(water["input_data"], flow["input_data"])

    @pytest.mark.parametrize("name", ["diffusion_reaction", "compressible_navier_stokes"])
    def test_pdebench_every_supported_dataset_has_a_schema(self, tmp_path, name) -> None:
        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader(data_root=str(tmp_path / "empty"))
        with pytest.warns(UserWarning, match="SYNTHETIC"):
            dataset = loader.load_dataset(name, subset_size=2, synthetic_key=jax.random.key(0))
        assert dataset["input_data"].shape[0] == 2

    def test_pdebench_synthetic_warns_and_flags(self, tmp_path) -> None:
        """Opt-in synthetic data must warn loudly and flag metadata."""
        import pytest

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader(data_root=str(tmp_path / "empty_pdebench"))
        with pytest.warns(UserWarning, match="SYNTHETIC"):
            dataset = loader.load_dataset(
                dataset_name="advection",
                subset_size=4,
                resolution="low",
                synthetic_key=jax.random.key(0),
            )
        assert dataset["metadata"]["is_synthetic"] is True
        assert dataset["metadata"]["data_source"] == "synthetic"

    def test_pdebench_synthetic_data_follows_the_key(self, tmp_path) -> None:
        """Two keys give two synthetic data sets; one key twice gives the same one."""
        import pytest

        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader(data_root=str(tmp_path / "empty_pdebench"))

        def inputs(seed: int) -> jax.Array:
            with pytest.warns(UserWarning, match="SYNTHETIC"):
                dataset = loader.load_dataset(
                    dataset_name="advection",
                    subset_size=4,
                    resolution="low",
                    synthetic_key=jax.random.key(seed),
                )
            return dataset["input_data"]

        assert jnp.array_equal(inputs(0), inputs(0))
        assert not jnp.array_equal(inputs(0), inputs(1))

    def test_pdebench_advection_dataset_loading(self) -> None:
        """Test loading PDEBench Advection dataset."""
        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader()

        # Synthetic data must be opted into explicitly (no real PDEBench files present).
        with pytest.warns(UserWarning, match="Returning SYNTHETIC data"):
            dataset = loader.load_dataset(
                dataset_name="advection",
                subset_size=10,  # Small subset for testing
                resolution="low",
                synthetic_key=jax.random.key(0),
            )
        assert dataset["metadata"]["is_synthetic"] is True

        assert "input_data" in dataset
        assert "target_data" in dataset
        assert "metadata" in dataset
        assert dataset["input_data"].shape[0] == 10  # batch size
        assert len(dataset["input_data"].shape) >= 3  # (batch, channels, spatial)

    def test_pdebench_burgers_dataset_loading(self) -> None:
        """Test loading PDEBench Burgers equation dataset."""
        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader()
        with pytest.warns(UserWarning, match="Returning SYNTHETIC data"):
            dataset = loader.load_dataset(
                dataset_name="burgers",
                subset_size=5,
                resolution="low",
                synthetic_key=jax.random.key(0),
            )

        assert "input_data" in dataset
        assert "target_data" in dataset
        assert "metadata" in dataset
        assert dataset["metadata"]["equation"] == "burgers"

    def test_pdebench_darcy_flow_dataset_loading(self) -> None:
        """Test loading PDEBench Darcy Flow dataset."""
        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader()
        with pytest.warns(UserWarning, match="Returning SYNTHETIC data"):
            dataset = loader.load_dataset(
                dataset_name="darcy_flow",
                subset_size=5,
                resolution="low",
                synthetic_key=jax.random.key(0),
            )

        assert "input_data" in dataset
        assert "target_data" in dataset
        assert dataset["metadata"]["equation"] == "darcy_flow"
        assert dataset["input_data"].ndim >= 3  # 2D spatial + batch

    def test_pdebench_baseline_comparison(self) -> None:
        """Test comparison with PDEBench baseline results."""
        from opifex.benchmarking.baseline_repository import BaselineRepository
        from opifex.benchmarking.pdebench_integration import PDEBenchLoader

        loader = PDEBenchLoader()
        baseline_repo = BaselineRepository()

        # Load a small dataset
        with pytest.warns(UserWarning, match="Returning SYNTHETIC data"):
            loader.load_dataset(
                "advection", subset_size=3, resolution="low", synthetic_key=jax.random.key(0)
            )

        # Get baseline performance metrics
        baseline_metrics = baseline_repo.get_baseline_metrics(
            dataset_name="advection", model_type="fno"
        )

        assert "mse" in baseline_metrics
        assert "mae" in baseline_metrics
        assert baseline_metrics["mse"] > 0

    def test_pdebench_automated_evaluation_pipeline(self) -> None:
        """Test automated evaluation pipeline with PDEBench datasets."""
        from opifex.benchmarking.pdebench_integration import (
            PDEBenchEvaluationPipeline,
        )
        from opifex.neural.operators.foundations import FourierNeuralOperator

        pipeline = PDEBenchEvaluationPipeline(synthetic_key=jax.random.key(0))

        # Create a simple FNO model for testing
        rngs = nnx.Rngs(42)
        # Advection's pair stacks its 10 input frames (PDEBench's initial_step) as channels.
        model = FourierNeuralOperator(
            in_channels=10,
            out_channels=1,
            hidden_channels=16,
            modes=4,
            num_layers=1,
            spatial_dims=1,
            rngs=rngs,
        )

        # Run evaluation on small subset
        results = pipeline.evaluate_model_on_datasets(
            model=model,
            model_name="test_fno",
            datasets=["advection"],
            subset_size=3,
            resolution="low",
        )

        assert len(results) > 0
        assert all(isinstance(result, BenchmarkResult) for result in results)
        assert results[0].tags.get("dataset") == "advection"

    def test_pdebench_visualization_integration(self) -> None:
        """Test visualization tools integration with PDEBench results."""
        from opifex.benchmarking.visualization_tools import PDEBenchVisualizer

        visualizer = PDEBenchVisualizer()

        # Create mock benchmark results using calibrax API
        mock_results = [
            BenchmarkResult(
                name="FNO",
                tags={"dataset": "advection"},
                metrics={
                    "mse": Metric(value=0.001),
                    "mae": Metric(value=0.01),
                },
                metadata={"execution_time": 5.0},
            ),
            BenchmarkResult(
                name="DeepONet",
                tags={"dataset": "advection"},
                metrics={
                    "mse": Metric(value=0.002),
                    "mae": Metric(value=0.015),
                },
                metadata={"execution_time": 7.0},
            ),
        ]

        # Test figure generation (should return figure metadata, not actual plots)
        figure_metadata = visualizer.create_comparison_chart(
            results=mock_results,
            metric="mse",
            title="PDEBench Advection Comparison",
        )

        assert "figure_type" in figure_metadata
        assert "metrics_compared" in figure_metadata
        assert figure_metadata["figure_type"] == "comparison_chart"

    def test_pdebench_report_generation(self) -> None:
        """Test automated report generation for PDEBench results."""
        from opifex.benchmarking.report_generator import PDEBenchReportGenerator

        report_gen = PDEBenchReportGenerator()

        # Create mock results using calibrax API
        mock_results = [
            BenchmarkResult(
                name="FNO",
                tags={"dataset": "advection"},
                metrics={
                    "mse": Metric(value=0.001),
                    "mae": Metric(value=0.01),
                    "r2_score": Metric(value=0.95),
                },
                metadata={"execution_time": 5.0},
            ),
            BenchmarkResult(
                name="FNO",
                tags={"dataset": "burgers"},
                metrics={
                    "mse": Metric(value=0.0015),
                    "mae": Metric(value=0.012),
                    "r2_score": Metric(value=0.93),
                },
                metadata={"execution_time": 6.0},
            ),
        ]

        # Generate report
        report = report_gen.generate_comprehensive_report(
            results=mock_results,
            include_baseline_comparison=True,
            include_statistical_analysis=True,
        )

        assert "evaluation_summary" in report
        assert "detailed_results" in report
        assert "statistical_analysis" in report
        assert len(report["detailed_results"]) == 2
