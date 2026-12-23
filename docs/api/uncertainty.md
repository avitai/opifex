# `opifex.uncertainty` API Reference

The `opifex.uncertainty` package provides predictive-distribution containers,
loss-component aggregation, pure-JAX Bayesian kernels, trainable Bayesian
layers, structural protocols for UQ-aware modules, a capability registry, and
adapter/backend interfaces for downstream inference engines.

## Module layout

| Module | Purpose |
|---|---|
| `opifex.uncertainty.types` | Predictive value objects: `PredictiveDistribution`, `PredictionInterval`, `PredictionSet`, `PredictiveMode`. |
| `opifex.uncertainty.objectives` | `ObjectiveConfig` (loss weights, dataset metadata) and `UQLossComponents` (optimizer-facing loss decomposition); `scale_kl(...)` helper. |
| `opifex.uncertainty.kernels.bayesian` | Pure JAX Bayesian helpers: `diagonal_gaussian_kl`, `sample_diagonal_gaussian`. |
| `opifex.uncertainty.layers.bayesian` | Trainable NNX Bayesian layers: `BayesianLinear`, `BayesianSpectralConvolution`. |
| `opifex.uncertainty.protocols` | Structural protocols: `UncertaintyAwareModule`, `VariationalModule`, `Calibrator`, `Conformalizer`, `UncertaintyEstimator`. |
| `opifex.uncertainty.inference_backends` | Backend protocol + base result/spec/diagnostics containers (`InferenceBackendProtocol`, `BackendResult`, `BackendDiagnostics`, `InferenceBackendSpec`, `UnsupportedBackendError`), `BlackJAXBackend` for HMC / NUTS / MALA posterior sampling, `BackendRouter` for Artifex-first family routing, and `OptionalBackendSpec` declarations for TFP / bijx / FlowJAX / Bayeux / NumPyro / GPJax / sbiax / flowMC / oryx / traceax / matfree. |
| `opifex.uncertainty.distributions` | `ArtifexDistributionAdapter`, `DistrAxAdapter`, and the `from_distribution(...)` dispatcher that wraps a backend distribution into a `PredictiveDistribution`. |
| `opifex.uncertainty.adapters` | Distribution / model-uncertainty adapter protocols + concrete adapters. Protocols: `DistributionAdapterProtocol`, `ModelUncertaintyAdapterProtocol`. Concrete adapters: `ModelUncertaintyAdapter` (deterministic), `DeepEnsembleAdapter`, `SnapshotEnsembleAdapter`, `SWAGAdapter`, `BatchEnsembleAdapter`, `MCDropoutAdapter`, `TestTimeAugmentationAdapter` (forward a deterministic model over a fixed tuple of deterministic input augmentations and aggregate the cross-augmentation mean/variance — an ensemble over augmentations; regression mean+across-augmentation-variance form with `aleatoric = 0` so `total_uncertainty == epistemic`; the classification analogue is the mutual-information form `MI = H(mean) - mean(H)`), `BayesianLastLayerAdapter` (closed-form analytic last-layer predictive), `VBLLAdapter` (closed-form analytic Variational-Bayesian-last-layer regression predictive; epistemic via the Cholesky L-form `sum((phi @ L)**2)`; regression only), `DUEAdapter` (Deterministic Uncertainty Estimation, van Amersfoort et al. 2021 — wraps a FITTED spectral-normalized / bi-Lipschitz deep-kernel feature extractor + inducing-point SVGP and REUSES `opifex.uncertainty.gp.predict_svgp` for the single-forward-pass predictive over the features; re-tags the SVGP predictive's `method` to `due` and records `num_inducing`; the feature/bi-Lipschitz training is upstream in `opifex.neural.operators.specialized.spectral_normalization`), `SNGPAdapter` (Spectral-normalized Neural Gaussian Process last layer, Liu et al. 2020 — wraps a FITTED fixed random-Fourier-feature map `phi(x)` + last-layer weights + Laplace precision matrix and emits the closed-form regression predictive `mean = phi @ output_weights` with epistemic variance from the Cholesky-solve diagonal `ridge * sum((cholesky(precision)^-1 phi^T)**2)`; REUSES the shared Gaussian-linear-head assembly; the Laplace precision is built by `fit_sngp_precision` (Liu et al. 2020); classification mean-field-logit adjustment is exposed as `sngp_mean_field_logits` but not applied in the regression predict path). Fitted-state pytrees: `DeepEnsembleState`, `SnapshotEnsembleState`, `SWAGState`, `BatchEnsembleState`, `MCDropoutState`, `TestTimeAugmentationState` (static `model_fn` + `augmentations` tuple), `BayesianLastLayerState`, `VBLLState`, `DUEState` (static `feature_fn` + nested fitted `SVGPState`), `SNGPState` (static `feature_fn` + `ridge_penalty` + `observation_noise_variance`; leaves `output_weights` + `precision_matrix`). Capability spec dataclasses: `DistributionAdapterSpec`, `OperatorAdapterSpec`, the FNO operator adapter family (`FNOConformalAdapterSpec`, `FNODeepEnsembleAdapterSpec`, `FNOMCDropoutAdapterSpec`), the DeepONet operator adapter family (`DeepONetConformalAdapterSpec`, `DeepONetDeepEnsembleAdapterSpec`, `DeepONetMCDropoutAdapterSpec`), The concrete diagonal-Laplace adapter (`LaplaceAdapterSpec` + `LaplaceState`) now lives in `opifex.uncertainty.curvature` alongside the curvature kernels it consumes. |
| `opifex.uncertainty.curvature` | Curvature primitives for second-order UQ: `hessian_vector_product`, `ggn_vector_product`, `empirical_fisher_diagonal`, `diagonal_laplace_posterior` + `DiagonalLaplacePosterior`. Diagonal-Laplace adapter: `LaplaceAdapterSpec` + `LaplaceState`. Linearised Neural Operator predictive: `linearized_neural_operator_posterior(model_fn=, laplace_posterior=, x=)` returning a `PredictiveDistribution` whose marginal variance is `diag(J Σ Jᵀ)` for `Σ = diag(1 / precision_diagonal)` (Magnani et al. 2024, arXiv:2406.04317). Pure-JAX; passes `jit` / `vmap` smokes. |
| `opifex.uncertainty.tempering` | Diffusion tempering schedule (Beck & Tronarp+ 2024, arXiv:2402.12231): `DiffusionTemperingSchedule` (Pattern-A frozen-slotted-kw-only dataclass) + `TemperingScheduleType` enum. Anneals `physics_weight` per training epoch via `objective_config_at(epoch=, base_config=)` which rebuilds the `ObjectiveConfig` with `physics_weight = base / σ(epoch)²`. Three shapes: linear, exponential (log-linear), cosine. Pure-JAX; integrates into `RobustPINNOptimizer.compute_loss_components` with no new trainer class. |
| `opifex.uncertainty.gp` | Exact conjugate-Gaussian GP regression (Rasmussen & Williams 2006 Algorithm 2.1): `rbf_kernel(x1, x2, *, lengthscale, output_scale)` (squared-exponential), `fit_exact_gp(*, x_train, y_train, lengthscale, output_scale, noise_std, kernel_fn)` returning `ExactGPState` (Cholesky factor + pre-solved `α`), and `predict_exact_gp(*, state, x_test)` returning a `PredictiveDistribution` whose marginal variance follows the Algorithm-2.1 Cholesky-back-substitution recipe `var = K(X*, X*) - vᵀv` with `v = L \ K(X, X*)`. **Non-conjugate Laplace** (RW06 §3.4 Alg. 3.1): generic `fit_laplace_gp(*, log_likelihood_components_fn, …)` returning `LaplaceGPState` plus `predict_laplace_latent_moments(*, state, x_test)`. Any factorising `(log_lik, ∇log_lik, W, √W)` quadruple plugs in; shipped wrappers cover Bernoulli (binary classification, MacKay probit), Poisson (counts, `exp` link, log-normal predictive), Student-t (robust regression, Fisher-info `W`), and Beta (proportions, logit link, Fisher-info `W`). **Higher-order OAK** (Lu+ 2022 ICML): `orthogonal_additive_kernel(*, base_kernel_fns, max_order, order_variances)` evaluates the full ANOVA decomposition `K = Σ_ℓ σ²_ℓ e_ℓ(k̃_1,…,k̃_D)` in `O(D · max_order)` via Newton-Girard recursion, with `constrained_rbf_kernel(*, input_mean, input_std)` providing the canonical Gaussian-measure-orthogonal base. **Celerite family** (Foreman-Mackey+ 2017 / Foreman-Mackey 2018): `celerite_complex_kernel(*, sine_amplitude, frequency)` for the building-block term `k(τ) = exp(-c τ)[a cos(d τ) + b sin(d τ)]`; the **Real term** ``k(τ) = a exp(-c τ)`` is `matern12_kernel`; arbitrary sums realised via `kernel_sum(*, kernel_fns)`. The underdamped SHO `damped_oscillator_kernel(*, quality_factor)` is one specific Complex-term reparametrisation. **Scalable SHO via state-space Kalman**: `fit_quasisep_sho_gp(*, x_train, y_train, …, quality_factor)` returns `QuasisepGPState`; `predict_quasisep_sho_gp(*, state, x_test)` uses the 2-state SHO SDE + opifex's tested `kalman_filter` / `kalman_smoother` for ``O(n)`` exact fit + predict — coincident with the direct `damped_oscillator_kernel` exact GP up to numerical precision. **Stochastic SVGP for non-Gaussian likelihoods** (Hensman+ 2013/2015): `init_stochastic_svgp_state(*, x_inducing, lengthscale, output_scale, log_likelihood_fn, …)` returns `StochasticSVGPState` in the whitened ``(μ_w, L_w)`` parametrisation; `stochastic_svgp_elbo(*, state, x_batch, y_batch, dataset_size, num_quadrature_points)` runs the minibatched ELBO with a single ``chol(K_zz)`` per call and a closed-form KL with zero ``K_zz`` operations; `predict_stochastic_svgp(*, state, x_test)` returns the closed-form whitened predictive marginals. Built-in `bernoulli_log_likelihood` + `poisson_log_likelihood` per-observation helpers; users can plug in any factorising likelihood via the `log_likelihood_fn` callable. **Natural-gradient updates** (Salimbeni+ 2018): `natural_gradient_step(*, state, x_batch, y_batch, dataset_size, learning_rate, num_quadrature_points)` runs one Fisher-preconditioned step in the whitened-natural-parameter space — 10x-100x faster convergence than Adam on the variational params per Salimbeni+ 2018 §4. **Sparse multi-output SVGP** (Bonilla+ 2007 / Alvarez & Lawrence 2009): `fit_svgp(*, …, kernel_fn=multi_output_icm_kernel(…))` or `fit_svgp(*, …, kernel_fn=multi_output_lcm_kernel(components=…))` plus `predict_svgp(*, state, x_test)` work with the existing Titsias collapsed surface — the per-point ``K_{xx}`` diagonal is computed via ``jax.vmap`` so ICM/LCM task-dependent diagonals are handled transparently. Pure-JAX; passes `jit` smoke. Companion to the user-installed `GPJaxAdapterSpec` / `TinygpAdapterSpec` / `MarkovflowAdapterSpec` / `BayesnewtonAdapterSpec` / `KalmanJaxAdapterSpec` advertisements in `opifex.uncertainty.adapters.gp`. |
| `opifex.uncertainty.likelihoods` | Backend-neutral log-likelihoods: Gaussian, heteroscedastic Gaussian, Laplace, Student-t, mixture. |
| `opifex.uncertainty.priors` | Diagonal-Gaussian log prior. |
| `opifex.uncertainty.losses` | Uncertainty-aware loss functions: `PointwiseQuantileLoss` (pinball loss for UQNO residual-quantile training, Ma et al. 2024, arXiv:2402.01960). |
| `opifex.uncertainty.scientific.domain_metrics` | Domain reliability metrics with the `DomainMetricSummary` value object: PINN (`physics_residual_coverage`, `boundary_condition_coverage`), neural operator (`spectral_coverage`), quantum chemistry (`chemical_accuracy_coverage` — caller-supplied tolerance, no hard-coded default), optimization / L2O (`regret_interval_summary`, `feasibility_coverage`), assimilation (`sensor_reliability_summary` — reduced χ²), parameter inference (`parameter_credible_interval_coverage`). It also provides reliability summaries for the three formerly-deferred surfaces — likelihood-free (`likelihood_free_rank_calibration`, the simulation-based-calibration expected-coverage error over SBC ranks), active learning (`active_learning_acquisition_reliability`, the rank correlation between acquisition score and realized error, reusing calibrax), and PAC-Bayes (`pac_bayes_bound_validity`, certified-bound validity and tightness against a held-out risk) — exposed as the `LIKELIHOOD_FREE_RELIABILITY`, `ACTIVE_LEARNING_RELIABILITY`, `PAC_BAYES_RELIABILITY` `UQCapability` constants. The underlying methods ship in the `opifex.uncertainty.sbi`, `opifex.uncertainty.active` and `opifex.uncertainty.pac_bayes` subpackages (documented below). |
| `opifex.uncertainty.scientific.quantum` | Quantum-chemistry UQ surfaces. Three ensemble-aggregating callables — `EnergyUncertainty(*, method, units="hartree")` (total / per-state energies), `DensityUncertainty(*, grid_axes)` (per-grid-point electron density), `ExchangeCorrelationUncertainty(*, functional_family)` (XC-functional outputs) — each take an ensemble of predictions stacked along axis 0 (shape `(num_members, ...)`) and return a `PredictiveDistribution` with `mean = ensemble.mean(0)` and across-member `variance` reported as both the marginal `variance` and the `epistemic` / `total_uncertainty` decomposition (`aleatoric = 0`), mirroring the deep-ensemble member aggregation via the shared `opifex.uncertainty._predictive.ensemble_predictive` factory (Rule 1 — DRY); metadata records `method`/`units`/`num_members` (energy), `grid_axes` (density), `functional_family` (XC). `ChemicalAccuracyCoverage(*, tolerance_hartree)` returns the empirical fraction `mean(|prediction - reference| <= tolerance_hartree)`; the module constant `CHEMICAL_ACCURACY_HARTREE ≈ 0.0015936` is 1 kcal/mol in Hartree — the conventional quantum-chemistry "chemical accuracy" benchmark (Pople, Rev. Mod. Phys. 71, 1267 (1999)) — and the `ChemicalAccuracyCoverage.chemical_accuracy()` classmethod pins that tolerance. Pure-JAX; `jit` / `grad` / `vmap`-compatible. |
| `opifex.uncertainty.scientific.fields` | Canonical `FieldMetadata` (Pattern A) schema plus field/function-space UQ metrics: `spatial_calibration_error`, `function_space_l2_coverage`, `conservation_law_residual_summary`, `residual_uncertainty_alignment`. `FieldMetadata` is the canonical home referenced by `opifex.uncertainty.conformal.fields.FieldSplitConformalRegressor`. |
| `opifex.uncertainty.reports` | `UQReliabilityReport` — Pattern-B aggregated report carrying optional metric leaves from every UQ subsystem (calibration, conformal, forecasting, OOD, selective). `validate()` requires at least one populated metric; `to_dict()` returns a deterministic JSON-compatible payload. Failed exchangeability / shift / OOD warnings propagate verbatim into `metadata["assumption_warnings"]` and `metadata["assumption_status"]`. Data class + serializer only — never an evaluator. |
| `opifex.uncertainty.monitoring` | `MonitoringInputs` (Pattern A provenance container) + `build_reliability_report(inputs=, ...metrics)` builder that assembles a validated `UQReliabilityReport` from already-computed metrics. Validates the payload before returning so half-populated reports never propagate silently. |
| `opifex.uncertainty.selective` | Selective prediction abstention: `abstention_decision(confidences, threshold)` returns an `AbstentionDecision` value object with named `accepted_mask` / `rejected_mask` + metadata (Geifman & El-Yaniv 2017, arXiv:1705.08500). Selective-risk metrics (`risk_coverage_curve`, `area_under_risk_coverage`, `excess_aurc`) live in `calibrax.metrics.functional`. |
| `opifex.uncertainty.ood` | Out-of-distribution detection scores and residual-shift diagnostics: `max_softmax_probability` (Hendrycks & Gimpel 2017, arXiv:1610.02136), `fpr95`, `ShiftReport` + `residual_shift_diagnostic` (reuses `opifex.uncertainty.conformal.ks_two_sample_pvalue`; the verdict is a traced array, rendered for a reader by `shift_status`). AUROC / AUPRC are NOT re-exported — import directly from `calibrax.metrics.functional.classification.{roc_auc, average_precision}`. Predictive entropy / mutual information OOD signals live in `calibrax.metrics.functional.uncertainty`. |
| `opifex.uncertainty.calibration` | Calibrator: `TemperatureScaling` + `TemperatureScalingState` (Guo et al. 2017) with `nll_loss_at_temperature`. The metric names (`gaussian_nll`, `picp`, `mpiw`, `regression_calibration_error`, `brier_score`, `expected_calibration_error`, `pinball_loss`) are deprecated keyword wrappers over `calibrax.metrics.functional.{uncertainty,calibration,regression}`, removed in 0.2.3. |
| `opifex.uncertainty.conformal` | Conformal prediction subsystem. Score helpers: `absolute_residual_score` (Lei et al. 2018), `cqr_score` (Romano, Patterson, Candes 2019, arXiv:1905.03222), `signed_lower_residual_score`, `effective_sample_size`, `ipcw_conformal_quantile`, `conformal_quantile` (finite-sample `ceil((n+1)(1-α))/n` rank, `+inf` when that rank exceeds the sample), `minimum_calibration_size` (`ceil(1/α) - 1`, the smallest `n` that attains `1-α`). Regression calibrators: `SplitConformalRegressor` + `SplitConformalState`, `ConformalizedQuantileRegressor` + `CQRState`, `GroupedSplitConformalRegressor` + `GroupedSplitConformalState`, `GroupedConformalizedQuantileRegressor` + `GroupedCQRState`, `CensoredSplitConformalRegressor` + `CensoredConformalState` (Candès et al. 2023; Sesia & Svetnik 2025) (return `PredictionInterval`). Classification scores and calibrator: `lac_score` (Sadinle et al. 2019), `aps_score` (Romano et al. 2020), `raps_score` (Angelopoulos et al. 2021, arXiv:2009.14193), `aps_prediction_set`, `LACConformalClassifier` + `LACConformalState` (return `PredictionSet`). Cross-conformal / weighted / feedback covariate shift: `jackknife_plus_intervals`, `cv_plus_intervals`, `cv_plus_cqr_intervals`, `CrossConformalizedQuantileRegressor` + `CrossCQRState` (Barber et al. 2021 arXiv:1905.02928), `weighted_conformal_quantile`, `weighted_split_conformal_intervals` (Tibshirani et al. 2019 arXiv:1904.06019), `feedback_covariate_shift_weights`, `feedback_covariate_shift_intervals` (Fannjiang et al. 2022, PNAS 10.1073/pnas.2204569119). Time-series: `EnbPIState` + `enbpi_update`/`enbpi_predict` (Xu & Xie 2021 arXiv:2010.09107), `AdaptiveConformalState` + `aci_update`/`aci_metadata` (Gibbs & Candès 2021 arXiv:2106.00170), `ConformalPIDState` + `conformal_pid_init`/`conformal_pid_update`/`conformal_pid_predict` (Angelopoulos, Candès & Tibshirani 2023 arXiv:2307.16895), `DtACIState` + `dtaci_init`/`dtaci_update` (Gibbs & Candès 2024 JMLR 25(162)). Field/function-space: `field_l2_score`, `field_linf_score`, `field_h1_score`, `FieldSplitConformalRegressor` + `FieldSplitConformalState` with explicit norm over spatial axes. Risk control: `RiskControlConfig` (Pattern A), `RiskControllerState` (Pattern B), `hoeffding_upper_bound`, `select_threshold_rcps` (`bound="hoeffding" | "hoeffding_bentkus" | "wsr"`), `select_threshold_crc`, `bootstrap_threshold_ci` — RCPS / CRC / Learn-then-Test threshold selection (Bates et al. 2021 arXiv:2101.02703, Angelopoulos et al. 2022 arXiv:2110.01052, Angelopoulos et al. 2024 arXiv:2208.02814) with `calibrax.statistics.bootstrap_interval` of the mean for CI reporting (`bootstrap_threshold_ci(samples=..., key=...)`; `key` is a single `jax.Array` PRNG key). Group guards: `GroupSizes`, `UnderfilledGroupError`, `UncalibratedGroupError`, `measure_group_sizes`, `require_calibratable_groups`, `require_calibrated_groups`. Exchangeability diagnostic: `check_exchangeability`, `ks_two_sample_pvalue`, `ExchangeabilityReport` (Vovk et al. 2005 §2.4). `conformal_quantile` selects the exact `ceil((n+1)(1-α))`-th smallest order statistic (`inverted_cdf` rule; Lei et al. 2018; Angelopoulos & Bates 2021, arXiv:2107.07511). |

## Trainable Bayesian Layers

### `BayesianLinear`

Variational diagonal-Gaussian dense layer; weights and bias each carry a
`(mean, log-variance)` posterior. Sampling uses the reparameterization trick
and requires caller-owned RNG ownership at call time.

```python
import jax.numpy as jnp
from flax import nnx
from opifex.uncertainty import BayesianLinear

layer = BayesianLinear(in_features=4, out_features=3, prior_std=1.0, rngs=nnx.Rngs(0))

# Posterior-mean mode (no sampling). Mode resolution follows the
# canonical ``nnx.Dropout`` convention: per-call ``deterministic``
# overrides ``self.deterministic`` set by the NNX inference toggle.
x = jnp.ones((2, 4))
mean_output = layer(x, deterministic=True)

# Stochastic mode — caller owns the RNG (advances the ``sample`` stream)
rngs = nnx.Rngs(sample=42)
sample = layer(x, deterministic=False, rngs=rngs)
also_sample = layer(x, deterministic=False, rngs=rngs)  # different (stream advanced)

# Identical seeded bundles reproduce identical draws
deterministic_a = layer(x, deterministic=False, rngs=nnx.Rngs(sample=7))
deterministic_b = layer(x, deterministic=False, rngs=nnx.Rngs(sample=7))  # same (same seed)

# KL divergence — used by the shared `loss_components` / `negative_elbo`
# objectives on modules built atop these layers (e.g. ProbabilisticPINN,
# UncertaintyQuantificationNeuralOperator). Prefer those built-in
# objectives over assembling ``data_loss + kl_weight * kl`` by hand.
kl = layer.kl_divergence()  # scalar; sums weight + bias KLs
```

### `BayesianSpectralConvolution`

Variational Fourier-spectral convolution with complex Gaussian weights (1D
and 2D modes). Implements the canonical Zongyi Li FNO spectral block
(Li et al. 2021, `arXiv:2010.08895`) with diagonal-Gaussian posteriors over
the complex weights:

* 1D — one weight tensor of shape `(out, in, modes[0])`.
* 2D — two weight tensors of shape `(out, in, modes[0], modes[1] // 2 + 1)`
  covering positive and negative H-axis low-frequency bands respectively.

Same RNG-safety contract as `BayesianLinear`.

```python
import jax.numpy as jnp
from flax import nnx
from opifex.uncertainty import BayesianSpectralConvolution

# 2D spectral conv (Fourier neural operator-style block)
layer = BayesianSpectralConvolution(
    in_channels=2, out_channels=3, modes=(8, 8), prior_std=1.0, rngs=nnx.Rngs(0)
)

# Input: (batch, in_channels, height, width)
x = jnp.ones((1, 2, 32, 32))
mean_output = layer(x, deterministic=True)   # (1, 3, 32, 32)
sample = layer(x, deterministic=False, rngs=nnx.Rngs(sample=0))

# KL over real + imaginary Fourier weights
kl = layer.kl_divergence()
```

## Inference Backends

### `BackendRouter`

Selects the highest-priority available backend for a given family
(`"flow"` / `"sampler"` / `"distribution"`) using **Artifex-first**
resolution order. Optional backends remain available by name but raise
`ImportError` on instantiation when their package is not installed.

```python
from opifex.uncertainty import BackendRouter

router = BackendRouter()
sampler_spec = router.resolve("sampler")               # default = BlackJAX
flow_spec = router.resolve("flow")                     # default = Artifex RealNVP
dist_spec = router.resolve("distribution")             # default = Artifex Distribution
print(sampler_spec.name, flow_spec.name, dist_spec.name)
```

Listing all registered specs for a family:

```python
from opifex.uncertainty import BackendRouter

router = BackendRouter()
for spec in router.available("sampler"):
    status = "installed" if spec.probe() else "needs install"
    print(f"  {spec.name} ({spec.source_package}) — {status}")
```

### `BlackJAXBackend`

Thin adapter over Artifex's BlackJAX HMC / NUTS / MALA samplers conforming
to `InferenceBackendProtocol`. Supports `method` in
`{"hmc", "nuts", "mala"}`; other sampler families raise
`UnsupportedBackendError`.

```python
import jax.numpy as jnp
from flax import nnx
from opifex.uncertainty import BlackJAXBackend


def log_density(theta):
    return -0.5 * jnp.sum(theta * theta)


backend = BlackJAXBackend(
    target_log_prob=log_density,
    init_state=jnp.zeros(10),
    n_samples=1000,
    n_burnin=500,
    method="nuts",
    step_size=0.1,
)
result = backend.fit(log_density, rngs=nnx.Rngs(sample=0))
samples = result.sampler_state             # (n_samples, ...)
diagnostics = result.diagnostics           # BackendDiagnostics

# Convert posterior samples into a predictive distribution.
predictive = backend.predict_distribution(jnp.zeros((4, 10)), rngs=nnx.Rngs(sample=1))
```

## Distribution Adapters

```python
from opifex.uncertainty import from_distribution
from artifex.generative_models.core.distributions.continuous import Normal
from flax import nnx

# Wrap an Artifex distribution.
dist = Normal(loc=jnp.zeros(3), scale=jnp.ones(3))
predictive = from_distribution(dist)       # PredictiveDistribution

# Distrax-like objects (anything exposing sample/log_prob/mean/variance) are
# accepted as a secondary fallback.
```

`from_distribution` resolves Artifex `Distribution` first, then falls back
to Distrax-like objects. Unsupported objects raise `TypeError`.

## Predictive Value Objects

```python
import jax.numpy as jnp
from opifex.uncertainty import (
    PredictiveDistribution,
    PredictionInterval,
    PredictionSet,
    PredictiveMode,
)

mean = jnp.zeros((4,))
variance = jnp.ones((4,))
pd = PredictiveDistribution(mean=mean, variance=variance)
std = pd.std()  # sqrt(variance)
```

`PredictiveDistribution` is a JAX pytree (round-trips through `jit` / `vmap`)
with optional `samples`, `covariance`, `epistemic`, `aleatoric`,
`total_uncertainty`, `quantiles`, `interval`, and `prediction_set` fields, plus
tuple-of-pairs `metadata`.

### `SolutionDistribution` (solver-side, per-field)

```python
import jax.numpy as jnp
from opifex.uncertainty.scientific import SolutionDistribution

sd = SolutionDistribution(
    mean={"u": jnp.zeros((64,)), "p": jnp.ones((64,))},
    epistemic={"u": jnp.full((64,), 0.1), "p": jnp.full((64,), 0.2)},
    aleatoric={"u": jnp.full((64,), 0.3), "p": jnp.full((64,), 0.4)},
    total_uncertainty={"u": jnp.full((64,), 0.4), "p": jnp.full((64,), 0.6)},
    metadata=(
        ("uncertainty_sources", ("numerical", "parameter")),
        ("spatial_axes", (0,)),
        ("function_space_norm", "L2"),
        ("covariance_form", "diag"),
    ),
)
sd.validate()  # public preflight; never called during pytree unflatten

# Project a single field back onto the canonical PredictiveDistribution
# contract so downstream calibration / conformal code consumes either
# container without solver-specific awareness.
pd_u = sd.as_predictive_distribution("u")
```

`SolutionDistribution` is the multi-field solver counterpart of
`PredictiveDistribution`. Every uncertainty leaf (`samples`, `variance`,
`covariance`, `epistemic`, `aleatoric`, `total_uncertainty`) is a
`dict[str, jax.Array]` keyed by field name; `metadata` is static aux_data and
must declare a tuple-of-strings `uncertainty_sources` drawn from
``{"numerical", "parameter", "observation", "model_discrepancy", "ensemble",
"calibration"}``. The same `_VARIANCE_RTOL` / `_VARIANCE_ATOL` tolerances as
`PredictiveDistribution` apply to per-field variance additivity, so a
`SolutionDistribution` round-tripped through `as_predictive_distribution(field)`
does not flap downstream additivity checks.

### `aggregate_solver_solutions` (solver-side Monte-Carlo / ensemble aggregation)

The caller writes the replay or ensemble loop and passes the solutions. Here the diffusivity
of an advection-diffusion problem is uncertain, log-normal about 0.05, and each replay is one
exact solve:

```python
import jax
import jax.numpy as jnp

from opifex.core.solver import Solution
from substrax.solver import Status
from opifex.physics.spectral import solve_advection_diffusion_exact
from opifex.uncertainty.scientific import aggregate_solver_solutions

grid = jnp.arange(32) / 32
u0 = jnp.exp(-((grid[:, None] - 0.5) ** 2 + (grid[None, :] - 0.5) ** 2) / 0.01)
velocity = jnp.asarray([0.3, 0.0])
diffusivities = 0.05 * jnp.exp(0.3 * jax.random.normal(jax.random.key(0), (16,)))


def replay(diffusivity: jax.Array) -> Solution:
    u = solve_advection_diffusion_exact(u0, diffusivity, velocity, time_final=0.5)
    return Solution(fields={"u": u}, metrics={}, status=jnp.asarray(Status.SUCCESS, jnp.int32))


out = aggregate_solver_solutions(
    [replay(d) for d in diffusivities],
    quantiles=(0.05, 0.95),
    metadata=(("method", "monte_carlo_empirical"),),
)
mean_field_u = out.fields["u"]
band_lower = out.auxiliary_data["uq"]["quantiles"][0.05]["u"]
band_upper = out.auxiliary_data["uq"]["quantiles"][0.95]["u"]
```

It stacks each field across the sequence, reports the mean in `Solution.fields`, and stores
the UQ payload (samples, ddof=1 variance, the requested quantile bands, metadata) under
`auxiliary_data["uq"]`. Deep ensembles, stochastic replays and empirical intervals all reduce
to this one call.

### `summarize_stacked_sample_solution` (stacked-sample aggregation)

When one solve already returns its samples stacked along an axis -- a batched solve, or a
generative model's draws -- summarise them in place:

```python
from opifex.uncertainty.scientific import summarize_stacked_sample_solution

stacked = jax.vmap(
    lambda d: solve_advection_diffusion_exact(u0, d, velocity, time_final=0.5)
)(diffusivities)                                   # (16, 32, 32)
raw = Solution(fields={"u": stacked}, metrics={}, status=jnp.asarray(Status.SUCCESS, jnp.int32))
out = summarize_stacked_sample_solution(raw, quantiles=(0.05, 0.95))
```

It aggregates along the sample axis without overwriting the underlying batch. Scalar fields
pass through unchanged; non-scalar fields land in `auxiliary_data["uq"]["samples"]` and their
mean in `Solution.fields[key]`.

## Objectives

```python
import jax.numpy as jnp
from flax import nnx
from opifex.uncertainty import (
    BayesianLinear,
    ObjectiveConfig,
    UQLossComponents,
)

config = ObjectiveConfig(
    kl_weight=1.0,
    dataset_size=1000,
    physics_weight=1.0,
    data_weight=1.0,
    boundary_weight=1.0,
    initial_condition_weight=1.0,
    regularization_weight=1.0,
    calibration_weight=1.0,
    conformal_weight=1.0,
    pac_bayes_weight=1.0,
)

# Stand-in loss tensors from your training step.
data_loss = jnp.array(0.5)
physics_loss = jnp.array(0.3)
layer = BayesianLinear(in_features=4, out_features=3, rngs=nnx.Rngs(0))

components = UQLossComponents.from_components(
    config=config,
    data=data_loss,
    physics_residual=physics_loss,
    kl=layer.kl_divergence(),
)

scalar_for_optimizer = components.total
```

## Canonical KL helper

```python
import jax.numpy as jnp
from opifex.uncertainty.kernels.bayesian import diagonal_gaussian_kl

mean = jnp.zeros(4)
logvar = jnp.zeros(4)

# Standard N(0, 1) prior delegates to Artifex gaussian_kl_divergence:
kl = diagonal_gaussian_kl(mean, logvar, prior_mean=0.0, prior_std=1.0)

# Parametric (prior_mean, prior_std) extension is provided by Opifex:
kl_parametric = diagonal_gaussian_kl(mean, logvar, prior_mean=2.0, prior_std=3.0)
```

## Capability Catalogue

Each package declares what it offers for uncertainty quantification as a constant table of
`UQCapability` records (`opifex.core.capabilities`). `opifex.capabilities.UQ_CAPABILITIES`
collects every table into one read-only mapping; nothing registers at import time, and a
name declared twice is refused when the catalogue is built.

```python
from opifex.capabilities import UQ_CAPABILITIES, assemble, require_uq_capability
from opifex.core.capabilities import DefaultStrategy, UQCapability

uqno = require_uq_capability("UQNO")          # a declaration opifex ships
assert uqno.default_strategy is DefaultStrategy.BAYESIAN

bayesian = sorted(name for name, cap in UQ_CAPABILITIES.items() if cap.native_bayesian)

# Your own declarations, checked the same way before you publish them:
mine = assemble(
    {"model:MyModel": UQCapability(default_strategy=DefaultStrategy.BAYESIAN,
                                   native_bayesian=True, source_package="mypackage")},
)
assert mine["model:MyModel"].native_bayesian
```

## Protocols

The structural-typing protocols in `opifex.uncertainty.protocols` describe
what a model surface must offer to interoperate with the rest of the UQ
platform. None of them require inheritance — any class that exposes the
named methods passes ``isinstance(model, Protocol)`` via
``@runtime_checkable``.

```python
from opifex.uncertainty.protocols import (
    UncertaintyAwareModule,
    VariationalModule,
    UncertaintyEstimator,
    Calibrator,
    Conformalizer,
)
```

* `UncertaintyAwareModule` — exposes ``predict_distribution(x, *, rngs)
  -> PredictiveDistribution``; the minimum every UQ-aware model must
  implement so calibration / conformal code can drive it generically.
* `VariationalModule` — extends `UncertaintyAwareModule` with
  ``loss_components(batch, *, rngs, objective) -> UQLossComponents``,
  ``negative_elbo(batch, *, rngs, objective) -> UQLossComponents`` and
  ``kl_divergence() -> jax.Array``. Used by Bayesian layers and
  `ProbabilisticPINN`.
* `UncertaintyEstimator` — produces uncertainty arrays from raw
  predictions / ensemble outputs.
* `Calibrator` — exposes the ``fit(...) / predict(...) / with_state(...)``
  triple used by calibration tools (`TemperatureScaling`, …).
* `Conformalizer` — exposes the same triple shape but the predict
  output is a `PredictionInterval` or `PredictionSet`. Implemented by
  every class under `opifex.uncertainty.conformal`.

## Inference-Backend and Distribution-Adapter Specs

```python
from opifex.uncertainty.inference_backends import (
    InferenceBackendProtocol,
    InferenceBackendSpec,
    BackendResult,
    BackendDiagnostics,
    UnsupportedBackendError,
)
from opifex.uncertainty.adapters import (
    DistributionAdapterProtocol,
    DistributionAdapterSpec,
    ModelUncertaintyAdapterProtocol,
)
```

* `InferenceBackendProtocol` — ``fit(...) -> BackendResult`` plus
  ``posterior_predictive(...) -> PredictiveDistribution`` and
  ``predict_distribution(...) -> PredictiveDistribution``. Implemented
  by `BlackJAXBackend`; optional NumPyro / Bayeux / FlowJAX backends
  follow the same shape.
* `BackendResult` carries the raw sampler / fitted-state object
  unchanged (for example, posterior samples from Artifex's BlackJAX samplers) so callers can inspect it.
* `BackendDiagnostics` — Pattern-B `flax.struct.dataclass(slots=True,
  kw_only=True)` with `ess`, `r_hat`, `acceptance_rate`, `divergences`,
  `step_size`, `tree_depth` leaves (all optional). Survives
  ``flax.struct.replace()`` and pytree round-tripping.
* `InferenceBackendSpec` — frozen capability declaration with
  ``sampler_names: tuple[str, ...]``. The router walks the tuple
  left-to-right and selects the first installed backend.
* `DistributionAdapterProtocol` and `DistributionAdapterSpec` — wrap
  backend distribution objects (Artifex `Distribution`, Distrax-like)
  into the canonical `PredictiveDistribution` value object via
  `from_distribution(...)`.
* `ModelUncertaintyAdapterProtocol` — wraps deterministic /
  ensemble / dropout / Laplace-style models. The concrete adapters live
  in `opifex.uncertainty.adapters.{model,ensemble,operators}` and
  `opifex.uncertainty.curvature` (concrete `LaplaceAdapterSpec`); the
  remaining deferred operator spec classes (`FNOConformalAdapterSpec`,
  etc.) raise actionable `NotImplementedError` from `.wrap()` until the
  backend lands.

## Model UQ Adapters

```python
from opifex.uncertainty.adapters import (
    ModelUncertaintyAdapter,
    DeepEnsembleAdapter,
    SnapshotEnsembleAdapter,
    SWAGAdapter,
    BatchEnsembleAdapter,
    MCDropoutAdapter,
    DeepEnsembleState,
    SnapshotEnsembleState,
    SWAGState,
    BatchEnsembleState,
    MCDropoutState,
)
```

* `ModelUncertaintyAdapter` — wraps a single deterministic callable.
  Rejects any non-`DefaultStrategy.DETERMINISTIC` capability claim so a
  raw point estimator cannot silently advertise epistemic uncertainty.
* `DeepEnsembleAdapter` — aggregates mean / variance over a fixed
  member tuple (`DeepEnsembleState`).
* `SnapshotEnsembleAdapter` — averages cyclic-LR snapshots of a single
  training run (`SnapshotEnsembleState`; Huang et al. ICLR 2017).
* `SWAGAdapter` — samples weights from the low-rank-plus-diagonal SWAG
  Gaussian `N(θ_SWA, ½(Σ_diag + Σ_lowrank))`, forwards each draw, and
  aggregates predictive mean / variance (`SWAGState`; caller-owned
  `nnx.Rngs` at predict time; Maddox et al. NeurIPS 2019).
* `BatchEnsembleAdapter` — forwards over `M` rank-1 fast-weight members
  `y_m = ((x ∘ r_m) W) ∘ s_m` of a shared kernel (`BatchEnsembleState`;
  Wen et al. ICLR 2020).
* `MCDropoutAdapter` — caller-owned `nnx.Rngs` at predict time;
  deterministic at `mode="deterministic"`, stochastic at
  `mode="bayesian"`.

The neural-operator family ships parallel specs in
`opifex.uncertainty.adapters.operators` (`OperatorAdapterSpec`,
`FNOConformalAdapterSpec`, `FNODeepEnsembleAdapterSpec`,
`FNOMCDropoutAdapterSpec`, `DeepONetConformalAdapterSpec`, …) that
declare operator-family axes (`spatial_axes`, `spectral_axes`),
supported metrics, and required capabilities.

## Likelihoods

```python
import jax.numpy as jnp
from opifex.uncertainty.likelihoods import (
    gaussian_log_likelihood,
    heteroscedastic_gaussian_log_likelihood,
    laplace_log_likelihood,
    student_t_log_likelihood,
    mixture_log_likelihood,
    LikelihoodSpec,
)

ll = gaussian_log_likelihood(jnp.zeros((10,)), mean=jnp.zeros((10,)), scale=jnp.asarray(1.0))
```

Each helper returns the per-sample log-likelihood as a `jax.Array`. The
heteroscedastic Gaussian takes a per-sample `scale` array; Student-t
takes a `df` parameter; the mixture form takes ``(weights, means,
scales)`` triplets and returns the log-sum-exp likelihood. `LikelihoodSpec`
is the Pattern-A frozen-dataclass capability container that registers a
likelihood family with the UQ registry.

## Priors

```python
import jax.numpy as jnp
from opifex.uncertainty.priors import diagonal_gaussian_log_prior, PriorSpec

log_prior = diagonal_gaussian_log_prior(jnp.zeros((4,)), prior_mean=0.0, prior_std=1.0)
```

`diagonal_gaussian_log_prior` returns the sum-over-features log-prior
under a diagonal-Gaussian `N(prior_mean, prior_std² I)`. `PriorSpec`
records the prior family (`name`, `family`, `parameter_names`) for the
registry, mirroring `LikelihoodSpec`.

## Physics-Informed Priors

`opifex.uncertainty.priors_physics` exposes five NNX-based prior
modules for physics-aware Bayesian modelling:

* `PhysicsInformedPriors` — hard-constraint projector with
  conservation-law and boundary-condition application.
* `ConservationLawPriors` — uncertainty modifier that inflates
  uncertainty based on per-law violation magnitude.
* `DomainSpecificPriors` — domain-tailored parameter ranges and
  distribution families (quantum chemistry, fluid dynamics, …).
* `HierarchicalBayesianFramework` — multi-level uncertainty
  propagation across hierarchy levels (`multiplicative` or
  `additive` modes).
* `PhysicsAwareUncertaintyPropagation` — confidence adjustment under
  physics-constraint violations.

Each module follows the canonical NNX convention: parameters declared
as `nnx.Param`, indexed with `[...]` (not the deprecated `.value`
property), pure-array methods trace under `jax.jit` / `jax.grad`.

## Probabilistic-numerics and linear algebra

Matrix-free estimators and decompositions backing scalable Bayesian inference.

::: opifex.uncertainty.linalg

::: opifex.uncertainty.quadrature

## Gaussian processes and state-space models

::: opifex.uncertainty.gp

::: opifex.uncertainty.statespace

::: opifex.uncertainty.markov

::: opifex.uncertainty.assimilation

::: opifex.uncertainty.multi_fidelity

## Inference, sensitivity, and decision-making

::: opifex.uncertainty.sbi

::: opifex.uncertainty.sensitivity

::: opifex.uncertainty.active

::: opifex.uncertainty.pac_bayes

## Aggregation, reliability, and surrogates

::: opifex.uncertainty.aggregators

::: opifex.uncertainty.reliability

::: opifex.uncertainty.surrogate
