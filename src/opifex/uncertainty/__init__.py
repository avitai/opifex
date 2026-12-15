"""Authoritative Opifex uncertainty-quantification platform.

Core contracts:

* :mod:`opifex.uncertainty.types` — predictive-distribution / prediction-set /
  prediction-interval value objects, plus the :class:`PredictiveMode` enum.
* :mod:`opifex.uncertainty.objectives` — :class:`ObjectiveConfig` and
  :class:`UQLossComponents`; ``scale_kl`` helper.
* :mod:`opifex.uncertainty.kernels` — pure JAX Bayesian-kernel helpers
  (``diagonal_gaussian_kl`` delegates to Artifex for N(0,1) prior;
  ``sample_diagonal_gaussian``).
* :mod:`opifex.uncertainty.protocols` — structural UQ-aware module / variational
  / calibrator / conformalizer / estimator protocols.
* :mod:`opifex.uncertainty.inference_backends` — backend protocol + base
  result / spec / diagnostics containers.
* :mod:`opifex.uncertainty.adapters` — distribution / model-uncertainty adapter
  protocols + capability specs.
* :mod:`opifex.uncertainty.likelihoods` — backend-neutral Gaussian /
  heteroscedastic-Gaussian / Laplace / Student-t / mixture log-likelihood
  helpers, plus :class:`LikelihoodSpec`.
* :mod:`opifex.uncertainty.priors` — diagonal-Gaussian prior log density,
  plus :class:`PriorSpec`.

Additional sub-packages cover ``calibration``, ``conformal``, ``ood``,
``selective``, ``scientific``, ``assimilation``,
``sensitivity``, ``reliability``, ``surrogate``, ``monitoring``, ``pac_bayes``,
``sbi``, and ``active``.
"""

from opifex.uncertainty.adapters import (
    BatchEnsembleAdapter,
    BatchEnsembleState,
    BayesianLastLayerAdapter,
    BayesianLastLayerState,
    DeepEnsembleAdapter,
    DeepEnsembleState,
    DeepONetConformalAdapterSpec,
    DeepONetDeepEnsembleAdapterSpec,
    DeepONetMCDropoutAdapterSpec,
    DistributionAdapterProtocol,
    DistributionAdapterSpec,
    DUEAdapter,
    DUEState,
    EvidentialAdapter,
    FNOConformalAdapterSpec,
    FNODeepEnsembleAdapterSpec,
    FNOMCDropoutAdapterSpec,
    MCDropoutAdapter,
    MCDropoutState,
    ModelUncertaintyAdapter,
    ModelUncertaintyAdapterProtocol,
    OperatorAdapterSpec,
    SnapshotEnsembleAdapter,
    SnapshotEnsembleState,
    SNGPAdapter,
    SNGPState,
    SWAGAdapter,
    SWAGState,
    TestTimeAugmentationAdapter,
    TestTimeAugmentationState,
    VBLLAdapter,
    VBLLState,
)
from opifex.uncertainty.curvature import (
    LaplaceAdapterSpec,
    LaplaceState,
)
from opifex.uncertainty.distributions import (
    ArtifexDistributionAdapter,
    correlated_difference_predictive,
    DistrAxAdapter,
    from_distribution,
    linear_contrast_predictive,
)
from opifex.uncertainty.evidential import (
    aleatoric_variance,
    epistemic_variance,
    evidential_nll,
    nig_to_predictive_distribution,
    NIGParams,
    positive_evidential_params,
)
from opifex.uncertainty.inference_backends import (
    ARTIFEX_FLOW_SPECS,
    BackendDiagnostics,
    BackendResult,
    BackendRouter,
    BlackJAXBackend,
    DISTRIBUTION_SPECS,
    InferenceBackendProtocol,
    InferenceBackendSpec,
    OPTIONAL_FLOW_SPECS,
    OPTIONAL_SAMPLER_SPECS,
    OptionalBackendSpec,
    UnsupportedBackendError,
)
from opifex.uncertainty.kernels.bayesian import (
    diagonal_gaussian_kl,
    sample_diagonal_gaussian,
)
from opifex.uncertainty.layers import (
    BayesianLinear,
    BayesianSpectralConvolution,
    HeteroscedasticHead,
    QuantileHead,
)
from opifex.uncertainty.likelihoods import (
    beta_nll,
    censored_gaussian_log_likelihood,
    gaussian_log_likelihood,
    heteroscedastic_gaussian_log_likelihood,
    laplace_log_likelihood,
    LIKELIHOOD_CAPABILITIES,
    LikelihoodSpec,
    mixture_log_likelihood,
    satisficing_censored_deficit,
    satisficing_censored_loss,
    student_t_log_likelihood,
    tobit_nll,
)
from opifex.uncertainty.objectives import (
    ObjectiveConfig,
    scale_kl,
    UQLossComponents,
)
from opifex.uncertainty.priors import (
    diagonal_gaussian_log_prior,
    PriorSpec,
)
from opifex.uncertainty.propagation import (
    BoxSamplingKind,
    NonlinearPropagationResult,
    propagate_box_intervals,
    propagate_joint_samples,
)
from opifex.uncertainty.protocols import (
    Calibrator,
    Conformalizer,
    UncertaintyAwareModule,
    UncertaintyEstimator,
    VariationalModule,
)
from opifex.uncertainty.tempering import (
    DiffusionTemperingSchedule,
    TemperingScheduleType,
)
from opifex.uncertainty.types import (
    PredictionInterval,
    PredictionSet,
    PredictiveDistribution,
    PredictiveMode,
)


__all__ = [
    "ARTIFEX_FLOW_SPECS",
    "DISTRIBUTION_SPECS",
    "LIKELIHOOD_CAPABILITIES",
    "OPTIONAL_FLOW_SPECS",
    "OPTIONAL_SAMPLER_SPECS",
    "ArtifexDistributionAdapter",
    "BackendDiagnostics",
    "BackendResult",
    "BackendRouter",
    "BatchEnsembleAdapter",
    "BatchEnsembleState",
    "BayesianLastLayerAdapter",
    "BayesianLastLayerState",
    "BayesianLinear",
    "BayesianSpectralConvolution",
    "BlackJAXBackend",
    "BoxSamplingKind",
    "Calibrator",
    "Conformalizer",
    "DUEAdapter",
    "DUEState",
    "DeepEnsembleAdapter",
    "DeepEnsembleState",
    "DeepONetConformalAdapterSpec",
    "DeepONetDeepEnsembleAdapterSpec",
    "DeepONetMCDropoutAdapterSpec",
    "DiffusionTemperingSchedule",
    "DistrAxAdapter",
    "DistributionAdapterProtocol",
    "DistributionAdapterSpec",
    "EvidentialAdapter",
    "FNOConformalAdapterSpec",
    "FNODeepEnsembleAdapterSpec",
    "FNOMCDropoutAdapterSpec",
    "HeteroscedasticHead",
    "InferenceBackendProtocol",
    "InferenceBackendSpec",
    "LaplaceAdapterSpec",
    "LaplaceState",
    "LikelihoodSpec",
    "MCDropoutAdapter",
    "MCDropoutState",
    "ModelUncertaintyAdapter",
    "ModelUncertaintyAdapterProtocol",
    "NIGParams",
    "NonlinearPropagationResult",
    "ObjectiveConfig",
    "OperatorAdapterSpec",
    "OptionalBackendSpec",
    "PredictionInterval",
    "PredictionSet",
    "PredictiveDistribution",
    "PredictiveMode",
    "PriorSpec",
    "QuantileHead",
    "SNGPAdapter",
    "SNGPState",
    "SWAGAdapter",
    "SWAGState",
    "SnapshotEnsembleAdapter",
    "SnapshotEnsembleState",
    "TemperingScheduleType",
    "TestTimeAugmentationAdapter",
    "TestTimeAugmentationState",
    "UQLossComponents",
    "UncertaintyAwareModule",
    "UncertaintyEstimator",
    "UnsupportedBackendError",
    "VBLLAdapter",
    "VBLLState",
    "VariationalModule",
    "aleatoric_variance",
    "beta_nll",
    "censored_gaussian_log_likelihood",
    "correlated_difference_predictive",
    "diagonal_gaussian_kl",
    "diagonal_gaussian_log_prior",
    "epistemic_variance",
    "evidential_nll",
    "from_distribution",
    "gaussian_log_likelihood",
    "heteroscedastic_gaussian_log_likelihood",
    "laplace_log_likelihood",
    "linear_contrast_predictive",
    "mixture_log_likelihood",
    "nig_to_predictive_distribution",
    "positive_evidential_params",
    "propagate_box_intervals",
    "propagate_joint_samples",
    "sample_diagonal_gaussian",
    "satisficing_censored_deficit",
    "satisficing_censored_loss",
    "scale_kl",
    "student_t_log_likelihood",
    "tobit_nll",
]
