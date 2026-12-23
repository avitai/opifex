r"""Direct-evaluation GP kernels — RBF + Matern12/32/52 + ICM.

These kernels return the dense Gram matrix ``K(X_1, X_2)`` and are
consumed by the exact-GP fit/predict driver in
:mod:`opifex.uncertainty.gp.exact`. They are **distinct** from the
SDE-state-space matern kernels in
:mod:`opifex.uncertainty.statespace.kernels` which return the
``(F, L, Q_c, H, P_∞)`` quadruple required by the Kalman filter.

Kernel signatures
-----------------

All kernels follow the common signature

.. code-block:: python

    kernel(x1: jax.Array, x2: jax.Array, *, lengthscale: PositiveScalar,
           output_scale: PositiveScalar) -> jax.Array

returning a ``(n, m)`` Gram matrix for inputs ``(n, d)`` and
``(m, d)``. The ``kernel_fn`` parameter on
:func:`opifex.uncertainty.gp.fit_exact_gp` accepts any callable with
this shape; the ICM wrapper produced by
:func:`multi_output_icm_kernel` matches it exactly.

References:
----------
* Rasmussen, C. E., Williams, C. K. I. 2006 — *Gaussian Processes for
  Machine Learning*, MIT Press; §4.2 (Matern family).
* Alvarez, M. A., Rosasco, L., Lawrence, N. D. 2012 — *Kernels for
  Vector-Valued Functions: A Review*, Foundations and Trends in
  Machine Learning vol. 4 no. 3, arXiv:1106.6251 (ICM).
"""

from __future__ import annotations

from collections.abc import Callable  # noqa: TC003 — kept eager for consistency

import jax
import jax.numpy as jnp
import optax
from substrax.math import promote_dtypes, working_float_dtype

from opifex.uncertainty.gp._validation import nonpositive_message, PositiveScalar
from opifex.uncertainty.gp.exact import rbf_kernel


def _pairwise_distances(x1: jax.Array, x2: jax.Array) -> jax.Array:
    """Return the ``(n, m)`` zero-safe Euclidean pairwise-distance matrix.

    Delegates to :func:`optax.safe_norm` with ``min_norm=0.0`` so coinciding pairs
    return ``0.0`` with zero subgradient rather than the infinite ``1 / (2 * 0)``
    derivative of ``sqrt(0)`` during differentiation through ``kernel_diagonal``
    and coinciding cross-covariances.
    """
    diff = x1[:, None, :] - x2[None, :, :]
    return optax.safe_norm(diff, min_norm=0.0, axis=-1)


def _require_positive_kernel_hparams(
    *, lengthscale: PositiveScalar, output_scale: PositiveScalar
) -> None:
    """Validate that lengthscale and output scale are strictly positive.

    Traced values are left to the caller, so a kernel stays differentiable with respect to
    its own hyperparameters under ``jax.jit``. See :mod:`opifex.uncertainty.gp._validation`.
    """
    if message := nonpositive_message("lengthscale", lengthscale):
        raise ValueError(message)
    if message := nonpositive_message("output_scale", output_scale):
        raise ValueError(message)


def matern12_kernel(
    x1: jax.Array,
    x2: jax.Array,
    *,
    lengthscale: PositiveScalar,
    output_scale: PositiveScalar,
) -> jax.Array:
    r"""Matern-1/2 (exponential / Ornstein-Uhlenbeck) kernel.

    .. math::

        k(r) = \sigma_{f}^{2}\,\exp\!\left(-\frac{r}{\ell}\right),
        \quad r = \lVert x_{1} - x_{2} \rVert_{2}.

    Note:
        The Matern-1/2 kernel is :math:`C^{0}` with a cusp at :math:`r = 0`
        (one-sided directional derivatives :math:`\mp \sigma_{f}^{2} / \ell`);
        automatic differentiation returns the minimum-norm subgradient ``0`` at
        coinciding inputs :math:`x_{1} = x_{2}`.
    """
    _require_positive_kernel_hparams(lengthscale=lengthscale, output_scale=output_scale)
    r = _pairwise_distances(x1, x2)
    return (output_scale**2) * jnp.exp(-r / lengthscale)


def _scaled_sqdist(
    x1: jax.Array,
    x2: jax.Array,
    lengthscale: PositiveScalar,
) -> jax.Array:
    """Return pairwise squared distances ``||x1 - x2||_2^2 / ell^2``."""
    diff = (x1[:, None, :] - x2[None, :, :]) / lengthscale
    return jnp.sum(jnp.square(diff), axis=-1)


@jax.custom_jvp
def _matern32_radial(sqdist: jax.Array) -> jax.Array:
    """Evaluate ``(1 + sqrt(3 u)) * exp(-sqrt(3 u))`` with exact JVP at ``u = 0``."""
    safe_u = jnp.maximum(sqdist, 0.0)
    r = jnp.where(safe_u > 0.0, jnp.sqrt(jnp.where(safe_u > 0.0, 3.0 * safe_u, 1.0)), 0.0)
    return (1.0 + r) * jnp.exp(-r)


def _matern32_radial_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Exact JVP for ``_matern32_radial`` including zero lag."""
    (sqdist,) = primals
    (d_sqdist,) = tangents
    safe_u = jnp.maximum(sqdist, 0.0)
    r = jnp.where(safe_u > 0.0, jnp.sqrt(jnp.where(safe_u > 0.0, 3.0 * safe_u, 1.0)), 0.0)
    primal_out = _matern32_radial(sqdist)
    # Exact d/du [(1 + sqrt(3 u)) exp(-sqrt(3 u))] = -(3/2) exp(-sqrt(3 u)) for all u >= 0.
    tangent_out = (-1.5 * jnp.exp(-r)) * d_sqdist
    return primal_out, tangent_out


_matern32_radial.defjvp(_matern32_radial_jvp)


@jax.custom_jvp
def _matern52_radial(sqdist: jax.Array) -> jax.Array:
    """Evaluate ``(1 + sqrt(5 u) + 5 u / 3) * exp(-sqrt(5 u))`` with exact JVP at ``u = 0``."""
    safe_u = jnp.maximum(sqdist, 0.0)
    r = jnp.where(safe_u > 0.0, jnp.sqrt(jnp.where(safe_u > 0.0, 5.0 * safe_u, 1.0)), 0.0)
    return (1.0 + r + (5.0 / 3.0) * safe_u) * jnp.exp(-r)


def _matern52_radial_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Exact JVP for ``_matern52_radial`` delegating to ``_matern32_radial``."""
    (sqdist,) = primals
    (d_sqdist,) = tangents
    primal_out = _matern52_radial(sqdist)
    # Exact d/du [(1 + sqrt(5 u) + 5 u / 3) exp(-sqrt(5 u))]
    #   = -(5/6) (1 + sqrt(5 u)) exp(-sqrt(5 u)) = -(5/6) * _matern32_radial((5/3) * u).
    # Pass sqdist directly (no maximum(..., 0.0) subgradient 0.5 kink at u = 0) so higher-order
    # derivatives through _matern32_radial remain exact at zero lag.
    tangent_out = (-(5.0 / 6.0) * _matern32_radial((5.0 / 3.0) * sqdist)) * d_sqdist
    return primal_out, tangent_out


_matern52_radial.defjvp(_matern52_radial_jvp)


def matern32_kernel(
    x1: jax.Array,
    x2: jax.Array,
    *,
    lengthscale: PositiveScalar,
    output_scale: PositiveScalar,
) -> jax.Array:
    r"""Matern-3/2 kernel.

    .. math::

        k(r) = \sigma_{f}^{2}\,
            \left(1 + \frac{\sqrt{3}\,r}{\ell}\right)
            \exp\!\left(-\frac{\sqrt{3}\,r}{\ell}\right).

    Note:
        Parameterized through squared distance :math:`u = r^{2} / \ell^{2}` with
        an analytical :func:`jax.custom_jvp` derivative
        :math:`\mathrm{d}k/\mathrm{d}u = -\frac{3}{2}\sigma_{f}^{2} e^{-\sqrt{3 u}}`,
        so both first-order and mixed second-order input derivatives
        :math:`\partial^{2} k / \partial x_{1}\,\partial x_{2}\big|_{r=0}
        = (3\sigma_{f}^{2}/\ell^{2}) I` are exact under automatic differentiation
        (Rasmussen & Williams 2006, §4.2 & §9.4, Eq. 9.1).
    """
    _require_positive_kernel_hparams(lengthscale=lengthscale, output_scale=output_scale)
    sqdist = _scaled_sqdist(x1, x2, lengthscale)
    return (output_scale**2) * _matern32_radial(sqdist)


def matern52_kernel(
    x1: jax.Array,
    x2: jax.Array,
    *,
    lengthscale: PositiveScalar,
    output_scale: PositiveScalar,
) -> jax.Array:
    r"""Matern-5/2 kernel.

    .. math::

        k(r) = \sigma_{f}^{2}\,
            \left(1 + \frac{\sqrt{5}\,r}{\ell}
                  + \frac{5\,r^{2}}{3\,\ell^{2}}\right)
            \exp\!\left(-\frac{\sqrt{5}\,r}{\ell}\right).

    Note:
        Parameterized through squared distance :math:`u = r^{2} / \ell^{2}` with
        an analytical :func:`jax.custom_jvp` derivative whose tangent delegates to
        :func:`_matern32_radial`, so first- through fourth-order input derivatives
        including :math:`\partial^{2} k / \partial x_{1}\,\partial x_{2}\big|_{r=0}
        = (5\sigma_{f}^{2}/(3\ell^{2})) I` are exact under automatic
        differentiation (Rasmussen & Williams 2006, §4.2 & §9.4, Eq. 9.1).
    """
    _require_positive_kernel_hparams(lengthscale=lengthscale, output_scale=output_scale)
    sqdist = _scaled_sqdist(x1, x2, lengthscale)
    return (output_scale**2) * _matern52_radial(sqdist)


def multi_output_icm_kernel(
    *,
    base_kernel_fn: Callable[..., jax.Array],
    coregionalisation: jax.Array,
) -> Callable[..., jax.Array]:
    r"""Intrinsic Coregionalisation Model (ICM) multi-output kernel.

    Wraps a scalar base kernel and a coregionalisation matrix
    ``B ∈ R^{T × T}`` into a multi-output kernel of the form
    ``k_ICM((x, i), (x', j)) = k_base(x, x') · B[i, j]`` (Alvarez,
    Rosasco, Lawrence 2012, §3.1).

    The inputs to the returned callable are arrays whose **last column**
    is an integer-valued task index in ``{0, …, T-1}`` and whose
    preceding columns are the spatial / feature coordinates that
    ``base_kernel_fn`` consumes. ``coregionalisation`` must be a
    square ``(T, T)`` array.

    Args:
        base_kernel_fn: Scalar kernel callable
            ``(x1_features, x2_features, *, lengthscale, output_scale) -> (n, m)``.
        coregionalisation: ``B`` matrix of shape ``(T, T)`` (typically
            ``B = W W^T + diag(κ)`` for low-rank plus diagonal
            structure).

    Returns:
        A callable with the same signature as ``base_kernel_fn`` but
        consuming task-indexed inputs.

    Raises:
        ValueError: If ``coregionalisation`` is not square.
    """
    if coregionalisation.ndim != 2 or coregionalisation.shape[0] != coregionalisation.shape[1]:
        raise ValueError(
            "coregionalisation must be a square (T, T) matrix; "
            f"got shape {coregionalisation.shape}."
        )

    def _icm(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the intrinsic-coregionalisation-model (ICM) covariance."""
        features1, task1 = x1[:, :-1], x1[:, -1].astype(jnp.int32)
        features2, task2 = x2[:, :-1], x2[:, -1].astype(jnp.int32)
        base = base_kernel_fn(
            features1, features2, lengthscale=lengthscale, output_scale=output_scale
        )
        cor = coregionalisation[task1[:, None], task2[None, :]]
        return base * cor

    return _icm


def multi_output_lcm_kernel(
    *,
    components: tuple[tuple[Callable[..., jax.Array], jax.Array], ...],
) -> Callable[..., jax.Array]:
    r"""Linear Coregionalisation Model (LCM) multi-output kernel.

    Generalises ICM to a *sum* of base-kernel / coregionalisation pairs
    (Alvarez, Rosasco, Lawrence 2012 §3.2):

    .. math::

        k_{LCM}((x, i), (x', j)) = \sum_{q} k_{q}(x, x')\,B_{q}[i, j].

    Each ``B_q`` may be low-rank (rank-1 components reproduce the
    classical co-kriging linear model) or full-rank. With ``Q = 1`` the
    LCM collapses to a single ICM block.

    Args:
        components: A tuple of ``(base_kernel_fn, coregionalisation)``
            pairs. Each ``coregionalisation`` must be a square
            ``(T, T)`` array; all components must share the same
            ``T``.

    Returns:
        A callable matching the standard kernel signature
        ``(x1, x2, *, lengthscale, output_scale) -> Gram``.

    Raises:
        ValueError: If ``components`` is empty, if any
            ``coregionalisation`` is non-square, or if the components
            disagree on ``T``.
    """
    if len(components) == 0:
        raise ValueError("multi_output_lcm_kernel requires at least one component.")
    first_shape = components[0][1].shape
    if len(first_shape) != 2 or first_shape[0] != first_shape[1]:
        raise ValueError(
            f"Each LCM coregionalisation must be a square (T, T) matrix; got {first_shape}."
        )
    for _, cor in components[1:]:
        if cor.shape != first_shape:
            raise ValueError(
                "All LCM components must share the same number of tasks T; "
                f"got mismatched shapes {first_shape} and {cor.shape}."
            )

    def _lcm(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the linear-coregionalisation-model (LCM) covariance."""
        features1, task1 = x1[:, :-1], x1[:, -1].astype(jnp.int32)
        features2, task2 = x2[:, :-1], x2[:, -1].astype(jnp.int32)
        total = jnp.zeros((x1.shape[0], x2.shape[0]))
        for base_fn, cor in components:
            base = base_fn(features1, features2, lengthscale=lengthscale, output_scale=output_scale)
            total = total + base * cor[task1[:, None], task2[None, :]]
        return total

    return _lcm


def damped_oscillator_kernel(
    *,
    quality_factor: float,
) -> Callable[..., jax.Array]:
    r"""Underdamped simple-harmonic-oscillator (SHO) kernel.

    Foreman-Mackey, Agol, Ambikasaran, Angus 2017 (AJ,
    arXiv:1703.09710) introduce the celerite SHO kernel — a damped
    oscillator with closed-form covariance ideal for time-series GPs.
    For ``Q > 1/2`` (underdamped) the covariance at lag
    ``τ = x_1 - x_2`` is

    .. math::

        k(\tau) = \sigma^{2}\,\exp\!\left(-\frac{\omega\,|\tau|}{2 Q}\right)
            \left[\cos\!\left(\frac{g\,\omega\,|\tau|}{2 Q}\right)
                  + \frac{1}{g}\sin\!\left(\frac{g\,\omega\,|\tau|}{2 Q}\right)\right]

    where ``g = √(4 Q² − 1)`` and ``ω`` is the natural angular
    frequency. The opifex implementation maps the standard kernel
    hyperparameters to ``output_scale = σ`` and ``lengthscale = 1/ω``;
    the quality factor is closed over by this kernel factory.

    Args:
        quality_factor: ``Q > 1/2``. Higher ``Q`` produces a sharper
            oscillator (slower envelope decay, longer oscillation
            train).

    Returns:
        Standard kernel callable
        ``(x1, x2, *, lengthscale, output_scale) -> Gram``.

    Raises:
        ValueError: If ``quality_factor <= 0.5``.

    Notes:
    -----
    Only the underdamped regime (``Q > 1/2``) is implemented here.
    The critically-damped (``Q = 1/2``) and overdamped (``Q < 1/2``)
    forms are deferred to a follow-up slice. The direct-evaluation form here is
    ``O(n²)`` per Gram; the celerite *scalable* state-space form
    (``O(n)`` Kalman-style) is a separate Phase-11 deliverable.
    """
    if quality_factor <= 0.5:
        raise ValueError(
            "damped_oscillator_kernel requires quality_factor > 0.5 "
            f"(underdamped regime); got {quality_factor!r}."
        )
    g = jnp.sqrt(4.0 * quality_factor**2 - 1.0)

    def _damped_oscillator(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the damped-harmonic-oscillator (SHO) covariance."""
        omega = 1.0 / lengthscale
        tau = jnp.abs(x1[:, None, :] - x2[None, :, :])
        tau = jnp.sum(tau, axis=-1)  # (n, m); assumes 1-D time inputs
        coef = omega * tau / (2.0 * quality_factor)
        g_coef = g * coef
        return (output_scale**2) * jnp.exp(-coef) * (jnp.cos(g_coef) + jnp.sin(g_coef) / g)

    return _damped_oscillator


def celerite_complex_kernel(
    *,
    sine_amplitude: float,
    frequency: float,
) -> Callable[..., jax.Array]:
    r"""Celerite Complex term — building block of the celerite kernel family.

    Foreman-Mackey, Agol, Ambikasaran, Angus 2017 (AJ,
    arXiv:1703.09710) and Foreman-Mackey 2018 (RNAAS, *Scalable
    backpropagation for Gaussian processes using celerite*) define the
    Complex term as

    .. math::

        k(\tau) = \exp(-c\,|\tau|)\,\bigl[a\,\cos(d\,|\tau|)
                                          + b\,\sin(d\,|\tau|)\bigr],

    parametrised by ``(a, b, c, d)`` with ``a, c > 0`` and the
    positive-definiteness constraint ``a c - b d > 0``. The opifex
    parametrisation maps ``a = output_scale²``, ``c = 1/lengthscale``
    (matching :func:`matern12_kernel` for the cosine envelope), and
    closes over ``b = sine_amplitude``, ``d = frequency`` via the
    factory.

    The Complex term reduces to the celerite **Real term** when
    ``sine_amplitude = 0, frequency = 0`` — i.e. it collapses to
    :func:`matern12_kernel`. Sums of Complex terms via
    :func:`kernel_sum` realise the full celerite kernel family
    (Foreman-Mackey 2018 §2); the underdamped SHO
    (:func:`damped_oscillator_kernel`) is one specific Complex-term
    reparametrisation.

    Args:
        sine_amplitude: ``b`` — sine-component amplitude. Constraint:
            ``output_scale² / lengthscale - sine_amplitude * frequency
            > 0`` (positive-definiteness; NaN propagates if violated).
        frequency: ``d`` — oscillation angular frequency.

    Returns:
        Standard kernel callable
        ``(x1, x2, *, lengthscale, output_scale) -> (n, m)``.
    """

    def _celerite_complex(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the celerite complex-exponential covariance."""
        _require_positive_kernel_hparams(lengthscale=lengthscale, output_scale=output_scale)
        tau = jnp.abs(x1[:, None, :] - x2[None, :, :])
        tau = jnp.sum(tau, axis=-1)  # (n, m); assumes 1-D time inputs
        decay = jnp.exp(-tau / lengthscale)
        cosine = (output_scale**2) * jnp.cos(frequency * tau)
        sine = sine_amplitude * jnp.sin(frequency * tau)
        return decay * (cosine + sine)

    return _celerite_complex


def kernel_sum(
    *,
    kernel_fns: tuple[Callable[..., jax.Array], ...],
) -> Callable[..., jax.Array]:
    r"""Pointwise sum of kernel callables ``k = Σ_q k_q``.

    A common building block in stationary-kernel composition: sums of
    Matern12 + celerite-Complex terms reproduce the full celerite
    family (Foreman-Mackey+ 2017 / Foreman-Mackey 2018); sums of
    RBF + periodic + linear realise the standard interpretable-GP
    decomposition (Duvenaud 2014 thesis).

    Each component kernel sees the same ``(x1, x2, lengthscale,
    output_scale)`` arguments and contributes its full Gram matrix to
    the sum. Use a closure to fix per-component parameters that
    differ from the global ``(lengthscale, output_scale)``
    (e.g. ``celerite_complex_kernel`` already does this for the
    Complex-term ``(b, d)`` parameters).

    Args:
        kernel_fns: Tuple of kernel callables, each matching the
            standard signature.

    Returns:
        A callable matching the standard kernel signature.

    Raises:
        ValueError: If ``kernel_fns`` is empty.
    """
    if len(kernel_fns) == 0:
        raise ValueError("kernel_sum requires at least one kernel callable.")

    def _sum(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the sum of the component kernel covariances."""
        total = kernel_fns[0](x1, x2, lengthscale=lengthscale, output_scale=output_scale)
        for component_fn in kernel_fns[1:]:
            total = total + component_fn(x1, x2, lengthscale=lengthscale, output_scale=output_scale)
        return total

    return _sum


def graph_diffusion_kernel(
    *,
    laplacian_eigenvalues: jax.Array,
    laplacian_eigenvectors: jax.Array,
) -> Callable[..., jax.Array]:
    r"""Heat-kernel on a graph via the Laplacian spectral decomposition.

    For a graph with normalised Laplacian ``L = V Λ V^T`` (orthonormal
    eigenvectors ``V``, eigenvalues ``Λ = diag(λ_k) ≥ 0``), the
    diffusion (heat) kernel between nodes ``i`` and ``j`` is

    .. math::

        K_{\text{heat}}(i, j) = \sigma_{f}^{2}\,
            \sum_{k} e^{-\lambda_{k}\,\ell^{2}/2}\,
            v_{k}[i]\,v_{k}[j].

    The lengthscale plays the role of *diffusion time*: ``t = ℓ²/2``.
    Larger ``ℓ`` → more diffusion → predictions spread further across
    the graph (matches the standard "larger lengthscale → broader
    correlations" GP convention).

    The construction is the Gaussian / squared-exponential entry point
    of the Matern-on-graphs family (Borovitskiy, Mostowsky, Lindgren,
    Hensman 2020, arXiv:2006.10160); replacing
    ``exp(-λ/ℓ²)`` with the spectral Matern density
    ``(2ν/ℓ² + λ)^{-ν - d/2}`` recovers the full Matern variant.

    The returned callable consumes **integer node indices** in
    ``(n, 1)`` or ``(n,)`` shape; values must be in
    ``{0, …, num_nodes - 1}``.

    Args:
        laplacian_eigenvalues: ``(N,)`` array of Laplacian eigenvalues
            (typically obtained via ``jnp.linalg.eigh`` on the
            normalised Laplacian).
        laplacian_eigenvectors: ``(N, N)`` matrix of orthonormal
            eigenvectors arranged column-wise.

    Returns:
        A callable matching the standard kernel signature
        ``(x1, x2, *, lengthscale, output_scale) -> Gram``.

    Raises:
        ValueError: If the eigenvalue / eigenvector shapes are
            inconsistent.
    """
    if (
        laplacian_eigenvalues.shape[0] != laplacian_eigenvectors.shape[0]
        or laplacian_eigenvectors.shape[0] != laplacian_eigenvectors.shape[1]
    ):
        raise ValueError(
            "Laplacian eigendecomposition shape mismatch: eigenvalues shape "
            f"{laplacian_eigenvalues.shape}, eigenvectors shape "
            f"{laplacian_eigenvectors.shape}."
        )

    def _graph_diffusion(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the graph-diffusion covariance between node indices."""
        indices1 = jnp.squeeze(x1, axis=-1) if x1.ndim == 2 else x1
        indices2 = jnp.squeeze(x2, axis=-1) if x2.ndim == 2 else x2
        indices1 = indices1.astype(jnp.int32)
        indices2 = indices2.astype(jnp.int32)
        # Heat-kernel Gram: K[i, j] = sigma_f^2 * sum_k exp(-lambda_k * ell^2/2) V[i, k] V[j, k].
        weights = jnp.exp(-laplacian_eigenvalues * (lengthscale**2) / 2.0)
        rows = laplacian_eigenvectors[indices1] * weights[None, :]
        cols = laplacian_eigenvectors[indices2]
        return (output_scale**2) * rows @ cols.T

    return _graph_diffusion


def additive_kernel(
    *,
    component_kernel_fns: tuple[Callable[..., jax.Array], ...],
) -> Callable[..., jax.Array]:
    r"""Additive (OAK-base) kernel — sum of per-dimension univariate kernels.

    .. math::

        k_{\text{add}}(x, x') = \sum_{d=1}^{D} k_{d}(x_{d}, x'_{d}).

    Each ``component_kernel_fns[d]`` is evaluated on the ``d``-th input
    dimension only; the returned kernel has the standard
    ``(x1, x2, *, lengthscale, output_scale) -> Gram`` signature. This
    is the **first-order** (``max_order = 1``) case of the
    *Orthogonal Additive Kernel* (Lu, Boukouvalas, Hensman 2022 ICML —
    *Additive Gaussian Processes Revisited*). Higher-order interactions
    via Newton-Girard recursion + the Gaussian-measure orthogonality
    constraint are deferred to a follow-up slice; the first-order form
    already enables ANOVA-style interpretable GPs.

    Args:
        component_kernel_fns: One kernel callable per input dimension.
            All callables share the standard kernel signature.

    Returns:
        A callable matching the standard kernel signature.

    Raises:
        ValueError: If ``component_kernel_fns`` is empty.
    """
    if len(component_kernel_fns) == 0:
        raise ValueError("additive_kernel requires at least one component kernel.")

    def _additive(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the additive covariance summed over per-dimension kernels."""
        if x1.shape[-1] != len(component_kernel_fns):
            raise ValueError(
                "Input dimensionality must equal the number of components; "
                f"got {x1.shape[-1]} dims but {len(component_kernel_fns)} components."
            )
        total = jnp.zeros((x1.shape[0], x2.shape[0]))
        for dim_index, component_fn in enumerate(component_kernel_fns):
            total = total + component_fn(
                x1[:, dim_index : dim_index + 1],
                x2[:, dim_index : dim_index + 1],
                lengthscale=lengthscale,
                output_scale=output_scale,
            )
        return total

    return _additive


def deep_kernel(
    *,
    feature_map: Callable[[jax.Array], jax.Array],
    base_kernel_fn: Callable[..., jax.Array],
) -> Callable[..., jax.Array]:
    r"""Deep-kernel composition ``k_deep(x, x') = k_base(φ(x), φ(x'))``.

    Wilson, Hu, Salakhutdinov, Xing 2016 (arXiv:1511.02222) introduced
    *Deep Kernel Learning*: combine a learnable neural feature map
    ``φ_θ`` with any base kernel ``k_base`` so the resulting kernel
    inherits the base hyperparameters while the NN provides the
    representation.

    The opifex composition is a thin wrapper over the existing
    ``kernel_fn`` API: any callable mapping ``(n, d) -> (n, d')``
    qualifies as the feature map — Python lambdas, ``flax.nnx``
    modules, ``nnx.Sequential`` extractors, and composed transforms.

    Args:
        feature_map: Callable that lifts ``(n, d) -> (n, d')``.
        base_kernel_fn: Standard kernel callable
            ``(x1, x2, *, lengthscale, output_scale) -> (n, m)``.

    Returns:
        A callable matching the standard kernel signature.
    """

    def _deep_kernel(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the deep-kernel covariance on neural-network-warped inputs."""
        return base_kernel_fn(
            feature_map(x1),
            feature_map(x2),
            lengthscale=lengthscale,
            output_scale=output_scale,
        )

    return _deep_kernel


def constrained_rbf_kernel(
    *,
    input_mean: float = 0.0,
    input_std: float = 1.0,
) -> Callable[..., jax.Array]:
    r"""RBF kernel projected to be orthogonal to constants under ``N(μ, ζ²)``.

    Lu, Boukouvalas, Hensman 2022 (ICML, *Additive Gaussian Processes
    Revisited*) eq. 10 gives the closed-form Gaussian-measure
    projection of the squared-exponential kernel onto the orthogonal
    complement of the constants. For ``p(x) = N(μ, ζ²)``:

    .. math::

        \tilde{k}(x, x')
            &= k(x, x') - \frac{\mu_{k}(x)\,\mu_{k}(x')}{m_{k}}, \\
        \mu_{k}(x) &= \int k(x, y)\,p(y)\,\mathrm{d}y
            = \frac{\sigma_{f}^{2}\,\ell}{\sqrt{\ell^{2} + \zeta^{2}}}\,
              \exp\!\left(-\frac{(x - \mu)^{2}}{2(\ell^{2} + \zeta^{2})}\right), \\
        m_{k}      &= \int \mu_{k}(x)\,p(x)\,\mathrm{d}x
            = \frac{\sigma_{f}^{2}\,\ell}{\sqrt{\ell^{2} + 2\zeta^{2}}},

    yielding the projection

    .. math::

        \tilde{k}(x, x') = k(x, x')
            - \frac{\sigma_{f}^{2}\,\ell\,\sqrt{\ell^{2} + 2\zeta^{2}}}
                   {\ell^{2} + \zeta^{2}}\,
              \exp\!\left(-\frac{(x - \mu)^{2} + (x' - \mu)^{2}}
                                 {2(\ell^{2} + \zeta^{2})}\right).

    This is the canonical Gaussian-measure-orthogonal base kernel for
    the Orthogonal Additive Kernel (:func:`orthogonal_additive_kernel`).

    Args:
        input_mean: Gaussian input-measure mean ``μ``. Defaults to ``0``.
        input_std: Gaussian input-measure std ``ζ > 0``. Defaults to ``1``.

    Returns:
        A callable matching the standard kernel signature.
    """
    if input_std <= 0.0:
        raise ValueError(f"input_std must be strictly positive; got {input_std!r}.")

    def _constrained_rbf(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the RBF covariance with a positivity-constrained output."""
        base = rbf_kernel(x1, x2, lengthscale=lengthscale, output_scale=output_scale)
        ell_sq = lengthscale * lengthscale
        std_sq = input_std * input_std
        coefficient = (
            output_scale
            * output_scale
            * lengthscale
            * jnp.sqrt(ell_sq + 2.0 * std_sq)
            / (ell_sq + std_sq)
        )
        denominator = 2.0 * (ell_sq + std_sq)
        x1_centered_sq = jnp.sum((x1 - input_mean) ** 2, axis=-1, keepdims=True)
        x2_centered_sq = jnp.sum((x2 - input_mean) ** 2, axis=-1, keepdims=True)
        projection = coefficient * jnp.exp(-(x1_centered_sq + x2_centered_sq.T) / denominator)
        return base - projection

    return _constrained_rbf


def _newton_girard_elementary_symmetric(per_dim_values: jax.Array, *, max_order: int) -> jax.Array:
    r"""Vectorised Newton-Girard recursion for elementary symmetric polynomials.

    Given ``z`` of shape ``(..., D)`` and ``max_order ≤ D``, computes
    ``e_0, e_1, …, e_{max_order}`` along a new trailing axis via

    .. math::

        e_{0} = 1,\qquad
        e_{n} = \frac{1}{n}\sum_{k=1}^{n} (-1)^{k-1}\,e_{n-k}\,s_{k},
        \quad
        s_{k} = \sum_{d=1}^{D} z_{d}^{k}.

    The recursion is unrolled in Python (``max_order`` is a static
    constructor-level constant) so the entire kernel compiles cleanly
    under ``jax.jit``.
    """
    if max_order == 0:
        return jnp.ones((*per_dim_values.shape[:-1], 1), dtype=per_dim_values.dtype)
    power_terms: list[jax.Array] = [per_dim_values]
    for _ in range(2, max_order + 1):
        power_terms.append(power_terms[-1] * per_dim_values)
    power_sums = jnp.stack([jnp.sum(term, axis=-1) for term in power_terms], axis=-1)
    signs = (-1.0) ** jnp.arange(max_order, dtype=per_dim_values.dtype)
    signed_power_sums = signs * power_sums
    leading_shape = per_dim_values.shape[:-1]
    elementary: list[jax.Array] = [jnp.ones(leading_shape, dtype=per_dim_values.dtype)]
    for order in range(1, max_order + 1):
        contributions = jnp.stack(
            [signed_power_sums[..., j] * elementary[order - 1 - j] for j in range(order)],
            axis=-1,
        )
        elementary.append(jnp.sum(contributions, axis=-1) / order)
    return jnp.stack(elementary, axis=-1)


def orthogonal_additive_kernel(
    *,
    base_kernel_fns: tuple[Callable[..., jax.Array], ...],
    max_order: int,
    order_variances: jax.Array,
) -> Callable[..., jax.Array]:
    r"""Higher-order Orthogonal Additive Kernel (Lu+ 2022 ICML).

    Extends :func:`additive_kernel` (``max_order = 1``) to the full
    OAK construction:

    .. math::

        k_{\text{OAK}}(\mathbf{x}, \mathbf{x}')
          = \sum_{\ell = 0}^{D_{\text{tilde}}}\sigma_{\ell}^{2}\,
                e_{\ell}\!\bigl(
                    \tilde{k}_{1}(x_{1}, x'_{1}),\dots,\tilde{k}_{D}(x_{D}, x'_{D})
                \bigr),

    where ``D_{tilde} = max_order``, ``e_ℓ`` is the ``ℓ``-th elementary
    symmetric polynomial of the ``D`` per-dimension *constrained* base
    kernels (orthogonal to constants under the chosen input measure),
    and ``σ²_ℓ ≥ 0`` are the per-order variances. ``e_ℓ`` is evaluated
    in ``O(D · max_order)`` via the **Newton-Girard recursion**
    ``e_n = (1/n) Σ_{k=1}^{n} (-1)^{k-1} e_{n-k} s_k`` with
    ``s_k = Σ_d k̃_d^k``.

    Use :func:`constrained_rbf_kernel` for the canonical Gaussian-
    measure base; any callable matching the standard kernel signature
    and integrating to zero against the chosen input measure works.

    Args:
        base_kernel_fns: Tuple of ``D`` per-dimension base kernels.
            Each must satisfy the standard kernel signature
            ``(x1, x2, *, lengthscale, output_scale) -> (n, m)`` and
            be orthogonal to constants under the desired input
            measure (use :func:`constrained_rbf_kernel` for the
            Gaussian-measure default).
        max_order: Maximum interaction order
            ``0 ≤ max_order ≤ D``. ``max_order = 1`` recovers
            :func:`additive_kernel`; ``max_order = D`` enables full
            ANOVA decomposition.
        order_variances: ``(max_order + 1,)`` non-negative variances
            ``σ²_0, σ²_1, …, σ²_{max_order}``. ``σ²_0`` is the
            constant-offset variance; ``σ²_1`` weights first-order
            terms; ``σ²_D`` weights the full-product interaction.

    Returns:
        A callable matching the standard kernel signature.

    Raises:
        ValueError: If ``base_kernel_fns`` is empty, ``max_order`` is
            outside ``[0, D]``, or ``order_variances`` has the wrong
            shape.
    """
    if len(base_kernel_fns) == 0:
        raise ValueError("orthogonal_additive_kernel requires at least one base kernel.")
    num_dimensions = len(base_kernel_fns)
    if max_order < 0 or max_order > num_dimensions:
        raise ValueError(
            "max_order must satisfy 0 <= max_order <= number of base kernels "
            f"({num_dimensions}); got {max_order}."
        )
    if order_variances.shape != (max_order + 1,):
        raise ValueError(
            f"order_variances must have shape (max_order + 1,) = ({max_order + 1},); "
            f"got {order_variances.shape}."
        )

    def _oak(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the orthogonal-additive-kernel (OAK) covariance."""
        if x1.shape[-1] != num_dimensions:
            raise ValueError(
                "Input dimensionality must equal the number of base kernels; "
                f"got {x1.shape[-1]} dims but {num_dimensions} base kernels."
            )
        per_dim_grams = jnp.stack(
            [
                base_kernel_fn(
                    x1[:, dim_index : dim_index + 1],
                    x2[:, dim_index : dim_index + 1],
                    lengthscale=lengthscale,
                    output_scale=output_scale,
                )
                for dim_index, base_kernel_fn in enumerate(base_kernel_fns)
            ],
            axis=-1,
        )
        elementary_symmetric = _newton_girard_elementary_symmetric(
            per_dim_grams, max_order=max_order
        )
        return jnp.einsum("ijk,k->ij", elementary_symmetric, order_variances)

    return _oak


def _carma_roots(poly_coefficients: jax.Array) -> jax.Array:
    """Roots of the AR characteristic polynomial, sorted by real part."""
    roots = jnp.roots(poly_coefficients[::-1], strip_zeros=False)
    return roots[jnp.argsort(roots.real)]


def _carma_acvf(
    *,
    ar_roots: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
) -> jax.Array:
    r"""Compute the autocovariance-function (ACVF) coefficients per Kelly+ 2014.

    Returns a length-``p`` complex array ``acf`` such that

    .. math::

        k(\tau) = \mathrm{Re}\!\left[
            \sum_{j=1}^{p} \mathrm{acf}_{j}\,\exp(\rho_{j}\,|\tau|)
        \right]

    where ``ρ_j`` are the AR roots (all with negative real parts for
    a stationary process).

    Args:
        ar_roots: ``(p,)`` complex array of AR-polynomial roots.
        alpha: ``(p,)`` real AR coefficients.
        beta: ``(q + 1,)`` real MA coefficients with ``q + 1 ≤ p``.

    Returns:
        ``(p,)`` complex ACVF coefficients.
    """
    p = alpha.shape[0]
    q_plus_one = beta.shape[0]
    sigma = beta[0]
    normalised_beta = beta / sigma

    real_dtype = working_float_dtype(alpha.dtype, beta.dtype)
    complex_dtype = promote_dtypes(real_dtype, 1j)
    ar_roots_complex = ar_roots.astype(complex_dtype)
    num_left = jnp.zeros(p, dtype=complex_dtype)
    num_right = jnp.zeros(p, dtype=complex_dtype)
    norm_beta = normalised_beta.astype(real_dtype)
    for k in range(q_plus_one):
        num_left = num_left + norm_beta[k] * jnp.power(ar_roots_complex, k)
        num_right = num_right + norm_beta[k] * jnp.power(-ar_roots_complex, k)

    denom = -2.0 * ar_roots.real.astype(complex_dtype)
    root_index = jnp.arange(p)
    for j in range(1, p):
        rolled_roots = ar_roots_complex[jnp.roll(root_index, j)]
        denom = (
            denom * (rolled_roots - ar_roots_complex) * (jnp.conj(rolled_roots) + ar_roots_complex)
        )

    return (sigma.astype(real_dtype) ** 2) * num_left * num_right / denom


def carma_kernel(
    *,
    alpha: jax.Array,
    beta: jax.Array,
) -> Callable[..., jax.Array]:
    r"""Direct-evaluation CARMA(p, q) kernel (Kelly+ 2014 arXiv:1402.5978).

    Continuous-time autoregressive moving-average process. The kernel
    is a closed-form sum of real-and-complex exponential terms:

    .. math::

        k(\tau) = \sigma_{\text{out}}^{2}\,
            \mathrm{Re}\!\left[
                \sum_{j=1}^{p} \mathrm{acf}_{j}\,
                \exp(\rho_{j}\,|\tau|\,/\,\ell)
            \right],

    where ``ρ_j`` are the AR roots and ``acf_j`` the ACVF
    coefficients derived from ``(α, β)`` per Kelly+ 2014 eq. 4.
    Reduces to known cases at low orders:

    * CARMA(1, 0) ≡ Matern-1/2 with ``ℓ_eff = 1/α_0``.
    * CARMA(2, 1) ≡ Celerite Complex term (Foreman-Mackey+ 2017).

    The opifex implementation ships the direct ``O(n²)`` Gram. The
    scalable ``O(n)`` state-space quasiseparable form is a deferred
    follow-up.

    Args:
        alpha: ``(p,)`` array of AR coefficients ``α_0, …, α_{p-1}``.
            The implicit highest-order coefficient ``α_p = 1`` is
            appended internally. For stationarity all roots of the
            AR polynomial must have negative real parts (the factory
            does not enforce this — NaN propagates if violated).
        beta: ``(q + 1,)`` array of MA coefficients ``β_0, …, β_q``
            with ``q + 1 ≤ p``. ``β_0`` is absorbed as the overall
            amplitude factor.

    Returns:
        Standard kernel callable
        ``(x1, x2, *, lengthscale, output_scale) -> (n, m)`` where
        ``lengthscale`` rescales the lag (``τ → τ / ℓ``) and
        ``output_scale²`` multiplies the kernel amplitude.

    Raises:
        ValueError: If ``len(beta) > len(alpha)`` (MA order exceeds
            AR order, violating Kelly+ 2014 Eq. 1).
    """
    if beta.shape[0] > alpha.shape[0]:
        raise ValueError(
            "CARMA(p, q) requires q + 1 ≤ p (Kelly+ 2014 Eq. 1); "
            f"got len(beta) = {beta.shape[0]} > len(alpha) = {alpha.shape[0]}."
        )
    coeff_dtype = working_float_dtype(alpha.dtype, beta.dtype)
    augmented_alpha = jnp.append(alpha.astype(coeff_dtype), jnp.asarray(1.0, dtype=coeff_dtype))
    ar_roots = _carma_roots(augmented_alpha)
    acf = _carma_acvf(ar_roots=ar_roots, alpha=alpha, beta=beta)

    def _carma(
        x1: jax.Array,
        x2: jax.Array,
        *,
        lengthscale: PositiveScalar,
        output_scale: PositiveScalar,
    ) -> jax.Array:
        """Evaluate the CARMA-process covariance between time inputs."""
        _require_positive_kernel_hparams(lengthscale=lengthscale, output_scale=output_scale)
        tau = jnp.abs(x1[:, None, :] - x2[None, :, :])
        tau = jnp.sum(tau, axis=-1) / lengthscale  # (n, m); assumes 1-D time inputs
        # Per-component contribution: acf[j] * exp(ar_roots[j] * tau).
        # Promote complex precision from the working real dtype (complex64 for float32,
        # complex128 for float64) so float64 lags are not truncated to float32.
        work_complex = promote_dtypes(tau.dtype, ar_roots.dtype, acf.dtype, 1j)
        ar_roots_complex = ar_roots.astype(work_complex)
        acf_complex = acf.astype(work_complex)
        exponents = ar_roots_complex[None, None, :] * tau[..., None].astype(work_complex)
        contributions = acf_complex[None, None, :] * jnp.exp(exponents)
        out = (output_scale**2) * jnp.real(jnp.sum(contributions, axis=-1))
        return out.astype(tau.dtype)

    return _carma


__all__ = [
    "additive_kernel",
    "carma_kernel",
    "celerite_complex_kernel",
    "constrained_rbf_kernel",
    "damped_oscillator_kernel",
    "deep_kernel",
    "graph_diffusion_kernel",
    "kernel_sum",
    "matern12_kernel",
    "matern32_kernel",
    "matern52_kernel",
    "multi_output_icm_kernel",
    "multi_output_lcm_kernel",
    "orthogonal_additive_kernel",
]
