"""Spherical manifold implementation with geodesic operations.

This module implements spherical manifolds S^n with JAX-native operations
for scientific machine learning applications.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Float  # noqa: TC002
from substrax.math import safe_atan2, safe_norm

from opifex.geometry.manifolds.base import ManifoldPoint, MetricTensor, TangentVector  # noqa: TC001


class SphericalManifold:
    """Spherical manifold S^n implementation with geodesic operations.

    Implements n-dimensional sphere embedded in (n+1)-dimensional Euclidean space.
    All operations are JAX-compatible and autodifferentiable.
    """

    def __init__(self, radius: float = 1.0, dimension: int | None = None) -> None:
        """Initialize spherical manifold.

        Args:
            radius: Radius of the sphere (default: 1.0)
            dimension: Intrinsic dimension (inferred from data if None)
        """
        self.radius = radius
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Intrinsic dimension of the sphere."""
        if self._dimension is None:
            raise ValueError("Dimension must be set or inferred from data")
        return self._dimension

    @property
    def embedding_dimension(self) -> int:
        """Dimension of ambient Euclidean space."""
        return self.dimension + 1

    def _validate_point(self, point: ManifoldPoint) -> ManifoldPoint:
        """Validate and project point onto sphere with finite gradients at zero."""
        norm = safe_norm(point, axis=-1, keepdims=True)
        nonzero = norm > 0.0
        safe_denom = jnp.where(nonzero, norm, jnp.ones_like(norm))
        fallback = jnp.zeros_like(point).at[..., 0].set(self.radius)
        return jnp.where(nonzero, self.radius * point / safe_denom, fallback)

    def _central_angle(
        self,
        point1: ManifoldPoint,
        point2: ManifoldPoint,
        *,
        keepdims: bool = False,
    ) -> jax.Array:
        """Compute great-circle angle in ``[0, pi]`` via Kahan's chord-atan2 formula."""
        u1 = point1 / self.radius
        u2 = point2 / self.radius
        chord = safe_norm(u1 - u2, axis=-1, keepdims=keepdims)
        anti_chord = safe_norm(u1 + u2, axis=-1, keepdims=keepdims)
        return 2.0 * safe_atan2(chord, anti_chord)

    def exp_map(self, base: ManifoldPoint, tangent: TangentVector) -> ManifoldPoint:
        """Exponential map: tangent space → sphere via geodesics.

        Computes ``base * cos(theta) + (sin(theta) / theta) * tangent`` with
        ``theta = ||tangent|| / radius``, using a polynomial series near zero so
        the output lies strictly on the sphere of radius ``self.radius`` and
        first- and second-order autodiff stay exact at ``tangent = 0``.

        Args:
            base: Base point on sphere.
            tangent: Tangent vector at base point.

        Returns:
            Point on sphere of radius ``self.radius`` reached by geodesic.
        """
        base = self._validate_point(base)
        theta_sq = jnp.sum(tangent * tangent, axis=-1, keepdims=True) / (self.radius**2)
        small = theta_sq < 1e-4
        theta_safe = jnp.sqrt(jnp.where(small, jnp.ones_like(theta_sq), theta_sq))

        cos_taylor = 1.0 - theta_sq / 2.0 + (theta_sq * theta_sq) / 24.0 - (theta_sq**3) / 720.0
        sinc_taylor = 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0 - (theta_sq**3) / 5040.0

        cos_term = jnp.where(small, cos_taylor, jnp.cos(theta_safe))
        sinc_term = jnp.where(small, sinc_taylor, jnp.sin(theta_safe) / theta_safe)
        return base * cos_term + tangent * sinc_term

    def log_map(self, base: ManifoldPoint, point: ManifoldPoint) -> TangentVector:
        """Logarithmic map: sphere → tangent space.

        Uses Kahan's chord-atan2 central angle and a small-angle Taylor series
        for ``theta / sin(theta)`` so values and gradients stay exact and finite
        at identical and antipodal points.

        Args:
            base: Base point for tangent space.
            point: Target point on sphere.

        Returns:
            Tangent vector pointing from base toward point.
        """
        base = self._validate_point(base)
        point = self._validate_point(point)

        dot_product = jnp.clip(
            jnp.sum(base * point, axis=-1, keepdims=True) / (self.radius**2),
            -1.0,
            1.0,
        )
        angle = self._central_angle(base, point, keepdims=True)
        tangent_direction = point - base * dot_product
        sin_norm = safe_norm(tangent_direction, axis=-1, keepdims=True) / self.radius

        small = angle < 1e-2
        antipodal = (~small) & (sin_norm <= 1e-6)
        angle_sq = angle * angle
        taylor = 1.0 + angle_sq / 6.0 + (7.0 / 360.0) * (angle_sq * angle_sq)

        safe_sin = jnp.where(small | antipodal, jnp.ones_like(sin_norm), sin_norm)
        scale = jnp.where(
            small, taylor, jnp.where(antipodal, jnp.zeros_like(angle), angle / safe_sin)
        )
        return scale * tangent_direction

    def geodesic_distance(
        self, point1: ManifoldPoint, point2: ManifoldPoint
    ) -> Float[jax.Array, ...]:
        """Compute geodesic distance between points on sphere.

        Uses Kahan's chord-atan2 formula for full precision at small and
        antipodal separations with finite gradients everywhere.

        Args:
            point1: First point on sphere.
            point2: Second point on sphere.

        Returns:
            Geodesic distance (great-circle arc length).
        """
        point1 = self._validate_point(point1)
        point2 = self._validate_point(point2)
        return self.radius * self._central_angle(point1, point2, keepdims=False)

    def metric_tensor(self, point: ManifoldPoint) -> MetricTensor:
        """Riemannian metric tensor for sphere (induced from Euclidean).

        Args:
            point: Point on sphere

        Returns:
            Metric tensor matrix at point
        """
        point = self._validate_point(point)
        dim = point.shape[-1] - 1  # Intrinsic dimension
        return jnp.eye(dim) * (self.radius**2)

    def random_point(self, key: jax.Array, shape: tuple = ()) -> ManifoldPoint:
        """Generate random point on sphere.

        Args:
            key: JAX random key
            shape: Shape prefix for batch dimensions

        Returns:
            Random point uniformly distributed on sphere
        """
        if self._dimension is None:
            raise ValueError("Dimension must be set to generate random points")

        full_shape = (*shape, self.embedding_dimension)
        gaussian = jax.random.normal(key, full_shape)
        norm = safe_norm(gaussian, axis=-1, keepdims=True)
        return self.radius * gaussian / jnp.where(norm > 0.0, norm, jnp.ones_like(norm))

    # Geometry Protocol Implementation
    def sample_interior(self, n: int, key: jax.Array) -> ManifoldPoint:
        """Sample n points from the interior of the geometry (the sphere itself)."""
        return self.random_point(key, shape=(n,))

    def sample_boundary(self, n: int, key: jax.Array) -> ManifoldPoint:  # noqa: ARG002 - boundary-sampler interface (closed manifold has no boundary)
        """Sample n points from the boundary. Sphere has no boundary."""
        return jnp.zeros((0, self.embedding_dimension))

    def boundary_sdf(self, points: ManifoldPoint) -> Float[jax.Array, ...]:
        """Compute SDF to the boundary. Sphere has no boundary."""
        shape = points.shape[:-1]
        return jnp.full(shape, jnp.inf)


# JAX pytree registration
def _spherical_manifold_tree_flatten(manifold):
    """Flatten a spherical manifold into its radius leaf and dimension aux data."""
    children = (manifold.radius,)
    aux_data = (manifold._dimension,)
    return children, aux_data


def _spherical_manifold_tree_unflatten(aux_data, children):
    """Reconstruct a spherical manifold from its radius leaf and dimension aux data."""
    (radius,) = children
    (dimension,) = aux_data
    return SphericalManifold(radius=radius, dimension=dimension)


jax.tree_util.register_pytree_node(
    SphericalManifold,
    _spherical_manifold_tree_flatten,
    _spherical_manifold_tree_unflatten,
)
