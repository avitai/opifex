"""A finite-difference check for derivatives taken through an executed iteration.

Differentiating the iterations a solver actually ran (``RecursiveCheckpointAdjoint``) gives the
derivative of a piecewise map: line-search acceptance, trust-region updates and stopping rules
switch branches, so no closed form or complex-step derivative exists to compare against. The
check compares the automatic-differentiation Jacobian with SciPy's adaptive finite differences
at the reference's own error estimate.
"""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.differentiate import jacobian


def unrolled_fd_defect_check(
    fn: Callable[[jax.Array], jax.Array],
    pt: jax.Array,
    jac_ad: jax.Array,
    u_round: float,
) -> float:
    """Structural gradient-consistency defect detector for an executed iteration map.

    Compares ``jac_ad`` against 8th-order adaptive ``scipy.differentiate.jacobian`` at the
    reference's own estimated truncation-plus-rounding scale ``res.error``, where the map's
    piecewise branches preclude closed-form or complex-step derivatives (structural defect
    check, not a dtype-limit accuracy ratio).

    Args:
        fn: The executed map, a vector of inputs to a vector of outputs.
        pt: The point to differentiate at.
        jac_ad: The automatic-differentiation Jacobian of ``fn`` at ``pt``.
        u_round: Unit roundoff of the working dtype.

    Returns:
        The 1-norm Jacobian defect divided by the reference's error scale.
    """
    vmapped = jax.jit(jax.vmap(fn))

    def vec_fn(x: np.ndarray) -> np.ndarray:
        dim, batch = x.shape[0], x.shape[1:]
        flat = jnp.asarray(x.reshape(dim, -1).T, dtype=jnp.float64)
        out = np.asarray(vmapped(flat), dtype=np.float64).T
        return out.reshape((out.shape[0], *batch))

    tol = math.sqrt(u_round)
    res = jacobian(
        vec_fn,
        np.asarray(pt, dtype=np.float64),
        initial_step=1e-4,
        tolerances={"atol": tol, "rtol": tol},
    )
    assert bool(np.all(res.success))
    j_ad = np.ravel(np.asarray(jac_ad, dtype=np.float64))
    j_fd = np.ravel(np.asarray(res.df, dtype=np.float64))
    defect_scale = max(
        float(np.linalg.norm(np.ravel(res.error), 1)),
        float(np.linalg.norm(j_fd, 1)) * u_round,
    )
    return float(np.linalg.norm(j_ad - j_fd, 1)) / defect_scale
