# Solvers API Reference

## Overview

The `opifex.solvers` package provides pure-JAX differentiable numerical solvers built on the
`opifex.core.solver` (`Problem`, `Method`, `solve`, `Solution`, `Status`, `AbstractAdjoint`)
protocol.

## Composite Proximal-Gradient (FISTA) & Fractional-Logit GLM

Adaptive-restart FISTA with single-gradient-per-step exact KKT certification, shared proximal
operators, and Papke & Wooldridge (1996) fractional-logit regression.

::: opifex.solvers.proximal_gradient
    options:
      members:
        - CompositeOptimizationProblem
        - ProximalGradient
        - proximal_gradient
        - prox_l1
        - prox_elastic_net
        - prox_l0
        - fractional_logit_smooth_loss
        - fit_fractional_logit

## Equality- and Box-Constrained Quadratic & Linear Programming

Restarted Condat-Vũ / Chambolle-Pock PDHG with Ruiz equilibration, reduced `(n + m)` active-set
KKT polish, optional MPAX LP backend, and `jax.lax.custom_root` forward/reverse implicit
differentiation.

::: opifex.solvers.qp
    options:
      members:
        - QPBackend
        - QuadraticProgram
        - PrimalDualQP
        - solve_qp
        - RuizScaling
        - OptimalityMeasures
        - ruiz_equilibrate
        - optimality_measures
