# Solvers API Reference

## Overview

The `opifex.solvers` package provides pure-JAX differentiable numerical solvers built on the
`opifex.core.solver` (`Problem`, `Method`, `solve`, `Solution`, `AbstractAdjoint`) and `substrax.solver` (`Status`, `is_successful`)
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

Restarted Condat-Vũ / Chambolle-Pock PDHG with Ruiz equilibration, QP/LP primal and dual
infeasibility certificates (Banjac et al. 2019; Applegate et al. 2024), reduced `(n + m)`
active-set KKT polish with strict monotone OSQP §4.3 residual acceptance, optional lazy-loaded
MPAX LP backend, and `jax.lax.custom_root` forward/reverse implicit differentiation across
primal, equality-dual, and bound-dual outputs.

::: opifex.solvers.qp
    options:
      members:
        - QPBackend
        - QPData
        - QuadraticProgram
        - PrimalDualQP
        - solve_qp
        - RuizScaling
        - OptimalityMeasures
        - ruiz_equilibrate
        - optimality_measures
        - project_box
        - mpax_available
