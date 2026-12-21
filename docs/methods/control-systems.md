# Control Systems in Opifex

## Overview

The `opifex.optimization.control` module provides differentiable predictive control components for scientific machine learning. It is organized into two layers:

- **Model Predictive Control (MPC) & Projections** — PyTree-state differentiable MPC (`solve_pytree_mpc`, `PyTreeMPCConfig`, `PyTreeMPCResult`, `rollout_pytree_dynamics`) with implicit/unrolled differentiation plus exact active-face differentiable box-and-slew polytope projections (`project_box_and_slew`, `tighten_slew_reachability_tube`, `is_box_and_slew_feasible`).
- **System identification** — neural networks that learn system dynamics from input/output data, with optional physics constraints, online adaptation, and joint control-policy learning.

All components are built on JAX and `flax.nnx`, so they compose with `jax.jit`, `jax.grad`/`nnx.grad`, and `jax.vmap`.

```python
from opifex.optimization.control import (
    # PyTree MPC & differentiable box/slew projections
    PyTreeMPCConfig,
    PyTreeMPCResult,
    rollout_pytree_dynamics,
    solve_pytree_mpc,
    project_box_and_slew,
    tighten_slew_reachability_tube,
    is_box_and_slew_feasible,
    # System identification
    SystemIdentifier,
    PhysicsConstrainedSystemID,
    PhysicsConstraint,
    OnlineSystemLearner,
    ControlIntegratedSystemID,
    SystemDynamicsModel,
    BenchmarkValidationResult,
)
```

## Theoretical Foundation

### System Identification

System identification learns a mathematical model of a dynamical system from input/output data. In opifex, a neural network learns the discrete-time one-step map:

$$x_{k+1} = f_{\theta}(x_k, u_k)$$

where $x_k$ is the system state, $u_k$ is the input/control vector, and $f_{\theta}$ is a neural network parameterized by $\theta$.

### Model Predictive Control

MPC is an optimization-based control strategy that solves a finite-horizon optimal control problem at each time step:

$$\min_{u_0, \ldots, u_{N-1}} \sum_{k=0}^{N-1} \ell(x_k, u_k) + \ell_f(x_N)$$

subject to:

- $x_{k+1} = f(x_k, u_k)$ (system dynamics)
- $x_k \in \mathcal{X}$ (state constraints)
- $u_k \in \mathcal{U}$ (input constraints)

Only the first control action of the optimized sequence is applied; the problem is re-solved at the next step (receding horizon).

## Model Predictive Control

### PyTree-State Differentiable MPC: `solve_pytree_mpc`

`solve_pytree_mpc` solves finite-horizon optimal control problems over arbitrary PyTree state and control trajectories—delegating unconstrained smooth problems to `BFGSSolver` and box- or proximal-constrained problems to `ProximalGradient` (`PyTreeMPCConfig`)—and supports both implicit (`use_implicit_adjoint=True`, default) and unrolled differentiation.

```python
import jax.numpy as jnp

from opifex.optimization.control import (
    PyTreeMPCConfig,
    project_box_and_slew,
    solve_pytree_mpc,
)

A = jnp.array([[1.0, 0.1], [-0.1, 0.95]])
B = jnp.array([[0.0], [0.1]])

result = solve_pytree_mpc(
    initial_state=jnp.array([1.0, 0.0]),
    initial_controls=jnp.zeros((15, 1)),
    dynamics_step=lambda x, u: A @ x + B @ u,
    cost_fn=lambda states, controls: (
        jnp.sum(states[:-1] ** 2) + 0.1 * jnp.sum(controls**2) + 10.0 * jnp.sum(states[-1] ** 2)
    ),
    config=PyTreeMPCConfig(horizon=15, max_iterations=50),
)
```

`result` is a `PyTreeMPCResult` PyTree carrying `control_action`, `control_sequence`, `predicted_trajectory`, `objective_value`, `converged`, and `iterations`.

### Differentiable Box and Slew-Rate Projections: `project_box_and_slew`

`project_box_and_slew` computes the exact Euclidean projection of an action sequence of shape `(H, ...)` onto coupled amplitude box bounds and per-step slew-rate limits with exact active-face `@jax.custom_jvp` sensitivities:

```python
projected = project_box_and_slew(
    result.control_sequence,
    bounds=(-1.0, 1.0),
    slew_bound=0.25,
    prev_action=jnp.zeros((1,)),
)
```

Use `tighten_slew_reachability_tube` and `is_box_and_slew_feasible` to check feasibility and tighten reachability bounds across the horizon.

## System Identification

### `SystemIdentifier`

`SystemIdentifier` is the base neural one-step predictor. It is called as `model(state, input_val)` and returns the predicted next state.

```python
import jax
import jax.numpy as jnp
from flax import nnx
from opifex.optimization.control import SystemIdentifier

system_id = SystemIdentifier(
    state_dim=4,
    input_dim=2,
    hidden_dim=64,
    num_layers=3,
    rngs=nnx.Rngs(0),
)

next_state = system_id(jnp.zeros(4), jnp.zeros(2))   # (4,)
```

Train it with standard NNX gradients on one-step prediction error:

```python
def loss_fn(model, states, inputs, targets):
    predictions = jax.vmap(model, in_axes=(0, 0))(states, inputs)
    return jnp.mean((predictions - targets) ** 2)

# states[:-1], inputs[:-1] -> states[1:]
loss, grads = nnx.value_and_grad(loss_fn)(
    system_id, states[:-1], inputs[:-1], states[1:]
)
```

`validate_on_benchmark(name, test_data)` evaluates one-step prediction error and returns a `BenchmarkValidationResult` (`benchmark_name`, `metrics`, `validation_passed`, `details`):

```python
result = system_id.validate_on_benchmark(
    "linear_system",
    {"states": states[:-1], "inputs": inputs[:-1], "targets": states[1:]},
)
print(result.metrics["prediction_error"])
```

### Parameterized dynamics: `SystemDynamicsModel`

`SystemDynamicsModel` provides an explicit linear (`x_{k+1} = A x_k + B u_k`, with learnable `A`/`B`) or nonlinear (MLP) state-transition model.

```python
import jax.numpy as jnp
from flax import nnx
from opifex.optimization.control import SystemDynamicsModel

linear_model = SystemDynamicsModel(
    model_type="linear", state_dim=3, input_dim=2, rngs=nnx.Rngs(0)
)
nonlinear_model = SystemDynamicsModel(
    model_type="nonlinear", state_dim=2, input_dim=1, hidden_dims=[32, 32], rngs=nnx.Rngs(0)
)

next_state = linear_model(jnp.zeros(3), jnp.zeros(2))   # (3,)
```

### Physics-constrained identification: `PhysicsConstrainedSystemID`

`PhysicsConstrainedSystemID` extends `SystemIdentifier` with a learned energy function and a list of `PhysicsConstraint`s. Each constraint declares a `name`, a `constraint_type` (`"conservation"`, `"stability"`, or `"symmetry"`), a `tolerance`, and a `weight`.

```python
import jax.numpy as jnp
from flax import nnx
from opifex.optimization.control import PhysicsConstrainedSystemID, PhysicsConstraint

energy_conservation = PhysicsConstraint(
    name="energy_conservation",
    constraint_type="conservation",
    tolerance=1e-3,
    weight=1.0,
)

model = PhysicsConstrainedSystemID(
    state_dim=2,
    input_dim=1,
    constraints=[energy_conservation],
    rngs=nnx.Rngs(0),
)

out = model.predict_with_constraints(jnp.array([1.0, -0.5]), jnp.array([0.1]))
print(out.keys())                       # dict_keys(['prediction', 'constraint_violations'])
energy = model.compute_energy(jnp.zeros(2))
```

`predict_with_constraints` returns the prediction together with per-constraint violation diagnostics (`constraint`, `violation`, `satisfied`).

### Online adaptation: `OnlineSystemLearner`

`OnlineSystemLearner` adapts the model in real time from streaming observations via `update_online(state, input_val, target)`.

```python
import jax.numpy as jnp
from flax import nnx
from opifex.optimization.control import OnlineSystemLearner

learner = OnlineSystemLearner(
    state_dim=2,
    input_dim=1,
    learning_rate=1e-3,
    adaptation_rate=0.95,
    buffer_size=100,
    rngs=nnx.Rngs(0),
)

update = learner.update_online(
    jnp.array([1.0, -0.5]), jnp.array([0.1]), jnp.array([0.9, -0.4])
)
print(update.keys())                    # loss, adaptation_strength, effective_lr
print(learner.get_memory_info())        # buffer_size, current_size, total_updates
```

Set `adaptive_lr=True` to shrink the effective learning rate when recent prediction error spikes.

### Joint control learning: `ControlIntegratedSystemID`

`ControlIntegratedSystemID` learns the system model and a control policy together. It exposes `compute_control_action`, `joint_optimization`, `simulate_closed_loop`, and `validate_control_benchmark`.

```python
import jax.numpy as jnp
from flax import nnx
from opifex.optimization.control import ControlIntegratedSystemID

model = ControlIntegratedSystemID(
    state_dim=2, input_dim=1, control_dim=1, rngs=nnx.Rngs(0)
)

# Policy action toward a target state
action = model.compute_control_action(
    current_state=jnp.array([1.0, -0.5]), target_state=jnp.zeros(2)
)
print(action.shape)                     # (1,)

# Roll out the closed loop with the learned model + policy
sim = model.simulate_closed_loop(
    initial_state=jnp.array([2.0, -1.0]), target_state=jnp.zeros(2), steps=10
)
print(sim["states"].shape, sim["actions"].shape)   # (11, 2) (10, 1)

# Joint identification + control loss for training
losses = model.joint_optimization(jnp.zeros((20, 2)), jnp.zeros((20, 2)))
print(losses.keys())  # system_id_loss, control_loss, total_loss
```

## Best Practices

### System Identification

- **Data quality**: ensure rich, informative excitation in the training trajectories.
- **Physics constraints**: encode known conservation/stability laws with `PhysicsConstrainedSystemID` when available.
- **Validation**: always evaluate one-step (and multi-step) prediction error on held-out data via `validate_on_benchmark`.

### MPC Design

- **Horizon selection**: balance tracking performance against per-step compute (`solve_pytree_mpc` is `jax.jit`-compatible).
- **Adjoint selection**: keep `PyTreeMPCConfig(use_implicit_adjoint=True)` when the inner `BFGSSolver` / `ProximalGradient` solve converges to stationarity, or set `use_implicit_adjoint=False` for fixed-budget unrolled sensitivities.
- **Action constraints**: enforce coupled amplitude box bounds and slew-rate limits with `project_box_and_slew` and validate horizon feasibility with `is_box_and_slew_feasible`.

## See Also

- [Optimization User Guide](../user-guide/optimization.md) — general optimization concepts
- [Meta-Optimization](meta-optimization.md) — meta-learning for optimization
- [Neural Networks](../user-guide/neural-networks.md) — neural network integration
- [API Reference](../api/optimization.md) — complete API documentation
