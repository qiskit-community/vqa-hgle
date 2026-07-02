# SurrogateConfig / _SurrogateHandler

**File:** `qiskit_addon_hgle/strategies/_surrogate.py`

Gaussian Process surrogate for probe pre-screening.

## Overview

The surrogate handler maintains a GP model that learns the energy landscape from past evaluations. It uses the model to predict whether new parameter points are worth evaluating on the quantum computer, potentially skipping unpromising probes.

**Requires:** scikit-learn (optional dependency)

## Configuration: SurrogateConfig

**File:** `qiskit_addon_hgle/strategies/configs.py`

```python
@dataclass
class SurrogateConfig:
    n_initial: int = 10
    kernel_lengthscale: float = 3.14
    kernel_variance: float = 1.0
    noise_variance: float = 0.1
    ucb_kappa: float = 2.0
    max_training_points: int = 100
    improvement_threshold: float = 0.01
    learn_hyperparameters: bool = True
    n_restarts_optimizer: int = 5
    skip_confidence: float = 0.95
    return_predictions: bool = False
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_initial` | `int` | `10` | Initial evaluations before screening |
| `kernel_lengthscale` | `float` | `3.14` | RBF kernel lengthscale (π for QAOA params) |
| `kernel_variance` | `float` | `1.0` | Signal variance |
| `noise_variance` | `float` | `0.1` | Observation noise |
| `ucb_kappa` | `float` | `2.0` | UCB exploration coefficient |
| `max_training_points` | `int` | `100` | Max GP training set size |
| `improvement_threshold` | `float` | `0.01` | Min predicted improvement to evaluate |
| `learn_hyperparameters` | `bool` | `True` | Optimize kernel hyperparameters |
| `skip_confidence` | `float` | `0.95` | Confidence level for skipping |
| `return_predictions` | `bool` | `False` | Return GP predictions for skipped points |

## Algorithm

### GP Kernel

```
k(θ, θ') = σ² × RBF(θ, θ'; l) + σ_n² × δ(θ, θ')
```

where:
- `σ²` = kernel_variance (signal amplitude)
- `l` = kernel_lengthscale (smoothness)
- `σ_n²` = noise_variance (observation noise)

### Upper Confidence Bound (UCB)

For minimization, the acquisition function is:

```
UCB(θ) = -μ(θ) + κ × σ(θ)
```

- High UCB → worth evaluating (low predicted energy OR high uncertainty)
- Low UCB → skip (high predicted energy AND low uncertainty)

### Skip Decision

A point is skipped only if we're confident it's worse than the best observed:

```python
z_score = norm.ppf((1 + skip_confidence) / 2)
lower_bound = μ(θ) - z_score × σ(θ)

if lower_bound > best_energy:
    # Confident this is worse - skip
    return True
```

## Call Graph

```
_SurrogateHandler
    │
    ├─► should_skip_evaluation(ctx)
    │   └─► should_evaluate(params)
    │       ├─► [n_observations < n_initial] Return True
    │       ├─► predict(params)
    │       │   └─► GP.predict(params, return_std=True)
    │       ├─► Check predicted_improvement > threshold
    │       └─► Check lower_bound > best_energy
    │
    ├─► get_skip_result(ctx)
    │   └─► [if return_predictions] get_predicted_energy()
    │
    └─► on_evaluation_complete(ctx, energy)
        └─► add_observation(params, energy)
            ├─► Track best_energy
            ├─► Evict old if > max_training_points
            └─► Mark GP needs refit
```

## Methods

### `add_observation()`

```python
def add_observation(
    params: NDArray,
    energy: float,
) -> None
```

Add observation to training set, track best.

### `predict()`

```python
def predict(
    params: NDArray,
) -> SurrogatePrediction | None
```

Returns `SurrogatePrediction(mean, std, acquisition)` or None.

### `should_evaluate()`

```python
def should_evaluate(
    params: NDArray,
) -> bool
```

Returns True if point should be evaluated on quantum hardware.

## Usage Example

```python
from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.strategies import SurrogateConfig

# Conservative: only skip with high confidence
config = HGLEConfig(
    surrogate=SurrogateConfig(
        n_initial=20,
        skip_confidence=0.99,
        return_predictions=False,  # Still evaluate, but flag
    )
)

# Aggressive: return predictions for skipped points
config = HGLEConfig(
    surrogate=SurrogateConfig(
        n_initial=10,
        skip_confidence=0.90,
        return_predictions=True,  # Use GP prediction
    )
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

## Properties

| Property | Type | Description |
|----------|------|-------------|
| `is_available` | `bool` | sklearn installed |
| `is_ready` | `bool` | Has enough observations |
| `n_observations` | `int` | Training set size |
| `best_energy` | `float` | Best observed energy |

## When to Use

**Recommended when:**
- Circuit evaluation is very expensive
- Optimization explores many bad regions
- Parameter space is moderately smooth

**Not recommended when:**
- Landscape is highly discontinuous
- Few total evaluations planned
- sklearn not available

## Safety Modes

| `return_predictions` | Behavior |
|----------------------|----------|
| `False` (default) | Advisory only - still evaluates all points |
| `True` | Returns GP prediction for skipped points |

The default `False` is safer: the surrogate flags unpromising points but doesn't prevent their evaluation. Use `True` only when you trust the GP model.

## Navigation

- **Used by:** [HGLESampler](./layer2_sampler.md) (via handler pipeline)
- **Config:** [configs.py](./strategies_configs.md)
- **Requires:** scikit-learn (GaussianProcessRegressor)
- **Parent:** [Architecture Overview](./README.md)
