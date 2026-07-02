# AdaptiveShotsConfig / _AdaptiveShotsHandler

**File:** `qiskit_addon_hgle/strategies/_adaptive_shots.py`

Variance-aware sample weighting for improved precision.

## Overview

The adaptive shots handler computes importance weights for samples based on their contribution to the energy estimate. Samples that contribute more to distinguishing good from bad parameter regions get higher weights, effectively concentrating precision where it matters most.

## Configuration: AdaptiveShotsConfig

**File:** `qiskit_addon_hgle/strategies/configs.py`

```python
@dataclass
class AdaptiveShotsConfig:
    min_shots_per_probe: int = 32
    importance_exponent: float = 1.0
    distance_decay: float = 2.0
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `min_shots_per_probe` | `int` | `32` | Minimum shots per probe point |
| `importance_exponent` | `float` | `1.0` | Exponent for energy-based weighting |
| `distance_decay` | `float` | `2.0` | Gaussian decay for parameter distance |

## Algorithm

### Importance Weight Computation

```
w_i ∝ count_i × (1 + |E_i - E_mean| / σ_E)^α × exp(-d²/(2σ²))
```

where:
- `count_i` = raw measurement count
- `|E_i - E_mean| / σ_E` = normalized energy deviation
- `α` = importance_exponent
- `d` = distance from best known parameters
- `σ` = distance_decay

### Intuition

1. **Count-based (baseline):** More frequent samples → higher weight
2. **Energy deviation:** Samples far from mean are more informative
3. **Parameter distance:** Higher weights near the optimum (precision matters)

## Call Graph

```
_AdaptiveShotsHandler
    │
    ├─► compute_weights(ctx)
    │   └─► compute_importance_weights()
    │       ├─► weights = counts (baseline)
    │       │
    │       ├─► Energy-based importance:
    │       │   ├─► E_mean = weighted_mean(energies, counts)
    │       │   ├─► E_std = weighted_std(energies, counts)
    │       │   ├─► deviation = |E - E_mean| / E_std
    │       │   └─► weights *= (1 + deviation)^α
    │       │
    │       ├─► Distance-based weighting:
    │       │   ├─► d = ‖params - best_params‖
    │       │   └─► weights *= (1 + exp(-d²/(2σ²)))
    │       │
    │       └─► Normalize and enforce minimum
    │
    └─► on_evaluation_complete(ctx, energy)
        └─► update_best(params, energy)
```

## Methods

### `compute_importance_weights()`

```python
def compute_importance_weights(
    features: NDArray | None,
    energies: NDArray,
    counts: NDArray,
    current_params: NDArray | None = None,
) -> NDArray
```

Compute normalized importance weights.

### `compute_leverage_adjusted_weights()`

```python
def compute_leverage_adjusted_weights(
    features: NDArray,
    energies: NDArray,
    counts: NDArray,
    leverage_scores: NDArray | None = None,
) -> NDArray
```

Combine importance weights with leverage scores.

### `get_shot_allocation()`

```python
def get_shot_allocation(
    n_total_shots: int,
    n_probes: int,
) -> NDArray[np.int64]
```

Allocate shots across multiple probe points.

### `update_best()`

```python
def update_best(
    params: NDArray,
    energy: float,
) -> None
```

Update tracking of best known parameters.

## Usage Example

```python
from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.strategies import AdaptiveShotsConfig

config = HGLEConfig(
    adaptive_shots=AdaptiveShotsConfig(
        min_shots_per_probe=64,
        importance_exponent=1.5,  # Stronger energy weighting
        distance_decay=1.0,       # Tighter focus near optimum
    )
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

## Effect of Parameters

### importance_exponent (α)

| Value | Effect |
|-------|--------|
| 0.0 | No energy-based weighting (count-only) |
| 1.0 | Linear boost for deviant samples |
| 2.0 | Quadratic boost (strong focus on outliers) |

### distance_decay (σ)

| Value | Effect |
|-------|--------|
| 0.5 | Very tight focus near optimum |
| 2.0 | Moderate focus (default) |
| 10.0 | Weak distance dependence |

## Integration with Leverage Scores

When leverage scores are available from compression:

```python
# High leverage samples need more precision
leverage_factor = 1 + leverage / mean(leverage)
final_weights = importance_weights × leverage_factor
```

This ensures high-influence samples (from compression) also get appropriate weighting.

## Properties

| Property | Type | Description |
|----------|------|-------------|
| `best_energy` | `float` | Best energy observed |
| `n_updates` | `int` | Number of evaluations tracked |

## When to Use

**Recommended when:**
- Sample weights significantly affect estimate quality
- Near convergence (precision matters)
- Using trust-region or multi-probe optimizers

**Not recommended when:**
- Uniform weighting is sufficient
- Very early in optimization (no best point yet)
- Computational overhead matters

## Navigation

- **Used by:** [HGLESampler](./layer2_sampler.md) (via handler pipeline)
- **Config:** [configs.py](./strategies_configs.md)
- **Related:** [WarmstartHandler](./handlers_warmstart.md)
- **Parent:** [Architecture Overview](./README.md)
