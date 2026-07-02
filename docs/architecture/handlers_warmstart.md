# WarmstartConfig / _WarmstartHandler

**File:** `qiskit_addon_hgle/strategies/_warmstart.py`

Sample reuse via importance sampling to reduce circuit evaluations.

## Overview

The warmstart handler caches samples from previous iterations and reuses them with importance weights. This reduces the number of fresh quantum circuit evaluations needed while maintaining estimate quality.

## Configuration: WarmstartConfig

**File:** `qiskit_addon_hgle/strategies/configs.py`

```python
@dataclass
class WarmstartConfig:
    reuse_fraction: float = 0.5
    min_effective_samples: int = 50
    max_weight_ratio: float = 10.0
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reuse_fraction` | `float` | `0.5` | Fraction of estimate from cached samples |
| `min_effective_samples` | `int` | `50` | Minimum ESS for reuse |
| `max_weight_ratio` | `float` | `10.0` | Maximum importance weight ratio |

## Algorithm

### Importance Weighting

When parameters change from θ_old to θ_new, sample weights are adjusted:

```
w_i ∝ exp(-τ × d_param × |E_i - E_mean|)
```

where:
- `d_param = ‖θ_new - θ_old‖` (parameter distance)
- `E_i` is the energy of sample i
- `τ` is the Boltzmann temperature

### Effective Sample Size

The ESS measures weight concentration:

```
ESS = (Σ w_i)² / Σ w_i²
```

Reuse only if ESS ≥ min_effective_samples.

### Sample Merging

Fresh and cached samples are combined:

```
merged_weights = [
    fresh_weights × (1 - reuse_fraction),
    cached_weights × reuse_fraction
]
```

## Call Graph

```
_WarmstartHandler
    │
    ├─► on_samples_collected(ctx)
    │   ├─► should_reuse(new_params, tau)
    │   │   └─► compute_importance_weights()
    │   │       └─► Check ESS ≥ threshold
    │   │
    │   └─► [if reuse] merge_samples()
    │       ├─► get_reweighted_samples()
    │       └─► Concatenate fresh + cached
    │
    └─► on_evaluation_complete(ctx, energy)
        └─► cache_samples(params, counts, features, energies)
```

### Handler Lifecycle

```
Iteration k:
    1. Run circuit → fresh samples
    2. on_samples_collected():
       - Check if cache exists and ESS is sufficient
       - Merge fresh + reweighted cached samples
    3. Compress merged samples → energy
    4. on_evaluation_complete():
       - Cache current samples for iteration k+1

Iteration k+1:
    - Cached samples from k are available for reuse
```

## Methods

### `cache_samples()`

```python
def cache_samples(
    params: NDArray,
    counts: dict[str, int],
    features: NDArray,
    energies: NDArray,
) -> None
```

Store samples for future reuse.

### `should_reuse()`

```python
def should_reuse(
    new_params: NDArray,
    tau: float = 1.0,
) -> bool
```

Returns True if:
1. Cache exists
2. Effective sample size ≥ threshold
3. Parameter change is not too large

### `compute_importance_weights()`

```python
def compute_importance_weights(
    new_params: NDArray,
    tau: float = 1.0,
) -> tuple[NDArray, float]
```

Returns (weights, effective_sample_size).

### `merge_samples()`

```python
def merge_samples(
    fresh_features, fresh_energies, fresh_counts,
    cached_features, cached_energies, cached_weights,
) -> tuple[NDArray, NDArray, NDArray]
```

Combine fresh and cached with appropriate weighting.

## Usage Example

```python
from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.strategies import WarmstartConfig

config = HGLEConfig(
    warmstart=WarmstartConfig(
        reuse_fraction=0.4,
        min_effective_samples=100,
    )
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

## When to Use

**Recommended when:**
- Circuit evaluation is expensive (hardware or large simulation)
- Optimizer takes small parameter steps
- Sample budget is limited

**Not recommended when:**
- Parameters change dramatically between iterations
- Sample freshness is critical
- Memory is constrained

## Trade-offs

| reuse_fraction | Fresh Samples | Accuracy | Staleness Risk |
|----------------|---------------|----------|----------------|
| 0.0 | 100% | Highest | None |
| 0.3 | 70% | High | Low |
| 0.5 | 50% | Medium | Medium |
| 0.7 | 30% | Lower | High |

## Navigation

- **Used by:** [HGLESampler](./layer2_sampler.md) (via handler pipeline)
- **Config:** [configs.py](./strategies_configs.md)
- **Related:** [AdaptiveShotsHandler](./handlers_adaptive_shots.md)
- **Parent:** [Architecture Overview](./README.md)
