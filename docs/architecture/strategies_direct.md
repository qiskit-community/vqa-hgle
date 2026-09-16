# DirectCompression (Strategy)

**File:** `qiskit_addon_hgle/strategies/direct.py`

Direct sample mean estimation without compression (full-fidelity baseline).

## Overview

DirectCompression provides unbiased energy estimates by computing a Boltzmann-weighted sample mean, without any SVD-based compression. It trades variance reduction for zero compression bias — useful whenever precision matters more than shot efficiency.

## Class: DirectCompression

### Constructor

```python
@dataclass
class DirectCompression:
    tau: float = 1.0
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tau` | `float` | `1.0` | Boltzmann temperature for weighting |

### Algorithm

```
DIRECT-ESTIMATION(A, energies, coefficients):
    1. Compute Boltzmann weights:
       w_t = exp(-τ * (E_t - E_min)) / Z
    
    2. Compute weighted mean:
       E_D = Σ w_t * E_t
    
    3. Return with κ_r = 0 (no compression bias)
```

### Call Graph

```
DirectCompression.compress(A, energies, coefficients)
    │
    ├─► _compute_boltzmann_weights(energies)
    │   ├─► e_min = min(energies)
    │   ├─► log_weights = -τ * (energies - e_min)
    │   ├─► log_weights -= max(log_weights)  # stability
    │   └─► weights = softmax(log_weights)
    │
    ├─► energy = dot(weights, energies)
    │
    └─► Return CompressionResult(energy, kappa_r=0.0)
```

## Properties

| Property | Value | Description |
|----------|-------|-------------|
| κ_r | 0.0 | Zero compression bias |
| Variance | High | No variance reduction |
| Bias | Zero | Unbiased estimate |

## Boltzmann Weighting

The temperature τ controls weight concentration:

| τ Value | Effect |
|---------|--------|
| τ → 0 | Uniform weights (sample mean) |
| τ = 1 | Moderate concentration on low energies |
| τ → ∞ | All weight on minimum energy sample |

```python
# More uniform weighting
strategy = DirectCompression(tau=0.1)

# Strong focus on low-energy samples
strategy = DirectCompression(tau=5.0)
```

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [compression.py](./compression.md) | `CompressionResult` | Return type |

## Usage Example

```python
from qiskit_addon_hgle import HGLESampler, DirectCompression

# Standard direct estimation
strategy = DirectCompression(tau=1.0)

hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)
```

## When to Use

**Recommended when:**
- Need unbiased estimates
- Final refinement phase
- Validating compressed estimates
- Shot budget is not limiting

**Consider alternatives when:**
- Variance is problematic (use [LeverageCompression](./strategies_leverage.md))
- Shot budget is limited and some compression bias is acceptable

## Comparison with Other Strategies

| Strategy | κ_r | Variance | Use Case |
|----------|-----|----------|----------|
| Direct | 0 | High | Unbiased refinement, ample shot budget |
| Leverage (SVD) | Data-dependent | Low | Shot-limited exploration |

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md)
- **Calls:** NumPy (weighted mean)
- **Parent:** [Architecture Overview](./README.md)
