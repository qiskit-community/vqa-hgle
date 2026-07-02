# DirectCompression (Strategy)

**File:** `qiskit_addon_hgle/strategies/direct.py`

Direct sample mean estimation without compression (full-fidelity baseline).

## Overview

DirectCompression provides unbiased energy estimates by computing a Boltzmann-weighted sample mean. It serves as the exploitation-phase strategy in multi-fidelity optimization when precision matters more than variance reduction.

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

## Role in Multi-Fidelity Framework

Direct estimation is one of three fidelity levels:

```
Multi-Fidelity Estimator:
    E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_D
           ↑           ↑          ↑
           Low var     Zero κ_r   Zero bias
           High bias   Med var    High var
```

**Phase adaptation:**
- Early (exploration): Low α₃, high α₁
- Late (exploitation): High α₃ for precision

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

# In multi-fidelity context
from qiskit_addon_hgle import AdaptiveMultiFidelityCompression

mf_strategy = AdaptiveMultiFidelityCompression(
    initial_weights=(0.3, 0.3, 0.4),  # Higher direct weight
)
```

## When to Use

**Recommended when:**
- Need unbiased estimates
- Final refinement phase
- Validating compressed estimates
- Shot budget is not limiting

**Consider alternatives when:**
- Variance is problematic (use SVD)
- Problem has known structure (use Parity-Basis)
- Exploration phase (use multi-fidelity blend)

## Comparison with Other Strategies

| Strategy | κ_r | Variance | Use Case |
|----------|-----|----------|----------|
| Direct | 0 | High | Exploitation |
| Leverage (SVD) | Data-dependent | Low | Exploration |
| Parity-Basis | 0 (exact mode) | Medium | Known structure |

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md), [AdaptiveMultiFidelityCompression](./strategies_multifidelity.md)
- **Calls:** NumPy (weighted mean)
- **Parent:** [Architecture Overview](./README.md)
