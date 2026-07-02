# AdaptiveRankCompression (Strategy)

**File:** `qiskit_addon_hgle/strategies/adaptive_rank.py`

VC-adaptive rank selection based on κ_r threshold.

## Overview

AdaptiveRankCompression automatically selects the minimum compression rank that achieves a target residual fraction κ_r. This follows the VC dimension analysis from the theoretical framework.

## Class: AdaptiveRankCompression

### Constructor

```python
@dataclass
class AdaptiveRankCompression:
    kappa_threshold: float = 0.3
    min_rank: int = 2
    max_rank: int = 50
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `kappa_threshold` | `float` | `0.3` | Target maximum κ_r |
| `min_rank` | `int` | `2` | Minimum rank to try |
| `max_rank` | `int` | `50` | Maximum rank to try |

### Algorithm

```
ADAPTIVE-RANK-SELECTION(A, energies, coefficients):
    1. Compute full SVD: U, S, Vt = svd(A)
    
    2. For r = min_rank to max_rank:
       a. V_r = Vt[:r, :]
       b. c_r = V_r^T @ (V_r @ c)
       c. κ_r = ‖c - c_r‖ / ‖c‖
       d. If κ_r ≤ threshold: break
    
    3. Use best_rank for compression
    
    4. Return CompressionResult(energy, κ_r, rank)
```

### Call Graph

```
AdaptiveRankCompression.compress(A, energies, coefficients)
    │
    ├─► safe_svd(A, full_matrices=False)
    │   └─► U, S, Vt
    │
    ├─► For r in range(min_rank, max_rank + 1):
    │   ├─► V_r = Vt[:r, :]
    │   ├─► c_r = V_r.T @ (V_r @ coefficients)
    │   ├─► κ_r = ‖c - c_r‖ / ‖c‖
    │   └─► Break if κ_r ≤ kappa_threshold
    │
    ├─► U_r = U[:, :best_rank]
    ├─► leverage_scores = Σ U_r²
    ├─► weights = leverage / Σ leverage
    ├─► energy = Σ weights * energies
    │
    └─► Return CompressionResult
```

## Theoretical Basis

From the VC dimension analysis:

**Theorem:** The VC dimension of the HGLE hypothesis class scales as:
```
d_VC = O(r × log(n))
```

where r is the compression rank and n is the number of qubits.

**Implication:** Lower rank → lower generalization error, but at the cost of higher compression bias (κ_r).

The optimal trade-off satisfies:
```
κ_r* = argmin_r [ κ_r² + C × r × log(n) / m ]
```

where m is the sample count and C is a problem-dependent constant.

## Comparison with Fixed Rank

| Approach | Pros | Cons |
|----------|------|------|
| Fixed Rank | Predictable, fast | May over/under-compress |
| Adaptive Rank | Auto-tuned κ_r | Linear scan overhead |

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [linalg.py](./linalg.md) | `safe_svd` | SVD computation |
| [compression.py](./compression.md) | `CompressionResult` | Return type |

## Usage Example

```python
from qiskit_addon_hgle import HGLESampler, AdaptiveRankCompression

# Aim for κ_r ≤ 0.2
strategy = AdaptiveRankCompression(kappa_threshold=0.2, max_rank=30)

hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)

result = hgle(params)
print(f"Selected rank: {result.rank}, κ_r: {result.kappa_r:.4f}")
```

## When to Use

**Recommended when:**
- Problem structure varies across instances
- Manual rank tuning is impractical
- κ_r consistency is more important than speed

**Consider alternatives when:**
- Fixed rank is known to work well
- Evaluation overhead is critical
- Very large feature matrices (full SVD expensive)

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md)
- **Calls:** [linalg.py](./linalg.md) (safe_svd)
- **Related:** [LeverageCompression](./strategies_leverage.md) (fixed rank)
- **Parent:** [Architecture Overview](./README.md)
