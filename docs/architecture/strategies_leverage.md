# LeverageCompression (Strategy)

**File:** `qiskit_addon_hgle/strategies/leverage.py`

Default HGLE compression strategy using leverage scores from truncated SVD.

## Class: LeverageCompression

### Purpose
This is the standard HGLE compression strategy implementing the core algorithm from the paper. It wraps the `compress_feature_matrix` function from the compression module.

### Interface

```python
@dataclass
class LeverageCompression:
    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult
```

### Call Graph

```
LeverageCompression.compress(A, energies, coefficients)
    │
    └─► compress_feature_matrix(A, energies, coefficients, rank, rank_fraction)
        │
        ├─► safe_svd(A)
        │
        ├─► Compute leverage scores
        │
        ├─► Compute κ_r
        │
        └─► Return CompressionResult
```

## Strategy Protocol

All compression strategies implement this interface:

```python
class CompressionStrategy(Protocol):
    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        ...
```

## Available Strategies

| Strategy | Description | κ_r Behavior |
|----------|-------------|--------------|
| **LeverageCompression** | SVD-based (default) | Data-dependent |
| [ParityBasisCompression](./strategies_parity.md) | Walsh-Hadamard basis | κ_r = 0 exactly |
| [AdaptiveRankCompression](./strategies_adaptive.md) | VC-adaptive rank | Threshold-based |
| [DirectCompression](./strategies_direct.md) | No compression | N/A (baseline) |
| [CachedCompression](./strategies_cached.md) | SVD caching | Same as Leverage |
| [AdaptiveMultiFidelityCompression](./strategies_multifidelity.md) | Dynamic blending | Adaptive |

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [compression.py](./compression.md) | `compress_feature_matrix` | Core algorithm |
| [compression.py](./compression.md) | `CompressionResult` | Return type |

## Usage Example

```python
from qiskit_addon_hgle import HGLESampler, LeverageCompression

# Explicit strategy (same as default)
strategy = LeverageCompression()
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)

# Or just use default
hgle = HGLESampler(sampler, ansatz, cost_op)  # LeverageCompression is default
```

## Algorithm Summary

1. **Input:** Feature matrix A (n_samples × n_features), energies, coefficients
2. **SVD:** A ≈ U_r S_r V_r^T (truncated at rank r)
3. **Leverage scores:** `leverage[i] = Σ_j U_r[i,j]²`
4. **Residual:** `κ_r = ‖c - V_r V_r^T c‖ / ‖c‖`
5. **Energy:** `E = Σ (leverage[i] / Σ leverage) * energy[i]`

## When to Use

**Recommended for:**
- General MaxCut and Ising problems
- Unknown problem structure
- When κ_r < 0.5 is acceptable

**Consider alternatives when:**
- κ_r consistently high (>0.5) → Try [ParityBasis](./strategies_parity.md)
- Need bias-free estimate → Try [Direct](./strategies_direct.md)
- Problem-dependent tuning needed → Try [AdaptiveRank](./strategies_adaptive.md)

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md)
- **Calls:** [compression.py](./compression.md)
- **Related:** [Other strategies](./README.md#compression-strategies)
- **Parent:** [Architecture Overview](./README.md)
