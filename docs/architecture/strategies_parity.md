# ParityBasisCompression (Strategy)

**File:** `qiskit_addon_hgle/strategies/parity_basis.py`

Compression using the parity (Walsh-Hadamard) basis for exact coefficient representation.

## Overview

Parity-Basis compression exploits the fact that Ising Hamiltonians have sparse coefficient vectors in the parity basis. This guarantees κ_r = 0 when the rank equals the Hamiltonian support size.

## Mathematical Background

For an Ising Hamiltonian with coefficient vector c:
```
c = [h_1, h_2, ..., h_n, J_12, J_13, ...]
```

In the parity basis (Walsh-Hadamard transform), c has sparse support:
- Identity term: always present
- Single-Z terms: n terms
- ZZ terms: number of edges

**Key property:** At rank r = |support(c)|, the parity-basis representation achieves κ_r = 0 exactly, independent of the sampling distribution.

## Class: ParityBasisCompression

### Constructor

```python
ParityBasisCompression(
    rank_mode: str = "exact",
    smoothing_rank: int | None = None,
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `rank_mode` | `str` | `"exact"` | `"exact"` (κ_r=0) or `"top_k"` (controllable smoothing) |
| `smoothing_rank` | `int` | `None` | Rank for `"top_k"` mode |

### Modes

**exact mode (default):**
- Uses full parity basis for coefficients
- Guarantees κ_r = 0
- Rank = Hamiltonian support size

**top_k mode:**
- Keeps only top-k parity components by magnitude
- Introduces controlled smoothing
- κ_r > 0 but predictable

### Call Graph

```
ParityBasisCompression.compress(A, energies, coefficients)
    │
    ├─► Build parity basis matrix W (Walsh-Hadamard)
    │   └─► W[i,j] = (-1)^(popcount(i & j))
    │
    ├─► Transform coefficients: c_parity = W @ coefficients
    │
    ├─► [if rank_mode == "exact"]
    │   └─► Keep all non-zero components
    │
    ├─► [if rank_mode == "top_k"]
    │   └─► Keep top smoothing_rank components by |c_parity|
    │
    ├─► Compute energy using parity-weighted samples
    │
    └─► Return CompressionResult(energy, kappa_r=0)
```

## Comparison with Leverage Compression

| Aspect | LeverageCompression | ParityBasisCompression |
|--------|--------------------|-----------------------|
| κ_r | Data-dependent | 0 (exact mode) |
| Rank | User-specified | Hamiltonian support |
| Variance | Lower | Higher |
| Bias | Possible | None (exact mode) |

## Theoretical Guarantee

**Corollary 4.9 from paper:** For uniform edge weights (all J_ij = J):

```
κ_r = √(1 - r / (n + m))
```

where:
- n = number of qubits
- m = number of edges
- r = compression rank

At r = n + m (full support), κ_r = 0.

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [compression.py](./compression.md) | `CompressionResult` | Return type |

## Usage Example

```python
from qiskit_addon_hgle import HGLESampler, ParityBasisCompression

# Exact mode (κ_r = 0)
strategy = ParityBasisCompression(rank_mode="exact")

# Controllable smoothing
strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=10)

hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)
```

## When to Use

**Recommended when:**
- Hamiltonian structure is known and sparse
- Need zero-bias estimates
- κ_r is consistently high with LeverageCompression

**Consider alternatives when:**
- Unknown Hamiltonian structure
- High variance is problematic
- Hamiltonian has dense support

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md), [AdaptiveMultiFidelityCompression](./strategies_multifidelity.md)
- **Calls:** [compression.py](./compression.md) (CompressionResult)
- **Parent:** [Architecture Overview](./README.md)
