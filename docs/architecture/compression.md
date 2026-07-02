# compression.py (Layer 1)

**File:** `qiskit_addon_hgle/compression.py`

Core HGLE compression functions using leverage-score sampling. This is the fundamental computational layer.

## Overview

This module implements the mathematical core of HGLE:
1. Compute truncated SVD of feature matrix
2. Calculate leverage scores from left singular vectors
3. Compute residual fraction κ_r
4. Return weighted energy estimate

## Main Function: `compress_feature_matrix()`

```python
def compress_feature_matrix(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    *,
    rank: int | None = None,
    rank_fraction: float = 0.5,
) -> CompressionResult
```

### Purpose
Compress the feature matrix using truncated SVD and compute the HGLE energy estimate.

### Algorithm

```
1. Compute rank if not specified:
   rank = max(1, int(rank_fraction * n_features))

2. Truncated SVD:
   U, S, Vt = safe_svd(A)
   U_r = U[:, :rank]
   V_r = Vt[:rank, :]

3. Leverage scores:
   leverage_scores = Σ_j U_r[i,j]²  (row-wise sum of squares)

4. Residual fraction:
   c_r = V_r.T @ (V_r @ c)
   κ_r = ‖c - c_r‖ / ‖c‖

5. Energy estimate:
   weights = leverage_scores / Σ leverage_scores
   energy = Σ weights * energies
```

### Call Graph

```
compress_feature_matrix(A, energies, coefficients)
    │
    ├─► safe_svd(A, full_matrices=False)
    │   └─► See linalg.md
    │
    ├─► U_r = U[:, :rank]
    │   V_r = Vt[:rank, :]
    │
    ├─► leverage_scores = np.sum(U_r**2, axis=1)
    │
    ├─► c_r = V_r.T @ (V_r @ coefficients)
    │   kappa_r = ‖coefficients - c_r‖ / ‖coefficients‖
    │
    ├─► weights = leverage_scores / sum(leverage_scores)
    │   energy = np.sum(weights * energies)
    │
    └─► Return CompressionResult
        ├── energy: float
        ├── kappa_r: float
        ├── rank: int
        ├── singular_values: NDArray
        └── leverage_scores: NDArray
```

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `A` | `NDArray` | Feature matrix (n_samples × n_features), rows weighted by √count |
| `energies` | `NDArray` | Energy for each unique bitstring |
| `coefficients` | `NDArray` | Hamiltonian coefficient vector |
| `rank` | `int \| None` | Target SVD rank |
| `rank_fraction` | `float` | Fraction of features if rank is None |

### Returns

`CompressionResult` dataclass with:
- `energy`: Compressed energy estimate
- `kappa_r`: Residual fraction in [0, 1]
- `rank`: Actual rank used
- `singular_values`: Full SVD spectrum
- `leverage_scores`: Per-sample importance scores

## Supporting Functions

### `compute_leverage_scores()`

```python
def compute_leverage_scores(
    A: NDArray[np.float64],
    *,
    rank: int | None = None,
) -> NDArray[np.float64]
```

Compute leverage scores for rows of a feature matrix.

**Mathematical definition:**
```
leverage_score[i] = Σ_j U_r[i,j]²
```

where U_r is the truncated left singular vectors.

### `compute_effective_rank()`

```python
def compute_effective_rank(A: NDArray[np.float64]) -> float
```

Compute effective rank using participation ratio:
```
r_eff = (Σσ²)² / Σσ⁴
```

### `compute_kappa_r()`

```python
def compute_kappa_r(
    coefficients: NDArray[np.float64],
    V_r: NDArray[np.float64],
) -> float
```

Compute the residual fraction:
```
κ_r = ‖c - V_r V_r^T c‖ / ‖c‖
```

### `hgle_energy_estimate()`

```python
def hgle_energy_estimate(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    weights: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    *,
    rank: int,
    eps: float = 0.3,
    delta: float = 0.1,
    c: float = 3.0,
    seed: int | None = None,
) -> tuple[float, NDArray, NDArray]
```

Full HGLE algorithm with subsampling based on leverage scores (matching original hgle_qaoa implementation).

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [linalg.py](./linalg.md) | `safe_svd` | Robust SVD computation |

## Data Class: CompressionResult

```python
@dataclass(frozen=True)
class CompressionResult:
    energy: float           # Compressed energy estimate
    kappa_r: float          # Residual fraction [0, 1]
    rank: int               # Actual SVD rank used
    singular_values: NDArray  # Full spectrum
    leverage_scores: NDArray  # Per-sample scores
```

## Mathematical Background

### Leverage Scores

Leverage scores measure how "important" each sample is for the low-rank approximation. Given the truncated SVD `A ≈ U_r S_r V_r^T`:

```
leverage[i] = ‖U_r[i, :]‖² = Σ_j U_r[i,j]²
```

Key properties:
- Sum to rank: `Σ leverage[i] = rank`
- In [0, 1] each
- Higher score = more influential sample

### Residual Fraction (κ_r)

Measures how well the coefficient vector c lies in the compressed subspace:

```
κ_r = ‖c - proj_{V_r}(c)‖ / ‖c‖
     = ‖c - V_r V_r^T c‖ / ‖c‖
```

Interpretation:
- κ_r = 0: c perfectly represented (no compression loss)
- κ_r = 1: c orthogonal to compressed subspace (total loss)
- Lower is better

## Navigation

- **Called by:** [LeverageCompression](./strategies_leverage.md), [HGLESampler](./layer2_sampler.md)
- **Calls:** [linalg.py](./linalg.md)
- **Parent:** [Architecture Overview](./README.md)
