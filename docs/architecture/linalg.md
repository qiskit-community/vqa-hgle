# linalg.py (Support Module)

**File:** `qiskit_addon_hgle/linalg.py`

Linear algebra utilities with optional GPU acceleration for SVD computation.

## Overview

This module provides a robust SVD implementation that:
1. Automatically selects the best available backend (CuPy GPU → NumPy CPU)
2. Handles numerical edge cases gracefully
3. Provides consistent interface across backends

## Main Function: `safe_svd()`

```python
def safe_svd(
    A: NDArray[np.float64],
    full_matrices: bool = True,
) -> tuple[NDArray, NDArray, NDArray]
```

### Purpose
Compute SVD with automatic fallback and numerical safeguards.

### Algorithm

```
1. Try GPU (CuPy) if available and matrix is large enough
   └─► cp.linalg.svd(A_gpu)
   
2. If GPU fails or unavailable, try NumPy
   └─► np.linalg.svd(A)
   
3. If both fail, try SciPy with driver fallback
   └─► scipy.linalg.svd(A, lapack_driver='gesvd')
   
4. Handle numerical issues:
   - Replace NaN/Inf in result with zeros
   - Ensure non-negative singular values
```

### Call Graph

```
safe_svd(A, full_matrices)
    │
    ├─► [if CuPy available and A large]
    │   ├─► A_gpu = cp.asarray(A)
    │   ├─► U, S, Vt = cp.linalg.svd(A_gpu)
    │   └─► Return cp.asnumpy(U), cp.asnumpy(S), cp.asnumpy(Vt)
    │
    ├─► [else: NumPy]
    │   └─► Return np.linalg.svd(A, full_matrices)
    │
    └─► [on error: SciPy fallback]
        └─► Return scipy.linalg.svd(A, lapack_driver='gesvd')
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `A` | `NDArray` | required | Input matrix |
| `full_matrices` | `bool` | `True` | Whether to compute full U, Vt |

### Returns

| Return | Type | Description |
|--------|------|-------------|
| `U` | `NDArray` | Left singular vectors |
| `S` | `NDArray` | Singular values (1D array) |
| `Vt` | `NDArray` | Right singular vectors (transposed) |

## Utility Functions

### `is_gpu_available()`

```python
def is_gpu_available() -> bool
```

Check if CuPy is installed and GPU is accessible.

### `get_svd_backend()`

```python
def get_svd_backend() -> str
```

Returns `"cupy"` if GPU available, else `"numpy"`.

## GPU Acceleration

When CuPy is installed and a GPU is available:
- SVD computation is 10-100× faster for large matrices
- Automatic CPU↔GPU data transfer
- Transparent fallback on GPU errors

### Installation

```bash
# For CUDA 11.x
pip install cupy-cuda11x

# For CUDA 12.x
pip install cupy-cuda12x
```

## Numerical Robustness

The function handles several edge cases:
1. **Near-zero rows/columns:** May cause SVD to fail
2. **Ill-conditioned matrices:** Large condition number
3. **NaN/Inf values:** Replaced with zeros in output
4. **Empty matrices:** Returns empty arrays

## Usage in HGLE

```
compress_feature_matrix()
    └─► safe_svd(A, full_matrices=False)
        └─► U_r = U[:, :rank]
            S_r = S[:rank]
            V_r = Vt[:rank, :]
```

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| `numpy` | `np` | Default backend |
| `scipy.linalg` | `svd` | Fallback with different driver |
| `cupy` (optional) | `cp` | GPU acceleration |

## Performance Notes

| Matrix Size | NumPy | CuPy (GPU) |
|-------------|-------|------------|
| 100 × 50 | 0.5ms | 2ms (overhead) |
| 1000 × 500 | 50ms | 5ms |
| 5000 × 2000 | 2s | 100ms |

GPU is faster for matrices with > ~50,000 elements.

## Navigation

- **Called by:** [compression.py](./compression.md), [diagnostics.py](./diagnostics.md)
- **Calls:** NumPy, SciPy, CuPy
- **Parent:** [Architecture Overview](./README.md)
