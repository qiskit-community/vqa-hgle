# CachedCompression (Strategy)

**File:** `qiskit_addon_hgle/strategies/cached.py`

SVD-caching compression strategy for improved efficiency.

## Overview

CachedCompression wraps the leverage compression algorithm with an LRU-style cache that reuses SVD decompositions when consecutive feature matrices are similar. This significantly reduces computation time during optimization.

## Class: CachedCompression

### Constructor

```python
@dataclass
class CachedCompression:
    cache_threshold: float = 0.1
    max_cache_size: int = 5
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cache_threshold` | `float` | `0.1` | Max relative Frobenius norm difference for reuse |
| `max_cache_size` | `int` | `5` | Maximum cached SVDs to keep |

### Algorithm

```
CACHED-COMPRESS(A, energies, coefficients, rank):
    1. Check cache for similar matrix:
       For each cached (A_old, U, S, Vt):
           diff = ‖A - A_old‖_F / ‖A‖_F
           If diff < cache_threshold:
               Use cached (U, S, Vt)
               GOTO step 3
    
    2. Compute new SVD and cache it:
       U, S, Vt = safe_svd(A)
       cache.append((A, U, S, Vt))
       Evict oldest if cache full
    
    3. Apply rank truncation and compute energy:
       U_r, V_r = U[:, :r], Vt[:r, :]
       leverage = Σ U_r²
       κ_r = ‖c - V_r^T V_r c‖ / ‖c‖
       energy = weighted_mean(energies, leverage)
    
    4. Return CompressionResult
```

### Call Graph

```
CachedCompression.compress(A, energies, coefficients)
    │
    ├─► _find_cached_svd(A)
    │   ├─► A_norm = ‖A‖_F
    │   └─► For each cache_entry:
    │       ├─► Check shape match
    │       ├─► diff = ‖A - A_cached‖_F / A_norm
    │       └─► Return (U, S, Vt) if diff < threshold
    │
    ├─► [if cache miss] safe_svd(A, full_matrices=False)
    │   └─► _cache_svd(A, U, S, Vt)
    │
    ├─► U_r = U[:, :rank]
    ├─► V_r = Vt[:rank, :]
    ├─► leverage_scores = Σ U_r²
    ├─► κ_r = ‖c - V_r^T V_r c‖ / ‖c‖
    ├─► energy = Σ (leverage / Σ leverage) * energies
    │
    └─► Return CompressionResult
```

## Cache Behavior

### Cache Hit Conditions

A cached SVD is reused when:
1. Matrix shapes match exactly
2. Relative Frobenius difference < threshold

```
relative_diff = ‖A_new - A_cached‖_F / ‖A_new‖_F
```

### Cache Eviction

FIFO (First-In-First-Out) policy:
- When cache is full, oldest entry is evicted
- No access-time tracking (simpler than LRU)

### Performance Impact

| Scenario | SVD Calls | Speedup |
|----------|-----------|---------|
| No cache | N | 1× |
| 50% hit rate | N/2 | ~2× |
| 90% hit rate | N/10 | ~10× |

## Cache Tuning

### Conservative (fewer hits, more accurate)

```python
strategy = CachedCompression(cache_threshold=0.05)
```

### Aggressive (more hits, potential accuracy loss)

```python
strategy = CachedCompression(cache_threshold=0.2, max_cache_size=10)
```

## Methods

### `clear_cache()`

```python
def clear_cache(self) -> None
```

Clear all cached SVDs. Call between independent optimization runs.

### `cache_size` (property)

```python
@property
def cache_size(self) -> int
```

Current number of cached SVDs.

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [linalg.py](./linalg.md) | `safe_svd` | SVD computation |
| [compression.py](./compression.md) | `CompressionResult` | Return type |

## Usage Example

```python
from qiskit_addon_hgle import HGLESampler, CachedCompression

# Enable SVD caching with moderate threshold
strategy = CachedCompression(cache_threshold=0.1, max_cache_size=5)

hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)

# Run optimization (cache builds up automatically)
for i in range(100):
    energy = hgle(params[i])
    
# Check cache efficiency
print(f"Cache size: {strategy.cache_size}")

# Clear between independent runs
strategy.clear_cache()
```

## When to Use

**Recommended when:**
- Consecutive evaluations have similar feature matrices
- SVD computation is a bottleneck
- Optimization uses small parameter steps

**Not recommended when:**
- Feature matrices change dramatically between calls
- Memory is constrained (caching stores full matrices)
- Exact SVD is required every time

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md)
- **Calls:** [linalg.py](./linalg.md) (safe_svd)
- **Related:** [LeverageCompression](./strategies_leverage.md) (without caching)
- **Parent:** [Architecture Overview](./README.md)
