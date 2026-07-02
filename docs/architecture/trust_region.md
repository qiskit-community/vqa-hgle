# Trust Region Optimizer (Support Module)

**File:** `qiskit_addon_hgle/optimizers/trust_region.py`

Trust-region optimizer tailored for HGLE's smoothed landscape.

## Overview

The trust-region optimizer is designed for the HGLE objective function, which has:
- Smooth but potentially flat regions
- Landscape smoothness controlled by compression rank
- Shot noise in gradient estimates

## Class: TrustRegionOptimizer

### Constructor

```python
TrustRegionOptimizer(
    cost_fn: Callable[[NDArray], float],
    maxiter: int = 200,
    gtol: float = 1e-5,
    initial_radius: float = 1.0,
    max_radius: float = 2.0,
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `cost_fn` | `Callable` | required | Objective function |
| `maxiter` | `int` | `200` | Maximum iterations |
| `gtol` | `float` | `1e-5` | Gradient tolerance for convergence |
| `initial_radius` | `float` | `1.0` | Initial trust region radius |
| `max_radius` | `float` | `2.0` | Maximum trust region radius |

### Algorithm

```
TRUST-REGION-STEP(x, Δ):
    1. Build quadratic model: m(p) = f(x) + g^T p + ½ p^T H p
       where g = ∇f(x), H ≈ ∇²f(x) (SR1 update)
    
    2. Solve trust-region subproblem:
       p* = argmin m(p) subject to ‖p‖ ≤ Δ
    
    3. Compute actual vs predicted reduction:
       ρ = (f(x) - f(x + p*)) / (m(0) - m(p*))
    
    4. Update x and Δ:
       if ρ > 0.75: x ← x + p*, Δ ← min(2Δ, Δ_max)
       elif ρ > 0.25: x ← x + p*
       else: Δ ← Δ/4
```

### Call Graph

```
TrustRegionOptimizer.optimize(x0)
    │
    ├─► For each iteration:
    │   │
    │   ├─► _estimate_gradient(x)
    │   │   └─► Finite differences with noise handling
    │   │
    │   ├─► _update_hessian_sr1(s, y)
    │   │   └─► Symmetric Rank-1 update
    │   │
    │   ├─► _solve_subproblem(g, H, delta)
    │   │   └─► Steihaug-Toint CG or Cauchy point
    │   │
    │   ├─► cost_fn(x + step)
    │   │
    │   ├─► _compute_ratio(actual, predicted)
    │   │
    │   └─► _update_radius(ratio)
    │
    └─► Return OptimizationResult
```

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `result` | `OptimizationResult` | Optimization result |
| `iteration` | `int` | Current iteration |
| `function_evaluations` | `int` | Total cost evaluations |

## Integration with HGLE

```python
from qiskit_addon_hgle import HGLE
from qiskit_addon_hgle.optimizers import TrustRegionOptimizer

hgle = HGLE(sampler, ansatz, cost_op)

def objective(params):
    return hgle(params)

optimizer = TrustRegionOptimizer(
    cost_fn=objective,
    maxiter=300,
    initial_radius=0.5,
)

result = optimizer.optimize(x0=initial_params)
```

## SR1 Hessian Update

The Symmetric Rank-1 (SR1) update:

```
H_{k+1} = H_k + (y - H_k s)(y - H_k s)^T / (y - H_k s)^T s
```

where:
- `s = x_{k+1} - x_k` (step)
- `y = g_{k+1} - g_k` (gradient difference)

SR1 is preferred over BFGS for HGLE because:
1. Can capture negative curvature
2. Better handles noisy gradients
3. More stable with smoothed landscapes

## Subproblem Solvers

### Steihaug-Toint CG (Default)

Truncated conjugate gradient that respects the trust region boundary.

```
_solve_subproblem_cg(g, H, delta, max_cg_iters)
```

### Cauchy Point (Fallback)

Simple steepest descent to the trust region boundary.

```
_solve_subproblem_cauchy(g, H, delta)
```

Used when CG fails or for the first few iterations.

## Convergence Criteria

The optimizer stops when any of:
1. `‖g‖ < gtol` — gradient norm below tolerance
2. `iterations >= maxiter` — iteration limit
3. `Δ < Δ_min` — trust region collapsed
4. `|f_new - f_old| < ftol` — function value stagnant

## Comparison with Other Optimizers

| Optimizer | Gradient-Free | Handles Noise | Trust Region |
|-----------|---------------|---------------|--------------|
| TrustRegion | No | Yes (SR1) | Yes |
| COBYLA | Yes | Moderate | Yes |
| SPSA | Yes | Yes | No |
| L-BFGS-B | No | No | No |

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| `numpy` | `np` | Linear algebra |
| `scipy.optimize` | `OptimizeResult` | Result container |

## Usage with HGLE Layers

```
HGLE (Layer 4)
    │
    └─► Uses scipy.optimize.minimize by default
        but can accept custom optimizer:
        
        result = minimize(
            hgle,
            x0,
            method=trust_region_method,  # Custom
        )
```

## Navigation

- **Called by:** [HGLE](./layer4_hgle.md) (when used as custom optimizer)
- **Calls:** User-provided cost function
- **Parent:** [Architecture Overview](./README.md)
