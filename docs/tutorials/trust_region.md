# Trust-Region Optimization Tutorial

HGLE provides two trust-region optimizers designed for derivative-free QAOA optimization. This tutorial covers their usage and differences.

## Why Trust-Region for QAOA?

Trust-region methods are well-suited for QAOA optimization because:

1. **Derivative-free:** QAOA energy landscapes don't have analytical gradients
2. **Noisy-tolerant:** Trust regions handle noisy function evaluations
3. **Local convergence:** Good convergence properties near local minima
4. **Adaptive step size:** Automatically adjusts step size based on model quality

## HGLETrustRegion (Simple)

The built-in `HGLETrustRegion` uses a simple probe-based approach:

### With StatevectorSampler (small systems, <= 6 qubits)

```python
import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import (
    HGLESampler,
    HGLEConfig,
    HGLETrustRegion,
    TrustRegionConfig,
)

# Set up problem
cost_op = ...  # Your cost operator
ansatz = QAOAAnsatz(cost_op, reps=2)
sampler = StatevectorSampler()

# Create HGLE sampler as objective
hgle = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(n_samples=1024))
```

### With AerSampler (larger systems, recommended for > 6 qubits)

```python
import numpy as np
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_addon_hgle import (
    HGLESampler,
    HGLEConfig,
    HGLETrustRegion,
    TrustRegionConfig,
)

# Set up problem
cost_op = ...  # Your cost operator
ansatz_raw = QAOAAnsatz(cost_op, reps=2)

# Transpile for Aer (required for QAOAAnsatz)
ansatz = transpile(
    ansatz_raw,
    basis_gates=["cx", "u3", "rz", "rx", "ry"]
)

sampler = AerSampler()

# Create HGLE sampler as objective
hgle = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(n_samples=1024))

# Configure trust region
tr_config = TrustRegionConfig(
    initial_radius=0.5,    # Starting trust region size
    max_radius=2.0,        # Maximum radius
    min_radius=1e-4,       # Convergence threshold
    eta_accept=0.1,        # Minimum ratio to accept step
    eta_good=0.75,         # Ratio for expanding trust region
    max_iterations=50,     # Maximum iterations
    gradient_tol=1e-4,     # Gradient norm tolerance
)

# Create optimizer
optimizer = HGLETrustRegion(hgle, n_params=ansatz.num_parameters, config=tr_config)

# Run optimization
x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
result = optimizer.minimize(x0, track_history=True)

print(f"Optimal energy: {result.optimal_value:.4f}")
print(f"Iterations: {result.n_iterations}")
print(f"Converged: {result.converged}")
```

### How It Works

1. **Generate probes:** Creates 2n+1 points around current position (center + coordinate directions)
2. **Fit quadratic model:** Uses least-squares to fit g'x + (1/2)x'Hx
3. **Solve subproblem:** Uses dogleg method to find step within trust region
4. **Update:** Accept/reject step based on actual vs predicted reduction

## DFOTrustRegion (Advanced)

`DFOTrustRegion` implements the Conn-Scheinberg-Vicente algorithm with more sophisticated model building:

```python
from qiskit_addon_hgle import DFOTrustRegion, DFOConfig

# Configure DFO
dfo_config = DFOConfig(
    initial_radius=1.0,    # Starting trust region size
    max_radius=100.0,      # Maximum radius
    min_radius=1e-10,      # Convergence threshold
    shrink_factor=0.8,     # Radius shrink on bad step
    expand_factor=1.5,     # Radius expand on good step
    eta_reject=0.0,        # Below this, reject step
    eta_accept=0.25,       # Above this, accept step
    eta_good=0.75,         # Above this, expand radius
    gradient_tol=1e-4,     # Gradient norm tolerance
    max_iterations=100,    # Maximum function evaluations
)

# Create optimizer
optimizer = DFOTrustRegion(hgle, n_params=ansatz.num_parameters, config=dfo_config)

# Run optimization
result = optimizer.minimize(x0, track_history=True)

print(f"Optimal energy: {result.optimal_value:.4f}")
print(f"Iterations: {result.n_iterations}")
```

### DFO Advantages

1. **Frobenius norm minimization:** For underdetermined systems (fewer points than needed for full quadratic), minimizes ||H||_F subject to interpolation conditions. This produces a unique, well-conditioned model.

2. **Eigenvalue-based subproblem:** Solves the trust-region subproblem using eigenvalue decomposition, properly handling indefinite Hessians.

3. **Sample set geometry:** Manages the interpolation point set to maintain good geometry for model building.

## Comparing Optimizers

```python
# Run both optimizers on same problem
x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

# HGLETrustRegion
hgle.reset()
tr = HGLETrustRegion(hgle, n_params=ansatz.num_parameters)
tr_result = tr.minimize(x0.copy())

# DFOTrustRegion  
hgle.reset()
dfo = DFOTrustRegion(hgle, n_params=ansatz.num_parameters)
dfo_result = dfo.minimize(x0.copy())

print(f"HGLETrustRegion: E={tr_result.optimal_value:.4f}, iter={tr_result.n_iterations}")
print(f"DFOTrustRegion:  E={dfo_result.optimal_value:.4f}, iter={dfo_result.n_iterations}")
```

### When to Use Which

| Optimizer | Best For |
|-----------|----------|
| **HGLETrustRegion** | Quick optimization, small parameter count, smooth landscapes |
| **DFOTrustRegion** | Difficult landscapes, higher dimensions, need robustness |

## Tracking Optimization History

Both optimizers support history tracking:

```python
result = optimizer.minimize(x0, track_history=True)

# Access history
for i, (params, value, radius) in enumerate(zip(
    result.param_history,
    result.value_history, 
    result.radius_history
)):
    print(f"Iter {i}: E={value:.4f}, radius={radius:.4f}")
```

## Combining with Strategies

Trust-region optimizers work well with HGLE strategies:

```python
from qiskit_addon_hgle import WarmstartConfig, SurrogateConfig

config = HGLEConfig(
    n_samples=1024,
    warmstart=WarmstartConfig(reuse_fraction=0.5),
    surrogate=SurrogateConfig(threshold=0.1),
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
optimizer = DFOTrustRegion(hgle, n_params=ansatz.num_parameters)

result = optimizer.minimize(x0)
```

## Running the Benchmark

Compare optimizers on your problem:

```bash
python experiments/benchmark_dfo_optimizer.py
```

This compares:
- DFOTrustRegion
- HGLETrustRegion
- scipy COBYLA

on MaxCut problems of various sizes.
