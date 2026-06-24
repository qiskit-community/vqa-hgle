# Scaling HGLE to Large Systems

This tutorial covers best practices for using HGLE on larger quantum systems (12+ qubits).

## Performance Considerations

### Sampler Choice

The choice of sampler dramatically affects performance:

| Qubits | StatevectorSampler | AerSampler |
|--------|-------------------|------------|
| 6 | ~0.1s | ~0.005s |
| 12 | ~480s (8 min) | ~0.006s |
| 14 | hours | ~0.008s |

**Always use AerSampler for systems >6 qubits:**

```python
from qiskit_aer.primitives import SamplerV2 as AerSampler

# AerSampler requires decomposed circuits
ansatz = QAOAAnsatz(cost_op, reps=2)
decomposed = ansatz.decompose().decompose().decompose()

sampler = AerSampler()
hgle = HGLESampler(sampler, decomposed, cost_op, config=config)
```

### Sample Count

Larger systems need more samples for reliable estimates:

| System Size | Recommended n_samples |
|-------------|----------------------|
| 6-8 qubits | 512-1024 |
| 10-12 qubits | 1024-2048 |
| 14+ qubits | 2048-4096 |

```python
config = HGLEConfig(
    n_samples=2048,  # Increase for larger systems
)
```

### Optimization Iterations

Larger parameter spaces need more iterations:

```python
from scipy.optimize import minimize

result = minimize(
    hgle,
    x0,
    method='COBYLA',
    options={'maxiter': 100}  # Increase from default 50
)
```

## Strategy Tuning for Large Systems

### Layer Collapse

**Important:** Disable universal parameters for arbitrary graphs:

```python
from qiskit_addon_hgle import LayerCollapseConfig

config = HGLEConfig(
    n_samples=2048,
    layer_collapse=LayerCollapseConfig(
        n_collapse=1,
        use_universal_params=False,  # Important for non-standard graphs
    ),
)
```

The preset universal values (gamma=0.6155, beta=0.3927) were derived for 3-regular MaxCut graphs and may not generalize.

### Warmstart

Warmstart becomes more valuable on larger systems where quantum evaluations are expensive:

```python
config = HGLEConfig(
    n_samples=2048,
    warmstart=WarmstartConfig(
        reuse_fraction=0.5,
        min_effective_samples=50,
    ),
)
```

### Surrogate

Surrogate screening can significantly reduce quantum evaluations:

```python
config = HGLEConfig(
    n_samples=2048,
    surrogate=SurrogateConfig(
        threshold=0.1,
        min_observations=10,  # More observations for higher dimensions
    ),
)
```

## Complete Example: 12-Qubit MaxCut

```python
import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import SamplerV2 as AerSampler
from scipy.optimize import minimize

from qiskit_addon_hgle import (
    HGLESampler,
    HGLEConfig,
    WarmstartConfig,
    SurrogateConfig,
)

def create_random_maxcut(n_qubits, n_edges, seed=42):
    """Create random MaxCut problem."""
    np.random.seed(seed)
    edges = set()
    while len(edges) < n_edges:
        i, j = np.random.choice(n_qubits, 2, replace=False)
        edges.add((min(i, j), max(i, j)))
    
    terms = []
    for i, j in edges:
        z_str = ['I'] * n_qubits
        z_str[i] = 'Z'
        z_str[j] = 'Z'
        terms.append((''.join(z_str), 0.5))
    return SparsePauliOp.from_list(terms)

# Create 12-qubit problem
n_qubits = 12
cost_op = create_random_maxcut(n_qubits, n_edges=18)

# Create decomposed ansatz for AerSampler
ansatz = QAOAAnsatz(cost_op, reps=2)
decomposed = ansatz.decompose().decompose().decompose()

# Configure for large system
config = HGLEConfig(
    n_samples=2048,
    warmstart=WarmstartConfig(reuse_fraction=0.5),
    surrogate=SurrogateConfig(threshold=0.1, min_observations=10),
)

# Create HGLE sampler with AerSampler
sampler = AerSampler()
hgle = HGLESampler(sampler, decomposed, cost_op, config=config)

# Optimize
x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
result = minimize(
    hgle,
    x0,
    method='COBYLA',
    options={'maxiter': 100}
)

print(f"Optimal energy: {result.fun:.4f}")
print(f"Function evaluations: {result.nfev}")
```

## Memory Considerations

For very large systems, the feature matrix can become large. Monitor memory usage:

```python
# Estimate feature matrix size
n_samples = 2048
n_features = n_qubits + len(edges) + 1  # For Ising Hamiltonians
matrix_size_mb = (n_samples * n_features * 8) / (1024 * 1024)
print(f"Estimated feature matrix size: {matrix_size_mb:.1f} MB")
```

For higher-order Hamiltonians, feature count grows combinatorially with locality.

## Benchmarking Your Setup

Run the large systems benchmark:

```bash
# Requires qiskit-aer
pip install qiskit-aer

python experiments/benchmark_large_systems.py
```

This tests various strategy combinations on 12 and 14 qubit systems.

## Summary of Recommendations

| Aspect | Small (<=6 qubits) | Large (>6 qubits) |
|--------|-------------------|-------------------|
| Sampler | StatevectorSampler OK | **AerSampler required** |
| n_samples | 512-1024 | 2048-4096 |
| maxiter | 50 | 100+ |
| Warmstart | Optional | Recommended |
| Surrogate | Optional | Recommended |
| Layer Collapse | universal_params OK | **use_universal_params=False** |
