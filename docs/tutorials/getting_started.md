# Getting Started with HGLE

This tutorial introduces Hamiltonian-Guided Leverage Embedding (HGLE) for QAOA parameter optimization.

## What is HGLE?

HGLE is a compression technique that uses leverage-score sampling to efficiently approximate QAOA energy landscapes. Instead of computing exact expectation values, HGLE:

1. Samples computational basis states from the QAOA circuit
2. Builds a feature matrix encoding Hamiltonian structure
3. Compresses via SVD with leverage-score weighting
4. Estimates energy from the compressed representation

This approach is particularly effective when the energy landscape has low effective rank.

## Installation

```bash
pip install qiskit-addon-hgle
```

## Basic Usage

### Step 1: Define Your Problem

```python
import numpy as np
from qiskit.quantum_info import SparsePauliOp

# Create a simple MaxCut problem on a 4-node ring
def maxcut_operator(edges):
    """Create MaxCut cost Hamiltonian."""
    n = max(max(e) for e in edges) + 1
    terms = []
    for i, j in edges:
        z_str = ['I'] * n
        z_str[i] = 'Z'
        z_str[j] = 'Z'
        terms.append((''.join(z_str), 0.5))
    return SparsePauliOp.from_list(terms)

edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
cost_op = maxcut_operator(edges)
print(f"Cost operator: {cost_op}")
```

### Step 2: Create QAOA Ansatz

```python
from qiskit.circuit.library import QAOAAnsatz

# Create 2-layer QAOA ansatz
ansatz = QAOAAnsatz(cost_op, reps=2)
print(f"Number of parameters: {ansatz.num_parameters}")
```

### Step 3: Set Up HGLE Sampler

HGLE works with any Qiskit sampler. Choose based on your needs:

#### Option A: StatevectorSampler (Exact, for small systems)

```python
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import HGLESampler, HGLEConfig

# Create sampler - exact simulation, good for <= 6 qubits
sampler = StatevectorSampler()

# Configure HGLE
config = HGLEConfig(
    n_samples=1024,  # Number of shots
)

# Create HGLE sampler
hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

#### Option B: AerSampler (Recommended for larger systems)

For systems with more than 6 qubits, AerSampler is much faster:

```python
from qiskit import transpile
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_addon_hgle import HGLESampler, HGLEConfig

# Transpile ansatz for Aer (required for QAOAAnsatz)
ansatz_transpiled = transpile(
    ansatz,
    basis_gates=["cx", "u3", "u2", "u1", "id", "x", "y", "z", "h", "s", "t", "rz", "rx", "ry"]
)

# Create Aer sampler - much faster for larger systems
sampler = AerSampler()

# Configure HGLE
config = HGLEConfig(
    n_samples=1024,  # Number of shots
)

# Create HGLE sampler
hgle = HGLESampler(sampler, ansatz_transpiled, cost_op, config=config)
```

**Performance comparison:**

| Qubits | StatevectorSampler | AerSampler |
|--------|-------------------|------------|
| 6      | ~0.1s             | ~0.005s    |
| 12     | ~480s (8 min)     | ~0.006s    |
| 18     | Not practical     | ~0.01s     |

### Step 4: Evaluate Energy

```python
# Random initial parameters
x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

# Evaluate energy at a point
result = hgle.evaluate(x0)
print(f"Energy: {result.energy:.4f}")
print(f"Condition number (kappa_r): {result.kappa_r:.4f}")
```

### Step 5: Optimize

```python
from scipy.optimize import minimize

# Use HGLE as objective function
result = minimize(hgle, x0, method='COBYLA', options={'maxiter': 50})

print(f"Optimal energy: {result.fun:.4f}")
print(f"Optimal parameters: {result.x}")
```

## Using the High-Level Interface

For a simpler experience, use the `HGLE` class:

### With StatevectorSampler (small systems)

```python
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import HGLE

# Create HGLE optimizer
hgle = HGLE(StatevectorSampler(), ansatz)

# Run optimization
result = hgle.compute_minimum_eigenvalue(cost_op)

print(f"Energy: {result.eigenvalue:.4f}")
print(f"Optimal parameters: {result.optimal_point}")
```

### With AerSampler (larger systems)

```python
from qiskit import transpile
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_addon_hgle import HGLE

# Transpile for Aer
ansatz_transpiled = transpile(
    ansatz,
    basis_gates=["cx", "u3", "rz", "rx", "ry"]
)

# Create HGLE optimizer with Aer
hgle = HGLE(AerSampler(), ansatz_transpiled)

# Run optimization
result = hgle.compute_minimum_eigenvalue(cost_op)

print(f"Energy: {result.eigenvalue:.4f}")
print(f"Optimal parameters: {result.optimal_point}")
```

## Understanding HES Diagnostics

HGLE Effectiveness Score (HES) predicts how well HGLE will work:

```python
from qiskit_addon_hgle import compute_hes, build_ising_features

# After getting samples, compute HES
# (This is done automatically inside HGLESampler)
diag = compute_hes(features, energies, counts, coefficients)

print(f"HES: {diag.hes:.2f}")
print(f"Regime: {diag.regime}")
print(f"Bottleneck: {diag.bottleneck}")
```

| HES Range | Regime | Interpretation |
|-----------|--------|----------------|
| >= 0.5 | Standard | HGLE works well with defaults |
| [0.35, 0.5) | Tuned | May need parameter adjustment |
| [0.25, 0.35) | Aggressive | Increase samples or adjust rank |
| < 0.25 | Alternative | Consider other methods |

## Next Steps

- [Trust-Region Optimization](trust_region.md) - Using HGLE with trust-region optimizers (HGLETrustRegion, DFOTrustRegion, QFITrustRegion)
- [examples/](https://github.com/qiskit-community/qiskit-addon-hgle/tree/main/examples) - Runnable scripts for MaxCut, MIS, LABS, and QFITrustRegion
