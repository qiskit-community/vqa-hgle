# HGLE Examples

This directory contains example scripts demonstrating how to use `qiskit-addon-hgle` for variational quantum optimization.

## Running Examples

```bash
# Run MaxCut example
uv run python examples/maxcut_example.py

# Run VQE ansatz examples
uv run python examples/vqe_ansatz_examples.py
```

## Available Examples

### `maxcut_example.py`

Demonstrates solving MaxCut problems with HGLE-optimized QAOA.

**Features:**
- Multiple graph types: triangle, complete K4, weighted, 6-node, 12-node ER graphs
- Three optimization methods: `adaptive`, `hgle_sampler`, `full_hgle`
- Approximation ratio calculation vs brute-force optimal
- Random graph generation (Erdos-Renyi)

**Key Functions:**
```python
# Solve MaxCut with different methods
solve_maxcut_with_hgle(edges, n_qubits, depth=2, method="adaptive")

# Generate random graphs
generate_er_graph(n_nodes=12, edge_prob=0.3, seed=42)

# Brute-force optimal for validation
brute_force_maxcut(edges, n_qubits)
```

### `vqe_ansatz_examples.py`

Demonstrates HGLE's ansatz-agnostic design with various VQE circuit types.

**Ansatz Examples:**
| Function | Ansatz Type | Description |
|----------|-------------|-------------|
| `example_efficientsu2()` | EfficientSU2 | Hardware-efficient RY/RZ + CX |
| `example_twolocal()` | TwoLocal | Configurable rotation/entanglement |
| `example_realamplitudes()` | RealAmplitudes | Real amplitudes only (RY + CX) |
| `example_custom_ansatz()` | Custom | User-defined circuit |
| `example_hgle_class()` | Multiple | High-level HGLE interface comparison |

**MaxCut with VQE Ansatz:**
```python
# Solve MaxCut using EfficientSU2 instead of QAOAAnsatz
example_maxcut_with_efficientsu2()
```

**Energy Convergence Tracking:**
```python
# Track optimization convergence
example_energy_convergence()

# Compare convergence across ansatzes
example_convergence_comparison()
```

**Exact Comparison:**
```python
# Compare HGLE results with exact diagonalization
comparison_with_exact()
```

## HGLE Components Used

### HGLESampler
Low-level sampler with manual configuration:
```python
from qiskit_addon_hgle import HGLESampler, HGLEConfig

config = HGLEConfig(n_samples=1024, rank=8, track_diagnostics=True)
hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

# Use as objective function
result = minimize(hgle, x0, method="COBYLA")

# Access convergence history
print(hgle.energy_history)  # Energy at each evaluation
print(hgle.kappa_history)   # Compression ratio history
print(hgle.hes_history)     # HES diagnostic scores
```

### AdaptiveHGLE
Auto-configuring sampler based on HES diagnostics:
```python
from qiskit_addon_hgle import AdaptiveHGLE

adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)
result = minimize(adaptive, x0, method="COBYLA")

# Check selected regime
print(adaptive.selected_regime)      # "standard", "tuned", "aggressive", etc.
print(adaptive.pilot_diagnostics)    # HES scores from pilot phase
```

### HGLE Class
High-level interface with built-in optimizer:
```python
from qiskit_addon_hgle import HGLE

hgle = HGLE(sampler, ansatz, optimizer="adaptive")
result = hgle.compute_minimum_eigenvalue(cost_op)

print(result.eigenvalue)        # Final energy
print(result.optimal_point)     # Optimal parameters
print(result.kappa_history)     # Compression history
print(result.selected_regime)   # Auto-selected regime
```

## Convergence Tracking

HGLESampler automatically tracks optimization metrics:

```python
# After optimization
hgle = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(track_diagnostics=True))
minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

# Energy convergence
print(f"Initial: {hgle.energy_history[0]:.4f}")
print(f"Final: {hgle.energy_history[-1]:.4f}")
print(f"Best: {min(hgle.energy_history):.4f}")

# Compression ratio (kappa_r)
print(f"Mean kappa_r: {np.mean(hgle.kappa_history):.4f}")

# HES diagnostics (if track_diagnostics=True)
print(f"Mean HES: {np.mean(hgle.hes_history):.3f}")
```

## Requirements

- `qiskit >= 1.0`
- `qiskit-addon-hgle`
- `numpy`, `scipy`
- Optional: `qiskit-aer` for faster simulation on larger systems

## Notes

- **Hamiltonian requirement**: HGLE currently supports Ising Hamiltonians (Z and ZZ terms only)
- **StatevectorSampler**: Exact but slow for large QAOA circuits; use AerSampler for >6 qubits
- **Seed consistency**: Examples use fixed random seeds for reproducibility
