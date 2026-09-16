# HGLE Examples

This directory contains example scripts demonstrating how to use `qiskit-addon-hgle` for variational quantum optimization.

## Running Examples

```bash
# Run MaxCut examples
uv run python examples/maxcut_example.py
uv run python examples/maxcut_best_practices.py  # Best practices transpilation

# Run VQE ansatz examples
uv run python examples/vqe_ansatz_examples.py

# Run Maximum Independent Set (MIS) example
uv run python examples/mis_example.py

# Run LABS (Low Autocorrelation Binary Sequences) example
uv run python examples/labs_example.py

# Run QFITrustRegion on a native-gate ansatz (MaxCut and MIS)
uv run python examples/qfi_trust_region_basic.py

# Run basic getting-started example
uv run python examples/basic_usage.py
```

## Available Examples

### `basic_usage.py`

Simple getting-started example for HGLE on a 12-node MaxCut problem.

```bash
uv run python examples/basic_usage.py
```

### `maxcut_example.py`

Demonstrates solving MaxCut problems with HGLE-optimized QAOA.

**Features:**
- Multiple graph types: triangle, complete K4, weighted, 6-node, 12-node ER graphs
- Comparison of HGLE vs standard sample-mean VQE energy estimation
- Approximation ratio calculation vs brute-force optimal
- κ_r (compression quality) and variance-reduction analysis

**Key Functions:**
```python
# Compare HGLE vs standard VQE
compare_hgle_vs_standard(edges, n_qubits, depth=2)

# Brute-force optimal for validation
brute_force_maxcut(edges, n_qubits)
```

### `maxcut_best_practices.py`

Demonstrates MaxCut with **best practices transpilation** for optimal circuit construction.

**Key Concepts:**
- Compares basic vs optimized circuit construction (~62% depth reduction)
- Uses `qaoa_ansatz` + `preset_pass_manager(opt=3)` for simulation
- Correct AR calculation: `cut_value = (total_weight - ⟨H⟩) / 2`
- Explains when to use simulation vs hardware transpilation

**Best Practices Summary:**
| Use Case | Approach |
|----------|----------|
| **Simulation** | `qaoa_ansatz` + `generate_preset_pass_manager(opt=3)` |
| **Hardware** | `annotated_qaoa_ansatz` + qopt routing passes |

**Circuit Comparison Results:**
| Approach | Depth | CX Gates |
|----------|-------|----------|
| Basic (`QAOAAnsatz.decompose`) | 67 | 108 |
| Optimized (`preset_pass_manager`) | 25 | 0 |

```python
from qiskit.circuit.library import qaoa_ansatz
from qiskit.transpiler import generate_preset_pass_manager

# Create optimized circuit for simulation
ansatz = qaoa_ansatz(cost_op, reps=3)
pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
ansatz_optimized = pm.run(ansatz)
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

### `mis_example.py`

Demonstrates solving Maximum Independent Set (MIS) problems with HGLE.

**Features:**
- Multiple graph types: triangle (K3), star, cycle, random Erdos-Renyi
- Using MISSystem class for structured problem setup
- Convergence tracking and diagnostics
- Approximation ratio calculation

**Key Functions:**
```python
# MIS on different graph topologies
example_triangle_graph()    # Simple complete graph
example_star_graph()        # Hub-and-spoke topology
example_cycle_graph()       # Ring topology
example_random_graph()      # Erdos-Renyi random graph

# Using MISSystem class
example_mis_system()

# Track optimization convergence
example_convergence_tracking()
```

### `labs_example.py`

Demonstrates solving LABS (Low Autocorrelation Binary Sequences) with HGLE.

**LABS Problem:**
- Seeks binary sequences with minimal autocorrelation
- E(s) = Σ_{k=1}^{n-1} C_k² where C_k = Σ_i s_i · s_{i+k}
- Merit factor F = n² / (2E) measures solution quality
- Requires 4-body ZZZZ interactions (higher-order Hamiltonian)

**Features:**
- Auto-detection of higher-order Hamiltonians by HGLESampler
- LABSSystem class for structured problem access
- Multi-start optimization for better solutions
- Convergence analysis and scaling demonstration

**Key Functions:**
```python
# Basic LABS optimization
example_basic_labs()

# Adaptive regime selection
example_adaptive_labs()

# Using LABSSystem class
example_labs_system()

# Convergence analysis
example_convergence_analysis()

# Multi-start for better solutions
example_multi_start_optimization()

# High-level HGLE class
example_hgle_class()

# Scaling with problem size
example_scaling()
```

### `qfi_trust_region_basic.py`

Demonstrates `QFITrustRegion` on a native per-qubit `RY` ansatz for MaxCut and MIS.

**Key Concepts:**
- `QFITrustRegion` uses the ansatz's Quantum Fisher Information (QFI) matrix
  and an exact per-axis sinusoid fit to shape its trust region
- Requires each parameter to enter through a single rotation generator per
  axis (e.g. a layer of per-qubit `RY`/`RZ` gates) — **not** compatible with
  `QAOAAnsatz`, whose shared mixer/cost angles violate this assumption

```bash
uv run python examples/qfi_trust_region_basic.py
```

See also [docs/tutorials/trust_region.md](../docs/tutorials/trust_region.md)
and [docs/architecture/trust_region.md](../docs/architecture/trust_region.md)
for `HGLETrustRegion` and `DFOTrustRegion`, which work with any black-box
objective (including QAOA).

## Choosing a Sampler

HGLE works with any Qiskit sampler. Choose based on your system size:

### StatevectorSampler (small systems, <= 6 qubits)
```python
from qiskit.primitives import StatevectorSampler
sampler = StatevectorSampler()
```

### AerSampler (larger systems, > 6 qubits, recommended)
```python
from qiskit import transpile
from qiskit_aer.primitives import SamplerV2 as AerSampler

# Transpile ansatz for Aer (required for QAOAAnsatz)
ansatz_transpiled = transpile(
    ansatz,
    basis_gates=["cx", "u3", "rz", "rx", "ry"]
)
sampler = AerSampler()
# Use ansatz_transpiled instead of ansatz
```

**Performance comparison:**

| Qubits | StatevectorSampler | AerSampler |
|--------|-------------------|------------|
| 6      | ~0.1s             | ~0.005s    |
| 12     | ~480s (8 min)     | ~0.006s    |
| 18     | Not practical     | ~0.01s     |

## HGLE Components Used

### HGLESampler
Low-level sampler with manual configuration:

**With StatevectorSampler:**
```python
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import HGLESampler, HGLEConfig

config = HGLEConfig(n_samples=1024, rank=8, track_diagnostics=True)
hgle = HGLESampler(StatevectorSampler(), ansatz, cost_op, config=config)

# Use as objective function
result = minimize(hgle, x0, method="COBYLA")
```

**With AerSampler (recommended for > 6 qubits):**
```python
from qiskit import transpile
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_addon_hgle import HGLESampler, HGLEConfig

# Transpile for Aer
ansatz_transpiled = transpile(ansatz, basis_gates=["cx", "u3", "rz", "rx", "ry"])

config = HGLEConfig(n_samples=1024, rank=8, track_diagnostics=True)
hgle = HGLESampler(AerSampler(), ansatz_transpiled, cost_op, config=config)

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

**With StatevectorSampler:**
```python
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import HGLE

hgle = HGLE(StatevectorSampler(), ansatz, optimizer="adaptive")
result = hgle.compute_minimum_eigenvalue(cost_op)

print(result.eigenvalue)        # Final energy
print(result.optimal_point)     # Optimal parameters
print(result.kappa_history)     # Compression history
print(result.selected_regime)   # Auto-selected regime
```

**With AerSampler (recommended for > 6 qubits):**
```python
from qiskit import transpile
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_addon_hgle import HGLE

# Transpile for Aer
ansatz_transpiled = transpile(ansatz, basis_gates=["cx", "u3", "rz", "rx", "ry"])

hgle = HGLE(AerSampler(), ansatz_transpiled, optimizer="adaptive")
result = hgle.compute_minimum_eigenvalue(cost_op)

print(result.eigenvalue)        # Final energy
print(result.optimal_point)     # Optimal parameters
```

### Trust-Region Optimizers

`HGLETrustRegion`, `DFOTrustRegion`, and `QFITrustRegion` are drop-in
alternatives to `scipy.optimize.minimize`. See
[qfi_trust_region_basic.py](qfi_trust_region_basic.py) for `QFITrustRegion`,
and [docs/tutorials/trust_region.md](../docs/tutorials/trust_region.md) for
all three.

```python
from qiskit_addon_hgle import HGLETrustRegion, TrustRegionConfig

optimizer = HGLETrustRegion(hgle, n_params=ansatz.num_parameters,
                             config=TrustRegionConfig())
result = optimizer.minimize(x0)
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

- `qiskit >= 1.2`
- `qiskit-addon-hgle`
- `numpy`, `scipy`
- Optional: `qiskit-aer` for faster simulation on larger systems

## Notes

- **Hamiltonian support**: HGLE supports both standard Ising Hamiltonians (Z, ZZ) and higher-order Hamiltonians (up to ZZZZ for LABS). HGLESampler auto-detects the Hamiltonian type.
- **StatevectorSampler**: Exact but slow for large circuits; use AerSampler for >6 qubits
- **Seed consistency**: Examples use fixed random seeds for reproducibility
