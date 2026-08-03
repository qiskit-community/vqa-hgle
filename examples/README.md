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

# Run Market Split (Number Partitioning) example
uv run python examples/market_split_example.py

# Run Compression Strategies Comparison
uv run python examples/compression_strategies_comparison.py

# Run Multi-Fidelity examples
uv run python examples/multi_fidelity_maxcut_comparison.py
uv run python examples/multi_fidelity_mis_comparison.py
uv run python examples/multi_fidelity_dfo_example.py
uv run python examples/multi_fidelity_strategy_compatibility.py

# Run HGLE on a DIMACS-format graph file (MaxCut or MIS)
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --problem maxcut --simulator statevector
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --problem mis \
    --simulator matrix_product_state --bond-dimension 64 --optimizer crvg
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

### `basic_usage.py`

Simple getting-started example for HGLE on a 12-node MaxCut problem.

```bash
uv run python examples/basic_usage.py
```

### `hgle_optimizer_comparison.py`

Comprehensive comparison of HGLE with different optimizers on 16+ qubit MaxCut.

**Methods Compared:**
- Vanilla COBYLA (baseline)
- HGLE + COBYLA
- HGLE + Surrogate (GP-based screening)
- HGLE + DFO Trust Region

```bash
uv run python examples/hgle_optimizer_comparison.py
```

### `large_scale_mps_comparison.py`

Large-scale (30+ qubit) HGLE comparison using MPS (Matrix Product State) simulation.

**Features:**
- MPS enables approximate simulation of large circuits
- Compares HGLE Multi-Fidelity vs Standard VQE
- Uses Trust Region optimization

```bash
uv run python examples/large_scale_mps_comparison.py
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

### `compression_strategies_comparison.py`

Comprehensive comparison of all compression strategies in HGLE.

**Strategies Compared:**
| Strategy | Description | κ_r Behavior |
|----------|-------------|--------------|
| No Compression | Exact energy evaluation | N/A |
| LeverageCompression | SVD-based (default HGLE) | Data-dependent |
| AdaptiveRankCompression | VC-adaptive rank selection | Threshold-based |
| ParityBasisCompression (exact) | Fixed Walsh-Hadamard basis | κ_r = 0 exactly |
| ParityBasisCompression (smooth) | Controllable smoothing | Closed-form |
| CachedCompression | SVD caching | Same as Leverage |

**Key Features:**
- Side-by-side energy and κ_r comparison
- Theoretical demonstration of Parity-Basis guarantees
- Verification of Corollary 4.9 (uniform couplings formula)
- Analysis of compression vs optimization trade-offs

**Key Functions:**
```python
# Full comparison on random MaxCut
run_comparison(n_qubits=6, depth=2, weighted=True)

# Demonstrate theoretical properties
demonstrate_parity_basis_theory()

# Analyze κ_r behavior
analyze_kappa_behavior(results)
```

### `multi_fidelity_maxcut_comparison.py`

Demonstrates adaptive multi-fidelity compression on MaxCut problems.

**Methods Compared:**
| Method | Description |
|--------|-------------|
| Vanilla QAOA | No compression (baseline) |
| HGLE (SVD) | Standard leverage compression |
| HGLE (Parity-Basis) | Exact coefficient representation |
| HGLE (Direct) | No compression, Boltzmann weighting |
| Adaptive Multi-Fidelity | Dynamic combination of all three |

**Key Features:**
- 18-qubit MaxCut problem
- Weight evolution tracking (α_SVD, α_PB, α_Direct)
- Automatic transition from exploration to exploitation
- True energy comparison via statevector

```bash
uv run python examples/multi_fidelity_maxcut_comparison.py
```

### `multi_fidelity_mis_comparison.py`

Maximum Independent Set (MIS) with multi-fidelity compression.

**Features:**
- 16-qubit MIS problem with penalty formulation
- Feasibility statistics (valid independent sets)
- Approximation ratio tracking
- Weight evolution analysis

```bash
uv run python examples/multi_fidelity_mis_comparison.py
```

### `multi_fidelity_dfo_example.py`

Multi-fidelity compression with DFO trust region optimizer.

**Key Concepts:**
- Using `MultiFidelityObjective` wrapper for iteration tracking
- Proper `set_context()` calls for weight adaptation
- Comparison with vanilla QAOA and DFO+SVD

```python
from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression

# Wrapper provides iteration context
class MultiFidelityObjective:
    def __init__(self, hgle, strategy, total_budget):
        self.hgle = hgle
        self.strategy = strategy
        self.total_budget = total_budget
        self.iteration = 0

    def __call__(self, params):
        self.strategy.set_context(
            iteration=self.iteration,
            total_budget=self.total_budget
        )
        self.iteration += 1
        return self.hgle.evaluate(params).energy
```

```bash
uv run python examples/multi_fidelity_dfo_example.py
```

### `multi_fidelity_strategy_compatibility.py`

Analyzes compatibility between multi-fidelity and other strategies.

**Tests:**
- MF + Warmstart
- MF + Layer Collapse
- MF + Surrogate
- MF + Adaptive Shots
- MF + All combined

**Results:**
- 100% functional compatibility (all combinations work)
- Most combinations are cohesive (within ~10% of baseline)
- Statistical analysis over multiple trials

```bash
uv run python examples/multi_fidelity_strategy_compatibility.py
```

### `market_split_example.py`

Demonstrates solving Market Split (Number Partitioning) with HGLE.

**Market Split Problem:**
- Divide items with values into two subsets minimizing imbalance
- minimize |Σ_{i∈S} v_i - Σ_{i∈S̄} v_i|
- Maps to 2-local Ising Hamiltonian: H = (Σ v_i Z_i)²

**Applications:**
- Fair division of resources between teams
- Load balancing between servers
- Task scheduling between workers

**Features:**
- MarketSplitSystem class for structured problem access
- Multi-start optimization for better solutions
- Real-world scenario: task distribution between teams
- Convergence analysis and diagnostics

**Key Functions:**
```python
# Basic Market Split optimization
example_basic_market_split()

# Adaptive regime selection
example_adaptive_market_split()

# Using MarketSplitSystem class
example_market_split_system()

# Multi-start for better solutions
example_multi_start_optimization()

# High-level HGLE class
example_hgle_class()

# Convergence tracking
example_convergence_tracking()

# Real-world: task distribution
example_real_world_scenario()
```

### `run_dimacs_graph.py`

Command-line script that reads a graph in DIMACS edge-list format
(`p edge <n> <m>` / `e <u> <v> [weight]`, 1-indexed) and runs QAOA on it,
for either MaxCut or MIS, with the simulator and optimizer chosen via
flags. HGLE compression can be toggled on/off for a direct comparison
against a plain sample-mean baseline.

```bash
# MaxCut, exact statevector simulation, HGLE adaptive optimizer
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \
    --problem maxcut --simulator statevector --optimizer adaptive \
    --reps 2 --shots 1024 --maxiter 200 --seed 0

# MIS (DIMACS edges = conflict graph), Aer statevector backend, CRVG optimizer
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \
    --problem mis --simulator aer_statevector --optimizer crvg

# Large instance via MPS simulation with a specified bond dimension
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \
    --problem maxcut --simulator matrix_product_state --bond-dimension 64

# Baseline without HGLE compression (scipy optimizers only)
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --no-hgle --optimizer COBYLA

# Adaptive multi-fidelity compression (SVD/Parity-Basis/Direct blend), driven by DFOTrustRegion
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \
    --optimizer multi_fidelity --mf-inner-optimizer dfo

# SPSA (qiskit_algorithms) optimizer, standalone or as the multi_fidelity inner optimizer
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --optimizer spsa
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \
    --optimizer multi_fidelity --mf-inner-optimizer spsa

# Hardware-efficient ansatz instead of QAOA (works with HGLE on or off)
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --ansatz efficient_su2

# TwoLocal with custom rotation/entanglement blocks
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --ansatz two_local \
    --rotation-blocks ry rz --entanglement-blocks cz --entanglement full

# Warm-start QAOA: bias the initial state/mixer toward a classical greedy solution
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \
    --warmstart --warmstart-epsilon 0.25

# Warm-start also works with the VQE-style ansätze (biased initial state only, no mixer)
uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \
    --ansatz efficient_su2 --warmstart
```

**Options:**
| Flag | Description |
|------|-------------|
| `--problem` | `maxcut` or `mis` (DIMACS edges are read as the MIS conflict graph) |
| `--mis-penalty` | Penalty coefficient for MIS's edge-conflict term (default: 2.0) |
| `--ansatz` | `qaoa` (built from the cost Hamiltonian, default), `efficient_su2`, `real_amplitudes`, or `two_local` (the latter three are problem-agnostic, built from qubit count alone) |
| `--rotation-blocks` | Rotation gate name(s) for `--ansatz two_local` (default: `ry`) |
| `--entanglement-blocks` | Entanglement gate name(s) for `--ansatz two_local` (default: `cx`) |
| `--entanglement` | Entanglement pattern for `--ansatz two_local`, e.g. `linear`, `full`, `circular` (default: `linear`) |
| `--warmstart` | Bias the ansatz's initial state toward a classical approximate solution (greedy local-search cut for maxcut, greedy min-degree independent set for mis). With `--ansatz qaoa` this is full warm-start QAOA (Egger et al. 2021): the biased state is paired with a matching mixer Hamiltonian. With the other ansätze (no mixer concept) it just prepends a biased RY layer, with no annealing-condition guarantee |
| `--warmstart-epsilon` | Warm-start bias strength in `[0, 0.5]`; `0` biases fully toward the classical solution, `0.5` recovers the unbiased ansatz (default: `0.25`). Ignored unless `--warmstart` |
| `--simulator` | `statevector` (exact), `aer_statevector` (AerSimulator, statevector method), or `matrix_product_state` (AerSimulator MPS method, for large qubit counts) |
| `--bond-dimension` | MPS max bond dimension; only valid with `--simulator matrix_product_state` (default: 64) |
| `--no-hgle` | Disable HGLE compression and run a plain sample-mean QAOA baseline. Requires `--optimizer` to be `spsa`, `crvg`, or a scipy method name (e.g. `COBYLA`); `adaptive`/`trust-region`/`multi_fidelity` are HGLE-specific |
| `--optimizer` | `adaptive`, `trust-region`, `crvg`, `spsa` (`qiskit_algorithms.optimizers.SPSA`), `multi_fidelity` (`AdaptiveMultiFidelityCompression`, driven by `--mf-inner-optimizer`), or a scipy method name (e.g. `COBYLA`) |
| `--mf-inner-optimizer` | Optimizer driving `--optimizer multi_fidelity`: `dfo` (`DFOTrustRegion`, default), `spsa` (`qiskit_algorithms.optimizers.SPSA`), or a scipy method name (e.g. `COBYLA`). Ignored unless `--optimizer multi_fidelity` |
| `--mf-initial-weights` | Initial `(SVD, Parity-Basis, Direct)` weights for `multi_fidelity` (default: `0.5 0.3 0.2`). Ignored unless `--optimizer multi_fidelity` |
| `--mf-svd-rank-fraction` | Fraction of Hamiltonian terms kept as the SVD rank within `multi_fidelity`'s affine combination (default: `0.8`). Ignored unless `--optimizer multi_fidelity` |
| `--reps` | Circuit depth/repetitions `p` |
| `--shots` | Shots per evaluation |
| `--maxiter` | Maximum optimizer iterations |
| `--seed` | Random seed for the initial point and sampler |
| `--no-progress` | Disable the live progress bar during optimization |

Prints the final energy, (for MaxCut) estimated cut value, κ_r if HGLE is
enabled, and — for graphs with ≤20 vertices — the brute-force optimum
(max cut or max independent-set size) and approximation ratio.

After optimization, the script draws a fresh sample of shots from the
optimized circuit and reports summary statistics over that solution set:
best cut value (MaxCut) or best independent-set size (MIS), plus the mean
and variance of that quantity across the sampled solutions. For MIS, only
bitstrings satisfying the independent-set constraint are used — samples
that violate it are excluded from the best/mean/variance calculation, and
the valid/total sample counts are reported alongside.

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

- **Hamiltonian support**: HGLE supports both standard Ising Hamiltonians (Z, ZZ) and higher-order Hamiltonians (up to ZZZZ for LABS). HGLESampler auto-detects the Hamiltonian type.
- **StatevectorSampler**: Exact but slow for large circuits; use AerSampler for >6 qubits
- **Seed consistency**: Examples use fixed random seeds for reproducibility
