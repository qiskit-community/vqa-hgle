# qiskit-addon-hgle

**Hamiltonian-Guided Leverage Embedding (HGLE)** for QAOA parameter optimization.

HGLE is a compression technique that uses leverage-score sampling to enable efficient energy landscape approximation in QAOA. This Qiskit addon provides a layered architecture from pure functions to a complete `MinimumEigensolver`-like interface.

## Installation

### From PyPI (when available)

```bash
pip install qiskit-addon-hgle
```

### From Source with uv (Recommended)

[uv](https://docs.astral.sh/uv/) is a fast Python package manager that handles dependencies and virtual environments automatically.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone https://github.ibm.com/algorithmdiscovery/qiskit-addon-hgle.git
cd qiskit-addon-hgle

# Install with uv (creates venv automatically)
uv sync

# Install with optional dependencies
uv sync --extra dev
uv sync --extra aer
uv sync --all-extras  # Install all optional dependencies

# Run commands in the virtual environment
uv run python examples/basic_usage.py
uv run pytest tests/
```

### From Source with pip

```bash
git clone https://github.ibm.com/algorithmdiscovery/qiskit-addon-hgle.git
cd qiskit-addon-hgle

# Option 1: Using requirements files
pip install -r requirements.txt
pip install -e .

# Option 2: Using optional dependencies
pip install -e ".[dev]"
```

### Requirements Files (for pip)

| File | Purpose | Usage |
|------|---------|-------|
| `requirements.txt` | Core dependencies | `pip install -r requirements.txt` |
| `requirements-dev.txt` | Development + testing | `pip install -r requirements-dev.txt` |
| `requirements-aer.txt` | Core + Aer simulator | `pip install -r requirements-aer.txt` |

### Optional Dependencies

| Extra | Description | Install |
|-------|-------------|---------|
| `aer` | Qiskit Aer simulator | `pip install -e ".[aer]"` or `uv sync --extra aer` |
| `runtime` | IBM Quantum Runtime | `pip install -e ".[runtime]"` or `uv sync --extra runtime` |
| `dev` | Development + testing | `pip install -e ".[dev]"` or `uv sync --extra dev` |
| `surrogate` | Surrogate model support | `pip install -e ".[surrogate]"` or `uv sync --extra surrogate` |

```bash
# Install all optional dependencies
pip install -e ".[dev,aer,runtime,surrogate]"
# or with uv
uv sync --all-extras
```

## Quick Start

### Using the High-Level Interface (Layer 4)

```python
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import HGLE
from qiskit_addon_hgle.utils import maxcut_operator

# Define a MaxCut problem
edges = [(0, 1), (1, 2), (2, 3), (0, 3)]
cost_op = maxcut_operator(edges)

# Create QAOA ansatz
ansatz = QAOAAnsatz(cost_op, reps=2)

# Run HGLE optimization (adaptive mode auto-configures based on HES)
hgle = HGLE(StatevectorSampler(), ansatz, optimizer="adaptive")
result = hgle.compute_minimum_eigenvalue(cost_op)

print(f"Energy: {result.eigenvalue:.4f}")
print(f"Selected regime: {result.selected_regime}")
```

### Using HGLESampler with Any Optimizer (Layer 2)

```python
from scipy.optimize import minimize
from qiskit_addon_hgle import HGLESampler, HGLEConfig

# Create HGLE sampler
hgle = HGLESampler(
    StatevectorSampler(),
    ansatz,
    cost_op,
    config=HGLEConfig(n_samples=1024, rank=5),
)

# Use with scipy or any optimizer
x0 = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)
result = minimize(hgle, x0, method="COBYLA")

print(f"Optimal energy: {result.fun:.4f}")
print(f"κ_r history: {hgle.kappa_history}")
```

### Using Pure Functions (Layer 1)

```python
from qiskit_addon_hgle import (
    build_ising_features,
    compress_feature_matrix,
    compute_hes,
)

# Build feature matrix from measurement counts
counts = {"000": 100, "001": 80, "110": 150, "111": 170}
edges = [(0, 1), (1, 2)]
coefficients = np.array([0, 0, 0, 0.5, 0.5])

A, E = build_ising_features(counts, edges, coefficients)

# Compress and estimate energy
result = compress_feature_matrix(A, E, coefficients, rank=3)
print(f"Energy: {result.energy:.4f}, κ_r: {result.kappa_r:.4f}")

# Compute HES diagnostics
counts_array = np.array(list(counts.values()))
diag = compute_hes(A, E, counts_array, coefficients)
print(f"HES: {diag.hes:.2f}, regime: {diag.regime}")
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         qiskit-addon-hgle                               │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 4: HGLE (MinimumEigensolver-like interface)                      │
│      Complete solution with built-in optimizers                         │
│                              ↑ uses                                     │
│  Layer 3: AdaptiveHGLE (self-tuning)                                    │
│      Auto-configures based on HES diagnostics                           │
│                              ↑ uses                                     │
│  Layer 2: HGLESampler (stateful wrapper)                                │
│      Callable objective function for any optimizer                      │
│                              ↑ uses                                     │
│  Layer 1: Pure Functions                                                │
│      compress_feature_matrix, build_ising_features, compute_hes, etc.   │
└─────────────────────────────────────────────────────────────────────────┘
```

## HES Diagnostics

HGLE Effectiveness Score (HES) predicts how well HGLE will perform:

| HES Range | Regime | Action |
|-----------|--------|--------|
| ≥ 0.5 | Standard | Default configuration works well |
| [0.35, 0.5) | Tuned | Apply component-specific fixes |
| [0.25, 0.35) | Aggressive | Increase samples, adjust rank |
| < 0.25 | Alternative | Consider neural surrogate or direct gradient |

## Backend Compatibility

Works with any `BaseSamplerV2` implementation:

```python
# StatevectorSampler (exact, but slow for >6 qubits with QAOAAnsatz)
from qiskit.primitives import StatevectorSampler
hgle = HGLESampler(StatevectorSampler(), ansatz, cost_op)

# AerSampler (recommended for >6 qubits - much faster)
from qiskit_aer.primitives import SamplerV2 as AerSampler
# Note: QAOAAnsatz must be decomposed for Aer
decomposed = ansatz.decompose().decompose().decompose()
hgle = HGLESampler(AerSampler(), decomposed, cost_op)

# IBM Runtime (real hardware)
from qiskit_ibm_runtime import SamplerV2
hgle = HGLESampler(SamplerV2(backend), transpiled_ansatz, cost_op)
```

### Running on Real Quantum Hardware

To run HGLE on IBM Quantum hardware, you need to:
1. Connect to the IBM Quantum service
2. Select a backend (QPU)
3. Add measurements and transpile your circuit for the target hardware
4. Create a Sampler and run HGLE

```python
import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.circuit.library import QAOAAnsatz
from scipy.optimize import minimize
from qiskit_addon_hgle import HGLESampler, HGLEConfig
from qiskit_addon_hgle.utils import maxcut_operator

# 1. Connect to IBM Quantum
service = QiskitRuntimeService()  # uses saved credentials

# 2. Select a backend (least busy or specific)
backend = service.least_busy(operational=True, simulator=False)
# Or: backend = service.backend("ibm_brisbane")

# 3. Create ansatz, add measurements, then transpile
edges = [(0, 1), (1, 2), (2, 3), (0, 3)]
cost_op = maxcut_operator(edges)
ansatz = QAOAAnsatz(cost_op, reps=2)
ansatz.measure_all()  # IMPORTANT: add measurements BEFORE transpiling

pm = generate_preset_pass_manager(optimization_level=2, backend=backend)
ansatz_transpiled = pm.run(ansatz)

# 4. Run HGLE optimization
config = HGLEConfig(n_samples=4096)  # more shots for hardware noise

sampler = SamplerV2(backend)
hgle = HGLESampler(sampler, ansatz_transpiled, cost_op, config=config)

x0 = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)
result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 50})

print(f"Optimal energy: {result.fun:.4f}")
```

**Using Sessions (for paid plans):**

Sessions batch multiple jobs efficiently and reduce queue wait times. Note that Sessions require a paid IBM Quantum plan (not available on the open/free plan):

```python
from qiskit_ibm_runtime import Session

with Session(backend=backend) as session:
    sampler = SamplerV2(session=session)
    hgle = HGLESampler(sampler, ansatz_transpiled, cost_op, config=config)
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 50})
```

**Important considerations for hardware:**
- **Add measurements before transpiling**: Call `ansatz.measure_all()` before `pm.run(ansatz)` to ensure only problem qubits are measured
- **Transpilation is required**: The ansatz must be compiled to the backend's native gates and topology
- **Increase shots**: Hardware noise requires more samples (4096+ recommended)
- **Limit iterations**: QPU time is expensive; consider fewer optimizer iterations

### Performance Note

**StatevectorSampler** uses scipy's matrix exponential for QAOA evolution operators,
which is extremely slow for larger systems:

| Qubits | StatevectorSampler | AerSampler |
|--------|-------------------|------------|
| 6 | ~0.1s | ~0.005s |
| 12 | **~480s (8 min)** | ~0.006s |

**Recommendation**: For systems with >6 qubits, use `AerSampler` with decomposed circuits.
The library is sampler-agnostic, so this choice is in user code, not the library.

## Advanced Transpilation (Optional)

For running on real hardware, install the optional `qopt-best-practices` package for optimized QAOA circuit transpilation:

```bash
# Install from GitHub (not yet on PyPI)
pip install git+https://github.com/qiskit-community/qopt-best-practices.git
```

Then use the transpilation utilities:

```python
from qiskit_addon_hgle import (
    create_qaoa_ansatz,
    create_pass_manager,
    TranspilationConfig,
    HAS_QOPT_BEST_PRACTICES,
)

# Check if advanced optimization is available
print(f"qopt_best_practices available: {HAS_QOPT_BEST_PRACTICES}")

# Create optimized QAOA ansatz (uses annotated version if available)
ansatz = create_qaoa_ansatz(cost_op, reps=2, optimize=True)

# Create hardware-aware pass manager with SWAP optimization
config = TranspilationConfig(
    optimization_level=3,
    use_qopt_best_practices=True,
    swap_strategy="line",  # or "ring"
)
pm = create_pass_manager(backend, num_qubits=10, config=config)
transpiled = pm.run(ansatz)
```

Features when `qopt-best-practices` is installed:
- **Annotated QAOA ansatz**: Optimized circuit structure for hardware
- **Commuting 2Q gate routing**: Efficient SWAP strategies for ZZ gates
- **Cost layer synthesis**: Hardware-native gate decomposition

The module gracefully degrades to standard Qiskit transpilation when the optional package is not installed.

## Composable Strategies

HGLE supports composable strategies that can be combined to optimize different aspects of the evaluation pipeline:

```python
from qiskit_addon_hgle import (
    HGLESampler,
    HGLEConfig,
    WarmstartConfig,
    LayerCollapseConfig,
    SurrogateConfig,
    AdaptiveShotsConfig,
)

# Combine multiple strategies
config = HGLEConfig(
    n_samples=1024,
    warmstart=WarmstartConfig(reuse_fraction=0.5),
    layer_collapse=LayerCollapseConfig(n_collapse=1),
    surrogate=SurrogateConfig(threshold=0.1),
    adaptive_shots=AdaptiveShotsConfig(weight_by="energy_deviation"),
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

| Strategy | Purpose | Benefit |
|----------|---------|---------|
| **Warmstart** | Reuse samples via importance sampling | Reduces variance (~38% reduction) |
| **Layer Collapse** | Fix early QAOA layers to universal values | Reduces parameter dimension |
| **Surrogate** | GP-based probe screening | Reduces quantum evaluations (~65%) |
| **Adaptive Shots** | Importance-weighted samples | More stable energy estimates |
| **Multi-Fidelity** | Adaptive compression combining SVD, Parity-Basis, Direct | Balances bias-variance tradeoff |

See [docs/guides/custom_strategies.md](docs/guides/custom_strategies.md) for creating your own strategies.

### Multi-Fidelity Compression

The adaptive multi-fidelity strategy dynamically combines three compression approaches:

```python
from qiskit_addon_hgle import (
    HGLESampler,
    HGLEConfig,
    AdaptiveMultiFidelityConfig,
)
from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression

# Configure multi-fidelity compression
config = HGLEConfig(
    n_samples=1024,
    multi_fidelity=AdaptiveMultiFidelityConfig(
        initial_weights=(0.5, 0.3, 0.2),  # (SVD, Parity-Basis, Direct)
        total_budget=100,                  # Expected optimization iterations
    ),
)

# Create strategy and sampler
strategy = AdaptiveMultiFidelityCompression(
    initial_weights=(0.5, 0.3, 0.2),
    svd_rank=10,
)
hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=strategy)
```

**How it works:**

The affine combination estimator computes: `E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_Direct`

Weights adapt based on optimization phase:
- **Early (exploration):** Higher α₁ (SVD) for variance reduction
- **Late (exploitation):** Higher α₃ (Direct) for unbiased estimates
- **Rugged landscapes:** Boosts high-fidelity strategies

| Component | Description | Bias | Variance |
|-----------|-------------|------|----------|
| SVD (LeverageCompression) | Compressed via leverage scores | Medium | Low |
| Parity-Basis | Exact Hamiltonian structure | Low | Medium |
| Direct | No compression, sample mean | Zero | High |

### Custom Weight Policies

The multi-fidelity strategy uses a decoupled policy architecture, enabling custom weight adaptation:

```python
from qiskit_addon_hgle.policies import CSSWeightPolicy, FixedWeightPolicy
from qiskit_addon_hgle.scorers import CQSScorer, VRSScorer, BDSScorer, EESScorer

# Default CSS policy with bias detection (for irregular topologies)
policy = CSSWeightPolicy(
    tau_css=1.0,
    enable_bds=True,  # Enable bias detection for Heavy Hex, etc.
)

# Or use fixed weights for baselines
policy = FixedWeightPolicy.uniform()  # Equal weights
policy = FixedWeightPolicy.svd_only()  # SVD only

# Create strategy with custom policy
strategy = AdaptiveMultiFidelityCompression(policy=policy)
```

Available scorers for building custom policies:
- `CQSScorer`: Compression Quality Score (1 - κ_r)
- `VRSScorer`: Variance Reduction Score (σ_D² / σ_i²)
- `BDSScorer`: Bias Detection Score (for irregular graph topologies)
- `EESScorer`: Exploration-Exploitation Score (optimization phase)
- `LSSScorer`: Landscape Smoothness Score (gradient consistency)

## Trust-Region Optimizers

HGLE provides two trust-region optimizers designed for derivative-free QAOA optimization:

### HGLETrustRegion (Simple)

```python
from qiskit_addon_hgle import HGLETrustRegion, TrustRegionConfig

config = TrustRegionConfig(initial_radius=0.5, max_iterations=50)
optimizer = HGLETrustRegion(hgle_sampler, n_params=4, config=config)
result = optimizer.minimize(x0)
```

### DFOTrustRegion (Advanced)

Based on the Conn-Scheinberg-Vicente algorithm with Frobenius norm minimization:

```python
from qiskit_addon_hgle import DFOTrustRegion, DFOConfig

config = DFOConfig(initial_radius=0.5, max_iterations=100)
optimizer = DFOTrustRegion(hgle_sampler, n_params=4, config=config)
result = optimizer.minimize(x0)
```

**DFO advantages:**
- Proper interpolation-based model building (Frobenius norm minimization)
- Eigenvalue-based subproblem solver (handles indefinite Hessians)
- Better sample set geometry management

## Compression Strategies

HGLE supports multiple compression strategies that can be selected based on your needs:

```python
from qiskit_addon_hgle import HGLESampler, CompressionResult
from qiskit_addon_hgle.strategies import (
    LeverageCompression,        # SVD-based (default)
    AdaptiveRankCompression,    # VC-adaptive rank selection
    ParityBasisCompression,     # Fixed Walsh-Hadamard basis
    CachedCompression,          # SVD caching for efficiency
)

# Default: SVD-based leverage compression
hgle = HGLESampler(sampler, ansatz, cost_op)

# VC-adaptive rank selection
strategy = AdaptiveRankCompression(kappa_threshold=0.2)
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)

# Parity-basis: exact representation with κ_r = 0
strategy = ParityBasisCompression(rank_mode="exact")
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)

# Parity-basis with controllable smoothing
strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=5)
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)
```

| Strategy | Description | κ_r Behavior |
|----------|-------------|--------------|
| `LeverageCompression` | SVD-based compression (default) | Data-dependent |
| `AdaptiveRankCompression` | Auto-selects rank via VC analysis | Threshold-based |
| `ParityBasisCompression` | Fixed Walsh-Hadamard basis | Exact (κ_r=0) or closed-form |
| `CachedCompression` | Caches SVD for similar matrices | Same as Leverage |

**ParityBasisCompression** exploits the exact sparsity of the Hamiltonian coefficient vector in the parity basis. At rank `r = |supp(c)|`, it achieves `κ_r = 0` exactly, independent of the sampling distribution.

### Custom Strategies

```python
# Implement your own strategy
class MyStrategy:
    def compress(self, A, energies, coefficients, *, rank=None, rank_fraction=0.5):
        # Custom logic
        return CompressionResult(...)
```

## Benchmarks

HGLE variants demonstrate significant improvements over vanilla QAOA across multiple graph topologies and sizes. All methods use p=3 QAOA layers and Powell optimizer with max 200 function evaluations.

### Overall Performance (across all graph types)

| Method | Mean AR | Std | Gap vs Vanilla | κ_r (residual) | Rank |
|--------|---------|-----|----------------|----------------|------|
| Vanilla | 58.3% | 6.2% | — | 0.000 | 36 |
| **HGLE(SVD)** | **80.4%** | 4.3% | **+22.1%** | 0.355 | 8 |
| HGLE(PB) | 62.1% | 7.3% | +3.8% | 0.000 | 22 |
| AdaptiveHGLE | 72.3% | 9.0% | +14.0% | 0.063 | 29 |
| **MF-HGLE** | **79.3%** | 4.7% | **+21.0%** | 0.114 | 8 |

**Key findings:**
- HGLE(SVD) and MF-HGLE achieve ~20-22% improvement over vanilla QAOA
- Both maintain low variance (4-5% std) for consistent results
- AdaptiveHGLE provides +14% improvement with self-tuning configuration
- Fixed rank=8 compression achieves excellent bias-variance tradeoff

### Performance by Graph Topology

| Graph Type | Size | Vanilla AR | HGLE(SVD) AR | Gap |
|------------|------|------------|--------------|-----|
| 3-regular | n=12 | 55.1% | 85.6% | +30.5% |
| 3-regular | n=16 | 51.8% | 83.6% | +31.7% |
| 4-regular | n=12 | 57.7% | 81.9% | +24.2% |
| 4-regular | n=16 | 62.0% | 79.8% | +17.8% |
| Heavy-Hex | n=12 | 56.6% | 76.3% | +19.7% |
| Heavy-Hex | n=16 | 59.6% | 73.9% | +14.3% |
| Erdős-Rényi | n=12 | 56.9% | 82.6% | +25.6% |
| Erdős-Rényi | n=16 | 66.6% | 79.9% | +13.4% |

### Running Benchmarks

```bash
# Run comprehensive benchmark (all variants, multiple topologies)
uv run python experiments/benchmark_hgle_comprehensive.py --seeds 3

# Run variants comparison on regular graphs
uv run python experiments/benchmark_hgle_variants.py --seeds 5
```

**Result files:**
- `experiments/comprehensive_results.json` — Full results across topologies (3-regular, 4-regular, Heavy-Hex, Erdős-Rényi)
- `experiments/hgle_variants_results.json` — Detailed variants comparison on random regular graphs

### Approximation Ratio Calculation

AR is computed as `cut_value / optimal_cut × 100`, where:
- `cut_value = (total_weight - ⟨H⟩) / 2`
- `⟨H⟩` is the true Hamiltonian expectation (via Estimator, not HGLE approximation)
- `optimal_cut` is computed via brute-force enumeration

## Documentation

- [API Reference](https://qiskit-community.github.io/qiskit-addon-hgle/)
- [Tutorials](docs/tutorials/)
- [Design Document](qiskit_addon_hgle_design.md)
- [Compression Strategies Comparison](examples/compression_strategies_comparison.py) - Compare all strategies

## Citation

If you use this package, please cite:

```bibtex
@article{hgle2026,
title={Hamiltonian-Guided Leverage Embedding: Robust Subspace Compression for Efficient QAOA Parameter Estimation}, 
author={Sumanta Mukherjee and Kalyan Dasgupta and Surya Shravan Kumar Sajja and Kameshwaran Sampath and Abhishek Singh and Dhriti Verma and Dzung Phan and Jayant Kalagnanam},
year={2026},
eprint={2606.07814},
archivePrefix={arXiv},
primaryClass={quant-ph},
url={https://arxiv.org/abs/2606.07814}
}
```

## License

Apache 2.0
