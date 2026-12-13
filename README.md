# vqa-hgle

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE.txt)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Code style: Google docstrings](https://img.shields.io/badge/docstrings-Google%20style-informational.svg)](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html)

**Hamiltonian-Guided Leverage Embedding (HGLE)**: Robust Subspace Compression for VQA (QAOA/VQE) Parameter Estimation.

> [!NOTE]
> This repository is under active development and the code here should not be considered stable. This is not an officially supported IBM Quantum software.

HGLE is a compression technique that uses leverage-score sampling to enable efficient energy landscape approximation in QAOA and other variational algorithms. This Qiskit-based package provides a layered architecture from pure functions to a complete `MinimumEigensolver`-like interface, plus a family of trust-region optimizers.

## Installation

### From PyPI (when available)

```bash
pip install vqa-hgle
```

### From Source with uv (Recommended)

[uv](https://docs.astral.sh/uv/) is a fast Python package manager that handles dependencies and virtual environments automatically.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone https://github.com/qiskit-community/vqa-hgle.git
cd vqa-hgle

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
git clone https://github.com/qiskit-community/vqa-hgle.git
cd vqa-hgle

pip install -e .

# With optional dependencies
pip install -e ".[dev]"
```

Core dependencies and optional extras are declared in `pyproject.toml`.

### Optional Dependencies

| Extra | Description | Install |
|-------|-------------|---------|
| `aer` | Qiskit Aer simulator | `pip install -e ".[aer]"` or `uv sync --extra aer` |
| `runtime` | IBM Quantum Runtime | `pip install -e ".[runtime]"` or `uv sync --extra runtime` |
| `dev` | Development + testing | `pip install -e ".[dev]"` or `uv sync --extra dev` |

```bash
# Install all optional dependencies
pip install -e ".[dev,aer,runtime]"
# or with uv
uv sync --all-extras
```

## Quick Start

### Using the High-Level Interface (Layer 4)

```python
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from vqa_hgle import HGLE
from vqa_hgle.utils import maxcut_operator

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
from vqa_hgle import HGLESampler, HGLEConfig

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
from vqa_hgle import (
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

### Problem Types

Beyond MaxCut, HGLE ships structured problem definitions for:

- **MaxCut** (`MaxCutSystem`) — maximum cut on a weighted graph.
- **MIS** (`MISSystem`) — Maximum Independent Set, via a penalty-based QUBO Hamiltonian.
- **LABS** (`LABSSystem`) — Low Autocorrelation Binary Sequences, which requires higher-order (up to 4-body ZZZZ) Hamiltonian terms; `HGLESampler` auto-detects these.

```python
from vqa_hgle.systems import MaxCutSystem, MISSystem, LABSSystem

mis = MISSystem(n_qubits=4, edges=[(0, 1), (1, 2), (2, 3), (3, 0)])
cost_op = mis.get_hamiltonian()
```

See [examples/mis_example.py](examples/mis_example.py) and [examples/labs_example.py](examples/labs_example.py).

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         vqa-hgle                               │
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
| < 0.25 | Alternative | Consider a trust-region optimizer or direct gradient |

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
from vqa_hgle import HGLESampler, HGLEConfig
from vqa_hgle.utils import maxcut_operator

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
from vqa_hgle import (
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

## Trust-Region Optimizers

HGLE provides three trust-region optimizers that share a common `minimize(x0)` interface and are drop-in alternatives to `scipy.optimize.minimize`.

### HGLETrustRegion (Simple)

A probe-based quadratic-model trust-region method with a dogleg step, applicable to any black-box objective (including QAOA):

```python
from vqa_hgle import HGLETrustRegion, TrustRegionConfig

config = TrustRegionConfig(initial_radius=0.5, max_iterations=50)
optimizer = HGLETrustRegion(hgle_sampler, n_params=4, config=config)
result = optimizer.minimize(x0)
```

**Optional GP-surrogate probe skipping**: `HGLETrustRegion` re-evaluates `2n` probes from
scratch every iteration. Setting `gp_surrogate=True` maintains a lightweight Gaussian-process
surrogate (the same numpy-only `GPSurrogate` used by `QFITrustRegion`, but with a plain
Euclidean metric since this optimizer has no QFI matrix) over every real evaluation, and
reuses its prediction for a probe only when the surrogate's confidence interval is tight
enough that a wrong substitution couldn't meaningfully change the fitted model:

```python
config = TrustRegionConfig(
    gp_surrogate=True,
    gp_min_points=8,       # observations required before any prediction is trusted
    gp_warmstart_points=8, # extra points sampled upfront to seed the surrogate
)
optimizer = HGLETrustRegion(hgle_sampler, n_params=4, config=config)
result = optimizer.minimize(x0)
print(f"Probes reused via GP surrogate: {optimizer.n_gp_skips}")
```

Opt-in and off by default; most useful when objective evaluations (e.g. real circuit runs)
are expensive relative to the extra bookkeeping.

### DFOTrustRegion (Advanced)

Based on the Conn-Scheinberg-Vicente derivative-free optimization algorithm with Frobenius norm minimization; also applicable to any black-box objective (including QAOA):

```python
from vqa_hgle import DFOTrustRegion, DFOConfig

config = DFOConfig(initial_radius=0.5, max_iterations=100)
optimizer = DFOTrustRegion(hgle_sampler, n_params=4, config=config)
result = optimizer.minimize(x0)
```

**DFO advantages:**
- Proper interpolation-based model building (Frobenius norm minimization)
- Eigenvalue-based subproblem solver (handles indefinite Hessians)
- Better sample set geometry management

This algorithm is adapted from Conn, Scheinberg, and Vicente, *Introduction to Derivative-Free Optimization* (SIAM, 2009); see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for attribution.

### QFITrustRegion (Ansatz-Aware)

Shapes its trust region using the ansatz's Quantum Fisher Information (QFI) matrix combined with an exact per-axis sinusoid fit `C(theta) = A + B*cos(theta) + D*sin(theta)`. This gives faster convergence than the black-box optimizers above, but **requires every parameter to enter the circuit through exactly one native rotation gate** (e.g. a layer of per-qubit `RY`/`RZ` gates) — it is **not** compatible with `QAOAAnsatz`, whose shared mixer/cost angles violate that assumption:

```python
from vqa_hgle.qfi_trust_region import QFIConfig, QFITrustRegion

# ansatz/sampler auto-detected from an HGLESampler objective
config = QFIConfig(max_iterations=30, qfi_method="lincomb_qgt")
optimizer = QFITrustRegion(hgle_sampler, n_params=ansatz.num_parameters, config=config)
result = optimizer.minimize(x0)
```

See [examples/qfi_trust_region_basic.py](examples/qfi_trust_region_basic.py) and [docs/tutorials/trust_region.md](docs/tutorials/trust_region.md) for a full walkthrough, including the `check_axis_model` guard that raises `AxisModelMismatchError` when the ansatz violates the one-sinusoid-per-axis assumption.

## Compression Strategies

HGLE supports multiple compression strategies that can be selected based on your needs:

```python
from vqa_hgle import HGLESampler
from vqa_hgle.strategies import (
    LeverageCompression,  # SVD-based (default)
    DirectCompression,    # No compression, sample mean
    CachedCompression,    # SVD-based, with SVD caching across similar batches
)

# Default: SVD-based leverage compression
hgle = HGLESampler(sampler, ansatz, cost_op)

# Direct: unbiased sample-mean estimate, no compression
strategy = DirectCompression()
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)

# Cached: reuses a prior SVD when the feature matrix hasn't changed much,
# trading a small amount of accuracy tolerance for fewer SVD computations
strategy = CachedCompression(cache_threshold=0.1, max_cache_size=5)
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)
```

| Strategy | Description | κ_r Behavior |
|----------|-------------|--------------|
| `LeverageCompression` | SVD-based compression (default) | Data-dependent |
| `DirectCompression` | No compression, sample mean | Zero (unbiased) |
| `CachedCompression` | SVD-based, caches/reuses SVDs across similar feature matrices | Data-dependent |

### Custom Strategies

```python
# Implement your own strategy
class MyStrategy:
    def compress(self, A, energies, coefficients, *, rank=None, rank_fraction=0.5):
        # Custom logic
        return CompressionResult(...)
```

## Documentation

- [Full documentation](https://qiskit-community.github.io/vqa-hgle/) (build locally with `tox -e docs`)
- [Architecture overview](docs/architecture/README.md)
- [Tutorials](docs/tutorials/)
- [Guides](docs/guides/)
- [Examples](examples/)

## Citation

If you use this package, please cite:

```bibtex
@article{hgle2026,
title={Hamiltonian-Guided Leverage Embedding: Robust Subspace Compression for Efficient VQA (QAOA/VQE) Parameter Estimation}, 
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
