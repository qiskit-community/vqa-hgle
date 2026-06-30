# HGLE Design Document

This document describes the architecture and design decisions of qiskit-addon-hgle.

## Overview

Hamiltonian-Guided Leverage Embedding (HGLE) is a compression technique for QAOA parameter optimization. It uses leverage-score sampling to efficiently approximate energy landscapes by exploiting the low effective rank structure that emerges from Hamiltonian structure.

## Core Algorithm

### Mathematical Foundation

Given a QAOA circuit with parameters θ, the energy expectation is:

```
E(θ) = <ψ(θ)|H|ψ(θ)> = Σ_x p(x|θ) E(x)
```

where x are computational basis states, p(x|θ) is the probability from the QAOA circuit, and E(x) is the classical energy.

HGLE reformulates this as a linear algebra problem:

1. **Feature Matrix A:** Each row corresponds to a sampled state x, with columns encoding Hamiltonian terms:
   - Column for each single-qubit Z term: ±1
   - Column for each ZZ interaction: ±1 (product of qubit values)
   - Constant column for energy offset

2. **Energy Vector E:** Classical energies E(x) for each sampled state

3. **Coefficient Vector c:** Hamiltonian coefficients

The energy estimate is: `Ê = c' (A'WA)^{-1} A'W E`

where W is a diagonal weight matrix (from leverage scores or sample counts).

### Compression Approaches

HGLE supports two compression approaches:

#### SVD-Based Compression (Default)

The key insight is that A often has low effective rank due to correlations induced by the Hamiltonian structure. HGLE compresses via truncated SVD:

```
A ≈ U_r Σ_r V_r'
```

This compression:
- Reduces noise from irrelevant directions
- Provides regularization (landscape smoothing)
- Enables efficient energy estimation

#### Parity-Basis Compression

The feature matrix has hidden algebraic structure: `A = D^{1/2} Φ` where `Φ ∈ {-1,+1}^{N×d}` is a sign matrix of parity functions and `D` is a diagonal weight matrix.

The coefficient vector `c` is **exactly sparse** in the fixed Walsh-Hadamard (parity) basis, with support equal to the active Hamiltonian terms. At rank `r = |supp(c)|`:

```
κ_r^PB = 0  (exactly, independent of sampling)
```

This provides:
- No per-iteration SVD computation
- Exact representation at moderate rank
- Controllable smoothing via rank selection

### Leverage Score Sampling

Leverage scores measure the importance of each sample for the regression:

```
ℓ_i = a_i' (A'A)^{-1} a_i
```

High leverage samples have outsized influence on the fit. HGLE uses leverage scores to weight samples, improving estimation efficiency.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    qiskit-addon-hgle                        │
├─────────────────────────────────────────────────────────────┤
│  Layer 4: HGLE                                              │
│    MinimumEigensolver-like interface                        │
│    Built-in optimizers (COBYLA, trust-region)               │
│                              ↑                              │
│  Layer 3: AdaptiveHGLE                                      │
│    Auto-configuration based on HES diagnostics              │
│    Regime detection and parameter tuning                    │
│                              ↑                              │
│  Layer 2: HGLESampler                                       │
│    Stateful wrapper, callable interface                     │
│    Strategy composition (warmstart, surrogate, etc.)        │
│                              ↑                              │
│  Layer 1: Pure Functions                                    │
│    compress_feature_matrix, build_ising_features            │
│    compute_leverage_scores, compute_hes                     │
└─────────────────────────────────────────────────────────────┘
```

### Layer 1: Pure Functions

Stateless functions for core compression operations:

- `build_ising_features()`: Construct feature matrix from samples
- `compress_feature_matrix()`: SVD compression with leverage scoring
- `compute_leverage_scores()`: Calculate statistical leverage
- `compute_hes()`: Diagnostic metrics (HES, EDS, SCS, etc.)

**Design rationale:** Pure functions enable testing, composition, and use in custom pipelines.

### Layer 2: HGLESampler

Stateful wrapper that:
- Manages circuit execution via Qiskit primitives
- Tracks optimization history (kappa_r, energies)
- Composes strategies (warmstart, surrogate, etc.)
- Provides callable interface for scipy optimizers

```python
hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
result = minimize(hgle, x0, method='COBYLA')
```

**Design rationale:** Users can plug HGLE into any optimizer that accepts a callable.

### Layer 3: AdaptiveHGLE

Self-tuning layer that:
- Computes HES diagnostics on initial samples
- Selects operating regime (standard, tuned, aggressive, alternative)
- Adjusts configuration parameters automatically

**Design rationale:** Most users shouldn't need to tune HGLE parameters manually.

### Layer 4: HGLE

Complete solution matching Qiskit's `MinimumEigensolver` pattern:
- `compute_minimum_eigenvalue(operator)` interface
- Built-in optimizer support
- Returns `HGLEResult` with eigenvalue, optimal_point, etc.

**Design rationale:** Drop-in replacement for VQE/QAOA workflows.

## Strategy System

### Composable Strategy Pattern

Strategies modify the evaluation pipeline through lifecycle hooks:

```
┌─────────────────────────────────────────────────────────────┐
│                    Evaluation Pipeline                       │
├─────────────────────────────────────────────────────────────┤
│  1. on_prepare(ctx)         → Parameter transformation       │
│  2. should_skip_evaluation  → Surrogate screening           │
│  3. [Circuit Execution]     → Quantum sampling              │
│  4. on_samples_collected    → Sample merging (warmstart)    │
│  5. compute_weights         → Importance weighting          │
│  6. [Compression]           → SVD + energy estimation       │
│  7. on_evaluation_complete  → History update                │
└─────────────────────────────────────────────────────────────┘
```

### Registry Pattern

Strategies register via decorators:

```python
@register_handler(WarmstartConfig)
class _WarmstartHandler(StrategyHandler[WarmstartConfig]):
    ...
```

The pipeline auto-discovers handlers based on config fields, enabling easy addition of new strategies (2-3 files instead of 6+).

### Available Strategies

**Composable Strategies (via HGLEConfig):**
1. **Warmstart:** Reuses samples via importance sampling when parameters change slightly
2. **Layer Collapse:** Fixes early QAOA layers to reduce parameter dimension
3. **Surrogate:** GP model predicts energy to skip quantum evaluations
4. **Adaptive Shots:** Weights samples by importance for stable estimates
5. **Multi-Fidelity:** Adaptive combination of SVD, Parity-Basis, and Direct estimation

**Compression Strategies (via strategy parameter):**
1. **LeverageCompression:** SVD-based compression with leverage scoring (default)
2. **AdaptiveRankCompression:** Auto-selects rank based on κ_r threshold
3. **ParityBasisCompression:** Fixed Walsh-Hadamard basis with exact sparsity
4. **CachedCompression:** Caches SVD decomposition for similar matrices
5. **AdaptiveMultiFidelityCompression:** Affine combination with dynamic weights

| Strategy | κ_r Behavior | Use Case |
|----------|--------------|----------|
| LeverageCompression | Data-dependent | General use, landscape smoothing |
| AdaptiveRankCompression | Threshold-based | When optimal rank is unknown |
| ParityBasisCompression (exact) | κ_r = 0 exactly | Exact surrogate, diagnostics |
| ParityBasisCompression (smooth) | Closed-form | Controllable smoothing |
| CachedCompression | Same as Leverage | Repeated similar evaluations |
| AdaptiveMultiFidelityCompression | Weighted average | Bias-variance tradeoff |

## HES Diagnostics

HGLE Effectiveness Score (HES) predicts algorithm performance:

```
HES = min(EDS, SCS, WCS, SSS)
```

Components:
- **EDS (Energy Distribution Score):** Energy variance relative to range
- **SCS (Sample Coverage Score):** Effective sample coverage
- **WCS (Weight Concentration Score):** Leverage score concentration
- **SSS (Subspace Stability Score):** SVD condition number

| HES Range | Regime | Interpretation |
|-----------|--------|----------------|
| ≥ 0.5 | Standard | HGLE works well |
| [0.35, 0.5) | Tuned | May need adjustment |
| [0.25, 0.35) | Aggressive | Increase samples |
| < 0.25 | Alternative | Consider other methods |

## Trust-Region Optimizers

### HGLETrustRegion

Simple probe-based approach:
1. Generate 2n+1 probes (coordinate directions)
2. Fit quadratic model via least squares
3. Solve subproblem with dogleg method
4. Accept/reject based on actual vs predicted reduction

### DFOTrustRegion

Advanced Conn-Scheinberg-Vicente algorithm:
1. Build interpolation model with Frobenius norm minimization
2. Solve subproblem via eigenvalue decomposition
3. Manage sample set geometry for well-poisedness

**Design rationale:** Two optimizers for different use cases - simple/fast vs robust/sophisticated.

## Higher-Order Hamiltonians

HGLE extends beyond 2-local (Ising) Hamiltonians to k-local terms:

```python
from qiskit_addon_hgle import build_higher_order_features

# Handles ZZZ, ZZZZ, etc. terms
A, E = build_higher_order_features(counts, structure, coefficients)
```

Feature matrix columns scale combinatorially with locality, so memory becomes a concern for high-locality Hamiltonians on large systems.

## Backend Compatibility

HGLE is sampler-agnostic, working with any `BaseSamplerV2`:

- `StatevectorSampler`: Exact but slow (matrix exponential)
- `AerSampler`: Fast simulation (recommended for >6 qubits)
- `IBM Runtime Sampler`: Real hardware execution

The library doesn't impose sampler choice - users select based on their needs.

## Dependencies

Core:
- `qiskit >= 1.0`
- `numpy`
- `scipy`

Optional:
- `scikit-learn`: For Surrogate strategy (GP model)
- `qiskit-aer`: For fast simulation
- `cupy`: For GPU-accelerated SVD
- `qopt-best-practices`: For optimized QAOA transpilation

## Multi-Fidelity Weight Policy Architecture

The multi-fidelity compression strategy uses a decoupled architecture separating weight computation from compression execution:

```
┌─────────────────────────────────────────────────────────────────┐
│              AdaptiveMultiFidelityCompression                    │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │ compress() → runs SVD/ParityBasis/Direct strategies         ││
│  │                        ↓                                     ││
│  │ PolicyInput: {energies, kappas, iteration, budget}          ││
│  │                        ↓                                     ││
│  │ WeightPolicy.update()                                        ││
│  │     ├── Scorers: CQS, VRS, BDS, EES, LSS                    ││
│  │     ├── CSS formula: CSS_i = CQS^(1-EES) × VRS^EES × ...    ││
│  │     └── Modifiers: EMA smoothing, stagnation shift          ││
│  │                        ↓                                     ││
│  │ PolicyOutput: {weights, diagnostics}                         ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

### Components

**Scorers** (`qiskit_addon_hgle.scorers`):
- `CQSScorer`: Compression Quality Score (1 - κ_r)
- `VRSScorer`: Variance Reduction Score (stateful, rolling variance)
- `BDSScorer`: Bias Detection Score (for irregular topologies like Heavy Hex)
- `EESScorer`: Exploration-Exploitation Score (optimization phase)
- `LSSScorer`: Landscape Smoothness Score (gradient consistency)

**Policies** (`qiskit_addon_hgle.policies`):
- `CSSWeightPolicy`: Theory-aligned CSS formula from the paper
- `FixedWeightPolicy`: Fixed weights for baselines and ablations

**Modifiers** (`qiskit_addon_hgle.policies.modifiers`):
- `EMASmoothing`: Exponential moving average for weight stability
- `StagnationShift`: Shift toward exploration when stagnating

### Design Benefits

1. **Independent testing:** Test CSS formula without running compression
2. **Easy composition:** Enable BDS by adding `BDSScorer()` to scorer list
3. **Swappable policies:** Compare CSS vs fixed vs future bandit/RL policies
4. **Backward compatible:** Same `AdaptiveMultiFidelityCompression` API

### CSS Formula

The Composite Strategy Score balances bias and variance:

```
CSS_i = CQS_i^(1-EES) × VRS_i^EES × BDS_i^λ × exp(λ·1[LSS<τ]·(1-CQS_i))
```

- **CQS** (Compression Quality): Dominates during exploitation (low EES)
- **VRS** (Variance Reduction): Dominates during exploration (high EES)
- **BDS** (Bias Detection): Penalizes strategies with systematic bias
- **LSS** (Landscape Smoothness): Boosts high-CQS on rugged landscapes

## Future Directions

1. **Neural surrogates:** Replace GP with neural network for better scaling
2. **Automatic differentiation:** Gradient estimation through HGLE
3. **Distributed execution:** Parallel strategy evaluation
4. **Hardware-aware tuning:** Auto-configure based on backend properties
5. **Bandit/RL policies:** Learn optimal weight adaptation from experience
