# AdaptiveMultiFidelityCompression (Strategy)

**File:** `qiskit_addon_hgle/strategies/multi_fidelity.py`

Adaptive multi-fidelity compression that dynamically blends SVD, Parity-Basis, and Direct estimation.

## Overview

Multi-fidelity compression combines three estimation approaches with adaptive weights:
- **SVD (LeverageCompression):** Low variance, moderate bias
- **Parity-Basis:** Low bias, moderate variance
- **Direct:** Zero bias, high variance

The affine combination: `E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_Direct`

## Class: AdaptiveMultiFidelityCompression

### Constructor

```python
AdaptiveMultiFidelityCompression(
    svd_rank: int = 10,
    initial_weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
    policy: WeightPolicy | None = None,
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `svd_rank` | `int` | `10` | Rank for SVD compression |
| `initial_weights` | `tuple` | `(0.5, 0.3, 0.2)` | Initial (α_SVD, α_PB, α_Direct) |
| `policy` | `WeightPolicy` | `CSSWeightPolicy` | Weight adaptation policy |

### Call Graph

```
AdaptiveMultiFidelityCompression.compress(A, energies, coefficients)
    │
    ├─► LeverageCompression.compress(A, energies, coefficients, rank=svd_rank)
    │   └─► E_svd, kappa_r_svd
    │
    ├─► ParityBasisCompression.compress(A, energies, coefficients)
    │   └─► E_pb, kappa_r_pb (= 0)
    │
    ├─► DirectCompression.compress(A, energies, coefficients)
    │   └─► E_direct
    │
    ├─► policy.compute_weights(PolicyInput)
    │   ├─► CQSScorer (Compression Quality)
    │   ├─► VRSScorer (Variance Reduction)
    │   ├─► EESScorer (Exploration-Exploitation)
    │   └─► BDSScorer (Bias Detection)
    │
    ├─► E_aff = α₁·E_svd + α₂·E_pb + α₃·E_direct
    │
    └─► Return CompressionResult(energy=E_aff, kappa_r=weighted_kappa)
```

## Weight Policies

### CSSWeightPolicy (Default)

Computes weights using Composite Scoring System:

```python
CSS = τ_cqs * CQS + τ_vrs * VRS + τ_ees * EES + τ_bds * BDS
weights = softmax(CSS * τ_css)
```

**Scorers:**
- **CQS (Compression Quality Score):** `1 - κ_r` — penalizes high residual
- **VRS (Variance Reduction Score):** `σ²_direct / σ²_method` — rewards variance reduction
- **EES (Exploration-Exploitation Score):** Phase-dependent boost
- **BDS (Bias Detection Score):** Detects systematic bias in estimates

### FixedWeightPolicy

For baselines and ablation:

```python
FixedWeightPolicy.uniform()    # (0.33, 0.33, 0.33)
FixedWeightPolicy.svd_only()   # (1.0, 0.0, 0.0)
FixedWeightPolicy.pb_only()    # (0.0, 1.0, 0.0)
```

## Context Setting

The strategy can adapt based on optimization context:

```python
strategy.set_context(iteration=50, total_budget=200)
```

This enables:
- **Early phase (exploration):** Higher α_SVD for stability
- **Late phase (exploitation):** Higher α_Direct for accuracy

## Compression Components

| Component | Bias | Variance | κ_r |
|-----------|------|----------|-----|
| SVD (Leverage) | Medium | Low | Data-dependent |
| Parity-Basis | Low | Medium | 0 (exact) |
| Direct | Zero | High | N/A |

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [LeverageCompression](./strategies_leverage.md) | Strategy | SVD component |
| [ParityBasisCompression](./strategies_parity.md) | Strategy | PB component |
| [DirectCompression](./strategies_direct.md) | Strategy | Direct component |
| [policies.py](./policies.md) | `CSSWeightPolicy` | Weight computation |
| [scorers.py](./scorers.md) | Various | Component scores |

## Usage Example

```python
from qiskit_addon_hgle import (
    HGLESampler,
    AdaptiveMultiFidelityCompression,
)
from qiskit_addon_hgle.policies import CSSWeightPolicy

# Custom policy with bias detection enabled
policy = CSSWeightPolicy(
    tau_css=1.0,
    enable_bds=True,  # For irregular topologies
)

strategy = AdaptiveMultiFidelityCompression(
    svd_rank=8,
    initial_weights=(0.5, 0.3, 0.2),
    policy=policy,
)

hgle = HGLESampler(sampler, ansatz, cost_op, strategy=strategy)
```

## When to Use

**Recommended for:**
- Variable landscape smoothness
- Hardware noise environments
- When neither SVD nor PB alone performs well
- Benchmarking (consistent across problem types)

**Consider alternatives when:**
- SCS is very high (> 0.8) → Pure SVD is sufficient
- Problem structure is known → Use Parity-Basis
- Shot budget is limited → Use Direct only

## Weight Evolution

Typical weight evolution during optimization:

```
Iteration   α_SVD    α_PB    α_Direct
-----------------------------------------
0 (init)    0.50     0.30    0.20
50          0.45     0.35    0.20
100         0.35     0.40    0.25
150         0.25     0.40    0.35
200         0.20     0.35    0.45
```

Early: Prioritize low variance (SVD)
Late: Prioritize low bias (Direct/PB)

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md)
- **Calls:** [LeverageCompression](./strategies_leverage.md), [ParityBasisCompression](./strategies_parity.md), [DirectCompression](./strategies_direct.md)
- **Parent:** [Architecture Overview](./README.md)
