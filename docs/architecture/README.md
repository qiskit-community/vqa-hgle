# HGLE Architecture Documentation

This directory contains linked documentation for the qiskit-addon-hgle codebase, organized as a caller-callee graph with detailed functionality descriptions.

## Architectural Layers

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         qiskit-addon-hgle                               │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 4: HGLE (MinimumEigensolver-like interface)                      │
│      Complete solution with built-in optimizers                         │
│                              ↓ uses                                     │
│  Layer 3: AdaptiveHGLE (self-tuning)                                    │
│      Auto-configures based on HES diagnostics                           │
│                              ↓ uses                                     │
│  Layer 2: HGLESampler (stateful wrapper)                                │
│      Callable objective function for any optimizer                      │
│                              ↓ uses                                     │
│  Layer 1: Pure Functions                                                │
│      compress_feature_matrix, build_ising_features, compute_hes, etc.   │
└─────────────────────────────────────────────────────────────────────────┘
```

## Module Index

### Entry Points (User-Facing)
- [HGLE](./layer4_hgle.md) - High-level MinimumEigensolver interface
- [HGLESampler](./layer2_sampler.md) - Callable objective function
- [AdaptiveHGLE](./layer3_adaptive.md) - Self-tuning HGLE

### Core Computation
- [compression.py](./compression.md) - SVD-based compression primitives
- [features.py](./features.md) - Feature matrix construction
- [diagnostics.py](./diagnostics.md) - HES diagnostic scoring

### Compression Strategies
- [LeverageCompression](./strategies_leverage.md) - Default SVD-based compression
- [AdaptiveRankCompression](./strategies_adaptive_rank.md) - VC-adaptive rank selection
- [ParityBasisCompression](./strategies_parity.md) - Exact parity-basis representation
- [DirectCompression](./strategies_direct.md) - Full-fidelity baseline (no compression)
- [CachedCompression](./strategies_cached.md) - SVD-caching for efficiency
- [AdaptiveMultiFidelityCompression](./strategies_multifidelity.md) - Dynamic multi-fidelity blending

### Strategy Handlers (Pipeline Extensions)
- [WarmstartHandler](./handlers_warmstart.md) - Sample reuse via importance sampling
- [SurrogateHandler](./handlers_surrogate.md) - GP-based probe pre-screening
- [AdaptiveShotsHandler](./handlers_adaptive_shots.md) - Variance-aware sample weighting
- [LayerCollapseHandler](./handlers_layer_collapse.md) - Fix early QAOA layers

### Support Modules
- [linalg.py](./linalg.md) - Linear algebra utilities (GPU-accelerated SVD)
- [trust_region.py](./trust_region.md) - Trust region optimizer for HGLE

## Call Graph Overview

```
User Code
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│ HGLE.compute_minimum_eigenvalue()                                │
│   ├─► AdaptiveHGLE() or HGLESampler()                            │
│   ├─► HGLETrustRegion.minimize() or scipy.optimize.minimize()    │
│   └─► HGLEResult                                                 │
└──────────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│ HGLESampler.__call__(params)                                     │
│   ├─► sampler.run(circuit, params)  [Qiskit Primitive]           │
│   ├─► build_ising_features(counts, edges, coefficients)          │
│   ├─► strategy.compress(A, energies, coefficients)               │
│   └─► compute_hes(A, energies, counts, coefficients)             │
└──────────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│ LeverageCompression.compress()                                   │
│   └─► compress_feature_matrix(A, energies, coefficients)         │
│         ├─► safe_svd(A)                                          │
│         ├─► leverage_scores = Σ U_r²                             │
│         ├─► kappa_r = ‖c - V_r V_r^T c‖ / ‖c‖                    │
│         └─► energy = Σ weights * energies                        │
└──────────────────────────────────────────────────────────────────┘
```

## Navigation

Start with [HGLE (Layer 4)](./layer4_hgle.md) for a top-down view, or [compression.py](./compression.md) for bottom-up understanding.
