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
- [features.py](./features.md) - Feature matrix construction (MaxCut/MIS, 2-local)
- [features_higher_order.py](./features_higher_order.md) - Feature matrix construction (LABS, k-local)
- [diagnostics.py](./diagnostics.md) - HES diagnostic scoring

### Compression Strategies
- [LeverageCompression](./strategies_leverage.md) - Default SVD-based compression
- [DirectCompression](./strategies_direct.md) - Full-fidelity baseline (no compression)
- [CachedCompression](./strategies_cached.md) - SVD-based compression with cross-call SVD caching

### Trust-Region Optimizers
- [trust_region.md](./trust_region.md) - HGLETrustRegion, DFOTrustRegion, and QFITrustRegion

### Support Modules
- [linalg.py](./linalg.md) - Linear algebra utilities (GPU-accelerated SVD)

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
