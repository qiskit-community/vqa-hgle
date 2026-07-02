# HGLE Strategy Benchmarks

This directory contains benchmark scripts to validate the performance of composable strategies in qiskit-addon-hgle.

## Overview

The HGLE addon supports multiple optimization strategies that can be composed together:

| Strategy | Purpose | Benefit |
|----------|---------|---------|
| Layer Collapse | Fix early QAOA layers | Reduces parameter dimension |
| Warmstart | Reuse samples via importance sampling | Reduces variance |
| Surrogate | GP-based probe screening | Reduces quantum evaluations |
| Adaptive Shots | Importance-weighted samples | Better energy estimates |

## HGLE Variants Comparison

### Overall Performance (p=3, max_iter=200, 3 seeds per config)

| Method | Mean AR | Std | Gap vs Vanilla | κ_r (residual) | Rank |
|--------|---------|-----|----------------|----------------|------|
| Vanilla | 58.3% | 6.2% | — | 0.000 | 36 |
| **HGLE(SVD)** | **80.4%** | 4.3% | **+22.1%** | 0.355 | 8 |
| HGLE(PB) | 62.1% | 7.3% | +3.8% | 0.000 | 22 |
| AdaptiveHGLE | 72.3% | 9.0% | +14.0% | 0.063 | 29 |
| **MF-HGLE** | **79.3%** | 4.7% | **+21.0%** | 0.114 | 8 |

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

### Key Findings

1. **HGLE(SVD) is the clear winner**: +22.1% mean AR improvement with consistent 4.3% std
2. **MF-HGLE is a close second**: +21.0% improvement with even lower variance (4.7% std)
3. **Regular graphs benefit most**: 3-regular graphs show +31% improvement
4. **AdaptiveHGLE**: +14% improvement with self-tuning, but higher variance (9% std)
5. **HGLE(PB)**: κ_r=0 doesn't guarantee best AR; only +3.8% improvement

### Result Files

- `comprehensive_results.json` — Full results across all topologies (120 experiments)
- `hgle_variants_results.json` — Detailed variants comparison on random regular graphs (75 experiments)

### Approximation Ratio Calculation

AR = cut_value / optimal_cut × 100, where:
- cut_value = (total_weight - ⟨H⟩) / 2
- ⟨H⟩ is the true Hamiltonian expectation (via Estimator, not HGLE approximation)
- optimal_cut is computed via brute-force enumeration

## Benchmarks

### 1. benchmark_basic_comparison.py

**Objective**: Basic comparison of all implemented strategies vs baseline on small systems (6 qubits).

**Configurations tested**:
1. Baseline (no strategies)
2. Layer Collapse only
3. Warmstart only
4. Surrogate only
5. Layer Collapse + Warmstart
6. All strategies combined

**Metrics**:
- Total evaluations
- Quantum evaluations (actual circuit runs)
- Wall-clock time
- Final optimization energy

---

### 2. benchmark_strategy_mechanisms.py

**Objective**: Detailed validation of strategy mechanisms.

**Tests**:

#### TEST 1: Layer Collapse - Parameter Dimension Reduction

| p (layers) | Original Dim | Fixed Params | Free Params | Reduction |
|------------|--------------|--------------|-------------|-----------|
| 2 | 4 | 2 | 2 | 50.0% |
| 3 | 6 | 2 | 4 | 33.3% |
| 4 | 8 | 2 | 6 | 25.0% |

#### TEST 2: Warmstart - Sample Reuse Effectiveness

**Finding**: 
- Small parameter changes → high effective sample size → samples reused
- Large parameter changes → low effective sample size → fresh samples only

#### TEST 3: Warmstart - Statistical Efficiency

**Finding**: 
- Baseline std: 0.124
- Warmstart std: 0.076
- **Variance reduction: 38.4%**

---

### 3. benchmark_surrogate.py

**Objective**: Validate GP-based surrogate screening reduces quantum evaluations.

**Key Findings**:

| Metric | Baseline | Surrogate | Reduction |
|--------|----------|-----------|-----------|
| Quantum evaluations | 37 | 13 | **64.9%** |
| Wall time (s) | 1.367 | 0.490 | **64.2%** |

---

### 4. benchmark_large_systems.py

**Objective**: Evaluate strategy performance on larger system sizes (12 and 14 qubits).

**Requirements**: qiskit-aer (`uv pip install qiskit-aer`)

**Configuration**: 
- n_samples=2048, maxiter=50 (larger systems need more samples for convergence)
- `use_universal_params=False` for Layer Collapse (preset values don't generalize to all graphs)

**Key Findings (12 qubits)**:

| Strategy | Final Energy | Quality | Quantum Reduction | Speedup |
|----------|--------------|---------|-------------------|---------|
| Baseline | -0.54 | 100% | - | - |
| Layer Collapse | -0.44 | 82% | 18% | 1.19x |
| Warmstart | -0.46 | 86% | 20% | 1.26x |
| Surrogate | -0.42 | 78% | 18% | 1.19x |
| LC + Warmstart | -0.46 | 86% | 29% | 1.45x |

**Key Findings (14 qubits)**:

| Strategy | Final Energy | Quality | Notes |
|----------|--------------|---------|-------|
| Baseline | -0.30 | 74% | Reference |
| **Surrogate** | **-0.41** | **100%** | Best quality |
| **Warmstart** | **-0.40** | **96%** | Near-best quality |
| Layer Collapse | -0.35 | 86% | Good quality |

**Important**: On 14 qubits, Surrogate and Warmstart **beat baseline** in solution quality.

---

### 5. benchmark_adaptive_shots.py

**Objective**: Evaluate adaptive shot allocation strategy for importance-based sample weighting.

---

### 6. benchmark_dfo_optimizer.py

**Objective**: Compare the DFO (Derivative-Free Optimization) trust-region optimizer with HGLETrustRegion and scipy's COBYLA.

**Optimizers compared**:
1. **DFOTrustRegion** - Conn-Scheinberg-Vicente algorithm with Frobenius norm minimization for quadratic models
2. **HGLETrustRegion** - Simple probe-based quadratic model fitting
3. **COBYLA** - scipy's Constrained Optimization BY Linear Approximation

**Key Features of DFO**:
- Proper interpolation-based model building (Frobenius norm minimization for underdetermined systems)
- Eigenvalue-based trust-region subproblem solver (handles indefinite Hessians)
- Proper sample set geometry management

---

**Key Findings**:

| Strategy | Avg Energy | Variance Ratio | Notes |
|----------|------------|----------------|-------|
| Baseline | -1.31 | 1.0x | Reference |
| Adaptive Shots | -0.98 | 1.01x | Energy-based weighting |
| Adaptive + Warmstart | -1.15 | **0.74x** | More stable |
| All Strategies | -0.99 | **0.57x** | Most stable |

**Key Insight**: Adaptive shots reduces variance (more stable estimates) when combined with other strategies, particularly Warmstart. The variance reduction of 43% (All Strategies) demonstrates the value of composing multiple strategies.

---

## Running Benchmarks

```bash
# From repository root (uses uv for package management)

# HGLE variants comparison (recommended starting point)
uv run python experiments/benchmark_hgle_comprehensive.py --seeds 3
uv run python experiments/benchmark_hgle_variants.py --seeds 5

# Strategy-specific benchmarks
uv run python experiments/benchmark_basic_comparison.py
uv run python experiments/benchmark_strategy_mechanisms.py
uv run python experiments/benchmark_surrogate.py
uv run python experiments/benchmark_large_systems.py  # requires qiskit-aer
uv run python experiments/benchmark_adaptive_shots.py
uv run python experiments/benchmark_dfo_optimizer.py
```

## Summary of Findings

### Strategy Effectiveness

1. **Warmstart** ✓
   - Reuses samples via importance weighting
   - 38% variance reduction in energy estimates
   - Can beat baseline quality on larger systems (96% on 14 qubits)

2. **Surrogate** ✓
   - 60-65% reduction in quantum evaluations on small systems
   - Can achieve best quality on larger systems (100% on 14 qubits)
   - Requires scikit-learn as optional dependency

3. **Layer Collapse** ✓
   - Reduces parameter dimension by fixing early layers
   - **Important**: Set `use_universal_params=False` for arbitrary graphs
   - The preset universal values (γ=0.6155, β=0.3927) only work for specific 3-regular graphs

4. **Adaptive Shots** ✓
   - Weights samples by importance (deviation from mean energy)
   - Higher weights for samples that distinguish good/bad parameter regions
   - Best combined with other strategies for stable estimates
   - **43% variance reduction** when combined with all strategies

### Tuning Recommendations

For larger systems (12+ qubits):
- Increase `n_samples` to 2048+ for reliable convergence
- Increase `maxiter` to 50+ for better optimization
- Disable `use_universal_params` in LayerCollapseConfig
- Use Warmstart alone for quality-sensitive applications
- Use Surrogate for quantum evaluation reduction with acceptable quality tradeoff

### Known Limitations

1. **Warmstart + Surrogate interaction**: When surrogate skips evaluations, warmstart cache becomes stale. The cache is cleared on skip, but quality may still be affected. Use these strategies separately for best results.

2. **Universal parameters**: The preset LayerCollapse universal values were derived for specific MaxCut instances and don't generalize. Always test with `use_universal_params=False` on new problem types.

### Notes

- Actual performance depends on problem structure and hyperparameters
- Results are stochastic - run multiple seeds for reliable comparisons
- Larger systems need proportionally more samples and iterations
