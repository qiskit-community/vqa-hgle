# Composable Strategy Architecture Design

## Overview

This document proposes a composable strategy architecture for qiskit-addon-hgle that enables combining multiple optimization strategies **without breaking existing functionality**.

## Design Principles

1. **Zero Breaking Changes** - All existing code continues to work unchanged
2. **Additive API** - New features added via optional config fields
3. **Internal Composition** - Complex orchestration hidden from users
4. **Qiskit Addon Compliant** - Follows patterns from qiskit-addon-obp/sqd

## Current Architecture (Unchanged)

The current implementation uses a single `CompressionStrategy` protocol:

```python
class CompressionStrategy(Protocol):
    def compress(self, A, energies, coefficients, *, rank=None, rank_fraction=0.5) -> CompressionResult:
        ...
```

**This protocol and all existing strategies remain unchanged.**

Current usage (continues to work):
```python
hgle = HGLESampler(
    sampler, ansatz, cost_op,
    config=HGLEConfig(rank=30),
    strategy=CachedCompression()
)
```

## Proposed Architecture

### User-Facing API: Extended HGLEConfig

New strategies are enabled via **optional fields** in `HGLEConfig`:

```python
@dataclass
class HGLEConfig:
    """Configuration for HGLESampler.
    
    Core settings (unchanged):
        rank: Target compression rank.
        rank_fraction: Fraction of features if rank is None.
        n_samples: Shots per evaluation.
        tau: Boltzmann temperature for weighting.
        track_diagnostics: Whether to compute HES diagnostics.
    
    Strategy settings (new, all optional):
        warmstart: Enable sample reuse via importance sampling.
        layer_collapse: Fix early QAOA layers to universal values.
        surrogate: Enable GP-based probe screening.
        adaptive_shots: Enable variance-aware shot allocation.
    """
    
    # Core settings (UNCHANGED)
    rank: int | None = None
    rank_fraction: float = 0.5
    n_samples: int = 1024
    tau: float = 1.0
    track_diagnostics: bool = True
    
    # Strategy settings (NEW - all default to None = disabled)
    warmstart: WarmstartConfig | None = None
    layer_collapse: LayerCollapseConfig | None = None
    surrogate: SurrogateConfig | None = None
    adaptive_shots: AdaptiveShotsConfig | None = None
```

### Usage Examples

```python
# EXISTING CODE - works exactly as before (zero changes needed)
hgle = HGLESampler(sampler, ansatz, cost_op)
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=CachedCompression())

# NEW: Enable warmstart via config
config = HGLEConfig(
    rank=30,
    warmstart=WarmstartConfig(reuse_fraction=0.5),
)
hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

# NEW: Combine multiple strategies
config = HGLEConfig(
    rank=30,
    warmstart=WarmstartConfig(reuse_fraction=0.5),
    layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
)
hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=CachedCompression())

# NEW: Full stack for maximum reduction
config = HGLEConfig(
    rank=30,
    warmstart=WarmstartConfig(),
    layer_collapse=LayerCollapseConfig(),
    surrogate=SurrogateConfig(screening_ratio=0.7),
    adaptive_shots=AdaptiveShotsConfig(),
)
hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=CachedCompression())
```

### Strategy Configuration Dataclasses

Each strategy has its own config dataclass (following Qiskit addon patterns like `OperatorBudget`):

```python
@dataclass
class WarmstartConfig:
    """Configuration for sample reuse via importance sampling."""
    reuse_fraction: float = 0.5
    min_effective_samples: int = 50
    max_weight_ratio: float = 10.0


@dataclass
class LayerCollapseConfig:
    """Configuration for fixing early QAOA layers."""
    n_layers_to_fix: int = 1
    use_universal_params: bool = True
    gamma_universal: float = 0.6155
    beta_universal: float = 0.3927


@dataclass  
class SurrogateConfig:
    """Configuration for GP-based probe screening."""
    screening_ratio: float = 0.7
    n_initial: int = 10
    kernel_lengthscale: float = 1.0
    ucb_kappa: float = 2.0


@dataclass
class AdaptiveShotsConfig:
    """Configuration for variance-aware shot allocation."""
    min_shots_per_probe: int = 32
    importance_exponent: float = 1.0
    distance_decay: float = 2.0
```

## Internal Architecture (Hidden from Users)

### Strategy Layers

Internally, strategies operate at different layers of the HGLE pipeline:

```
┌─────────────────────────────────────────────────────────────┐
│                    HGLE Pipeline                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   Circuit    │ -> │   Sampling   │ -> │ Compression  │  │
│  │    Layer     │    │    Layer     │    │    Layer     │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│        │                    │                    │          │
│        v                    v                    v          │
│  Layer Collapse       Warmstart            Cached SVD      │
│  Symmetry            Adaptive Shots      Adaptive Rank     │
│                                          Leverage Score    │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              Optimization Layer                       │  │
│  └──────────────────────────────────────────────────────┘  │
│        │                                                    │
│        v                                                    │
│  Surrogate (GP screening)                                  │
│  BFGS Probe                                                │
│  Trust Region                                              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Layer Definitions

| Layer | Intervention Point | Strategies |
|-------|-------------------|------------|
| **Circuit** | Before circuit execution | Layer Collapse (I), Symmetry (H) |
| **Sampling** | Sample collection/reuse | Warmstart (A), Adaptive Shots (C) |
| **Compression** | Feature matrix → energy | Cached SVD (F), Adaptive Rank, Leverage |
| **Optimization** | Around optimizer loop | Surrogate (D), BFGS Probe (B) |

### Internal Strategy Pipeline (Implementation Detail)

The pipeline is built **internally** from the config - users never see it:

```python
class _StrategyPipeline:
    """Internal orchestration of multiple strategies.
    
    This class is an implementation detail - users configure strategies
    via HGLEConfig, and this class handles the composition internally.
    """
    
    def __init__(self, config: HGLEConfig, compression_strategy: CompressionStrategy):
        self._config = config
        self._compression = compression_strategy
        
        # Initialize enabled strategies from config
        self._warmstart = _WarmstartHandler(config.warmstart) if config.warmstart else None
        self._layer_collapse = _LayerCollapseHandler(config.layer_collapse) if config.layer_collapse else None
        self._surrogate = _SurrogateHandler(config.surrogate) if config.surrogate else None
        self._adaptive_shots = _AdaptiveShotsHandler(config.adaptive_shots) if config.adaptive_shots else None
    
    def prepare_evaluation(self, params, iteration, prev_params):
        """Prepare for evaluation - apply circuit and sampling strategies."""
        context = {}
        
        # Circuit layer: layer collapse
        if self._layer_collapse:
            params = self._layer_collapse.transform_params(params, iteration)
            context['layer_collapse_active'] = True
        
        # Sampling layer: warmstart preparation
        if self._warmstart:
            context.update(self._warmstart.prepare(params, prev_params))
        
        # Sampling layer: adaptive shots
        if self._adaptive_shots:
            context.update(self._adaptive_shots.allocate(params))
        
        return params, context
    
    def should_evaluate(self, params, iteration, history):
        """Check if surrogate wants to skip this evaluation."""
        if self._surrogate and iteration > self._surrogate.n_initial:
            return self._surrogate.should_evaluate(params)
        return True
    
    def compress(self, A, energies, coefficients, **kwargs):
        """Delegate to the compression strategy."""
        return self._compression.compress(A, energies, coefficients, **kwargs)
```

### Updated HGLESampler (Minimal Changes)

```python
class HGLESampler:
    """HGLESampler with optional strategy composition.
    
    The __init__ signature is UNCHANGED - new strategies are enabled
    via optional fields in HGLEConfig.
    """
    
    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        cost_operator: SparsePauliOp,
        config: HGLEConfig | None = None,
        strategy: CompressionStrategy | None = None,  # UNCHANGED
    ):
        self._sampler = sampler
        self._ansatz = ansatz
        self._cost_operator = cost_operator
        self._config = config or HGLEConfig()
        self._strategy = strategy or LeverageCompression()
        
        # NEW: Build internal pipeline if any strategies enabled in config
        self._pipeline = self._build_pipeline()
        
        # ... rest unchanged ...
    
    def _build_pipeline(self) -> _StrategyPipeline | None:
        """Build internal pipeline if strategies are configured."""
        config = self._config
        if any([config.warmstart, config.layer_collapse, 
                config.surrogate, config.adaptive_shots]):
            return _StrategyPipeline(config, self._strategy)
        return None
    
    def evaluate(self, params: NDArray) -> HGLEEvaluation:
        """Evaluate with optional pipeline."""
        self._eval_count += 1
        
        # If no pipeline, use existing simple path (UNCHANGED behavior)
        if self._pipeline is None:
            return self._evaluate_simple(params)
        
        # With pipeline, use orchestrated path
        return self._evaluate_with_pipeline(params)
    
    def _evaluate_simple(self, params: NDArray) -> HGLEEvaluation:
        """Original evaluation path - completely unchanged."""
        # ... existing implementation exactly as before ...
    
    def _evaluate_with_pipeline(self, params: NDArray) -> HGLEEvaluation:
        """Evaluation with strategy pipeline."""
        iteration = self._eval_count
        
        # Prepare (circuit + sampling layers)
        params, context = self._pipeline.prepare_evaluation(
            params, iteration, self._prev_params
        )
        
        # Check surrogate
        if not self._pipeline.should_evaluate(params, iteration, self._history):
            return self._surrogate_prediction(params)
        
        # Execute circuit and collect samples
        # ... sampling with context ...
        
        # Compression (delegates to user's strategy)
        compression = self._pipeline.compress(A, energies, self._coefficients, ...)
        
        # Update state
        self._prev_params = params.copy()
        
        return HGLEEvaluation(...)
```

## Compatibility Matrix

```
                    │ LayerCollapse │ Warmstart │ Cached │ AdaptiveRank │ Surrogate │
────────────────────┼───────────────┼───────────┼────────┼──────────────┼───────────┤
LayerCollapse (I)   │       -       │     ✅    │   ✅   │      ✅      │     ✅    │
Warmstart (A)       │      ✅       │     -     │   ✅   │      ✅      │     ✅    │
Cached (F)          │      ✅       │    ✅     │   -    │      ⚠️*     │     ✅    │
AdaptiveRank        │      ✅       │    ✅     │  ⚠️*   │       -      │     ✅    │
Surrogate (D)       │      ✅       │    ✅     │   ✅   │      ✅      │     -     │

* Cached + AdaptiveRank: Both are compression strategies - user picks one via strategy= param
```

## File Structure (Additive)

```
qiskit_addon_hgle/
├── strategies/
│   ├── __init__.py           # Add new exports
│   ├── base.py               # UNCHANGED
│   ├── leverage.py           # UNCHANGED  
│   ├── adaptive_rank.py      # UNCHANGED
│   ├── cached.py             # UNCHANGED
│   │
│   ├── configs.py            # NEW: Strategy config dataclasses
│   ├── _pipeline.py          # NEW: Internal pipeline (private)
│   ├── _warmstart.py         # NEW: Warmstart handler (private)
│   ├── _layer_collapse.py    # NEW: Layer collapse handler (private)
│   ├── _surrogate.py         # NEW: Surrogate handler (private)
│   └── _adaptive_shots.py    # NEW: Adaptive shots handler (private)
```

## Migration Path (Zero Breaking Changes)

| Phase | Changes | Breaking? |
|-------|---------|-----------|
| **1** | Add strategy config dataclasses to `HGLEConfig` | ❌ No |
| **2** | Add internal `_StrategyPipeline` class | ❌ No |
| **3** | Add `_build_pipeline()` to `HGLESampler` | ❌ No |
| **4** | Add `_evaluate_with_pipeline()` path | ❌ No |
| **5** | Implement individual strategy handlers | ❌ No |

**All existing code continues to work unchanged.**

---

## Strategy Implementation Plans

This section provides detailed implementation plans for each of the 10 strategies from the circuit reduction strategies paper.

### Strategy A: Warmstart (Sampling Layer)

**Purpose**: Reuse samples from previous iterations via importance sampling, reducing fresh circuit evaluations.

**Key Algorithm**:
```
1. Cache samples {(bitstring, features, energy)} from iteration k
2. At iteration k+1, compute importance weights:
   w_i = exp((θ_{k+1} - θ_k)^T · ∇log π(s_i))
3. Clip weights: w_i = min(w_i, max_weight_ratio)
4. Compute effective sample size: n_eff = (Σw_i)² / Σw_i²
5. If n_eff >= threshold: reuse fraction of samples with weights
6. Combine reweighted cached samples with fresh samples
```

**Configuration**:
```python
@dataclass
class WarmstartConfig:
    reuse_fraction: float = 0.5          # Fraction of samples to reuse
    min_effective_samples: int = 50      # Threshold for cache validity
    max_weight_ratio: float = 10.0       # Importance weight clipping
    gradient_clip: float = 5.0           # Log-ratio clipping
```

**Integration Points**:
- `_WarmstartHandler.prepare()`: Compute importance weights, decide reuse ratio
- `_WarmstartHandler.process()`: Merge fresh and cached samples with weights
- State: `_sample_cache`, `_param_history`

**Complexity**: Low - operates only on sample reweighting

**Expected Reduction**: 1.5-2× fewer circuit evaluations

---

### Strategy B: BFGS Probe Reduction (Optimization Layer)

**Purpose**: Use quasi-Newton BFGS updates to maintain Hessian approximation, reducing probe complexity from O(p²) to O(1) per iteration.

**Key Algorithm**:
```
1. Initialize Hessian approximation B₀ = I
2. At each iteration:
   a. Estimate gradient g via finite differences (2p evaluations)
   b. Solve trust-region subproblem: min_δ g^T δ + ½ δ^T B δ, ||δ|| ≤ Δ
   c. Evaluate new point, compute actual vs predicted reduction
   d. BFGS update: B_{k+1} = B_k - (B_k s s^T B_k)/(s^T B_k s) + (y y^T)/(y^T s)
      where s = θ_{k+1} - θ_k, y = g_{k+1} - g_k
3. Use damped BFGS if curvature condition violated
```

**Configuration**:
```python
@dataclass
class BFGSProbeConfig:
    initial_hessian_scale: float = 1.0   # B₀ = scale * I
    damping: float = 0.2                 # Powell damping factor
    min_curvature: float = 1e-8          # Skip update threshold
    gradient_tol: float = 1e-4           # Convergence tolerance
```

**Integration Points**:
- Replaces trust-region subproblem solver
- Maintains Hessian approximation across iterations
- Compatible with existing trust-region framework

**Complexity**: Medium - requires gradient estimation infrastructure

**Expected Reduction**: O(p²) → O(p) probes per iteration

---

### Strategy C: Adaptive Shots (Sampling Layer)

**Purpose**: Allocate measurement shots non-uniformly based on probe importance, concentrating precision where it matters.

**Key Algorithm**:
```
1. Generate probe points around trust-region center
2. Compute importance weights based on distance from center:
   w_i = exp(-decay × (||δ_i|| / Δ)²)
3. Allocate shots proportionally:
   shots_i = min_shots + (budget - n × min_shots) × w_i / Σw_j
4. Fit quadratic model with weighted least squares:
   min_c ||W(Xc - y)||² where W_ii = √(shots_i)
```

**Configuration**:
```python
@dataclass
class AdaptiveShotsConfig:
    min_shots_per_probe: int = 32        # Minimum per probe
    importance_exponent: float = 1.0     # Weight power
    distance_decay: float = 2.0          # Gaussian decay rate
```

**Integration Points**:
- `_AdaptiveShotsHandler.allocate()`: Compute probe importance, allocate shots
- Modifies `n_samples` per probe dynamically
- Works with trust-region probe generation

**Complexity**: Low - simple shot reallocation

**Expected Reduction**: 1.73× with -0.9% quality change

---

### Strategy D: Surrogate Pre-screening (Optimization Layer)

**Purpose**: Use Gaussian Process surrogate to pre-screen probe directions, avoiding expensive evaluations for unpromising points.

**Key Algorithm**:
```
1. Maintain GP surrogate fitted to past (θ, E) evaluations
2. For each candidate probe point:
   a. Predict mean μ and variance σ² from GP
   b. Compute acquisition function: UCB(θ) = -μ + κ√σ²
3. Rank probes by acquisition value
4. Only evaluate top fraction on quantum computer
5. Update GP with new observations
```

**Configuration**:
```python
@dataclass
class SurrogateConfig:
    kernel_lengthscale: float = 1.0      # RBF kernel parameter
    kernel_variance: float = 1.0         # Signal variance
    noise_variance: float = 0.1          # Observation noise
    ucb_kappa: float = 2.0               # Exploration coefficient
    max_gp_points: int = 50              # Training set limit
    screening_ratio: float = 0.7         # Fraction to evaluate
```

**Integration Points**:
- `_SurrogateHandler.should_evaluate()`: GP-based screening decision
- `_SurrogateHandler.update()`: Add observation to GP training set
- `_SurrogateHandler.predict()`: Return surrogate prediction when skipping

**Dependencies**: scikit-learn (GaussianProcessRegressor) - optional extra

**Complexity**: Higher - requires GP model maintenance

**Expected Reduction**: 2.47× with -0.3% quality change

---

### Strategy E: Progressive Sparsification (Circuit Layer)

**Purpose**: Start optimization on sparse graph approximations, progressively adding edges as optimization converges.

**Key Algorithm**:
```
1. Compute Fiedler ordering of graph vertices
2. Create hierarchy of sparse graphs:
   - Level 0: edges with |fiedler_idx[u] - fiedler_idx[v]| ≤ bandwidth₀ × n
   - Level k: bandwidth_k = bandwidth₀ × growth^k
3. Optimize on sparsest graph first
4. Use optimal parameters as warm-start for next level
5. Repeat until reaching original graph
```

**Configuration**:
```python
@dataclass
class ProgressiveSparseConfig:
    initial_bandwidth: float = 0.3       # Starting sparsity
    bandwidth_growth: float = 1.5        # Growth factor per level
    n_levels: int = 3                    # Hierarchy depth
    convergence_threshold: float = 0.05  # Early stopping
    min_edges_fraction: float = 0.2      # Minimum edge retention
```

**Integration Points**:
- Creates modified Hamiltonians for each level
- Chains optimization across levels
- Uses parameter lifting between levels

**Complexity**: Medium - requires graph manipulation

**Expected Reduction**: Depth-dependent, significant for deep QAOA

---

### Strategy F: Leverage Cache (Compression Layer) ✅ IMPLEMENTED

**Purpose**: Cache SVD decompositions when feature matrices are similar between evaluations.

**Current Implementation**: `CachedCompression` in `strategies/cached.py`

**Key Algorithm**:
```
1. For new feature matrix A:
   a. Search cache for similar matrix (Frobenius norm difference < threshold)
   b. If found: reuse cached U, S, V^T
   c. If not: compute new SVD, add to cache
2. LRU eviction when cache exceeds max_size
```

**Configuration** (existing):
```python
@dataclass
class CachedCompression:
    cache_threshold: float = 0.1         # Reuse threshold
    max_cache_size: int = 5              # LRU cache limit
```

---

### Strategy G: RG-Guided Optimization (Circuit Layer)

**Purpose**: Use renormalization group hierarchy - solve on coarse-grained graphs first, lift parameters to guide fine-scale optimization.

**Key Algorithm**:
```
1. Build RG hierarchy via spectral clustering:
   - Level 0: original graph G
   - Level k: cluster vertices, merge edges with weight sum
2. Optimize on coarsest graph (fewest nodes)
3. Lift parameters to finer level:
   γ_fine = γ_coarse × (J_coarse_norm / J_fine_norm)
   β_fine = β_coarse
4. Refine on finer graph starting from lifted parameters
5. Repeat until reaching original graph
```

**Configuration**:
```python
@dataclass
class RGGuidedConfig:
    coarsening_ratio: float = 0.5        # Size reduction per level
    n_levels: int = 3                    # Hierarchy depth
    min_graph_size: int = 4              # Coarsest graph floor
    lifting_method: str = "coupling_scaled"  # Parameter lifting
    refinement_iterations: int = 10      # Iterations per level
```

**Integration Points**:
- Graph coarsening utilities
- Multi-scale optimization loop
- Parameter lifting between scales

**Dependencies**: networkx (spectral clustering)

**Complexity**: Medium-High - requires graph coarsening infrastructure

---

### Strategy H: Symmetry Exploitation (Circuit Layer)

**Purpose**: Exploit graph automorphisms to reduce effective parameter space and enable orbit-averaged measurements.

**Key Algorithm**:
```
1. Detect graph automorphisms (permutations preserving adjacency)
2. Compute vertex orbits (equivalence classes under automorphisms)
3. Compute edge orbits
4. For measurements: average correlations within edge orbits
   - Variance reduction factor ≈ average orbit size
5. (Optional) Reduce parameters by sharing across orbits
```

**Configuration**:
```python
@dataclass
class SymmetryConfig:
    detect_automorphisms: bool = True    # Enable detection
    use_orbit_averaging: bool = True     # Average measurements
    tolerance: float = 1e-6              # Approximate symmetry
```

**Integration Points**:
- Post-processing: orbit-averaged measurements
- Variance reduction in energy estimation

**Dependencies**: networkx (automorphism detection), optionally pynauty

**Complexity**: Low-Medium - automorphism detection can be expensive for large graphs

**Expected Improvement**: Variance reduction, not circuit reduction

---

### Strategy I: Layer Collapse (Circuit Layer)

**Purpose**: Fix early QAOA layers to universal parameter values, reducing optimization dimension.

**Key Algorithm**:
```
1. For MaxCut on 3-regular graphs, use known universal parameters:
   p=1: γ* = 0.6155, β* = 0.3927
   p=2: γ* = [0.4313, 0.6510], β* = [0.5902, 0.2369]
2. Fix first n_fix layers to universal values
3. Optimize remaining layers only
4. Dimension reduction: 2p → 2(p - n_fix)
```

**Configuration**:
```python
@dataclass
class LayerCollapseConfig:
    n_layers_to_fix: int = 1             # Layers to fix
    use_universal_params: bool = True    # Use known optimal values
    gamma_universal: float = 0.6155      # Universal γ for p=1
    beta_universal: float = 0.3927       # Universal β for p=1
    warmup_iterations: int = 5           # Full opt before fixing
```

**Integration Points**:
- `_LayerCollapseHandler.transform_params()`: Fix parameter values for early layers
- Reduced-dimension optimization wrapper
- Parameter expansion for final circuit

**Complexity**: Low - straightforward parameter fixing

**Expected Reduction**: 18.6× (highest among all strategies!)

---

### Strategy J: Measurement Grouping (Sampling Layer)

**Purpose**: Group commuting Hamiltonian terms for simultaneous measurement, optimize shot allocation across groups.

**Key Algorithm**:
```
1. Identify Pauli terms in Hamiltonian
2. Build non-commutativity graph (edges = non-commuting pairs)
3. Find minimum coloring → measurement groups
4. For Ising Hamiltonians: all ZZ terms commute → K=1 group
5. Allocate shots proportionally to group variance:
   N_k ∝ σ_k (variance-proportional allocation)
```

**Configuration**:
```python
@dataclass
class MeasurementGroupingConfig:
    use_variance_aware_allocation: bool = True
    pilot_fraction: float = 0.1          # Shots for variance estimate
    min_shots_per_group: int = 10        # Minimum per group
```

**Integration Points**:
- Pre-processing: group Hamiltonian terms
- Pilot measurements for variance estimation
- Variance-aware shot allocation

**Note**: For pure Ising Hamiltonians (MaxCut), K=1 so grouping provides no circuit reduction, but variance-aware allocation still helps.

**Complexity**: Low for Ising, Medium for general Hamiltonians

---

## Implementation Priority

Based on impact and complexity:

| Priority | Strategy | Reduction | Complexity | Reason |
|----------|----------|-----------|------------|--------|
| **1** | Layer Collapse (I) | 18.6× | Low | Highest impact, easiest to implement |
| **2** | Warmstart (A) | ~1.5× | Low | Clean integration, low risk |
| **3** | Surrogate (D) | 2.47× | Medium | High impact, GP adds dependency |
| **4** | Adaptive Shots (C) | 1.73× | Low | Simple, moderate impact |
| **5** | BFGS Probe (B) | O(p²)→O(p) | Medium | Good for deep QAOA |
| **6** | Symmetry (H) | Variance | Low-Med | Depends on graph structure |
| **7** | Progressive Sparse (E) | Variable | Medium | Graph manipulation needed |
| **8** | RG-Guided (G) | Variable | High | Complex multi-scale setup |
| **9** | Measurement Grouping (J) | K=1 for Ising | Low | Limited benefit for MaxCut |
| - | Leverage Cache (F) | - | - | Already implemented |

## Summary

This design provides:

1. **Zero breaking changes** - All existing code continues to work
2. **Config-based composition** - Enable strategies via `HGLEConfig` fields
3. **Internal orchestration** - `_StrategyPipeline` hidden from users
4. **Qiskit addon compliant** - Follows `OperatorBudget` pattern from OBP/SQD
5. **Additive file structure** - New files are private (`_*.py`)
6. **Detailed implementation plans** - Each strategy has clear algorithm and integration points
