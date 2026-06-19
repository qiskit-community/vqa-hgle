# Composable Strategy Architecture Design

## Overview

This document proposes a composable strategy architecture for qiskit-addon-hgle that enables combining multiple optimization strategies without breaking existing functionality.

## Current Architecture

The current implementation uses a single `CompressionStrategy` protocol:

```python
class CompressionStrategy(Protocol):
    def compress(self, A, energies, coefficients, *, rank=None, rank_fraction=0.5) -> CompressionResult:
        ...
```

**Limitation**: Only one strategy can be active at a time.

## Proposed Architecture

### Design Principles

1. **Backward Compatible** - Existing code continues to work
2. **Opt-in Composition** - Users explicitly enable composition
3. **Clear Intervention Points** - Strategies operate at well-defined stages
4. **Minimal Coupling** - Strategies don't need to know about each other

### Strategy Layers

Strategies operate at different layers of the HGLE pipeline:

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

### Protocol Hierarchy

```python
from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable
from dataclasses import dataclass
from enum import Enum, auto

class StrategyLayer(Enum):
    """Layer at which a strategy operates."""
    CIRCUIT = auto()      # Modifies circuit before execution
    SAMPLING = auto()     # Modifies sample collection
    COMPRESSION = auto()  # Modifies feature matrix compression
    OPTIMIZATION = auto() # Wraps optimization loop


@dataclass
class StrategyMetadata:
    """Metadata describing a strategy's characteristics."""
    name: str
    layer: StrategyLayer
    description: str
    compatible_with: list[str] = None  # Strategy names this composes with
    incompatible_with: list[str] = None  # Mutual exclusions


@runtime_checkable
class BaseStrategy(Protocol):
    """Base protocol all strategies implement."""
    
    @property
    def metadata(self) -> StrategyMetadata:
        """Return strategy metadata."""
        ...
    
    def reset(self) -> None:
        """Reset any internal state."""
        ...


# Layer-specific protocols

@runtime_checkable
class CircuitStrategy(BaseStrategy, Protocol):
    """Strategies that modify the circuit before execution."""
    
    def transform_circuit(
        self,
        circuit: QuantumCircuit,
        params: NDArray[np.float64],
        iteration: int,
    ) -> tuple[QuantumCircuit, NDArray[np.float64]]:
        """Transform circuit and/or parameters.
        
        Args:
            circuit: Original ansatz circuit.
            params: Current parameters.
            iteration: Current optimization iteration.
            
        Returns:
            Tuple of (transformed_circuit, transformed_params).
        """
        ...


@runtime_checkable  
class SamplingStrategy(BaseStrategy, Protocol):
    """Strategies that modify sample collection."""
    
    def prepare_sampling(
        self,
        params: NDArray[np.float64],
        prev_params: NDArray[np.float64] | None,
        sample_cache: dict | None,
    ) -> dict:
        """Prepare for sampling phase.
        
        Returns context dict with:
        - 'n_fresh_samples': how many new samples needed
        - 'reuse_samples': cached samples to reuse
        - 'weights': importance weights for reused samples
        """
        ...
    
    def process_samples(
        self,
        counts: dict[str, int],
        context: dict,
    ) -> tuple[dict[str, int], NDArray[np.float64]]:
        """Process samples after collection.
        
        Returns:
            Tuple of (processed_counts, sample_weights).
        """
        ...


@runtime_checkable
class CompressionStrategy(BaseStrategy, Protocol):
    """Strategies that modify feature matrix compression."""
    
    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
        context: dict | None = None,
    ) -> CompressionResult:
        """Compress feature matrix and estimate energy."""
        ...


@runtime_checkable
class OptimizationStrategy(BaseStrategy, Protocol):
    """Strategies that wrap the optimization loop."""
    
    def should_evaluate(
        self,
        params: NDArray[np.float64],
        iteration: int,
        history: list[tuple[NDArray, float]],
    ) -> bool:
        """Decide whether to perform full circuit evaluation.
        
        Used by Surrogate strategy to skip unpromising probes.
        """
        ...
    
    def update(
        self,
        params: NDArray[np.float64],
        energy: float,
        metadata: dict,
    ) -> None:
        """Update internal model after evaluation."""
        ...
    
    def predict(
        self,
        params: NDArray[np.float64],
    ) -> tuple[float, float]:
        """Predict energy without circuit evaluation.
        
        Returns:
            Tuple of (predicted_energy, uncertainty).
        """
        ...
```

### Strategy Pipeline

```python
@dataclass
class StrategyPipeline:
    """Composes multiple strategies across layers.
    
    Example:
        >>> pipeline = StrategyPipeline(
        ...     circuit=[LayerCollapseStrategy()],
        ...     sampling=[WarmstartStrategy()],
        ...     compression=[CachedCompression()],
        ...     optimization=[SurrogateStrategy()],
        ... )
        >>> hgle = HGLESampler(sampler, ansatz, cost_op, pipeline=pipeline)
    """
    
    circuit: list[CircuitStrategy] = None
    sampling: list[SamplingStrategy] = None
    compression: list[CompressionStrategy] = None
    optimization: list[OptimizationStrategy] = None
    
    def __post_init__(self):
        self.circuit = self.circuit or []
        self.sampling = self.sampling or []
        self.compression = self.compression or []
        self.optimization = self.optimization or []
        self._validate_compatibility()
    
    def _validate_compatibility(self):
        """Check that all strategies are compatible."""
        all_strategies = (
            self.circuit + self.sampling + 
            self.compression + self.optimization
        )
        names = {s.metadata.name for s in all_strategies}
        
        for strategy in all_strategies:
            meta = strategy.metadata
            if meta.incompatible_with:
                conflicts = names & set(meta.incompatible_with)
                if conflicts:
                    raise ValueError(
                        f"Strategy '{meta.name}' is incompatible with: {conflicts}"
                    )
    
    def apply_circuit_transforms(
        self,
        circuit: QuantumCircuit,
        params: NDArray,
        iteration: int,
    ) -> tuple[QuantumCircuit, NDArray]:
        """Apply all circuit-layer strategies in order."""
        for strategy in self.circuit:
            circuit, params = strategy.transform_circuit(circuit, params, iteration)
        return circuit, params
    
    def prepare_sampling(
        self,
        params: NDArray,
        prev_params: NDArray | None,
        cache: dict | None,
    ) -> dict:
        """Merge sampling preparation from all sampling strategies."""
        context = {'n_fresh_samples': None, 'reuse_samples': {}, 'weights': None}
        for strategy in self.sampling:
            ctx = strategy.prepare_sampling(params, prev_params, cache)
            # Merge contexts (last strategy wins on conflicts)
            context.update(ctx)
        return context
    
    def compress(
        self,
        A: NDArray,
        energies: NDArray,
        coefficients: NDArray,
        **kwargs,
    ) -> CompressionResult:
        """Apply compression strategies in chain.
        
        If multiple compression strategies, they chain:
        strategy1 -> strategy2 -> ... -> final result
        """
        if not self.compression:
            from .strategies import LeverageCompression
            return LeverageCompression().compress(A, energies, coefficients, **kwargs)
        
        # For single strategy, just call it
        if len(self.compression) == 1:
            return self.compression[0].compress(A, energies, coefficients, **kwargs)
        
        # For multiple, chain them (each can modify context)
        context = kwargs.get('context', {})
        result = None
        for strategy in self.compression:
            result = strategy.compress(
                A, energies, coefficients, 
                context=context, **kwargs
            )
            # Pass result metadata to next strategy
            context['prev_result'] = result
        return result
    
    def should_evaluate(
        self,
        params: NDArray,
        iteration: int,
        history: list,
    ) -> bool:
        """Check if any optimization strategy wants to skip evaluation."""
        for strategy in self.optimization:
            if not strategy.should_evaluate(params, iteration, history):
                return False
        return True
    
    def reset(self):
        """Reset all strategies."""
        for strategy in (
            self.circuit + self.sampling + 
            self.compression + self.optimization
        ):
            strategy.reset()
```

### Updated HGLESampler

```python
class HGLESampler:
    """Updated HGLESampler with pipeline support."""
    
    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        cost_operator: SparsePauliOp,
        config: HGLEConfig | None = None,
        # New: support both single strategy and pipeline
        strategy: CompressionStrategy | None = None,
        pipeline: StrategyPipeline | None = None,
    ):
        self._sampler = sampler
        self._ansatz = ansatz
        self._cost_operator = cost_operator
        self._config = config or HGLEConfig()
        
        # Backward compatible: single strategy becomes a pipeline
        if pipeline is not None:
            self._pipeline = pipeline
        elif strategy is not None:
            self._pipeline = StrategyPipeline(compression=[strategy])
        else:
            from .strategies import LeverageCompression
            self._pipeline = StrategyPipeline(compression=[LeverageCompression()])
        
        # ... rest of initialization ...
        self._prev_params = None
        self._sample_cache = {}
    
    def evaluate(self, params: NDArray) -> HGLEEvaluation:
        """Evaluate with full pipeline."""
        self._eval_count += 1
        iteration = self._eval_count
        
        # 1. Circuit layer transforms
        circuit, params = self._pipeline.apply_circuit_transforms(
            self._circuit, params, iteration
        )
        
        # 2. Check if optimization layer wants to skip
        if not self._pipeline.should_evaluate(params, iteration, self._history):
            # Return predicted value from surrogate
            pred_energy, _ = self._pipeline.optimization[0].predict(params)
            return HGLEEvaluation(
                energy=pred_energy,
                compression=None,
                diagnostics=None,
                counts={},
                is_surrogate=True,
            )
        
        # 3. Sampling layer preparation
        sample_context = self._pipeline.prepare_sampling(
            params, self._prev_params, self._sample_cache
        )
        
        # 4. Execute circuit and collect samples
        n_samples = sample_context.get('n_fresh_samples') or self._config.n_samples
        job = self._sampler.run([(circuit, params)], shots=n_samples)
        result = job.result()[0]
        counts = _extract_counts(result)
        
        # 5. Process samples (sampling layer)
        for strategy in self._pipeline.sampling:
            counts, weights = strategy.process_samples(counts, sample_context)
        
        # 6. Build feature matrix
        A, energies = self._build_features(counts)
        
        # 7. Compression layer
        compression = self._pipeline.compress(
            A, energies, self._coefficients,
            rank=self._config.rank,
            rank_fraction=self._config.rank_fraction,
        )
        
        # 8. Update optimization layer models
        for strategy in self._pipeline.optimization:
            strategy.update(params, compression.energy, {'compression': compression})
        
        # Update state
        self._prev_params = params.copy()
        self._sample_cache = sample_context.get('updated_cache', self._sample_cache)
        
        # ... diagnostics and return ...
```

### Example Strategy Implementations

#### Layer Collapse Strategy

```python
@dataclass
class LayerCollapseStrategy:
    """Strategy I: Fix early QAOA layers to universal values.
    
    Based on concentration results showing early layers converge
    to problem-independent values for large graphs.
    """
    
    fix_fraction: float = 0.5  # Fraction of layers to fix
    gamma_universal: float = 0.25 * np.pi
    beta_universal: float = 0.25 * np.pi
    warmup_iterations: int = 5  # Full optimization before fixing
    
    _fixed_layers: int = 0
    _iteration: int = 0
    
    @property
    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="layer_collapse",
            layer=StrategyLayer.CIRCUIT,
            description="Fix early QAOA layers to universal values",
            compatible_with=["warmstart", "cached", "surrogate"],
        )
    
    def reset(self):
        self._fixed_layers = 0
        self._iteration = 0
    
    def transform_circuit(
        self,
        circuit: QuantumCircuit,
        params: NDArray,
        iteration: int,
    ) -> tuple[QuantumCircuit, NDArray]:
        self._iteration = iteration
        
        if iteration < self.warmup_iterations:
            return circuit, params
        
        p = len(params) // 2  # QAOA depth
        n_fix = int(p * self.fix_fraction)
        
        if n_fix == 0:
            return circuit, params
        
        # Fix first n_fix layers to universal values
        new_params = params.copy()
        new_params[:n_fix] = self.gamma_universal  # gammas
        new_params[p:p+n_fix] = self.beta_universal  # betas
        
        self._fixed_layers = n_fix
        return circuit, new_params
```

#### Warmstart Strategy

```python
@dataclass
class WarmstartStrategy:
    """Strategy A: Reuse samples via importance sampling."""
    
    reuse_fraction: float = 0.5
    min_effective_samples: int = 50
    max_weight_ratio: float = 10.0
    
    _sample_cache: dict = None
    _param_history: list = None
    
    @property
    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="warmstart",
            layer=StrategyLayer.SAMPLING,
            description="Reuse samples via importance sampling",
            compatible_with=["layer_collapse", "cached", "adaptive_rank"],
        )
    
    def reset(self):
        self._sample_cache = {}
        self._param_history = []
    
    def prepare_sampling(
        self,
        params: NDArray,
        prev_params: NDArray | None,
        cache: dict | None,
    ) -> dict:
        if prev_params is None or not self._sample_cache:
            return {'n_fresh_samples': None}
        
        # Compute importance weights for cached samples
        weights = self._compute_importance_weights(prev_params, params)
        n_eff = self._effective_sample_size(weights)
        
        if n_eff < self.min_effective_samples:
            return {'n_fresh_samples': None, 'reuse_samples': {}}
        
        n_reuse = int(len(self._sample_cache) * self.reuse_fraction)
        n_fresh = max(0, len(self._sample_cache) - n_reuse)
        
        return {
            'n_fresh_samples': n_fresh,
            'reuse_samples': dict(list(self._sample_cache.items())[:n_reuse]),
            'weights': weights[:n_reuse],
        }
    
    def process_samples(
        self,
        counts: dict[str, int],
        context: dict,
    ) -> tuple[dict[str, int], NDArray]:
        # Merge fresh and reused samples
        reuse = context.get('reuse_samples', {})
        weights = context.get('weights')
        
        merged = dict(counts)
        for bs, count in reuse.items():
            merged[bs] = merged.get(bs, 0) + count
        
        # Update cache
        self._sample_cache.update(counts)
        
        return merged, weights
```

#### Surrogate Strategy

```python
@dataclass
class SurrogateStrategy:
    """Strategy D: GP-based probe screening."""
    
    n_initial: int = 10  # Evaluations before screening
    acquisition_threshold: float = 0.1  # Skip if EI < threshold
    
    _gp_model: Any = None
    _X_train: list = None
    _y_train: list = None
    
    @property
    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name="surrogate",
            layer=StrategyLayer.OPTIMIZATION,
            description="GP-based probe screening",
            compatible_with=["warmstart", "layer_collapse", "cached"],
            incompatible_with=["bfgs_probe"],  # Both modify optimization
        )
    
    def reset(self):
        self._gp_model = None
        self._X_train = []
        self._y_train = []
    
    def should_evaluate(
        self,
        params: NDArray,
        iteration: int,
        history: list,
    ) -> bool:
        if iteration <= self.n_initial:
            return True  # Always evaluate during warmup
        
        if self._gp_model is None:
            return True
        
        # Compute expected improvement
        ei = self._expected_improvement(params)
        return ei > self.acquisition_threshold
    
    def update(self, params: NDArray, energy: float, metadata: dict):
        self._X_train.append(params.copy())
        self._y_train.append(energy)
        self._fit_gp()
    
    def predict(self, params: NDArray) -> tuple[float, float]:
        if self._gp_model is None:
            return 0.0, float('inf')
        mean, std = self._gp_model.predict([params], return_std=True)
        return float(mean[0]), float(std[0])
```

### Compatibility Matrix

```
                    │ LayerCollapse │ Warmstart │ Cached │ AdaptiveRank │ Surrogate │
────────────────────┼───────────────┼───────────┼────────┼──────────────┼───────────┤
LayerCollapse (I)   │       -       │     ✅    │   ✅   │      ✅      │     ✅    │
Warmstart (A)       │      ✅       │     -     │   ✅   │      ✅      │     ✅    │
Cached (F)          │      ✅       │    ✅     │   -    │      ⚠️*     │     ✅    │
AdaptiveRank        │      ✅       │    ✅     │  ⚠️*   │       -      │     ✅    │
Surrogate (D)       │      ✅       │    ✅     │   ✅   │      ✅      │     -     │

* Cached + AdaptiveRank: Both modify compression, order matters
```

### Migration Path

1. **Phase 1**: Add `StrategyPipeline` class, update `HGLESampler` to accept it
2. **Phase 2**: Implement `CircuitStrategy` and `SamplingStrategy` protocols
3. **Phase 3**: Add Layer Collapse and Warmstart strategies
4. **Phase 4**: Add `OptimizationStrategy` protocol and Surrogate strategy
5. **Phase 5**: Deprecate single-strategy parameter in favor of pipeline

### Usage Examples

```python
# Basic (backward compatible)
hgle = HGLESampler(sampler, ansatz, cost_op)

# Single strategy (backward compatible)
hgle = HGLESampler(sampler, ansatz, cost_op, strategy=CachedCompression())

# Multi-strategy pipeline
pipeline = StrategyPipeline(
    circuit=[LayerCollapseStrategy(fix_fraction=0.3)],
    sampling=[WarmstartStrategy(reuse_fraction=0.5)],
    compression=[CachedCompression(cache_threshold=0.1)],
)
hgle = HGLESampler(sampler, ansatz, cost_op, pipeline=pipeline)

# Full pipeline with surrogate
pipeline = StrategyPipeline(
    circuit=[LayerCollapseStrategy()],
    sampling=[WarmstartStrategy()],
    compression=[AdaptiveRankCompression(), CachedCompression()],
    optimization=[SurrogateStrategy()],
)
hgle = HGLESampler(sampler, ansatz, cost_op, pipeline=pipeline)

# Convenience: common combinations
pipeline = StrategyPipeline.fast()  # LayerCollapse + Cached
pipeline = StrategyPipeline.accurate()  # AdaptiveRank + Warmstart
pipeline = StrategyPipeline.balanced()  # All strategies, conservative settings
```

## File Structure

```
qiskit_addon_hgle/
├── strategies/
│   ├── __init__.py
│   ├── base.py              # StrategyLayer, StrategyMetadata, protocols
│   ├── pipeline.py          # StrategyPipeline
│   ├── compression/
│   │   ├── __init__.py
│   │   ├── leverage.py      # LeverageCompression (existing)
│   │   ├── adaptive_rank.py # AdaptiveRankCompression (existing)
│   │   └── cached.py        # CachedCompression (existing)
│   ├── circuit/
│   │   ├── __init__.py
│   │   ├── layer_collapse.py
│   │   └── symmetry.py
│   ├── sampling/
│   │   ├── __init__.py
│   │   ├── warmstart.py
│   │   └── adaptive_shots.py
│   └── optimization/
│       ├── __init__.py
│       ├── surrogate.py
│       └── bfgs_probe.py
```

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
- `prepare_sampling()`: Compute importance weights, decide reuse ratio
- `process_samples()`: Merge fresh and cached samples with weights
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
- `prepare_sampling()`: Compute probe importance, allocate shots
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
- `should_evaluate()`: GP-based screening decision
- `update()`: Add observation to GP training set
- `predict()`: Return surrogate prediction when skipping

**Dependencies**: scikit-learn (GaussianProcessRegressor) or custom GP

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
- `transform_circuit()`: Identity (symmetry doesn't change circuit)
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
    fix_early_layers: bool = True        # Enable layer fixing
    n_layers_to_fix: int = 1             # Layers to fix
    use_universal_params: bool = True    # Use known optimal values
    sensitivity_threshold: float = 0.1   # Fix if sensitivity below
    use_interp_ansatz: bool = False      # Linear interpolation init
```

**Integration Points**:
- `transform_circuit()`: Fix parameter values for early layers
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

1. **Clear separation** - Strategies operate at distinct pipeline stages
2. **Composition** - Multiple strategies can be combined via `StrategyPipeline`
3. **Compatibility checking** - Validates strategy combinations at construction
4. **Backward compatibility** - Existing single-strategy API continues to work
5. **Extensibility** - New strategies can be added to any layer
6. **Preset combinations** - Factory methods for common use cases
7. **Detailed implementation plans** - Each strategy has clear algorithm and integration points
