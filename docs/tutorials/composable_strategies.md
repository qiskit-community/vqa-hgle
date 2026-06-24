# Composable Strategies Tutorial

HGLE supports composable strategies that can be combined to optimize different aspects of the evaluation pipeline. This tutorial shows how to use and combine them.

## Available Strategies

| Strategy | Purpose | Key Benefit |
|----------|---------|-------------|
| **Warmstart** | Reuse samples via importance sampling | ~38% variance reduction |
| **Layer Collapse** | Fix early QAOA layers | Reduced parameter space |
| **Surrogate** | GP-based evaluation screening | ~65% fewer quantum calls |
| **Adaptive Shots** | Importance-weighted samples | More stable estimates |
| **Multi-Fidelity** | Adaptive SVD/Parity/Direct combination | Balances bias-variance tradeoff |

## Setup: Choosing Your Sampler

Before diving into strategies, choose the appropriate sampler for your system size:

```python
# For small systems (<= 6 qubits): StatevectorSampler
from qiskit.primitives import StatevectorSampler
sampler = StatevectorSampler()

# For larger systems (> 6 qubits): AerSampler (recommended)
from qiskit import transpile
from qiskit_aer.primitives import SamplerV2 as AerSampler

# Transpile your ansatz for Aer
ansatz_transpiled = transpile(
    ansatz,
    basis_gates=["cx", "u3", "rz", "rx", "ry"]
)
sampler = AerSampler()
# Use ansatz_transpiled instead of ansatz below
```

## Warmstart Strategy

Warmstart reuses samples from previous evaluations when parameters change slightly, using importance sampling to correct for the distribution shift.

```python
from qiskit_addon_hgle import HGLESampler, HGLEConfig, WarmstartConfig

config = HGLEConfig(
    n_samples=1024,
    warmstart=WarmstartConfig(
        reuse_fraction=0.5,      # Fraction of samples to reuse
        min_effective_samples=50, # Minimum effective sample size threshold
    ),
)

# With StatevectorSampler (small systems)
from qiskit.primitives import StatevectorSampler
hgle = HGLESampler(StatevectorSampler(), ansatz, cost_op, config=config)

# Or with AerSampler (larger systems, recommended)
from qiskit_aer.primitives import SamplerV2 as AerSampler
hgle = HGLESampler(AerSampler(), ansatz_transpiled, cost_op, config=config)

# First evaluation - no warmstart (no previous samples)
result1 = hgle.evaluate(params1)

# Second evaluation - warmstart kicks in if params are similar
result2 = hgle.evaluate(params2)  # Reuses samples from result1
```

**When to use:** During optimization when consecutive parameter evaluations are close together.

## Layer Collapse Strategy

Layer Collapse fixes early QAOA layers to pre-computed "universal" values, reducing the parameter dimension.

```python
from qiskit_addon_hgle import LayerCollapseConfig

config = HGLEConfig(
    n_samples=1024,
    layer_collapse=LayerCollapseConfig(
        n_collapse=1,              # Number of layers to collapse
        use_universal_params=True, # Use preset universal values
        # Or specify custom values:
        # gamma_fixed=[0.6155],
        # beta_fixed=[0.3927],
    ),
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

# With p=3 QAOA: 6 params -> 4 free params (first layer fixed)
result = hgle.evaluate(params)  # params should be length 4
```

**When to use:** For deep QAOA circuits where early layers have near-universal optimal values.

**Note:** The universal values (gamma=0.6155, beta=0.3927) were derived for 3-regular MaxCut graphs. For other problems, set `use_universal_params=False` and provide custom values.

## Surrogate Strategy

Surrogate uses a Gaussian Process model to predict energy and skip quantum evaluations when confident.

```python
from qiskit_addon_hgle import SurrogateConfig

config = HGLEConfig(
    n_samples=1024,
    surrogate=SurrogateConfig(
        threshold=0.1,        # Confidence threshold for skipping
        min_observations=5,   # Minimum observations before predictions
        kernel="rbf",         # GP kernel type
    ),
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

# First few evaluations train the GP
for params in initial_params:
    result = hgle.evaluate(params)

# Later evaluations may be skipped if GP is confident
result = hgle.evaluate(new_params)
print(f"Skipped: {result.skipped}")  # True if GP predicted
```

**When to use:** When quantum evaluations are expensive and the landscape is smooth.

**Requires:** `scikit-learn` (`pip install scikit-learn`)

## Adaptive Shots Strategy

Adaptive Shots weights samples by importance, giving higher weight to samples that better distinguish good from bad parameter regions.

```python
from qiskit_addon_hgle import AdaptiveShotsConfig

config = HGLEConfig(
    n_samples=1024,
    adaptive_shots=AdaptiveShotsConfig(
        weight_by="energy_deviation",  # Weight by |E - mean(E)|
        history_window=5,               # Use last 5 evaluations
    ),
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

**When to use:** When you want more stable energy estimates, especially combined with other strategies.

## Multi-Fidelity Strategy

Multi-Fidelity adaptively combines three compression approaches (SVD, Parity-Basis, Direct) with dynamically adjusted weights based on optimization phase.

```python
from qiskit_addon_hgle import AdaptiveMultiFidelityConfig
from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression

# Configure multi-fidelity
config = HGLEConfig(
    n_samples=1024,
    multi_fidelity=AdaptiveMultiFidelityConfig(
        initial_weights=(0.5, 0.3, 0.2),  # (α_SVD, α_PB, α_Direct)
        total_budget=100,                  # Expected iterations
        svd_rank=10,                       # Rank for SVD component
    ),
)

# Create strategy (tracks weight evolution)
strategy = AdaptiveMultiFidelityCompression(
    initial_weights=(0.5, 0.3, 0.2),
    svd_rank=10,
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=strategy)

# During optimization, weights adapt automatically
for i in range(100):
    strategy.set_context(iteration=i, total_budget=100)
    result = hgle.evaluate(params)
    print(f"Iter {i}: weights = {strategy.weights}")
```

**How it works:**

The strategy computes an affine combination: `E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_Direct`

Weight adaptation is based on:
- **EES (Exploration-Exploitation Score):** Shifts from exploration (high SVD) to exploitation (high Direct) as optimization progresses
- **VRS (Variance Reduction Score):** Favors strategies with lower variance
- **CQS (Compression Quality Score):** Measures how much signal is preserved

| Phase | α_SVD | α_Direct | Behavior |
|-------|-------|----------|----------|
| Early (exploration) | High (~0.5) | Low (~0.2) | Variance reduction prioritized |
| Late (exploitation) | Low (~0.2) | High (~0.4) | Unbiased estimates prioritized |

**When to use:** When you want automatic bias-variance balancing across optimization phases without manual tuning.

**Compatibility:** Works with Warmstart, Surrogate, and Adaptive Shots (see compatibility notes below).

## Combining Strategies

Strategies can be combined for maximum effect:

```python
config = HGLEConfig(
    n_samples=1024,
    warmstart=WarmstartConfig(reuse_fraction=0.5),
    layer_collapse=LayerCollapseConfig(n_collapse=1),
    surrogate=SurrogateConfig(threshold=0.1),
    adaptive_shots=AdaptiveShotsConfig(weight_by="energy_deviation"),
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

### Recommended Combinations

| Use Case | Recommended Strategies |
|----------|----------------------|
| Fast optimization | Surrogate + Warmstart |
| Deep circuits | Layer Collapse + Warmstart |
| Stable estimates | Adaptive Shots + Warmstart |
| Bias-variance balance | Multi-Fidelity + Surrogate |
| Maximum efficiency | Multi-Fidelity + Warmstart + Surrogate |

### Strategy Interaction Notes

1. **Warmstart + Surrogate:** When surrogate skips an evaluation, warmstart cache may become stale. The implementation handles this by clearing the cache on skip.

2. **Layer Collapse + Others:** Layer Collapse transforms parameters before other strategies see them, so it composes cleanly.

3. **Adaptive Shots + Warmstart:** These work well together - adaptive shots provides better weights for the importance sampling in warmstart.

4. **Multi-Fidelity + Others:** Multi-Fidelity is a compression strategy that works at a different level than the pipeline strategies (Warmstart, Surrogate, etc.). Compatibility analysis shows:
   - **MF + Warmstart:** Cohesive - works well together
   - **MF + Surrogate:** Cohesive - good synergy for efficient optimization
   - **MF + Adaptive Shots:** Cohesive - stable weight transitions
   - **MF + Layer Collapse:** Use with caution - fast convergence may prevent weight transition
   - **MF + All combined:** May interfere with weight adaptation; test on your specific problem

## Benchmarking Strategies

Run the included benchmarks to see strategy effectiveness:

```bash
# Basic comparison
python experiments/benchmark_basic_comparison.py

# Strategy mechanisms in detail
python experiments/benchmark_strategy_mechanisms.py

# Surrogate effectiveness
python experiments/benchmark_surrogate.py

# Adaptive shots
python experiments/benchmark_adaptive_shots.py
```

## Creating Custom Strategies

See [Creating Custom Strategies](../guides/custom_strategies.md) for a guide on implementing your own strategies using the registry pattern.
