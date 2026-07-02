# HGLESampler (Layer 2)

**File:** `qiskit_addon_hgle/sampler.py`

Stateful HGLE compression wrapper for Qiskit Sampler primitives. This is the core computational layer.

## Class: HGLESampler

### Purpose
Wraps a BaseSamplerV2 and provides compressed energy estimates using HGLE. Can be used as a callable objective function with any optimizer.

### Constructor

```python
HGLESampler(
    sampler: BaseSamplerV2,
    ansatz: QuantumCircuit,
    cost_operator: SparsePauliOp,
    config: HGLEConfig | None = None,
    strategy: CompressionStrategy | None = None,
)
```

#### Constructor Call Graph

```
HGLESampler.__init__()
    │
    ├─► get_hamiltonian_locality(cost_operator)
    │   └─► See features_higher_order.md
    │
    ├─► [if locality <= 2]
    │   └─► extract_ising_structure(cost_operator)
    │       └─► See features.md
    │
    ├─► [if locality > 2]
    │   └─► extract_higher_order_structure(cost_operator)
    │       └─► See features_higher_order.md
    │
    ├─► ansatz.measure_all()  [if no classical registers]
    │
    └─► _build_pipeline()  [if strategies enabled in config]
        └─► _StrategyPipeline(config, strategy)
```

### Main Method: `__call__(params)`

```python
def __call__(self, params: NDArray) -> float
```

Returns the compressed energy estimate. This is the callable interface for optimizers.

#### Call Graph

```
__call__(params)
    └─► evaluate(params)
        └─► _evaluate_simple(params)  [if no pipeline]
            │
            ├─► sampler.run([(circuit, params)], shots=n_samples)
            │   └─► Qiskit Sampler Primitive
            │
            ├─► _extract_counts(result)
            │   └─► Handles different backend result formats
            │
            ├─► build_ising_features(counts, edges, coefficients)
            │   └─► See features.md
            │   OR
            │   build_higher_order_features(counts, interactions, coefficients)
            │   └─► See features_higher_order.md
            │
            ├─► strategy.compress(A, energies, coefficients, rank=rank)
            │   └─► See strategies_leverage.md (default)
            │
            ├─► compute_hes(A, energies, counts, coefficients)  [if track_diagnostics]
            │   └─► See diagnostics.md
            │
            └─► Return HGLEEvaluation
                ├── energy: float
                ├── compression: CompressionResult
                ├── diagnostics: HESDiagnostics
                └── counts: dict
```

### Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [compression.py](./compression.md) | `CompressionResult` | Compression results |
| [diagnostics.py](./diagnostics.md) | `compute_hes`, `HESDiagnostics` | HES computation |
| [features.py](./features.md) | `build_ising_features`, `extract_ising_structure` | Feature matrix |
| [features_higher_order.py](./features_higher_order.md) | `build_higher_order_features` | Higher-order features |
| [strategies/leverage.py](./strategies_leverage.md) | `LeverageCompression` | Default strategy |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `eval_count` | `int` | Number of evaluations performed |
| `history` | `list[HGLEEvaluation]` | All evaluation results |
| `kappa_history` | `list[float]` | κ_r from each evaluation |
| `hes_history` | `list[float]` | HES scores (if diagnostics enabled) |
| `energy_history` | `list[float]` | Energy from each evaluation |
| `locality` | `int` | Max Hamiltonian locality (2 for Ising) |
| `is_higher_order` | `bool` | Whether >2-body terms exist |

### Usage Example

```python
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from scipy.optimize import minimize
from qiskit_addon_hgle import HGLESampler, HGLEConfig

ansatz = QAOAAnsatz(cost_op, reps=2)
hgle = HGLESampler(
    StatevectorSampler(),
    ansatz,
    cost_op,
    config=HGLEConfig(rank=8, n_samples=1024),
)

# Use as objective function
result = minimize(hgle, x0, method="COBYLA")

# Access history
print(f"Final energy: {hgle.energy_history[-1]:.4f}")
print(f"Mean κ_r: {np.mean(hgle.kappa_history):.4f}")
```

## Data Class: HGLEConfig

### Attributes

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `rank` | `int \| None` | `None` | Target SVD rank |
| `rank_fraction` | `float` | `0.5` | Fraction of features if rank is None |
| `n_samples` | `int` | `1024` | Shots per evaluation |
| `tau` | `float` | `1.0` | Boltzmann temperature |
| `track_diagnostics` | `bool` | `True` | Whether to compute HES |
| `warmstart` | `WarmstartConfig` | `None` | Sample reuse config |
| `layer_collapse` | `LayerCollapseConfig` | `None` | Fixed layers config |
| `surrogate` | `SurrogateConfig` | `None` | GP screening config |
| `adaptive_shots` | `AdaptiveShotsConfig` | `None` | Shot allocation config |

## Data Class: HGLEEvaluation

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `energy` | `float` | Compressed energy estimate |
| `compression` | `CompressionResult` | Full compression details |
| `diagnostics` | `HESDiagnostics \| None` | HES scores |
| `counts` | `dict[str, int]` | Raw measurement counts |
| `is_surrogate_prediction` | `bool` | Whether surrogate was used |

## Navigation

- **Called by:** [HGLE](./layer4_hgle.md), [AdaptiveHGLE](./layer3_adaptive.md), User code
- **Calls:** [features.py](./features.md), [compression.py](./compression.md), [diagnostics.py](./diagnostics.md), [Strategies](./strategies_leverage.md)
- **Parent:** [Architecture Overview](./README.md)
