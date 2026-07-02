# HGLE (Layer 4)

**File:** `qiskit_addon_hgle/hgle.py`

The highest-level entry point implementing a MinimumEigensolver-like interface.

## Class: HGLE

### Purpose
Provides a complete optimization solution with built-in optimizers, matching the qiskit-algorithms style interface.

### Constructor
```python
HGLE(
    sampler: BaseSamplerV2,
    ansatz: QuantumCircuit,
    optimizer: str | Callable = "adaptive",
    *,
    hgle_config: HGLEConfig | None = None,
    adaptive_config: AdaptiveConfig | None = None,
    trust_region_config: TrustRegionConfig | None = None,
    initial_point: NDArray | None = None,
    callback: Callable | None = None,
)
```

### Main Method: `compute_minimum_eigenvalue()`

```python
def compute_minimum_eigenvalue(
    self,
    operator: SparsePauliOp,
    aux_operators: Sequence[SparsePauliOp] | None = None,
) -> HGLEResult
```

#### Call Graph

```
compute_minimum_eigenvalue(operator)
    │
    ├─► Create objective function
    │   ├─► AdaptiveHGLE(sampler, ansatz, operator)  [if optimizer="adaptive"]
    │   │   └─► See layer3_adaptive.md
    │   │
    │   └─► HGLESampler(sampler, ansatz, operator)   [otherwise]
    │       └─► See layer2_sampler.md
    │
    ├─► Run optimization
    │   ├─► HGLETrustRegion.minimize(x0)  [if optimizer="trust-region"]
    │   │   └─► See trust_region.md
    │   │
    │   ├─► self._optimizer(objective, x0)  [if callable]
    │   │
    │   └─► scipy.optimize.minimize(objective, x0, method="COBYLA")  [default]
    │
    └─► Return HGLEResult
        ├── eigenvalue: float
        ├── optimal_point: NDArray
        ├── optimal_circuit: QuantumCircuit
        ├── diagnostics: HESDiagnostics
        ├── kappa_history: list[float]
        └── selected_regime: str
```

### Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [AdaptiveHGLE](./layer3_adaptive.md) | `from .adaptive import AdaptiveHGLE` | Self-tuning objective |
| [HGLESampler](./layer2_sampler.md) | `from .sampler import HGLESampler` | Basic objective |
| [HGLETrustRegion](./trust_region.md) | `from .trust_region import HGLETrustRegion` | Co-designed optimizer |
| [HESDiagnostics](./diagnostics.md) | `from .diagnostics import HESDiagnostics` | Diagnostic data |

### Usage Example

```python
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit_addon_hgle import HGLE

ansatz = QAOAAnsatz(cost_op, reps=2)
hgle = HGLE(StatevectorSampler(), ansatz, optimizer="adaptive")
result = hgle.compute_minimum_eigenvalue(cost_op)

print(f"Energy: {result.eigenvalue:.4f}")
print(f"Regime: {result.selected_regime}")
```

## Data Class: HGLEResult

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `eigenvalue` | `float` | Minimum energy found |
| `optimal_point` | `NDArray` | Optimal parameter values |
| `optimal_parameters` | `dict` | Parameter name → value mapping |
| `optimal_circuit` | `QuantumCircuit` | Circuit with optimal params bound |
| `optimizer_evals` | `int` | Number of objective evaluations |
| `optimizer_time` | `float` | Wall-clock time (seconds) |
| `diagnostics` | `HESDiagnostics` | HES scores at termination |
| `kappa_history` | `list[float]` | κ_r at each iteration |
| `selected_regime` | `str` | "standard", "tuned", "aggressive", or "alternative" |

## Navigation

- **Calls:** [AdaptiveHGLE](./layer3_adaptive.md), [HGLESampler](./layer2_sampler.md), [HGLETrustRegion](./trust_region.md)
- **Called by:** User code
- **Parent:** [Architecture Overview](./README.md)
