# AdaptiveHGLE (Layer 3)

**File:** `qiskit_addon_hgle/adaptive.py`

Self-tuning HGLE wrapper that auto-configures based on HES diagnostics.

## Class: AdaptiveHGLE

### Purpose
Automatically selects the optimal HGLE configuration based on a pilot phase that computes HES diagnostics. Eliminates manual tuning for most use cases.

### Constructor

```python
AdaptiveHGLE(
    sampler: BaseSamplerV2,
    ansatz: QuantumCircuit,
    cost_operator: SparsePauliOp,
    config: AdaptiveConfig | None = None,
)
```

### Configuration

```python
@dataclass
class AdaptiveConfig:
    pilot_samples: int = 512       # Shots for pilot phase
    pilot_params: int = 3          # Random parameter sets to try
    tau: float = 1.0               # Boltzmann temperature
    use_multi_fidelity: bool = False  # Enable MF-HGLE in aggressive regime
```

### Call Flow

```
AdaptiveHGLE.__call__(params)
    │
    ├─► [First call: Pilot Phase]
    │   │
    │   ├─► _run_pilot()
    │   │   │
    │   │   ├─► For each pilot parameter set:
    │   │   │   ├─► sampler.run(circuit, params)
    │   │   │   ├─► build_ising_features()
    │   │   │   └─► compute_hes()
    │   │   │
    │   │   └─► Average HES components across pilots
    │   │
    │   ├─► _select_regime(pilot_diagnostics)
    │   │   │
    │   │   └─► Returns: "standard" | "tuned" | "aggressive" | "alternative"
    │   │
    │   └─► _create_hgle_sampler(regime)
    │       │
    │       ├─► [standard]   HGLEConfig(rank_fraction=0.5)
    │       ├─► [tuned]      HGLEConfig(rank_fraction=0.3) + component fixes
    │       ├─► [aggressive] HGLEConfig(rank_fraction=0.2) + MF if enabled
    │       └─► [alternative] HGLEConfig(rank_fraction=0.1)
    │
    └─► [Subsequent calls: Delegate to HGLESampler]
        │
        └─► self._hgle_sampler(params)
```

### Regime Selection Logic

```
def _select_regime(diag: HESDiagnostics) -> str:
    if diag.hes >= 0.5:
        return "standard"
    elif diag.hes >= 0.35:
        return "tuned"
    elif diag.hes >= 0.25:
        return "aggressive"
    else:
        return "alternative"
```

### Regime-Specific Tuning

| Regime | HES Range | Rank Fraction | Special Handling |
|--------|-----------|---------------|------------------|
| `standard` | ≥ 0.5 | 0.5 | None |
| `tuned` | [0.35, 0.5) | 0.3 | Fix bottleneck component |
| `aggressive` | [0.25, 0.35) | 0.2 | Multi-fidelity if enabled |
| `alternative` | < 0.25 | 0.1 | Minimal compression |

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `pilot_diagnostics` | `HESDiagnostics` | HES from pilot phase |
| `selected_regime` | `str` | Chosen regime |
| `hgle_sampler` | `HGLESampler` | Underlying sampler (after pilot) |

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [HGLESampler](./layer2_sampler.md) | `HGLESampler` | Core evaluation |
| [diagnostics.py](./diagnostics.md) | `compute_hes` | Pilot diagnostics |
| [features.py](./features.md) | `build_ising_features` | Pilot features |

## Usage Example

```python
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from scipy.optimize import minimize
from qiskit_addon_hgle import AdaptiveHGLE, AdaptiveConfig

ansatz = QAOAAnsatz(cost_op, reps=2)
config = AdaptiveConfig(pilot_samples=1024, use_multi_fidelity=True)
adaptive = AdaptiveHGLE(StatevectorSampler(), ansatz, cost_op, config=config)

# First call triggers pilot phase
result = minimize(adaptive, x0, method="COBYLA")

# Check what was selected
print(f"Regime: {adaptive.selected_regime}")
print(f"Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
print(f"Bottleneck: {adaptive.pilot_diagnostics.bottleneck}")
```

## Pilot Phase Details

The pilot phase:
1. Generates `pilot_params` random parameter sets
2. Runs circuit with `pilot_samples` shots each
3. Builds feature matrix and computes HES for each
4. Averages HES components across all pilots
5. Selects regime based on average HES
6. Creates configured HGLESampler for main optimization

**Cost:** `pilot_params × pilot_samples` extra shots (default: 3 × 512 = 1536)

## Navigation

- **Called by:** [HGLE](./layer4_hgle.md), User code
- **Calls:** [HGLESampler](./layer2_sampler.md), [diagnostics.py](./diagnostics.md)
- **Parent:** [Architecture Overview](./README.md)
