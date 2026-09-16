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
    threshold_standard: float = 0.5     # HES threshold for standard mode
    threshold_tuned: float = 0.35       # HES threshold for tuned mode
    threshold_aggressive: float = 0.25  # HES threshold for aggressive mode
    n_pilot_samples: int = 512          # Shots for pilot sampling
    eds_critical: float = 0.25
    scs_critical: float = 0.2
    wcs_critical: float = 0.2
    sss_critical: float = 0.1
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
    │   ├─► regime = "standard" | "tuned" | "aggressive" | "alternative"
    │   │   (based on thresholds in AdaptiveConfig vs. pilot HES)
    │   │
    │   └─► [standard]    _standard_config()    -> rank_fraction=0.5
    │       [tuned]       _tuned_config()       -> rank_fraction tuned per HES component
    │       [aggressive]  _aggressive_config()  -> rank_fraction=0.8, n_samples=4096, tau=0.3
    │       [alternative] _aggressive_config()  -> same as aggressive, plus a low-HES warning
    │
    └─► [Subsequent calls: Delegate to HGLESampler]
        │
        └─► self._hgle_sampler(params)
```

### Regime Selection Logic

```
if hes >= threshold_standard:      regime = "standard"
elif hes >= threshold_tuned:       regime = "tuned"
elif hes >= threshold_aggressive:  regime = "aggressive"
else:                              regime = "alternative"  # warns, reuses aggressive config
```

### Regime-Specific Tuning

| Regime | HES Range (default thresholds) | Config | Special Handling |
|--------|-----------|--------|------------------|
| `standard` | ≥ 0.5 | `rank_fraction=0.5, n_samples=1024, tau=1.0` | None |
| `tuned` | [0.35, 0.5) | `rank_fraction` adjusted per SCS/WCS | Fix bottleneck component |
| `aggressive` | [0.25, 0.35) | `rank_fraction=0.8, n_samples=4096, tau=0.3` | None |
| `alternative` | < 0.25 | Same as `aggressive` | Emits a low-HES warning |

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
config = AdaptiveConfig(n_pilot_samples=1024)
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
