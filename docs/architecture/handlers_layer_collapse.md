# LayerCollapseConfig / _LayerCollapseHandler

**File:** `qiskit_addon_hgle/strategies/_layer_collapse.py`

Fix early QAOA layers to universal parameter values.

## Overview

The layer collapse handler fixes the first n QAOA layers to known-optimal universal parameter values, reducing the effective optimization dimension from 2p to 2(p - n_fixed). This exploits the concentration of QAOA parameters in the first layers.

## Configuration: LayerCollapseConfig

**File:** `qiskit_addon_hgle/strategies/configs.py`

```python
@dataclass
class LayerCollapseConfig:
    n_layers_to_fix: int = 1
    use_universal_params: bool = True
    gamma_universal: float = 0.6155
    beta_universal: float = 0.3927
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_layers_to_fix` | `int` | `1` | Number of early layers to fix |
| `use_universal_params` | `bool` | `True` | Use MaxCut universal values |
| `gamma_universal` | `float` | `0.6155` | Universal γ for p=1 MaxCut on 3-regular |
| `beta_universal` | `float` | `0.3927` | Universal β for p=1 MaxCut on 3-regular |

## Universal Parameters

The default values (γ=0.6155, β=0.3927) are optimal for:
- p=1 QAOA
- MaxCut problem
- 3-regular graphs

For other graph types or problems, set `use_universal_params=False` and provide custom values.

## Algorithm

### Parameter Transformation

For QAOA with p layers, parameters are structured as:

```
params = [γ₁, γ₂, ..., γₚ, β₁, β₂, ..., βₚ]
```

With layer collapse (n_layers_to_fix = k):

```
transformed = [γ_univ, ..., γ_univ, γ_{k+1}, ..., γₚ,
               β_univ, ..., β_univ, β_{k+1}, ..., βₚ]
                ├─────────────────┤
                     k values
```

### Dimension Reduction

| Original | After Collapse (k=1) | After Collapse (k=2) |
|----------|----------------------|----------------------|
| p=2: 4 params | 2 params | 0 params (fully fixed) |
| p=3: 6 params | 4 params | 2 params |
| p=4: 8 params | 6 params | 4 params |

## Call Graph

```
_LayerCollapseHandler
    │
    └─► on_prepare(ctx)
        └─► _apply_layer_collapse(params, iteration)
            │
            ├─► n_params = len(params)
            ├─► p = n_params // 2
            │
            ├─► [if n_layers_to_fix >= p] Return params
            │
            ├─► result = params.copy()
            │
            └─► [if use_universal_params]
                ├─► Fix gamma: result[:k] = gamma_universal
                └─► Fix beta: result[p:p+k] = beta_universal
```

## Usage Example

```python
from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.strategies import LayerCollapseConfig

# Fix first layer to universal MaxCut values
config = HGLEConfig(
    layer_collapse=LayerCollapseConfig(
        n_layers_to_fix=1,
        use_universal_params=True,
    )
)

# Fix first 2 layers with custom values
config = HGLEConfig(
    layer_collapse=LayerCollapseConfig(
        n_layers_to_fix=2,
        use_universal_params=True,
        gamma_universal=0.5,
        beta_universal=0.4,
    )
)

hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
```

## Theoretical Basis

From QAOA literature:
1. Early layer parameters concentrate around universal values
2. Later layers require problem-specific tuning
3. Fixing early layers reduces optimization dimension without significant quality loss

**Trade-off:**
- Fewer parameters → faster convergence
- Fixed values → potentially suboptimal for specific instances

## When to Use

**Recommended when:**
- QAOA depth p ≥ 2
- MaxCut on regular graphs (for default values)
- Need to reduce optimization complexity

**Not recommended when:**
- p = 1 (already minimal dimension)
- Non-MaxCut problems (unless custom values known)
- Instance-specific tuning is critical

## Custom Universal Values

For non-MaxCut problems or different graph families:

```python
# MIS on specific graph type
config = HGLEConfig(
    layer_collapse=LayerCollapseConfig(
        n_layers_to_fix=1,
        use_universal_params=True,
        gamma_universal=0.45,  # Problem-specific
        beta_universal=0.35,   # Problem-specific
    )
)
```

## Navigation

- **Used by:** [HGLESampler](./layer2_sampler.md) (via handler pipeline)
- **Config:** [configs.py](./strategies_configs.md)
- **Parent:** [Architecture Overview](./README.md)
