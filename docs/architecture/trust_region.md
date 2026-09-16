# Trust-Region Optimizers (Support Modules)

Three trust-region optimizers, all sharing the same `TrustRegionConfig`-style
interface (`optimizer.minimize(x0)` -> a result with `optimal_params`/
`optimal_value`), differing in how they build the local model each
iteration.

| Optimizer | File | Model source | Best suited for |
|-----------|------|---------------|------------------|
| `HGLETrustRegion` | `qiskit_addon_hgle/trust_region.py` | 2n+1 finite-difference probes -> least-squares quadratic fit | General black-box objectives (any HGLE-wrapped sampler) |
| `DFOTrustRegion` | `qiskit_addon_hgle/dfo_trust_region.py` | Vendored derivative-free quadratic interpolation (BSD-3-Clause, see [THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md)) | Black-box objectives where evaluations are expensive and probe reuse across iterations matters |
| `QFITrustRegion` | `qiskit_addon_hgle/qfi_trust_region.py` | Per-axis exact sinusoid fit (`fit_axis_model`) plus the ansatz's Quantum Fisher Information metric | Ansatzes where each parameter enters through a single generator per axis (e.g. per-qubit `RY`/`RZ` layers) — **not** QAOA, whose shared cost/mixer angles violate the one-sinusoid-per-axis assumption |

## HGLETrustRegion

Uses probe-based quadratic model fitting, optimized for the smooth
landscape HGLE compression creates.

```python
HGLETrustRegion(
    objective: Callable[[NDArray], float],
    n_params: int,
    config: TrustRegionConfig | None = None,
)
```

### Algorithm

```
HGLETrustRegion.minimize(x0)
    │
    ├─► For each iteration:
    │   ├─► _generate_probes(radius)       # center + ±radius along each axis
    │   ├─► _fit_quadratic(probes, values)  # least-squares fit of g, H
    │   ├─► converge if ||g|| < gradient_tol
    │   ├─► _solve_subproblem(g, H, radius) # dogleg: Newton step, else
    │   │                                   # Cauchy point / scaled gradient
    │   ├─► rho = actual_reduction / predicted_reduction
    │   ├─► rho > eta_accept: accept step
    │   │     rho > eta_good: expand radius (x2, capped at max_radius)
    │   └─► else: shrink radius (halve, floored at min_radius)
    │
    └─► Return TrustRegionResult
```

### TrustRegionConfig

| Parameter | Default | Description |
|-----------|---------|--------------|
| `initial_radius` | `0.5` | Initial trust-region radius Δ₀ |
| `max_radius` | `2.0` | Maximum trust-region radius |
| `min_radius` | `1e-4` | Convergence threshold on radius |
| `eta_accept` | `0.1` | Minimum ρ to accept a step |
| `eta_good` | `0.75` | ρ threshold for expanding the radius |
| `max_iterations` | `50` | Maximum outer iterations |
| `gradient_tol` | `1e-4` | Convergence tolerance on gradient norm |

### Usage

```python
from qiskit_addon_hgle import HGLE, HGLETrustRegion, TrustRegionConfig

hgle = HGLE(sampler, ansatz, cost_op)
tr = HGLETrustRegion(hgle, n_params=ansatz.num_parameters,
                      config=TrustRegionConfig(initial_radius=0.5))
result = tr.minimize(x0=initial_params)
```

Or via `HGLE(..., optimizer="trust-region")`.

## DFOTrustRegion

Wraps the vendored `qiskit_addon_hgle.optimizers.dfo` quadratic-interpolation
trust-region algorithm behind the same interface. Reuses previously
evaluated probe points across iterations to build the quadratic model
(via Frobenius-norm minimization when the sample set is underdetermined),
which reduces evaluation count relative to `HGLETrustRegion`'s
fresh-probes-every-iteration approach, at the cost of O(n²) model-building
scaling — beyond `HIGH_DIM_THRESHOLD` (50 parameters), COBYLA or a
gradient-based method is recommended instead.

```python
from qiskit_addon_hgle import HGLE, DFOTrustRegion, DFOConfig

hgle = HGLE(sampler, ansatz, cost_op)
dfo = DFOTrustRegion(hgle, n_params=ansatz.num_parameters, config=DFOConfig())
result = dfo.minimize(x0=initial_params)
```

Or via `HGLE(..., optimizer="dfo-trust-region")`.

## QFITrustRegion

Unlike the other two, this optimizer is not a bare black-box method: it
needs the ansatz circuit itself (and a sampler/estimator that can run it)
to estimate the Quantum Fisher Information (QFI) matrix at each iterate.

For each parameter axis, `fit_axis_model` exploits the fact that a gate
generator produces an exactly sinusoidal dependence of the cost function
on that parameter, fitting `C(theta) = A + B*cos(theta) + D*sin(theta)`
from 3 evaluations (the center plus a `+shift`/`-shift` pair, default
`shift = pi/2`). Stacking the per-axis gradient/curvature terms gives a
diagonal quadratic model that's combined with the QFI metric to define
an ellipsoidal trust region (`d^T F d <= Delta^2`) instead of a Euclidean
ball, and the subproblem is solved as a secular equation over that metric.

An optional GP-surrogate (`qiskit_addon_hgle/optimizers/qfi/gp_surrogate.py`)
can filter trial-step evaluations using a cheap RBF-kernel model fit in
the QFI-whitened frame, plus an exact-match cache for repeated axis probes.

```python
from qiskit_addon_hgle import HGLE, QFIConfig

hgle = HGLE(
    sampler, ansatz,
    optimizer="qfi-trust-region",
    qfi_config=QFIConfig(max_iterations=50),
    initial_point=x0,
)
result = hgle.compute_minimum_eigenvalue(cost_op)
```

**Ansatz requirement:** `QFITrustRegion` assumes each parameter enters the
circuit through a single rotation generator (as in a layer of per-qubit
`RY`/`RZ` gates). `QAOAAnsatz` shares its cost/mixer angles across many
gates simultaneously, which breaks the one-sinusoid-per-axis assumption —
use `HGLETrustRegion`, `DFOTrustRegion`, or a scipy optimizer for QAOA
ansatzes instead. See `examples/qfi_trust_region_basic.py` for a worked
example on a native-gate ansatz.

## Comparison

| Optimizer | Gradient-Free | Needs ansatz access | Trust Region | Ansatz constraint |
|-----------|---------------|----------------------|---------------|--------------------|
| `HGLETrustRegion` | Yes (probe-based) | No | Yes | None |
| `DFOTrustRegion` | Yes (probe-based) | No | Yes | None |
| `QFITrustRegion` | Yes (probe-based) | Yes | Yes (QFI-metric ellipsoid) | One generator per axis |
| COBYLA / scipy | Yes/No (method-dependent) | No | Method-dependent | None |

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| `numpy` | `np` | Linear algebra |
| `qiskit_addon_hgle.optimizers.dfo` | `DFOParams`, `dfo_tr` | DFOTrustRegion's model/solver |
| `qiskit_addon_hgle.optimizers.qfi` | `QFIParams`, `qfi_tr`, `AxisModelMismatchError` | QFITrustRegion's model/solver |
| `qiskit_addon_hgle.qfi` | `qfi_lincomb_qgt`, `qfi_manual_overlap` | QFI matrix estimation backends |

## Navigation

- **Called by:** [HGLE](./layer4_hgle.md) (via `optimizer="trust-region"` / `"dfo-trust-region"` / `"qfi-trust-region"`), or directly by user code
- **Calls:** User-provided objective/ansatz
- **Parent:** [Architecture Overview](./README.md)
