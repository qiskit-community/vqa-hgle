# HGLE Qiskit Addon — Design Document (v6)

**Version**: 6.0
**Date**: 2026-07-29
**Status**: Draft — supersedes v5.0 (2026-06-18)
**Compliance**: Qiskit Addon Guidelines
**Source basis**: Full read of `qiskit-addon-hgle/qiskit_addon_hgle/` — 55 files, 11,729 lines, package version `0.1.0`.

> **This revision replaces v5.0 entirely.** v5.0 described an early ~4-layer sketch of the
> package (Layer 1 pure functions, `HGLESampler`, `AdaptiveHGLE`, `HGLE`) that has since grown
> substantially: a `systems/` package (MaxCut, MIS, LABS, Market Split), a composable
> `strategies/` package (warmstart, layer collapse, surrogate model, adaptive shots,
> multi-fidelity), a `policies/` + `scorers/` package for adaptive weight computation, a DFO
> trust-region optimizer, higher-order (k-local) feature maps for LABS, GPU-aware linear algebra,
> and optional qopt-best-practices transpilation integration. Every code listing below reflects
> the actual current source, not the original design intent. Known sharp edges and
> construction-path-dependent behavioral differences discovered during this read are called out
> explicitly rather than smoothed over — see §12.

---

## 1. Overview

### 1.1 What is HGLE?

**HGLE (Hamiltonian-Guided Leverage Embedding)** replaces QAOA's raw sample-mean cost estimator
with a compressed, leverage-score-weighted estimator built from an Ising (or, for higher-order
problems, k-local) feature matrix derived from the problem Hamiltonian and measured bitstrings.
Compressing before estimating smooths the optimization landscape relative to the raw sample mean,
particularly at low shot counts.

### 1.2 Design Goals

1. **Layered architecture** — pure functions at the bottom, convenience/self-tuning classes at
   the top.
2. **Extension-friendly** — pluggable compression strategies, composable cross-cutting strategies
   (warmstart, layer collapse, surrogate, adaptive shots, multi-fidelity), pluggable weight
   policies and diagnostic scorers.
3. **Qiskit-native** — works with any `BaseSamplerV2` (StatevectorSampler, AerSampler, IBM Runtime
   SamplerV2); `HGLE` follows the `MinimumEigensolver`-style interface.
4. **Self-tuning** — `AdaptiveHGLE` auto-configures based on HES (HGLE Effectiveness Score)
   diagnostics measured from pilot samples.
5. **Problem-generic** — a `SystemDefinition` abstraction supports MaxCut, MIS, LABS, and Market
   Split, including k-local (>2-body) Hamiltonians via a higher-order feature map.

### 1.3 Layered Architecture

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                              qiskit-addon-hgle (v0.1.0)                       │
├───────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  Layer 4: Algorithm Interface (MinimumEigensolver-style)                      │
│  ┌──────────────────────────────────────────────────────────────────────┐    │
│  │  HGLE(sampler, ansatz, optimizer="adaptive"|"trust-region"|          │    │
│  │        <scipy method name>|Minimizer|Callable)                       │    │
│  │  • compute_minimum_eigenvalue(operator) -> HGLEResult                │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                              ↑ uses                                           │
│  Layer 3: Adaptive HGLE (self-tuning)                                         │
│  ┌──────────────────────────────────────────────────────────────────────┐    │
│  │  AdaptiveHGLE(sampler, ansatz, cost_operator, config)                │    │
│  │  • Pilot-samples, computes HES, picks standard/tuned/aggressive/     │    │
│  │    alternative regime, builds a real HGLESampler lazily              │    │
│  │  • Optional multi-fidelity mode (use_multi_fidelity=True)            │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                              ↑ uses                                           │
│  Layer 2: HGLE Sampler (stateful compression wrapper)                        │
│  ┌──────────────────────────────────────────────────────────────────────┐    │
│  │  HGLESampler(sampler, ansatz, cost_operator, config, strategy)       │    │
│  │  • Wraps any BaseSamplerV2; auto-detects Ising vs. higher-order      │    │
│  │  • Optionally builds a _StrategyPipeline for composable strategies   │    │
│  │  • Tracks history / kappa_history / hes_history                     │    │
│  │  • gradient() via batched parameter-shift or finite differences     │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                              ↑ uses                                           │
│  Layer 1: Pure functions (stateless primitives)                              │
│  ┌──────────────────────────────────────────────────────────────────────┐    │
│  │  compression.py, features.py, features_higher_order.py,              │    │
│  │  diagnostics.py, diagnostics_multi_fidelity.py, linalg.py             │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                                                                 │
│  Cross-cutting packages (used by Layers 2–3, not layered themselves):        │
│    systems/     — problem encodings (MaxCut, MIS, LABS, Market Split)        │
│    strategies/  — CompressionStrategy implementations + composable handlers  │
│    policies/    — WeightPolicy (multi-fidelity weight adaptation)            │
│    scorers/     — DiagnosticScorer (CQS/VRS/BDS/EES/LSS)                     │
│    optimizers/  — vendored DFO trust-region solver; trust_region.py          │
│    transpilation.py — optional qopt-best-practices integration               │
│    utils/       — graph/LABS/market-split helper functions (NOT re-exported  │
│                    at the top-level package — see §12.5)                    │
│                                                                                 │
└───────────────────────────────────────────────────────────────────────────────┘
```

### 1.4 Extension Points

| Extension point | Layer/package | How it plugs in |
|---|---|---|
| Custom compression math | `strategies/base.py` | Implement the `CompressionStrategy` protocol (`compress(A, energies, coefficients, *, rank=None, rank_fraction=0.5) -> CompressionResult`) and pass as `HGLESampler(..., strategy=...)` |
| Composable cross-cutting behavior | `strategies/_base_handler.py` | Subclass `StrategyHandler`, decorate with `@register_handler(YourConfig)`, override lifecycle hooks; add a config field to `HGLEConfig` |
| Multi-fidelity weight adaptation | `policies/base.py` | Implement `WeightPolicy` protocol (`update(PolicyInput) -> PolicyOutput`, `reset()`), pass as `AdaptiveMultiFidelityCompression(..., policy=...)` |
| Diagnostic scoring | `scorers/base.py` | Implement `DiagnosticScorer` protocol (`compute(PolicyInput) -> dict[str, float]`, `reset()`), inject into `CSSWeightPolicy(scorers=[...])` |
| New problem encoding | `systems/base.py` | Subclass `SystemDefinition`, implement `n_qubits`, `edges`, `effective_size()`, `feature_map()`, `hamiltonian_coefficient_vector()`, `get_hamiltonian()` |
| Custom classical optimizer | `hgle.py` | Pass any SciPy `Minimizer`-protocol callable or scipy method name string to `HGLE(optimizer=...)` |

---

## 2. Package Structure

```
qiskit_addon_hgle/
├── __init__.py                    # Public API, __version__ = "0.1.0"
├── compression.py                 # Layer 1: SVD leverage-score compression
├── features.py                    # Layer 1: 2-local (Ising) feature maps
├── features_higher_order.py       # Layer 1: k-local (>2-body) feature maps
├── diagnostics.py                 # Layer 1: HES diagnostics (EDS/SCS/WCS/SSS)
├── diagnostics_multi_fidelity.py  # Legacy function-based multi-fidelity diagnostics (885 lines)
├── linalg.py                      # GPU-aware SVD backend selection
├── sampler.py                     # Layer 2: HGLESampler
├── adaptive.py                    # Layer 3: AdaptiveHGLE
├── hgle.py                        # Layer 4: HGLE (MinimumEigensolver-style)
├── trust_region.py                # HGLETrustRegion (simple probe-based)
├── dfo_trust_region.py            # DFOTrustRegion (Conn-Scheinberg-Vicente wrapper)
├── transpilation.py               # Optional qopt-best-practices integration
├── optimizers/
│   ├── __init__.py                # Re-exports from .dfo
│   └── dfo/                       # Vendored DFO package (BSD-3-Clause, Hassanzadeh)
│       ├── __init__.py
│       ├── dfo_tr.py               # Main DFO trust-region loop
│       ├── quad_frob.py            # Frobenius-norm-minimizing quadratic model fit
│       └── trust_sub.py            # Trust-region subproblem solver (secular equation)
├── strategies/
│   ├── __init__.py
│   ├── base.py                    # CompressionStrategy protocol
│   ├── leverage.py                # LeverageCompression (default)
│   ├── adaptive_rank.py           # AdaptiveRankCompression
│   ├── cached.py                  # CachedCompression
│   ├── direct.py                  # DirectCompression (unbiased sample mean)
│   ├── parity_basis.py            # ParityBasisCompression (exact Walsh–Hadamard)
│   ├── multi_fidelity.py          # AdaptiveMultiFidelityCompression
│   ├── configs.py                 # WarmstartConfig, LayerCollapseConfig, SurrogateConfig,
│   │                               #   AdaptiveShotsConfig, AdaptiveMultiFidelityConfig
│   ├── _registry.py                # (private) handler registry
│   ├── _pipeline.py                # (private) _StrategyPipeline orchestration
│   ├── _base_handler.py            # (private) StrategyHandler ABC + EvaluationContext
│   ├── _warmstart.py               # (private) _WarmstartHandler
│   ├── _layer_collapse.py          # (private) _LayerCollapseHandler
│   ├── _surrogate.py               # (private) _SurrogateHandler (needs scikit-learn)
│   ├── _adaptive_shots.py          # (private) _AdaptiveShotsHandler
│   └── _multi_fidelity_handler.py  # (private) _MultiFidelityHandler (see §12.2)
├── systems/
│   ├── __init__.py
│   ├── base.py                    # SystemDefinition ABC
│   ├── maxcut.py                  # MaxCutSystem
│   ├── mis.py                     # MISSystem
│   ├── labs.py                    # LABSSystem (4-body)
│   └── market_split.py            # MarketSplitSystem
├── policies/
│   ├── __init__.py
│   ├── base.py                    # PolicyInput, PolicyOutput, WeightPolicy protocol
│   ├── css_policy.py               # CSSWeightPolicy
│   ├── fixed_policy.py             # FixedWeightPolicy
│   └── modifiers.py                # WeightModifier protocol, EMASmoothing, StagnationShift
├── scorers/
│   ├── __init__.py
│   ├── base.py                    # DiagnosticScorer protocol
│   ├── cqs.py                     # CQSScorer
│   ├── vrs.py                     # VRSScorer
│   ├── bds.py                     # BDSScorer
│   ├── ees.py                     # EESScorer
│   └── lss.py                     # LSSScorer
└── utils/
    ├── __init__.py
    ├── graphs.py                  # maxcut_operator, graph_to_ising_operator
    ├── labs.py                    # LABS Hamiltonian + brute-force helpers
    └── market_split.py            # Market-split Hamiltonian + brute-force helpers
```

Test suite: `tests/` — 30 files covering every module above plus end-to-end tests per system
(`test_e2e_maxcut.py`, `test_e2e_mis.py`, `test_e2e_labs.py`).

---

## 3. Layer 1 — Pure Functions

### 3.1 `compression.py`

Core HGLE compression primitives (leverage-score sampling / truncated SVD). Docstring notes this
"matches the validated hgle_qaoa codebase."

```python
@dataclass(frozen=True)
class CompressionResult:
    energy: float
    kappa_r: float
    rank: int
    singular_values: NDArray[np.float64]
    leverage_scores: NDArray[np.float64]

def compress_feature_matrix(
    A: NDArray, energies: NDArray, coefficients: NDArray, *,
    rank: int | None = None, rank_fraction: float = 0.5,
) -> CompressionResult: ...

def hgle_energy_estimate(
    A: NDArray, energies: NDArray, weights: NDArray, coefficients: NDArray, *,
    rank: int, eps: float = 0.3, delta: float = 0.1, c: float = 3.0,
    seed: int | None = None,
) -> tuple[float, NDArray, NDArray]: ...

def compute_leverage_scores(A: NDArray, *, rank: int | None = None) -> NDArray: ...
def compute_effective_rank(A: NDArray) -> float: ...
def compute_kappa_r(coefficients: NDArray, V_r: NDArray) -> float: ...
```

- `compress_feature_matrix` does a truncated SVD via `safe_svd`. `rank` defaults to
  `max(1, int(rank_fraction * d))`, clamped to `[1, min(m, d) - 1]`. `leverage_scores` are the row
  sums of `U_r**2`. `κ_r = ||c - V_r V_r^T c|| / (||c|| + 1e-10)`. Energy is the leverage-weighted
  sum. Handles `m == 0` / `d == 0` by returning a zeroed result with `kappa_r = 1.0`.
- `hgle_energy_estimate` is the full leverage-embedding + subsampling algorithm:
  `m_min = ceil(c * r_eff * log(max(r_eff / delta, 2)) / eps**2)`; samples via `rng.choice`
  weighted by leverage-derived probabilities; builds sampling matrix `S`, `A_tilde = S @ A`,
  re-SVDs for `V_r_hat`; energy = `dot(c_r, z_bar)`.
- `compute_effective_rank` returns the participation ratio `r_eff = (Σσ²)² / Σσ⁴`; catches
  `(LinAlgError, RuntimeError)` and falls back to `float(d)`.
- A private helper `_compute_leverage_scores_with_basis(A, rank) -> tuple[NDArray, NDArray]`
  backs `compute_leverage_scores`.

### 3.2 `features.py`

Builds 2-local (Ising) feature matrices from measurement counts; extracts Ising structure from a
`SparsePauliOp`.

```python
def build_ising_features(counts, edges, coefficients=None) -> tuple[NDArray, NDArray]: ...
def build_ising_features_with_counts(counts, edges, coefficients=None) -> tuple[NDArray, NDArray, NDArray]: ...
def extract_ising_structure(operator) -> tuple[list[tuple[int, int]], NDArray]: ...
def compute_ising_energy(bitstring, edges, coefficients) -> float: ...
```

Feature rows are `[Z_0, ..., Z_{n-1}, Z_iZ_j for edges]`, sqrt(count)-weighted, with Qiskit's
bitstring-reversal convention applied. `extract_ising_structure` raises `ValueError` on X/Y terms
or on Z terms with locality >2 — those require `features_higher_order.py`.
`build_ising_features_with_counts` returns the unweighted feature matrix plus a separate counts
array (used where per-row weighting is applied downstream, e.g. `DirectCompression`,
`ParityBasisCompression`).

### 3.3 `features_higher_order.py`

Extends HGLE to k-local Z Hamiltonians (k > 2), e.g. LABS's 4-body ZZZZ terms.

```python
def extract_higher_order_structure(operator, max_locality=4) -> tuple[list[tuple[int, ...]], NDArray, int]: ...
def build_higher_order_features(counts, interactions, coefficients=None) -> tuple[NDArray, NDArray]: ...
def build_higher_order_features_with_counts(counts, interactions, coefficients=None) -> tuple[NDArray, NDArray, NDArray]: ...
def compute_higher_order_energy(bitstring, interactions, coefficients) -> float: ...
def get_hamiltonian_locality(operator) -> int: ...
def is_ising_hamiltonian(operator) -> bool: ...
```

`extract_higher_order_structure` groups Pauli terms by locality and sorts by locality then
lexicographically; raises `ValueError` on X/Y terms or terms exceeding `max_locality`.
`get_hamiltonian_locality` raises `ValueError` on X/Y. `is_ising_hamiltonian` returns `True` iff
locality ≤2, catching the `ValueError` from `get_hamiltonian_locality` internally to return
`False` for anything higher-order or non-Ising.

### 3.4 `diagnostics.py`

The HES (HGLE Effectiveness Score) diagnostic system, used to predict whether HGLE compression
will help *before* spending circuit evaluations.

```python
@dataclass(frozen=True)
class HESDiagnostics:
    eds: float; scs: float; wcs: float; sss: float; hes: float
    # properties: bottleneck (min-scoring component), regime, to_dict()

def compute_eds(energies, counts=None, delta_ref: float = 4.0) -> float: ...
def compute_scs(A, *, target_rank=None) -> float: ...
def compute_wcs(energies, counts, tau: float = 1.0) -> float: ...
def compute_sss(A, energies, *, n_bootstrap=10, rank=None, seed=42) -> float: ...
def compute_hes(
    A, energies, counts, coefficients, *,
    tau=1.0, rank=None, n_bootstrap=10, seed=42,
    weights_eds=1.5, weights_scs=1.5, weights_wcs=1.0, weights_sss=1.0,
) -> HESDiagnostics: ...
```

- **EDS** (Energy Dispersion Score): `1 - exp(-δ_norm² / (2·δ_ref²))`, `δ_norm = range / std`.
- **SCS** (Spectral Compressibility Score): `1 - r_eff / d`, clipped to `[0, 1]`.
- **WCS** (Weight Concentration Score): `4·(n_eff/N)·(1 - n_eff/N)`, `n_eff = 1/Σw²` via a
  temperature-scaled softmax (`_scaled_softmax`, private).
- **SSS** (Sampling Stability Score): bootstrap projection-matrix Frobenius distance.
- **HES**: weighted geometric mean of the four components. `HESDiagnostics.regime` maps
  `hes >= 0.5` → `"standard"`, `>= 0.35` → `"tuned"`, `>= 0.25` → `"aggressive"`, else
  `"alternative"` (thresholds live in `AdaptiveConfig`, not here — see §5). `compute_hes` forces
  `HES = 0.0` if any component falls below machine epsilon.

### 3.5 `diagnostics_multi_fidelity.py` (885 lines — largest Layer 1 file)

Legacy, **function-based** diagnostics for adaptive multi-fidelity compression: CQS, VRS, LSS,
EES, CSS, BDS, GAI (gradient-alignment index), and stagnation detection.

```python
@dataclass(frozen=True)
class MultiFidelityDiagnostics:
    cqs_svd: float; cqs_pb: float; cqs_d: float
    vrs_svd: float; vrs_pb: float; vrs_d: float
    lss: float; ees: float
    css_svd: float; css_pb: float; css_d: float
    weights: tuple[float, float, float]
    iteration: int = 0
    bds_svd: float | None = None; bds_pb: float | None = None; bds_d: float | None = None
    gai_svd_pb: float | None = None; gai_svd_d: float | None = None; gai_pb_d: float | None = None
    stagnation_indicator: bool = False
    energy_improvement_rate: float | None = None

def compute_cqs(kappa_r) -> float: ...                                    # 1 - kappa_r
def compute_vrs(sigma_d_sq, sigma_i_sq, eps=1e-10) -> float: ...
def estimate_variance_bootstrap(energies, weights, n_bootstrap=50, seed=None) -> float: ...
def estimate_variance_rolling(energy_history, window_size=10) -> float: ...
def compute_lss(gradient_samples, eps=1e-10) -> float: ...                # ||ḡ|| / std(||g_i||)
def compute_ees(iteration, total_budget, current_energy=None, best_energy=None,
                initial_energy_gap=None, steepness=5.0) -> float: ...
def compute_css(cqs, vrs, ees, lss, tau_lss=1.0, lambda_lss=1.0) -> float: ...
def compute_weights_from_css(css_values, tau=1.0, bounds=(0.05, 0.8)) -> tuple[float, float, float]: ...
def compute_gai(grad_i, grad_j, eps=1e-10) -> float: ...                  # cosine similarity
def compute_mean_gai(grad_svd, grad_pb, grad_d) -> tuple[float, float, float, float]: ...
def compute_energy_improvement_rate(energy_history, window_size=10) -> float: ...
def compute_stagnation_indicator(energy_history, window_size=10, stagnation_threshold=0.01) -> tuple[bool, float]: ...
def apply_stagnation_shift(current_weights, is_stagnating, adaptation_rate=0.3,
                            exploration_weights=(0.7, 0.2, 0.1)) -> tuple[float, float, float]: ...
def compute_lss_from_energy_history(energy_history, window_size=10, eps=1e-10) -> float: ...
def compute_bds(E_svd, E_pb, E_d, energy_scale=None, eps=1e-10) -> tuple[float, float, float]: ...  # BDS_D always 1.0
def compute_bds_rolling(energy_history_svd, energy_history_pb, energy_history_d,
                         window_size=10, bias_threshold=0.2, eps=1e-10) -> tuple[float, float, float]: ...
def compute_css_with_bds(cqs, vrs, bds, ees, lss, tau_lss=1.0, lambda_lss=1.0, lambda_bds=1.0) -> float: ...
def compute_multi_fidelity_diagnostics(
    kappa_r_svd, kappa_r_pb, variance_svd, variance_pb, variance_d,
    iteration, total_budget, lss=1.0, tau_lss=1.0, lambda_lss=1.0, tau_css=1.0,
    weight_bounds=(0.05, 0.8), current_energy=None, best_energy=None, initial_energy_gap=None,
) -> MultiFidelityDiagnostics: ...
```

> **Two coexisting APIs.** This module's functions are largely superseded/paralleled by the newer
> `scorers/` + `policies/` package (§9–§10), which decomposes the same math (CQS, VRS, BDS, EES,
> LSS, CSS) into composable, stateful scorer/policy classes actually consumed by
> `AdaptiveMultiFidelityCompression` via `CSSWeightPolicy`. Both implementations compute equivalent
> formulas, but only the class-based `scorers`/`policies` path is exercised by the multi-fidelity
> compression strategy in current code. The function-based module remains partially re-exported at
> the top level (see §11) but should be treated as a legacy/parallel surface, not the primary API.

### 3.6 `linalg.py`

SVD with automatic backend selection: torch CUDA > MPS > CPU, else scipy/numpy.

```python
def safe_svd(matrix, full_matrices=False, prefer: Literal["auto", "numpy", "torch"] = "auto") -> tuple[NDArray, NDArray, NDArray]: ...
def get_svd_backend() -> str        # "torch-{cuda|mps|cpu}", "scipy", or "numpy"
def is_gpu_available() -> bool: ...
```

`"auto"` uses torch only if the `gpu` extra is installed **and** `n_elements >= 100_000`
(`_AUTO_TORCH_MIN_ELEMENTS`). Raises `RuntimeError` if `prefer="torch"` is requested but
unavailable. `_svd_torch` falls back to CPU on `(RuntimeError, NotImplementedError)` and suppresses
the known PyTorch MPS-fallback warning (MPS SVD currently routes through CPU internally in
PyTorch 2.x). `_svd_numpy_scipy` prefers scipy (`lapack_driver="gesdd"`), falling back to numpy.

---

## 4. Layer 2 — `sampler.py`: `HGLESampler`

Stateful HGLE compression wrapper for any Qiskit `BaseSamplerV2`.

```python
@dataclass
class HGLEConfig:
    rank: int | None = None
    rank_fraction: float = 0.5
    n_samples: int = 1024
    tau: float = 1.0
    track_diagnostics: bool = True
    warmstart: WarmstartConfig | None = None
    layer_collapse: LayerCollapseConfig | None = None
    surrogate: SurrogateConfig | None = None
    adaptive_shots: AdaptiveShotsConfig | None = None
    multi_fidelity: AdaptiveMultiFidelityConfig | None = None

@dataclass
class HGLEEvaluation:
    energy: float
    compression: CompressionResult
    diagnostics: HESDiagnostics | None
    counts: dict[str, int]
    is_surrogate_prediction: bool = False

class HGLESampler:
    def __init__(self, sampler, ansatz, cost_operator, config=None, strategy=None): ...
    def __call__(self, params) -> float: ...          # evaluate(params).energy
    def evaluate(self, params) -> HGLEEvaluation: ...
    def reset(self) -> None: ...
    def get_latest_diagnostics(self) -> HESDiagnostics | None: ...
    def gradient(self, params, epsilon=1e-4, method="param-shift") -> NDArray: ...
    # properties: eval_count, history, kappa_history, hes_history, energy_history,
    #             config, strategy, edges, coefficients, interactions, locality, is_higher_order
```

- `__init__` auto-detects Hamiltonian locality via `get_hamiltonian_locality`. Locality ≤2 uses
  `extract_ising_structure` (`is_higher_order=False`); higher locality uses
  `extract_higher_order_structure(max_locality=4)` plus a 2-body-only `_edges` kept for
  compatibility (`is_higher_order=True`). Copies the ansatz and calls `.measure_all()` if it has no
  classical registers.
- A `_StrategyPipeline` is built **iff**
  `any([config.warmstart, config.layer_collapse, config.surrogate, config.adaptive_shots])` — note
  `multi_fidelity` is deliberately **excluded** from this trigger condition even though the
  pipeline itself knows how to discover a multi-fidelity handler. See §12.1 for the practical
  consequence.
- `evaluate()` dispatches to `_evaluate_simple` (no pipeline: run sampler → extract counts → build
  features → `strategy.compress(...)` → optional `compute_hes` → append to history) or
  `_evaluate_with_pipeline` (pipeline present: `prepare_evaluation` → `should_evaluate` — the
  surrogate handler may skip execution and return `is_surrogate_prediction=True` — → execute
  circuit → build features → merge warmstart samples or compute adaptive-shot/uniform weights →
  cache for warmstart → `pipeline.compress(...)` → `compute_hes` on the *original* features →
  `pipeline.update_history(...)`).
- `gradient(method="param-shift")` uses `_gradient_param_shift_batched`: builds `2n` shifted
  parameter sets (±π/2), issues one batched `sampler.run(pubs, shots=...)` call, computes the
  HGLE-compressed energy per shifted set, `grad[i] = (e_plus - e_minus) / 2`.
  `method="central"`/`"forward"` fall back to `_gradient_finite_diff` (central: `2n` evaluations
  via `self(...)`; forward: `n+1`). Unknown method raises `ValueError`.

---

## 5. Layer 3 — `adaptive.py`: `AdaptiveHGLE`

Self-tuning HGLE based on HES diagnostics measured from a pilot sample.

```python
@dataclass
class AdaptiveConfig:
    threshold_standard: float = 0.5
    threshold_tuned: float = 0.35
    threshold_aggressive: float = 0.25
    n_pilot_samples: int = 512
    eds_critical: float = 0.25
    scs_critical: float = 0.2
    wcs_critical: float = 0.2
    sss_critical: float = 0.1
    use_multi_fidelity: bool = False
    multi_fidelity_config: AdaptiveMultiFidelityConfig | None = None

class AdaptiveHGLE:
    def __init__(self, sampler, ansatz, cost_operator, config=None): ...
    def __call__(self, params) -> float: ...
    def evaluate(self, params) -> HGLEEvaluation: ...
    def reset(self) -> None: ...
    def gradient(self, params, epsilon=1e-4, method="param-shift") -> NDArray: ...
    # properties: pilot_diagnostics, selected_regime, hgle_sampler, config, is_initialized,
    #             eval_count, history
```

- Lazy `_initialize(params)` on first call: pilot-samples via a plain `HGLESampler`
  (`n_samples=n_pilot_samples`, `track_diagnostics=True`), then picks a regime by HES:
  `>= threshold_standard` → `"standard"`; `>= threshold_tuned` → `"tuned"`;
  `>= threshold_aggressive` → `"aggressive"`; else → `"alternative"` (warns via `_warn_low_hes`,
  falls back to the aggressive config).
- `_standard_config()`: `rank_fraction=0.5, n_samples=1024, tau=1.0`; strategy is
  `LeverageCompression()` unless `use_multi_fidelity`, in which case it's
  `AdaptiveMultiFidelityCompression(...)` built from `multi_fidelity_config` (default
  `AdaptiveMultiFidelityConfig()`), and `HGLEConfig.multi_fidelity` is set to that same config
  object for reference.
- `_tuned_config()`: base `rank_fraction=0.5, n_samples=1024, tau=1.0`, adjusted per weak
  diagnostic component (non-multi-fidelity path): `scs < 0.4` → `rank_fraction=0.7` +
  `AdaptiveRankCompression(kappa_threshold=0.2)`; `wcs < 0.35` → `tau=0.5`; `sss < 0.25` →
  `n_samples=2048`; `eds < 0.4` → `n_samples=max(n_samples, 2048)`.
- `_aggressive_config()`: multi-fidelity path uses `rank_fraction=0.8, n_samples=4096, tau=0.3`;
  non-multi-fidelity path uses `AdaptiveRankCompression(kappa_threshold=0.15, max_rank=100)` with
  the same numeric settings.
- `gradient()`: if already initialized, delegates to the underlying `HGLESampler.gradient`; if not
  yet initialized, falls back to manual, non-batched loops through `__call__` (since batching
  needs a sampler that doesn't exist until pilot sampling runs).

**This is the primary supported entry point for multi-fidelity compression** — see §12.1.

---

## 6. Layer 4 — `hgle.py`: `HGLE`

Top-level `MinimumEigensolver`-style interface.

```python
GRADIENT_FREE_OPTIMIZERS = {"COBYLA", "Nelder-Mead", "Powell"}
GRADIENT_BASED_OPTIMIZERS = {"L-BFGS-B", "BFGS", "CG", "SLSQP", "TNC"}
SUPPORTED_SCIPY_OPTIMIZERS = GRADIENT_FREE_OPTIMIZERS | GRADIENT_BASED_OPTIMIZERS

@dataclass
class HGLEResult:
    eigenvalue: float
    optimal_point: NDArray
    optimal_parameters: dict
    optimal_circuit: QuantumCircuit
    optimizer_evals: int
    optimizer_time: float
    aux_operators_evaluated: dict | None = None
    diagnostics: HESDiagnostics | None = None
    kappa_history: list[float] | None = None
    selected_regime: str | None = None

class HGLE:
    def __init__(self, sampler, ansatz, optimizer="adaptive", *,
                 hgle_config=None, adaptive_config=None, trust_region_config=None,
                 optimizer_options=None, bounds=None, initial_point=None, callback=None): ...
    @classmethod
    def supports_aux_operators(cls) -> bool: ...   # always False
    def compute_minimum_eigenvalue(self, operator, aux_operators=None) -> HGLEResult: ...
    # properties: ansatz (get/set), initial_point (get/set)
```

- `optimizer` accepts `"adaptive"` / `"trust-region"` verbatim, any case-insensitive match against
  `SUPPORTED_SCIPY_OPTIMIZERS`, or an arbitrary callable (scipy `Minimizer` protocol). Anything
  else raises `ValueError`.
- `compute_minimum_eigenvalue`: `x0` from `initial_point` or `rng.uniform(-π, π, n_params)`.
  Objective is `AdaptiveHGLE` if `optimizer == "adaptive"`, else a plain `HGLESampler` (with
  `use_trust_region = (optimizer == "trust-region")`). Dispatch order:
  `HGLETrustRegion.minimize` → user-supplied callable (scipy `Minimizer` protocol) →
  `_run_scipy_optimizer` for recognized scipy method names → COBYLA fallback. Diagnostics/
  `kappa_history`/`selected_regime`/`eval_count` are collected differently depending on whether the
  objective is `AdaptiveHGLE` or a plain `HGLESampler` — for `AdaptiveHGLE`, `eval_count` is
  incremented by 1 to account for the pilot evaluation. `optimal_circuit` is built via
  `ansatz.assign_parameters`.
- `_get_default_options(method)` per-method defaults: COBYLA `{maxiter: 200, rhobeg: 0.5}`;
  Nelder-Mead `{maxiter: 200, xatol: 1e-4, fatol: 1e-4}`; Powell
  `{maxiter: 200, ftol: 1e-4, xtol: 1e-4}`; L-BFGS-B/BFGS/CG `{maxiter: 200, gtol: 1e-5}`; SLSQP
  `{maxiter: 200, ftol: 1e-6}`; TNC `{maxfun: 200, gtol: 1e-5}`.
- `_run_scipy_optimizer`: user `optimizer_options` override defaults; `bounds` only forwarded for
  L-BFGS-B/SLSQP/TNC (warns if bounds are given for other methods); `jac=objective.gradient` when
  the method is in `GRADIENT_BASED_OPTIMIZERS`.

---

## 7. Optimizers

### 7.1 `trust_region.py`: `HGLETrustRegion`

Custom probe-based trust-region optimizer co-designed for HGLE's noisy objective.

```python
@dataclass
class TrustRegionConfig:
    initial_radius: float = 0.5; max_radius: float = 2.0; min_radius: float = 1e-4
    eta_accept: float = 0.1; eta_good: float = 0.75
    max_iterations: int = 50; gradient_tol: float = 1e-4

@dataclass
class TrustRegionResult:
    optimal_params: NDArray; optimal_value: float; n_iterations: int; converged: bool
    param_history: list | None = None; value_history: list | None = None
    radius_history: list | None = None

class HGLETrustRegion:
    def __init__(self, objective, n_params, config=None): ...
    def minimize(self, x0, *, track_history=False) -> TrustRegionResult: ...
```

Loop: generate `2n+1` probes (center + `±radius` along each coordinate axis) → least-squares fit
a quadratic model (`_fit_quadratic`) → gradient-tolerance convergence check → solve the trust
region subproblem via dogleg (`_solve_subproblem`: exact Newton step `-H⁻¹g` if within radius, else
Cauchy-point dogleg with `τ = min(1, ||g||³ / (radius·gᵗHg))` when `gᵗHg > 0`, else pure steepest
descent to the boundary) → accept/reject via `ρ = actual/predicted` reduction against
`eta_accept`/`eta_good` → radius doubling/halving. Terminates at `radius <= min_radius` or
`max_iterations`.

### 7.2 `dfo_trust_region.py`: `DFOTrustRegion`

Wrapper adapting the vendored DFO trust-region solver to `HGLETrustRegion`'s interface.

```python
HIGH_DIM_THRESHOLD = 50   # DFO needs O(n^2) evaluations for its quadratic model

@dataclass
class DFOConfig:
    initial_radius: float = 1.0; max_radius: float = 100.0; min_radius: float = 1e-10
    shrink_factor: float = 0.8; expand_factor: float = 1.5
    eta_reject: float = 0.0; eta_accept: float = 0.25; eta_good: float = 0.75
    func_tol: float = 1e-10; gradient_tol: float = 1e-4; max_iterations: int = 1000
    def to_dfo_params(self) -> DFOParams: ...   # maps to init_delta, max_delta, tol_delta,
                                                  # gamma1, gamma2, eta0, eta1, eta2, tol_f,
                                                  # tol_norm_g, maxfev

class DFOTrustRegion:
    def __init__(self, objective, n_params, config=None): ...   # warns if n_params > HIGH_DIM_THRESHOLD
    def minimize(self, x0, *, track_history=False, verbosity=0) -> TrustRegionResult: ...
```

`__init__` emits a `UserWarning` for `n_params > HIGH_DIM_THRESHOLD`, recommending COBYLA or a
gradient-based scipy method instead. `minimize` calls `dfo_tr(...)` and reports convergence;
`track_history=True` prepends `x0`/the initial value/`delta` to the returned histories.

### 7.3 `optimizers/dfo/` — vendored DFO package

Original author Anahita Hassanzadeh (TheClimateCorporation), BSD-3-Clause, based on
Conn/Scheinberg/Vicente (2009). `optimizers/__init__.py` and `optimizers/dfo/__init__.py` both
re-export `DFOParams, DFOResult, dfo_tr, quad_frob, trust_sub`.

- **`dfo_tr.py`**:
  ```python
  @dataclass
  class DFOParams:
      init_delta: float = 1.0; tol_delta: float = 1e-10; max_delta: float = 100.0
      gamma1: float = 0.8; gamma2: float = 1.5
      eta0: float = 0.0; eta1: float = 0.25; eta2: float = 0.75
      tol_f: float = 1e-15; tol_norm_g: float = 1e-15; tol_norm_H: float = 1e-10
      maxfev: int = 1000; min_del_crit: float = 1e-8; min_s_crit: float = 0.1

  @dataclass
  class DFOResult:
      x: NDArray; fun: float; iteration: int; iter_suc: int; func_eval: int; delta: float
      history: list[dict] = field(default_factory=list)

  def dfo_tr(bb_func, x_initial, params=None, *, verbosity=0, track_history=False) -> DFOResult: ...
  ```
  Main loop: build/evaluate an initial sample set of `2n+1` points (`_build_initial_sample`: center
  plus coordinate `±0.5·delta` offsets) → `quad_frob` fits `(H, g)` → check gradient/delta
  convergence → `trust_sub` solves the subproblem (or steepest descent if `||H||_fro` is small) →
  evaluate the trial point → `ρ = ared/pred` → accept/reject (expand radius via `gamma2` if
  `ρ >= eta2`, shrink via `gamma1` if rejected and enough sample points remain) → maintain sample-set
  geometry (`_shift_sort_points` re-sorts by distance to the current best; replace the farthest
  point at `maxY = (n+1)(n+2)/2`, else append; periodic cleanup of distant points when `delta` is
  small). `minY = n+1`.
- **`quad_frob.py`**: `quad_frob(X, F_values) -> tuple[NDArray, NDArray]` — if
  `m < (n+1)(n+2)/2`, minimizes the Frobenius norm of the Hessian via the KKT system from Conn et
  al. p.81; else does standard polynomial interpolation with an upper-triangular Hessian
  reconstruction. `_compute_coeffs` regularizes singular values below `tol_svd = eps**5` via SVD
  pseudoinverse.
- **`trust_sub.py`**: `trust_sub(g, H, delta) -> tuple[NDArray, float]` — symmetrizes `H`,
  eigendecomposes via `LA.eigh`; handles the positive-semidefinite case (direct coefficient
  division) and the indefinite case (secular-equation root-finding via `rfzero`, a MATLAB-`fzero`-
  like bisection/secant hybrid), with a boundary correction using the minimum eigenvector near
  degeneracy. Private helpers: `_secular_eqn`, `_secular_scalar`, `_compute_step`.

---

## 8. `strategies/` — Compression Strategies & Composable Cross-Cutting Behavior

### 8.1 Compression strategies

```python
@runtime_checkable
class CompressionStrategy(Protocol):
    def compress(self, A, energies, coefficients, *, rank=None, rank_fraction=0.5) -> CompressionResult: ...
```

| Strategy | Fields | Behavior |
|---|---|---|
| `LeverageCompression` | *(none)* | Default. Delegates straight to `compress_feature_matrix`. |
| `AdaptiveRankCompression` | `kappa_threshold=0.3, min_rank=2, max_rank=50` | Linear search over `r ∈ [min_rank, max_r]` for the smallest `r` achieving `kappa_r <= kappa_threshold`; falls back to the best-seen `r` if none qualifies. |
| `CachedCompression` | `cache_threshold=0.1, max_cache_size=5` | Reuses a cached SVD when a matching shape + relative Frobenius-norm diff `< cache_threshold` is found (`_find_cached_svd`); FIFO eviction (`_cache_svd`); `clear_cache()`, `cache_size` property. |
| `DirectCompression` | `tau=0.0` (kept for API compatibility, **not** used for Boltzmann weighting) | Unbiased sample mean: `kappa_r=0.0` always, `rank=n_features` (full rank), `singular_values=np.array([])`. Weighting is deliberately count-proportional, not Boltzmann, so that `DirectCompression` ≈ `LeverageCompression(rank=full)` for multi-fidelity consistency. Recovers counts from sqrt(count)-weighted row norms via `_extract_counts`. |
| `ParityBasisCompression` | `rank_mode: Literal["exact","top_k"]="exact"`, `smoothing_rank=None`, `tau=0.0`, `eps=1e-10` | Exact Walsh–Hadamard-basis compression (references "Algorithm 1"/Theorems 4.5/4.8 of a companion theory doc). Support `F = supp(c)`; rank is `|F|` (exact) or capped by `smoothing_rank`/`rank`/`rank_fraction` (top_k); selects top-r parities by `c_S²` when `r < |F|`; closed-form `kappa_r = sqrt(1 - captured_mass/‖c‖²)`; Boltzmann-weighted mean via `_compute_boltzmann_weights` (`w ∝ count·exp(-τ(E - E_min))`); `tau=0.0` (count-weighted) is the default because higher `τ` biases toward the minimum energy and is explicitly documented as "not recommended for expected energy estimation." |
| `AdaptiveMultiFidelityCompression` | see §8.2 | Affine combination of SVD, parity-basis, and direct estimates with adaptively computed weights. |

### 8.2 `AdaptiveMultiFidelityCompression` (`strategies/multi_fidelity.py`)

Affine-combination strategy: `E_aff = α₁·E_SVD + α₂·E_PB + α₃·E_D`.

```python
@dataclass
class AdaptiveMultiFidelityCompression:
    initial_weights: tuple[float, float, float] = (0.5, 0.3, 0.2)
    weight_bounds: tuple[float, float] = (0.05, 0.8)
    tau_css: float = 1.0
    lambda_lss: float = 1.0
    tau_lss: float = 1.0
    svd_rank: int | None = None
    parity_rank_mode: str = "exact"
    tau_boltzmann: float = 0.0                     # NOTE: see §12.3 for a construction-path discrepancy
    use_energy_based_ees: bool = False
    enable_stagnation_detection: bool = False
    stagnation_threshold: float = 0.01
    stagnation_adaptation_rate: float = 0.3
    enable_dynamic_lss: bool = False
    enable_bias_detection: bool = False
    vrs_cap: float = 5.0
    ema_alpha: float = 0.3
    warmup_iterations: int = 15
    policy: WeightPolicy | None = None              # advanced: inject a custom policy

    def set_context(self, iteration=None, total_budget=None, best_energy=None,
                     initial_energy_gap=None, lss=None, extra=None) -> None: ...
    def compress(self, A, energies, coefficients, *, rank=None, rank_fraction=0.5) -> CompressionResult: ...
    def reset(self) -> None: ...
    # properties: weights, diagnostics, iteration, best_energy
```

`__post_init__` builds `LeverageCompression()`, `ParityBasisCompression(rank_mode=parity_rank_mode,
tau=tau_boltzmann)`, and `DirectCompression(tau=tau_boltzmann)` as internal sub-strategies, plus
either the injected `policy` or a `CSSWeightPolicy.from_legacy_params(...)` built from this
dataclass's own fields.

`set_context(...)` is called by `_MultiFidelityHandler.on_prepare` (when reachable — see §12.2) to
update optimization context (iteration, budget, best energy, energy gap, LSS estimate).

`compress(...)` computes all three sub-estimates, builds a `PolicyInput`, calls
`self._policy.update(...)`, derives new `_weights`, computes `E_aff`, tracks energy history
(setting `_initial_energy_gap` once 5 iterations have elapsed if not already set), and computes
`effective_kappa_r = α₁·κ_svd + α₂·κ_pb`. Diagnostics are cached via `_build_diagnostics`, which
maps the policy output's diagnostic keys (note the naming convention: `"parity"` → `pb`,
`"direct"` → `d` when populating `MultiFidelityDiagnostics`).

`CSSWeightPolicy.from_legacy_params(initial_weights=..., weight_bounds=..., tau_css=...,
lambda_lss=..., tau_lss=..., vrs_cap=..., ema_alpha=..., warmup_iterations=...,
enable_bias_detection=..., enable_dynamic_lss=..., enable_stagnation_detection=...)` maps these
onto `CSSWeightPolicy(tau_css=, tau_lss=, lambda_lss=, weight_bounds=, vrs_warmup=warmup_iterations,
vrs_cap=, ema_alpha=, enable_bds=enable_bias_detection, enable_lss=enable_dynamic_lss,
enable_stagnation=enable_stagnation_detection)`. **`initial_weights` is explicitly documented as
"ignored (handled by compression class)"** — the policy has no notion of an "initial" weight;
`AdaptiveMultiFidelityCompression._weights` starts at `initial_weights` and is overwritten by the
policy's `update()` output starting from the first `.compress()` call.

### 8.3 Composable strategy configs (`strategies/configs.py`)

```python
@dataclass
class WarmstartConfig:
    reuse_fraction: float = 0.5
    min_effective_samples: float = 50
    max_weight_ratio: float = 10.0

@dataclass
class LayerCollapseConfig:
    n_layers_to_fix: int = 1
    use_universal_params: bool = True
    gamma_universal: float = 0.6155      # optimal p=1 MaxCut value, 3-regular graphs
    beta_universal: float = 0.3927

@dataclass
class SurrogateConfig:
    n_initial: int = 10
    kernel_lengthscale: float = 3.14
    kernel_variance: float = 1.0
    noise_variance: float = 0.1
    ucb_kappa: float = 2.0
    max_training_points: int = 100
    improvement_threshold: float = 0.01
    learn_hyperparameters: bool = True
    n_restarts_optimizer: int = 5
    skip_confidence: float = 0.95
    return_predictions: bool = False

@dataclass
class AdaptiveShotsConfig:
    min_shots_per_probe: int = 32
    importance_exponent: float = 1.0
    distance_decay: float = 2.0

@dataclass
class AdaptiveMultiFidelityConfig:
    initial_weights: tuple[float, float, float] = (0.5, 0.3, 0.2)
    weight_bounds: tuple[float, float] = (0.05, 0.8)
    tau_css: float = 1.0
    lambda_lss: float = 1.0
    tau_lss: float = 1.0
    total_budget: int = 100
    score_update_interval: int = 1
    svd_rank: int | None = None
    parity_rank_mode: str = "exact"
    tau_boltzmann: float = 1.0           # NOTE: differs from AdaptiveMultiFidelityCompression's own default of 0.0 — see §12.3
    estimate_lss: bool = False
    fallback_threshold_qubits: int = 8
```

### 8.4 Composable strategy machinery (private modules)

These implement the "cross-cutting strategy" pattern: a `StrategyHandler` per config field of
`HGLEConfig`, discovered and orchestrated by a `_StrategyPipeline`.

- **`_base_handler.py`**:
  ```python
  @dataclass
  class EvaluationContext:
      params: NDArray; transformed_params: NDArray
      iteration: int; prev_params: NDArray | None
      tau: float
      features: NDArray | None = None; energies: NDArray | None = None
      counts: NDArray[np.int64] | None = None; weights: NDArray | None = None
      extra: dict = field(default_factory=dict)

  class StrategyHandler(ABC, Generic[C]):
      def __init__(self, config: C): ...
      def on_prepare(self, ctx) -> EvaluationContext: ...              # default: identity
      def should_skip_evaluation(self, ctx) -> bool: ...               # default: False
      def get_skip_result(self, ctx) -> float | None: ...              # default: None
      def on_samples_collected(self, ctx) -> EvaluationContext: ...    # default: identity
      def compute_weights(self, ctx) -> NDArray | None: ...            # default: None
      def on_evaluation_complete(self, ctx, energy) -> None: ...       # default: no-op
      def clear(self) -> None: ...                                     # default: no-op
  ```
  Documents a 4-step recipe for adding a new composable strategy: config dataclass → handler
  subclass → `@register_handler` decorator → override the relevant hooks.

- **`_registry.py`**: `_HANDLER_REGISTRY: dict[type, type[StrategyHandler]]`;
  `register_handler(config_type)` decorator; `get_handler_for_config(config)`;
  `get_registered_config_types()`.

- **`_pipeline.py`**: `_StrategyPipeline(config: HGLEConfig, compression_strategy: CompressionStrategy)`.
  `_discover_handlers(config)` iterates
  `strategy_fields = ["warmstart", "layer_collapse", "surrogate", "adaptive_shots", "multi_fidelity"]`
  and instantiates a registered handler per non-`None` field, keeping backward-compat references
  (`_warmstart`, `_surrogate`, `_adaptive_shots`) matched by substring in the handler class name.
  Key methods: `prepare_evaluation`, `should_evaluate`, `get_surrogate_prediction`,
  `process_samples` (appears **unused in practice** — `sampler.py`'s `_evaluate_with_pipeline` calls
  `merge_warmstart_samples`/`compute_adaptive_weights` directly instead), `compress` (pure delegate
  to `self._compression.compress`), `update_history`, plus backward-compat convenience methods
  (`cache_samples_for_warmstart`, `merge_warmstart_samples`, `clear_warmstart_cache`,
  `compute_adaptive_weights`, `update_adaptive_shots_history`).

- **`_warmstart.py`**: `_WarmstartHandler`. Caches `(params, bitstrings, counts, features,
  energies)` and reuses across nearby parameter points. `compute_importance_weights(new_params,
  tau=1.0)`: `w_i ∝ exp(-tau · param_distance · |E_i - E_mean|)` (an approximation — the exact
  importance ratio needs the new circuit's probabilities, unavailable without re-running);
  `effective_sample_size = (1/Σw²) · (total_counts/n_samples)`. `should_reuse` is true if
  `effective_sample_size >= config.min_effective_samples`. `merge_samples` blends fresh (weight
  `1 - reuse_fraction`) and cached (weight `reuse_fraction`) samples.

- **`_layer_collapse.py`**: `_LayerCollapseHandler`. `_apply_layer_collapse(params, iteration)`:
  with `p = n_params // 2` QAOA layers, if `n_layers_to_fix >= p` params are unchanged; else the
  first `n_layers_to_fix` gammas are fixed to `gamma_universal` and the first `n_layers_to_fix`
  betas (offset `p`) to `beta_universal` when `use_universal_params`. Stateless (`clear()` is a
  no-op).

- **`_surrogate.py`**: optional scikit-learn dependency (the `surrogate` extra); disables itself
  with a `UserWarning` if unavailable. `_SurrogateHandler` fits a Gaussian process
  (`ConstantKernel * RBF + WhiteKernel`, `alpha=0.0, normalize_y=True`) over observed
  `(params, energy)` pairs, evicting the oldest non-best observation once `max_training_points` is
  exceeded (the current best is never evicted). `should_evaluate`: always evaluate during the
  initial `n_initial` phase; afterward, evaluate if the predicted improvement over the best exceeds
  `improvement_threshold`, or if the lower confidence bound (via `scipy.stats.norm.ppf` at
  `skip_confidence`) is not confidently worse than the best — i.e. skip only when confidently worse.
  Uses UCB acquisition `-mean + ucb_kappa · std`.

- **`_adaptive_shots.py`**: `_AdaptiveShotsHandler.compute_importance_weights`: starts from count
  weights, scales by `(1 + |normalized energy deviation|)**importance_exponent`, optionally boosts
  by `(1 + exp(-param_distance² / (2·distance_decay²)))` relative to the best-known params so far,
  enforces a minimum weight floor via `min_shots_per_probe`, and normalizes.
  `compute_leverage_adjusted_weights` further scales by `1 + leverage_scores/mean(leverage_scores)`.
  `get_shot_allocation(n_total_shots, n_probes)` currently allocates `min_shots_per_probe` to each
  probe then distributes the remainder evenly (an inline comment notes it does not yet use
  probe-specific importance).

- **`_multi_fidelity_handler.py`**: `_MultiFidelityHandler` — see §12.2 for why it is
  **functionally disconnected** from the actual `.compress()` call path in the standard
  construction flow.

---

## 9. `policies/` — Multi-Fidelity Weight Policies

```python
@dataclass(frozen=True)
class PolicyInput:
    energies: dict[str, float]
    kappas: dict[str, float]
    iteration: int
    total_budget: int
    best_energy: float
    extra: dict[str, Any] = field(default_factory=dict)
    # properties: strategy_names (sorted keys of energies), progress (min(1.0, iteration/total_budget), 0.5 if total_budget<=0)

@dataclass(frozen=True)
class PolicyOutput:
    weights: dict[str, float]
    diagnostics: dict[str, float]
    def weights_tuple(self, order=None) -> tuple[float, ...]: ...   # default order ["svd","parity","direct"]

@runtime_checkable
class WeightPolicy(Protocol):
    def update(self, inp: PolicyInput) -> PolicyOutput: ...
    def reset(self) -> None: ...
```

### 9.1 `CSSWeightPolicy` (the policy `AdaptiveMultiFidelityCompression` actually uses)

Implements `CSS_i = CQS_i^(1-EES) · VRS_i^EES · BDS_i^λ_bds · exp(λ·1[LSS < τ]·(1-CQS_i))`, then
softmax weights `α_i = exp(CSS_i/τ) / Σ_j exp(CSS_j/τ)`. References "Section 6 of the
adaptive_compression_theory document."

```python
@dataclass
class CSSWeightPolicy:
    tau_css: float = 1.0; tau_lss: float = 1.0; lambda_lss: float = 1.0; lambda_bds: float = 1.0
    weight_bounds: tuple[float, float] = (0.05, 0.8)
    enable_bds: bool = False; enable_lss: bool = False; enable_stagnation: bool = False
    scorers: list[DiagnosticScorer] | None = None       # auto-built if None
    modifiers: list[WeightModifier] | None = None        # auto-built if None
    vrs_warmup: int = 15; vrs_cap: float = 5.0; ema_alpha: float = 0.3

    def update(self, inp: PolicyInput) -> PolicyOutput: ...
    def reset(self) -> None: ...
    @classmethod
    def from_legacy_params(cls, *, initial_weights=(0.5,0.3,0.2), weight_bounds=(0.05,0.8),
                            tau_css=1.0, lambda_lss=1.0, tau_lss=1.0, vrs_cap=5.0, ema_alpha=0.3,
                            warmup_iterations=15, enable_bias_detection=False,
                            enable_dynamic_lss=False, enable_stagnation_detection=False,
                            **kwargs) -> "CSSWeightPolicy": ...
```

- `_build_default_scorers()`: always `[CQSScorer(), VRSScorer(warmup=vrs_warmup, cap=vrs_cap),
  EESScorer(steepness=5.0)]`; conditionally appends `BDSScorer(warmup=5, threshold=0.2)` if
  `enable_bds`, `LSSScorer(window_size=10)` if `enable_lss`.
- `_build_default_modifiers()`: always `[EMASmoothing(alpha=ema_alpha)]`; conditionally appends
  `StagnationShift(threshold=0.01, adaptation_rate=0.3)` if `enable_stagnation`.
- `update(inp)`: run all scorers → merge into a `scores` dict → `_compute_css(inp, scores)` →
  `_softmax_weights(css)` → apply each modifier in sequence → attach `css_{name}` entries to
  diagnostics.
- `_compute_css`: per strategy, `cqs = clip(scores["cqs_{name}"], 1e-10, 1.0)`,
  `vrs = max(scores["vrs_{name}"], 1e-10)`, `bds = clip(scores["bds_{name}"], 1e-10, 1.0)` (defaults
  to 1.0 if the BDS scorer isn't enabled); `css = cqs**(1-ees) · vrs**ees · bds**lambda_bds ·
  exp(lambda_lss·rugged·(1-cqs))` where `rugged = 1.0 if lss < tau_lss else 0.0`.
- `_softmax_weights`: numerically-stable softmax at temperature `tau_css`, then clamps to
  `weight_bounds` and renormalizes.
- `from_legacy_params`: backward-compatibility factory. **`initial_weights` and `**kwargs` are
  explicitly ignored** ("handled by compression class" — see §8.2).

### 9.2 `FixedWeightPolicy`

Constant weights regardless of diagnostics — for baselines/ablations.

```python
@dataclass
class FixedWeightPolicy:
    weights: dict[str, float] = field(default_factory=lambda: {"svd": 0.5, "parity": 0.3, "direct": 0.2})
    def update(self, inp) -> PolicyOutput: ...    # ignores inp, returns weights.copy()
    def reset(self) -> None: ...                   # no-op
    @classmethod
    def uniform(cls, strategies=None) -> "FixedWeightPolicy": ...
    @classmethod
    def svd_only(cls) -> "FixedWeightPolicy": ...
    @classmethod
    def direct_only(cls) -> "FixedWeightPolicy": ...
    @classmethod
    def parity_only(cls) -> "FixedWeightPolicy": ...
```

`__post_init__` normalizes weights to sum to 1.0 (tolerance `1e-6`) if not already.

### 9.3 `modifiers.py`

```python
@runtime_checkable
class WeightModifier(Protocol):
    def apply(self, weights, inp, scores) -> dict[str, float]: ...
    def reset(self) -> None: ...

@dataclass
class EMASmoothing:
    alpha: float = 0.3
    # apply(): w_new = alpha*w_computed + (1-alpha)*w_previous, renormalized;
    #          first call returns weights unchanged and stores them as "previous"

@dataclass
class StagnationShift:
    threshold: float = 0.01
    adaptation_rate: float = 0.3
    exploration_weights: dict[str, float] = field(default_factory=lambda: {"svd": 0.7, "parity": 0.2, "direct": 0.1})
    window_size: int = 10
    min_iterations: int = 15
```

`StagnationShift.apply`: only acts after `min_iterations` and while `ees < 0.5` (exploitation
phase); computes an Energy Improvement Rate over `window_size`
(`(e_old - e_new)/|e_old|`, or the raw difference if `|e_old| < 1e-10`; returns `1.0` if history is
insufficient); if the EIR is below `threshold` (stagnating), blends current weights toward
`exploration_weights` by `adaptation_rate`, renormalized.

---

## 10. `scorers/` — Diagnostic Scorers

```python
@runtime_checkable
class DiagnosticScorer(Protocol):
    def compute(self, inp: PolicyInput) -> dict[str, float]: ...
    def reset(self) -> None: ...
```

Scorers can be stateless or stateful (tracking rolling history); they are composable — inject a
custom list into `CSSWeightPolicy(scorers=[...])`.

| Scorer | Fields | Formula / behavior |
|---|---|---|
| `CQSScorer` | *(none)* | `{"cqs_{name}": 1 - kappa for name, kappa in inp.kappas.items()}`. Stateless. Ref: Eq. 6.7. |
| `VRSScorer` | `warmup=15, cap=5.0, window_size=10, default_vrs={"svd":2.0,"parity":1.1,"direct":1.0}` | Tracks per-strategy energy history; returns `default_vrs` until `direct`'s history reaches `warmup`; then `vrs = min(var_direct/max(var_i, 1e-10), cap)` per strategy (`direct` itself is always 1.0), with rolling variance over `window_size`. Ref: Eq. 6.8. |
| `BDSScorer` | `warmup=5, threshold=0.2, window_size=10` | Returns 1.0 (no bias) during warmup; else `scale = max(threshold·|mean(direct_recent)|, 1e-10)`, `bds = clip(1 - |mean_dev|/scale, 0, 1)` per strategy (`direct` always 1.0). Useful "for irregular topologies (e.g. Heavy-Hex) where SVD can capture variance well but introduce systematic bias." |
| `EESScorer` | `steepness=5.0, use_energy_progress=False` | Sigmoid of budget progress (or, if `use_energy_progress`, of energy-gap-based progress) at the given `steepness`. Returns `{"ees": 0.5}` if `total_budget <= 0`. Ref: Eq. 6.11. |
| `LSSScorer` | `window_size=10, default_lss=1.0` | Returns `default_lss` until ≥3 samples of history; else fits a linear trend (`np.polyfit`) over the window and computes `LSS = |slope·n| / (residual_std + eps)`. Ref: Prop. 6.7. |

---

## 11. `systems/` — Problem Encodings

```python
class SystemDefinition(ABC):
    n_qubits: int              # abstract property
    edges: list                # abstract property
    def effective_size(self) -> int: ...                          # abstract
    def feature_map(self, bitstring) -> NDArray[np.float64]: ...  # abstract
    def hamiltonian_coefficient_vector(self) -> NDArray[np.float64]: ...  # abstract
    def get_hamiltonian(self) -> SparsePauliOp: ...               # abstract
    def compute_energy(self, bitstring) -> float: ...             # concrete: dot(feature_map, coeff_vector)
    def build_feature_matrix(self, counts: dict[str, int]) -> tuple[NDArray, NDArray, NDArray]: ...  # concrete
```

| System | Constructor | Notes |
|---|---|---|
| `MaxCutSystem` | `(n_qubits, edges)` | `H = Σ w_ij·(1 - Z_iZ_j)/2`. Feature map `φ(x) = [1, s_0,...,s_{n-1}, s_i·s_j per edge]` with `s_i = 1-2x_i`; coefficient vector `c = [-0.5·Σw, 0,...,0, 0.5·w_01,...]`. Edges are normalized to `(min(i,j), max(i,j), weight)` triples. `effective_size() = 1 + n_qubits + n_edges`. `cut_value(bitstring)` returns total crossing-edge weight. **Correctness note preserved from source**: the ZZ coefficient must be `+0.5·w` (not `-0.5·w`) — an earlier implementation used the wrong sign and caused the optimizer to find *minimum* cuts instead of maximum cuts. |
| `MISSystem` | `(n_qubits, edges, penalty=2.0)` | `H = -Σx_v + p·Σ_{(i,j)}x_i·x_j` (penalty `p` should be >1). In spin representation: `H = const + Σ(0.5 - 0.25·p·degree(v))·s_v + 0.25·p·Σs_i·s_j`; the constant term is set to 0 per `hgle_qaoa` convention. `is_independent_set(bitstring)`, `set_size(bitstring)` helpers. |
| `LABSSystem` | `(n)` | Requires up to 4-body ZZZZ interactions; raises `ValueError` if `n < 2`. Builds `_hamiltonian` via `utils.labs.labs_hamiltonian(n)`, extracts `(interactions, coefficients)` via `extract_higher_order_structure(max_locality=4)`. `feature_map(bitstring)`: `φ_α(x) = ∏_{i∈α} s_i`. `evaluate_bitstring(bitstring) -> {energy, merit_factor, sequence}`. `get_interaction_counts()` breaks down interactions by locality (1- through 4-body). |
| `MarketSplitSystem` | `(values, normalize=True)` | Pure 2-local Ising: `H = (Σ v_i Z_i)² = Σ_{i,j} v_i v_j Z_iZ_j`; raises `ValueError` if `n < 2`. Single-qubit coefficients are all 0 (no linear terms); pair coefficients are `2·v_i·v_j` (optionally normalized). `effective_size() = n + n(n-1)/2`. `evaluate_bitstring(bitstring) -> {imbalance, signed_imbalance, sum_s, sum_s_bar, energy, assignment, subset_s, subset_s_bar}`. Properties `total_value`, `target_sum` (half of total). |

---

## 12. Known Sharp Edges & Construction-Path-Dependent Behavior

These are real behaviors confirmed by reading the source in full, not hypothetical edge cases —
important to document explicitly so future extension work doesn't assume incorrect wiring.

### 12.1 `HGLEConfig.multi_fidelity` alone does not activate a strategy pipeline

`HGLESampler._build_pipeline()` only builds a `_StrategyPipeline` when
`any([config.warmstart, config.layer_collapse, config.surrogate, config.adaptive_shots])` is true —
`config.multi_fidelity` is excluded from that check, even though `_StrategyPipeline._discover_handlers`
iterates over all five config fields including `multi_fidelity`.

**Practical implication**: setting only `HGLEConfig(multi_fidelity=AdaptiveMultiFidelityConfig())`
and nothing else will **not** cause a `_MultiFidelityHandler` to be built. The supported usage
pattern is to construct `AdaptiveMultiFidelityCompression(...)` directly and pass it as
`HGLESampler(..., strategy=AdaptiveMultiFidelityCompression(...))` — exactly what `AdaptiveHGLE`
does internally when `use_multi_fidelity=True`.

### 12.2 `_MultiFidelityHandler` is functionally disconnected from the active compress() path

Even in cases where a `_StrategyPipeline` *is* built (because some other field like `warmstart` is
also set) and a `_MultiFidelityHandler` is discovered, that handler constructs its **own separate**
`AdaptiveMultiFidelityCompression` instance from its config — a different object from whatever
`strategy` was passed to `HGLESampler.__init__`. `_StrategyPipeline.compress()` always delegates to
`self._compression` (the constructor-supplied strategy), never to the handler's internal instance.
The handler's `set_context()` calls populate `ctx.extra` for informational/handler-chaining
purposes only; they do not feed into the actual energy computation unless the two objects happen
to be the same reference, which doesn't happen through any construction path observed in
`sampler.py` or `adaptive.py`.

**Conclusion**: treat `AdaptiveMultiFidelityCompression` as a standalone `strategy=` argument, not
as a fully-wired composable pipeline member, until/unless this wiring is revisited.

### 12.3 `tau_boltzmann` default differs by construction path

`AdaptiveMultiFidelityCompression.tau_boltzmann` field default is `0.0` (count-proportional
weighting for its internal `ParityBasisCompression`/`DirectCompression`). But
`AdaptiveMultiFidelityConfig.tau_boltzmann` (the config dataclass) defaults to `1.0`
(Boltzmann-weighted), and `AdaptiveHGLE`'s `_standard_config`/`_tuned_config`/`_aggressive_config`
always explicitly forward `mf_config.tau_boltzmann` when building the compression object.

**Practical implication**: `AdaptiveHGLE(use_multi_fidelity=True)` gets Boltzmann weighting
(`τ=1.0`) by default; a bare `AdaptiveMultiFidelityCompression()` constructed directly gets
count-proportional weighting (`τ=0.0`) by default. This is a genuine, user-visible behavioral
difference depending on how the object was built — not a bug, but worth knowing before comparing
results across the two construction paths.

### 12.4 Two coexisting multi-fidelity diagnostic APIs

`diagnostics_multi_fidelity.py` (function-based, 885 lines, partially re-exported at the top
level) and `scorers/` + `policies/` (class-based, fully re-exported, and what
`AdaptiveMultiFidelityCompression` actually uses via `CSSWeightPolicy`) implement equivalent
CQS/VRS/BDS/EES/LSS/CSS math through very different structures (pure functions with explicit
history parameters vs. stateful scorer/modifier objects with internal history). Treat the
class-based system as the current, actively-used implementation; the function-based module is a
legacy/parallel surface.

### 12.5 `utils` is not re-exported at the top-level package namespace

Unlike `systems`, `policies`, `scorers`, and `strategies` — all fully re-exported through
`qiskit_addon_hgle/__init__.py` — the `utils` subpackage (`graphs.py`, `labs.py`,
`market_split.py`) must be imported explicitly as `from qiskit_addon_hgle.utils import ...`. This
is intentional and consistent (confirmed by `sampler.py`'s own docstring example and by
`systems/labs.py`/`systems/market_split.py` importing from `..utils.labs`/`..utils.market_split`
rather than the top-level package).

---

## 13. Public API (`__init__.py`)

`__version__ = "0.1.0"`. The module docstring restates the 4-layer architecture. `__all__` is
grouped as follows (grouping/comments preserved from source):

- **Linear algebra utilities**: `safe_svd`, `get_svd_backend`, `is_gpu_available`
- **Layer 1 — Compression**: `compress_feature_matrix`, `compute_leverage_scores`,
  `compute_effective_rank`, `compute_kappa_r`, `hgle_energy_estimate`, `CompressionResult`
- **Layer 1 — Features (Ising/2-local)**: `build_ising_features`,
  `build_ising_features_with_counts`, `extract_ising_structure`, `compute_ising_energy`
- **Layer 1 — Features (higher-order/k-local)**: `build_higher_order_features`,
  `build_higher_order_features_with_counts`, `extract_higher_order_structure`,
  `compute_higher_order_energy`, `get_hamiltonian_locality`, `is_ising_hamiltonian`
- **Layer 1 — Diagnostics**: `compute_eds`, `compute_scs`, `compute_wcs`, `compute_sss`,
  `compute_hes`, `HESDiagnostics`
- **Layer 2**: `HGLESampler`, `HGLEConfig`, `HGLEEvaluation`
- **Layer 3**: `AdaptiveHGLE`, `AdaptiveConfig`
- **Layer 4**: `HGLE`, `HGLEResult`
- **Trust-region optimizer**: `HGLETrustRegion`, `TrustRegionConfig`, `TrustRegionResult`
- **DFO trust-region optimizer**: `DFOTrustRegion`, `DFOConfig` (note: `DFOParams`, `DFOResult`,
  `dfo_tr`, `quad_frob`, `trust_sub` themselves are **not** re-exported at the top level — only via
  `qiskit_addon_hgle.optimizers`)
- **Compression strategies**: `CompressionStrategy`, `LeverageCompression`,
  `AdaptiveRankCompression`, `CachedCompression`, `ParityBasisCompression`, `DirectCompression`,
  `AdaptiveMultiFidelityCompression`
- **Strategy configuration classes**: `WarmstartConfig`, `LayerCollapseConfig`, `SurrogateConfig`,
  `AdaptiveShotsConfig`, `AdaptiveMultiFidelityConfig`
- **Multi-fidelity diagnostics** (legacy, function-based): `MultiFidelityDiagnostics`,
  `compute_cqs`, `compute_vrs`, `compute_lss`, `compute_ees`, `compute_css`,
  `compute_weights_from_css`, `compute_multi_fidelity_diagnostics` (many other functions in
  `diagnostics_multi_fidelity.py` — `estimate_variance_bootstrap`, `estimate_variance_rolling`,
  `compute_gai`, `compute_mean_gai`, `compute_energy_improvement_rate`,
  `compute_stagnation_indicator`, `apply_stagnation_shift`, `compute_lss_from_energy_history`,
  `compute_bds`, `compute_bds_rolling`, `compute_css_with_bds` — are **not** re-exported and are
  only reachable via `qiskit_addon_hgle.diagnostics_multi_fidelity` directly)
- **Weight policies**: `WeightPolicy`, `PolicyInput`, `PolicyOutput`, `CSSWeightPolicy`,
  `FixedWeightPolicy` (note: `WeightModifier`, `EMASmoothing`, `StagnationShift` from
  `policies/modifiers.py` are **not** re-exported anywhere above `qiskit_addon_hgle.policies.modifiers`)
- **Diagnostic scorers**: `DiagnosticScorer`, `CQSScorer`, `VRSScorer`, `BDSScorer`, `EESScorer`,
  `LSSScorer`
- **Problem-specific systems**: `SystemDefinition`, `MaxCutSystem`, `MISSystem`, `LABSSystem`,
  `MarketSplitSystem`
- **Transpilation utilities**: `HAS_QOPT_BEST_PRACTICES`, `HAS_ANNOTATED_ANSATZ`,
  `HAS_TRANSPILATION_PASSES`, `TranspilationConfig`, `create_qaoa_ansatz`, `create_pass_manager`,
  `transpile_qaoa_circuit`, `get_optimization_status`

`qiskit_addon_hgle.utils` is intentionally excluded from this list — see §12.5.

---

## 14. Transpilation (`transpilation.py`)

Optional integration with `qopt-best-practices` (the `qopt` extra) for hardware-aware QAOA circuit
construction and transpilation.

```python
HAS_QOPT_BEST_PRACTICES: bool          # base qopt_best_practices import
HAS_ANNOTATED_ANSATZ: bool             # qopt_best_practices.circuit_library.annotated_qaoa_ansatz
HAS_TRANSPILATION_PASSES: bool         # qopt_best_practices.transpilation.* pass classes

@dataclass
class TranspilationConfig:
    optimization_level: int = 3
    use_qopt_best_practices: bool = True
    basis_gates: list[str] | None = None    # defaults to ["x","cx","sx","rz","id"] in __post_init__
    swap_strategy: str | None = "line"

def create_qaoa_ansatz(cost_operator, reps=1, optimize=True, measure=True) -> QuantumCircuit: ...
def create_pass_manager(backend=None, num_qubits=None, config=None) -> PassManager: ...
def transpile_qaoa_circuit(circuit, backend=None, config=None) -> QuantumCircuit: ...
def get_optimization_status() -> dict[str, bool]: ...
```

- `create_qaoa_ansatz` uses `annotated_qaoa_ansatz` when `optimize and HAS_ANNOTATED_ANSATZ`, else
  falls back to Qiskit's standard `qaoa_ansatz`; appends `measure_all()` if `measure=True`.
- `create_pass_manager` infers `num_qubits` from the backend if not given, builds a base
  `PassManager` via `generate_preset_pass_manager`, and adds qopt-specific passes
  (`_add_qopt_passes`) only if `config.use_qopt_best_practices and HAS_TRANSPILATION_PASSES and
  num_qubits is not None and num_qubits > 3 and SwapStrategy is not None`.
- `_add_qopt_passes` builds a `SwapStrategy.from_line(...)` for `swap_strategy in {"line","ring"}`
  (returns `pm` unchanged for any other value), then a `pre_init` pass manager
  (`AnnotatedPrepareCostLayer` → `AnnotatedCommuting2qGateRouter(swap_strategy, edge_coloring)` →
  `AnnotatedSwapToFinalMapping` → `SynthesizeAndSimplifyCostLayer(basis_gates=...)` →
  `UnrollBoxes`) and a `post_init` pass manager (`UnrollCustomDefinitions` → `BasisTranslator`,
  `min_qubits=3`) if the standard equivalence library import succeeded.

---

## 15. `utils/` — Graph, LABS, and Market-Split Helpers

Not re-exported at the top level (§12.5); import as `qiskit_addon_hgle.utils.<module>`.

- **`graphs.py`**: `maxcut_operator(edges, n_qubits=None)` (raises `ValueError` on empty edges;
  accepts unweighted or weighted tuples; builds `H = -0.5Σw + 0.5Σw_ij·Z_iZ_j`);
  `graph_to_ising_operator(edges, local_fields=None, n_qubits=None)` (general
  `H = Σh_i·Z_i + ΣJ_ij·Z_iZ_j`; raises `ValueError` if both `edges` and `local_fields` are absent).
- **`labs.py`**: `labs_autocorrelation(sequence, k)`, `labs_energy(sequence)` (`Σ_k C_k²`),
  `labs_merit_factor(sequence)` (`n²/(2E)`; asymptotic upper bound conjectured ~12.32),
  `build_labs_interactions(n)`, `labs_hamiltonian(n)` (expands `C_k² = Σ_{i,j} s_i s_{i+k} s_j
  s_{j+k}` via a `Counter` over the 4 involved indices, keeping only odd-multiplicity indices since
  `s²=1`/`Z²=I`, producing a mix of constant/2-body/3-body/4-body terms depending on index overlap),
  `labs_interaction_count(n)`, `bitstring_to_sequence`/`sequence_to_bitstring` (Qiskit
  bit-order convention), `brute_force_labs(n)` (exhaustive `O(2^n)`, practical only for `n <= 20`).
- **`market_split.py`**: `market_split_hamiltonian(values, normalize=True)` (raises `ValueError` if
  `n < 2`; includes the constant term `Σv_i²` and ZZ terms `2·v_i·v_j` for `i<j`, dropping terms
  with `|coeff| <= 1e-12`), `market_split_imbalance`, `market_split_energy`,
  `market_split_subset_sums`, `brute_force_market_split(values)` (raises `ValueError` if `n > 25`),
  `bitstring_to_assignment`, `generate_random_values`.

---

## 16. Dependencies (`pyproject.toml`)

```toml
[build-system]
requires = ["hatchling>=1.27.0"]

[project]
dependencies = [
    "qiskit>=1.2,<3",
    "qiskit-algorithms>=0.3.0",
    "numpy>=1.26",
    "scipy>=1.13",
    "pandas>=2.3.3",
]

[project.optional-dependencies]
runtime   = ["qiskit-ibm-runtime>=0.20.0"]
aer       = ["qiskit-aer>=0.14.0"]
gpu       = ["torch>=2.0"]
qopt      = ["qopt-best-practices @ git+..."]
surrogate = ["scikit-learn>=1.3.0"]
dev       = ["qiskit-addon-hgle[test,lint,surrogate]"]
test      = ["pytest>=8.0", "pytest-cov>=5.0", "qiskit-aer>=0.14.0"]
lint      = ["ruff>=0.5.0", "mypy>=1.10"]
docs      = ["qiskit-sphinx-theme~=2.0.0", "sphinx>=7.0"]

[tool.coverage.report]
fail_under = 90

[tool.ruff]
line-length = 100
target-version = "py310"
```

No `tox.ini` exists in this package — `uv` is the dev workflow (`uv sync --all-extras`,
`uv run pytest tests/`, `uv run ruff check`, `uv run mypy`).

---

## 17. Summary Tables

### 17.1 Architecture layers

| Layer | Module(s) | Responsibility |
|---|---|---|
| 1 | `compression.py`, `features.py`, `features_higher_order.py`, `diagnostics.py`, `diagnostics_multi_fidelity.py`, `linalg.py` | Stateless primitives |
| 2 | `sampler.py` | Stateful compression wrapper around a `BaseSamplerV2` |
| 3 | `adaptive.py` | Self-tuning via HES pilot diagnostics |
| 4 | `hgle.py` | `MinimumEigensolver`-style top-level interface |
| — | `trust_region.py`, `dfo_trust_region.py`, `optimizers/dfo/*` | Purpose-built and vendored trust-region optimizers |
| — | `strategies/*` | Pluggable compression math + composable cross-cutting behavior |
| — | `systems/*` | Problem encodings (MaxCut, MIS, LABS, Market Split) |
| — | `policies/*`, `scorers/*` | Multi-fidelity weight adaptation |
| — | `transpilation.py` | Optional hardware-aware transpilation |
| — | `utils/*` | Graph/LABS/market-split helper functions (not top-level re-exported) |

### 17.2 Extension points

See §1.4.

### 17.3 Known sharp edges

See §12.

---

*End of design document. This document should be kept in sync with source; when in doubt, prefer
reading `qiskit_addon_hgle/` directly over this document — see the root `CLAUDE.md`'s note on
this file.*
