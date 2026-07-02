# diagnostics.py (Layer 1)

**File:** `qiskit_addon_hgle/diagnostics.py`

HES (HGLE Effectiveness Score) diagnostic functions for predicting HGLE performance.

## Overview

HES is a composite diagnostic score that predicts how well HGLE will perform on a given problem instance. It combines four component scores using a weighted geometric mean.

## Main Function: `compute_hes()`

```python
def compute_hes(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    counts: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    *,
    tau: float = 1.0,
    rank: int | None = None,
    n_bootstrap: int = 10,
    seed: int = 42,
    weights_eds: float = 1.5,
    weights_scs: float = 1.5,
    weights_wcs: float = 1.0,
    weights_sss: float = 1.0,
) -> HESDiagnostics
```

### Algorithm

```
1. Compute component scores:
   EDS = compute_eds(energies, counts)
   SCS = compute_scs(A, target_rank=rank)
   WCS = compute_wcs(energies, counts, tau)
   SSS = compute_sss(A, energies, rank=rank, n_bootstrap=n_bootstrap)

2. Weighted geometric mean:
   log_hes = (w_eds*log(EDS) + w_scs*log(SCS) + 
              w_wcs*log(WCS) + w_sss*log(SSS)) / total_weight
   HES = exp(log_hes)

3. Return HESDiagnostics(eds, scs, wcs, sss, hes)
```

### Call Graph

```
compute_hes(A, energies, counts, coefficients)
    │
    ├─► compute_eds(energies, counts)
    │   └─► Energy Discriminability Score
    │
    ├─► compute_scs(A, target_rank)
    │   ├─► safe_svd(A)
    │   └─► Spectral Compressibility Score
    │
    ├─► compute_wcs(energies, counts, tau)
    │   ├─► _scaled_softmax(energies, tau)
    │   └─► Weight Concentration Score
    │
    ├─► compute_sss(A, energies, rank, n_bootstrap)
    │   ├─► safe_svd(A)  [reference]
    │   ├─► safe_svd(A_bootstrap)  [n_bootstrap times]
    │   └─► Subspace Stability Score
    │
    └─► Return HESDiagnostics
```

## Component Scores

### EDS - Energy Discriminability Score

```python
def compute_eds(
    energies: NDArray[np.float64],
    counts: NDArray[np.float64] | None = None,
    delta_ref: float = 4.0,
) -> float
```

**Measures:** How well-separated are the energy values?

**Formula:**
```
δ_norm = (E_max - E_min) / E_std
EDS = 1 - exp(-δ_norm² / (2 * δ_ref²))
```

**Interpretation:**
- High EDS: Wide energy spread → τ-weighting can distinguish good/bad samples
- Low EDS: Narrow spread → All samples look similar

---

### SCS - Spectral Compressibility Score

```python
def compute_scs(
    A: NDArray[np.float64],
    *,
    target_rank: int | None = None,
) -> float
```

**Measures:** How well can A be approximated by a low-rank matrix?

**Formula (using participation ratio):**
```
r_eff = (Σσ²)² / Σσ⁴
SCS = 1 - r_eff / d
```

**Interpretation:**
- High SCS: Effective rank << full rank → Compression loses little info
- Low SCS: Effective rank ≈ full rank → Compression is lossy

---

### WCS - Weight Concentration Score

```python
def compute_wcs(
    energies: NDArray[np.float64],
    counts: NDArray[np.float64],
    tau: float = 1.0,
) -> float
```

**Measures:** Is the Boltzmann weighting useful?

**Formula:**
```
weights = softmax(-τ * energies)
n_eff = 1 / Σ weights²
WCS = 4 * (n_eff/N) * (1 - n_eff/N)  # Parabola peaking at 0.5
```

**Interpretation:**
- High WCS: n_eff/N ≈ 0.5 → Good balance of concentration
- Low WCS: Either all weights equal (no discrimination) or one sample dominates

---

### SSS - Subspace Stability Score

```python
def compute_sss(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    *,
    n_bootstrap: int = 10,
    rank: int | None = None,
    seed: int = 42,
) -> float
```

**Measures:** How stable is the principal subspace under resampling?

**Algorithm:**
```
1. Compute reference subspace: V_r from SVD(A)
2. For each bootstrap:
   - Resample rows with replacement
   - Compute V_r_boot from SVD(A_boot)
   - Distance = ‖P_V - P_V_boot‖_F / √(2*rank)
3. SSS = 1 - mean(distances)
```

**Interpretation:**
- High SSS: Subspace is robust → Compression is reliable
- Low SSS: Subspace is sensitive to samples → Compression may be unstable

## HES Regime Interpretation

| HES Range | Regime | Recommendation |
|-----------|--------|----------------|
| ≥ 0.6 | `standard` | Proceed with default settings |
| [0.4, 0.6) | `tuned` | HGLE viable but not ideal |
| [0.2, 0.4) | `aggressive` | Limited benefit expected |
| < 0.2 | `alternative` | Do not use HGLE |

## Data Class: HESDiagnostics

```python
@dataclass(frozen=True)
class HESDiagnostics:
    eds: float  # Energy Discriminability Score
    scs: float  # Spectral Compressibility Score
    wcs: float  # Weight Concentration Score
    sss: float  # Subspace Stability Score
    hes: float  # Composite HES score

    @property
    def bottleneck(self) -> str:
        """Returns the lowest-scoring component."""
    
    @property
    def regime(self) -> str:
        """Returns 'standard', 'tuned', 'aggressive', or 'alternative'."""
```

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| [linalg.py](./linalg.md) | `safe_svd` | Robust SVD for SCS and SSS |

## Usage Example

```python
from qiskit_addon_hgle import compute_hes

diag = compute_hes(A, energies, counts, coefficients, tau=1.0)

print(f"HES: {diag.hes:.3f}")
print(f"Regime: {diag.regime}")
print(f"Bottleneck: {diag.bottleneck}")
print(f"Components: EDS={diag.eds:.2f}, SCS={diag.scs:.2f}, WCS={diag.wcs:.2f}, SSS={diag.sss:.2f}")
```

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md), [AdaptiveHGLE](./layer3_adaptive.md)
- **Calls:** [linalg.py](./linalg.md)
- **Parent:** [Architecture Overview](./README.md)
