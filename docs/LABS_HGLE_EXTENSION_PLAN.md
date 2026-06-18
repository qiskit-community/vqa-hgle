# HGLE Extension Plan for LABS Problem

## 1. LABS Problem Overview

### 1.1 Problem Definition

The **Low Autocorrelation Binary Sequences (LABS)** problem seeks a binary sequence 
$s = (s_0, s_1, \ldots, s_{n-1})$ with $s_i \in \{-1, +1\}$ that minimizes the energy:

$$E(s) = \sum_{k=1}^{n-1} C_k^2$$

where the autocorrelation at lag $k$ is:

$$C_k = \sum_{i=0}^{n-1-k} s_i \cdot s_{i+k}$$

### 1.2 Expanded Form

Expanding $C_k^2$:

$$C_k^2 = \left(\sum_{i=0}^{n-1-k} s_i s_{i+k}\right)^2 = \sum_{i,j} s_i s_{i+k} s_j s_{j+k}$$

This gives **4-body interactions** when $i \neq j$:

$$E(s) = \sum_k \sum_{i \neq j} s_i s_{i+k} s_j s_{j+k} + \sum_k \sum_i s_i^2 s_{i+k}^2$$

Since $s_i^2 = 1$, the diagonal terms contribute a constant.

### 1.3 Quantum Hamiltonian

In the computational basis with $s_i = 1 - 2x_i$ (spin encoding):

$$H_{LABS} = \sum_k \sum_{i < j} J_{ijkl} Z_i Z_{i+k} Z_j Z_{j+k} + \text{lower-order terms}$$

**Key observation**: LABS requires **4-local (ZZZZ) interactions**, not just 2-local (ZZ).

---

## 2. Current HGLE Architecture Analysis

### 2.1 Current Feature Structure

The current HGLE implementation uses an Ising feature map:

```
φ(x) = [1, Z_0, Z_1, ..., Z_{n-1}, Z_i Z_j for each edge]
```

**Dimension**: $1 + n + |E|$ where $|E|$ is the number of 2-body interactions.

### 2.2 Current Limitations

| Component | Current Support | LABS Requirement |
|-----------|----------------|------------------|
| `features.py` | Z, ZZ terms | Z, ZZ, ZZZZ terms |
| `extract_ising_structure()` | 2-body max | 4-body |
| `build_ising_features()` | 2-body products | 4-body products |
| `SystemDefinition` | 2-body coefficients | 4-body coefficients |

### 2.3 Code Locations Requiring Changes

1. **`qiskit_addon_hgle/features.py`**
   - `extract_ising_structure()` - currently rejects >2-body terms
   - `build_ising_features()` - only computes 2-body products
   - `compute_ising_energy()` - only handles 2-body

2. **`qiskit_addon_hgle/systems/base.py`**
   - `SystemDefinition.feature_map()` - needs 4-body extension
   - `SystemDefinition.hamiltonian_coefficient_vector()` - needs 4-body coefficients

3. **`qiskit_addon_hgle/compression.py`**
   - Should work unchanged (operates on generic feature matrices)

4. **`qiskit_addon_hgle/diagnostics.py`**
   - Should work unchanged (operates on generic feature matrices)

---

## 3. Proposed Extension Design

### 3.1 Generalized Feature Map

Extend the feature map to support k-local interactions:

```
φ(x) = [1,                           # constant (0-body)
        Z_0, Z_1, ..., Z_{n-1},      # 1-body
        Z_i Z_j for (i,j),           # 2-body  
        Z_i Z_j Z_k Z_l for (i,j,k,l)] # 4-body
```

**Dimension for LABS**: $1 + n + n_2 + n_4$ where:
- $n_2$ = number of 2-body terms
- $n_4$ = number of 4-body terms (can be $O(n^2)$ for LABS, not $O(n^4)$ due to structure)

### 3.2 LABS-Specific Structure

For LABS, the 4-body terms have a specific pattern:
- $(i, i+k, j, j+k)$ for each lag $k$ and pairs $i < j$

This gives $O(n^2)$ 4-body terms, not the worst-case $O(n^4)$.

### 3.3 New Module Structure

```
qiskit_addon_hgle/
├── features.py              # Extend for k-local
├── features_higher_order.py # New: 4-body specific functions
├── systems/
│   ├── base.py             # Extend protocol
│   ├── maxcut.py           # Unchanged
│   ├── mis.py              # Unchanged
│   └── labs.py             # New: LABSSystem class
└── utils/
    └── labs.py             # New: LABS Hamiltonian construction
```

---

## 4. Implementation Plan

### Phase 1: Core Feature Extension (Priority: High)

**Task 1.1**: Extend `extract_ising_structure()` to handle 4-body terms

```python
def extract_higher_order_structure(
    operator: SparsePauliOp,
    max_locality: int = 4,
) -> tuple[
    list[tuple[int, ...]],      # k-body interaction indices
    NDArray[np.float64],         # coefficients
]:
    """Extract structure for Hamiltonians up to max_locality."""
```

**Task 1.2**: Create `build_higher_order_features()`

```python
def build_higher_order_features(
    counts: dict[str, int],
    interactions: list[tuple[int, ...]],  # [(i,), (i,j), (i,j,k,l), ...]
    coefficients: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build feature matrix for arbitrary k-local interactions."""
```

**Task 1.3**: Update `compute_ising_energy()` to `compute_higher_order_energy()`

### Phase 2: LABS System Definition (Priority: High)

**Task 2.1**: Create `LABSSystem` class

```python
class LABSSystem(SystemDefinition):
    """LABS problem system definition.
    
    Attributes:
        n: Sequence length
        interactions: List of 4-body tuples (i, i+k, j, j+k)
    """
    
    def __init__(self, n: int):
        self._n = n
        self._interactions = self._build_labs_interactions()
    
    def _build_labs_interactions(self) -> list[tuple[int, int, int, int]]:
        """Build the (i, i+k, j, j+k) interaction pattern."""
        interactions = []
        for k in range(1, self._n):
            for i in range(self._n - k):
                for j in range(i + 1, self._n - k):
                    interactions.append((i, i+k, j, j+k))
        return interactions
    
    def feature_map(self, bitstring: str) -> NDArray[np.float64]:
        """Compute LABS feature vector including 4-body terms."""
        ...
    
    def hamiltonian_coefficient_vector(self) -> NDArray[np.float64]:
        """Return LABS coefficient vector."""
        # All 4-body coefficients are 1.0 (from C_k^2 expansion)
        ...
```

**Task 2.2**: Create LABS Hamiltonian builder

```python
def labs_hamiltonian(n: int) -> SparsePauliOp:
    """Construct the LABS Hamiltonian for sequence length n."""
```

### Phase 3: Integration & Testing (Priority: Medium)

**Task 3.1**: Update `HGLESampler` to auto-detect Hamiltonian locality

**Task 3.2**: Create LABS-specific tests
- Unit tests for feature extraction
- End-to-end tests for small LABS instances (n=5, 6, 7)
- Validation against known LABS optima

**Task 3.3**: Performance benchmarking
- Feature matrix size scaling
- SVD compression effectiveness for 4-body

### Phase 4: Documentation & Examples (Priority: Low)

**Task 4.1**: Update README with LABS example
**Task 4.2**: Create LABS tutorial notebook
**Task 4.3**: Document the generalized feature API

---

## 5. Technical Considerations

### 5.1 Feature Matrix Scaling

| Problem | n | 1-body | 2-body | 4-body | Total Features |
|---------|---|--------|--------|--------|----------------|
| MaxCut  | 12 | 12 | ~66 | 0 | ~79 |
| LABS    | 12 | 12 | 0 | ~330 | ~343 |
| LABS    | 20 | 20 | 0 | ~1520 | ~1541 |

The 4-body feature count grows as $O(n^2 \cdot k_{max}) \approx O(n^3)$ for LABS.

### 5.2 Compression Effectiveness

**Open Question**: Will SVD compression be effective for 4-body feature matrices?

- The leverage score sampling assumes low-rank structure
- LABS feature matrices may have different spectral properties than MaxCut
- **Recommendation**: Empirically evaluate HES diagnostics on LABS before full implementation

### 5.3 QAOA Ansatz Considerations

For LABS, the QAOA cost unitary involves 4-body rotations:

$$e^{-i\gamma H_{LABS}} = \prod e^{-i\gamma J_{ijkl} Z_i Z_j Z_k Z_l}$$

These require decomposition into 2-qubit gates (8 CNOTs per 4-body term).

**Circuit depth scaling**: $O(n^3)$ for LABS vs $O(n^2)$ for MaxCut.

### 5.4 Alternative: Quadratization

Instead of native 4-body support, LABS can be reduced to 2-body using auxiliary qubits:

$$Z_i Z_j Z_k Z_l \rightarrow Z_{aux} \cdot (\text{penalty terms})$$

**Trade-offs**:

| Approach | Qubits | Features | Circuit Depth |
|----------|--------|----------|---------------|
| Native 4-body | n | O(n³) | O(n³) |
| Quadratization | n + O(n²) aux | O(n²) | O(n²) |

**Recommendation**: Implement native 4-body first; quadratization as fallback.

---

## 6. Success Criteria

1. **Functionality**: HGLE correctly optimizes LABS for n ≤ 15
2. **Performance**: Feature computation < 1s for n = 20
3. **Compression**: κ_r < 0.5 achievable for typical LABS instances
4. **HES Validity**: HES diagnostics correctly predict HGLE effectiveness

---

## 7. Estimated Effort

| Phase | Tasks | Estimated Time |
|-------|-------|----------------|
| Phase 1 | Core feature extension | 2-3 days |
| Phase 2 | LABS system definition | 1-2 days |
| Phase 3 | Integration & testing | 2-3 days |
| Phase 4 | Documentation | 1 day |
| **Total** | | **6-9 days** |

---

## 8. Open Questions

1. **HES calibration**: Do the current HES thresholds (0.6, 0.4, 0.2) apply to 4-body problems?

2. **Rank selection**: Should adaptive rank selection account for higher locality?

3. **Spectral properties**: What is the effective rank of LABS feature matrices?

4. **Comparison baseline**: What are the best known QAOA results for LABS to compare against?

---

## 9. References

1. Bernasconi, J. (1987). Low autocorrelation binary sequences: statistical mechanics and configuration state analysis.
2. Packebusch, T., & Mertens, S. (2016). Low autocorrelation binary sequences.
3. Shaydulin, R., et al. (2023). Evidence of scaling advantage for QAOA on a classically intractable problem.
