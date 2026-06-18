# HGLE Extension Plan for General Pauli Hamiltonians

## 0. Qiskit Addon Compliance

### 0.1 Compliance Requirements

This extension **must remain compliant** with Qiskit addon standards:

| Requirement | How We Comply |
|-------------|---------------|
| **Use Qiskit Primitives V2** | Continue using `BaseSamplerV2` interface |
| **Accept SparsePauliOp** | Standard Qiskit operator for all Hamiltonians |
| **Standard circuit operations** | Use Qiskit gates (H, Sdg) for basis rotations |
| **No custom primitives** | Reuse existing Sampler, no new primitive types |
| **Semantic versioning** | Follow Qiskit deprecation policy |
| **Python packaging** | pyproject.toml with proper dependencies |

### 0.2 Compliant API Design

```python
# ✅ COMPLIANT: Uses standard Qiskit primitives and types
class GeneralHGLESampler:
    def __init__(
        self,
        sampler: BaseSamplerV2,           # Standard primitive
        ansatz: QuantumCircuit,            # Standard circuit
        hamiltonian: SparsePauliOp,        # Standard operator
        config: GeneralHGLEConfig | None = None,
    ):
        ...

# ✅ COMPLIANT: Batch circuit execution via standard interface
def evaluate(self, params):
    circuits = [self._apply_rotation(self._ansatz, r) for r in self._rotations]
    job = self._sampler.run([(c, params) for c in circuits], shots=self._shots)
    results = job.result()
    ...
```

### 0.3 Documentation Requirements

- Clearly document **increased shot requirements** for multi-basis sampling
- Provide **migration guide** from `HGLESampler` to `GeneralHGLESampler`
- Include **performance comparison** (shots, circuit executions)

---

## 1. Motivation

### 1.1 Current Limitation

HGLE currently supports only **Ising Hamiltonians** (Z and ZZ terms):

$$H_{Ising} = \sum_i h_i Z_i + \sum_{i<j} J_{ij} Z_i Z_j$$

### 1.2 Target: General Pauli Hamiltonians

Many important problems require **general Pauli Hamiltonians**:

$$H = \sum_\alpha c_\alpha P_\alpha$$

where $P_\alpha \in \{I, X, Y, Z\}^{\otimes n}$ are arbitrary Pauli strings.

### 1.3 Use Cases

| Application | Pauli Terms Required |
|-------------|---------------------|
| Molecular VQE (H₂, LiH, etc.) | XX, YY, ZZ, XY, XZ, YZ |
| Heisenberg Model | XX, YY, ZZ |
| Transverse Field Ising | Z, ZZ, X |
| Fermi-Hubbard | XX, YY, ZZ, Z |
| Quantum Chemistry | All 2-local Paulis |

### 1.4 Relevance Assessment: Combinatorial Optimization vs Quantum Chemistry

> **Important**: General Pauli support is **not relevant** for combinatorial optimization problems. This section clarifies when this extension is needed.

#### Why Combinatorial Optimization Uses Ising (Z-only) Hamiltonians

Combinatorial optimization problems encode solutions in **classical bitstrings**, which map naturally to the computational basis:

| Problem | Encoding | Hamiltonian Terms |
|---------|----------|-------------------|
| MaxCut | x_i ∈ {0,1} → partition | ZZ (edge penalties) |
| MIS | x_i ∈ {0,1} → in/out of set | Z, ZZ |
| TSP | x_ij ∈ {0,1} → route selection | Z, ZZ |
| Graph Coloring | x_ik ∈ {0,1} → color assignment | Z, ZZ |
| QUBO/Ising | s_i ∈ {-1,+1} → spin | Z, ZZ |
| LABS | s_i ∈ {-1,+1} → sequence | Z, ZZ, ZZZZ (4-local) |

**All these are diagonal in the computational basis** — the cost function only depends on bitstring values, not superpositions.

#### When General Pauli (X, Y) Terms Are Needed

| Application | Why X/Y terms appear |
|-------------|---------------------|
| **Quantum Chemistry (VQE)** | Fermionic operators → Jordan-Wigner/Bravyi-Kitaev → XX, YY, XY |
| **Condensed Matter** | Heisenberg model (XX + YY + ZZ), transverse field Ising (Z + X) |
| **Quantum Simulation** | Simulating actual quantum systems with non-classical correlations |

These are fundamentally different — they're simulating **quantum systems**, not encoding **classical optimization problems**.

#### The Key Distinction

```
Combinatorial Optimization:
  Classical problem → Ising encoding → QAOA/VQE → Measure → Classical solution
  (X, Y terms never appear in the cost Hamiltonian)

Quantum Chemistry/Physics:
  Quantum system → Pauli decomposition → VQE → Measure → Ground state energy
  (X, Y terms are intrinsic to the physics)
```

#### Priority Recommendation

If `qiskit-addon-hgle` is focused primarily on **combinatorial optimization** (MaxCut, MIS, LABS, scheduling, etc.):

| Extension | Priority | Rationale |
|-----------|----------|-----------|
| **LABS / Higher-order Z (k-local)** | **High** | Enables harder combinatorial problems (LABS, PUBO) |
| **General Pauli** | **Low** | Only needed for quantum chemistry/condensed matter VQE |

General Pauli support would expand HGLE's scope to quantum chemistry, but that's a **different application domain** with different users, benchmarks, and validation requirements.

---

## 2. Technical Analysis

### 2.1 The Core Challenge

HGLE uses a **feature map** to represent quantum states:

**Current (Ising)**:
$$\phi(x) = [1, \langle Z_i \rangle, \langle Z_i Z_j \rangle]$$

where $\langle Z_i \rangle = (-1)^{x_i}$ can be computed directly from the bitstring $x$.

**Problem with X, Y terms**:
$$\langle X_i \rangle, \langle Y_i \rangle \neq f(x)$$

X and Y expectation values **cannot be computed from a single computational basis measurement**.

### 2.2 Why Ising Works

For Ising Hamiltonians, the computational basis states are eigenstates of all terms:

$$Z_i |x\rangle = (-1)^{x_i} |x\rangle$$
$$Z_i Z_j |x\rangle = (-1)^{x_i + x_j} |x\rangle$$

So measuring in the computational basis gives exact eigenvalues for all terms.

### 2.3 The X/Y Problem

For X and Y operators:

$$X_i |x\rangle = |x \oplus e_i\rangle \quad \text{(bit flip)}$$
$$Y_i |x\rangle = i(-1)^{x_i} |x \oplus e_i\rangle$$

A single computational basis measurement gives **no information** about X or Y expectation values.

---

## 3. Proposed Solutions

### 3.1 Approach A: Basis Rotation (Recommended)

**Idea**: Measure in rotated bases to access X and Y terms.

For each Pauli string $P_\alpha$, apply a basis rotation $U_\alpha$ such that:

$$U_\alpha P_\alpha U_\alpha^\dagger = Z^{\otimes k}$$

Then measure in the computational basis.

**Rotation rules**:
- $X_i \rightarrow Z_i$: Apply $H_i$ (Hadamard)
- $Y_i \rightarrow Z_i$: Apply $S^\dagger_i H_i$

**Example**: To measure $\langle X_0 Y_1 Z_2 \rangle$:
1. Apply $H_0$ to qubit 0
2. Apply $S^\dagger_1 H_1$ to qubit 1
3. Measure all qubits in computational basis
4. Compute $(-1)^{x_0 + x_1 + x_2}$

### 3.2 Approach B: Grouping Compatible Terms

**Idea**: Group Pauli terms that can be measured simultaneously.

Two Pauli strings are **compatible** (qubit-wise commuting) if they differ only by I:

| Compatible | Incompatible |
|------------|--------------|
| ZZI, ZII, IZI | ZZI, XXI |
| XXY, IXY, XII | XXY, ZZY |

**Algorithm**:
1. Partition Hamiltonian terms into compatible groups
2. For each group, one measurement basis suffices
3. Build separate feature matrices per group

### 3.3 Approach C: Classical Shadows (Advanced)

**Idea**: Use randomized measurements to estimate all Pauli terms.

1. Apply random single-qubit Clifford rotations
2. Measure in computational basis
3. Use classical post-processing to estimate any Pauli expectation

**Trade-off**: More samples needed, but only one circuit per shot.

---

## 4. Recommended Architecture: Approach A + B

### 4.1 Design Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    GeneralHGLESampler                        │
├─────────────────────────────────────────────────────────────┤
│  1. Parse Hamiltonian → Group compatible Pauli terms         │
│  2. For each group:                                          │
│     a. Determine measurement basis                           │
│     b. Create rotated circuit                                │
│     c. Sample and build feature matrix                       │
│  3. Combine feature matrices                                 │
│  4. Apply HGLE compression                                   │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Feature Map Extension

**Generalized feature vector**:

$$\phi(x, U) = [1, \langle P_1 \rangle_U, \langle P_2 \rangle_U, \ldots]$$

where $\langle P_\alpha \rangle_U$ is computed from measurement in basis $U$.

For a bitstring $x$ measured after rotation $U$:

$$\langle P_\alpha \rangle = \prod_{i \in \text{support}(P_\alpha)} (-1)^{x_i}$$

### 4.3 Multi-Basis Sampling Strategy

```python
class MultiBasisSampler:
    """Sample in multiple bases for general Pauli Hamiltonians."""
    
    def __init__(self, ansatz, hamiltonian, shots_per_basis=256):
        self.groups = self._group_compatible_terms(hamiltonian)
        self.rotations = self._compute_rotations(self.groups)
        self.shots_per_basis = shots_per_basis
    
    def sample(self, params):
        all_features = []
        all_energies = []
        
        for group, rotation in zip(self.groups, self.rotations):
            # Create rotated circuit
            circuit = self._apply_rotation(self.ansatz, rotation)
            
            # Sample
            counts = self._run(circuit, params)
            
            # Build features for this group
            features, energies = self._build_group_features(counts, group)
            all_features.append(features)
            all_energies.append(energies)
        
        # Combine across groups
        return self._combine_features(all_features, all_energies)
```

---

## 5. Implementation Plan

### Phase 1: Pauli Term Analysis (Priority: High)

**Task 1.1**: Create Pauli grouping utility

```python
def group_commuting_paulis(
    operator: SparsePauliOp
) -> list[list[tuple[str, complex]]]:
    """Group Pauli terms into qubit-wise commuting sets.
    
    Returns:
        List of groups, each group is a list of (pauli_string, coefficient).
    """
```

**Task 1.2**: Create basis rotation calculator

```python
def measurement_basis_rotation(
    pauli_string: str
) -> QuantumCircuit:
    """Return circuit that rotates Pauli string to all-Z.
    
    Example:
        "XYZ" → H on qubit 0, SdgH on qubit 1, I on qubit 2
    """
```

**Task 1.3**: Implement Pauli eigenvalue computation

```python
def compute_pauli_eigenvalue(
    bitstring: str,
    pauli_string: str
) -> float:
    """Compute eigenvalue of Pauli string for a bitstring.
    
    Assumes bitstring was measured after appropriate rotation.
    Returns +1 or -1.
    """
```

### Phase 2: Generalized Feature Matrix (Priority: High)

**Task 2.1**: Create `build_pauli_features()`

```python
def build_pauli_features(
    counts: dict[str, int],
    pauli_terms: list[str],
    coefficients: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build feature matrix for arbitrary Pauli terms.
    
    Args:
        counts: Measurement counts (in rotated basis).
        pauli_terms: List of Pauli strings.
        coefficients: Hamiltonian coefficients.
    
    Returns:
        (feature_matrix, energies)
    """
```

**Task 2.2**: Create `extract_pauli_structure()`

```python
def extract_pauli_structure(
    operator: SparsePauliOp
) -> tuple[list[str], NDArray[np.float64]]:
    """Extract Pauli strings and coefficients from operator.
    
    Returns:
        (pauli_strings, coefficients)
    """
```

### Phase 3: Multi-Basis Sampler (Priority: High)

**Task 3.1**: Create `GeneralHGLESampler` class

```python
class GeneralHGLESampler:
    """HGLE sampler for general Pauli Hamiltonians.
    
    Uses multiple measurement bases to access X, Y, Z terms.
    """
    
    def __init__(
        self,
        sampler: BaseSamplerV2,
        ansatz: QuantumCircuit,
        hamiltonian: SparsePauliOp,
        config: GeneralHGLEConfig | None = None,
    ):
        self._groups = group_commuting_paulis(hamiltonian)
        self._rotations = [measurement_basis_rotation(g) for g in self._groups]
        ...
    
    def evaluate(self, params) -> GeneralHGLEEvaluation:
        """Evaluate energy using multi-basis sampling."""
        ...
```

**Task 3.2**: Implement shot allocation strategy

```python
def allocate_shots(
    groups: list[list[tuple[str, complex]]],
    total_shots: int,
    strategy: str = "uniform"  # or "variance_weighted"
) -> list[int]:
    """Allocate shots across measurement bases."""
```

### Phase 4: Integration (Priority: Medium)

**Task 4.1**: Create unified interface

```python
def create_hgle_sampler(
    sampler: BaseSamplerV2,
    ansatz: QuantumCircuit,
    hamiltonian: SparsePauliOp,
    config: HGLEConfig | None = None,
) -> HGLESampler | GeneralHGLESampler:
    """Auto-select appropriate sampler based on Hamiltonian type."""
    
    if is_ising_hamiltonian(hamiltonian):
        return HGLESampler(sampler, ansatz, hamiltonian, config)
    else:
        return GeneralHGLESampler(sampler, ansatz, hamiltonian, config)
```

**Task 4.2**: Update `HGLE` class to use unified interface

### Phase 5: Testing & Validation (Priority: Medium)

**Task 5.1**: Unit tests for Pauli utilities
- Grouping correctness
- Rotation correctness
- Eigenvalue computation

**Task 5.2**: Integration tests
- Transverse field Ising model
- Heisenberg model (XX + YY + ZZ)
- Small molecular Hamiltonians (H₂)

**Task 5.3**: Validation against exact VQE
- Compare HGLE energy estimates with Estimator
- Verify compression effectiveness

### Phase 6: Documentation (Priority: Low)

**Task 6.1**: Update README with VQE examples
**Task 6.2**: Create molecular VQE tutorial
**Task 6.3**: Document multi-basis sampling strategy

---

## 6. Technical Considerations

### 6.1 Shot Budget Allocation

With $G$ measurement groups, the shot budget is split:

| Strategy | Description | Use Case |
|----------|-------------|----------|
| Uniform | $n/G$ shots per group | Default |
| Coefficient-weighted | More shots for larger $|c_\alpha|$ | Minimize variance |
| Adaptive | Reallocate based on variance | Advanced |

**Total shots needed**: Typically $G \times$ (shots for Ising) where $G \approx 3-10$ for molecular Hamiltonians.

### 6.2 Feature Matrix Structure

For a Hamiltonian with $G$ groups and $m_g$ terms per group:

$$\phi(x) = [\underbrace{\phi_1(x_1)}_{\text{group 1}}, \underbrace{\phi_2(x_2)}_{\text{group 2}}, \ldots]$$

**Dimension**: $\sum_g (1 + m_g)$

**Challenge**: Different bitstrings $x_1, x_2, \ldots$ from different measurement bases.

### 6.3 Combining Feature Matrices

**Option A: Block diagonal**
```
A = [A_1   0    0  ]
    [0    A_2   0  ]
    [0     0   A_3 ]
```
Each block from a different measurement basis.

**Option B: Shared samples (approximate)**
Use the same bitstrings across groups, accepting approximation error for non-diagonal Paulis.

**Option C: Tensor structure**
Exploit the fact that single-qubit rotations factorize.

### 6.4 Compression Implications

**Question**: Does HGLE compression remain effective for multi-basis features?

**Hypothesis**: Yes, if:
1. The quantum state has low-rank structure in any basis
2. The Hamiltonian has locality (few terms span all qubits)

**Empirical validation needed** for molecular Hamiltonians.

### 6.5 HES Diagnostics Extension

Current HES components may need recalibration:

| Component | Ising | General Pauli |
|-----------|-------|---------------|
| EDS | Energy spread | Same concept, but across groups |
| SCS | SVD of A | Block-diagonal SVD |
| WCS | Weight concentration | Per-group weighting |
| SSS | Subspace stability | Cross-basis stability |

---

## 7. Example: Transverse Field Ising Model

### 7.1 Hamiltonian

$$H = -J \sum_i Z_i Z_{i+1} - h \sum_i X_i$$

### 7.2 Grouping

- **Group 1 (Z-basis)**: All $Z_i Z_{i+1}$ terms
- **Group 2 (X-basis)**: All $X_i$ terms

### 7.3 Measurements

```python
# Group 1: Measure in computational basis
circuit_z = ansatz.copy()
circuit_z.measure_all()

# Group 2: Apply H to all qubits, then measure
circuit_x = ansatz.copy()
circuit_x.h(range(n_qubits))
circuit_x.measure_all()
```

### 7.4 Feature Construction

```python
# From Z-basis measurements
features_z = [1, z0*z1, z1*z2, ..., z_{n-2}*z_{n-1}]

# From X-basis measurements  
features_x = [x0, x1, ..., x_{n-1}]

# Combined
features = [1, z0*z1, ..., x0, x1, ...]
```

---

## 8. Example: Molecular Hydrogen (H₂)

### 8.1 Hamiltonian (STO-3G, Jordan-Wigner)

$$H_{H_2} = g_0 I + g_1 Z_0 + g_2 Z_1 + g_3 Z_0 Z_1 + g_4 X_0 X_1 + g_5 Y_0 Y_1$$

### 8.2 Grouping

- **Group 1**: $\{I, Z_0, Z_1, Z_0 Z_1\}$ — Z-basis
- **Group 2**: $\{X_0 X_1\}$ — XX-basis (H on both qubits)
- **Group 3**: $\{Y_0 Y_1\}$ — YY-basis (SdgH on both qubits)

### 8.3 Circuits

```python
# Group 1: No rotation
circuit_z = ansatz.copy()
circuit_z.measure_all()

# Group 2: H on both qubits
circuit_xx = ansatz.copy()
circuit_xx.h([0, 1])
circuit_xx.measure_all()

# Group 3: Sdg-H on both qubits
circuit_yy = ansatz.copy()
circuit_yy.sdg([0, 1])
circuit_yy.h([0, 1])
circuit_yy.measure_all()
```

---

## 9. Module Structure

```
qiskit_addon_hgle/
├── features.py                    # Keep Ising features
├── features_pauli.py              # New: General Pauli features
│   ├── group_commuting_paulis()
│   ├── measurement_basis_rotation()
│   ├── compute_pauli_eigenvalue()
│   ├── build_pauli_features()
│   └── extract_pauli_structure()
├── sampler.py                     # Keep Ising sampler
├── sampler_general.py             # New: Multi-basis sampler
│   ├── GeneralHGLEConfig
│   ├── GeneralHGLESampler
│   └── allocate_shots()
├── hgle.py                        # Update with auto-detection
└── systems/
    ├── base.py                    # Extend for general Paulis
    ├── transverse_ising.py        # New
    ├── heisenberg.py              # New
    └── molecular.py               # New (future)
```

---

## 10. Success Criteria

1. **Correctness**: Energy estimates match Qiskit Estimator within statistical error
2. **Efficiency**: No more than 3x shot overhead vs specialized Ising sampler
3. **Compression**: κ_r < 0.5 achievable for TFIM and Heisenberg models
4. **Scalability**: Works for n ≤ 20 qubits with typical molecular Hamiltonians

---

## 11. Estimated Effort

| Phase | Tasks | Estimated Time |
|-------|-------|----------------|
| Phase 1 | Pauli term analysis | 2 days |
| Phase 2 | Generalized feature matrix | 2-3 days |
| Phase 3 | Multi-basis sampler | 3-4 days |
| Phase 4 | Integration | 1-2 days |
| Phase 5 | Testing & validation | 2-3 days |
| Phase 6 | Documentation | 1 day |
| **Total** | | **11-15 days** |

---

## 12. Dependencies & Prerequisites

1. **LABS extension** (from previous plan) — shares higher-order feature infrastructure
2. **Qiskit primitives** — SamplerV2 for multi-circuit execution
3. **PauliList utilities** — from qiskit.quantum_info

---

## 13. Open Questions

1. **Optimal grouping**: Is minimum-clique-cover the best grouping strategy, or should we optimize for HGLE specifically?

2. **Cross-basis correlations**: Can we exploit correlations between measurements in different bases?

3. **Adaptive basis selection**: Should we dynamically choose measurement bases based on the quantum state?

4. **Compression across groups**: Should each group have independent SVD, or should we compress jointly?

5. **HES recalibration**: Do the HES thresholds (0.6, 0.4, 0.2) need adjustment for multi-basis sampling?

---

## 14. References

1. Kandala, A., et al. (2017). Hardware-efficient variational quantum eigensolver for small molecules.
2. Verteletskyi, V., et al. (2020). Measurement optimization in the variational quantum eigensolver.
3. Crawford, O., et al. (2021). Efficient quantum measurement of Pauli operators.
4. Huang, H.-Y., et al. (2020). Predicting many properties of a quantum system from very few measurements (Classical Shadows).
5. Gokhale, P., et al. (2019). Minimizing state preparations in variational quantum eigensolver.
