# features.py (Layer 1)

**File:** `qiskit_addon_hgle/features.py`

Feature matrix construction for HGLE from measurement counts and Qiskit operators.

## Overview

This module constructs the feature matrix A from QAOA measurement outcomes. Each row corresponds to a unique bitstring, with features being the Ising spin values and their pairwise products.

## Main Function: `build_ising_features()`

```python
def build_ising_features(
    counts: dict[str, int],
    edges: list[tuple[int, int]],
    coefficients: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

### Purpose
Build the Ising feature matrix from measurement counts.

### Feature Structure

For an n-qubit system with m edges:
```
Features = [Z_0, Z_1, ..., Z_{n-1}, Z_i*Z_j for each edge (i,j)]

Total features = n_qubits + n_edges
```

### Algorithm

```
For each (bitstring, count) in counts:
    1. Convert bitstring to spins: s_i = 1 - 2*bit_i
       (Qiskit convention: bitstring[0] = qubit n-1)
    
    2. Single-qubit features: A[row, :n] = [s_0, s_1, ..., s_{n-1}]
    
    3. Two-qubit features: A[row, n+j] = s_u * s_v for edge (u,v)
    
    4. Weight by √count: A[row, :] *= √count
    
    5. Energy (if coefficients provided):
       E[row] = c · (A[row] / √count)
```

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `counts` | `dict[str, int]` | Measurement counts {bitstring: count} |
| `edges` | `list[tuple]` | Edge list [(i, j), ...] for ZZ terms |
| `coefficients` | `NDArray \| None` | Hamiltonian coefficients for energy |

### Returns

| Return | Type | Shape | Description |
|--------|------|-------|-------------|
| `A` | `NDArray` | (n_unique, n_qubits + n_edges) | Weighted feature matrix |
| `energies` | `NDArray` | (n_unique,) | Energy per bitstring |

### Example

```python
counts = {"000": 100, "101": 150, "111": 250}
edges = [(0, 1), (1, 2)]
coefficients = np.array([0, 0, 0, 0.5, 0.5])  # [h_0, h_1, h_2, J_01, J_12]

A, E = build_ising_features(counts, edges, coefficients)
# A.shape = (3, 5)  # 3 unique bitstrings, 5 features
```

## Function: `build_ising_features_with_counts()`

```python
def build_ising_features_with_counts(
    counts: dict[str, int],
    edges: list[tuple[int, int]],
    coefficients: NDArray[np.float64] | None = None,
) -> tuple[NDArray, NDArray, NDArray]
```

Same as `build_ising_features` but also returns the counts array separately (unweighted features).

Returns: `(A_unweighted, energies, counts_array)`

## Function: `extract_ising_structure()`

```python
def extract_ising_structure(
    operator: SparsePauliOp,
) -> tuple[list[tuple[int, int]], NDArray[np.float64]]
```

### Purpose
Extract edges and coefficients from a Qiskit SparsePauliOp.

### Algorithm

```
For each (pauli_string, coefficient) in operator:
    1. Find Z positions in pauli_string
    
    2. If |Z positions| == 0: Skip (identity term)
    
    3. If |Z positions| == 1: 
       local_coeffs[position] += coefficient
    
    4. If |Z positions| == 2:
       edge = (pos_0, pos_1)
       edges.append(edge)
       edge_coeffs[edge] += coefficient
    
    5. If |Z positions| > 2 or X/Y present:
       Raise ValueError (not an Ising Hamiltonian)

Return: (edges, [local_coeffs..., edge_coeffs...])
```

### Example

```python
from qiskit.quantum_info import SparsePauliOp

op = SparsePauliOp.from_list([
    ("ZZI", 0.5),   # Z_0 Z_1
    ("ZIZ", 0.5),   # Z_0 Z_2
    ("IZZ", 0.3),   # Z_1 Z_2
])

edges, coeffs = extract_ising_structure(op)
# edges = [(0, 1), (0, 2), (1, 2)]
# coeffs = [0, 0, 0, 0.5, 0.5, 0.3]  # [h_0, h_1, h_2, J_01, J_02, J_12]
```

## Function: `compute_ising_energy()`

```python
def compute_ising_energy(
    bitstring: str,
    edges: list[tuple[int, int]],
    coefficients: NDArray[np.float64],
) -> float
```

Compute the Ising energy for a single bitstring:
```
E = Σ_i h_i s_i + Σ_{(i,j)} J_ij s_i s_j
```

## Qiskit Bitstring Convention

**Important:** Qiskit uses little-endian bitstring ordering:
- `bitstring[0]` corresponds to qubit `n-1`
- `bitstring[n-1]` corresponds to qubit `0`

The code reverses the bitstring when computing spins:
```python
spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])
# Now spins[i] = spin value of qubit i
```

## Call Graph

```
HGLESampler.__init__()
    └─► extract_ising_structure(cost_operator)

HGLESampler.evaluate()
    └─► build_ising_features(counts, edges, coefficients)
        └─► Return (A, energies)
```

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| `numpy` | `np` | Array operations |
| `qiskit.quantum_info` | `SparsePauliOp` | Operator parsing |

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md)
- **Calls:** None (pure computation)
- **Related:** [features_higher_order.py](./features_higher_order.md) for >2-body terms
- **Parent:** [Architecture Overview](./README.md)
