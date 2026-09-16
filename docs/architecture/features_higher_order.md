# features_higher_order.py (Layer 1)

**File:** `qiskit_addon_hgle/features_higher_order.py`

Feature matrix construction for HGLE on Hamiltonians with k-local (k > 2)
Z-only interactions, such as LABS's 4-body ZZZZ terms.

## Overview

`features.py` assumes at most pairwise (2-local) Ising terms. LABS
(Low Autocorrelation Binary Sequences) needs 4-body terms, so this module
extends the feature map to arbitrary locality:

```
φ(x) = [1, Z_i, Z_i·Z_j, Z_i·Z_j·Z_k·Z_l, ...]
```

All interactions stay in the Z-basis, so no basis rotation is required —
just extended parity products over more qubits per feature.

## Functions

| Function | Purpose |
|----------|---------|
| `extract_higher_order_structure(operator, max_locality=4)` | Parse a `SparsePauliOp` into interactions grouped by locality, plus coefficients. Raises `ValueError` on X/Y terms or terms exceeding `max_locality`. |
| `build_higher_order_features(counts, interactions, coefficients=None)` | Build the sqrt(count)-weighted feature matrix `A` and per-bitstring energies, analogous to `build_ising_features`. |
| `build_higher_order_features_with_counts(...)` | Same, but also returns the raw counts array (unweighted features). |
| `compute_higher_order_energy(bitstring, interactions, coefficients)` | Energy of a single bitstring under a k-local Hamiltonian. |
| `get_hamiltonian_locality(operator)` | Returns the maximum interaction order present in a `SparsePauliOp`. |
| `is_ising_hamiltonian(operator)` | Whether an operator contains only Z (and identity) terms. |

## Dispatch from HGLESampler

`HGLESampler.__init__` calls `get_hamiltonian_locality(cost_operator)` to
decide which feature path to use:

```
locality <= 2  -> extract_ising_structure / build_ising_features        (_is_higher_order=False)
locality  > 2  -> extract_higher_order_structure(max_locality=4)
                  / build_higher_order_features                          (_is_higher_order=True)
```

`AdaptiveHGLE._compute_cel()` branches on `sampler._is_higher_order` to
apply the matching HES/CEL computation.

## Dependencies

| Module | Import | Purpose |
|--------|--------|---------|
| `numpy` | `np` | Array operations |
| `qiskit.quantum_info` | `SparsePauliOp` | Operator parsing |

## Navigation

- **Called by:** [HGLESampler](./layer2_sampler.md)
- **Calls:** None (pure computation)
- **Related:** [features.py](./features.md) for the 2-local (MaxCut/MIS) path
- **Parent:** [Architecture Overview](./README.md)
