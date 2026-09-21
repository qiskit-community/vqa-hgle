# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""LABS (Low Autocorrelation Binary Sequences) utilities.

The LABS problem seeks a binary sequence s = (s_0, s_1, ..., s_{n-1}) with
s_i ∈ {-1, +1} that minimizes the energy:

    E(s) = Σ_{k=1}^{n-1} C_k²

where the autocorrelation at lag k is:

    C_k = Σ_{i=0}^{n-1-k} s_i · s_{i+k}

Expanding C_k² gives 4-body interactions:

    C_k² = Σ_{i,j} s_i s_{i+k} s_j s_{j+k}

This results in a Hamiltonian with ZZZZ (4-local) terms.
"""

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp


def labs_autocorrelation(sequence: NDArray[np.int_] | list[int], k: int) -> int:
    """Compute autocorrelation C_k for a binary sequence.

    Args:
        sequence: Binary sequence with values in {-1, +1}.
        k: Lag value (1 <= k < n).

    Returns:
        Autocorrelation value C_k = Σ_i s_i · s_{i+k}.
    """
    s = np.asarray(sequence)
    n = len(s)
    if k < 1 or k >= n:
        return 0
    return int(np.sum(s[: n - k] * s[k:]))


def labs_energy(sequence: NDArray[np.int_] | list[int]) -> int:
    """Compute LABS energy E(s) = Σ_k C_k² for a binary sequence.

    Args:
        sequence: Binary sequence with values in {-1, +1}.

    Returns:
        LABS energy (sum of squared autocorrelations).
    """
    s = np.asarray(sequence)
    n = len(s)
    energy = 0
    for k in range(1, n):
        c_k = labs_autocorrelation(s, k)
        energy += c_k * c_k
    return energy


def labs_merit_factor(sequence: NDArray[np.int_] | list[int]) -> float:
    """Compute merit factor F = n² / (2·E) for a binary sequence.

    Higher merit factor indicates better low-autocorrelation sequence.
    The asymptotic upper bound is conjectured to be ~12.32.

    Args:
        sequence: Binary sequence with values in {-1, +1}.

    Returns:
        Merit factor (n² / 2E), or inf if energy is 0.
    """
    s = np.asarray(sequence)
    n = len(s)
    energy = labs_energy(s)
    if energy == 0:
        return float("inf")
    return (n * n) / (2 * energy)


def build_labs_interactions(n: int) -> list[tuple[int, int, int, int]]:
    """Build the 4-body interaction pattern for LABS.

    For LABS, the 4-body terms come from expanding C_k²:
        C_k² = Σ_{i<j} 2·s_i·s_{i+k}·s_j·s_{j+k} + constant

    The constant (diagonal i=j terms) contributes n-k per lag k.

    Args:
        n: Sequence length (number of qubits).

    Returns:
        List of 4-tuples (i, i+k, j, j+k) for all lags k and pairs i<j.
    """
    interactions = []
    for k in range(1, n):
        for i in range(n - k):
            for j in range(i + 1, n - k):
                # 4-body term: s_i * s_{i+k} * s_j * s_{j+k}
                a, b, c, d = sorted([i, i + k, j, j + k])
                interactions.append((a, b, c, d))
    return interactions


def labs_hamiltonian(n: int) -> SparsePauliOp:
    """Construct the LABS Hamiltonian for sequence length n.

    The Hamiltonian encodes E(s) = Σ_k C_k² where C_k = Σ_i s_i·s_{i+k}.

    Expanding C_k² = (Σ_i s_i·s_{i+k})² gives:
    - Diagonal terms (i=j): s_i²·s_{i+k}² = 1, contributing constant offset
    - Off-diagonal terms (i≠j): s_i·s_{i+k}·s_j·s_{j+k}, giving 2-body to 4-body
      terms depending on index overlaps

    Key insight: When mapping s_i·s_j·s_k·s_l to Pauli operators, we must account
    for the fact that s² = 1 but Z² = I. So repeated indices in the spin product
    cancel to 1, and the corresponding Pauli operator is the product of Z's on
    the remaining unique indices (with even-multiplicity indices removed).

    The resulting Hamiltonian has a mix of:
    - Constant (identity) term from diagonal terms and repeated indices
    - 2-body ZZ terms
    - 3-body ZZZ terms (when 1 index appears an odd number of times)
    - 4-body ZZZZ terms (when all indices appear exactly once)

    Args:
        n: Sequence length (number of qubits).

    Returns:
        SparsePauliOp representing the LABS Hamiltonian.

    Example:
        >>> H = labs_hamiltonian(5)
        >>> print(H.num_qubits)
        5
    """
    from collections import Counter

    pauli_terms: dict[str, float] = {}

    # Build all terms from C_k² expansion
    # C_k² = Σ_{i,j} s_i·s_{i+k}·s_j·s_{j+k}
    for k in range(1, n):
        terms_in_ck = [(i, i + k) for i in range(n - k)]

        for t1 in terms_in_ck:
            for t2 in terms_in_ck:
                # Indices involved: t1[0], t1[1], t2[0], t2[1]
                indices = [t1[0], t1[1], t2[0], t2[1]]

                # Count occurrences of each index
                # Only indices appearing an ODD number of times contribute to the Pauli
                # (since s² = 1 and Z² = I)
                counts = Counter(indices)
                active_indices = sorted(idx for idx, cnt in counts.items() if cnt % 2 == 1)

                # Build Pauli string (Z at each active index, I elsewhere)
                pauli_chars = ["I"] * n
                for idx in active_indices:
                    pauli_chars[n - 1 - idx] = "Z"  # Qiskit uses reversed ordering
                pauli_str = "".join(pauli_chars)

                # Each term contributes coefficient 1
                if pauli_str not in pauli_terms:
                    pauli_terms[pauli_str] = 0.0
                pauli_terms[pauli_str] += 1.0

    # Convert to SparsePauliOp
    pauli_list = [(pauli, coeff) for pauli, coeff in pauli_terms.items()]

    return SparsePauliOp.from_list(pauli_list).simplify()


def labs_interaction_count(n: int) -> dict[str, int]:
    """Count interaction terms by locality for LABS Hamiltonian.

    Useful for understanding feature matrix dimensions.

    Args:
        n: Sequence length.

    Returns:
        Dictionary with counts: {"2-body": ..., "3-body": ..., "4-body": ...}
    """
    counts = {"2-body": 0, "3-body": 0, "4-body": 0}

    for k in range(1, n):
        for i in range(n - k):
            for j in range(i + 1, n - k):
                indices = [i, i + k, j, j + k]
                unique_count = len(set(indices))

                if unique_count == 2:
                    counts["2-body"] += 1
                elif unique_count == 3:
                    counts["3-body"] += 1
                elif unique_count == 4:
                    counts["4-body"] += 1

    return counts


def bitstring_to_sequence(bitstring: str) -> NDArray[np.int_]:
    """Convert bitstring to LABS sequence with values in {-1, +1}.

    Mapping: 0 -> +1, 1 -> -1

    Args:
        bitstring: Binary string (e.g., "01101") in Qiskit convention
                  where bitstring[0] is qubit (n-1).

    Returns:
        NumPy array with values in {-1, +1}, where sequence[i] corresponds
        to qubit i (reversed from Qiskit's bitstring ordering).
    """
    # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
    # Reverse to get sequence[i] = spin of qubit i
    return np.array([1 - 2 * int(b) for b in reversed(bitstring)])


def sequence_to_bitstring(sequence: NDArray[np.int_] | list[int]) -> str:
    """Convert LABS sequence to bitstring in Qiskit convention.

    Mapping: +1 -> 0, -1 -> 1

    Args:
        sequence: Array with values in {-1, +1}, where sequence[i] is qubit i.

    Returns:
        Binary string in Qiskit convention (bitstring[0] is qubit n-1).
    """
    # Reverse to match Qiskit convention where bitstring[0] is qubit (n-1)
    return "".join("0" if s == 1 else "1" for s in reversed(sequence))


def brute_force_labs(n: int) -> tuple[int, str, float]:
    """Find optimal LABS solution by brute force enumeration.

    Warning: Exponential complexity O(2^n), only practical for n ≤ 20.

    Args:
        n: Sequence length.

    Returns:
        Tuple of (best_energy, best_bitstring, merit_factor).
    """
    if n < 1:
        raise ValueError(f"n must be a positive integer, got {n}.")

    best_energy = float("inf")
    best_bitstring: str | None = None

    for x in range(2**n):
        bitstring = format(x, f"0{n}b")
        sequence = bitstring_to_sequence(bitstring)
        energy = labs_energy(sequence)

        if energy < best_energy:
            best_energy = energy
            best_bitstring = bitstring

    # The loop runs 2**n >= 2 times for n >= 1 and its first iteration always
    # improves on the initial +inf, so best_bitstring is guaranteed assigned.
    assert best_bitstring is not None
    merit = (n * n) / (2 * best_energy) if best_energy > 0 else float("inf")
    return int(best_energy), best_bitstring, merit
