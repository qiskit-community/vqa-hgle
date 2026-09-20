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

"""Higher-order feature matrix construction for HGLE.

This module extends HGLE to support Hamiltonians with k-local interactions
(k > 2), such as the LABS (Low Autocorrelation Binary Sequences) problem
which requires 4-body ZZZZ terms.

The feature map is extended to:
    φ(x) = [1, Z_i, Z_i*Z_j, Z_i*Z_j*Z_k*Z_l, ...]

All interactions remain in the Z-basis (no X or Y terms), so no basis
rotation is needed - just extended parity calculations.
"""

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp


def extract_higher_order_structure(
    operator: SparsePauliOp,
    max_locality: int = 4,
) -> tuple[list[tuple[int, ...]], NDArray[np.float64], int]:
    """Extract structure from Hamiltonians with up to k-local Z interactions.

    Supports Hamiltonians with Z terms of any locality up to max_locality.
    Returns interactions grouped by locality for efficient feature construction.

    Args:
        operator: SparsePauliOp representing the cost Hamiltonian.
        max_locality: Maximum supported interaction order (default 4 for LABS).

    Returns:
        Tuple of (interactions, coefficients, n_qubits):
        - interactions: List of tuples, each containing qubit indices involved.
          Sorted by locality (1-body, 2-body, ..., k-body), then lexicographically.
        - coefficients: Coefficient for each interaction, aligned with interactions list.
        - n_qubits: Number of qubits in the operator.

    Raises:
        ValueError: If operator contains X or Y terms, or terms exceeding max_locality.

    Example:
        >>> # LABS-style Hamiltonian with 4-body terms
        >>> op = SparsePauliOp.from_list([("ZIZI", 0.5), ("ZZII", 0.3), ("ZZZZ", 1.0)])
        >>> interactions, coeffs, n = extract_higher_order_structure(op)
        >>> # interactions = [(0,), (2,), (0, 1), (0, 2), (0, 1, 2, 3)]
    """
    n_qubits = operator.num_qubits

    # Group interactions by locality
    interactions_by_locality: dict[int, dict[tuple[int, ...], float]] = {
        k: {} for k in range(1, max_locality + 1)
    }

    for pauli, coeff in zip(operator.paulis, operator.coeffs, strict=False):
        pauli_str = str(pauli)

        # Find positions of each Pauli type
        z_positions = tuple(
            sorted(i for i, c in enumerate(reversed(pauli_str)) if c == "Z")
        )
        x_positions = [i for i, c in enumerate(reversed(pauli_str)) if c == "X"]
        y_positions = [i for i, c in enumerate(reversed(pauli_str)) if c == "Y"]

        # Reject non-Z terms
        if x_positions or y_positions:
            raise ValueError(
                f"Operator contains non-Z terms (X or Y): {pauli_str}. "
                "Higher-order HGLE requires Z-only Hamiltonians."
            )

        locality = len(z_positions)

        # Skip identity terms
        if locality == 0:
            continue

        # Check locality bound
        if locality > max_locality:
            raise ValueError(
                f"Operator contains {locality}-local term: {pauli_str}. "
                f"Maximum supported locality is {max_locality}."
            )

        # Accumulate coefficient
        if z_positions not in interactions_by_locality[locality]:
            interactions_by_locality[locality][z_positions] = 0.0
        interactions_by_locality[locality][z_positions] += np.real(coeff)

    # Flatten into sorted list (by locality, then lexicographically)
    interactions: list[tuple[int, ...]] = []
    coefficients: list[float] = []

    for k in range(1, max_locality + 1):
        sorted_interactions = sorted(interactions_by_locality[k].keys())
        for interaction in sorted_interactions:
            interactions.append(interaction)
            coefficients.append(interactions_by_locality[k][interaction])

    return interactions, np.array(coefficients), n_qubits


def build_higher_order_features(
    counts: dict[str, int],
    interactions: list[tuple[int, ...]],
    coefficients: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build feature matrix for arbitrary k-local Z interactions.

    Features are computed as products of spin values for each interaction:
        φ_α(x) = ∏_{i ∈ α} s_i  where s_i = 1 - 2*x_i ∈ {-1, +1}

    Each row is weighted by sqrt(count) for importance sampling.

    Args:
        counts: Measurement counts {bitstring: count}.
        interactions: List of interaction tuples [(i,), (i,j), (i,j,k,l), ...].
        coefficients: Optional coefficients for energy computation.

    Returns:
        Tuple of (A, energies):
        - A: Feature matrix, shape (n_unique, n_interactions), sqrt-weighted.
        - energies: Energy for each unique bitstring (if coefficients provided).

    Example:
        >>> counts = {"0000": 100, "1010": 150, "1111": 250}
        >>> interactions = [(0,), (1,), (0, 1), (0, 1, 2, 3)]
        >>> A, E = build_higher_order_features(counts, interactions)
    """
    if not counts:
        return np.array([]).reshape(0, 0), np.array([])

    n_unique = len(counts)
    n_features = len(interactions)

    A = np.zeros((n_unique, n_features))
    energies = np.zeros(n_unique)

    for i, (bitstring, count) in enumerate(counts.items()):
        # Convert bitstring to spins: 0 -> +1, 1 -> -1
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        # Reverse to get spins[i] = spin of qubit i
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

        # Compute feature for each interaction (product of spins)
        for j, interaction in enumerate(interactions):
            A[i, j] = np.prod([spins[idx] for idx in interaction])

        # Weight by sqrt(count)
        A[i] *= np.sqrt(count)

        # Compute energy if coefficients provided
        if coefficients is not None:
            features_unweighted = A[i] / np.sqrt(count)
            energies[i] = np.dot(coefficients, features_unweighted)

    return A, energies


def build_higher_order_features_with_counts(
    counts: dict[str, int],
    interactions: list[tuple[int, ...]],
    coefficients: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build higher-order feature matrix with separate counts array.

    Same as build_higher_order_features but also returns counts as an array.

    Args:
        counts: Measurement counts {bitstring: count}.
        interactions: List of interaction tuples.
        coefficients: Optional coefficients for energy computation.

    Returns:
        Tuple of (A, energies, counts_array):
        - A: Feature matrix (unweighted), shape (n_unique, n_interactions).
        - energies: Energy for each unique bitstring.
        - counts_array: Count for each unique bitstring.
    """
    if not counts:
        return np.array([]).reshape(0, 0), np.array([]), np.array([])

    n_unique = len(counts)
    n_features = len(interactions)

    A = np.zeros((n_unique, n_features))
    energies = np.zeros(n_unique)
    counts_array = np.zeros(n_unique)

    for i, (bitstring, count) in enumerate(counts.items()):
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        # Reverse to get spins[i] = spin of qubit i
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

        for j, interaction in enumerate(interactions):
            A[i, j] = np.prod([spins[idx] for idx in interaction])

        counts_array[i] = count

        if coefficients is not None:
            energies[i] = np.dot(coefficients, A[i])

    return A, energies, counts_array


def compute_higher_order_energy(
    bitstring: str,
    interactions: list[tuple[int, ...]],
    coefficients: NDArray[np.float64],
) -> float:
    """Compute energy for a single bitstring with k-local interactions.

    Args:
        bitstring: Binary string representation of the state (Qiskit convention).
        interactions: List of interaction tuples.
        coefficients: Coefficient for each interaction.

    Returns:
        Energy value for the given bitstring.
    """
    # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
    # Reverse to get spins[i] = spin of qubit i
    spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

    energy = 0.0
    for j, interaction in enumerate(interactions):
        feature = np.prod([spins[idx] for idx in interaction])
        energy += coefficients[j] * feature

    return float(energy)


def get_hamiltonian_locality(operator: SparsePauliOp) -> int:
    """Determine the maximum locality of a Z-only Hamiltonian.

    Args:
        operator: SparsePauliOp to analyze.

    Returns:
        Maximum number of qubits involved in any single term.

    Raises:
        ValueError: If operator contains X or Y terms.
    """
    max_locality = 0

    for pauli in operator.paulis:
        pauli_str = str(pauli)

        z_count = pauli_str.count("Z")
        x_count = pauli_str.count("X")
        y_count = pauli_str.count("Y")

        if x_count > 0 or y_count > 0:
            raise ValueError(
                f"Operator contains non-Z terms: {pauli_str}. "
                "This function only supports Z-only Hamiltonians."
            )

        max_locality = max(max_locality, z_count)

    return max_locality


def is_ising_hamiltonian(operator: SparsePauliOp) -> bool:
    """Check if operator is a standard Ising Hamiltonian (≤2-local Z terms).

    Args:
        operator: SparsePauliOp to check.

    Returns:
        True if operator contains only Z and ZZ terms (and identity).
    """
    try:
        locality = get_hamiltonian_locality(operator)
        return locality <= 2
    except ValueError:
        # Contains X or Y terms
        return False
