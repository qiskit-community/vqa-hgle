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

"""Feature matrix construction for HGLE.

This module provides functions to build Ising feature matrices from
measurement counts and extract structure from Qiskit operators.
"""

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp


def build_ising_features(
    counts: dict[str, int],
    edges: list[tuple[int, int]],
    coefficients: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build Ising feature matrix from measurement counts.

    Features are [Z_0, Z_1, ..., Z_{n-1}, Z_i*Z_j for each edge].
    Each row corresponds to a unique bitstring, weighted by sqrt(count).

    Args:
        counts: Measurement counts {bitstring: count}.
        edges: List of edges [(i, j), ...] for ZZ interaction terms.
        coefficients: Optional coefficients for energy computation.
            Shape should be (n_qubits + n_edges,) matching the feature order.

    Returns:
        Tuple of (A, energies):
        - A: Feature matrix, shape (n_unique, n_qubits + n_edges)
        - energies: Energy for each unique bitstring (if coefficients provided)

    Example:
        >>> counts = {"000": 100, "101": 150, "111": 250}
        >>> edges = [(0, 1), (1, 2)]
        >>> A, E = build_ising_features(counts, edges)
    """
    if not counts:
        return np.array([]).reshape(0, 0), np.array([])

    n_unique = len(counts)
    first_bitstring = next(iter(counts.keys()))
    n_qubits = len(first_bitstring)
    n_features = n_qubits + len(edges)

    A = np.zeros((n_unique, n_features))
    energies = np.zeros(n_unique)

    for i, (bitstring, count) in enumerate(counts.items()):
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        # Reverse to get spins[i] = spin of qubit i
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

        A[i, :n_qubits] = spins

        for j, (u, v) in enumerate(edges):
            A[i, n_qubits + j] = spins[u] * spins[v]

        A[i] *= np.sqrt(count)

        if coefficients is not None:
            features_unweighted = A[i] / np.sqrt(count)
            energies[i] = np.dot(coefficients, features_unweighted)

    return A, energies


def build_ising_features_with_counts(
    counts: dict[str, int],
    edges: list[tuple[int, int]],
    coefficients: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Build Ising feature matrix with separate counts array.

    Same as build_ising_features but also returns the counts as an array.

    Args:
        counts: Measurement counts {bitstring: count}.
        edges: List of edges [(i, j), ...] for ZZ interaction terms.
        coefficients: Optional coefficients for energy computation.

    Returns:
        Tuple of (A, energies, counts_array):
        - A: Feature matrix (unweighted), shape (n_unique, n_qubits + n_edges)
        - energies: Energy for each unique bitstring
        - counts_array: Count for each unique bitstring
    """
    if not counts:
        return np.array([]).reshape(0, 0), np.array([]), np.array([])

    n_unique = len(counts)
    first_bitstring = next(iter(counts.keys()))
    n_qubits = len(first_bitstring)
    n_features = n_qubits + len(edges)

    A = np.zeros((n_unique, n_features))
    energies = np.zeros(n_unique)
    counts_array = np.zeros(n_unique)

    for i, (bitstring, count) in enumerate(counts.items()):
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        # Reverse to get spins[i] = spin of qubit i
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

        A[i, :n_qubits] = spins

        for j, (u, v) in enumerate(edges):
            A[i, n_qubits + j] = spins[u] * spins[v]

        counts_array[i] = count

        if coefficients is not None:
            energies[i] = np.dot(coefficients, A[i])

    return A, energies, counts_array


def extract_ising_structure(
    operator: SparsePauliOp,
) -> tuple[list[tuple[int, int]], NDArray[np.float64]]:
    """Extract Ising structure (edges and coefficients) from SparsePauliOp.

    Assumes the operator is an Ising Hamiltonian with Z and ZZ terms only.

    Args:
        operator: SparsePauliOp representing the cost Hamiltonian.

    Returns:
        Tuple of (edges, coefficients):
        - edges: List of (i, j) pairs for ZZ terms
        - coefficients: Coefficient vector aligned with features
                       [h_0, h_1, ..., J_01, J_02, ...]

    Raises:
        ValueError: If operator contains non-Ising terms (X, Y, etc.)

    Example:
        >>> op = SparsePauliOp.from_list([("ZZI", 0.5), ("ZIZ", 0.5)])
        >>> edges, coeffs = extract_ising_structure(op)
    """
    n_qubits = operator.num_qubits

    edges: list[tuple[int, int]] = []
    local_coeffs = np.zeros(n_qubits)
    edge_coeffs: dict[tuple[int, int], float] = {}

    for pauli, coeff in zip(operator.paulis, operator.coeffs, strict=False):
        pauli_str = str(pauli)

        z_positions = [i for i, c in enumerate(reversed(pauli_str)) if c == "Z"]
        x_positions = [i for i, c in enumerate(reversed(pauli_str)) if c == "X"]
        y_positions = [i for i, c in enumerate(reversed(pauli_str)) if c == "Y"]

        if x_positions or y_positions:
            raise ValueError(
                f"Operator contains non-Ising terms (X or Y): {pauli_str}. "
                "HGLE requires Ising Hamiltonians with only Z and ZZ terms."
            )

        if len(z_positions) == 0:
            continue
        elif len(z_positions) == 1:
            local_coeffs[z_positions[0]] += np.real(coeff)
        elif len(z_positions) == 2:
            lo, hi = sorted(z_positions)
            edge = (lo, hi)
            if edge not in edge_coeffs:
                edges.append(edge)
                edge_coeffs[edge] = 0.0
            edge_coeffs[edge] += np.real(coeff)
        else:
            raise ValueError(
                f"Operator contains higher-order Z terms: {pauli_str}. "
                "HGLE supports only single Z and ZZ terms."
            )

    coefficients = np.concatenate([local_coeffs, np.array([edge_coeffs[e] for e in edges])])

    return edges, coefficients


def compute_ising_energy(
    bitstring: str,
    edges: list[tuple[int, int]],
    coefficients: NDArray[np.float64],
) -> float:
    """Compute the Ising energy for a single bitstring.

    Args:
        bitstring: Binary string representation of the state (Qiskit convention).
        edges: List of edges for ZZ terms.
        coefficients: Coefficient vector [local_fields, couplings].

    Returns:
        Energy value for the given bitstring.
    """
    n_qubits = len(bitstring)
    # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
    # Reverse to get spins[i] = spin of qubit i
    spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

    energy = np.dot(coefficients[:n_qubits], spins)

    for j, (u, v) in enumerate(edges):
        energy += coefficients[n_qubits + j] * spins[u] * spins[v]

    return float(energy)
