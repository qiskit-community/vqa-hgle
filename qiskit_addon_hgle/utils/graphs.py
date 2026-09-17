# This code is a Qiskit project.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Graph to Hamiltonian conversion utilities."""

from qiskit.quantum_info import SparsePauliOp


def maxcut_operator(
    edges: list[tuple[int, int]] | list[tuple[int, int, float]],
    n_qubits: int | None = None,
) -> SparsePauliOp:
    """Create MaxCut cost Hamiltonian from graph edges.

    The MaxCut Hamiltonian is:
    H = -0.5 * Σ_{(i,j)} w_{ij} * (1 - Z_i Z_j)
      = -0.5 * Σ_{(i,j)} w_{ij} + 0.5 * Σ_{(i,j)} w_{ij} * Z_i Z_j

    This formulation has the property that minimizing H corresponds to
    maximizing the cut value.

    Args:
        edges: List of edges. Can be:
            - [(i, j), ...] for unweighted graphs
            - [(i, j, weight), ...] for weighted graphs
        n_qubits: Number of qubits. If None, inferred from max node index.

    Returns:
        SparsePauliOp representing the MaxCut Hamiltonian.

    Example:
        >>> edges = [(0, 1), (1, 2), (0, 2)]  # Triangle graph
        >>> H = maxcut_operator(edges)
    """
    if not edges:
        raise ValueError("edges list cannot be empty")

    processed_edges = []
    for edge in edges:
        if len(edge) == 2:
            i, j = edge
            weight = 1.0
        else:
            i, j, weight = edge
        processed_edges.append((int(i), int(j), float(weight)))

    if n_qubits is None:
        n_qubits = max(max(i, j) for i, j, _ in processed_edges) + 1

    pauli_list = []

    total_weight = sum(w for _, _, w in processed_edges)
    if abs(total_weight) > 1e-10:
        identity = "I" * n_qubits
        pauli_list.append((identity, -0.5 * total_weight))

    for i, j, weight in processed_edges:
        pauli_str = ["I"] * n_qubits
        pauli_str[n_qubits - 1 - i] = "Z"
        pauli_str[n_qubits - 1 - j] = "Z"
        pauli_list.append(("".join(pauli_str), 0.5 * weight))

    return SparsePauliOp.from_list(pauli_list).simplify()


def graph_to_ising_operator(
    edges: list[tuple[int, int]] | list[tuple[int, int, float]],
    local_fields: list[float] | None = None,
    n_qubits: int | None = None,
) -> SparsePauliOp:
    """Create general Ising Hamiltonian from graph structure.

    The Ising Hamiltonian is:
    H = Σ_i h_i Z_i + Σ_{(i,j)} J_{ij} Z_i Z_j

    Args:
        edges: List of edges with couplings:
            - [(i, j), ...] for unit coupling
            - [(i, j, J), ...] for weighted coupling
        local_fields: Local field h_i for each qubit. If None, all zeros.
        n_qubits: Number of qubits. If None, inferred from edges/fields.

    Returns:
        SparsePauliOp representing the Ising Hamiltonian.

    Example:
        >>> edges = [(0, 1, 0.5), (1, 2, 0.5)]
        >>> fields = [0.1, 0.0, -0.1]
        >>> H = graph_to_ising_operator(edges, local_fields=fields)
    """
    if not edges and local_fields is None:
        raise ValueError("Must provide either edges or local_fields")

    processed_edges = []
    for edge in edges:
        if len(edge) == 2:
            i, j = edge
            coupling = 1.0
        else:
            i, j, coupling = edge
        processed_edges.append((int(i), int(j), float(coupling)))

    if n_qubits is None:
        max_from_edges = max((max(i, j) for i, j, _ in processed_edges), default=-1)
        max_from_fields = len(local_fields) - 1 if local_fields else -1
        n_qubits = max(max_from_edges, max_from_fields) + 1

    if local_fields is None:
        local_fields = [0.0] * n_qubits

    if len(local_fields) < n_qubits:
        local_fields = list(local_fields) + [0.0] * (n_qubits - len(local_fields))

    pauli_list = []

    for i, h in enumerate(local_fields):
        if abs(h) > 1e-10:
            pauli_str = ["I"] * n_qubits
            pauli_str[n_qubits - 1 - i] = "Z"
            pauli_list.append(("".join(pauli_str), h))

    for i, j, coupling in processed_edges:
        if abs(coupling) > 1e-10:
            pauli_str = ["I"] * n_qubits
            pauli_str[n_qubits - 1 - i] = "Z"
            pauli_str[n_qubits - 1 - j] = "Z"
            pauli_list.append(("".join(pauli_str), coupling))

    if not pauli_list:
        return SparsePauliOp.from_list([("I" * n_qubits, 0.0)])

    return SparsePauliOp.from_list(pauli_list).simplify()
