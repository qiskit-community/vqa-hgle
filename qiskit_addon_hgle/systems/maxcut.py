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

"""MaxCut system definition for HGLE.

This module implements the MaxCut-specific feature and coefficient
mappings following the design from hgle_qaoa.
"""

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp

from .base import SystemDefinition


class MaxCutSystem(SystemDefinition):
    """MaxCut problem system definition.

    For MaxCut, the cost Hamiltonian is:
        H = Σ_{(i,j)} w_ij * (1 - Z_i Z_j) / 2 = Σ w_ij/2 - Σ w_ij/2 * Z_i Z_j

    The feature vector is:
        φ(x) = [1, s_0, s_1, ..., s_{n-1}, s_i*s_j for each edge]

    where s_i = 1 - 2*x_i (spin representation).

    The coefficient vector is:
        c = [-0.5 * Σw, 0, 0, ..., 0, 0.5*w_01, 0.5*w_02, ...]

    This gives E = c · φ(x) = -0.5*Σw + 0.5*Σ w_ij * s_i * s_j
                            = -Σ w_ij * (1 - s_i*s_j) / 2  (negated cut value)

    Example:
        >>> system = MaxCutSystem(4, [(0,1), (1,2), (2,3), (3,0)])
        >>> system.effective_size()
        9  # 1 + 4 + 4
        >>> coeffs = system.hamiltonian_coefficient_vector()
        >>> coeffs[0]  # constant term = -0.5 * total_weight
        -2.0
    """

    def __init__(
        self,
        n_qubits: int,
        edges: list[tuple[int, int] | tuple[int, int, float]],
    ):
        """Initialize MaxCut system.

        Args:
            n_qubits: Number of nodes in the graph.
            edges: List of edges. Each edge is either (i, j) for unit weight
                  or (i, j, weight) for weighted edges.
        """
        self._n_qubits = n_qubits
        self._edges: list[tuple[int, int, float]] = []

        for edge in edges:
            if len(edge) == 2:
                i, j = edge
                weight = 1.0
            else:
                i, j, weight = edge
            self._edges.append((min(i, j), max(i, j), float(weight)))

        self._hamiltonian = self._build_hamiltonian()

    @property
    def n_qubits(self) -> int:
        return self._n_qubits

    @property
    def edges(self) -> list[tuple[int, int]]:
        return [(i, j) for i, j, _ in self._edges]

    @property
    def weighted_edges(self) -> list[tuple[int, int, float]]:
        """Return edges with weights."""
        return self._edges.copy()

    def effective_size(self) -> int:
        return 1 + self._n_qubits + len(self._edges)

    def feature_map(self, bitstring: str) -> NDArray[np.float64]:
        """Compute feature vector for MaxCut.

        Features: [1, s_0, s_1, ..., s_{n-1}, s_i*s_j for each edge]
        where s_i = 1 - 2*x_i (spin representation, +1 for 0, -1 for 1)

        Note: Qiskit bitstrings are reversed (bitstring[0] is qubit n-1),
        so we reverse before processing to get spins[i] = spin of qubit i.
        """
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

        one_body = spins.copy()
        two_body = np.array([spins[i] * spins[j] for i, j, _ in self._edges])

        return np.concatenate([[1.0], one_body, two_body])

    def hamiltonian_coefficient_vector(self) -> NDArray[np.float64]:
        """Return MaxCut coefficient vector.

        c = [-0.5 * Σw, 0, ..., 0, 0.5*w_ij, ...]

        The constant term -0.5*Σw and the coupling terms 0.5*w_ij give:
        E = -0.5*Σw + Σ 0.5*w_ij*s_i*s_j = -Σ w_ij*(1-s_i*s_j)/2 = -cut_value
        """
        total_weight = sum(w for _, _, w in self._edges)
        coupling = np.array([0.5 * w for _, _, w in self._edges])

        return np.concatenate(
            [
                [-0.5 * total_weight],
                np.zeros(self._n_qubits),
                coupling,
            ]
        )

    def get_hamiltonian(self) -> SparsePauliOp:
        return self._hamiltonian

    def _build_hamiltonian(self) -> SparsePauliOp:
        """Build the MaxCut Hamiltonian as SparsePauliOp.

        The MaxCut Hamiltonian is constructed as:
            H = -0.5 * Σ_{(i,j)} w_{ij} * (I - Z_i Z_j)
              = -0.5 * Σ w_{ij} + 0.5 * Σ w_{ij} * Z_i Z_j

        With this formulation, minimizing H corresponds to maximizing the cut.

        Note: The ZZ coefficient must be +0.5*w (positive) for correct optimization.
        A previous implementation incorrectly used -0.5*w, which caused the optimizer
        to find minimum cuts instead of maximum cuts.
        """
        pauli_list = []

        # Add constant term: -0.5 * total_weight
        total_weight = sum(w for _, _, w in self._edges)
        if abs(total_weight) > 1e-10:
            pauli_list.append(("I" * self._n_qubits, -0.5 * total_weight))

        # Add ZZ terms with +0.5 * weight (positive sign is critical)
        for i, j, weight in self._edges:
            z_str = ["I"] * self._n_qubits
            z_str[i] = "Z"
            z_str[j] = "Z"
            pauli_str = "".join(reversed(z_str))
            pauli_list.append((pauli_str, 0.5 * weight))

        if not pauli_list:
            return SparsePauliOp.from_list([("I" * self._n_qubits, 0.0)])

        return SparsePauliOp.from_list(pauli_list).simplify()

    def cut_value(self, bitstring: str) -> float:
        """Compute the cut value for a bitstring.

        Args:
            bitstring: Binary string representation of the partition
                      (Qiskit convention: bitstring[0] is qubit n-1).

        Returns:
            Total weight of edges crossing the partition.
        """
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        bs_reversed = bitstring[::-1]
        cut = 0.0
        for i, j, weight in self._edges:
            if bs_reversed[i] != bs_reversed[j]:
                cut += weight
        return cut
