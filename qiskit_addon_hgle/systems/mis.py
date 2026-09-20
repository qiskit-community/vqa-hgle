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

"""Maximum Independent Set (MIS) system definition for HGLE.

This module implements the MIS-specific feature and coefficient
mappings following the design from hgle_qaoa.
"""

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp

from .base import SystemDefinition


class MISSystem(SystemDefinition):
    """Maximum Independent Set problem system definition.

    For MIS with penalty p, the cost Hamiltonian is:
        H = -Σ_v x_v + p * Σ_{(i,j)} x_i * x_j

    where x_v ∈ {0, 1} indicates if vertex v is in the independent set.

    In spin representation (s_v = 1 - 2*x_v, so x_v = (1-s_v)/2):
        H = -Σ (1-s_v)/2 + p * Σ (1-s_i)(1-s_j)/4
          = constant + Σ (0.5 - 0.25*p*degree(v)) * s_v + 0.25*p * Σ s_i*s_j

    The feature vector is:
        φ(x) = [1, s_0, s_1, ..., s_{n-1}, s_i*s_j for each edge]

    The coefficient vector is:
        c = [constant, 0.5 - 0.25*p*degree(v), ..., 0.25*p, ...]

    Note: In hgle_qaoa, the constant is set to 0 for simplicity.

    Example:
        >>> system = MISSystem(4, [(0,1), (1,2), (2,3)], penalty=2.0)
        >>> coeffs = system.hamiltonian_coefficient_vector()
        >>> coeffs[1]  # node 0 has degree 1
        0.0  # 0.5 - 0.25*2*1 = 0
    """

    def __init__(
        self,
        n_qubits: int,
        edges: list[tuple[int, int]],
        penalty: float = 2.0,
    ):
        """Initialize MIS system.

        Args:
            n_qubits: Number of vertices in the graph.
            edges: List of edges [(i, j), ...].
            penalty: Penalty coefficient for edges in the independent set.
                    Should be > 1 for correct MIS behavior.
        """
        self._n_qubits = n_qubits
        self._edges = [(min(i, j), max(i, j)) for i, j in edges]
        self._penalty = penalty

        self._degree = self._compute_degrees()
        self._hamiltonian = self._build_hamiltonian()

    @property
    def n_qubits(self) -> int:
        return self._n_qubits

    @property
    def edges(self) -> list[tuple[int, int]]:
        return self._edges.copy()

    @property
    def penalty(self) -> float:
        return self._penalty

    def effective_size(self) -> int:
        return 1 + self._n_qubits + len(self._edges)

    def _compute_degrees(self) -> NDArray[np.int64]:
        """Compute degree of each vertex."""
        degrees = np.zeros(self._n_qubits, dtype=np.int64)
        for i, j in self._edges:
            degrees[i] += 1
            degrees[j] += 1
        return degrees

    def feature_map(self, bitstring: str) -> NDArray[np.float64]:
        """Compute feature vector for MIS.

        Features: [1, s_0, s_1, ..., s_{n-1}, s_i*s_j for each edge]
        where s_i = 1 - 2*x_i (spin representation)

        Note: Qiskit bitstrings are reversed (bitstring[0] is qubit n-1),
        so we reverse before processing to get spins[i] = spin of qubit i.
        """
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

        one_body = spins.copy()
        two_body = np.array([spins[i] * spins[j] for i, j in self._edges])

        return np.concatenate([[1.0], one_body, two_body])

    def hamiltonian_coefficient_vector(self) -> NDArray[np.float64]:
        """Return MIS coefficient vector.

        c = [0, 0.5 - 0.25*p*degree(v), ..., 0.25*p, ...]

        Following hgle_qaoa, the constant term is set to 0.
        """
        p = self._penalty

        local_coeffs = np.array([
            0.5 - 0.25 * p * self._degree[v]
            for v in range(self._n_qubits)
        ])
        coupling_coeffs = np.array([0.25 * p for _ in self._edges])

        return np.concatenate([[0.0], local_coeffs, coupling_coeffs])

    def get_hamiltonian(self) -> SparsePauliOp:
        return self._hamiltonian

    def _build_hamiltonian(self) -> SparsePauliOp:
        """Build the MIS Hamiltonian as SparsePauliOp."""
        p = self._penalty
        pauli_list = []

        for v in range(self._n_qubits):
            coeff = 0.5 - 0.25 * p * self._degree[v]
            if abs(coeff) > 1e-10:
                z_str = ["I"] * self._n_qubits
                z_str[v] = "Z"
                pauli_str = "".join(reversed(z_str))
                pauli_list.append((pauli_str, coeff))

        for i, j in self._edges:
            z_str = ["I"] * self._n_qubits
            z_str[i] = "Z"
            z_str[j] = "Z"
            pauli_str = "".join(reversed(z_str))
            pauli_list.append((pauli_str, 0.25 * p))

        if not pauli_list:
            return SparsePauliOp.from_list([("I" * self._n_qubits, 0.0)])

        return SparsePauliOp.from_list(pauli_list).simplify()

    def is_independent_set(self, bitstring: str) -> bool:
        """Check if a bitstring represents a valid independent set.

        Args:
            bitstring: Binary string where '1' means vertex is in the set
                      (Qiskit convention: bitstring[0] is qubit n-1).

        Returns:
            True if no two adjacent vertices are both in the set.
        """
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        # Reverse to get correct qubit indexing
        bs_reversed = bitstring[::-1]
        for i, j in self._edges:
            if bs_reversed[i] == "1" and bs_reversed[j] == "1":
                return False
        return True

    def set_size(self, bitstring: str) -> int:
        """Compute the size of the independent set.

        Args:
            bitstring: Binary string representation (Qiskit convention).

        Returns:
            Number of vertices in the set (count of '1's).

        Note: This counts '1's regardless of ordering, so Qiskit's reversed
        bitstring convention doesn't affect the result.
        """
        return sum(1 for b in bitstring if b == "1")
