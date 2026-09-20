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

"""Base system definition protocol for HGLE.

This module defines the abstract interface that problem-specific systems
must implement to work with HGLE compression.
"""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp


class SystemDefinition(ABC):
    """Abstract base class for problem-specific HGLE systems.

    A SystemDefinition encapsulates the problem-specific aspects of HGLE:
    - How to compute the Hamiltonian coefficient vector
    - How to compute feature vectors from bitstrings
    - The effective dimension of the feature space

    This matches the design from hgle_qaoa where MaxCut and MIS have
    different coefficient vector constructions even though they share
    the same feature structure [1, Z_i, Z_i*Z_j].
    """

    @property
    @abstractmethod
    def n_qubits(self) -> int:
        """Number of qubits in the system."""
        ...

    @property
    @abstractmethod
    def edges(self) -> list[tuple[int, int]]:
        """List of edges (interactions) in the problem."""
        ...

    @abstractmethod
    def effective_size(self) -> int:
        """Return the effective dimension of the feature space.

        For Ising problems: 1 + n_qubits + n_edges
        (constant term + single-qubit terms + two-qubit terms)

        Returns:
            Dimension of the feature vector.
        """
        ...

    @abstractmethod
    def feature_map(self, bitstring: str) -> NDArray[np.float64]:
        """Compute feature vector for a given bitstring.

        The feature vector encodes the problem structure. For Ising models:
        [1, Z_0, Z_1, ..., Z_{n-1}, Z_i*Z_j for each edge]

        Args:
            bitstring: Binary string representation of the state.
                      Qiskit convention: bitstring[0] is qubit (n-1), not qubit 0.
                      Implementations must reverse the bitstring to get correct
                      qubit indexing.

        Returns:
            Feature vector of shape (effective_size,).
        """
        ...

    @abstractmethod
    def hamiltonian_coefficient_vector(self) -> NDArray[np.float64]:
        """Return the Hamiltonian coefficient vector for HGLE.

        This is the key problem-specific method. The coefficient vector
        c is used to compute energies as E = <features, c>.

        For MaxCut: [-0.5*total_weight, 0, ..., 0, 0.5*w_ij, ...]
        For MIS: [constant, 0.5 - 0.25*p*degree(v), ..., 0.25*p, ...]

        Returns:
            Coefficient vector of shape (effective_size,).
        """
        ...

    @abstractmethod
    def get_hamiltonian(self) -> SparsePauliOp:
        """Return the cost Hamiltonian as a SparsePauliOp.

        Returns:
            Qiskit SparsePauliOp representing the cost function.
        """
        ...

    def compute_energy(self, bitstring: str) -> float:
        """Compute energy for a bitstring using the feature representation.

        Args:
            bitstring: Binary string representation of the state.

        Returns:
            Energy value (inner product of features and coefficients).
        """
        features = self.feature_map(bitstring)
        coeffs = self.hamiltonian_coefficient_vector()
        return float(np.dot(features, coeffs))

    def build_feature_matrix(
        self,
        counts: dict[str, int],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Build feature matrix from measurement counts.

        Args:
            counts: Measurement counts {bitstring: count}.

        Returns:
            Tuple of (A, energies, counts_array):
            - A: Feature matrix, shape (n_unique, effective_size)
            - energies: Energy for each unique bitstring
            - counts_array: Count for each unique bitstring
        """
        if not counts:
            return (
                np.array([]).reshape(0, self.effective_size()),
                np.array([]),
                np.array([]),
            )

        n_unique = len(counts)
        coeffs = self.hamiltonian_coefficient_vector()

        A = np.zeros((n_unique, self.effective_size()))
        energies = np.zeros(n_unique)
        counts_array = np.zeros(n_unique)

        for i, (bitstring, count) in enumerate(counts.items()):
            A[i] = self.feature_map(bitstring)
            energies[i] = np.dot(A[i], coeffs)
            counts_array[i] = count

        return A, energies, counts_array
