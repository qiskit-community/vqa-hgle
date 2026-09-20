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

"""LABS (Low Autocorrelation Binary Sequences) system definition.

This module provides the SystemDefinition for LABS problems, enabling
HGLE optimization of sequences with low autocorrelation.

The LABS problem requires 4-local (ZZZZ) interactions, extending beyond
the standard 2-local Ising model supported by the base HGLE.
"""

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp

from .base import SystemDefinition
from ..utils.labs import (
    labs_hamiltonian,
    labs_energy,
    labs_merit_factor,
    bitstring_to_sequence,
)
from ..features_higher_order import extract_higher_order_structure


class LABSSystem(SystemDefinition):
    """LABS problem system definition.

    The Low Autocorrelation Binary Sequences (LABS) problem seeks to minimize:

        E(s) = Σ_{k=1}^{n-1} C_k²

    where C_k = Σ_i s_i · s_{i+k} is the autocorrelation at lag k.

    This requires up to 4-body ZZZZ interactions in the quantum Hamiltonian.

    Example:
        >>> system = LABSSystem(n=7)
        >>> print(system.n_qubits)
        7
        >>> print(system.n_features)
        # Number of features (1-body + 2-body + 3-body + 4-body terms)
    """

    def __init__(self, n: int):
        """Initialize LABS system.

        Args:
            n: Sequence length (number of qubits). Practical range is 5-20.
        """
        if n < 2:
            raise ValueError(f"LABS requires n >= 2, got {n}")

        self._n = n
        self._hamiltonian = labs_hamiltonian(n)

        # Extract higher-order structure
        self._interactions, self._coefficients, _ = extract_higher_order_structure(
            self._hamiltonian, max_locality=4
        )

        # Build edges list (2-body interactions) for compatibility
        self._edges = [
            (interaction[0], interaction[1])
            for interaction in self._interactions
            if len(interaction) == 2
        ]

    @property
    def n(self) -> int:
        """Sequence length."""
        return self._n

    @property
    def n_qubits(self) -> int:
        """Number of qubits (same as sequence length)."""
        return self._n

    @property
    def edges(self) -> list[tuple[int, int]]:
        """List of 2-body edges (for compatibility with base class)."""
        return self._edges

    @property
    def n_features(self) -> int:
        """Number of features in the feature map."""
        return len(self._interactions)

    @property
    def interactions(self) -> list[tuple[int, ...]]:
        """List of all interaction tuples (including higher-order)."""
        return self._interactions

    def effective_size(self) -> int:
        """Return the effective dimension of the feature space.

        For LABS: number of unique interaction terms (1-body through 4-body).

        Returns:
            Dimension of the feature vector.
        """
        return len(self._interactions)

    def get_hamiltonian(self) -> SparsePauliOp:
        """Return the LABS Hamiltonian as SparsePauliOp."""
        return self._hamiltonian

    @property
    def coefficients(self) -> NDArray[np.float64]:
        """Coefficient vector aligned with interactions."""
        return self._coefficients

    def feature_map(self, bitstring: str) -> NDArray[np.float64]:
        """Compute LABS feature vector for a bitstring.

        Features are products of spin values for each interaction:
            φ_α(x) = ∏_{i ∈ α} s_i  where s_i = 1 - 2*x_i

        Args:
            bitstring: Binary string of length n (Qiskit convention:
                      bitstring[0] is qubit n-1).

        Returns:
            Feature vector of length n_features.
        """
        if len(bitstring) != self._n:
            raise ValueError(
                f"Bitstring length {len(bitstring)} does not match n={self._n}"
            )

        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        # Reverse to get spins[i] = spin of qubit i
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])
        features = np.zeros(len(self._interactions))

        for j, interaction in enumerate(self._interactions):
            features[j] = np.prod([spins[idx] for idx in interaction])

        return features

    def hamiltonian_coefficient_vector(self) -> NDArray[np.float64]:
        """Return coefficient vector for energy computation.

        Returns:
            Coefficients aligned with feature_map output.
        """
        return self._coefficients.copy()

    def evaluate_bitstring(self, bitstring: str) -> dict:
        """Evaluate a bitstring solution for LABS.

        Args:
            bitstring: Binary string of length n.

        Returns:
            Dictionary with:
            - energy: LABS energy E(s)
            - merit_factor: n² / (2·E)
            - sequence: The sequence in {-1, +1} form
        """
        sequence = bitstring_to_sequence(bitstring)
        energy = labs_energy(sequence)
        merit = labs_merit_factor(sequence)

        return {
            "energy": energy,
            "merit_factor": merit,
            "sequence": sequence.tolist(),
        }

    def get_interaction_counts(self) -> dict[str, int]:
        """Count interactions by locality.

        Returns:
            Dictionary with counts for each locality level.
        """
        counts = {"1-body": 0, "2-body": 0, "3-body": 0, "4-body": 0}

        for interaction in self._interactions:
            locality = len(interaction)
            key = f"{locality}-body"
            if key in counts:
                counts[key] += 1

        return counts

    def __repr__(self) -> str:
        counts = self.get_interaction_counts()
        return (
            f"LABSSystem(n={self._n}, features={self.n_features}, "
            f"interactions={counts})"
        )
