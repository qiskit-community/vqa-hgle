"""Market Split (Number Partitioning) system definition.

This module provides the SystemDefinition for Market Split problems,
enabling HGLE optimization for balanced partitioning of items.

The Market Split problem is a 2-local Ising problem with ZZ interactions,
making it well-suited for HGLE optimization.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp

from .base import SystemDefinition
from ..utils.market_split import (
    market_split_hamiltonian,
    market_split_imbalance,
    market_split_energy,
    market_split_subset_sums,
)


class MarketSplitSystem(SystemDefinition):
    """Market Split problem system definition.

    The Market Split (Number Partitioning) problem seeks to divide items
    with values v_1, ..., v_n into two subsets S and S̄ minimizing:

        |Σ_{i∈S} v_i - Σ_{i∈S̄} v_i|

    The Hamiltonian is H = (Σ v_i Z_i)² = Σ_{i,j} v_i v_j Z_i Z_j

    This is a 2-local Ising Hamiltonian, ideal for HGLE.

    Attributes:
        values: Item values.
        n_qubits: Number of items/qubits.
        hamiltonian: SparsePauliOp representing the cost function.

    Example:
        >>> values = [3, 1, 1, 2, 2, 1]  # Total = 10
        >>> system = MarketSplitSystem(values)
        >>> print(system.n_qubits)
        6
        >>> result = system.evaluate_bitstring("010101")
        >>> print(result["imbalance"])
    """

    def __init__(
        self,
        values: list[float] | NDArray[np.float64],
        normalize: bool = True,
    ):
        """Initialize Market Split system.

        Args:
            values: Item values [v_1, v_2, ..., v_n].
            normalize: If True, normalize values for numerical stability.
        """
        self._values = np.asarray(values, dtype=np.float64)
        self._n = len(self._values)
        self._normalize = normalize

        if self._n < 2:
            raise ValueError(f"Market Split requires at least 2 items, got {self._n}")

        self._hamiltonian = market_split_hamiltonian(self._values, normalize=normalize)

        # Build edges list (all pairs for ZZ interactions)
        self._edges = [(i, j) for i in range(self._n) for j in range(i + 1, self._n)]

    @property
    def values(self) -> NDArray[np.float64]:
        """Item values."""
        return self._values.copy()

    @property
    def n_qubits(self) -> int:
        """Number of qubits (items)."""
        return self._n

    @property
    def edges(self) -> list[tuple[int, int]]:
        """List of edges (all pairs for ZZ interactions)."""
        return self._edges

    def effective_size(self) -> int:
        """Return the effective dimension of the feature space.

        For Market Split: n single-qubit features + n(n-1)/2 pair features.

        Returns:
            Dimension of the feature vector.
        """
        # 1 (constant) + n (Z terms, though they're 0) + n(n-1)/2 (ZZ terms)
        # Actually for Ising: n + n(n-1)/2 = n(n+1)/2
        return self._n + len(self._edges)

    def get_hamiltonian(self) -> SparsePauliOp:
        """Return the Market Split Hamiltonian as SparsePauliOp."""
        return self._hamiltonian

    def feature_map(self, bitstring: str) -> NDArray[np.float64]:
        """Compute feature vector for a bitstring.

        Features are [Z_0, Z_1, ..., Z_{n-1}, Z_0Z_1, Z_0Z_2, ..., Z_{n-2}Z_{n-1}]

        Args:
            bitstring: Binary string of length n (Qiskit convention:
                      bitstring[0] is qubit n-1).

        Returns:
            Feature vector.
        """
        if len(bitstring) != self._n:
            raise ValueError(
                f"Bitstring length {len(bitstring)} does not match n={self._n}"
            )

        # Convert to spins: '0' -> +1, '1' -> -1
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
        # Reverse to get spins[i] = spin of qubit i
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])

        # Single-qubit features (Z_i)
        single_features = spins.copy()

        # Two-qubit features (Z_i Z_j)
        pair_features = np.array([spins[i] * spins[j] for i, j in self._edges])

        return np.concatenate([single_features, pair_features])

    def hamiltonian_coefficient_vector(self) -> NDArray[np.float64]:
        """Return coefficient vector for energy computation.

        Returns:
            Coefficients aligned with feature_map output.
        """
        values = self._values.copy()
        if self._normalize and np.sum(np.abs(values)) > 0:
            values = values / np.sum(np.abs(values))

        # Single-qubit coefficients are 0 (no Z terms in H = (Σ v_i Z_i)²)
        single_coeffs = np.zeros(self._n)

        # Pair coefficients: 2 * v_i * v_j
        pair_coeffs = np.array([2 * values[i] * values[j] for i, j in self._edges])

        return np.concatenate([single_coeffs, pair_coeffs])

    def evaluate_bitstring(self, bitstring: str) -> dict:
        """Evaluate a bitstring solution for Market Split.

        Args:
            bitstring: Binary string of length n (Qiskit convention).

        Returns:
            Dictionary with:
            - imbalance: Absolute difference |sum_S - sum_S̄|
            - signed_imbalance: Signed difference sum_S - sum_S̄
            - sum_s: Sum of subset S (items with bit 0)
            - sum_s_bar: Sum of subset S̄ (items with bit 1)
            - energy: Hamiltonian energy (squared imbalance)
            - assignment: List showing which subset each item is in
        """
        if len(bitstring) != self._n:
            raise ValueError(
                f"Bitstring length {len(bitstring)} does not match n={self._n}"
            )

        # Convert Qiskit bitstring to assignment
        # In Qiskit: bitstring[i] is qubit n-1-i
        assignment = [int(bitstring[self._n - 1 - i]) for i in range(self._n)]

        sum_s, sum_s_bar = market_split_subset_sums(assignment, self._values)
        signed_imbalance = market_split_imbalance(assignment, self._values)
        energy = market_split_energy(assignment, self._values, normalize=self._normalize)

        return {
            "imbalance": abs(signed_imbalance),
            "signed_imbalance": signed_imbalance,
            "sum_s": sum_s,
            "sum_s_bar": sum_s_bar,
            "energy": energy,
            "assignment": assignment,
            "subset_s": [i for i, a in enumerate(assignment) if a == 0],
            "subset_s_bar": [i for i, a in enumerate(assignment) if a == 1],
        }

    @property
    def total_value(self) -> float:
        """Total sum of all item values."""
        return float(np.sum(self._values))

    @property
    def target_sum(self) -> float:
        """Target sum for each subset (half of total)."""
        return self.total_value / 2

    def get_interaction_counts(self) -> dict[str, int]:
        """Count interactions by type.

        Returns:
            Dictionary with counts for each interaction type.
        """
        return {
            "1-body": 0,  # No Z terms in the Hamiltonian
            "2-body": len(self._edges),
            "constant": 1,
        }

    def __repr__(self) -> str:
        return (
            f"MarketSplitSystem(n={self._n}, "
            f"total_value={self.total_value:.2f}, "
            f"target_sum={self.target_sum:.2f})"
        )
