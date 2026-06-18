"""Market Split (Number Partitioning) problem utilities.

The Market Split problem seeks to divide a set of items with given values
into two subsets such that the difference in total values is minimized.

Given values v_1, v_2, ..., v_n, find partition S, S̄ minimizing:
    |Σ_{i∈S} v_i - Σ_{i∈S̄} v_i|

This is equivalent to minimizing (Σ v_i z_i)² where z_i ∈ {-1, +1}.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import SparsePauliOp


def market_split_hamiltonian(
    values: list[float] | NDArray[np.float64],
    normalize: bool = True,
) -> SparsePauliOp:
    """Create the Market Split Hamiltonian.

    The Hamiltonian is H = (Σ v_i Z_i)² = Σ_{i,j} v_i v_j Z_i Z_j

    Minimizing H minimizes the squared difference between subset sums.

    Args:
        values: List of item values [v_1, v_2, ..., v_n].
        normalize: If True, normalize values by their sum to improve
            numerical stability. Default True.

    Returns:
        SparsePauliOp representing the Market Split cost function.

    Example:
        >>> values = [3, 1, 1, 2, 2, 1]  # Total = 10, optimal split = 5, 5
        >>> H = market_split_hamiltonian(values)
        >>> print(H.num_qubits)
        6
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)

    if n < 2:
        raise ValueError(f"Market Split requires at least 2 items, got {n}")

    if normalize and np.sum(np.abs(values)) > 0:
        values = values / np.sum(np.abs(values))

    pauli_list = []

    # H = (Σ v_i Z_i)² = Σ_i v_i² + Σ_{i≠j} v_i v_j Z_i Z_j
    # The diagonal terms v_i² Z_i² = v_i² (constant) contribute to offset
    # We include them as identity for completeness

    # Constant term: Σ v_i²
    constant = np.sum(values**2)
    pauli_list.append(("I" * n, constant))

    # ZZ terms: 2 * v_i * v_j for i < j (factor of 2 from symmetry)
    for i in range(n):
        for j in range(i + 1, n):
            coeff = 2.0 * values[i] * values[j]
            if abs(coeff) > 1e-12:
                z_str = ["I"] * n
                z_str[n - 1 - i] = "Z"
                z_str[n - 1 - j] = "Z"
                pauli_list.append(("".join(z_str), coeff))

    return SparsePauliOp.from_list(pauli_list).simplify()


def market_split_imbalance(
    assignment: list[int] | NDArray | str,
    values: list[float] | NDArray[np.float64],
) -> float:
    """Compute the imbalance (difference) for a given assignment.

    Args:
        assignment: Binary assignment where 0 = subset S, 1 = subset S̄.
            Can be a list, array, or bitstring.
        values: Item values.

    Returns:
        Signed imbalance: sum(S) - sum(S̄). Optimal is 0.

    Example:
        >>> values = [3, 1, 1, 2, 2, 1]
        >>> assignment = [0, 0, 1, 1, 0, 1]  # S={3,1,2}, S̄={1,2,1}
        >>> imbalance = market_split_imbalance(assignment, values)
        >>> print(imbalance)  # 6 - 4 = 2
        2.0
    """
    values = np.asarray(values, dtype=np.float64)

    if isinstance(assignment, str):
        assignment = [int(b) for b in assignment]

    assignment = np.asarray(assignment)
    n = len(values)

    if len(assignment) != n:
        raise ValueError(
            f"Assignment length {len(assignment)} does not match values length {n}"
        )

    # Convert to spins: 0 -> +1 (subset S), 1 -> -1 (subset S̄)
    spins = 1 - 2 * assignment

    # Imbalance = Σ v_i * s_i = sum(S) - sum(S̄)
    return float(np.dot(values, spins))


def market_split_energy(
    assignment: list[int] | NDArray | str,
    values: list[float] | NDArray[np.float64],
    normalize: bool = True,
) -> float:
    """Compute the Market Split energy (squared imbalance).

    This matches the Hamiltonian expectation value.

    Args:
        assignment: Binary assignment (0 or 1 for each item).
        values: Item values.
        normalize: Use same normalization as Hamiltonian.

    Returns:
        Energy = imbalance². Optimal is 0.
    """
    values = np.asarray(values, dtype=np.float64)

    if normalize and np.sum(np.abs(values)) > 0:
        values = values / np.sum(np.abs(values))

    imbalance = market_split_imbalance(assignment, values)
    return imbalance**2


def market_split_subset_sums(
    assignment: list[int] | NDArray | str,
    values: list[float] | NDArray[np.float64],
) -> tuple[float, float]:
    """Compute the sum of each subset.

    Args:
        assignment: Binary assignment (0 = S, 1 = S̄).
        values: Item values.

    Returns:
        Tuple (sum_S, sum_S_bar) of subset sums.
    """
    values = np.asarray(values, dtype=np.float64)

    if isinstance(assignment, str):
        assignment = [int(b) for b in assignment]

    assignment = np.asarray(assignment)

    sum_s = np.sum(values[assignment == 0])
    sum_s_bar = np.sum(values[assignment == 1])

    return float(sum_s), float(sum_s_bar)


def brute_force_market_split(
    values: list[float] | NDArray[np.float64],
) -> tuple[float, str, float, float]:
    """Find optimal Market Split by brute force enumeration.

    Args:
        values: Item values.

    Returns:
        Tuple of (min_imbalance, best_bitstring, sum_S, sum_S_bar).

    Example:
        >>> values = [3, 1, 1, 2, 2, 1]
        >>> imbalance, bitstring, s1, s2 = brute_force_market_split(values)
        >>> print(f"Imbalance: {imbalance}, Sums: {s1}, {s2}")
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)

    if n > 25:
        raise ValueError(f"Brute force not feasible for n={n} > 25")

    best_imbalance = float("inf")
    best_bitstring = None
    best_sums = (0.0, 0.0)

    for x in range(2**n):
        bitstring = format(x, f"0{n}b")
        assignment = [int(b) for b in bitstring]

        sum_s, sum_s_bar = market_split_subset_sums(assignment, values)
        imbalance = abs(sum_s - sum_s_bar)

        if imbalance < best_imbalance:
            best_imbalance = imbalance
            best_bitstring = bitstring
            best_sums = (sum_s, sum_s_bar)

    return best_imbalance, best_bitstring, best_sums[0], best_sums[1]


def bitstring_to_assignment(bitstring: str, n_qubits: int) -> NDArray[np.int64]:
    """Convert a Qiskit bitstring to assignment array.

    In Qiskit convention, bitstring[i] corresponds to qubit n-1-i.

    Args:
        bitstring: Binary string from Qiskit measurement.
        n_qubits: Number of qubits.

    Returns:
        Assignment array where index i corresponds to item i.
    """
    assignment = np.zeros(n_qubits, dtype=np.int64)
    for i in range(n_qubits):
        assignment[i] = int(bitstring[n_qubits - 1 - i])
    return assignment


def generate_random_values(
    n: int,
    low: float = 1.0,
    high: float = 100.0,
    seed: int | None = None,
    integer: bool = True,
) -> NDArray[np.float64]:
    """Generate random item values for Market Split.

    Args:
        n: Number of items.
        low: Minimum value.
        high: Maximum value.
        seed: Random seed for reproducibility.
        integer: If True, generate integer values.

    Returns:
        Array of random values.

    Example:
        >>> values = generate_random_values(10, seed=42)
        >>> print(values)
    """
    rng = np.random.default_rng(seed)

    if integer:
        return rng.integers(int(low), int(high) + 1, size=n).astype(np.float64)
    else:
        return rng.uniform(low, high, size=n)


__all__ = [
    "market_split_hamiltonian",
    "market_split_imbalance",
    "market_split_energy",
    "market_split_subset_sums",
    "brute_force_market_split",
    "bitstring_to_assignment",
    "generate_random_values",
]
