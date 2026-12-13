#!/usr/bin/env python3
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""
Example: Solving Maximum Independent Set (MIS) with HGLE-optimized QAOA

The Maximum Independent Set problem finds the largest subset of vertices
in a graph such that no two vertices in the subset are adjacent.

MIS Hamiltonian: H = -A·Σᵢ Zᵢ + B·Σ_(i,j)∈E (1 + Zᵢ)(1 + Zⱼ)/4

Where:
- A: Reward for including a vertex
- B: Penalty for adjacent vertices (B > A ensures feasibility)

Usage:
    python examples/mis_example.py
"""

import numpy as np
from scipy.optimize import minimize

from qiskit.quantum_info import SparsePauliOp, Statevector

from _utils import create_qaoa_ansatz

from vqa_hgle import (
    HGLE,
    AdaptiveHGLE,
    HGLEConfig,
    HGLESampler,
)
from vqa_hgle.systems import MISSystem


def get_sampler(use_aer=False):
    """Get a sampler for QAOA circuits.

    Args:
        use_aer: If True, try to use AerSampler (requires decomposed circuits).
                 If False, use StatevectorSampler which handles QAOA ansatz directly.

    Note: QAOAAnsatz uses matrix exponentials that AerSampler doesn't understand
    directly. For AerSampler, circuits must be decomposed first.
    StatevectorSampler handles QAOA ansatz natively without decomposition.
    """
    if use_aer:
        try:
            from qiskit_aer.primitives import SamplerV2 as AerSampler
            return AerSampler()
        except ImportError:
            pass
    from qiskit.primitives import StatevectorSampler
    return StatevectorSampler()


def create_mis_hamiltonian(
    edges: list[tuple[int, int]],
    n_qubits: int,
    penalty: float = 2.0,
) -> SparsePauliOp:
    """Create MIS Hamiltonian.

    H = -Σᵢ Zᵢ + penalty·Σ_(i,j)∈E (1 + Zᵢ + Zⱼ + ZᵢZⱼ)/4

    Minimizing H maximizes the independent set size while penalizing
    adjacent vertex pairs.

    Args:
        edges: List of edges [(i, j), ...].
        n_qubits: Number of vertices.
        penalty: Penalty weight for constraint violations (should be > 1).

    Returns:
        SparsePauliOp for MIS.
    """
    pauli_list = []

    # Reward term: -Σᵢ Zᵢ (selecting vertex i gives energy -1)
    for i in range(n_qubits):
        z_str = ["I"] * n_qubits
        z_str[n_qubits - 1 - i] = "Z"
        pauli_list.append(("".join(z_str), -1.0))

    # Penalty term for each edge
    for i, j in edges:
        # (1 + Zᵢ)(1 + Zⱼ)/4 = (1 + Zᵢ + Zⱼ + ZᵢZⱼ)/4
        # Constant term
        pauli_list.append(("I" * n_qubits, penalty / 4))

        # Zᵢ term
        z_str = ["I"] * n_qubits
        z_str[n_qubits - 1 - i] = "Z"
        pauli_list.append(("".join(z_str), penalty / 4))

        # Zⱼ term
        z_str = ["I"] * n_qubits
        z_str[n_qubits - 1 - j] = "Z"
        pauli_list.append(("".join(z_str), penalty / 4))

        # ZᵢZⱼ term
        z_str = ["I"] * n_qubits
        z_str[n_qubits - 1 - i] = "Z"
        z_str[n_qubits - 1 - j] = "Z"
        pauli_list.append(("".join(z_str), penalty / 4))

    return SparsePauliOp.from_list(pauli_list).simplify()


def is_independent_set(bitstring: str, edges: list[tuple[int, int]]) -> bool:
    """Check if a bitstring represents a valid independent set."""
    n = len(bitstring)
    for i, j in edges:
        # Both vertices selected (bit = 0 means selected in our encoding)
        if bitstring[n - 1 - i] == "0" and bitstring[n - 1 - j] == "0":
            return False
    return True


def get_set_size(bitstring: str) -> int:
    """Count vertices in the set (0 = selected)."""
    return bitstring.count("0")


def brute_force_mis(edges: list[tuple[int, int]], n_qubits: int) -> tuple[int, str]:
    """Find optimal MIS by brute force."""
    best_size = 0
    best_bitstring = None

    for x in range(2**n_qubits):
        bitstring = format(x, f"0{n_qubits}b")
        if is_independent_set(bitstring, edges):
            size = get_set_size(bitstring)
            if size > best_size:
                best_size = size
                best_bitstring = bitstring

    return best_size, best_bitstring


def example_triangle_graph():
    """Example: MIS on a triangle graph (K3)."""
    print("\n" + "=" * 60)
    print("Example: Triangle Graph (K3)")
    print("=" * 60)

    edges = [(0, 1), (1, 2), (0, 2)]
    n_qubits = 3

    print(f"Graph: {n_qubits} vertices, {len(edges)} edges")
    print(f"Edges: {edges}")

    # Optimal MIS for triangle is 1 (any single vertex)
    opt_size, opt_bs = brute_force_mis(edges, n_qubits)
    print(f"Optimal MIS size: {opt_size}")

    # Higher penalty ensures constraint satisfaction
    cost_op = create_mis_hamiltonian(edges, n_qubits, penalty=4.0)
    ansatz = create_qaoa_ansatz(cost_op, reps=3)
    sampler = get_sampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=1024, rank=5, track_diagnostics=True),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with COBYLA...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

    # Analyze solution
    opt_circuit = ansatz.assign_parameters(result.x)
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)

    is_valid = is_independent_set(best_bitstring, edges)
    set_size = get_set_size(best_bitstring) if is_valid else 0

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Best bitstring: {best_bitstring}")
    print(f"  Valid independent set: {is_valid}")
    print(f"  Set size: {set_size} / {opt_size} (optimal)")
    print(f"  Evaluations: {hgle.eval_count}")
    print(f"  Mean κ_r: {np.mean(hgle.kappa_history):.4f}")

    return result.fun


def example_star_graph():
    """Example: MIS on a star graph."""
    print("\n" + "=" * 60)
    print("Example: Star Graph (5 vertices)")
    print("=" * 60)

    # Star graph: center vertex 0 connected to all others
    n_qubits = 5
    edges = [(0, i) for i in range(1, n_qubits)]

    print(f"Graph: {n_qubits} vertices, {len(edges)} edges (star topology)")
    print(f"Edges: {edges}")

    # Optimal MIS for star is n-1 (all leaves)
    opt_size, opt_bs = brute_force_mis(edges, n_qubits)
    print(f"Optimal MIS size: {opt_size}")

    # Higher penalty for constraint satisfaction
    cost_op = create_mis_hamiltonian(edges, n_qubits, penalty=3.0)
    ansatz = create_qaoa_ansatz(cost_op, reps=3)
    sampler = get_sampler()

    adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with AdaptiveHGLE...")
    result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 200})

    opt_circuit = ansatz.assign_parameters(result.x)
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)

    is_valid = is_independent_set(best_bitstring, edges)
    set_size = get_set_size(best_bitstring) if is_valid else 0

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Selected regime: {adaptive.selected_regime}")
    print(f"  Best bitstring: {best_bitstring}")
    print(f"  Valid independent set: {is_valid}")
    print(f"  Set size: {set_size} / {opt_size} (optimal)")
    print(f"  Evaluations: {adaptive.eval_count}")

    return result.fun


def example_cycle_graph():
    """Example: MIS on a cycle graph."""
    print("\n" + "=" * 60)
    print("Example: Cycle Graph (6 vertices)")
    print("=" * 60)

    n_qubits = 6
    edges = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]

    print(f"Graph: {n_qubits} vertices, {len(edges)} edges (cycle)")
    print(f"Edges: {edges}")

    opt_size, opt_bs = brute_force_mis(edges, n_qubits)
    print(f"Optimal MIS size: {opt_size}")

    # Use QAOA ansatz - specifically designed for combinatorial optimization
    # and encodes the problem structure in the mixer/cost operators
    cost_op = create_mis_hamiltonian(edges, n_qubits, penalty=2.0)
    ansatz = create_qaoa_ansatz(cost_op, reps=3)  # Deeper circuit for better exploration
    sampler = get_sampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=1024, rank=10, track_diagnostics=True),
    )

    np.random.seed(123)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with QAOA ansatz (depth=3)...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 200})

    opt_circuit = ansatz.assign_parameters(result.x)
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)

    is_valid = is_independent_set(best_bitstring, edges)
    set_size = get_set_size(best_bitstring) if is_valid else 0

    print(f"\nResults:")
    print(f"  HGLE energy: {result.fun:.4f}")
    print(f"  Best bitstring: {best_bitstring}")
    print(f"  Valid independent set: {is_valid}")
    print(f"  Set size: {set_size} / {opt_size} (optimal)")
    print(f"  Evaluations: {hgle.eval_count}")
    print(f"  Mean κ_r: {np.mean(hgle.kappa_history):.4f}")

    if hgle.hes_history:
        print(f"  Mean HES: {np.mean(hgle.hes_history):.3f}")

    return result.fun


def example_random_graph():
    """Example: MIS on a random graph."""
    print("\n" + "=" * 60)
    print("Example: Random Graph (8 vertices, p=0.3)")
    print("=" * 60)

    n_qubits = 8
    np.random.seed(42)

    # Generate random edges
    edges = []
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if np.random.random() < 0.3:
                edges.append((i, j))

    print(f"Graph: {n_qubits} vertices, {len(edges)} edges")

    opt_size, opt_bs = brute_force_mis(edges, n_qubits)
    print(f"Optimal MIS size: {opt_size}")

    # Higher penalty for constraint satisfaction on denser graph
    cost_op = create_mis_hamiltonian(edges, n_qubits, penalty=3.0)

    # Use QAOA ansatz - better suited for combinatorial optimization than EfficientSU2
    ansatz = create_qaoa_ansatz(cost_op, reps=4)
    sampler = get_sampler()

    hgle = HGLE(sampler, ansatz, optimizer="adaptive")

    print(f"\nOptimizing with HGLE class...")
    hgle_result = hgle.compute_minimum_eigenvalue(cost_op)

    # Analyze solution
    opt_circuit = hgle_result.optimal_circuit
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)

    is_valid = is_independent_set(best_bitstring, edges)
    set_size = get_set_size(best_bitstring) if is_valid else 0

    print(f"\nResults:")
    print(f"  HGLE energy: {hgle_result.eigenvalue:.4f}")
    print(f"  Selected regime: {hgle_result.selected_regime}")
    print(f"  Best bitstring: {best_bitstring}")
    print(f"  Valid independent set: {is_valid}")
    print(f"  Set size: {set_size} / {opt_size} (optimal)")
    print(f"  Approximation ratio: {set_size / opt_size:.3f}")
    print(f"  Evaluations: {hgle_result.optimizer_evals}")
    print(f"  Time: {hgle_result.optimizer_time:.2f}s")

    return hgle_result.eigenvalue


def example_mis_system():
    """Example: Using MISSystem class.

    Note: MISSystem uses a different encoding where '1' = selected.
    This example demonstrates the MISSystem API while using the same
    Hamiltonian formulation as other examples for consistency.
    """
    print("\n" + "=" * 60)
    print("Example: Using MISSystem Class")
    print("=" * 60)

    # 4-vertex path graph: 0-1-2-3
    edges = [(0, 1), (1, 2), (2, 3)]
    n_qubits = 4

    # Create MIS system for feature dimension info
    system = MISSystem(n_qubits=n_qubits, edges=edges, penalty=3.0)

    print(f"Graph: {n_qubits} vertices (path), {len(edges)} edges")
    print(f"Feature dimension: {system.effective_size()}")

    opt_size, opt_bs = brute_force_mis(edges, n_qubits)
    print(f"Optimal MIS size: {opt_size}")

    # Use the same Hamiltonian formulation as other examples
    # (encoding: 0 = selected, 1 = not selected)
    cost_op = create_mis_hamiltonian(edges, n_qubits, penalty=3.0)
    ansatz = create_qaoa_ansatz(cost_op, reps=3)
    sampler = get_sampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=1024, rank=8),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 200})

    # Evaluate solution
    opt_circuit = ansatz.assign_parameters(result.x)
    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()
    best_bitstring = max(probs, key=probs.get)

    is_valid = is_independent_set(best_bitstring, edges)
    set_size = get_set_size(best_bitstring) if is_valid else 0

    print(f"\nResults:")
    print(f"  Optimizer energy: {result.fun:.4f}")
    print(f"  Best bitstring: {best_bitstring}")
    print(f"  Valid independent set: {is_valid}")
    print(f"  Set size: {set_size} / {opt_size} (optimal)")

    return result.fun


def example_convergence_tracking():
    """Example: Tracking convergence for MIS optimization."""
    print("\n" + "=" * 60)
    print("Example: MIS Convergence Tracking")
    print("=" * 60)

    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (1, 3)]
    n_qubits = 5

    opt_size, _ = brute_force_mis(edges, n_qubits)
    print(f"Graph: {n_qubits} vertices, {len(edges)} edges")
    print(f"Optimal MIS size: {opt_size}")

    cost_op = create_mis_hamiltonian(edges, n_qubits, penalty=2.0)
    # QAOA ansatz is the right choice for combinatorial problems like MIS
    ansatz = create_qaoa_ansatz(cost_op, reps=3)
    sampler = get_sampler()

    hgle = HGLESampler(
        sampler,
        ansatz,
        cost_op,
        config=HGLEConfig(n_samples=512, rank=8, track_diagnostics=True),
    )

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    print(f"\nOptimizing with QAOA ansatz...")
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

    # Convergence analysis
    print(f"\nConvergence Summary:")
    print(f"  Evaluations: {hgle.eval_count}")
    print(f"  Initial energy: {hgle.energy_history[0]:.4f}")
    print(f"  Final energy: {hgle.energy_history[-1]:.4f}")
    print(f"  Best energy: {min(hgle.energy_history):.4f}")
    print(f"  Improvement: {hgle.energy_history[0] - min(hgle.energy_history):.4f}")

    print(f"\nCompression (κ_r):")
    print(f"  Initial: {hgle.kappa_history[0]:.4f}")
    print(f"  Final: {hgle.kappa_history[-1]:.4f}")
    print(f"  Mean: {np.mean(hgle.kappa_history):.4f}")
    print(f"  Min: {min(hgle.kappa_history):.4f}")

    if hgle.hes_history:
        print(f"\nHES Diagnostics:")
        print(f"  Initial: {hgle.hes_history[0]:.3f}")
        print(f"  Final: {hgle.hes_history[-1]:.3f}")
        print(f"  Mean: {np.mean(hgle.hes_history):.3f}")

    return result.fun


def main():
    print("=" * 60)
    print("HGLE-QAOA Maximum Independent Set Examples")
    print("=" * 60)

    example_triangle_graph()
    example_star_graph()
    example_cycle_graph()
    example_random_graph()
    example_mis_system()
    example_convergence_tracking()

    print("\n" + "=" * 60)
    print("All MIS examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
