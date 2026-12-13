# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""End-to-end tests for QAOA with HGLE on Maximum Independent Set problems."""

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from vqa_hgle import (
    HGLE,
    AdaptiveHGLE,
    HGLEConfig,
    HGLESampler,
)
from vqa_hgle.systems import MISSystem


def brute_force_mis(edges: list[tuple[int, int]], n_qubits: int) -> tuple[int, str]:
    """Find optimal MIS solution by brute force enumeration.

    Args:
        edges: List of edges [(i, j), ...].
        n_qubits: Number of vertices.

    Returns:
        Tuple of (max_set_size, optimal_bitstring).
    """
    best_size = -1
    best_bitstring = None

    for i in range(2**n_qubits):
        bitstring = format(i, f"0{n_qubits}b")

        # Check if independent
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1)
        bs_reversed = bitstring[::-1]
        is_valid = True
        for u, v in edges:
            if bs_reversed[u] == "1" and bs_reversed[v] == "1":
                is_valid = False
                break

        if is_valid:
            size = sum(1 for b in bitstring if b == "1")
            if size > best_size:
                best_size = size
                best_bitstring = bitstring

    return best_size, best_bitstring


class TestMISE2E:
    """End-to-end tests for MIS with HGLE."""

    def test_triangle_graph(self):
        """Test MIS on triangle graph (max independent set = 1)."""
        edges = [(0, 1), (1, 2), (0, 2)]
        n_qubits = 3

        optimal_size, _optimal_bs = brute_force_mis(edges, n_qubits)
        assert optimal_size == 1

        system = MISSystem(n_qubits, edges, penalty=2.0)
        cost_op = system.get_hamiltonian()
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=3),
        )

        x0 = np.array([0.5, 0.3])
        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        print("\n=== Triangle Graph MIS ===")
        print(f"Optimal size: {optimal_size}")
        print(f"HGLE final energy: {result.fun:.4f}")

    def test_path_graph(self):
        """Test MIS on path graph (should find alternating pattern)."""
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        n_qubits = 5

        optimal_size, optimal_bs = brute_force_mis(edges, n_qubits)
        print("\n=== Path Graph MIS (5 nodes) ===")
        print(f"Optimal size: {optimal_size}, bitstring: {optimal_bs}")
        assert optimal_size == 3

        system = MISSystem(n_qubits, edges, penalty=3.0)
        cost_op = system.get_hamiltonian()
        ansatz = QAOAAnsatz(cost_op, reps=2)
        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 100})

        print(f"Selected regime: {adaptive.selected_regime}")
        print(f"Final energy: {result.fun:.4f}")
        print(f"Evaluations: {adaptive.eval_count}")

    def test_star_graph(self):
        """Test MIS on star graph (center connected to all leaves)."""
        n_qubits = 6
        edges = [(0, i) for i in range(1, n_qubits)]  # center = 0

        optimal_size, _optimal_bs = brute_force_mis(edges, n_qubits)
        print(f"\n=== Star Graph MIS ({n_qubits} nodes) ===")
        print(f"Optimal size: {optimal_size}")
        assert optimal_size == n_qubits - 1  # all leaves, no center

        system = MISSystem(n_qubits, edges, penalty=2.0)
        cost_op = system.get_hamiltonian()
        ansatz = QAOAAnsatz(cost_op, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        print(f"HGLE eigenvalue: {result.eigenvalue:.4f}")
        print(f"Evaluations: {result.optimizer_evals}")

        # Check solution
        opt_circuit = result.optimal_circuit
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        best_bitstring = max(probs, key=probs.get)

        is_valid = system.is_independent_set(best_bitstring)
        set_size = system.set_size(best_bitstring)
        print(f"Found bitstring: {best_bitstring}")
        print(f"Is valid independent set: {is_valid}")
        print(f"Set size: {set_size}")

    def test_cycle_graph(self):
        """Test MIS on cycle graph."""
        n_qubits = 6
        edges = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]

        optimal_size, _optimal_bs = brute_force_mis(edges, n_qubits)
        print(f"\n=== Cycle Graph MIS ({n_qubits} nodes) ===")
        print(f"Optimal size: {optimal_size}")

        system = MISSystem(n_qubits, edges, penalty=2.5)
        cost_op = system.get_hamiltonian()
        ansatz = QAOAAnsatz(cost_op, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=2048, rank=8, track_diagnostics=True),
        )

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

        print(f"Final energy: {result.fun:.4f}")
        print(f"Evaluations: {hgle.eval_count}")

        if hgle.hes_history:
            print(f"Final HES: {hgle.hes_history[-1]:.3f}")

    def test_random_er_graph(self):
        """Test MIS on random ER graph."""
        np.random.seed(42)
        n_qubits = 8
        edge_prob = 0.3

        edges = []
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if np.random.random() < edge_prob:
                    edges.append((i, j))

        optimal_size, _optimal_bs = brute_force_mis(edges, n_qubits)
        print(f"\n=== Random ER Graph MIS ({n_qubits} nodes, {len(edges)} edges) ===")
        print(f"Optimal size: {optimal_size}")

        system = MISSystem(n_qubits, edges, penalty=2.0)
        cost_op = system.get_hamiltonian()
        ansatz = QAOAAnsatz(cost_op, reps=2)
        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        print(f"HGLE eigenvalue: {result.eigenvalue:.4f}")
        print(f"Selected regime: {result.selected_regime}")
        print(f"Evaluations: {result.optimizer_evals}")

        # Check solution
        opt_circuit = result.optimal_circuit
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        best_bitstring = max(probs, key=probs.get)

        is_valid = system.is_independent_set(best_bitstring)
        set_size = system.set_size(best_bitstring)
        print(f"Found bitstring: {best_bitstring}")
        print(f"Is valid: {is_valid}, Set size: {set_size}")


class TestMISWithSystem:
    """Test MIS using SystemDefinition for feature/coefficient construction."""

    def test_system_feature_matrix(self):
        """Test using MISSystem to build feature matrix for HGLE."""
        edges = [(0, 1), (1, 2), (2, 3)]
        n_qubits = 4

        system = MISSystem(n_qubits, edges, penalty=2.0)

        # Simulate some counts
        counts = {"0000": 50, "1010": 100, "0101": 150, "1001": 75}

        A, energies, counts_arr = system.build_feature_matrix(counts)

        assert A.shape == (4, 8)  # 4 bitstrings, 1+4+3 features
        assert len(energies) == 4
        assert np.sum(counts_arr) == 375

        # Verify energies are computed correctly
        for i, (bs, _) in enumerate(counts.items()):
            expected_energy = system.compute_energy(bs)
            assert np.isclose(energies[i], expected_energy)

    def test_coefficient_vector_matches_hgle_qaoa(self):
        """Test MIS coefficient vector matches hgle_qaoa implementation."""
        edges = [(0, 1), (1, 2)]
        n_qubits = 3
        penalty = 2.0

        system = MISSystem(n_qubits, edges, penalty=penalty)
        coeffs = system.hamiltonian_coefficient_vector()

        # Expected from hgle_qaoa:
        # constant = 0
        # local[v] = 0.5 - 0.25 * p * degree(v)
        # coupling = 0.25 * p

        assert coeffs[0] == 0.0  # constant
        assert np.isclose(coeffs[1], 0.5 - 0.25 * 2.0 * 1)  # node 0, degree 1
        assert np.isclose(coeffs[2], 0.5 - 0.25 * 2.0 * 2)  # node 1, degree 2
        assert np.isclose(coeffs[3], 0.5 - 0.25 * 2.0 * 1)  # node 2, degree 1
        assert np.isclose(coeffs[4], 0.25 * 2.0)  # edge (0,1)
        assert np.isclose(coeffs[5], 0.25 * 2.0)  # edge (1,2)


if __name__ == "__main__":
    print("Running end-to-end MIS tests with HGLE...\n")

    test = TestMISE2E()
    test.test_triangle_graph()
    test.test_path_graph()
    test.test_star_graph()
    test.test_cycle_graph()
    test.test_random_er_graph()

    system_test = TestMISWithSystem()
    system_test.test_system_feature_matrix()
    system_test.test_coefficient_vector_matches_hgle_qaoa()

    print("\n✓ All MIS tests completed!")
