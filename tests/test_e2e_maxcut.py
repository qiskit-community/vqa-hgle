# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""End-to-end tests for QAOA with HGLE on MaxCut problems."""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from vqa_hgle import (
    HGLE,
    AdaptiveHGLE,
    HGLEConfig,
    HGLESampler,
)
from vqa_hgle.utils import maxcut_operator

from .conftest import decompose_qaoa_circuit, get_fast_sampler

GraphEdge = tuple[int, int] | tuple[int, int, float | int]


def brute_force_maxcut(
    edges: list[GraphEdge],
    n_qubits: int,
) -> tuple[float, str | None]:
    """Find optimal MaxCut solution by brute force enumeration.

    Args:
        edges: List of edges [(i, j), ...] or [(i, j, weight), ...]
        n_qubits: Number of nodes in the graph.

    Returns:
        Tuple of (optimal_cut_value, optimal_bitstring).
    """
    best_cut = -np.inf
    best_bitstring = None

    for i in range(2**n_qubits):
        bitstring = format(i, f"0{n_qubits}b")
        cut_value = 0.0

        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1)
        bs_reversed = bitstring[::-1]
        for edge in edges:
            if len(edge) == 2:
                u, v = edge
                weight = 1.0
            else:
                u, v, weight = edge

            if bs_reversed[u] != bs_reversed[v]:
                cut_value += weight

        if cut_value > best_cut:
            best_cut = cut_value
            best_bitstring = bitstring

    return best_cut, best_bitstring


class TestMaxCutE2E:
    """End-to-end tests for MaxCut with HGLE."""

    def test_triangle_graph_hgle_sampler(self):
        """Test HGLE on a simple triangle graph using HGLESampler."""
        edges = [(0, 1), (1, 2), (0, 2)]
        n_qubits = 3

        optimal_cut, optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        assert optimal_cut == 2.0

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        # Note: For small systems (<=6 qubits), StatevectorSampler is acceptable.
        # For larger systems, use AerSampler with decomposed circuits.
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=3),
        )

        x0 = np.array([0.5, 0.3])
        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 100})

        print("\n=== Triangle Graph (3 nodes) ===")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Optimal bitstring: {optimal_bitstring}")
        print(f"HGLE final energy: {result.fun:.4f}")
        print(f"HGLE optimal params: {result.x}")
        print(f"Evaluations: {hgle.eval_count}")
        print(f"Final κ_r: {hgle.kappa_history[-1]:.4f}")

        assert result.fun < 0

    def test_4node_graph_hgle_sampler(self):
        """Test HGLE on a 4-node graph (square with diagonal)."""
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
        n_qubits = 4

        optimal_cut, optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        print("\n=== 4-Node Graph ===")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Optimal bitstring: {optimal_bitstring}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        # Note: StatevectorSampler is acceptable for small systems (<=6 qubits)
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, rank=5),
        )

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

        print(f"HGLE final energy: {result.fun:.4f}")
        print(f"Evaluations: {hgle.eval_count}")

        if hgle.hes_history:
            print(f"HES scores: {[f'{h:.2f}' for h in hgle.hes_history[-3:]]}")

    def test_5node_random_graph_adaptive(self):
        """Test AdaptiveHGLE on a 5-node random graph."""
        np.random.seed(42)
        n_qubits = 5

        edges = []
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if np.random.random() < 0.5:
                    edges.append((i, j))

        if len(edges) < 3:
            edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]

        optimal_cut, optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        print("\n=== 5-Node Random Graph ===")
        print(f"Edges: {edges}")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Optimal bitstring: {optimal_bitstring}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        # Note: StatevectorSampler is acceptable for small systems (<=6 qubits)
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler()

        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op)

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 100})

        print(f"Selected regime: {adaptive.selected_regime}")
        print(f"Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
        print(f"Bottleneck: {adaptive.pilot_diagnostics.bottleneck}")
        print(f"HGLE final energy: {result.fun:.4f}")
        print(f"Evaluations: {adaptive.eval_count}")

    def test_6node_graph_full_hgle(self):
        """Test full HGLE class on a 6-node graph.

        Note: For systems >6 qubits, use AerSampler with decomposed circuits
        for better performance. StatevectorSampler uses scipy matrix exponentials
        which are extremely slow for QAOA circuits.
        """
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3), (1, 4), (2, 5)]
        n_qubits = 6

        optimal_cut, optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        print("\n=== 6-Node Graph (Hexagon + diagonals) ===")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Optimal bitstring: {optimal_bitstring}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        # Note: StatevectorSampler is acceptable for small systems (<=6 qubits)
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        print(f"HGLE eigenvalue: {result.eigenvalue:.4f}")
        print(f"Selected regime: {result.selected_regime}")
        print(f"Evaluations: {result.optimizer_evals}")
        print(f"Time: {result.optimizer_time:.2f}s")

        if result.diagnostics:
            print(f"Final HES: {result.diagnostics.hes:.3f}")

    def test_weighted_maxcut(self):
        """Test HGLE on a weighted MaxCut problem."""
        edges = [
            (0, 1, 2.0),
            (1, 2, 1.5),
            (2, 3, 1.0),
            (3, 0, 0.5),
            (0, 2, 3.0),
        ]
        n_qubits = 4

        optimal_cut, optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        print("\n=== Weighted 4-Node Graph ===")
        print(f"Edges with weights: {edges}")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Optimal bitstring: {optimal_bitstring}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=2048, rank=6),
        )

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

        print(f"HGLE final energy: {result.fun:.4f}")
        print(f"Evaluations: {hgle.eval_count}")

    def test_approximation_ratio(self):
        """Test that HGLE achieves reasonable approximation ratio."""
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
        n_qubits = 4

        optimal_cut, _ = brute_force_maxcut(edges, n_qubits)

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=3)
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler()

        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        opt_circuit = result.optimal_circuit
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        best_bitstring = max(probs, key=probs.get)

        cut_value = 0.0
        for i, j in edges:
            if best_bitstring[-(i + 1)] != best_bitstring[-(j + 1)]:
                cut_value += 1.0

        approx_ratio = cut_value / optimal_cut

        print("\n=== Approximation Ratio Test ===")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Found cut: {cut_value}")
        print(f"Approximation ratio: {approx_ratio:.3f}")
        print(f"Most likely bitstring: {best_bitstring}")

        assert approx_ratio >= 0.5, f"Approximation ratio {approx_ratio} too low"


class TestHGLEDiagnosticsE2E:
    """Test HES diagnostics on real QAOA problems."""

    def test_hes_diagnostics_interpretation(self):
        """Test HES diagnostics and their interpretation."""
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=1)
        from qiskit.primitives import StatevectorSampler

        sampler = StatevectorSampler()

        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=1024, track_diagnostics=True),
        )

        params = np.array([0.5, 0.3])
        result = hgle.evaluate(params)

        diag = result.diagnostics
        print("\n=== HES Diagnostics ===")
        print(f"EDS (Energy Discriminability): {diag.eds:.3f}")
        print(f"SCS (Spectral Compressibility): {diag.scs:.3f}")
        print(f"WCS (Weight Concentration): {diag.wcs:.3f}")
        print(f"SSS (Subspace Stability): {diag.sss:.3f}")
        print(f"HES (Composite): {diag.hes:.3f}")
        print(f"Regime: {diag.regime}")
        print(f"Bottleneck: {diag.bottleneck}")

        assert 0 <= diag.eds <= 1
        assert 0 <= diag.scs <= 1
        assert 0 <= diag.wcs <= 1
        assert 0 <= diag.sss <= 1
        assert 0 <= diag.hes <= 1


class TestLargeGraphs:
    """Test HGLE on larger graphs (12 nodes).

    IMPORTANT: These tests use AerSampler for performance. StatevectorSampler
    would take ~8 minutes per evaluation for 12 qubits due to scipy matrix
    exponentials, while AerSampler takes ~0.006s.

    Run with: pytest -m slow
    """

    @staticmethod
    def generate_er_graph(n_nodes: int, edge_prob: float, seed: int = 42) -> list[tuple[int, int]]:
        """Generate Erdős-Rényi random graph."""
        np.random.seed(seed)
        edges = []
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if np.random.random() < edge_prob:
                    edges.append((i, j))
        return edges

    @pytest.mark.slow
    def test_12node_er_sparse(self):
        """Test HGLE on 12-node ER graph with p=0.3 (sparse)."""
        n_qubits = 12
        edges = self.generate_er_graph(n_qubits, edge_prob=0.3, seed=42)

        print("\n=== 12-Node ER Graph (p=0.3, sparse) ===")
        print(f"Number of edges: {len(edges)}")

        optimal_cut, optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        print(f"Optimal cut: {optimal_cut}")
        print(f"Optimal bitstring: {optimal_bitstring}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        # Use AerSampler for large systems - much faster than StatevectorSampler
        sampler = get_fast_sampler()
        decomposed_ansatz = decompose_qaoa_circuit(ansatz)

        # Fixed initial point: HGLE otherwise draws x0 from an unseeded RNG, and a
        # few starting points land in poor local minima, making the test flaky.
        x0 = np.random.default_rng(1).uniform(-np.pi, np.pi, decomposed_ansatz.num_parameters)
        hgle = HGLE(sampler, decomposed_ansatz, optimizer="adaptive", initial_point=x0)
        result = hgle.compute_minimum_eigenvalue(cost_op)

        print(f"HGLE eigenvalue: {result.eigenvalue:.4f}")
        print(f"Selected regime: {result.selected_regime}")
        print(f"Evaluations: {result.optimizer_evals}")

        if result.diagnostics:
            print(f"Final HES: {result.diagnostics.hes:.3f}")
            print(f"Bottleneck: {result.diagnostics.bottleneck}")

        # Compute approximation ratio
        opt_circuit = result.optimal_circuit
        sv = Statevector(opt_circuit)
        probs = sv.probabilities_dict()
        best_bitstring = max(probs, key=probs.get)

        cut_value = sum(
            1.0 for i, j in edges if best_bitstring[-(i + 1)] != best_bitstring[-(j + 1)]
        )
        approx_ratio = cut_value / optimal_cut
        print(f"Found cut: {cut_value}, Approximation ratio: {approx_ratio:.3f}")

        assert approx_ratio >= 0.5

    @pytest.mark.slow
    def test_12node_er_dense(self):
        """Test HGLE on 12-node ER graph with p=0.5 (dense)."""
        n_qubits = 12
        edges = self.generate_er_graph(n_qubits, edge_prob=0.5, seed=123)

        print("\n=== 12-Node ER Graph (p=0.5, dense) ===")
        print(f"Number of edges: {len(edges)}")

        optimal_cut, _optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        print(f"Optimal cut: {optimal_cut}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=3)
        # Use AerSampler for large systems
        sampler = get_fast_sampler()
        decomposed_ansatz = decompose_qaoa_circuit(ansatz)

        adaptive = AdaptiveHGLE(sampler, decomposed_ansatz, cost_op)

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        from scipy.optimize import minimize

        result = minimize(adaptive, x0, method="COBYLA", options={"maxiter": 200})

        print(f"Selected regime: {adaptive.selected_regime}")
        if adaptive.pilot_diagnostics:
            print(f"Pilot HES: {adaptive.pilot_diagnostics.hes:.3f}")
            print(f"Bottleneck: {adaptive.pilot_diagnostics.bottleneck}")
        print(f"Final energy: {result.fun:.4f}")
        print(f"Evaluations: {adaptive.eval_count}")

    @pytest.mark.slow
    def test_12node_er_very_sparse(self):
        """Test HGLE on 12-node ER graph with p=0.2 (very sparse)."""
        n_qubits = 12
        edges = self.generate_er_graph(n_qubits, edge_prob=0.2, seed=456)

        # Ensure connectivity
        if len(edges) < n_qubits - 1:
            edges = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]

        print("\n=== 12-Node ER Graph (p=0.2, very sparse) ===")
        print(f"Number of edges: {len(edges)}")

        optimal_cut, _ = brute_force_maxcut(edges, n_qubits)
        print(f"Optimal cut: {optimal_cut}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        # Use AerSampler for large systems
        sampler = get_fast_sampler()
        decomposed_ansatz = decompose_qaoa_circuit(ansatz)

        hgle = HGLESampler(
            sampler,
            decomposed_ansatz,
            cost_op,
            config=HGLEConfig(n_samples=2048, rank=10, track_diagnostics=True),
        )

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)
        result = minimize(hgle, x0, method="COBYLA", options={"maxiter": 150})

        print(f"Final energy: {result.fun:.4f}")
        print(f"Evaluations: {hgle.eval_count}")

        if hgle.hes_history:
            print(f"Final HES: {hgle.hes_history[-1]:.3f}")

    @pytest.mark.slow
    def test_12node_weighted_er(self):
        """Test HGLE on 12-node weighted ER graph."""
        n_qubits = 12
        np.random.seed(789)

        # Generate weighted ER graph
        edges = []
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if np.random.random() < 0.4:
                    weight = np.random.uniform(0.5, 2.0)
                    edges.append((i, j, round(weight, 2)))

        print("\n=== 12-Node Weighted ER Graph ===")
        print(f"Number of edges: {len(edges)}")

        optimal_cut, _optimal_bitstring = brute_force_maxcut(edges, n_qubits)
        print(f"Optimal cut: {optimal_cut:.2f}")

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        # Use AerSampler for large systems
        sampler = get_fast_sampler()
        decomposed_ansatz = decompose_qaoa_circuit(ansatz)

        hgle = HGLE(sampler, decomposed_ansatz, optimizer="adaptive")
        result = hgle.compute_minimum_eigenvalue(cost_op)

        print(f"HGLE eigenvalue: {result.eigenvalue:.4f}")
        print(f"Selected regime: {result.selected_regime}")
        print(f"Evaluations: {result.optimizer_evals}")


class TestComparisonWithVanillaQAOA:
    """Compare HGLE-QAOA with vanilla QAOA."""

    def test_hgle_vs_vanilla_qaoa(self):
        """Compare HGLE optimization with vanilla expectation value."""
        from qiskit.primitives import StatevectorEstimator, StatevectorSampler

        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        n_qubits = 4

        optimal_cut, _ = brute_force_maxcut(edges, n_qubits)

        cost_op = maxcut_operator(edges)
        ansatz = QAOAAnsatz(cost_op, reps=2)
        sampler = StatevectorSampler()
        hgle = HGLESampler(
            sampler,
            ansatz,
            cost_op,
            config=HGLEConfig(n_samples=512, track_diagnostics=False),
        )

        estimator = StatevectorEstimator()

        def vanilla_objective(params):
            job = estimator.run([(ansatz, cost_op, params)])
            return job.result()[0].data.evs

        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        hgle_result = minimize(hgle, x0.copy(), method="COBYLA", options={"maxiter": 100})
        vanilla_result = minimize(
            vanilla_objective, x0.copy(), method="COBYLA", options={"maxiter": 100}
        )

        print("\n=== HGLE vs Vanilla QAOA ===")
        print(f"Optimal cut: {optimal_cut}")
        print(f"HGLE final energy: {hgle_result.fun:.4f} ({hgle.eval_count} evals)")
        print(f"Vanilla final energy: {vanilla_result.fun:.4f} ({vanilla_result.nfev} evals)")


if __name__ == "__main__":
    print("Running end-to-end MaxCut tests with HGLE...\n")

    test = TestMaxCutE2E()
    test.test_triangle_graph_hgle_sampler()
    test.test_4node_graph_hgle_sampler()
    test.test_5node_random_graph_adaptive()
    test.test_6node_graph_full_hgle()
    test.test_weighted_maxcut()
    test.test_approximation_ratio()

    diag_test = TestHGLEDiagnosticsE2E()
    diag_test.test_hes_diagnostics_interpretation()

    comp_test = TestComparisonWithVanillaQAOA()
    comp_test.test_hgle_vs_vanilla_qaoa()

    print("\n✓ All end-to-end tests completed!")
