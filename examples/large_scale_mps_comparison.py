#!/usr/bin/env python3
"""
Large-Scale HGLE Comparison with MPS Simulation

This example compares HGLE (with Multi-Fidelity Compression) vs Standard VQE
on large MaxCut problems using Matrix Product State (MPS) simulation.

MPS enables approximate simulation of large quantum circuits (30+ qubits)
that would be infeasible with exact statevector methods.

The comparison shows:
1. HGLE with Multi-Fidelity Compression + Trust Region optimization
2. Standard sample-mean VQE + Trust Region optimization

HGLE's Multi-Fidelity Compression combines:
- SVD (LeverageCompression) for variance reduction
- Parity-Basis for exact coefficient recovery
- Direct estimation for unbiased evaluation

Usage:
    python examples/large_scale_mps_comparison.py
"""

import sys
import time
import numpy as np

from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_addon_hgle import (
    AdaptiveMultiFidelityCompression,
    HGLEConfig,
    HGLESampler,
    HGLETrustRegion,
    TrustRegionConfig,
)
from qiskit_addon_hgle.utils import maxcut_operator


def create_random_graph(n_nodes: int, edge_probability: float = 0.3, seed: int = 42):
    """Create a random Erdos-Renyi graph."""
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_probability:
                edges.append((i, j))
    return edges


def compute_cut_value(bitstring: str, edges: list) -> int:
    """Compute the cut value for a given bitstring assignment.

    Args:
        bitstring: Binary string in Qiskit convention (bitstring[0] is qubit n-1).
        edges: List of edges [(i, j), ...].

    Returns:
        Number of edges crossing the cut.
    """
    # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1), not qubit 0
    bs_reversed = bitstring[::-1]
    cut = 0
    for i, j in edges:
        if bs_reversed[i] != bs_reversed[j]:
            cut += 1
    return cut


def evaluate_solution_quality(sampler, ansatz, params, edges, n_shots=16384):
    """Evaluate solution quality by sampling and computing expected cut."""
    bound_circuit = ansatz.assign_parameters(params)
    pub = sampler.run([bound_circuit], shots=n_shots).result()[0]
    counts = pub.data.meas.get_counts()
    total = sum(counts.values())

    expected_cut = 0.0
    best_cut = 0
    best_bitstring = None

    for bitstring, count in counts.items():
        cut = compute_cut_value(bitstring, edges)
        expected_cut += cut * count / total
        if cut > best_cut:
            best_cut = cut
            best_bitstring = bitstring

    return expected_cut, best_cut, best_bitstring


def print_progress(iteration, max_iter, energy, prefix="", width=25):
    """Print a continuous progress bar."""
    progress = min(iteration / max_iter, 1.0)
    filled = int(width * progress)
    bar = "=" * filled + ">" + " " * (width - filled - 1) if filled < width else "=" * width
    sys.stdout.write(f"\r  [{bar}] {iteration}/{max_iter} | Best: {energy:.2f}   ")
    sys.stdout.flush()


class StandardVQEObjective:
    """Standard sample-mean VQE energy estimator (no HGLE compression)."""

    def __init__(self, sampler, ansatz, edges, n_samples=1024, max_evals=200):
        self.sampler = sampler
        self.ansatz = ansatz
        self.edges = edges
        self.n_samples = n_samples
        self.n_qubits = ansatz.num_qubits
        self.eval_count = 0
        self.energy_history = []
        self.max_evals = max_evals
        self.best_energy = float("inf")

    def __call__(self, params):
        """Evaluate energy using sample mean."""
        self.eval_count += 1
        bound_circuit = self.ansatz.assign_parameters(params)
        pub = self.sampler.run([bound_circuit], shots=self.n_samples).result()[0]
        counts = pub.data.meas.get_counts()
        total = sum(counts.values())

        energy = 0.0
        for bitstring, count in counts.items():
            cut = compute_cut_value(bitstring, self.edges)
            energy -= cut * count / total

        self.energy_history.append(energy)
        self.best_energy = min(self.best_energy, energy)
        print_progress(self.eval_count, self.max_evals, self.best_energy, prefix="")
        return energy


class HGLEObjective:
    """HGLE-compressed energy estimator."""

    def __init__(self, hgle_sampler, max_evals=200):
        self.hgle_sampler = hgle_sampler
        self.eval_count = 0
        self.energy_history = []
        self.kappa_history = []
        self.max_evals = max_evals
        self.best_energy = float("inf")

    def __call__(self, params):
        """Evaluate HGLE-compressed energy."""
        self.eval_count += 1
        result = self.hgle_sampler.evaluate(params)
        self.energy_history.append(result.energy)
        self.kappa_history.append(result.compression.kappa_r)
        self.best_energy = min(self.best_energy, result.energy)
        print_progress(self.eval_count, self.max_evals, self.best_energy, prefix="")
        return result.energy


def run_comparison(
    n_nodes: int = 60,
    edge_probability: float = 0.15,
    reps: int = 2,
    n_samples: int = 1024,
    mps_bond_dimension: int = 32,
    seed: int = 42,
):
    """Run HGLE vs Standard VQE comparison on large graph.

    Args:
        n_nodes: Number of graph nodes (qubits).
        edge_probability: Erdos-Renyi edge probability.
        reps: QAOA circuit depth.
        n_samples: Shots per energy evaluation.
        mps_bond_dimension: MPS bond dimension (accuracy vs speed tradeoff).
        seed: Random seed for reproducibility.
    """
    print("=" * 70)
    print(f"HGLE vs Standard VQE: {n_nodes}-node MaxCut with MPS Simulation")
    print("=" * 70)

    # Create problem instance
    print(f"\nProblem Setup:")
    print(f"  Nodes: {n_nodes}")
    print(f"  Edge probability: {edge_probability}")
    edges = create_random_graph(n_nodes, edge_probability, seed)
    print(f"  Edges: {len(edges)}")

    # Create cost Hamiltonian
    cost_op = maxcut_operator(edges, n_qubits=n_nodes)
    print(f"  Pauli terms: {len(cost_op)}")

    # QAOA ansatz
    ansatz = QAOAAnsatz(cost_op, reps=reps)
    ansatz = ansatz.decompose(reps=3)
    ansatz.measure_all()
    n_params = 2 * reps
    print(f"  QAOA depth: {reps} ({n_params} parameters)")

    # MPS backend configuration
    print(f"\nSimulation Backend:")
    print(f"  Method: Matrix Product State (MPS)")
    print(f"  Bond dimension: {mps_bond_dimension}")
    print(f"  Shots per evaluation: {n_samples}")

    backend = AerSimulator(
        method="matrix_product_state",
        matrix_product_state_max_bond_dimension=mps_bond_dimension,
    )
    sampler = AerSampler.from_backend(backend, default_shots=n_samples, seed=seed)

    # Trust-region configuration (reduced iterations for faster execution)
    tr_config = TrustRegionConfig(
        initial_radius=0.5,
        max_radius=1.5,
        min_radius=1e-3,
        eta_accept=0.1,
        eta_good=0.75,
        max_iterations=10,
        gradient_tol=1e-4,
    )

    # Initial parameters (same for both methods)
    rng = np.random.default_rng(seed)
    initial_params = rng.uniform(-0.3, 0.3, n_params)

    # Estimate max evaluations for progress bar (trust region: ~(2n+1) probes per iteration + step eval)
    max_evals_estimate = tr_config.max_iterations * (2 * n_params + 2)

    # =========================================================================
    # Run Standard VQE with Trust Region
    # =========================================================================
    print("\n" + "-" * 70)
    print("Running: Standard VQE (Sample-Mean) + Trust Region")
    print("-" * 70)

    standard_objective = StandardVQEObjective(sampler, ansatz, edges, n_samples, max_evals=max_evals_estimate)

    standard_tr = HGLETrustRegion(
        objective=standard_objective,
        n_params=n_params,
        config=tr_config,
    )

    start_time = time.time()
    standard_result = standard_tr.minimize(initial_params.copy(), track_history=True)
    standard_time = time.time() - start_time
    print()  # Newline after progress bar

    # Evaluate solution quality
    std_expected_cut, std_best_cut, std_best_bitstring = evaluate_solution_quality(
        sampler, ansatz, standard_result.optimal_params, edges
    )
    print(f"  Iterations: {standard_result.n_iterations}, Evals: {standard_objective.eval_count}, Time: {standard_time:.1f}s")
    print(f"  Expected cut: {std_expected_cut:.2f}, Best sampled: {std_best_cut}")

    # =========================================================================
    # Run HGLE with Multi-Fidelity Compression + Trust Region
    # =========================================================================
    print("\n" + "-" * 70)
    print("Running: HGLE (Multi-Fidelity Compression) + Trust Region")
    print("-" * 70)

    # HGLE configuration with Multi-Fidelity Compression
    # Combines SVD, Parity-Basis, and Direct estimation with adaptive weights
    multi_fidelity_strategy = AdaptiveMultiFidelityCompression(
        initial_weights=(0.6, 0.25, 0.15),  # (SVD, Parity-Basis, Direct)
        tau_css=0.5,
        tau_boltzmann=0.3,
    )

    hgle_config = HGLEConfig(
        n_samples=n_samples,
        rank_fraction=0.8,
        tau=0.3,
        track_diagnostics=True,
    )

    hgle_sampler = HGLESampler(
        sampler=sampler,
        ansatz=ansatz,
        cost_operator=cost_op,
        config=hgle_config,
        strategy=multi_fidelity_strategy,
    )

    hgle_objective = HGLEObjective(hgle_sampler, max_evals=max_evals_estimate)

    hgle_tr = HGLETrustRegion(
        objective=hgle_objective,
        n_params=n_params,
        config=tr_config,
    )

    start_time = time.time()
    hgle_result = hgle_tr.minimize(initial_params.copy(), track_history=True)
    hgle_time = time.time() - start_time
    print()  # Newline after progress bar

    # Evaluate solution quality
    hgle_expected_cut, hgle_best_cut, hgle_best_bitstring = evaluate_solution_quality(
        sampler, ansatz, hgle_result.optimal_params, edges
    )
    print(f"  Iterations: {hgle_result.n_iterations}, Evals: {hgle_objective.eval_count}, Time: {hgle_time:.1f}s")
    print(f"  Expected cut: {hgle_expected_cut:.2f}, Best sampled: {hgle_best_cut}")
    print(f"  Final kappa_r: {hgle_objective.kappa_history[-1]:.4f}")

    # =========================================================================
    # Summary Comparison
    # =========================================================================
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY (True Sample Energies)")
    print("=" * 70)

    print(f"\n{'Metric':<30} {'Standard VQE':>18} {'HGLE':>18}")
    print("-" * 70)
    print(f"{'Expected cut value':<30} {std_expected_cut:>18.2f} {hgle_expected_cut:>18.2f}")
    print(f"{'Best sampled cut':<30} {std_best_cut:>18} {hgle_best_cut:>18}")
    print(f"{'Function evaluations':<30} {standard_objective.eval_count:>18} {hgle_objective.eval_count:>18}")
    print(f"{'Total time (s)':<30} {standard_time:>18.1f} {hgle_time:>18.1f}")

    # Determine winner
    improvement = hgle_expected_cut - std_expected_cut
    pct_improvement = 100 * improvement / std_expected_cut if std_expected_cut > 0 else 0

    print("\n" + "-" * 70)
    if improvement > 0.5:
        print(f"RESULT: HGLE achieves {improvement:.2f} higher expected cut ({pct_improvement:.1f}% improvement)")
    elif improvement < -0.5:
        print(f"RESULT: Standard VQE achieves {-improvement:.2f} higher expected cut")
    else:
        print("RESULT: Both methods achieve similar results")

    return {
        "standard": {
            "params": standard_result.optimal_params,
            "expected_cut": std_expected_cut,
            "best_cut": std_best_cut,
            "evals": standard_objective.eval_count,
            "time": standard_time,
        },
        "hgle": {
            "params": hgle_result.optimal_params,
            "expected_cut": hgle_expected_cut,
            "best_cut": hgle_best_cut,
            "evals": hgle_objective.eval_count,
            "time": hgle_time,
            "final_kappa": hgle_objective.kappa_history[-1],
        },
    }


if __name__ == "__main__":
    results = run_comparison(
        n_nodes=35,
        edge_probability=0.15,
        reps=2,
        n_samples=256,
        mps_bond_dimension=32,
        seed=42,
    )
