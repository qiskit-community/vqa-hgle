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
Example: Comparing HGLE vs Standard VQE on MaxCut

This script compares HGLE (Hamiltonian-Guided Leverage Embedding) with
standard sample-mean VQE energy estimation on MaxCut problems.

Key concepts:
- HGLE returns a COMPRESSED energy estimate (not the true expectation value)
- The compressed estimate is used to guide optimization, not for final evaluation
- Comparison is done by evaluating TRUE energies at the optimal parameters
  found by each method

What HGLE provides:
- Lower-variance energy gradients during optimization
- Compression quality monitoring via κ_r metric
- Problem-specific weighting via leverage scores

When HGLE helps most:
- High shot noise regimes (limited quantum resources)
- Problems where QAOAAnsatz structure aligns with the Hamiltonian
- Larger problem instances where variance reduction matters more

Usage:
    python examples/maxcut_example.py
"""

import numpy as np
from scipy.optimize import minimize
import time

from qiskit.primitives import StatevectorSampler

from _utils import create_qaoa_ansatz

from vqa_hgle import HGLEConfig, HGLESampler
from vqa_hgle.utils import maxcut_operator


class StandardVQE:
    """Standard VQE energy estimator using sample mean (no HGLE compression)."""

    def __init__(self, sampler, ansatz, cost_op, n_samples=1024):
        self.sampler = sampler
        self.ansatz = ansatz
        self.cost_op = cost_op
        self.n_samples = n_samples

        # Extract Ising structure
        self.edges, self.coefficients, self.identity_coeff = self._extract_ising_structure(cost_op)
        self.n_qubits = cost_op.num_qubits

        # Add measurement if needed
        self.circuit = ansatz.copy()
        if not self.circuit.cregs:
            self.circuit.measure_all()

        # Tracking
        self.eval_count = 0
        self.energy_history = []

    def _extract_ising_structure(self, op):
        """Extract edges, coefficients, and identity term from SparsePauliOp."""
        n_qubits = op.num_qubits
        edges = []
        local_coeffs = np.zeros(n_qubits)
        edge_coeffs = {}
        identity_coeff = 0.0

        for pauli, coeff in zip(op.paulis, op.coeffs):
            pauli_str = str(pauli)
            z_positions = [i for i, c in enumerate(reversed(pauli_str)) if c == "Z"]

            if len(z_positions) == 0:
                # Identity term (all I's)
                identity_coeff += np.real(coeff)
            elif len(z_positions) == 1:
                local_coeffs[z_positions[0]] += np.real(coeff)
            elif len(z_positions) == 2:
                edge = tuple(sorted(z_positions))
                if edge not in edge_coeffs:
                    edges.append(edge)
                    edge_coeffs[edge] = 0.0
                edge_coeffs[edge] += np.real(coeff)

        coefficients = np.concatenate(
            [local_coeffs, np.array([edge_coeffs[e] for e in edges])]
        )
        return edges, coefficients, identity_coeff

    def _compute_energy(self, bitstring):
        """Compute energy for a single bitstring (Qiskit convention)."""
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1)
        spins = np.array([1 - 2 * int(b) for b in reversed(bitstring)])
        energy = self.identity_coeff  # Include constant term
        energy += np.dot(self.coefficients[: self.n_qubits], spins)
        for j, (u, v) in enumerate(self.edges):
            energy += self.coefficients[self.n_qubits + j] * spins[u] * spins[v]
        return energy

    def _extract_counts(self, pub_result):
        """Extract counts from sampler result."""
        data = pub_result.data
        for attr in ["meas", "c", "cr"]:
            if hasattr(data, attr):
                return getattr(data, attr).get_counts()
        for attr in dir(data):
            if not attr.startswith("_"):
                obj = getattr(data, attr)
                if hasattr(obj, "get_counts"):
                    return obj.get_counts()
        raise ValueError("Could not extract counts")

    def __call__(self, params):
        """Evaluate energy at given parameters."""
        self.eval_count += 1
        job = self.sampler.run([(self.circuit, params)], shots=self.n_samples)
        result = job.result()[0]
        counts = self._extract_counts(result)

        total_shots = sum(counts.values())
        energy = 0.0
        for bitstring, count in counts.items():
            energy += (count / total_shots) * self._compute_energy(bitstring)

        self.energy_history.append(energy)
        return energy

    def reset(self):
        self.eval_count = 0
        self.energy_history = []


def brute_force_maxcut(edges, n_qubits):
    """Find optimal MaxCut solution by brute force."""
    best_cut = -np.inf
    best_bitstring = None
    best_energy = np.inf

    for i in range(2**n_qubits):
        bitstring = format(i, f"0{n_qubits}b")
        # Qiskit bitstrings are reversed: bitstring[0] is qubit (n-1)
        bs_reversed = bitstring[::-1]
        cut_value = 0.0

        for edge in edges:
            if len(edge) == 2:
                u, v = edge
                weight = 1.0
            else:
                u, v, weight = edge
            if bs_reversed[u] != bs_reversed[v]:
                cut_value += weight

        # Energy is negative of cut value (minimization)
        energy = -cut_value

        if cut_value > best_cut:
            best_cut = cut_value
            best_bitstring = bitstring
            best_energy = energy

    return best_cut, best_bitstring, best_energy


def true_energy_evaluator(ansatz, cost_op):
    """Create a function that computes true expectation value (no sampling noise)."""
    from qiskit.quantum_info import Statevector

    def evaluate(params):
        bound_circuit = ansatz.assign_parameters(params)
        sv = Statevector(bound_circuit)
        return sv.expectation_value(cost_op).real

    return evaluate


def compare_hgle_vs_standard(
    edges: list,
    n_qubits: int,
    depth: int = 2,
    n_samples: int = 1024,
    max_iter: int = 100,
    n_runs: int = 3,
    seed: int = 42,
):
    """Compare HGLE vs Standard VQE on MaxCut problem.

    This comparison evaluates:
    1. Final solution quality: TRUE energy at optimal parameters found by each method
    2. Optimization stability: Variance across independent runs
    3. Compression quality: κ_r metric (HGLE only)

    Note: HGLE returns a compressed energy estimate used for optimization guidance,
    not the actual expectation value. We compare methods by evaluating the TRUE
    energy at the parameters each optimizer finds.

    Args:
        edges: List of edges [(i, j), ...] or [(i, j, weight), ...]
        n_qubits: Number of nodes in the graph.
        depth: QAOA circuit depth.
        n_samples: Shots per evaluation.
        max_iter: Maximum optimizer iterations.
        n_runs: Number of independent optimization runs.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary with comparison results.
    """
    print(f"\n{'='*70}")
    print(f"HGLE vs Standard VQE Comparison")
    print(f"{'='*70}")
    print(f"Problem: {n_qubits}-node MaxCut with {len(edges)} edges")
    print(f"QAOA depth: {depth}, Shots: {n_samples}, Max iterations: {max_iter}")
    print(f"Independent runs: {n_runs}")

    # Get optimal solution
    opt_cut, opt_bs, opt_energy = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal: cut={opt_cut}, energy={opt_energy:.4f}")

    # Create cost operator and ansatz
    cost_op = maxcut_operator(edges, n_qubits=n_qubits)
    ansatz = create_qaoa_ansatz(cost_op, reps=depth)
    sampler = StatevectorSampler()

    # True energy evaluator (for fair comparison)
    true_energy = true_energy_evaluator(ansatz, cost_op)

    # Storage for results
    std_results = {"true_energies": [], "times": [], "n_evals": [], "final_params": []}
    hgle_results = {"true_energies": [], "times": [], "n_evals": [], "kappas": [], "final_params": []}

    print(f"\n{'='*70}")
    print("Running optimizations...")
    print(f"{'='*70}")

    for run in range(n_runs):
        np.random.seed(seed + run)
        x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

        # Standard VQE
        std_vqe = StandardVQE(sampler, ansatz, cost_op, n_samples=n_samples)
        start = time.time()
        std_result = minimize(
            std_vqe, x0.copy(), method="COBYLA", options={"maxiter": max_iter}
        )
        std_time = time.time() - start
        std_true_energy = true_energy(std_result.x)

        std_results["true_energies"].append(std_true_energy)
        std_results["times"].append(std_time)
        std_results["n_evals"].append(std_vqe.eval_count)
        std_results["final_params"].append(std_result.x)

        # HGLE
        hgle_config = HGLEConfig(
            n_samples=n_samples,
            rank=min(n_qubits + len(edges) - 1, 15),
            track_diagnostics=True,
        )
        hgle = HGLESampler(sampler, ansatz, cost_op, config=hgle_config)
        start = time.time()
        hgle_result = minimize(
            hgle, x0.copy(), method="COBYLA", options={"maxiter": max_iter}
        )
        hgle_time = time.time() - start
        hgle_true_energy = true_energy(hgle_result.x)

        hgle_results["true_energies"].append(hgle_true_energy)
        hgle_results["times"].append(hgle_time)
        hgle_results["n_evals"].append(hgle.eval_count)
        hgle_results["kappas"].append(np.mean(hgle.kappa_history) if hgle.kappa_history else 0)
        hgle_results["final_params"].append(hgle_result.x)

        print(
            f"Run {run+1}: Std={std_true_energy:.4f}, "
            f"HGLE={hgle_true_energy:.4f}, "
            f"κ_r={hgle_results['kappas'][-1]:.4f}"
        )

    # Compute statistics
    std_mean = np.mean(std_results["true_energies"])
    std_std = np.std(std_results["true_energies"])
    hgle_mean = np.mean(hgle_results["true_energies"])
    hgle_std = np.std(hgle_results["true_energies"])

    print(f"\n{'='*70}")
    print("RESULTS SUMMARY (TRUE energies at optimal parameters)")
    print(f"{'='*70}")
    print(f"\n{'Method':<20} {'True Energy':<20} {'Evals':<10} {'Time (s)':<10}")
    print("-" * 65)
    print(
        f"{'Standard VQE':<20} {std_mean:>8.4f} ± {std_std:<8.4f} "
        f"{np.mean(std_results['n_evals']):>6.0f}    {np.mean(std_results['times']):>8.2f}"
    )
    print(
        f"{'HGLE':<20} {hgle_mean:>8.4f} ± {hgle_std:<8.4f} "
        f"{np.mean(hgle_results['n_evals']):>6.0f}    {np.mean(hgle_results['times']):>8.2f}"
    )
    print(f"{'Optimal':<20} {opt_energy:>8.4f}")
    print("-" * 65)

    # Compute improvements
    energy_improvement = hgle_mean - std_mean  # Negative means HGLE found lower (better) energy
    run_variance_reduction = (
        (1 - hgle_std / std_std) * 100
        if std_std > 0
        else 0
    )

    print(f"\nHGLE Performance:")
    if energy_improvement < 0:
        print(f"  Energy improvement: {-energy_improvement:.4f} (HGLE finds lower energy)")
    else:
        print(f"  Energy difference: {energy_improvement:.4f} (Standard VQE finds lower energy)")
    print(f"  Run-to-run variance reduction: {run_variance_reduction:.1f}%")
    print(f"  Mean κ_r: {np.mean(hgle_results['kappas']):.4f} (lower = better compression)")

    # Approximation ratios
    std_ratio = -std_mean / opt_cut if opt_cut > 0 else 0
    hgle_ratio = -hgle_mean / opt_cut if opt_cut > 0 else 0
    print(f"\nApproximation Ratios (higher is better, 1.0 is optimal):")
    print(f"  Standard VQE: {std_ratio:.3f}")
    print(f"  HGLE:         {hgle_ratio:.3f}")

    return {
        "standard": std_results,
        "hgle": hgle_results,
        "optimal_energy": opt_energy,
        "optimal_cut": opt_cut,
        "energy_improvement": energy_improvement,
        "run_variance_reduction": run_variance_reduction,
    }


def example_small_graph():
    """Example 1: Small 4-node graph - demonstrates basic HGLE benefit."""
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Small Graph (4 nodes, 5 edges)")
    print("=" * 70)

    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    n_qubits = 4

    return compare_hgle_vs_standard(
        edges, n_qubits, depth=2, n_samples=512, max_iter=50, n_runs=5
    )


def example_medium_graph():
    """Example 2: Medium 6-node graph - shows HGLE scaling benefit."""
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Medium Graph (6 nodes, 9 edges)")
    print("=" * 70)

    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 0),  # Ring
        (0, 3),
        (1, 4),
        (2, 5),  # Cross edges
    ]
    n_qubits = 6

    return compare_hgle_vs_standard(
        edges, n_qubits, depth=2, n_samples=1024, max_iter=75, n_runs=3
    )


def example_weighted_graph():
    """Example 3: Weighted graph - shows HGLE handles weighted problems."""
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Weighted Graph (5 nodes)")
    print("=" * 70)

    edges = [
        (0, 1, 2.0),
        (1, 2, 1.5),
        (2, 3, 1.0),
        (3, 4, 2.5),
        (4, 0, 1.0),
        (0, 2, 3.0),
        (1, 3, 0.5),
    ]
    n_qubits = 5

    return compare_hgle_vs_standard(
        edges, n_qubits, depth=2, n_samples=1024, max_iter=75, n_runs=3
    )


def example_compression_quality():
    """Example 4: Demonstrate κ_r (compression quality) metric."""
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Compression Quality Analysis")
    print("=" * 70)

    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
    n_qubits = 4

    cost_op = maxcut_operator(edges, n_qubits=n_qubits)
    ansatz = create_qaoa_ansatz(cost_op, reps=2)
    sampler = StatevectorSampler()

    print(f"\nProblem: {n_qubits}-node complete graph K4")
    print(f"Feature dimension: {n_qubits + len(edges)} = {n_qubits + len(edges)}")

    # Test different compression ranks
    ranks = [3, 5, 8, n_qubits + len(edges) - 1]

    print(f"\n{'Rank':<8} {'κ_r':<12} {'Energy':<12} {'Evaluations':<12}")
    print("-" * 50)

    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, ansatz.num_parameters)

    for rank in ranks:
        config = HGLEConfig(n_samples=1024, rank=rank, track_diagnostics=True)
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

        result = minimize(hgle, x0.copy(), method="COBYLA", options={"maxiter": 50})

        mean_kappa = np.mean(hgle.kappa_history)
        print(
            f"{rank:<8} {mean_kappa:<12.4f} {min(hgle.energy_history):<12.4f} {hgle.eval_count:<12}"
        )

    print("\nInterpretation:")
    print("  - Lower κ_r = better compression (less information loss)")
    print("  - Higher rank generally gives lower κ_r but more computation")
    print("  - For QAOA ansatz, moderate rank often suffices (structure matches problem)")


def example_variance_analysis():
    """Example 5: Analyze variance reduction from HGLE compression."""
    from qiskit.quantum_info import Statevector

    print("\n" + "=" * 70)
    print("EXAMPLE 5: Variance Reduction Analysis")
    print("=" * 70)
    print("\nThis example shows HGLE's key benefit: reduced energy estimate variance")
    print("at fixed parameters, which provides more stable gradients for optimization.")

    # Use larger problem where variance reduction is more pronounced
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0),
             (0, 3), (1, 4), (2, 5)]
    n_qubits = 6
    cost_op = maxcut_operator(edges, n_qubits=n_qubits)
    ansatz = create_qaoa_ansatz(cost_op, reps=2)
    sampler = StatevectorSampler()

    # Fix parameters at a specific point
    np.random.seed(42)
    fixed_params = np.random.uniform(0, np.pi, ansatz.num_parameters)

    # Compute true energy (no variance)
    bound_circuit = ansatz.assign_parameters(fixed_params)
    sv = Statevector(bound_circuit)
    true_energy = sv.expectation_value(cost_op).real

    # Evaluate multiple times with each method to measure variance
    n_trials = 30
    n_samples = 128  # Low shots to amplify variance

    print(f"\nProblem: 6-node graph with 9 edges")
    print(f"Fixed parameters, {n_trials} repeated evaluations each:")
    print(f"Shots per evaluation: {n_samples}")
    print(f"True energy: {true_energy:.4f}")

    print(f"\n{'Rank':<8} {'Std Variance':<15} {'HGLE Variance':<15} {'Reduction':<12}")
    print("-" * 55)

    # Test different compression ranks
    for rank in [3, 5, 8, 12]:
        std_vqe = StandardVQE(sampler, ansatz, cost_op, n_samples=n_samples)
        hgle_config = HGLEConfig(n_samples=n_samples, rank=rank)
        hgle = HGLESampler(sampler, ansatz, cost_op, config=hgle_config)

        std_energies = [std_vqe(fixed_params) for _ in range(n_trials)]
        hgle_energies = [hgle(fixed_params) for _ in range(n_trials)]

        std_var = np.var(std_energies)
        hgle_var = np.var(hgle_energies)
        variance_reduction = (1 - hgle_var / std_var) * 100 if std_var > 0 else 0

        print(f"{rank:<8} {std_var:>12.6f}   {hgle_var:>12.6f}   {variance_reduction:>+8.1f}%")

    print("\nInterpretation:")
    print("  - Higher rank generally gives better variance reduction")
    print("  - Variance reduction is most pronounced with low shot counts")
    print("  - Lower variance means more stable gradients for the optimizer")


def main():
    """Run all examples comparing HGLE with standard VQE."""
    print("=" * 70)
    print("HGLE vs Standard VQE: MaxCut Examples")
    print("=" * 70)
    print("\nThis script compares HGLE with standard VQE energy estimation:")
    print("  - HGLE uses compression to reduce sampling noise")
    print("  - Final comparison is on TRUE energies at optimal parameters")
    print("  - κ_r metric indicates compression quality (lower = better)")

    # Run examples
    results = {}

    results["small"] = example_small_graph()
    results["medium"] = example_medium_graph()
    results["weighted"] = example_weighted_graph()
    example_compression_quality()
    example_variance_analysis()

    # Final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print(f"\n{'Example':<15} {'Energy Improvement':<20} {'Variance Reduction':<20}")
    print("-" * 55)
    for name, res in results.items():
        energy_diff = res['energy_improvement']
        if energy_diff < 0:
            energy_str = f"+{-energy_diff:.4f}"  # HGLE better
        else:
            energy_str = f"-{energy_diff:.4f}"   # Standard better
        print(
            f"{name:<15} {energy_str:>10}          "
            f"{res['run_variance_reduction']:>10.1f}%"
        )

    print("\nKey Takeaways:")
    print("  - HGLE uses compression to reduce sampling noise during optimization")
    print("  - Lower κ_r indicates better compression quality")
    print("  - Compare TRUE energies at final parameters (not HGLE's compressed values)")
    print("  - Run-to-run variance reduction shows optimization stability")

    print("\n" + "=" * 70)
    print("All examples completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
