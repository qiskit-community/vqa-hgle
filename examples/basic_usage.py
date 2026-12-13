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
Basic HGLE Usage Example: Solving MaxCut with QAOA

This example demonstrates how to use HGLE (Hamiltonian-Guided Leverage Embedding)
to optimize QAOA parameters for a 12-node MaxCut problem using the Aer simulator.

HGLE provides compressed energy estimates with lower variance, enabling more
efficient optimization especially in shot-limited regimes.

Usage:
    python examples/basic_usage.py
"""

import numpy as np
from scipy.optimize import minimize

from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from vqa_hgle import HGLEConfig, HGLESampler, LeverageCompression
from vqa_hgle.utils import maxcut_operator


def create_random_graph(n_nodes: int, edge_probability: float = 0.3, seed: int = 42):
    """Create a random Erdos-Renyi graph."""
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_probability:
                edges.append((i, j))
    return edges


def compute_maxcut_value(bitstring: str, edges: list) -> int:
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


def find_optimal_maxcut(n_nodes: int, edges: list) -> tuple[int, str]:
    """Find optimal MaxCut by brute force (for small graphs).

    Note: Uses Qiskit bitstring convention where bitstring[0] is qubit (n-1).
    """
    best_cut = 0
    best_bitstring = "0" * n_nodes
    for i in range(2**n_nodes):
        bitstring = format(i, f"0{n_nodes}b")
        cut = compute_maxcut_value(bitstring, edges)
        if cut > best_cut:
            best_cut = cut
            best_bitstring = bitstring
    return best_cut, best_bitstring


def energy_to_cut_value(energy: float, n_edges: int) -> float:
    """Convert MaxCut Hamiltonian energy to cut value.

    The MaxCut Hamiltonian is: H = -0.5 * sum(1 - ZiZj) = -0.5 * n_edges + 0.5 * sum(ZiZj)
    For a cut of size C: sum(ZiZj) = (n_edges - C) - C = n_edges - 2C
    So: energy = -0.5 * n_edges + 0.5 * (n_edges - 2C) = -C
    Therefore: C = -energy
    """
    return -energy


def main():
    # Problem setup: 12-node random graph
    n_nodes = 12
    edges = create_random_graph(n_nodes, edge_probability=0.3, seed=42)
    print(f"Graph: {n_nodes} nodes, {len(edges)} edges")

    # Find optimal MaxCut (brute force for small graphs)
    optimal_cut, optimal_bitstring = find_optimal_maxcut(n_nodes, edges)
    print(f"Optimal MaxCut: {optimal_cut} (bitstring: {optimal_bitstring})")

    # Create MaxCut cost Hamiltonian
    cost_op = maxcut_operator(edges, n_qubits=n_nodes)
    print(f"Cost operator: {len(cost_op)} Pauli terms")

    # QAOA setup
    reps = 3  # QAOA depth
    ansatz = QAOAAnsatz(cost_op, reps=reps)
    ansatz = ansatz.decompose(reps=3)  # Decompose for Aer compatibility
    ansatz.measure_all()

    # Aer simulator backend
    backend = AerSimulator(method="statevector")
    sampler = AerSampler.from_backend(backend, default_shots=8192, seed=42)

    # HGLE configuration
    hgle_config = HGLEConfig(
        n_samples=8192,       # Number of samples for compression
        rank_fraction=0.8,    # Use top 80% singular values for better accuracy
        tau=0.5,              # Lower temperature for sharper leverage score weighting
        track_diagnostics=True,
    )

    # Create HGLE sampler with leverage-score compression
    strategy = LeverageCompression()
    hgle_sampler = HGLESampler(
        sampler=sampler,
        ansatz=ansatz,
        cost_operator=cost_op,
        config=hgle_config,
        strategy=strategy,
    )

    # Optimization tracking
    energy_history = []
    kappa_history = []
    last_diagnostics = None

    def objective(params):
        """HGLE-compressed energy objective."""
        nonlocal last_diagnostics
        result = hgle_sampler.evaluate(params)
        energy_history.append(result.energy)
        kappa_history.append(result.compression.kappa_r)
        last_diagnostics = result.diagnostics
        return result.energy

    # Initial parameters
    n_params = 2 * reps  # gamma and beta for each layer
    rng = np.random.default_rng(142)  # Seed chosen for good convergence
    initial_params = rng.uniform(-0.5, 0.5, n_params)

    print(f"\nOptimizing QAOA with {n_params} parameters (depth={reps})...")
    print(f"Initial energy: {objective(initial_params):.4f}")

    # Run optimization
    result = minimize(
        objective,
        initial_params,
        method="COBYLA",
        options={"maxiter": 200, "rhobeg": 0.5},
    )

    # Results
    print(f"\nOptimization completed in {result.nfev} function evaluations")
    print(f"Final energy: {result.fun:.4f}")
    print(f"Optimal parameters: {result.x}")

    # Compression quality (kappa_r close to 1 indicates good compression)
    final_kappa = kappa_history[-1] if kappa_history else None
    if final_kappa is not None:
        print(f"Final kappa_r: {final_kappa:.4f} (closer to 1 = better compression)")

    # Energy improvement
    improvement = energy_history[0] - result.fun
    print(f"Energy improvement: {improvement:.4f}")

    # Evaluate energy at optimal parameters using sample-mean estimator
    # Run the circuit and compute energy from measurement counts
    bound_circuit = ansatz.assign_parameters(result.x)
    pub = sampler.run([bound_circuit]).result()[0]
    counts = {k: v for k, v in pub.data.meas.get_counts().items()}
    total_shots = sum(counts.values())

    # Compute sample-mean energy from counts
    sample_energy = 0.0
    for bitstring, count in counts.items():
        cut_value = compute_maxcut_value(bitstring, edges)
        sample_energy -= cut_value * count / total_shots

    # Approximation ratio (based on sample-mean energy)
    achieved_cut = energy_to_cut_value(sample_energy, len(edges))
    approximation_ratio = achieved_cut / optimal_cut
    print(f"\nApproximation Ratio:")
    print(f"  Sample-mean energy at optimal params: {sample_energy:.4f}")
    print(f"  Achieved cut value: {achieved_cut:.2f}")
    print(f"  Optimal cut value: {optimal_cut}")
    print(f"  Approximation ratio: {approximation_ratio:.4f} ({approximation_ratio*100:.1f}%)")

    # HES diagnostics (measures HGLE effectiveness)
    if last_diagnostics is not None:
        print(f"\nHES Diagnostics (HGLE Effectiveness Score):")
        print(f"  HES: {last_diagnostics.hes:.4f} (>0.6 = good, >0.4 = acceptable)")
        print(f"  Components: EDS={last_diagnostics.eds:.3f}, SCS={last_diagnostics.scs:.3f}, "
              f"WCS={last_diagnostics.wcs:.3f}, SSS={last_diagnostics.sss:.3f}")
        print(f"  Regime: {last_diagnostics.regime}")


if __name__ == "__main__":
    main()
