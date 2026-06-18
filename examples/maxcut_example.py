#!/usr/bin/env python3
"""
Example: Solving MaxCut with HGLE-optimized QAOA

This script demonstrates how to use qiskit-addon-hgle to solve
MaxCut problems using QAOA with Hamiltonian-Guided Leverage Embedding.

Usage:
    python examples/maxcut_example.py
"""

import numpy as np
from scipy.optimize import minimize

from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector

from qiskit_addon_hgle import (
    HGLE,
    AdaptiveHGLE,
    HGLEConfig,
    HGLESampler,
)
from qiskit_addon_hgle.utils import maxcut_operator


def solve_maxcut_with_hgle(
    edges: list[tuple[int, int]],
    n_qubits: int,
    depth: int = 2,
    method: str = "adaptive",
    verbose: bool = True,
) -> dict:
    """Solve MaxCut using HGLE-optimized QAOA.

    Args:
        edges: List of edges [(i, j), ...] or [(i, j, weight), ...]
        n_qubits: Number of nodes in the graph.
        depth: QAOA circuit depth (number of layers).
        method: "adaptive", "hgle_sampler", or "full_hgle"
        verbose: Print progress information.

    Returns:
        Dictionary with results.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Solving MaxCut on {n_qubits}-node graph")
        print(f"Edges: {edges}")
        print(f"QAOA depth: {depth}")
        print(f"Method: {method}")
        print(f"{'='*60}")

    # Create cost operator
    cost_op = maxcut_operator(edges, n_qubits=n_qubits)

    # Create QAOA ansatz
    ansatz = QAOAAnsatz(cost_op, reps=depth)
    n_params = ansatz.num_parameters

    # Create sampler
    # Note: For systems >6 qubits, use AerSampler with decomposed circuits
    # StatevectorSampler is extremely slow for large QAOA circuits due to
    # scipy matrix exponentials (~8 min per eval for 12 qubits vs 0.006s with Aer)
    if n_qubits <= 6:
        sampler = StatevectorSampler()
    else:
        try:
            from qiskit_aer.primitives import SamplerV2 as AerSampler
            sampler = AerSampler()
            ansatz = ansatz.decompose().decompose().decompose()
        except ImportError:
            print("Warning: qiskit-aer not installed. Using slow StatevectorSampler.")
            sampler = StatevectorSampler()

    # Initial parameters
    np.random.seed(42)
    x0 = np.random.uniform(0, np.pi, n_params)

    if method == "adaptive":
        # AdaptiveHGLE: auto-configures based on HES diagnostics
        objective = AdaptiveHGLE(sampler, ansatz, cost_op)
        result = minimize(objective, x0, method="COBYLA", options={"maxiter": 200})

        results = {
            "energy": result.fun,
            "optimal_params": result.x,
            "eval_count": objective.eval_count,
            "selected_regime": objective.selected_regime,
            "hes": objective.pilot_diagnostics.hes if objective.pilot_diagnostics else None,
            "bottleneck": objective.pilot_diagnostics.bottleneck if objective.pilot_diagnostics else None,
        }

    elif method == "hgle_sampler":
        # HGLESampler: manual configuration
        config = HGLEConfig(
            n_samples=1024,
            rank=min(n_qubits + len(edges), 10),
            tau=1.0,
            track_diagnostics=True,
        )
        objective = HGLESampler(sampler, ansatz, cost_op, config=config)
        result = minimize(objective, x0, method="COBYLA", options={"maxiter": 200})

        diag = objective.get_latest_diagnostics()
        results = {
            "energy": result.fun,
            "optimal_params": result.x,
            "eval_count": objective.eval_count,
            "kappa_history": objective.kappa_history,
            "hes": diag.hes if diag else None,
            "bottleneck": diag.bottleneck if diag else None,
        }

    elif method == "full_hgle":
        # HGLE class: complete solution
        hgle = HGLE(sampler, ansatz, optimizer="adaptive")
        hgle_result = hgle.compute_minimum_eigenvalue(cost_op)

        results = {
            "energy": hgle_result.eigenvalue,
            "optimal_params": hgle_result.optimal_point,
            "eval_count": hgle_result.optimizer_evals,
            "time": hgle_result.optimizer_time,
            "selected_regime": hgle_result.selected_regime,
            "kappa_history": hgle_result.kappa_history,
            "optimal_circuit": hgle_result.optimal_circuit,
        }

    else:
        raise ValueError(f"Unknown method: {method}")

    # Analyze the solution
    if "optimal_circuit" in results:
        opt_circuit = results["optimal_circuit"]
    else:
        opt_circuit = ansatz.assign_parameters(results["optimal_params"])

    sv = Statevector(opt_circuit)
    probs = sv.probabilities_dict()

    # Find best bitstring
    best_bitstring = max(probs, key=probs.get)
    best_prob = probs[best_bitstring]

    # Compute cut value
    cut_value = 0.0
    for edge in edges:
        if len(edge) == 2:
            i, j = edge
            weight = 1.0
        else:
            i, j, weight = edge
        # Qiskit uses little-endian ordering
        if best_bitstring[-(i+1)] != best_bitstring[-(j+1)]:
            cut_value += weight

    results["best_bitstring"] = best_bitstring
    results["best_probability"] = best_prob
    results["cut_value"] = cut_value

    if verbose:
        print(f"\nResults:")
        print(f"  HGLE Energy: {results['energy']:.4f}")
        print(f"  Evaluations: {results['eval_count']}")
        if "selected_regime" in results and results["selected_regime"]:
            print(f"  Selected regime: {results['selected_regime']}")
        if "hes" in results and results["hes"]:
            print(f"  HES score: {results['hes']:.3f}")
            print(f"  Bottleneck: {results['bottleneck']}")
        print(f"\nSolution:")
        print(f"  Best bitstring: {best_bitstring}")
        print(f"  Probability: {best_prob:.3f}")
        print(f"  Cut value: {cut_value}")

    return results


def brute_force_maxcut(edges, n_qubits):
    """Find optimal MaxCut solution by brute force."""
    best_cut = -np.inf
    best_bitstring = None

    for i in range(2**n_qubits):
        bitstring = format(i, f"0{n_qubits}b")
        cut_value = 0.0

        for edge in edges:
            if len(edge) == 2:
                u, v = edge
                weight = 1.0
            else:
                u, v, weight = edge
            if bitstring[u] != bitstring[v]:
                cut_value += weight

        if cut_value > best_cut:
            best_cut = cut_value
            best_bitstring = bitstring

    return best_cut, best_bitstring


def generate_er_graph(n_nodes: int, edge_prob: float, seed: int = 42) -> list[tuple[int, int]]:
    """Generate Erdős-Rényi random graph.

    Args:
        n_nodes: Number of nodes.
        edge_prob: Probability of edge between any two nodes.
        seed: Random seed for reproducibility.

    Returns:
        List of edges [(i, j), ...].
    """
    np.random.seed(seed)
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if np.random.random() < edge_prob:
                edges.append((i, j))
    return edges


def main():
    print("="*60)
    print("HGLE-QAOA MaxCut Examples")
    print("="*60)

    # Example 1: Simple triangle graph
    print("\n" + "="*60)
    print("Example 1: Triangle Graph (3 nodes)")
    print("="*60)

    edges = [(0, 1), (1, 2), (0, 2)]
    n_qubits = 3

    opt_cut, opt_bs = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal solution: cut={opt_cut}, bitstring={opt_bs}")

    results = solve_maxcut_with_hgle(edges, n_qubits, depth=1, method="hgle_sampler")
    print(f"Approximation ratio: {results['cut_value'] / opt_cut:.3f}")

    # Example 2: 4-node complete graph
    print("\n" + "="*60)
    print("Example 2: Complete Graph K4 (4 nodes)")
    print("="*60)

    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    n_qubits = 4

    opt_cut, opt_bs = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal solution: cut={opt_cut}, bitstring={opt_bs}")

    results = solve_maxcut_with_hgle(edges, n_qubits, depth=2, method="adaptive")
    print(f"Approximation ratio: {results['cut_value'] / opt_cut:.3f}")

    # Example 3: Weighted graph
    print("\n" + "="*60)
    print("Example 3: Weighted Graph")
    print("="*60)

    edges = [
        (0, 1, 2.0),
        (1, 2, 1.5),
        (2, 3, 1.0),
        (3, 0, 0.5),
        (0, 2, 3.0),
    ]
    n_qubits = 4

    opt_cut, opt_bs = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal solution: cut={opt_cut}, bitstring={opt_bs}")

    results = solve_maxcut_with_hgle(edges, n_qubits, depth=2, method="full_hgle")
    print(f"Approximation ratio: {results['cut_value'] / opt_cut:.3f}")

    # Example 4: Larger graph (6 nodes)
    print("\n" + "="*60)
    print("Example 4: 6-Node Graph")
    print("="*60)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0),  # Ring
        (0, 3), (1, 4), (2, 5)  # Cross edges
    ]
    n_qubits = 6

    opt_cut, opt_bs = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal solution: cut={opt_cut}, bitstring={opt_bs}")

    results = solve_maxcut_with_hgle(edges, n_qubits, depth=3, method="adaptive")
    print(f"Approximation ratio: {results['cut_value'] / opt_cut:.3f}")

    # Example 5: 12-node ER graph (sparse)
    print("\n" + "="*60)
    print("Example 5: 12-Node ER Graph (p=0.3, sparse)")
    print("="*60)

    n_qubits = 12
    edges = generate_er_graph(n_qubits, edge_prob=0.3, seed=42)
    print(f"Generated {len(edges)} edges")

    opt_cut, opt_bs = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal solution: cut={opt_cut}, bitstring={opt_bs}")

    results = solve_maxcut_with_hgle(edges, n_qubits, depth=2, method="full_hgle")
    print(f"Approximation ratio: {results['cut_value'] / opt_cut:.3f}")

    # Example 6: 12-node ER graph (dense)
    print("\n" + "="*60)
    print("Example 6: 12-Node ER Graph (p=0.5, dense)")
    print("="*60)

    n_qubits = 12
    edges = generate_er_graph(n_qubits, edge_prob=0.5, seed=123)
    print(f"Generated {len(edges)} edges")

    opt_cut, opt_bs = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal solution: cut={opt_cut}, bitstring={opt_bs}")

    results = solve_maxcut_with_hgle(edges, n_qubits, depth=3, method="adaptive")
    print(f"Approximation ratio: {results['cut_value'] / opt_cut:.3f}")

    # Example 7: 12-node weighted ER graph
    print("\n" + "="*60)
    print("Example 7: 12-Node Weighted ER Graph")
    print("="*60)

    n_qubits = 12
    np.random.seed(789)
    edges = []
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if np.random.random() < 0.4:
                weight = round(np.random.uniform(0.5, 2.0), 2)
                edges.append((i, j, weight))
    print(f"Generated {len(edges)} weighted edges")

    opt_cut, opt_bs = brute_force_maxcut(edges, n_qubits)
    print(f"Optimal solution: cut={opt_cut:.2f}, bitstring={opt_bs}")

    results = solve_maxcut_with_hgle(edges, n_qubits, depth=2, method="adaptive")
    print(f"Approximation ratio: {results['cut_value'] / opt_cut:.3f}")

    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60)


if __name__ == "__main__":
    main()
