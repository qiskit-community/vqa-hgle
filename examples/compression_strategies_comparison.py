#!/usr/bin/env python3
"""
Example: Comparing Compression Strategies in HGLE

This script demonstrates and compares all compression strategies available
in qiskit-addon-hgle:

1. No Compression (vanilla QAOA) - direct energy evaluation
2. LeverageCompression - SVD-based compression (default HGLE)
3. AdaptiveRankCompression - VC-adaptive rank selection
4. ParityBasisCompression - Fixed Walsh-Hadamard basis (exact sparsity)
5. CachedCompression - SVD caching for repeated evaluations

Key metrics compared:
- Energy estimate accuracy
- Residual fraction κ_r
- Computational cost
- Convergence behavior

Usage:
    python examples/compression_strategies_comparison.py
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from _utils import create_qaoa_ansatz
from qiskit.primitives import StatevectorSampler

from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    LeverageCompression,
    AdaptiveRankCompression,
    ParityBasisCompression,
    CachedCompression,
)
from qiskit_addon_hgle.utils import maxcut_operator


@dataclass
class StrategyResult:
    """Results from running optimization with a specific strategy."""
    name: str
    final_energy: float  # Energy reported by the optimizer (may be compressed estimate)
    true_energy: float   # Actual quantum expectation value at optimal params
    optimal_params: np.ndarray
    eval_count: int
    total_time: float
    kappa_history: list[float]
    energy_history: list[float]
    mean_kappa: float
    final_kappa: float


def compute_true_energy(ansatz, cost_op, params):
    """Compute exact expectation value at given parameters."""
    from qiskit.quantum_info import Statevector
    bound_circuit = ansatz.assign_parameters(params)
    state = Statevector(bound_circuit)
    return state.expectation_value(cost_op).real


def create_maxcut_problem(n_qubits: int, edge_density: float = 0.5,
                          weighted: bool = False, seed: int = 42):
    """Create a random MaxCut problem instance.

    Args:
        n_qubits: Number of nodes in the graph.
        edge_density: Probability of edge between any two nodes.
        weighted: If True, assign random weights to edges.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (edges, cost_operator).
    """
    rng = np.random.default_rng(seed)
    edges = []

    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if rng.random() < edge_density:
                if weighted:
                    weight = rng.uniform(0.5, 2.0)
                    edges.append((i, j, weight))
                else:
                    edges.append((i, j))

    if len(edges) == 0:
        edges = [(0, 1)]

    cost_op = maxcut_operator(edges, n_qubits=n_qubits)
    return edges, cost_op


def evaluate_no_compression(ansatz, cost_op, sampler, x0, max_iter=100):
    """Baseline: Optimize using direct energy estimation (no HGLE compression).

    This computes the exact expected energy from the quantum state.
    """
    from qiskit.quantum_info import Statevector, SparsePauliOp

    energy_history = []
    eval_count = 0

    def objective(params):
        nonlocal eval_count
        eval_count += 1

        bound_circuit = ansatz.assign_parameters(params)
        state = Statevector(bound_circuit)
        energy = state.expectation_value(cost_op).real
        energy_history.append(energy)
        return energy

    start_time = time.time()
    result = minimize(objective, x0, method="COBYLA",
                      options={"maxiter": max_iter})
    total_time = time.time() - start_time

    # For exact method, reported and true energy are the same
    true_energy = compute_true_energy(ansatz, cost_op, result.x)

    return StrategyResult(
        name="No Compression (Exact)",
        final_energy=result.fun,
        true_energy=true_energy,
        optimal_params=result.x,
        eval_count=eval_count,
        total_time=total_time,
        kappa_history=[],
        energy_history=energy_history,
        mean_kappa=0.0,
        final_kappa=0.0,
    )


def evaluate_with_strategy(strategy, strategy_name, ansatz, cost_op,
                           sampler, x0, config, max_iter=100):
    """Run optimization with a specific compression strategy."""

    hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=strategy)

    start_time = time.time()
    result = minimize(hgle, x0, method="COBYLA", options={"maxiter": max_iter})
    total_time = time.time() - start_time

    kappa_history = hgle.kappa_history
    energy_history = hgle.energy_history

    # Compute true energy at the found parameters
    true_energy = compute_true_energy(ansatz, cost_op, result.x)

    return StrategyResult(
        name=strategy_name,
        final_energy=result.fun,
        true_energy=true_energy,
        optimal_params=result.x,
        eval_count=hgle.eval_count,
        total_time=total_time,
        kappa_history=kappa_history,
        energy_history=energy_history,
        mean_kappa=np.mean(kappa_history) if kappa_history else 0.0,
        final_kappa=kappa_history[-1] if kappa_history else 0.0,
    )


def run_comparison(n_qubits: int = 6, depth: int = 2, weighted: bool = True,
                   max_iter: int = 100, seed: int = 42):
    """Run full comparison of all compression strategies.

    Args:
        n_qubits: Number of qubits (graph nodes).
        depth: QAOA circuit depth.
        weighted: Use weighted edges (shows parity-basis advantage).
        max_iter: Maximum optimizer iterations.
        seed: Random seed.

    Returns:
        Dictionary with all results.
    """
    print(f"\n{'='*70}")
    print(f"HGLE Compression Strategy Comparison")
    print(f"{'='*70}")
    print(f"Problem: MaxCut on {n_qubits}-node random graph")
    print(f"QAOA depth: {depth}")
    print(f"Weighted edges: {weighted}")
    print(f"Max iterations: {max_iter}")
    print(f"{'='*70}\n")

    edges, cost_op = create_maxcut_problem(n_qubits, edge_density=0.6,
                                            weighted=weighted, seed=seed)
    print(f"Graph edges: {edges}")
    print(f"Number of Hamiltonian terms: {n_qubits + len(edges)}")

    ansatz = create_qaoa_ansatz(cost_op, reps=depth)
    n_params = ansatz.num_parameters
    print(f"Number of parameters: {n_params}\n")

    sampler = StatevectorSampler()

    np.random.seed(seed)
    x0 = np.random.uniform(0, np.pi, n_params)

    n_features = n_qubits + len(edges)
    base_config = HGLEConfig(
        n_samples=1024,
        rank=min(n_features, 10),
        tau=1.0,
        track_diagnostics=True,
    )

    results = {}

    print("Running comparisons...\n")

    print("1. No Compression (Exact energy)...")
    results["exact"] = evaluate_no_compression(ansatz, cost_op, sampler, x0.copy(), max_iter)
    print(f"   True Energy: {results['exact'].true_energy:.6f}, "
          f"Time: {results['exact'].total_time:.2f}s\n")

    print("2. LeverageCompression (SVD-based, default HGLE)...")
    results["leverage"] = evaluate_with_strategy(
        LeverageCompression(),
        "LeverageCompression",
        ansatz, cost_op, sampler, x0.copy(), base_config, max_iter
    )
    print(f"   True Energy: {results['leverage'].true_energy:.6f}, "
          f"κ_r: {results['leverage'].mean_kappa:.4f}, "
          f"Time: {results['leverage'].total_time:.2f}s\n")

    print("3. AdaptiveRankCompression (VC-adaptive rank)...")
    results["adaptive"] = evaluate_with_strategy(
        AdaptiveRankCompression(kappa_threshold=0.3),
        "AdaptiveRankCompression",
        ansatz, cost_op, sampler, x0.copy(), base_config, max_iter
    )
    print(f"   True Energy: {results['adaptive'].true_energy:.6f}, "
          f"κ_r: {results['adaptive'].mean_kappa:.4f}, "
          f"Time: {results['adaptive'].total_time:.2f}s\n")

    print("4. ParityBasisCompression (exact mode, κ_r = 0)...")
    results["parity_exact"] = evaluate_with_strategy(
        ParityBasisCompression(rank_mode="exact"),
        "ParityBasis (exact)",
        ansatz, cost_op, sampler, x0.copy(), base_config, max_iter
    )
    print(f"   True Energy: {results['parity_exact'].true_energy:.6f}, "
          f"κ_r: {results['parity_exact'].mean_kappa:.6f}, "
          f"Time: {results['parity_exact'].total_time:.2f}s\n")

    print("5. ParityBasisCompression (smoothing mode, rank=5)...")
    results["parity_smooth"] = evaluate_with_strategy(
        ParityBasisCompression(rank_mode="top_k", smoothing_rank=5),
        "ParityBasis (smooth)",
        ansatz, cost_op, sampler, x0.copy(), base_config, max_iter
    )
    print(f"   True Energy: {results['parity_smooth'].true_energy:.6f}, "
          f"κ_r: {results['parity_smooth'].mean_kappa:.4f}, "
          f"Time: {results['parity_smooth'].total_time:.2f}s\n")

    print("6. CachedCompression (SVD caching)...")
    results["cached"] = evaluate_with_strategy(
        CachedCompression(cache_threshold=0.1),
        "CachedCompression",
        ansatz, cost_op, sampler, x0.copy(), base_config, max_iter
    )
    print(f"   True Energy: {results['cached'].true_energy:.6f}, "
          f"κ_r: {results['cached'].mean_kappa:.4f}, "
          f"Time: {results['cached'].total_time:.2f}s\n")

    return results, edges


def print_summary_table(results: dict):
    """Print a formatted comparison table."""
    print(f"\n{'='*100}")
    print("SUMMARY TABLE")
    print(f"{'='*100}")
    print(f"{'Strategy':<25} {'True Energy':>12} {'Compressed':>12} {'Mean κ_r':>10} "
          f"{'Evals':>8} {'Time (s)':>10}")
    print(f"{'-'*100}")

    exact_energy = results["exact"].true_energy

    for key, r in results.items():
        print(f"{r.name:<25} {r.true_energy:>12.6f} {r.final_energy:>12.6f} "
              f"{r.mean_kappa:>10.6f} {r.eval_count:>8} {r.total_time:>10.2f}")

    print(f"{'-'*100}")
    print(f"\nReference (optimal reachable): {exact_energy:.6f}")
    print(f"\nNotes:")
    print(f"  - True Energy: Actual quantum expectation value at found parameters")
    print(f"  - Compressed: Energy estimate reported by HGLE (what optimizer sees)")
    print(f"  - κ_r = 0 means lossless compression, but does NOT guarantee better optimization")
    print(f"  - Compare strategies by True Energy, not Compressed energy")


def analyze_kappa_behavior(results: dict):
    """Analyze and print κ_r behavior across strategies."""
    print(f"\n{'='*70}")
    print("RESIDUAL FRACTION (κ_r) ANALYSIS")
    print(f"{'='*70}")

    print("\nTheoretical Background:")
    print("  - κ_r measures how much of coefficient vector c is discarded")
    print("  - κ_r = 0 means lossless compression (exact representation)")
    print("  - SVD-based methods have κ_r > 0 even at moderate ranks")
    print("  - Parity-basis achieves κ_r = 0 at rank = |supp(c)| (Theorem 4.5)")

    print("\nObserved κ_r values:")
    for key, r in results.items():
        if r.kappa_history:
            print(f"\n  {r.name}:")
            print(f"    First evaluation: {r.kappa_history[0]:.6f}")
            print(f"    Mean: {r.mean_kappa:.6f}")
            print(f"    Final: {r.final_kappa:.6f}")
            print(f"    Min/Max: {min(r.kappa_history):.6f} / {max(r.kappa_history):.6f}")


def demonstrate_parity_basis_theory():
    """Demonstrate key theoretical properties of ParityBasisCompression."""
    print(f"\n{'='*70}")
    print("PARITY-BASIS THEORETICAL DEMONSTRATION")
    print(f"{'='*70}")

    print("\nKey Theorems from companion analysis:")
    print("  Theorem 4.5: At rank r = |supp(c)|, κ_r^PB = 0 exactly")
    print("  Theorem 4.8: Optimal rank selection by c_S^2")
    print("  Corollary 4.9: For uniform |J_ij| = J, κ_r = sqrt(1 - r/m)")

    n_qubits = 4
    edges = [(0, 1), (1, 2), (2, 3), (0, 3)]
    cost_op = maxcut_operator(edges, n_qubits=n_qubits)

    print(f"\nTest case: 4-node cycle graph (uniform couplings)")
    print(f"  Edges: {edges}")

    ansatz = create_qaoa_ansatz(cost_op, reps=1)
    sampler = StatevectorSampler()

    np.random.seed(42)
    params = np.random.uniform(0, np.pi, ansatz.num_parameters)

    config = HGLEConfig(n_samples=2048, track_diagnostics=True)

    from qiskit_addon_hgle.features import extract_ising_structure
    _, coeffs = extract_ising_structure(cost_op)
    support_size = np.sum(np.abs(coeffs) > 1e-10)
    print(f"  |supp(c)| = {support_size} (only ZZ edge terms, no local fields in MaxCut)")

    print("\nComparing κ_r at different ranks:\n")
    print(f"{'Rank':>6} {'Parity κ_r':>15} {'Leverage κ_r':>15} {'Theory (Cor 4.9)':>18}")
    print(f"{'-'*60}")

    for r in [1, 2, 3, 4]:
        parity = ParityBasisCompression(rank_mode="top_k", smoothing_rank=r)
        leverage = LeverageCompression()

        hgle_parity = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=parity)
        hgle_leverage = HGLESampler(sampler, ansatz, cost_op,
                                     config=HGLEConfig(n_samples=2048, rank=r),
                                     strategy=leverage)

        hgle_parity(params)
        hgle_leverage(params)

        kappa_parity = hgle_parity.kappa_history[-1]
        kappa_leverage = hgle_leverage.kappa_history[-1]

        theory_kappa = np.sqrt(max(0, 1 - r / support_size))

        print(f"{r:>6} {kappa_parity:>15.6f} {kappa_leverage:>15.6f} {theory_kappa:>18.6f}")

    print(f"\nNote: Parity κ_r matches theory sqrt(1 - r/m) exactly for uniform couplings")
    print(f"      At rank {support_size}, parity achieves κ_r = 0 (Theorem 4.5)")
    print(f"      Leverage κ_r is data-dependent and typically higher")


def main():
    """Run the full compression strategy comparison."""

    results, edges = run_comparison(
        n_qubits=6,
        depth=2,
        weighted=True,
        max_iter=100,
        seed=42
    )

    print_summary_table(results)

    analyze_kappa_behavior(results)

    demonstrate_parity_basis_theory()

    print(f"\n{'='*70}")
    print("CONCLUSIONS")
    print(f"{'='*70}")
    print("""
1. ParityBasisCompression (exact mode) achieves κ_r = 0 by design
   - This is the theoretical guarantee from Theorem 4.5
   - No SVD computation required - just coefficient indexing

2. For weighted graphs, parity-basis has advantage over SVD-based
   - Heavy-tailed couplings benefit from top-k selection (Theorem 4.8)
   - Closed-form residual allows controllable smoothing

3. Trade-off: κ_r = 0 does NOT mean better optimization
   - Section 8 of companion analysis explains this
   - SVD smoothing can help escape local minima
   - Parity-basis at full rank = vanilla QAOA

4. Use cases:
   - ParityBasis (exact): When you want exact surrogate, diagnostics
   - ParityBasis (smooth): Controllable frequency-selective smoothing
   - Leverage/Adaptive: When landscape smoothing helps optimization
""")


if __name__ == "__main__":
    main()
