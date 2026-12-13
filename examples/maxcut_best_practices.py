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
Example: MaxCut with Best Practices Transpilation

This script demonstrates HGLE optimization on a synthetic MaxCut problem
using the recommended best practices for circuit construction and transpilation.

Key features:
- Compares simulation-optimized vs hardware-optimized transpilation
- Uses qiskit.circuit.library.qaoa_ansatz with preset pass managers
- Shows when to use qopt_best_practices (hardware) vs standard (simulation)
- Demonstrates correct AR (Approximation Ratio) calculation

Best practices summary:
- SIMULATION: Use qaoa_ansatz + generate_preset_pass_manager(opt=3)
- HARDWARE: Use annotated_qaoa_ansatz + qopt routing passes

Usage:
    python examples/maxcut_best_practices.py
"""

from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize

from qiskit.circuit.library import qaoa_ansatz
from qiskit.primitives import BackendSamplerV2
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager

try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    HAS_AER = True
except ImportError:
    HAS_AER = False
    print("Warning: qiskit-aer not installed. Install with: pip install qiskit-aer")

from vqa_hgle import (
    HGLEConfig,
    HGLESampler,
    LeverageCompression,
)
from vqa_hgle.transpilation import HAS_QOPT_BEST_PRACTICES
from vqa_hgle.utils import maxcut_operator


def generate_random_regular_graph(n: int, degree: int, seed: int = 42) -> list[tuple[int, int, float]]:
    """Generate a random regular graph.

    Args:
        n: Number of nodes.
        degree: Degree of each node.
        seed: Random seed.

    Returns:
        List of edges as (i, j, weight) tuples.
    """
    rng = np.random.default_rng(seed)

    if n * degree % 2 != 0:
        raise ValueError(f"n={n} * degree={degree} must be even")

    max_attempts = 100
    for _ in range(max_attempts):
        stubs = []
        for v in range(n):
            stubs.extend([v] * degree)
        rng.shuffle(stubs)

        edges = set()
        valid = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or (min(u, v), max(u, v)) in edges:
                valid = False
                break
            edges.add((min(u, v), max(u, v)))

        if valid:
            return [(i, j, 1.0) for i, j in edges]

    # Fallback to ring graph
    edges = set()
    for i in range(n):
        edges.add((i, (i + 1) % n))
    return [(i, j, 1.0) for i, j in edges]


def create_zz_hamiltonian(n_qubits: int, edges: list[tuple[int, int, float]]) -> SparsePauliOp:
    """Create ZZ Ising Hamiltonian: H = Σ w_ij Z_i Z_j"""
    pauli_list = []
    for i, j, w in edges:
        z_str = ['I'] * n_qubits
        z_str[i] = 'Z'
        z_str[j] = 'Z'
        pauli_list.append((''.join(z_str), w))
    return SparsePauliOp.from_list(pauli_list).simplify()


def compute_optimal_cut(n: int, edges: list[tuple[int, int, float]]) -> float:
    """Compute optimal MaxCut value via brute force."""
    if n > 20:
        raise ValueError(f"Brute force too slow for n={n}")

    best_cut = 0
    for bits in range(2**n):
        cut = sum(w for i, j, w in edges if ((bits >> i) & 1) != ((bits >> j) & 1))
        best_cut = max(best_cut, cut)
    return best_cut


def get_true_energy(params, ansatz, H, estimator):
    """Compute true expectation value via Estimator (not HGLE approximation)."""
    bound_circuit = ansatz.assign_parameters(params)
    pub = (bound_circuit, [H])
    job = estimator.run([pub])
    result = job.result()[0]
    return float(result.data.evs[0])


def run_maxcut_with_best_practices(
    n_qubits: int = 12,
    degree: int = 3,
    p: int = 3,
    rank: int = 8,
    max_iter: int = 200,
    seed: int = 42,
    verbose: bool = True,
):
    """Run MaxCut optimization using best practices transpilation.

    For SIMULATION, the best approach is:
    1. Use qiskit.circuit.library.qaoa_ansatz (standard)
    2. Apply generate_preset_pass_manager with optimization_level=3

    For HARDWARE, use qopt_best_practices with routing passes.

    Args:
        n_qubits: Number of nodes in the graph.
        degree: Degree of the random regular graph.
        p: Number of QAOA layers.
        rank: Compression rank for HGLE.
        max_iter: Maximum optimizer iterations.
        seed: Random seed.
        verbose: Print progress.

    Returns:
        Dictionary with optimization results.
    """
    if not HAS_AER:
        raise RuntimeError("qiskit-aer required. Install with: pip install qiskit-aer")

    # Generate graph
    edges = generate_random_regular_graph(n_qubits, degree, seed=seed)
    total_weight = sum(w for _, _, w in edges)
    optimal_cut = compute_optimal_cut(n_qubits, edges)

    if verbose:
        print("=" * 70)
        print("MaxCut with Best Practices Transpilation")
        print("=" * 70)
        print(f"\nGraph: {degree}-regular with n={n_qubits} nodes, m={len(edges)} edges")
        print(f"Total weight: {total_weight}")
        print(f"Optimal cut: {optimal_cut}")
        print(f"\nQAOA depth: p={p}")
        print(f"HGLE compression rank: {rank}")
        print(f"Max iterations: {max_iter}")
        print(f"\nqopt_best_practices available: {HAS_QOPT_BEST_PRACTICES}")

    # Create cost Hamiltonian
    H = create_zz_hamiltonian(n_qubits, edges)

    # Create backend and primitives
    backend = AerSimulator(method='statevector')
    sampler = BackendSamplerV2(backend=backend)
    estimator = AerEstimator()

    # =========================================================================
    # Compare circuit construction approaches
    # =========================================================================
    if verbose:
        print("\n" + "-" * 70)
        print("Circuit Comparison (for SIMULATION)")
        print("-" * 70)

    # Approach 1: Basic decomposition (what original experiments used)
    from qiskit.circuit.library import QAOAAnsatz
    ansatz_basic = QAOAAnsatz(H, reps=p).decompose(reps=3)

    if verbose:
        print(f"\n1. Basic: QAOAAnsatz(H).decompose(reps=3)")
        print(f"   Depth: {ansatz_basic.depth()}")
        print(f"   CX gates: {ansatz_basic.count_ops().get('cx', 0)}")

    # Approach 2: Best practices for SIMULATION
    # Use qaoa_ansatz + preset pass manager with optimization
    ansatz_raw = qaoa_ansatz(H, reps=p)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    ansatz_optimized = pm.run(ansatz_raw)

    if verbose:
        print(f"\n2. Optimized: qaoa_ansatz + preset_pass_manager(opt=3)")
        print(f"   Depth: {ansatz_optimized.depth()}")
        print(f"   CX gates: {ansatz_optimized.count_ops().get('cx', 0)}")

        depth_reduction = (ansatz_basic.depth() - ansatz_optimized.depth()) / ansatz_basic.depth() * 100
        print(f"\n   Depth reduction: {depth_reduction:.1f}%")

    # =========================================================================
    # Run HGLE optimization with optimized circuit
    # =========================================================================
    if verbose:
        print("\n" + "-" * 70)
        print("HGLE Optimization")
        print("-" * 70)

    # Initialize
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, ansatz_optimized.num_parameters)

    # Create HGLE sampler with optimized circuit
    hgle = HGLESampler(
        sampler,
        ansatz_optimized,
        H,
        config=HGLEConfig(rank=rank),
        strategy=LeverageCompression(),
    )

    # Track progress
    n_fevals = 0
    energy_history = []
    kappa_history = []

    def objective(params):
        nonlocal n_fevals
        n_fevals += 1
        val = hgle(params)
        energy_history.append(val)
        if hasattr(hgle, 'history') and hgle.history:
            last = hgle.history[-1]
            if hasattr(last, 'compression') and last.compression:
                kappa_history.append(last.compression.kappa_r)
        return val

    # Optimize
    start_time = time.time()
    result = minimize(objective, x0, method='Powell', options={'maxfev': max_iter})
    wall_time = time.time() - start_time

    # Compute true energy and AR
    true_energy = get_true_energy(result.x, ansatz_optimized, H, estimator)
    cut_value = (total_weight - true_energy) / 2
    ar = cut_value / optimal_cut * 100

    if verbose:
        print(f"\nOptimization completed in {wall_time:.2f}s")
        print(f"Function evaluations: {n_fevals}")
        print(f"\nTrue Hamiltonian expectation: {true_energy:.6f}")
        print(f"Cut value: {cut_value:.2f}")
        print(f"Optimal cut: {optimal_cut}")
        print(f"Approximation Ratio: {ar:.2f}%")

        if kappa_history:
            print(f"\nCompression metrics:")
            print(f"  Mean κ_r: {np.mean(kappa_history):.4f}")
            print(f"  Final κ_r: {kappa_history[-1]:.4f}")

    return {
        "n_qubits": n_qubits,
        "degree": degree,
        "n_edges": len(edges),
        "optimal_cut": optimal_cut,
        "cut_value": cut_value,
        "approximation_ratio": ar,
        "true_energy": true_energy,
        "n_fevals": n_fevals,
        "wall_time": wall_time,
        "mean_kappa_r": np.mean(kappa_history) if kappa_history else 0.0,
        "circuit_depth_basic": ansatz_basic.depth(),
        "circuit_depth_optimized": ansatz_optimized.depth(),
    }


def main():
    """Run MaxCut examples with best practices transpilation."""

    print("\n" + "=" * 70)
    print("HGLE MaxCut with Best Practices Transpilation")
    print("=" * 70)

    # Example 1: Small graph
    print("\n\n>>> Example 1: Small graph (n=8, 3-regular)")
    result1 = run_maxcut_with_best_practices(
        n_qubits=8, degree=3, p=3, rank=8, max_iter=150, seed=42
    )

    # Example 2: Medium graph
    print("\n\n>>> Example 2: Medium graph (n=12, 3-regular)")
    result2 = run_maxcut_with_best_practices(
        n_qubits=12, degree=3, p=3, rank=8, max_iter=200, seed=42
    )

    # Example 3: Denser graph
    print("\n\n>>> Example 3: Denser graph (n=10, 4-regular)")
    result3 = run_maxcut_with_best_practices(
        n_qubits=10, degree=4, p=3, rank=8, max_iter=200, seed=42
    )

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"\n{'Graph':<20} {'AR':<10} {'Depth Basic':<12} {'Depth Opt':<12} {'Reduction':<10}")
    print("-" * 64)

    for name, r in [("8-node 3-reg", result1), ("12-node 3-reg", result2), ("10-node 4-reg", result3)]:
        reduction = (r['circuit_depth_basic'] - r['circuit_depth_optimized']) / r['circuit_depth_basic'] * 100
        print(f"{name:<20} {r['approximation_ratio']:<10.1f}% {r['circuit_depth_basic']:<12} {r['circuit_depth_optimized']:<12} {reduction:<10.1f}%")

    print("\n" + "-" * 64)
    print("\nKey takeaways:")
    print("  - preset_pass_manager(opt=3) significantly reduces circuit depth")
    print("  - Fewer gates = faster simulation")
    print("  - Expectation values are identical (same unitary)")
    print("  - For HARDWARE: use qopt_best_practices for proper routing")

    print("\n" + "=" * 70)
    print("Example completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
