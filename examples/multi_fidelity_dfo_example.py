#!/usr/bin/env python3
"""Multi-Fidelity Compression with DFO Trust Region Optimizer.

This example demonstrates using the adaptive multi-fidelity compression
strategy with the DFO (Derivative-Free Optimization) trust region optimizer.

The key insight is that multi-fidelity requires iteration context to properly
transition weights from exploration (SVD) to exploitation (Direct). This
example shows two approaches:

1. **Wrapper approach**: Wrap the objective to track iterations
2. **Energy-history approach**: Use the strategy's energy history length as proxy

The DFO trust region optimizer is particularly well-suited for multi-fidelity
because it builds quadratic models that benefit from the smooth landscapes
that compression creates.

Usage:
    python examples/multi_fidelity_dfo_example.py
"""

import time
from dataclasses import dataclass

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    DFOTrustRegion,
    DFOConfig,
    AdaptiveMultiFidelityConfig,
)
from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression

np.random.seed(42)


def create_random_maxcut_graph(n_nodes: int, edge_probability: float = 0.3) -> list[tuple[int, int]]:
    """Create a random graph for MaxCut."""
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if np.random.random() < edge_probability:
                edges.append((i, j))
    return edges


def create_maxcut_hamiltonian(n_qubits: int, edges: list[tuple[int, int]]) -> SparsePauliOp:
    """Create MaxCut cost Hamiltonian for minimization."""
    terms = []
    coeffs = []
    terms.append("I" * n_qubits)
    coeffs.append(-len(edges) / 2)
    for i, j in edges:
        pauli = ["I"] * n_qubits
        pauli[i] = "Z"
        pauli[j] = "Z"
        terms.append("".join(pauli))
        coeffs.append(0.5)
    return SparsePauliOp.from_list(list(zip(terms, coeffs)))


def compute_true_energy(params, ansatz, cost_op) -> float:
    """Compute exact expectation value."""
    bound = ansatz.assign_parameters(params)
    return Statevector(bound).expectation_value(cost_op).real


@dataclass
class Result:
    """Optimization result."""
    method: str
    final_energy: float
    true_energy: float
    n_evals: int
    runtime: float
    weight_history: list | None = None


class MultiFidelityObjective:
    """Wrapper that provides iteration context to multi-fidelity strategy.

    This wrapper tracks iteration count and calls set_context on the
    strategy before each evaluation, enabling proper weight transitions.
    """

    def __init__(
        self,
        hgle_sampler: HGLESampler,
        strategy: AdaptiveMultiFidelityCompression,
        total_budget: int,
    ):
        self.hgle = hgle_sampler
        self.strategy = strategy
        self.total_budget = total_budget
        self.iteration = 0
        self.weight_history = []

    def __call__(self, params) -> float:
        # Set context before evaluation
        self.strategy.set_context(
            iteration=self.iteration,
            total_budget=self.total_budget,
        )

        # Evaluate
        result = self.hgle.evaluate(params)

        # Track weights
        self.weight_history.append(self.strategy.weights)
        self.iteration += 1

        return result.energy


def run_dfo_with_multi_fidelity(
    ansatz,
    cost_op,
    sampler,
    n_samples: int,
    max_evals: int,
    x0,
) -> Result:
    """Run DFO trust region with multi-fidelity compression."""

    # Create multi-fidelity strategy
    strategy = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.5),
    )

    # Create HGLE sampler with multi-fidelity config
    config = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=AdaptiveMultiFidelityConfig(
            initial_weights=(0.5, 0.3, 0.2),
            total_budget=max_evals,
            svd_rank=int(len(cost_op) * 0.5),
        ),
    )
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=strategy)

    # Wrap to provide iteration context
    objective = MultiFidelityObjective(hgle, strategy, total_budget=max_evals)

    # Configure DFO
    dfo_config = DFOConfig(
        initial_radius=1.0,
        max_radius=2.0,
        min_radius=1e-4,
        max_iterations=max_evals,
    )

    # Run optimization
    start = time.time()
    dfo = DFOTrustRegion(objective, len(x0), config=dfo_config)
    result = dfo.minimize(x0.copy())
    runtime = time.time() - start

    # Compute true energy
    true_energy = compute_true_energy(result.optimal_params, ansatz, cost_op)

    return Result(
        method="DFO + Multi-Fidelity",
        final_energy=result.optimal_value,
        true_energy=true_energy,
        n_evals=objective.iteration,
        runtime=runtime,
        weight_history=objective.weight_history,
    )


def run_dfo_with_svd(
    ansatz,
    cost_op,
    sampler,
    n_samples: int,
    max_evals: int,
    x0,
) -> Result:
    """Run DFO trust region with standard SVD compression (baseline)."""
    from qiskit_addon_hgle import LeverageCompression

    config = HGLEConfig(
        n_samples=n_samples,
        rank_fraction=0.5,
    )
    strategy = LeverageCompression()
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=strategy)

    eval_count = [0]
    def objective(params):
        eval_count[0] += 1
        return hgle.evaluate(params).energy

    dfo_config = DFOConfig(
        initial_radius=1.0,
        max_radius=2.0,
        min_radius=1e-4,
        max_iterations=max_evals,
    )

    start = time.time()
    dfo = DFOTrustRegion(objective, len(x0), config=dfo_config)
    result = dfo.minimize(x0.copy())
    runtime = time.time() - start

    true_energy = compute_true_energy(result.optimal_params, ansatz, cost_op)

    return Result(
        method="DFO + SVD",
        final_energy=result.optimal_value,
        true_energy=true_energy,
        n_evals=eval_count[0],
        runtime=runtime,
    )


def print_weight_evolution(result: Result):
    """Print weight evolution."""
    if not result.weight_history:
        return

    history = result.weight_history
    print(f"\n{result.method} - Weight Evolution:")
    print("-" * 60)
    print(f"{'Iteration':>10} {'α_SVD':>10} {'α_PB':>10} {'α_Direct':>10}")
    print("-" * 60)

    n = len(history)
    indices = [0, n // 4, n // 2, 3 * n // 4, n - 1]
    for i in indices:
        if i < n:
            w = history[i]
            print(f"{i:>10} {w[0]:>10.3f} {w[1]:>10.3f} {w[2]:>10.3f}")
    print("-" * 60)


def main():
    """Run the comparison."""
    print("=" * 80)
    print("MULTI-FIDELITY COMPRESSION WITH DFO TRUST REGION")
    print("=" * 80)

    # Problem setup
    n_qubits = 14
    p = 2  # QAOA depth
    n_samples = 1024
    max_evals = 200

    print(f"\nProblem Configuration:")
    print(f"  - Qubits: {n_qubits}")
    print(f"  - QAOA depth: {p}")
    print(f"  - Shots per evaluation: {n_samples}")
    print(f"  - Max evaluations: {max_evals}")

    # Create problem
    edges = create_random_maxcut_graph(n_qubits, edge_probability=0.3)
    cost_op = create_maxcut_hamiltonian(n_qubits, edges)

    print(f"  - Graph edges: {len(edges)}")
    print(f"  - Hamiltonian terms: {len(cost_op)}")

    # Create ansatz
    ansatz_raw = QAOAAnsatz(cost_op, reps=p)
    ansatz = transpile(ansatz_raw, basis_gates=["cx", "u3", "u2", "u1", "id", "x", "y", "z", "h", "s", "t", "rz", "rx", "ry"])
    n_params = ansatz.num_parameters
    print(f"  - Parameters: {n_params}")

    # Create sampler
    sampler = AerSampler()

    # Initial parameters
    x0 = np.random.uniform(-np.pi, np.pi, n_params)

    results = []

    # 1. DFO + SVD (baseline)
    print("\n[1/2] Running DFO + SVD (baseline)...")
    result_svd = run_dfo_with_svd(ansatz, cost_op, sampler, n_samples, max_evals, x0)
    results.append(result_svd)
    print(f"      Final energy: {result_svd.final_energy:.4f}")
    print(f"      True energy: {result_svd.true_energy:.4f}")

    # 2. DFO + Multi-Fidelity
    print("\n[2/2] Running DFO + Multi-Fidelity...")
    result_mf = run_dfo_with_multi_fidelity(ansatz, cost_op, sampler, n_samples, max_evals, x0)
    results.append(result_mf)
    print(f"      Final energy: {result_mf.final_energy:.4f}")
    print(f"      True energy: {result_mf.true_energy:.4f}")

    # Print comparison
    print("\n" + "=" * 80)
    print("RESULTS COMPARISON")
    print("=" * 80)
    print(f"{'Method':<30} {'Est. Energy':>12} {'True Energy':>12} {'Evals':>8} {'Runtime':>10}")
    print("-" * 80)

    for r in sorted(results, key=lambda x: x.true_energy):
        print(f"{r.method:<30} {r.final_energy:>12.4f} {r.true_energy:>12.4f} {r.n_evals:>8} {r.runtime:>10.2f}s")
    print("=" * 80)

    # Print weight evolution
    print_weight_evolution(result_mf)

    # Analysis
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    diff = result_svd.true_energy - result_mf.true_energy
    if diff > 0:
        print(f"\nMulti-Fidelity outperformed SVD by {diff:.4f} (true energy)")
    else:
        print(f"\nSVD outperformed Multi-Fidelity by {-diff:.4f} (true energy)")

    # Weight transition analysis
    if result_mf.weight_history:
        h = result_mf.weight_history
        if len(h) > 10:
            early_svd = np.mean([w[0] for w in h[:10]])
            late_svd = np.mean([w[0] for w in h[-10:]])
            early_d = np.mean([w[2] for w in h[:10]])
            late_d = np.mean([w[2] for w in h[-10:]])

            print(f"\nWeight adaptation:")
            print(f"  Early α_SVD: {early_svd:.3f} → Late: {late_svd:.3f}")
            print(f"  Early α_Direct: {early_d:.3f} → Late: {late_d:.3f}")

            if late_svd < early_svd and late_d > early_d:
                print("  ✓ Weights correctly transitioned from exploration to exploitation")

    print("\n" + "=" * 80)

    return results


if __name__ == "__main__":
    main()
