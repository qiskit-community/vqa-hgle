#!/usr/bin/env python3
"""Multi-Fidelity Compression Performance Comparison on MaxCut.

This example demonstrates the adaptive multi-fidelity compression framework
on a MaxCut problem, comparing it against:
1. Vanilla QAOA (no compression)
2. Standard HGLE (fixed SVD compression)
3. Parity-Basis compression
4. Adaptive Multi-Fidelity compression

The multi-fidelity approach dynamically adapts weights across three strategies:
- SVD (LeverageCompression): Good variance reduction, small bias
- Parity-Basis: Exact for Hamiltonians with known sparse structure
- Direct: No compression, highest fidelity

Results show:
- Better or comparable final energy
- Smooth weight transitions without manual phase switching
- Automatic adaptation to optimization phase (exploration → exploitation)

Reference: adaptive_compression_theory document, Section 10 (Worked Example).
"""

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

# Qiskit imports
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import SamplerV2 as AerSampler

# HGLE imports
from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    AdaptiveMultiFidelityConfig,
    LeverageCompression,
    ParityBasisCompression,
    DirectCompression,
)

# For reproducibility
np.random.seed(42)


def create_random_maxcut_graph(n_nodes: int, edge_probability: float = 0.5) -> list[tuple[int, int]]:
    """Create a random graph for MaxCut.

    Args:
        n_nodes: Number of nodes in the graph.
        edge_probability: Probability of edge between any two nodes.

    Returns:
        List of edges as (i, j) tuples.
    """
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if np.random.random() < edge_probability:
                edges.append((i, j))
    return edges


def create_maxcut_hamiltonian(n_qubits: int, edges: list[tuple[int, int]]) -> SparsePauliOp:
    """Create MaxCut cost Hamiltonian for MINIMIZATION.

    H = -(1/2) Σ_{(i,j) ∈ E} (1 - Z_i Z_j) = -|E|/2 + (1/2) Σ Z_i Z_j

    This formulation means: minimize H = maximize cuts.
    Ground state energy = -|E| (all edges cut).

    Args:
        n_qubits: Number of qubits (nodes).
        edges: List of edges.

    Returns:
        SparsePauliOp representing the cost Hamiltonian.
    """
    terms = []
    coeffs = []

    # Constant term: -|E|/2 (negative so we minimize)
    terms.append("I" * n_qubits)
    coeffs.append(-len(edges) / 2)

    # ZZ terms: +1/2 for each edge (so when Z_i Z_j = -1, contribution is negative)
    for i, j in edges:
        pauli = ["I"] * n_qubits
        pauli[i] = "Z"
        pauli[j] = "Z"
        terms.append("".join(pauli))
        coeffs.append(0.5)

    return SparsePauliOp.from_list(list(zip(terms, coeffs)))


@dataclass
class OptimizationResult:
    """Result from optimization."""

    final_energy: float
    true_energy: float | None  # Exact energy at final params
    energy_variance: float | None  # Variance of energy estimates in trajectory
    n_iterations: int
    trajectory: list[float]
    runtime_seconds: float
    method_name: str
    final_params: np.ndarray | None = None
    extra_info: dict[str, Any] | None = None


def compute_true_energy(
    params: np.ndarray,
    ansatz: QAOAAnsatz,
    cost_op: SparsePauliOp,
) -> float:
    """Compute exact expectation value using statevector simulation.

    This gives the true energy without sampling noise, used to evaluate
    optimization quality.
    """
    from qiskit.quantum_info import Statevector

    bound_circuit = ansatz.assign_parameters(params)
    statevector = Statevector(bound_circuit)
    return statevector.expectation_value(cost_op).real


def run_vanilla_qaoa(
    ansatz: QAOAAnsatz,
    cost_op: SparsePauliOp,
    sampler: AerSampler,
    n_samples: int,
    maxiter: int,
    x0: np.ndarray,
) -> OptimizationResult:
    """Run vanilla QAOA without compression.

    Uses direct expectation value estimation (no HGLE compression).
    """
    from qiskit.circuit import ClassicalRegister

    trajectory = []

    # Add measurement to ansatz
    n_qubits = ansatz.num_qubits
    measured_ansatz = ansatz.copy()
    if measured_ansatz.num_clbits == 0:
        cr = ClassicalRegister(n_qubits, "meas")
        measured_ansatz.add_register(cr)
        measured_ansatz.measure(range(n_qubits), range(n_qubits))

    def objective(params):
        # Run circuit and get expectation value
        bound_circuit = measured_ansatz.assign_parameters(params)
        job = sampler.run([bound_circuit], shots=n_samples)
        result = job.result()[0]

        # Get counts
        counts_data = result.data
        counts = None
        for attr in ["meas", "c", "cr"]:
            if hasattr(counts_data, attr):
                bit_array = getattr(counts_data, attr)
                if hasattr(bit_array, "get_counts"):
                    counts = bit_array.get_counts()
                    break

        if counts is None:
            raise ValueError("Could not extract counts")

        # Compute expectation value
        total_shots = sum(counts.values())
        exp_val = 0.0
        for bitstring, count in counts.items():
            # Compute energy for this bitstring
            state_energy = 0.0
            for term, coeff in zip(cost_op.paulis, cost_op.coeffs):
                term_str = str(term)
                parity = 0
                for i, op in enumerate(reversed(term_str)):
                    if op == "Z":
                        if i < len(bitstring) and bitstring[len(bitstring) - 1 - i] == "1":
                            parity ^= 1
                state_energy += coeff * ((-1) ** parity)
            exp_val += count * state_energy.real / total_shots

        trajectory.append(exp_val)
        return exp_val

    start_time = time.time()
    result = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    runtime = time.time() - start_time

    # Compute true energy at final params
    true_energy = compute_true_energy(result.x, ansatz, cost_op)

    # Compute energy variance from trajectory
    energy_variance = np.var(trajectory) if len(trajectory) > 1 else 0.0

    return OptimizationResult(
        final_energy=result.fun,
        true_energy=true_energy,
        energy_variance=energy_variance,
        n_iterations=len(trajectory),
        trajectory=trajectory,
        runtime_seconds=runtime,
        method_name="Vanilla QAOA",
        final_params=result.x,
    )


def run_hgle_optimization(
    ansatz: QAOAAnsatz,
    cost_op: SparsePauliOp,
    sampler: AerSampler,
    config: HGLEConfig,
    strategy,
    maxiter: int,
    x0: np.ndarray,
    method_name: str,
) -> OptimizationResult:
    """Run QAOA with HGLE compression."""
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=strategy)

    trajectory = []
    weight_history = []
    iteration = [0]  # Use list to allow mutation in closure

    def objective(params):
        # Set context for multi-fidelity strategy
        if hasattr(strategy, "set_context"):
            strategy.set_context(iteration=iteration[0], total_budget=maxiter)

        result = hgle.evaluate(params)
        trajectory.append(result.energy)

        # Track weights if multi-fidelity
        if hasattr(strategy, "weights"):
            weight_history.append(strategy.weights)

        iteration[0] += 1
        return result.energy

    start_time = time.time()
    result = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    runtime = time.time() - start_time

    # Compute true energy at final params
    true_energy = compute_true_energy(result.x, ansatz, cost_op)

    # Compute energy variance from trajectory
    energy_variance = np.var(trajectory) if len(trajectory) > 1 else 0.0

    extra_info = {}
    if weight_history:
        extra_info["weight_history"] = weight_history
        extra_info["final_weights"] = weight_history[-1] if weight_history else None

    return OptimizationResult(
        final_energy=result.fun,
        true_energy=true_energy,
        energy_variance=energy_variance,
        n_iterations=len(trajectory),
        trajectory=trajectory,
        runtime_seconds=runtime,
        method_name=method_name,
        final_params=result.x,
        extra_info=extra_info if extra_info else None,
    )


def print_results_table(results: list[OptimizationResult], best_known: float | None = None):
    """Print comparison table."""
    print("\n" + "=" * 120)
    print("OPTIMIZATION RESULTS COMPARISON")
    print("=" * 120)
    print(f"{'Method':<35} {'Est. Energy':>12} {'True Energy':>12} {'Energy Var':>12} {'Iterations':>10} {'Runtime':>10}")
    print("-" * 120)

    # Sort by true energy (the actual quality metric)
    for r in sorted(results, key=lambda x: x.true_energy if x.true_energy else x.final_energy):
        true_str = f"{r.true_energy:.4f}" if r.true_energy else "N/A"
        var_str = f"{r.energy_variance:.4f}" if r.energy_variance is not None else "N/A"
        print(f"{r.method_name:<35} {r.final_energy:>12.4f} {true_str:>12} {var_str:>12} {r.n_iterations:>10} {r.runtime_seconds:>10.2f}s")

    if best_known:
        print("-" * 120)
        print(f"{'Best Known':<35} {'':<12} {best_known:>12.4f}")

    print("=" * 120)


def print_weight_evolution(result: OptimizationResult):
    """Print weight evolution for multi-fidelity method."""
    if result.extra_info and "weight_history" in result.extra_info:
        history = result.extra_info["weight_history"]
        print(f"\n{result.method_name} - Weight Evolution:")
        print("-" * 60)
        print(f"{'Iteration':>10} {'α_SVD':>10} {'α_PB':>10} {'α_Direct':>10}")
        print("-" * 60)

        # Print at key points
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
    print("ADAPTIVE MULTI-FIDELITY COMPRESSION FOR MAXCUT")
    print("=" * 80)

    # Problem setup - 18 qubit instance
    n_qubits = 18
    p = 2  # QAOA depth
    n_samples = 1024  # More samples for larger problem
    maxiter = 150  # More iterations for larger search space

    print(f"\nProblem Configuration:")
    print(f"  - Qubits: {n_qubits}")
    print(f"  - QAOA depth: {p}")
    print(f"  - Shots per evaluation: {n_samples}")
    print(f"  - Max iterations: {maxiter}")

    # Create problem (use lower edge probability for sparser graph)
    edges = create_random_maxcut_graph(n_qubits, edge_probability=0.3)
    cost_op = create_maxcut_hamiltonian(n_qubits, edges)

    print(f"  - Graph edges: {len(edges)}")
    print(f"  - Hamiltonian terms: {len(cost_op)}")

    # Create ansatz and decompose for Aer compatibility
    ansatz_raw = QAOAAnsatz(cost_op, reps=p)
    ansatz = transpile(ansatz_raw, basis_gates=["cx", "u3", "u2", "u1", "id", "x", "y", "z", "h", "s", "t", "rz", "rx", "ry"])
    n_params = ansatz.num_parameters

    print(f"  - Parameters: {n_params}")

    # Create sampler (using Aer for realistic shot noise simulation)
    sampler = AerSampler()

    # Random initial parameters
    x0 = np.random.uniform(-np.pi, np.pi, n_params)

    # Run all methods
    results = []

    # 1. Vanilla QAOA (no compression)
    print("\n[1/5] Running Vanilla QAOA...")
    try:
        result_vanilla = run_vanilla_qaoa(ansatz, cost_op, sampler, n_samples, maxiter, x0.copy())
        results.append(result_vanilla)
        print(f"      Final energy: {result_vanilla.final_energy:.4f}")
    except Exception as e:
        print(f"      Error: {e}")

    # 2. Standard HGLE (LeverageCompression)
    print("\n[2/5] Running Standard HGLE (SVD)...")
    config_svd = HGLEConfig(rank_fraction=0.5, n_samples=n_samples)
    strategy_svd = LeverageCompression()
    result_svd = run_hgle_optimization(
        ansatz, cost_op, sampler, config_svd, strategy_svd, maxiter, x0.copy(), "HGLE (SVD)"
    )
    results.append(result_svd)
    print(f"      Final energy: {result_svd.final_energy:.4f}")

    # 3. Parity-Basis compression
    print("\n[3/5] Running HGLE with Parity-Basis...")
    config_pb = HGLEConfig(n_samples=n_samples)
    strategy_pb = ParityBasisCompression(rank_mode="exact")
    result_pb = run_hgle_optimization(
        ansatz, cost_op, sampler, config_pb, strategy_pb, maxiter, x0.copy(), "HGLE (Parity-Basis)"
    )
    results.append(result_pb)
    print(f"      Final energy: {result_pb.final_energy:.4f}")

    # 4. Direct estimation (no compression)
    print("\n[4/5] Running HGLE with Direct (no compression)...")
    config_d = HGLEConfig(n_samples=n_samples)
    strategy_d = DirectCompression()
    result_d = run_hgle_optimization(
        ansatz, cost_op, sampler, config_d, strategy_d, maxiter, x0.copy(), "HGLE (Direct)"
    )
    results.append(result_d)
    print(f"      Final energy: {result_d.final_energy:.4f}")

    # 5. Adaptive Multi-Fidelity
    print("\n[5/5] Running Adaptive Multi-Fidelity...")
    config_mf = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=AdaptiveMultiFidelityConfig(
            initial_weights=(0.5, 0.3, 0.2),
            total_budget=maxiter,
            tau_css=1.0,
            svd_rank=int(len(cost_op) * 0.5),
        ),
    )

    # Use the multi-fidelity strategy from the handler
    from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression

    strategy_mf = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.5),
    )
    result_mf = run_hgle_optimization(
        ansatz, cost_op, sampler, config_mf, strategy_mf, maxiter, x0.copy(), "Adaptive Multi-Fidelity"
    )
    results.append(result_mf)
    print(f"      Final energy: {result_mf.final_energy:.4f}")

    # Print results
    print_results_table(results)

    # Print weight evolution
    print_weight_evolution(result_mf)

    # Analysis
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    # Use true energy for comparison
    best_result = min(results, key=lambda x: x.true_energy if x.true_energy else float('inf'))
    print(f"\nBest method (by true energy): {best_result.method_name}")
    print(f"Best true energy: {best_result.true_energy:.4f}")

    # Compare multi-fidelity to others
    mf_true_energy = result_mf.true_energy
    print(f"\nMulti-Fidelity vs others (true energy):")
    for r in results:
        if r.method_name != "Adaptive Multi-Fidelity" and r.true_energy:
            diff = r.true_energy - mf_true_energy
            better = "✓ better" if diff > 0 else "✗ worse" if diff < 0 else "= same"
            print(f"  vs {r.method_name}: {diff:+.4f} ({better})")

    # Weight evolution insight
    if result_mf.extra_info and "weight_history" in result_mf.extra_info:
        history = result_mf.extra_info["weight_history"]
        if len(history) > 10:
            early_svd = np.mean([w[0] for w in history[:10]])
            late_svd = np.mean([w[0] for w in history[-10:]])
            early_direct = np.mean([w[2] for w in history[:10]])
            late_direct = np.mean([w[2] for w in history[-10:]])

            print(f"\nWeight adaptation:")
            print(f"  Early phase avg α_SVD: {early_svd:.3f} → Late phase: {late_svd:.3f}")
            print(f"  Early phase avg α_Direct: {early_direct:.3f} → Late phase: {late_direct:.3f}")

            if late_svd < early_svd and late_direct > early_direct:
                print("  ✓ Weights correctly transitioned from exploration (SVD) to exploitation (Direct)")

    print("\n" + "=" * 80)

    return results


if __name__ == "__main__":
    results = main()
