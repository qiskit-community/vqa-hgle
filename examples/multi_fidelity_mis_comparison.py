#!/usr/bin/env python3
"""Multi-Fidelity Compression Performance Comparison on Maximum Independent Set (MIS).

This example demonstrates the adaptive multi-fidelity compression framework
on the Maximum Independent Set problem, comparing it against:
1. Vanilla QAOA (no compression)
2. Standard HGLE (fixed SVD compression)
3. Parity-Basis compression
4. Adaptive Multi-Fidelity compression

Maximum Independent Set (MIS):
Given a graph G = (V, E), find the largest subset S ⊆ V such that no two
vertices in S are adjacent. This is encoded as a QUBO/Ising Hamiltonian:

    H = -A Σᵢ xᵢ + B Σ_{(i,j)∈E} xᵢxⱼ

where A < B ensures the penalty for adjacent vertices outweighs the reward.
In Ising form (zᵢ = 2xᵢ - 1):

    H = Σᵢ hᵢZᵢ + Σ_{(i,j)∈E} JᵢⱼZᵢZⱼ + const

The multi-fidelity approach dynamically adapts weights across three strategies:
- SVD (LeverageCompression): Good variance reduction, small bias
- Parity-Basis: Exact for Hamiltonians with known sparse structure
- Direct: No compression, highest fidelity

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
    LeverageCompression,
    ParityBasisCompression,
    DirectCompression,
)

# For reproducibility
np.random.seed(42)


def create_random_graph(n_nodes: int, edge_probability: float = 0.3) -> list[tuple[int, int]]:
    """Create a random graph for MIS.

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


def create_mis_hamiltonian(
    n_qubits: int,
    edges: list[tuple[int, int]],
    penalty_weight: float = 2.0,
) -> SparsePauliOp:
    """Create MIS cost Hamiltonian for MINIMIZATION.

    The MIS problem is to maximize |S| subject to no edges within S.
    We convert to minimization:

        H = -Σᵢ (1-Zᵢ)/2 + penalty * Σ_{(i,j)∈E} (1-Zᵢ)(1-Zⱼ)/4

    Expanding:
        H = -n/2 + (1/2)Σᵢ Zᵢ + (penalty/4) Σ_{(i,j)} (1 - Zᵢ - Zⱼ + ZᵢZⱼ)

    Ground state corresponds to maximum independent set.

    Args:
        n_qubits: Number of qubits (nodes).
        edges: List of edges.
        penalty_weight: Penalty for violating independence (should be > 1).

    Returns:
        SparsePauliOp representing the cost Hamiltonian.
    """
    terms = []
    coeffs = []

    # Constant term: -n/2 + penalty * |E| / 4
    const = -n_qubits / 2 + penalty_weight * len(edges) / 4
    terms.append("I" * n_qubits)
    coeffs.append(const)

    # Linear terms: (1/2 - penalty * degree_i / 4) * Zᵢ
    # First compute degree of each node
    degree = [0] * n_qubits
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1

    for i in range(n_qubits):
        coeff = 0.5 - penalty_weight * degree[i] / 4
        if abs(coeff) > 1e-10:
            pauli = ["I"] * n_qubits
            pauli[i] = "Z"
            terms.append("".join(pauli))
            coeffs.append(coeff)

    # Quadratic terms: (penalty/4) * ZᵢZⱼ for each edge
    for i, j in edges:
        pauli = ["I"] * n_qubits
        pauli[i] = "Z"
        pauli[j] = "Z"
        terms.append("".join(pauli))
        coeffs.append(penalty_weight / 4)

    return SparsePauliOp.from_list(list(zip(terms, coeffs)))


def bitstring_to_set(bitstring: str) -> set[int]:
    """Convert bitstring to set of selected vertices.

    In our encoding, bit=1 means vertex is in the independent set.
    """
    return {i for i, b in enumerate(reversed(bitstring)) if b == "1"}


def is_independent_set(vertex_set: set[int], edges: list[tuple[int, int]]) -> bool:
    """Check if a set of vertices forms an independent set."""
    for i, j in edges:
        if i in vertex_set and j in vertex_set:
            return False
    return True


def find_best_mis(n_qubits: int, edges: list[tuple[int, int]]) -> tuple[int, set[int]]:
    """Find the maximum independent set by brute force (small graphs only).

    Args:
        n_qubits: Number of vertices.
        edges: List of edges.

    Returns:
        Tuple of (MIS size, one MIS solution).
    """
    best_size = 0
    best_set = set()

    for i in range(2**n_qubits):
        bitstring = format(i, f"0{n_qubits}b")
        vertex_set = bitstring_to_set(bitstring)
        if is_independent_set(vertex_set, edges):
            if len(vertex_set) > best_size:
                best_size = len(vertex_set)
                best_set = vertex_set

    return best_size, best_set


@dataclass
class FeasibilityStats:
    """Statistics about feasible solutions in the final distribution."""

    n_feasible: int  # Number of feasible (independent set) samples
    n_total: int  # Total number of samples
    feasibility_ratio: float  # n_feasible / n_total
    mean_feasible_size: float  # Mean size of feasible independent sets
    max_feasible_size: int  # Maximum size found among feasible solutions
    mean_approximation_ratio: float  # Mean |S| / |MIS*| for feasible solutions
    best_approximation_ratio: float  # Best |S| / |MIS*| found


@dataclass
class OptimizationResult:
    """Result from optimization."""

    final_energy: float
    true_energy: float | None
    energy_variance: float | None
    n_iterations: int
    trajectory: list[float]
    runtime_seconds: float
    method_name: str
    final_params: np.ndarray | None = None
    extra_info: dict[str, Any] | None = None
    feasibility_stats: FeasibilityStats | None = None


def compute_true_energy(
    params: np.ndarray,
    ansatz,
    cost_op: SparsePauliOp,
) -> float:
    """Compute exact expectation value using statevector simulation."""
    from qiskit.quantum_info import Statevector

    bound_circuit = ansatz.assign_parameters(params)
    statevector = Statevector(bound_circuit)
    return statevector.expectation_value(cost_op).real


def compute_feasibility_stats(
    params: np.ndarray,
    ansatz,
    sampler: AerSampler,
    edges: list[tuple[int, int]],
    optimal_mis_size: int,
    n_samples: int = 4096,
) -> FeasibilityStats:
    """Compute feasibility statistics from sampling the final state.

    Args:
        params: Optimized parameters.
        ansatz: The quantum circuit ansatz.
        sampler: Qiskit sampler.
        edges: Graph edges for checking independence.
        optimal_mis_size: Size of the optimal MIS for computing approximation ratio.
        n_samples: Number of samples to take.

    Returns:
        FeasibilityStats with feasibility and approximation ratio information.
    """
    from qiskit.circuit import ClassicalRegister

    n_qubits = ansatz.num_qubits

    # Add measurement
    measured_ansatz = ansatz.copy()
    if measured_ansatz.num_clbits == 0:
        cr = ClassicalRegister(n_qubits, "meas")
        measured_ansatz.add_register(cr)
        measured_ansatz.measure(range(n_qubits), range(n_qubits))

    # Run circuit
    bound_circuit = measured_ansatz.assign_parameters(params)
    job = sampler.run([bound_circuit], shots=n_samples)
    result = job.result()[0]

    # Extract counts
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

    # Analyze each bitstring
    n_feasible = 0
    n_total = 0
    feasible_sizes = []

    for bitstring, count in counts.items():
        vertex_set = bitstring_to_set(bitstring)
        n_total += count

        if is_independent_set(vertex_set, edges):
            n_feasible += count
            feasible_sizes.extend([len(vertex_set)] * count)

    # Compute statistics
    feasibility_ratio = n_feasible / n_total if n_total > 0 else 0.0

    if feasible_sizes:
        mean_feasible_size = np.mean(feasible_sizes)
        max_feasible_size = max(feasible_sizes)
        mean_approximation_ratio = mean_feasible_size / optimal_mis_size
        best_approximation_ratio = max_feasible_size / optimal_mis_size
    else:
        mean_feasible_size = 0.0
        max_feasible_size = 0
        mean_approximation_ratio = 0.0
        best_approximation_ratio = 0.0

    return FeasibilityStats(
        n_feasible=n_feasible,
        n_total=n_total,
        feasibility_ratio=feasibility_ratio,
        mean_feasible_size=mean_feasible_size,
        max_feasible_size=max_feasible_size,
        mean_approximation_ratio=mean_approximation_ratio,
        best_approximation_ratio=best_approximation_ratio,
    )


def run_vanilla_qaoa(
    ansatz,
    cost_op: SparsePauliOp,
    sampler: AerSampler,
    n_samples: int,
    maxiter: int,
    x0: np.ndarray,
) -> OptimizationResult:
    """Run vanilla QAOA without compression."""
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
        bound_circuit = measured_ansatz.assign_parameters(params)
        job = sampler.run([bound_circuit], shots=n_samples)
        result = job.result()[0]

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

        total_shots = sum(counts.values())
        exp_val = 0.0
        for bitstring, count in counts.items():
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

    true_energy = compute_true_energy(result.x, ansatz, cost_op)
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
    ansatz,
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
    iteration = [0]

    def objective(params):
        if hasattr(strategy, "set_context"):
            strategy.set_context(iteration=iteration[0], total_budget=maxiter)

        result = hgle.evaluate(params)
        trajectory.append(result.energy)

        if hasattr(strategy, "weights"):
            weight_history.append(strategy.weights)

        iteration[0] += 1
        return result.energy

    start_time = time.time()
    result = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
    runtime = time.time() - start_time

    true_energy = compute_true_energy(result.x, ansatz, cost_op)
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
    print(
        f"{'Method':<35} {'Est. Energy':>12} {'True Energy':>12} {'Energy Var':>12} {'Iterations':>10} {'Runtime':>10}"
    )
    print("-" * 120)

    for r in sorted(results, key=lambda x: x.true_energy if x.true_energy else x.final_energy):
        true_str = f"{r.true_energy:.4f}" if r.true_energy else "N/A"
        var_str = f"{r.energy_variance:.4f}" if r.energy_variance is not None else "N/A"
        print(
            f"{r.method_name:<35} {r.final_energy:>12.4f} {true_str:>12} {var_str:>12} {r.n_iterations:>10} {r.runtime_seconds:>10.2f}s"
        )

    if best_known:
        print("-" * 120)
        print(f"{'Best Known (MIS)':<35} {'':<12} {best_known:>12.4f}")

    print("=" * 120)


def print_feasibility_table(results: list[OptimizationResult], optimal_mis_size: int):
    """Print feasibility and approximation ratio table."""
    print("\n" + "=" * 120)
    print(f"FEASIBILITY STATISTICS (Optimal MIS size = {optimal_mis_size})")
    print("=" * 120)
    print(
        f"{'Method':<35} {'Feasible':>10} {'Total':>8} {'Feas. %':>10} "
        f"{'Mean |S|':>10} {'Max |S|':>8} {'Mean AR':>10} {'Best AR':>10}"
    )
    print("-" * 120)

    for r in sorted(results, key=lambda x: -(x.feasibility_stats.mean_approximation_ratio if x.feasibility_stats else 0)):
        if r.feasibility_stats:
            fs = r.feasibility_stats
            print(
                f"{r.method_name:<35} {fs.n_feasible:>10} {fs.n_total:>8} {fs.feasibility_ratio*100:>9.1f}% "
                f"{fs.mean_feasible_size:>10.2f} {fs.max_feasible_size:>8} "
                f"{fs.mean_approximation_ratio:>10.3f} {fs.best_approximation_ratio:>10.3f}"
            )
        else:
            print(f"{r.method_name:<35} {'N/A':>10}")

    print("=" * 120)
    print("AR = Approximation Ratio = |S| / |MIS*|, where |MIS*| is the optimal MIS size")


def print_weight_evolution(result: OptimizationResult):
    """Print weight evolution for multi-fidelity method."""
    if result.extra_info and "weight_history" in result.extra_info:
        history = result.extra_info["weight_history"]
        print(f"\n{result.method_name} - Weight Evolution:")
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
    print("ADAPTIVE MULTI-FIDELITY COMPRESSION FOR MAXIMUM INDEPENDENT SET")
    print("=" * 80)

    # Problem setup - 16 qubit instance
    n_qubits = 16
    p = 2  # QAOA depth
    n_samples = 1024
    maxiter = 150
    penalty_weight = 2.0  # Penalty for edge violations

    print(f"\nProblem Configuration:")
    print(f"  - Qubits (vertices): {n_qubits}")
    print(f"  - QAOA depth: {p}")
    print(f"  - Shots per evaluation: {n_samples}")
    print(f"  - Max iterations: {maxiter}")
    print(f"  - Penalty weight: {penalty_weight}")

    # Create problem
    edges = create_random_graph(n_qubits, edge_probability=0.25)
    cost_op = create_mis_hamiltonian(n_qubits, edges, penalty_weight=penalty_weight)

    print(f"  - Graph edges: {len(edges)}")
    print(f"  - Hamiltonian terms: {len(cost_op)}")

    # Find optimal MIS for reference (only for small graphs)
    if n_qubits <= 20:
        mis_size, mis_set = find_best_mis(n_qubits, edges)
        print(f"  - Optimal MIS size: {mis_size}")
        print(f"  - One optimal MIS: {sorted(mis_set)}")

    # Create ansatz and decompose for Aer compatibility
    ansatz_raw = QAOAAnsatz(cost_op, reps=p)
    ansatz = transpile(
        ansatz_raw, basis_gates=["cx", "u3", "u2", "u1", "id", "x", "y", "z", "h", "s", "t", "rz", "rx", "ry"]
    )
    n_params = ansatz.num_parameters

    print(f"  - Parameters: {n_params}")

    # Create sampler
    sampler = AerSampler()

    # Random initial parameters
    x0 = np.random.uniform(-np.pi, np.pi, n_params)

    # Run all methods
    results = []

    # 1. Vanilla QAOA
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

    # 4. Direct estimation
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
    from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression
    from qiskit_addon_hgle import AdaptiveMultiFidelityConfig

    config_mf = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=AdaptiveMultiFidelityConfig(
            initial_weights=(0.5, 0.3, 0.2),
            total_budget=maxiter,
            tau_css=1.0,
            svd_rank=int(len(cost_op) * 0.5),
        ),
    )

    strategy_mf = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.5),
    )
    result_mf = run_hgle_optimization(
        ansatz, cost_op, sampler, config_mf, strategy_mf, maxiter, x0.copy(), "Adaptive Multi-Fidelity"
    )
    results.append(result_mf)
    print(f"      Final energy: {result_mf.final_energy:.4f}")

    # Compute feasibility statistics for all methods
    print("\n[6/6] Computing feasibility statistics...")
    for r in results:
        if r.final_params is not None:
            r.feasibility_stats = compute_feasibility_stats(
                r.final_params, ansatz, sampler, edges, mis_size, n_samples=4096
            )

    # Print results
    print_results_table(results)

    # Print feasibility statistics table
    print_feasibility_table(results, mis_size)

    # Print weight evolution
    print_weight_evolution(result_mf)

    # Analysis
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    best_result = min(results, key=lambda x: x.true_energy if x.true_energy else float("inf"))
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
