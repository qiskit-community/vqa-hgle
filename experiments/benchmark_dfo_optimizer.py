"""Benchmark comparing DFO and HGLE trust-region optimizers.

This benchmark compares the DFOTrustRegion optimizer (based on the
Conn-Scheinberg-Vicente algorithm) with the built-in HGLETrustRegion
and scipy's COBYLA optimizer.

Run:
    python experiments/benchmark_dfo_optimizer.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize as scipy_minimize

from qiskit_addon_hgle import (
    DFOConfig,
    DFOTrustRegion,
    HGLEConfig,
    HGLESampler,
    HGLETrustRegion,
    TrustRegionConfig,
)


@dataclass
class BenchmarkResult:
    """Result from optimizer benchmark."""

    optimizer_name: str
    n_qubits: int
    n_params: int
    initial_energy: float
    final_energy: float
    n_iterations: int
    n_fevals: int
    wall_time: float
    converged: bool
    trajectory: list[float] = field(default_factory=list)


def create_maxcut_problem(n_qubits: int, seed: int = 42) -> SparsePauliOp:
    """Create a random MaxCut problem on a ring graph."""
    np.random.seed(seed)
    terms = []
    for i in range(n_qubits):
        j = (i + 1) % n_qubits
        z_term = ["I"] * n_qubits
        z_term[i] = "Z"
        z_term[j] = "Z"
        weight = np.random.uniform(0.5, 1.5)
        terms.append(("".join(z_term), weight))
    return SparsePauliOp.from_list(terms)


def benchmark_optimizer(
    optimizer_name: str,
    objective: Callable[[np.ndarray], float],
    x0: np.ndarray,
    n_qubits: int,
    max_fevals: int = 100,
) -> BenchmarkResult:
    """Run benchmark for a single optimizer."""
    n_params = len(x0)
    initial_energy = objective(x0)
    trajectory = [initial_energy]
    n_fevals = 1

    def tracked_objective(x):
        nonlocal n_fevals
        n_fevals += 1
        val = objective(x)
        trajectory.append(val)
        return val

    start_time = time.perf_counter()

    if optimizer_name == "DFOTrustRegion":
        config = DFOConfig(
            initial_radius=0.5,
            max_iterations=max_fevals,
            gradient_tol=1e-4,
        )
        opt = DFOTrustRegion(tracked_objective, n_params=n_params, config=config)
        result = opt.minimize(x0)
        final_energy = result.optimal_value
        n_iterations = result.n_iterations
        converged = result.converged

    elif optimizer_name == "HGLETrustRegion":
        config = TrustRegionConfig(
            initial_radius=0.5,
            max_iterations=max_fevals,
            gradient_tol=1e-4,
        )
        opt = HGLETrustRegion(tracked_objective, n_params=n_params, config=config)
        result = opt.minimize(x0)
        final_energy = result.optimal_value
        n_iterations = result.n_iterations
        converged = result.converged

    elif optimizer_name == "COBYLA":
        result = scipy_minimize(
            tracked_objective,
            x0,
            method="COBYLA",
            options={"maxiter": max_fevals, "rhobeg": 0.5},
        )
        final_energy = result.fun
        n_iterations = result.nfev
        converged = result.success

    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    wall_time = time.perf_counter() - start_time

    return BenchmarkResult(
        optimizer_name=optimizer_name,
        n_qubits=n_qubits,
        n_params=n_params,
        initial_energy=initial_energy,
        final_energy=final_energy,
        n_iterations=n_iterations,
        n_fevals=n_fevals,
        wall_time=wall_time,
        converged=converged,
        trajectory=trajectory,
    )


def run_benchmark(n_qubits: int = 4, reps: int = 1, max_fevals: int = 50, seed: int = 42):
    """Run comparative benchmark."""
    print(f"\n{'='*60}")
    print(f"Benchmark: {n_qubits} qubits, {reps} QAOA layer(s), max {max_fevals} fevals")
    print(f"{'='*60}")

    # Create problem
    cost_op = create_maxcut_problem(n_qubits, seed=seed)
    ansatz = QAOAAnsatz(cost_op, reps=reps)
    sampler = StatevectorSampler()

    # Create HGLE sampler for objective function
    config = HGLEConfig(n_samples=500)
    hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=config)

    def objective(params):
        result = hgle_sampler.evaluate(params)
        return result.energy

    # Random starting point
    np.random.seed(seed)
    n_params = ansatz.num_parameters
    x0 = np.random.uniform(0, np.pi, n_params)

    print(f"\nProblem: {n_params} parameters")
    print(f"Initial energy: {objective(x0):.4f}")

    # Run each optimizer
    optimizers = ["DFOTrustRegion", "HGLETrustRegion", "COBYLA"]
    results = []

    for opt_name in optimizers:
        print(f"\nRunning {opt_name}...", end=" ", flush=True)
        hgle_sampler.reset()
        result = benchmark_optimizer(
            opt_name, objective, x0.copy(), n_qubits, max_fevals
        )
        results.append(result)
        print(f"done ({result.wall_time:.2f}s)")

    # Print results table
    print(f"\n{'='*60}")
    print("Results Summary")
    print(f"{'='*60}")
    print(
        f"{'Optimizer':<18} {'Final E':>10} {'#Fevals':>8} {'Time':>8} {'Conv':>6}"
    )
    print("-" * 60)

    for r in results:
        print(
            f"{r.optimizer_name:<18} {r.final_energy:>10.4f} {r.n_fevals:>8} "
            f"{r.wall_time:>7.2f}s {'✓' if r.converged else '✗':>6}"
        )

    # Find best optimizer
    best = min(results, key=lambda r: r.final_energy)
    print(f"\nBest optimizer: {best.optimizer_name} (E = {best.final_energy:.4f})")

    return results


def run_scaling_benchmark(max_qubits: int = 8, seed: int = 42):
    """Run scaling benchmark across problem sizes."""
    print("\n" + "=" * 60)
    print("Scaling Benchmark")
    print("=" * 60)

    all_results = []
    for n_qubits in range(3, max_qubits + 1):
        results = run_benchmark(n_qubits=n_qubits, reps=1, max_fevals=30, seed=seed)
        all_results.extend(results)

    # Summary by optimizer
    print("\n" + "=" * 60)
    print("Scaling Summary (Average across problem sizes)")
    print("=" * 60)

    optimizers = ["DFOTrustRegion", "HGLETrustRegion", "COBYLA"]
    for opt_name in optimizers:
        opt_results = [r for r in all_results if r.optimizer_name == opt_name]
        avg_improvement = np.mean(
            [
                (r.initial_energy - r.final_energy) / abs(r.initial_energy)
                for r in opt_results
            ]
        )
        avg_fevals = np.mean([r.n_fevals for r in opt_results])
        avg_time = np.mean([r.wall_time for r in opt_results])
        print(
            f"{opt_name:<18} Avg improvement: {avg_improvement*100:>6.1f}%, "
            f"Avg fevals: {avg_fevals:>5.1f}, Avg time: {avg_time:>5.2f}s"
        )


def main():
    """Run all benchmarks."""
    print("=" * 60)
    print("DFO Trust-Region Optimizer Benchmark")
    print("=" * 60)
    print(
        "\nComparing DFOTrustRegion (Conn-Scheinberg-Vicente algorithm) with\n"
        "HGLETrustRegion (simple probe-based) and scipy COBYLA."
    )

    # Single problem benchmark
    run_benchmark(n_qubits=4, reps=1, max_fevals=50)

    # Deeper circuit
    run_benchmark(n_qubits=4, reps=2, max_fevals=80)

    # Scaling benchmark
    run_scaling_benchmark(max_qubits=6)

    print("\n" + "=" * 60)
    print("Benchmark Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
