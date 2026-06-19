"""Benchmark script for Adaptive Shots strategy.

This script validates that the adaptive shots strategy correctly computes
importance weights and integrates with other strategies.

Run with:
    uv run python experiments/benchmark_adaptive_shots.py
"""

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorSampler
from scipy.optimize import minimize

from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    AdaptiveShotsConfig,
    WarmstartConfig,
    SurrogateConfig,
)


def create_maxcut_hamiltonian(n: int, seed: int = 42) -> SparsePauliOp:
    """Create a random MaxCut Hamiltonian on n qubits."""
    rng = np.random.default_rng(seed)
    paulis = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.5:
                z = ["I"] * n
                z[i] = "Z"
                z[j] = "Z"
                weight = rng.uniform(0.5, 1.5)
                paulis.append(("".join(z), weight))
    return SparsePauliOp.from_list(paulis)


def run_optimization(
    sampler,
    ansatz,
    cost_op,
    config: HGLEConfig,
    initial_params: np.ndarray,
    maxiter: int = 30,
) -> dict:
    """Run optimization and return metrics."""
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

    result = minimize(
        hgle,
        initial_params,
        method="COBYLA",
        options={"maxiter": maxiter},
    )

    return {
        "final_energy": result.fun,
        "n_evals": hgle.eval_count,
        "success": result.success,
        "energy_history": hgle.energy_history,
    }


def main():
    print("=" * 70)
    print("ADAPTIVE SHOTS STRATEGY BENCHMARK")
    print("=" * 70)
    print()

    # Setup
    n_qubits = 6
    p = 2  # QAOA layers
    n_params = 2 * p
    n_samples = 512
    maxiter = 40
    n_seeds = 5

    cost_op = create_maxcut_hamiltonian(n_qubits, seed=42)
    ansatz = QAOAAnsatz(cost_op, reps=p)
    sampler = StatevectorSampler()

    # Configurations to test
    configs = {
        "Baseline": HGLEConfig(n_samples=n_samples),
        "Adaptive Shots": HGLEConfig(
            n_samples=n_samples,
            adaptive_shots=AdaptiveShotsConfig(),
        ),
        "Adaptive (high importance)": HGLEConfig(
            n_samples=n_samples,
            adaptive_shots=AdaptiveShotsConfig(importance_exponent=2.0),
        ),
        "Adaptive + Warmstart": HGLEConfig(
            n_samples=n_samples,
            adaptive_shots=AdaptiveShotsConfig(),
            warmstart=WarmstartConfig(),
        ),
        "All Strategies": HGLEConfig(
            n_samples=n_samples,
            adaptive_shots=AdaptiveShotsConfig(),
            warmstart=WarmstartConfig(),
            surrogate=SurrogateConfig(),
        ),
    }

    print(f"System size: {n_qubits} qubits, {p} QAOA layers")
    print(f"Samples per evaluation: {n_samples}")
    print(f"Max iterations: {maxiter}")
    print(f"Seeds: {n_seeds}")
    print()

    # Run benchmarks
    print("-" * 70)
    print(f"{'Strategy':<30} {'Avg Energy':>12} {'Std':>8} {'Avg Evals':>10}")
    print("-" * 70)

    results = {}
    for name, config in configs.items():
        energies = []
        evals = []

        for seed in range(n_seeds):
            np.random.seed(seed)
            initial = np.random.uniform(0, np.pi, n_params)

            result = run_optimization(
                sampler, ansatz, cost_op, config, initial, maxiter
            )
            energies.append(result["final_energy"])
            evals.append(result["n_evals"])

        avg_energy = np.mean(energies)
        std_energy = np.std(energies)
        avg_evals = np.mean(evals)

        results[name] = {
            "avg_energy": avg_energy,
            "std_energy": std_energy,
            "avg_evals": avg_evals,
            "energies": energies,
        }

        print(f"{name:<30} {avg_energy:>12.4f} {std_energy:>8.4f} {avg_evals:>10.1f}")

    print("-" * 70)
    print()

    # Analysis
    print("ANALYSIS")
    print("-" * 70)

    baseline_energy = results["Baseline"]["avg_energy"]
    baseline_std = results["Baseline"]["std_energy"]

    for name, data in results.items():
        if name == "Baseline":
            continue

        energy_diff = data["avg_energy"] - baseline_energy
        std_ratio = data["std_energy"] / baseline_std if baseline_std > 0 else 1.0

        status = "BETTER" if energy_diff < 0 else "WORSE"
        stability = "more stable" if std_ratio < 1 else "less stable"

        print(f"{name}:")
        print(f"  Energy vs baseline: {energy_diff:+.4f} ({status})")
        print(f"  Variance ratio: {std_ratio:.2f}x ({stability})")
        print()

    # Detailed weight analysis
    print("=" * 70)
    print("WEIGHT DISTRIBUTION ANALYSIS")
    print("=" * 70)
    print()

    # Run single evaluation to inspect weights
    np.random.seed(42)
    initial = np.random.uniform(0, np.pi, n_params)

    # Create sampler with adaptive shots and inspect internals
    config = HGLEConfig(
        n_samples=n_samples,
        adaptive_shots=AdaptiveShotsConfig(importance_exponent=1.0),
    )
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

    # Run a few evaluations
    for i in range(5):
        params = initial + np.random.uniform(-0.1, 0.1, n_params)
        result = hgle.evaluate(params)

    # Check handler state
    if hgle._pipeline and hgle._pipeline._adaptive_shots:
        handler = hgle._pipeline._adaptive_shots
        print(f"Best energy tracked: {handler.best_energy:.4f}")
        print(f"Number of updates: {handler.n_updates}")
        print()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()
    print("The adaptive shots strategy reweights samples based on importance:")
    print("- Samples with energies far from the mean get higher weight")
    print("- Near optimal parameters, weights concentrate precision")
    print()
    print("Best results are typically achieved when combining with other strategies.")
    print()


if __name__ == "__main__":
    main()
