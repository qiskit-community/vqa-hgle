"""Benchmark script for basic comparison of all implemented strategies.

This script compares:
1. Baseline HGLE (no strategies)
2. HGLE with layer collapse
3. HGLE with warmstart
4. HGLE with surrogate
5. HGLE with all strategies combined

Metrics:
- Circuit evaluations (calls to sampler)
- Wall-clock time
- Final energy quality
"""

import time
from dataclasses import dataclass

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    LayerCollapseConfig,
    SurrogateConfig,
    WarmstartConfig,
)


def create_maxcut_hamiltonian(n_qubits: int, edge_probability: float = 0.5, seed: int = 42) -> SparsePauliOp:
    """Create a random MaxCut Hamiltonian."""
    rng = np.random.default_rng(seed)
    paulis = []
    coeffs = []

    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if rng.random() < edge_probability:
                z_str = ["I"] * n_qubits
                z_str[i] = "Z"
                z_str[j] = "Z"
                paulis.append("".join(z_str))
                coeffs.append(0.5)

    if not paulis:
        # Ensure at least one edge
        z_str = ["I"] * n_qubits
        z_str[0] = "Z"
        z_str[1] = "Z"
        paulis.append("".join(z_str))
        coeffs.append(0.5)

    return SparsePauliOp.from_list(list(zip(paulis, coeffs)))


@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""
    name: str
    n_qubits: int
    p_layers: int
    eval_count: int
    quantum_evals: int
    wall_time: float
    final_energy: float
    initial_energy: float
    energy_improvement: float


def count_quantum_evals(hgle: HGLESampler) -> int:
    """Count actual quantum evaluations (non-empty counts)."""
    return sum(1 for e in hgle.history if e.counts)


def run_optimization(
    hgle: HGLESampler,
    initial_params: np.ndarray,
    maxiter: int = 50,
) -> tuple[float, float, int, int, float]:
    """Run optimization and return metrics."""
    hgle.reset()

    # Get initial energy
    initial_energy = hgle(initial_params)
    hgle.reset()  # Reset to not count initial eval

    start_time = time.time()
    result = minimize(
        hgle,
        initial_params,
        method="COBYLA",
        options={"maxiter": maxiter, "rhobeg": 0.5},
    )
    wall_time = time.time() - start_time

    quantum_evals = count_quantum_evals(hgle)

    return result.fun, initial_energy, hgle.eval_count, quantum_evals, wall_time


def benchmark_configuration(
    name: str,
    sampler,
    ansatz: QAOAAnsatz,
    cost_op: SparsePauliOp,
    config: HGLEConfig,
    initial_params: np.ndarray,
    n_qubits: int,
    p_layers: int,
    maxiter: int = 50,
) -> BenchmarkResult:
    """Benchmark a single configuration."""
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

    final_energy, initial_energy, eval_count, quantum_evals, wall_time = run_optimization(
        hgle, initial_params, maxiter
    )

    return BenchmarkResult(
        name=name,
        n_qubits=n_qubits,
        p_layers=p_layers,
        eval_count=eval_count,
        quantum_evals=quantum_evals,
        wall_time=wall_time,
        final_energy=final_energy,
        initial_energy=initial_energy,
        energy_improvement=initial_energy - final_energy,
    )


def run_benchmarks(
    n_qubits: int = 6,
    p_layers: int = 3,
    n_samples: int = 512,
    maxiter: int = 30,
    seed: int = 42,
):
    """Run all benchmark configurations."""
    print(f"\n{'='*80}")
    print(f"HGLE Strategy Benchmark - All Implemented Strategies")
    print(f"{'='*80}")
    print(f"Configuration: n_qubits={n_qubits}, p_layers={p_layers}, n_samples={n_samples}")
    print(f"Optimizer: COBYLA, maxiter={maxiter}")
    print(f"{'='*80}\n")

    # Create problem
    cost_op = create_maxcut_hamiltonian(n_qubits, edge_probability=0.5, seed=seed)
    ansatz = QAOAAnsatz(cost_op, reps=p_layers)
    sampler = StatevectorSampler()

    # Initial parameters (same for all)
    rng = np.random.default_rng(seed)
    initial_params = rng.uniform(0, np.pi, 2 * p_layers)

    results = []

    # 1. Baseline (no strategies)
    print("Running: Baseline (no strategies)...")
    config_baseline = HGLEConfig(n_samples=n_samples)
    results.append(benchmark_configuration(
        "Baseline",
        sampler, ansatz, cost_op, config_baseline,
        initial_params, n_qubits, p_layers, maxiter
    ))

    # 2. Layer Collapse only
    print("Running: Layer Collapse only...")
    config_lc = HGLEConfig(
        n_samples=n_samples,
        layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
    )
    results.append(benchmark_configuration(
        "Layer Collapse",
        sampler, ansatz, cost_op, config_lc,
        initial_params, n_qubits, p_layers, maxiter
    ))

    # 3. Warmstart only
    print("Running: Warmstart only...")
    config_ws = HGLEConfig(
        n_samples=n_samples,
        warmstart=WarmstartConfig(
            reuse_fraction=0.3,
            min_effective_samples=20,
        ),
    )
    results.append(benchmark_configuration(
        "Warmstart",
        sampler, ansatz, cost_op, config_ws,
        initial_params, n_qubits, p_layers, maxiter
    ))

    # 4. Surrogate only
    print("Running: Surrogate only...")
    config_surr = HGLEConfig(
        n_samples=n_samples,
        surrogate=SurrogateConfig(
            n_initial=10,
            improvement_threshold=0.01,
            ucb_kappa=2.0,
        ),
    )
    results.append(benchmark_configuration(
        "Surrogate",
        sampler, ansatz, cost_op, config_surr,
        initial_params, n_qubits, p_layers, maxiter
    ))

    # 5. Layer Collapse + Warmstart
    print("Running: Layer Collapse + Warmstart...")
    config_lc_ws = HGLEConfig(
        n_samples=n_samples,
        layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
        warmstart=WarmstartConfig(
            reuse_fraction=0.3,
            min_effective_samples=20,
        ),
    )
    results.append(benchmark_configuration(
        "LC + Warmstart",
        sampler, ansatz, cost_op, config_lc_ws,
        initial_params, n_qubits, p_layers, maxiter
    ))

    # 6. All strategies combined
    print("Running: All Strategies (LC + Warmstart + Surrogate)...")
    config_all = HGLEConfig(
        n_samples=n_samples,
        layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
        warmstart=WarmstartConfig(
            reuse_fraction=0.3,
            min_effective_samples=20,
        ),
        surrogate=SurrogateConfig(
            n_initial=10,
            improvement_threshold=0.01,
            ucb_kappa=2.0,
        ),
    )
    results.append(benchmark_configuration(
        "All Strategies",
        sampler, ansatz, cost_op, config_all,
        initial_params, n_qubits, p_layers, maxiter
    ))

    # Print results
    print(f"\n{'='*80}")
    print("RESULTS")
    print(f"{'='*80}")
    print(f"{'Strategy':<20} {'Total Evals':>12} {'Quantum Evals':>14} {'Time(s)':>10} {'Final E':>12}")
    print(f"{'-'*80}")

    for r in results:
        print(f"{r.name:<20} {r.eval_count:>12} {r.quantum_evals:>14} {r.wall_time:>10.3f} {r.final_energy:>12.4f}")

    print(f"\n{'='*80}")
    print("SPEEDUP ANALYSIS (relative to baseline)")
    print(f"{'='*80}")
    print(f"{'Strategy':<20} {'Quantum Reduction':>18} {'Time Speedup':>15} {'Energy Delta':>15}")
    print(f"{'-'*80}")

    baseline = results[0]
    for r in results[1:]:
        quantum_reduction = (1 - r.quantum_evals / baseline.quantum_evals) * 100 if baseline.quantum_evals > 0 else 0
        time_speedup = baseline.wall_time / r.wall_time if r.wall_time > 0 else 0
        quality_delta = r.final_energy - baseline.final_energy
        quality_pct = (quality_delta / abs(baseline.final_energy)) * 100 if baseline.final_energy != 0 else 0

        print(f"{r.name:<20} {quantum_reduction:>17.1f}% {time_speedup:>14.2f}x {quality_pct:>14.1f}%")

    print(f"\n{'='*80}")
    print("STRATEGY SUMMARY")
    print(f"{'='*80}")
    print("""
Implemented Strategies:
  1. Layer Collapse  - Fixes early QAOA layers to universal values
                       Reduces parameter dimension from 2p to 2(p-n_fix)

  2. Warmstart       - Reuses samples from previous iterations
                       Uses importance sampling for sample weighting

  3. Surrogate       - GP-based screening of probe points
                       Skips evaluations unlikely to improve

Expected Benefits:
  - Layer Collapse: Dimension reduction → faster convergence
  - Warmstart: ~38% variance reduction in energy estimates
  - Surrogate: ~65% reduction in quantum evaluations
  - Combined: Benefits compound for maximum efficiency
""")
    print(f"{'='*80}\n")

    return results


def run_scaling_benchmark(p_layers_list: list[int] = [2, 3, 4], n_qubits: int = 6):
    """Run benchmarks across different QAOA depths to see scaling."""
    print(f"\n{'='*80}")
    print("SCALING BENCHMARK: Strategy Effectiveness vs QAOA Depth")
    print(f"{'='*80}\n")

    cost_op = create_maxcut_hamiltonian(n_qubits, edge_probability=0.5, seed=42)
    sampler = StatevectorSampler()

    print(f"{'p_layers':<10} {'Baseline':>12} {'LC':>12} {'Surrogate':>12} {'All':>12}")
    print(f"{'-'*60}")

    for p in p_layers_list:
        ansatz = QAOAAnsatz(cost_op, reps=p)
        rng = np.random.default_rng(42)
        initial_params = rng.uniform(0, np.pi, 2 * p)

        # Baseline
        config_baseline = HGLEConfig(n_samples=256)
        hgle_baseline = HGLESampler(sampler, ansatz, cost_op, config=config_baseline)
        minimize(hgle_baseline, initial_params, method="COBYLA", options={"maxiter": 20})
        baseline_evals = count_quantum_evals(hgle_baseline)

        # Layer collapse
        n_fix = min(1, p - 1)
        if n_fix > 0:
            config_lc = HGLEConfig(
                n_samples=256,
                layer_collapse=LayerCollapseConfig(n_layers_to_fix=n_fix),
            )
            hgle_lc = HGLESampler(sampler, ansatz, cost_op, config=config_lc)
            minimize(hgle_lc, initial_params, method="COBYLA", options={"maxiter": 20})
            lc_evals = count_quantum_evals(hgle_lc)
        else:
            lc_evals = baseline_evals

        # Surrogate
        config_surr = HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=8, improvement_threshold=0.01),
        )
        hgle_surr = HGLESampler(sampler, ansatz, cost_op, config=config_surr)
        minimize(hgle_surr, initial_params, method="COBYLA", options={"maxiter": 20})
        surr_evals = count_quantum_evals(hgle_surr)

        # All strategies
        config_all = HGLEConfig(
            n_samples=256,
            layer_collapse=LayerCollapseConfig(n_layers_to_fix=n_fix) if n_fix > 0 else None,
            warmstart=WarmstartConfig(reuse_fraction=0.3),
            surrogate=SurrogateConfig(n_initial=8, improvement_threshold=0.01),
        )
        hgle_all = HGLESampler(sampler, ansatz, cost_op, config=config_all)
        minimize(hgle_all, initial_params, method="COBYLA", options={"maxiter": 20})
        all_evals = count_quantum_evals(hgle_all)

        print(f"{p:<10} {baseline_evals:>12} {lc_evals:>12} {surr_evals:>12} {all_evals:>12}")

    print(f"\nValues show quantum evaluations (lower is better)")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    # Main benchmark
    run_benchmarks(n_qubits=6, p_layers=3, n_samples=512, maxiter=30)

    # Scaling benchmark
    run_scaling_benchmark(p_layers_list=[2, 3, 4], n_qubits=6)
