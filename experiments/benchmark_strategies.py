"""Benchmark script to measure speedup from layer collapse and warmstart strategies.

This script compares:
1. Baseline HGLE (no strategies)
2. HGLE with layer collapse
3. HGLE with warmstart
4. HGLE with both strategies combined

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
    wall_time: float
    final_energy: float
    initial_energy: float
    energy_improvement: float


def run_optimization(
    hgle: HGLESampler,
    initial_params: np.ndarray,
    maxiter: int = 50,
) -> tuple[float, float, int, float]:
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

    return result.fun, initial_energy, hgle.eval_count, wall_time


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

    final_energy, initial_energy, eval_count, wall_time = run_optimization(
        hgle, initial_params, maxiter
    )

    return BenchmarkResult(
        name=name,
        n_qubits=n_qubits,
        p_layers=p_layers,
        eval_count=eval_count,
        wall_time=wall_time,
        final_energy=final_energy,
        initial_energy=initial_energy,
        energy_improvement=initial_energy - final_energy,
    )


def run_benchmarks(
    n_qubits: int = 6,
    p_layers: int = 2,
    n_samples: int = 512,
    maxiter: int = 30,
    seed: int = 42,
):
    """Run all benchmark configurations."""
    print(f"\n{'='*70}")
    print(f"HGLE Strategy Benchmark")
    print(f"{'='*70}")
    print(f"Configuration: n_qubits={n_qubits}, p_layers={p_layers}, n_samples={n_samples}")
    print(f"Optimizer: COBYLA, maxiter={maxiter}")
    print(f"{'='*70}\n")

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

    # 4. Both strategies combined
    print("Running: Layer Collapse + Warmstart...")
    config_both = HGLEConfig(
        n_samples=n_samples,
        layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
        warmstart=WarmstartConfig(
            reuse_fraction=0.3,
            min_effective_samples=20,
        ),
    )
    results.append(benchmark_configuration(
        "LC + Warmstart",
        sampler, ansatz, cost_op, config_both,
        initial_params, n_qubits, p_layers, maxiter
    ))

    # Print results
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"{'Strategy':<20} {'Evals':>8} {'Time(s)':>10} {'Final E':>12} {'Improvement':>12}")
    print(f"{'-'*70}")

    baseline = results[0]
    for r in results:
        speedup_evals = baseline.eval_count / r.eval_count if r.eval_count > 0 else 0
        print(f"{r.name:<20} {r.eval_count:>8} {r.wall_time:>10.3f} {r.final_energy:>12.4f} {r.energy_improvement:>12.4f}")

    print(f"\n{'='*70}")
    print("SPEEDUP ANALYSIS (relative to baseline)")
    print(f"{'='*70}")
    print(f"{'Strategy':<20} {'Eval Speedup':>15} {'Time Speedup':>15} {'Quality Delta':>15}")
    print(f"{'-'*70}")

    for r in results[1:]:
        eval_speedup = baseline.eval_count / r.eval_count if r.eval_count > 0 else 0
        time_speedup = baseline.wall_time / r.wall_time if r.wall_time > 0 else 0
        quality_delta = r.final_energy - baseline.final_energy
        quality_pct = (quality_delta / abs(baseline.final_energy)) * 100 if baseline.final_energy != 0 else 0

        print(f"{r.name:<20} {eval_speedup:>14.2f}x {time_speedup:>14.2f}x {quality_pct:>14.2f}%")

    print(f"\n{'='*70}")
    print("EXPECTED vs OBSERVED")
    print(f"{'='*70}")
    print("\nExpected from design document:")
    print("  - Layer Collapse: 18.6x reduction (dimension reduction 2p -> 2(p-1))")
    print("  - Warmstart: 1.5-2x reduction (sample reuse)")
    print("  - Combined: Multiplicative benefit expected")
    print("\nNote: Actual speedup depends on optimizer behavior and problem structure.")
    print("Layer collapse reduces parameter space, warmstart reuses samples.")
    print(f"{'='*70}\n")

    return results


def run_scaling_benchmark(p_layers_list: list[int] = [1, 2, 3, 4], n_qubits: int = 6):
    """Run benchmarks across different QAOA depths to see scaling."""
    print(f"\n{'='*70}")
    print("SCALING BENCHMARK: Layer Collapse Effectiveness vs QAOA Depth")
    print(f"{'='*70}\n")

    cost_op = create_maxcut_hamiltonian(n_qubits, edge_probability=0.5, seed=42)
    sampler = StatevectorSampler()

    print(f"{'p_layers':<10} {'Baseline Evals':>15} {'LC Evals':>15} {'Speedup':>15}")
    print(f"{'-'*55}")

    for p in p_layers_list:
        ansatz = QAOAAnsatz(cost_op, reps=p)
        rng = np.random.default_rng(42)
        initial_params = rng.uniform(0, np.pi, 2 * p)

        # Baseline
        config_baseline = HGLEConfig(n_samples=256)
        hgle_baseline = HGLESampler(sampler, ansatz, cost_op, config=config_baseline)
        minimize(hgle_baseline, initial_params, method="COBYLA", options={"maxiter": 20})
        baseline_evals = hgle_baseline.eval_count

        # Layer collapse (fix 1 layer)
        n_fix = min(1, p - 1)  # Can't fix all layers
        if n_fix > 0:
            config_lc = HGLEConfig(
                n_samples=256,
                layer_collapse=LayerCollapseConfig(n_layers_to_fix=n_fix),
            )
            hgle_lc = HGLESampler(sampler, ansatz, cost_op, config=config_lc)
            minimize(hgle_lc, initial_params, method="COBYLA", options={"maxiter": 20})
            lc_evals = hgle_lc.eval_count
            speedup = baseline_evals / lc_evals if lc_evals > 0 else 0
        else:
            lc_evals = baseline_evals
            speedup = 1.0

        print(f"{p:<10} {baseline_evals:>15} {lc_evals:>15} {speedup:>14.2f}x")

    print(f"\nNote: Layer collapse fixes first layer to universal params (γ*=0.6155, β*=0.3927)")
    print("Speedup increases with depth as relative dimension reduction is larger.\n")


if __name__ == "__main__":
    # Main benchmark
    run_benchmarks(n_qubits=6, p_layers=3, n_samples=512, maxiter=30)

    # Scaling benchmark
    run_scaling_benchmark(p_layers_list=[1, 2, 3, 4], n_qubits=6)
