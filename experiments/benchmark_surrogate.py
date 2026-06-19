"""Benchmark script to verify surrogate strategy performance.

This script measures:
1. Number of actual quantum evaluations vs surrogate predictions
2. Wall-clock time savings
3. Optimization quality (final energy)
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
    total_evals: int
    quantum_evals: int
    surrogate_predictions: int
    wall_time: float
    final_energy: float
    initial_energy: float


def count_quantum_evals(hgle: HGLESampler) -> int:
    """Count actual quantum evaluations (non-empty counts)."""
    return sum(1 for e in hgle.history if e.counts)


def run_optimization(
    name: str,
    hgle: HGLESampler,
    initial_params: np.ndarray,
    maxiter: int = 50,
) -> BenchmarkResult:
    """Run optimization and collect metrics."""
    hgle.reset()

    # Get initial energy
    initial_energy = hgle(initial_params.copy())
    hgle.reset()

    start_time = time.time()
    result = minimize(
        hgle,
        initial_params.copy(),
        method="COBYLA",
        options={"maxiter": maxiter, "rhobeg": 0.3},
    )
    wall_time = time.time() - start_time

    total_evals = hgle.eval_count
    quantum_evals = count_quantum_evals(hgle)
    surrogate_predictions = total_evals - quantum_evals

    return BenchmarkResult(
        name=name,
        total_evals=total_evals,
        quantum_evals=quantum_evals,
        surrogate_predictions=surrogate_predictions,
        wall_time=wall_time,
        final_energy=result.fun,
        initial_energy=initial_energy,
    )


def test_surrogate_reduces_evaluations():
    """Test that surrogate actually reduces quantum evaluations."""
    print("\n" + "=" * 70)
    print("TEST 1: Surrogate Reduces Quantum Evaluations")
    print("=" * 70)

    cost_op = create_maxcut_hamiltonian(6, seed=42)
    ansatz = QAOAAnsatz(cost_op, reps=2)
    sampler = StatevectorSampler()

    rng = np.random.default_rng(42)
    initial_params = rng.uniform(0, np.pi, 4)

    # Baseline without surrogate
    config_baseline = HGLEConfig(n_samples=256)
    hgle_baseline = HGLESampler(sampler, ansatz, cost_op, config=config_baseline)
    result_baseline = run_optimization("Baseline", hgle_baseline, initial_params, maxiter=40)

    # With surrogate
    config_surrogate = HGLEConfig(
        n_samples=256,
        surrogate=SurrogateConfig(
            n_initial=10,
            improvement_threshold=0.001,
            ucb_kappa=1.5,
        ),
    )
    hgle_surrogate = HGLESampler(sampler, ansatz, cost_op, config=config_surrogate)
    result_surrogate = run_optimization("Surrogate", hgle_surrogate, initial_params, maxiter=40)

    print(f"\n{'Metric':<25} {'Baseline':>15} {'Surrogate':>15} {'Reduction':>15}")
    print("-" * 70)
    print(f"{'Total evaluations':<25} {result_baseline.total_evals:>15} {result_surrogate.total_evals:>15} {'N/A':>15}")
    print(f"{'Quantum evaluations':<25} {result_baseline.quantum_evals:>15} {result_surrogate.quantum_evals:>15} {100*(1-result_surrogate.quantum_evals/result_baseline.quantum_evals):>14.1f}%")
    print(f"{'Surrogate predictions':<25} {result_baseline.surrogate_predictions:>15} {result_surrogate.surrogate_predictions:>15} {'N/A':>15}")
    print(f"{'Wall time (s)':<25} {result_baseline.wall_time:>15.3f} {result_surrogate.wall_time:>15.3f} {100*(1-result_surrogate.wall_time/result_baseline.wall_time):>14.1f}%")
    print(f"{'Final energy':<25} {result_baseline.final_energy:>15.4f} {result_surrogate.final_energy:>15.4f} {'N/A':>15}")

    return result_baseline, result_surrogate


def test_surrogate_screening_behavior():
    """Test surrogate screening behavior over iterations."""
    print("\n" + "=" * 70)
    print("TEST 2: Surrogate Screening Behavior Over Iterations")
    print("=" * 70)

    cost_op = create_maxcut_hamiltonian(6, seed=42)
    ansatz = QAOAAnsatz(cost_op, reps=2)
    sampler = StatevectorSampler()

    config = HGLEConfig(
        n_samples=256,
        surrogate=SurrogateConfig(
            n_initial=5,
            improvement_threshold=0.01,
            ucb_kappa=2.0,
        ),
    )
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

    # Run sequence of evaluations
    rng = np.random.default_rng(42)
    params_list = [rng.uniform(0, np.pi, 4) for _ in range(20)]

    print(f"\n{'Eval':<6} {'Quantum?':<10} {'Energy':>12} {'Surrogate Obs':>15}")
    print("-" * 50)

    for i, params in enumerate(params_list):
        result = hgle.evaluate(params)
        is_quantum = len(result.counts) > 0
        n_obs = hgle._pipeline.surrogate_n_observations

        status = "Yes" if is_quantum else "Predicted"
        print(f"{i+1:<6} {status:<10} {result.energy:>12.4f} {n_obs:>15}")

    total = len(params_list)
    quantum = sum(1 for e in hgle.history if e.counts)
    predicted = total - quantum

    print(f"\nSummary: {quantum}/{total} quantum evaluations, {predicted}/{total} surrogate predictions")
    print(f"Reduction: {100*predicted/total:.1f}% evaluations skipped")


def test_surrogate_with_all_strategies():
    """Test surrogate combined with all other strategies."""
    print("\n" + "=" * 70)
    print("TEST 3: Surrogate Combined With All Strategies")
    print("=" * 70)

    cost_op = create_maxcut_hamiltonian(8, seed=42)
    ansatz = QAOAAnsatz(cost_op, reps=3)
    sampler = StatevectorSampler()

    rng = np.random.default_rng(42)
    initial_params = rng.uniform(0, np.pi, 6)

    configs = {
        "Baseline": HGLEConfig(n_samples=256),
        "Surrogate only": HGLEConfig(
            n_samples=256,
            surrogate=SurrogateConfig(n_initial=10, improvement_threshold=0.01),
        ),
        "All strategies": HGLEConfig(
            n_samples=256,
            layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
            warmstart=WarmstartConfig(reuse_fraction=0.3),
            surrogate=SurrogateConfig(n_initial=10, improvement_threshold=0.01),
        ),
    }

    results = {}
    print(f"\n{'Strategy':<20} {'Quantum Evals':>15} {'Time (s)':>12} {'Final E':>12}")
    print("-" * 65)

    for name, config in configs.items():
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config)
        result = run_optimization(name, hgle, initial_params, maxiter=40)
        results[name] = result

        print(f"{name:<20} {result.quantum_evals:>15} {result.wall_time:>12.3f} {result.final_energy:>12.4f}")

    baseline = results["Baseline"]
    print(f"\nSpeedup vs baseline:")
    for name in ["Surrogate only", "All strategies"]:
        r = results[name]
        eval_reduction = 100 * (1 - r.quantum_evals / baseline.quantum_evals)
        time_reduction = 100 * (1 - r.wall_time / baseline.wall_time)
        quality_delta = 100 * (r.final_energy - baseline.final_energy) / abs(baseline.final_energy)
        print(f"  {name}: {eval_reduction:.1f}% fewer quantum evals, {time_reduction:.1f}% faster, {quality_delta:+.1f}% energy")


def test_surrogate_gp_predictions():
    """Test that GP predictions are reasonable."""
    print("\n" + "=" * 70)
    print("TEST 4: GP Prediction Quality")
    print("=" * 70)

    cost_op = create_maxcut_hamiltonian(6, seed=42)
    ansatz = QAOAAnsatz(cost_op, reps=2)
    sampler = StatevectorSampler()

    config = HGLEConfig(
        n_samples=512,
        surrogate=SurrogateConfig(n_initial=15),
    )
    hgle = HGLESampler(sampler, ansatz, cost_op, config=config)

    # Build up training data
    rng = np.random.default_rng(42)
    for _ in range(15):
        params = rng.uniform(0, np.pi, 4)
        hgle.evaluate(params)

    # Now test predictions vs actual
    print(f"\n{'Test Point':<12} {'Predicted':>12} {'Actual':>12} {'Error':>12}")
    print("-" * 50)

    errors = []
    for i in range(5):
        params = rng.uniform(0, np.pi, 4)

        # Get prediction
        predicted = hgle._pipeline.get_surrogate_prediction(params)

        # Get actual (fresh evaluation)
        hgle_fresh = HGLESampler(sampler, ansatz, cost_op, config=HGLEConfig(n_samples=512))
        actual = hgle_fresh(params)

        if predicted is not None:
            error = abs(predicted - actual)
            errors.append(error)
            print(f"{i+1:<12} {predicted:>12.4f} {actual:>12.4f} {error:>12.4f}")

    if errors:
        print(f"\nMean absolute error: {np.mean(errors):.4f}")
        print(f"Max absolute error: {np.max(errors):.4f}")


def main():
    """Run all surrogate benchmarks."""
    print("\n" + "=" * 70)
    print("SURROGATE STRATEGY BENCHMARKS")
    print("=" * 70)
    print("\nVerifying surrogate strategy provides performance benefits:")
    print("1. Reduces quantum evaluations through GP-based screening")
    print("2. Maintains optimization quality")
    print("3. Composes with other strategies")

    test_surrogate_reduces_evaluations()
    test_surrogate_screening_behavior()
    test_surrogate_with_all_strategies()
    test_surrogate_gp_predictions()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
The surrogate strategy:

1. REDUCES QUANTUM EVALUATIONS
   - Uses GP model to predict energy at candidate points
   - Skips evaluations that are unlikely to improve
   - More aggressive screening as model improves

2. MAINTAINS QUALITY
   - Always evaluates during initial phase (n_initial)
   - Uses UCB acquisition for exploration-exploitation balance
   - improvement_threshold controls screening aggressiveness

3. COMPOSES WITH OTHER STRATEGIES
   - Works with layer_collapse and warmstart
   - Benefits compound for maximum circuit reduction

Note: The paper reports 2.47x reduction with -0.3% quality change.
Actual results depend on problem structure and configuration.
""")


if __name__ == "__main__":
    main()
