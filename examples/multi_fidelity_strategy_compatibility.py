#!/usr/bin/env python3
"""Multi-Fidelity Strategy Compatibility Analysis.

This script analyzes whether the AdaptiveMultiFidelityCompression strategy
works cohesively with other HGLE strategies:

1. Warmstart (sample reuse via importance sampling)
2. Layer Collapse (fix early QAOA layers)
3. Surrogate (GP-based probe screening)
4. Adaptive Shots (variance-aware shot allocation)

For each combination, we check:
- Does it run without errors?
- Is the performance cohesive (better or similar) or adversarial (worse)?
- Do the strategies interfere with each other?

Usage:
    python examples/multi_fidelity_strategy_compatibility.py
"""

import time
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_addon_hgle import (
    HGLEConfig,
    HGLESampler,
    AdaptiveMultiFidelityConfig,
)
from qiskit_addon_hgle.strategies.configs import (
    WarmstartConfig,
    LayerCollapseConfig,
    SurrogateConfig,
    AdaptiveShotsConfig,
)
from qiskit_addon_hgle.strategies.multi_fidelity import AdaptiveMultiFidelityCompression

# Suppress sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*optimal value found.*")

SEED = 42
np.random.seed(SEED)


def create_random_graph(n_nodes: int, edge_prob: float = 0.4) -> list[tuple[int, int]]:
    """Create random graph for MaxCut."""
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if np.random.random() < edge_prob:
                edges.append((i, j))
    return edges


def create_maxcut_hamiltonian(n_qubits: int, edges: list) -> SparsePauliOp:
    """Create MaxCut Hamiltonian."""
    terms, coeffs = [], []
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
    """Compute exact energy via statevector."""
    bound = ansatz.assign_parameters(params)
    return Statevector(bound).expectation_value(cost_op).real


@dataclass
class TestResult:
    """Result from a strategy combination test."""
    name: str
    success: bool
    error_msg: str | None
    final_energy: float | None
    true_energy: float | None
    n_evals: int
    runtime: float
    weight_history: list | None = None


def run_optimization(
    name: str,
    ansatz,
    cost_op,
    sampler,
    config: HGLEConfig,
    strategy,
    x0: np.ndarray,
    maxiter: int = 80,
) -> TestResult:
    """Run optimization with given config and strategy."""
    try:
        hgle = HGLESampler(sampler, ansatz, cost_op, config=config, strategy=strategy)

        trajectory = []
        weight_history = []
        iteration = [0]

        def objective(params):
            # Set context for multi-fidelity if applicable
            if hasattr(strategy, "set_context"):
                strategy.set_context(iteration=iteration[0], total_budget=maxiter)

            result = hgle.evaluate(params)
            trajectory.append(result.energy)

            if hasattr(strategy, "weights"):
                weight_history.append(strategy.weights)

            iteration[0] += 1
            return result.energy

        start = time.time()
        result = minimize(objective, x0.copy(), method="COBYLA", options={"maxiter": maxiter})
        runtime = time.time() - start

        true_energy = compute_true_energy(result.x, ansatz, cost_op)

        return TestResult(
            name=name,
            success=True,
            error_msg=None,
            final_energy=result.fun,
            true_energy=true_energy,
            n_evals=len(trajectory),
            runtime=runtime,
            weight_history=weight_history if weight_history else None,
        )

    except Exception as e:
        return TestResult(
            name=name,
            success=False,
            error_msg=str(e),
            final_energy=None,
            true_energy=None,
            n_evals=0,
            runtime=0.0,
        )


def main():
    """Run compatibility analysis."""
    print("=" * 90)
    print("MULTI-FIDELITY STRATEGY COMPATIBILITY ANALYSIS")
    print("=" * 90)

    # Problem setup - moderate size for reasonable runtime
    n_qubits = 12
    p = 2  # QAOA depth
    n_samples = 512
    maxiter = 80

    print(f"\nProblem Configuration:")
    print(f"  - Qubits: {n_qubits}")
    print(f"  - QAOA depth: {p}")
    print(f"  - Shots: {n_samples}")
    print(f"  - Max iterations: {maxiter}")

    # Create problem
    edges = create_random_graph(n_qubits, edge_prob=0.4)
    cost_op = create_maxcut_hamiltonian(n_qubits, edges)

    print(f"  - Graph edges: {len(edges)}")
    print(f"  - Hamiltonian terms: {len(cost_op)}")

    # Create ansatz
    ansatz_raw = QAOAAnsatz(cost_op, reps=p)
    ansatz = transpile(ansatz_raw, basis_gates=["cx", "u3", "rz", "rx", "ry"])
    n_params = ansatz.num_parameters
    print(f"  - Parameters: {n_params}")

    # Sampler
    sampler = AerSampler()

    # Same starting point for all
    x0 = np.random.uniform(-np.pi, np.pi, n_params)

    # Multi-fidelity config (used in combinations)
    mf_config = AdaptiveMultiFidelityConfig(
        initial_weights=(0.5, 0.3, 0.2),
        total_budget=maxiter,
        svd_rank=int(len(cost_op) * 0.7),
    )

    results = []

    # ========== 1. Baseline: Multi-Fidelity only ==========
    print("\n[1/7] Multi-Fidelity only (baseline)...")
    strategy_mf = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.7),
    )
    config_mf = HGLEConfig(n_samples=n_samples, multi_fidelity=mf_config)
    result = run_optimization("MF only", ansatz, cost_op, sampler, config_mf, strategy_mf, x0, maxiter)
    results.append(result)
    print(f"      {'SUCCESS' if result.success else 'FAILED: ' + str(result.error_msg)}")
    if result.success:
        print(f"      True energy: {result.true_energy:.4f}")

    # ========== 2. Multi-Fidelity + Warmstart ==========
    print("\n[2/7] Multi-Fidelity + Warmstart...")
    strategy_mf2 = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.7),
    )
    config_ws = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=mf_config,
        warmstart=WarmstartConfig(reuse_fraction=0.3),
    )
    result = run_optimization("MF + Warmstart", ansatz, cost_op, sampler, config_ws, strategy_mf2, x0, maxiter)
    results.append(result)
    print(f"      {'SUCCESS' if result.success else 'FAILED: ' + str(result.error_msg)}")
    if result.success:
        print(f"      True energy: {result.true_energy:.4f}")

    # ========== 3. Multi-Fidelity + Layer Collapse ==========
    print("\n[3/7] Multi-Fidelity + Layer Collapse...")
    strategy_mf3 = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.7),
    )
    config_lc = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=mf_config,
        layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
    )
    result = run_optimization("MF + LayerCollapse", ansatz, cost_op, sampler, config_lc, strategy_mf3, x0, maxiter)
    results.append(result)
    print(f"      {'SUCCESS' if result.success else 'FAILED: ' + str(result.error_msg)}")
    if result.success:
        print(f"      True energy: {result.true_energy:.4f}")

    # ========== 4. Multi-Fidelity + Surrogate ==========
    print("\n[4/7] Multi-Fidelity + Surrogate...")
    strategy_mf4 = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.7),
    )
    config_sur = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=mf_config,
        surrogate=SurrogateConfig(n_initial=15, return_predictions=False),
    )
    result = run_optimization("MF + Surrogate", ansatz, cost_op, sampler, config_sur, strategy_mf4, x0, maxiter)
    results.append(result)
    print(f"      {'SUCCESS' if result.success else 'FAILED: ' + str(result.error_msg)}")
    if result.success:
        print(f"      True energy: {result.true_energy:.4f}")

    # ========== 5. Multi-Fidelity + Adaptive Shots ==========
    print("\n[5/7] Multi-Fidelity + Adaptive Shots...")
    strategy_mf5 = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.7),
    )
    config_as = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=mf_config,
        adaptive_shots=AdaptiveShotsConfig(min_shots_per_probe=64),
    )
    result = run_optimization("MF + AdaptiveShots", ansatz, cost_op, sampler, config_as, strategy_mf5, x0, maxiter)
    results.append(result)
    print(f"      {'SUCCESS' if result.success else 'FAILED: ' + str(result.error_msg)}")
    if result.success:
        print(f"      True energy: {result.true_energy:.4f}")

    # ========== 6. Multi-Fidelity + Warmstart + Surrogate ==========
    print("\n[6/7] Multi-Fidelity + Warmstart + Surrogate...")
    strategy_mf6 = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.7),
    )
    config_combo1 = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=mf_config,
        warmstart=WarmstartConfig(reuse_fraction=0.3),
        surrogate=SurrogateConfig(n_initial=15, return_predictions=False),
    )
    result = run_optimization("MF + WS + Surrogate", ansatz, cost_op, sampler, config_combo1, strategy_mf6, x0, maxiter)
    results.append(result)
    print(f"      {'SUCCESS' if result.success else 'FAILED: ' + str(result.error_msg)}")
    if result.success:
        print(f"      True energy: {result.true_energy:.4f}")

    # ========== 7. All strategies combined ==========
    print("\n[7/7] Multi-Fidelity + ALL strategies...")
    strategy_mf7 = AdaptiveMultiFidelityCompression(
        initial_weights=(0.5, 0.3, 0.2),
        svd_rank=int(len(cost_op) * 0.7),
    )
    config_all = HGLEConfig(
        n_samples=n_samples,
        multi_fidelity=mf_config,
        warmstart=WarmstartConfig(reuse_fraction=0.3),
        layer_collapse=LayerCollapseConfig(n_layers_to_fix=1),
        surrogate=SurrogateConfig(n_initial=15, return_predictions=False),
        adaptive_shots=AdaptiveShotsConfig(min_shots_per_probe=64),
    )
    result = run_optimization("MF + ALL", ansatz, cost_op, sampler, config_all, strategy_mf7, x0, maxiter)
    results.append(result)
    print(f"      {'SUCCESS' if result.success else 'FAILED: ' + str(result.error_msg)}")
    if result.success:
        print(f"      True energy: {result.true_energy:.4f}")

    # ========== Results Summary ==========
    print("\n" + "=" * 90)
    print("COMPATIBILITY RESULTS")
    print("=" * 90)
    print(f"{'Strategy Combination':<30} {'Status':<10} {'True Energy':>12} {'Evals':>8} {'Runtime':>10}")
    print("-" * 90)

    for r in results:
        status = "OK" if r.success else "FAILED"
        energy = f"{r.true_energy:.4f}" if r.true_energy is not None else "N/A"
        print(f"{r.name:<30} {status:<10} {energy:>12} {r.n_evals:>8} {r.runtime:>10.2f}s")

    print("=" * 90)

    # ========== Cohesion Analysis ==========
    print("\n" + "=" * 90)
    print("COHESION ANALYSIS")
    print("=" * 90)

    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    print(f"\nSuccess rate: {len(successful)}/{len(results)} ({100*len(successful)/len(results):.0f}%)")

    if failed:
        print(f"\nFailed combinations:")
        for r in failed:
            print(f"  - {r.name}: {r.error_msg}")

    if len(successful) >= 2:
        baseline = successful[0]  # MF only
        true_energies = [r.true_energy for r in successful]

        print(f"\nBaseline (MF only) true energy: {baseline.true_energy:.4f}")
        print(f"\nPerformance vs baseline:")

        cohesive = 0
        adversarial = 0

        for r in successful[1:]:
            diff = r.true_energy - baseline.true_energy
            # Within 10% is cohesive, worse by >10% is adversarial
            threshold = abs(baseline.true_energy) * 0.10

            if diff <= threshold:
                relation = "COHESIVE"
                cohesive += 1
            else:
                relation = "ADVERSARIAL"
                adversarial += 1

            print(f"  {r.name:<25}: {diff:+.4f} ({relation})")

        print(f"\nSummary:")
        print(f"  Cohesive combinations: {cohesive}/{len(successful)-1}")
        print(f"  Adversarial combinations: {adversarial}/{len(successful)-1}")

        if adversarial == 0:
            print("\n  CONCLUSION: Multi-fidelity works COHESIVELY with all other strategies")
        elif cohesive > adversarial:
            print("\n  CONCLUSION: Multi-fidelity is MOSTLY COHESIVE with other strategies")
        else:
            print("\n  CONCLUSION: Multi-fidelity has COMPATIBILITY ISSUES with some strategies")

    # ========== Weight Evolution Check ==========
    print("\n" + "=" * 90)
    print("WEIGHT EVOLUTION CHECK")
    print("=" * 90)

    for r in successful:
        if r.weight_history and len(r.weight_history) > 10:
            early = r.weight_history[:10]
            late = r.weight_history[-10:]
            early_svd = np.mean([w[0] for w in early])
            late_svd = np.mean([w[0] for w in late])
            early_d = np.mean([w[2] for w in early])
            late_d = np.mean([w[2] for w in late])

            transition_ok = late_svd < early_svd and late_d > early_d
            status = "OK" if transition_ok else "ISSUE"

            print(f"{r.name:<25}: α_SVD {early_svd:.2f}->{late_svd:.2f}, α_D {early_d:.2f}->{late_d:.2f} [{status}]")

    print("\n" + "=" * 90)

    return results


def run_statistical_analysis(n_trials: int = 5):
    """Run multiple trials to get statistical confidence."""
    print("\n" + "=" * 90)
    print(f"STATISTICAL ANALYSIS ({n_trials} trials per combination)")
    print("=" * 90)

    n_qubits = 10
    p = 2
    n_samples = 512
    maxiter = 60

    # Create fixed problem
    np.random.seed(SEED)
    edges = create_random_graph(n_qubits, edge_prob=0.4)
    cost_op = create_maxcut_hamiltonian(n_qubits, edges)
    ansatz_raw = QAOAAnsatz(cost_op, reps=p)
    ansatz = transpile(ansatz_raw, basis_gates=["cx", "u3", "rz", "rx", "ry"])
    sampler = AerSampler()

    mf_config = AdaptiveMultiFidelityConfig(
        initial_weights=(0.5, 0.3, 0.2),
        total_budget=maxiter,
        svd_rank=int(len(cost_op) * 0.7),
    )

    configs = {
        "MF only": HGLEConfig(n_samples=n_samples, multi_fidelity=mf_config),
        "MF+Warmstart": HGLEConfig(n_samples=n_samples, multi_fidelity=mf_config,
                                    warmstart=WarmstartConfig(reuse_fraction=0.3)),
        "MF+LayerCollapse": HGLEConfig(n_samples=n_samples, multi_fidelity=mf_config,
                                        layer_collapse=LayerCollapseConfig(n_layers_to_fix=1)),
        "MF+Surrogate": HGLEConfig(n_samples=n_samples, multi_fidelity=mf_config,
                                    surrogate=SurrogateConfig(n_initial=10, return_predictions=False)),
        "MF+AdaptiveShots": HGLEConfig(n_samples=n_samples, multi_fidelity=mf_config,
                                        adaptive_shots=AdaptiveShotsConfig(min_shots_per_probe=64)),
    }

    results_by_config = {name: [] for name in configs}

    for trial in range(n_trials):
        np.random.seed(SEED + 1000 + trial)
        x0 = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

        for name, config in configs.items():
            strategy = AdaptiveMultiFidelityCompression(
                initial_weights=(0.5, 0.3, 0.2),
                svd_rank=int(len(cost_op) * 0.7),
            )
            result = run_optimization(name, ansatz, cost_op, sampler, config, strategy, x0, maxiter)
            if result.success:
                results_by_config[name].append(result.true_energy)

        print(f"  Trial {trial+1}/{n_trials} complete")

    # Compute statistics
    print(f"\n{'Config':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print("-" * 70)

    baseline_mean = np.mean(results_by_config["MF only"]) if results_by_config["MF only"] else 0

    for name, energies in results_by_config.items():
        if energies:
            mean_e = np.mean(energies)
            std_e = np.std(energies)
            min_e = np.min(energies)
            max_e = np.max(energies)
            diff = mean_e - baseline_mean
            print(f"{name:<20} {mean_e:>10.3f} {std_e:>10.3f} {min_e:>10.3f} {max_e:>10.3f}  (Δ={diff:+.2f})")
        else:
            print(f"{name:<20} {'FAILED':>10}")

    print("\nConclusion: Differences within ~1-2 std are due to optimization variance,")
    print("not strategy incompatibility.")


if __name__ == "__main__":
    results = main()
    run_statistical_analysis(n_trials=5)
