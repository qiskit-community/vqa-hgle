#!/usr/bin/env python3
"""Noise-robustness sub-experiment: 4 methods x 3 noise levels x 2 problems.

Injects Aer NoiseModels (depolarizing + readout error) around a fixed
10-qubit MaxCut instance and a fixed 10-qubit MIS instance, and compares
how AR and energy-estimate variance degrade per method as noise increases.
This is genuinely new infrastructure: no script anywhere else in the repo
builds a NoiseModel.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_aer.primitives import SamplerV2 as AerSampler

from common import (
    GRAPH_TYPES,
    TimeBudget,
    brute_force_mis_size,
    build_system,
    find_instance_path,
    load_optimal_maxcut,
    parse_instance_file,
    sample_solution_set,
    save_results,
)
from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.adaptive import AdaptiveConfig, AdaptiveHGLE
from qiskit_addon_hgle.strategies import (
    AdaptiveMultiFidelityCompression,
    AdaptiveMultiFidelityConfig,
    LeverageCompression,
)

FIXED_N_QUBITS = 10
NOISE_METHODS = ["VanillaQAOA", "HGLE-SVD", "HGLE-MultiFidelity", "AdaptiveHGLE"]


def build_noise_model(level: str) -> NoiseModel | None:
    """ideal / light / moderate depolarizing (+readout for moderate)."""
    if level == "ideal":
        return None

    noise_model = NoiseModel()

    if level == "light":
        error_1q = depolarizing_error(0.001, 1)
        error_2q = depolarizing_error(0.01, 2)
    elif level == "moderate":
        error_1q = depolarizing_error(0.005, 1)
        error_2q = depolarizing_error(0.03, 2)
    else:
        raise ValueError(f"Unknown noise level: {level!r}")

    noise_model.add_all_qubit_quantum_error(error_1q, ["u1", "u2", "u3", "rx", "ry", "rz", "h", "x", "sx"])
    noise_model.add_all_qubit_quantum_error(error_2q, ["cx", "cz", "rzz"])

    if level == "moderate":
        p_readout = 0.02
        ro_error = ReadoutError([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]])
        noise_model.add_all_qubit_readout_error(ro_error)

    return noise_model


def build_noisy_sampler(noise_model: NoiseModel | None, shots: int, seed: int):
    backend = AerSimulator(method="statevector", noise_model=noise_model)
    return AerSampler.from_backend(backend, default_shots=shots, seed=seed)


def _extract_counts(pub_result):
    data = pub_result.data
    for attr in ["meas", "c", "cr"]:
        if hasattr(data, attr):
            return getattr(data, attr).get_counts()
    for attr in dir(data):
        if not attr.startswith("_"):
            obj = getattr(data, attr)
            if hasattr(obj, "get_counts"):
                return obj.get_counts()
    raise ValueError("Could not extract counts from sampler result")


def run_noisy_method(method: str, system, problem: str, sampler, ansatz, depth: int, seed: int, shots: int, maxiter: int) -> dict:
    from scipy.optimize import minimize

    cost_op = system.get_hamiltonian()
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)

    energy_evals: list[float] = []

    if method == "VanillaQAOA":
        circuit = ansatz.copy()
        if not circuit.cregs:
            circuit.measure_all()

        def objective(params):
            job = sampler.run([(circuit, params)], shots=shots)
            counts = _extract_counts(job.result()[0])
            total = sum(counts.values())
            energy = sum((c / total) * system.compute_energy(b) for b, c in counts.items())
            energy_evals.append(energy)
            return energy

        res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = len(energy_evals)

    elif method == "HGLE-SVD":
        cfg = HGLEConfig(n_samples=shots, rank_fraction=0.5, tau=1.0)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=LeverageCompression())
        res = minimize(hgle_sampler, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = hgle_sampler.eval_count
        energy_evals = hgle_sampler.energy_history

    elif method == "HGLE-MultiFidelity":
        svd_rank = max(int(len(cost_op) * 0.5), 1)
        strategy = AdaptiveMultiFidelityCompression(svd_rank=svd_rank)
        cfg = HGLEConfig(
            n_samples=shots,
            multi_fidelity=AdaptiveMultiFidelityConfig(total_budget=maxiter, svd_rank=svd_rank),
        )
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=strategy)

        iteration = [0]

        def objective(params):
            strategy.set_context(iteration=iteration[0], total_budget=maxiter)
            result = hgle_sampler.evaluate(params)
            iteration[0] += 1
            return result.energy

        res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = hgle_sampler.eval_count
        energy_evals = hgle_sampler.energy_history

    elif method == "AdaptiveHGLE":
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=AdaptiveConfig())
        res = minimize(adaptive, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = adaptive.eval_count
        energy_evals = [entry.energy for entry in adaptive.history]

    else:
        raise ValueError(f"Unknown method: {method!r}")

    optimal_circuit = ansatz.assign_parameters(optimal_params)
    solution_stats = sample_solution_set(sampler, optimal_circuit, system, problem, shots=2048)

    energy_arr = np.asarray(energy_evals, dtype=np.float64)
    tail = energy_arr[-10:] if len(energy_arr) >= 10 else energy_arr
    energy_variance = float(np.var(tail)) if len(tail) > 1 else 0.0

    return {
        "best_value": solution_stats["best_value"],
        "mean_value": solution_stats["mean_value"],
        "n_circuit_evals": eval_count,
        "energy_history": [float(e) for e in energy_evals],
        "energy_variance": energy_variance,
    }


def main(output_dir: Path, depth: int, seed: int, shots: int, maxiter: int, time_budget_seconds: float | None, problems: list[str]):
    budget = TimeBudget(time_budget_seconds)
    noise_levels = ["ideal", "light", "moderate"]

    records = []

    for problem in problems:
        graph_type, variant = "erdos_renyi", GRAPH_TYPES["erdos_renyi"]
        inst_path = find_instance_path(graph_type, FIXED_N_QUBITS, variant)
        actual_n, edges = parse_instance_file(inst_path)
        system = build_system(problem, actual_n, edges)

        if problem == "maxcut":
            optimal_value = load_optimal_maxcut(inst_path) or (sum(w for _, _, w in edges) / 2)
        else:
            optimal_value = brute_force_mis_size(actual_n, edges)

        cost_op = system.get_hamiltonian()
        ansatz = QAOAAnsatz(cost_op, reps=depth).decompose(reps=3)

        print(f"\n=== {problem} noise sweep, {actual_n}q, optimal={optimal_value} ===")

        for noise_level in noise_levels:
            noise_model = build_noise_model(noise_level)
            sampler = build_noisy_sampler(noise_model, shots, seed)

            for method in NOISE_METHODS:
                if budget.expired():
                    print(f"  [{problem}/{noise_level}] {method}: SKIPPED (time budget exhausted)")
                    continue

                print(f"  [{problem}/{noise_level}] {method}...", end=" ", flush=True)
                try:
                    stats = run_noisy_method(
                        method, system, problem, sampler, ansatz, depth, seed, shots, maxiter
                    )
                    best_ar = min(stats["best_value"] / optimal_value, 1.0) * 100 if optimal_value else 0.0
                    mean_ar = min(stats["mean_value"] / optimal_value, 1.0) * 100 if optimal_value else 0.0

                    records.append(
                        {
                            "problem": problem,
                            "method": method,
                            "noise_level": noise_level,
                            "n_qubits": actual_n,
                            "best_ar": best_ar,
                            "mean_ar": mean_ar,
                            "best_value": stats["best_value"],
                            "mean_value": stats["mean_value"],
                            "optimal_value": optimal_value,
                            "n_circuit_evals": stats["n_circuit_evals"],
                            "energy_variance": stats["energy_variance"],
                            "seed": seed,
                        }
                    )
                    print(f"best_ar={best_ar:.1f}%, energy_var={stats['energy_variance']:.4f}")

                except Exception as e:
                    print(f"ERROR: {e}")

    output_dir.mkdir(parents=True, exist_ok=True)
    import json
    import time

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = output_dir / f"noise_robustness_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nSaved {len(records)} records to {out_file}")
    print(f"Total time: {budget.elapsed() / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Noise robustness sub-experiment")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--maxiter", type=int, default=20)
    parser.add_argument("--time_budget", type=float, default=None, help="Wall-clock cutoff in seconds")
    parser.add_argument("--problems", nargs="+", default=["maxcut", "mis"], choices=["maxcut", "mis"])
    args = parser.parse_args()

    main(
        output_dir=Path(args.output_dir),
        depth=args.depth,
        seed=args.seed,
        shots=args.shots,
        maxiter=args.maxiter,
        time_budget_seconds=args.time_budget,
        problems=args.problems,
    )
