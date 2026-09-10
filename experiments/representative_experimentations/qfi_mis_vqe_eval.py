#!/usr/bin/env python3
"""QFITrustRegion vs. COBYLA on MIS, using a native-gate VQE ansatz (not QAOA).

Why this script exists separately from run_mis_sweep.py: that sweep's
"HGLE+QFI-TrustRegion" method (and every other method) is driven through
common.py::run_method's single hardcoded QAOAAnsatz. QFITrustRegion's
per-axis 3-probe sinusoid model is structurally incompatible with QAOA's
shared mixer/cost angles (see this directory's README, "QFI trust-region
robustness verdict") -- every QAOA run flags axis_model_mismatch=True and
contributes nothing to a real comparison. This script instead pairs
QFITrustRegion with a one-RY-per-qubit ansatz (one native rotation gate per
parameter, no shared angles -- exactly the model class the per-axis fit is
exact for) so the comparison actually has something to say.

Design, following notebook 01's already-established pattern for this same
optimizer:
- rank_fraction=1.0 + DirectCompression (no lossy compression) isolates
  QFITrustRegion's own convergence from the separate compression-strategy
  question (LeverageCompression's rho-bias, covered elsewhere in this repo).
- check_axis_model=True is NOT used on the noisy HGLESampler run: spot-
  checking this exact ansatz (see git history / session notes) showed it
  raises AxisModelMismatchError with small residuals (0.001-0.05) purely
  from HGLESampler's sampling/reconstruction noise, even though the same
  ansatz passes the check cleanly (residual ~0) on an exact statevector
  objective. The check's fixed 1e-6 tolerance assumes no sampling noise, so
  it is exercised once here on the exact objective (main()'s validation
  step) rather than asserted on every noisy run.

Metrics reported per (graph_type, n_qubits, seed): best independent-set
size found (sampled from the optimized ansatz, scored via
MISSystem.is_independent_set/set_size), approximation ratio against the
brute-forced true MIS size, and circuit-evaluation count -- mirroring
seed_robustness.py's mean+/-std-across-seeds convention rather than a
single-seed anecdote.

A third method arm, "HGLE+QFI-TrustRegion+GP (VQE)", additionally turns on
QFIConfig's gp_surrogate axis-probe reuse (warm-start + exact
nearest-neighbor lookup, see this session's qfi_gp_axis_probe_reuse memory)
to validate that feature's synthetic-quadratic-measured savings generalize
to a real, noisy MIS Hamiltonian evaluated through HGLESampler. Uses the
same x0/seed/backend as the plain QFI-TrustRegion arm so any evaluation
delta reflects the GP feature alone, not seed noise.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from scipy.optimize import minimize as scipy_minimize

from qiskit_addon_hgle import AxisModelMismatchError, HGLEConfig, HGLESampler
from qiskit_addon_hgle.qfi_trust_region import QFIConfig, QFITrustRegion
from qiskit_addon_hgle.strategies import DirectCompression

from common import (
    BenchmarkResult,
    GRAPH_TYPES,
    brute_force_mis_size,
    build_system,
    find_instance_path,
    parse_instance_file,
    save_results,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
INSTANCE_SIZES = [10, 12, 16]
SEEDS = [1, 2, 3, 7, 42]
SHOTS = 2048
QFI_MAX_ITERATIONS = 30
COBYLA_MAXITER = 100
# None = refit every axis every iteration (original algorithm). Set to a
# fraction of n_qubits (e.g. 1/3) to trade per-iteration cost for extra
# iterations via QFIConfig.axes_per_iteration -- see README for the
# measured effect of this trade on this same instance set.
AXES_PER_ITERATION_FRACTION: float | None = None
# GP-surrogate axis-probe reuse settings for the "+GP" method arm -- see
# QFIConfig's gp_* fields and this session's memory (qfi_gp_axis_probe_reuse)
# for the synthetic-quadratic validation this repeats on a real Hamiltonian.
GP_MIN_POINTS = 8
GP_POOL_BUDGET = 40
GP_WARMSTART_POINTS = 0
GP_AXIS_PROBE_MAX_DIST = 0.3


def build_vqe_ansatz(n_qubits: int) -> QuantumCircuit:
    """One native RY per qubit -- no shared parameters, the model class
    QFITrustRegion's fixed 3-probe sinusoid fit is exact for."""
    thetas = [Parameter(f"t{i}") for i in range(n_qubits)]
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(thetas[i], i)
    return qc


def validate_axis_model(ansatz: QuantumCircuit, cost_op) -> None:
    """Confirm the ansatz is structurally compatible with QFITrustRegion on
    an EXACT (statevector) objective, where check_axis_model's tight
    tolerance is meaningful (see module docstring for why it is not used on
    the noisy HGLESampler runs below)."""

    def exact_energy(params):
        sv = Statevector(ansatz.assign_parameters(params))
        return float(sv.expectation_value(cost_op).real)

    config = QFIConfig(max_iterations=5, qfi_method="manual_overlap", check_axis_model=True)
    opt = QFITrustRegion(exact_energy, n_params=ansatz.num_parameters, config=config, ansatz=ansatz)
    rng = np.random.default_rng(0)
    x0 = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    opt.minimize(x0)  # raises AxisModelMismatchError if the ansatz is incompatible


def sample_best_independent_set(sampler, ansatz, system, params, shots) -> tuple[int, float]:
    measured = ansatz.assign_parameters(params).copy()
    measured.measure_all()
    job = sampler.run([(measured,)], shots=shots)
    counts = job.result()[0].data.meas.get_counts()

    total = sum(counts.values())
    best_value = 0
    weighted_sum = 0.0
    for bitstring, count in counts.items():
        if not system.is_independent_set(bitstring):
            continue
        value = system.set_size(bitstring)
        best_value = max(best_value, value)
        weighted_sum += value * count
    mean_value = weighted_sum / total if total else 0.0
    return best_value, mean_value


def run_instance(
    graph_type: str, n_qubits: int, edges: list[tuple[int, int]], optimal_value: int | None
) -> list[BenchmarkResult]:
    system = build_system("mis", n_qubits, [(i, j, 1.0) for i, j in edges])
    cost_op = system.get_hamiltonian()
    ansatz = build_vqe_ansatz(n_qubits)

    results: list[BenchmarkResult] = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        x0 = rng.uniform(-np.pi, np.pi, n_qubits)
        backend = AerSimulator(method="statevector")

        for method in [
            "HGLE+QFI-TrustRegion (VQE)",
            "HGLE+QFI-TrustRegion+GP (VQE)",
            "COBYLA (VQE)",
        ]:
            t0 = time.time()
            sampler = AerSampler.from_backend(backend, default_shots=SHOTS, seed=seed)
            hgle_sampler = HGLESampler(
                sampler, ansatz, cost_op,
                config=HGLEConfig(n_samples=SHOTS, rank_fraction=1.0),
                strategy=DirectCompression(),
            )
            axis_model_mismatch = False

            if method in ("HGLE+QFI-TrustRegion (VQE)", "HGLE+QFI-TrustRegion+GP (VQE)"):
                axes_per_iteration = (
                    max(1, round(n_qubits * AXES_PER_ITERATION_FRACTION))
                    if AXES_PER_ITERATION_FRACTION is not None
                    else None
                )
                use_gp = method == "HGLE+QFI-TrustRegion+GP (VQE)"
                qfi_config = QFIConfig(
                    max_iterations=QFI_MAX_ITERATIONS,
                    qfi_method="manual_overlap",
                    axes_per_iteration=axes_per_iteration,
                    gp_surrogate=use_gp,
                    gp_min_points=GP_MIN_POINTS,
                    gp_pool_budget=GP_POOL_BUDGET,
                    gp_warmstart_points=GP_WARMSTART_POINTS,
                    gp_axis_probe_max_dist=GP_AXIS_PROBE_MAX_DIST if use_gp else 0.0,
                    gp_seed=seed if use_gp else None,
                )
                qfi_opt = QFITrustRegion(hgle_sampler, n_params=n_qubits, config=qfi_config)
                try:
                    result = qfi_opt.minimize(x0.copy(), track_history=True)
                    optimal_params = result.optimal_params
                except AxisModelMismatchError:
                    optimal_params = x0
                    axis_model_mismatch = True
            else:
                res = scipy_minimize(
                    hgle_sampler, x0.copy(), method="COBYLA",
                    options={"maxiter": COBYLA_MAXITER, "tol": 1e-6},
                )
                optimal_params = res.x

            best_value, mean_value = sample_best_independent_set(
                sampler, ansatz, system, optimal_params, shots=SHOTS
            )
            duration = time.time() - t0

            results.append(
                BenchmarkResult(
                    method=method,
                    problem="mis",
                    graph_type=graph_type,
                    instance=f"{graph_type}_{n_qubits}q_vqe",
                    n_qubits=n_qubits,
                    depth=0,
                    best_ar=min(best_value / optimal_value, 1.0) * 100 if optimal_value else 0.0,
                    mean_ar=min(mean_value / optimal_value, 1.0) * 100 if optimal_value else 0.0,
                    best_value=best_value,
                    mean_value=mean_value,
                    optimal_value=optimal_value or 0.0,
                    n_circuit_evals=hgle_sampler.eval_count,
                    energy_history=[float(e) for e in hgle_sampler.energy_history],
                    duration=duration,
                    seed=seed,
                    axis_model_mismatch=axis_model_mismatch,
                )
            )

    return results


def summarize(results: list[BenchmarkResult]) -> None:
    print("\n=== Summary (mean +/- std across seeds, per method/instance) ===")
    instances = sorted({(r.graph_type, r.n_qubits) for r in results})
    methods = sorted({r.method for r in results})
    for graph_type, n_qubits in instances:
        print(f"\n{graph_type} n={n_qubits}:")
        for method in methods:
            subset = [r for r in results if r.method == method and r.graph_type == graph_type and r.n_qubits == n_qubits]
            if not subset:
                continue
            ars = np.array([r.best_ar for r in subset])
            evals = np.array([r.n_circuit_evals for r in subset])
            mismatches = sum(1 for r in subset if r.axis_model_mismatch)
            print(
                f"  {method:28s} | best_AR={ars.mean():5.1f}% +/- {ars.std():.1f}% | "
                f"evals={evals.mean():.0f} +/- {evals.std():.0f} | mismatch={mismatches}/{len(subset)}"
            )


def main() -> list[BenchmarkResult]:
    print("Validating axis-model compatibility on an exact objective (n_qubits=6, synthetic)...")
    validate_axis_model(build_vqe_ansatz(6), build_system("mis", 6, [(0, 1, 1.0), (1, 2, 1.0)]).get_hamiltonian())
    print("OK: one-RY-per-qubit ansatz is structurally compatible with QFITrustRegion.\n")

    all_results: list[BenchmarkResult] = []
    for n_qubits in INSTANCE_SIZES:
        for graph_type, variant in GRAPH_TYPES.items():
            try:
                inst_path = find_instance_path(graph_type, n_qubits, variant)
            except FileNotFoundError as e:
                print(f"SKIP ({graph_type}, {n_qubits}q): {e}")
                continue

            actual_n, edges3 = parse_instance_file(inst_path)
            edges = [(i, j) for i, j, _ in edges3]
            optimal_value = brute_force_mis_size(actual_n, edges3)
            print(f"=== {graph_type} n={actual_n} ({inst_path.name}), brute-force MIS={optimal_value} ===")

            instance_results = run_instance(graph_type, actual_n, edges, optimal_value)
            all_results.extend(instance_results)

    summarize(all_results)

    out_file = save_results(all_results, RESULTS_DIR, "qfi_mis_vqe_eval")
    print(f"\nSaved {len(all_results)} results to {out_file}")
    return all_results


if __name__ == "__main__":
    main()
