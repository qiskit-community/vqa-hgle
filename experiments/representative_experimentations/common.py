"""Shared infrastructure for the representative-experimentations benchmark suite.

Loads QAOA-Parameter-Setting graph instances into MaxCutSystem/MISSystem,
defines the BenchmarkResult schema, and implements the method runners
(Vanilla, HGLE-SVD, HGLE-ParityBasis, HGLE-MultiFidelity, AdaptiveHGLE,
HGLE-MultiFidelity+TrustRegion, HGLE+QFI-TrustRegion) shared by
run_maxcut_sweep.py and run_mis_sweep.py. Mirrors the patterns already
proven in examples/scripts/run_dimacs_graph.py and
examples/multi_fidelity_*_comparison.py.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.adaptive import AdaptiveConfig, AdaptiveHGLE
from qiskit_addon_hgle.strategies import (
    AdaptiveMultiFidelityCompression,
    AdaptiveMultiFidelityConfig,
    AdaptiveRankCompression,
    CachedCompression,
    DirectCompression,
    LeverageCompression,
    ParityBasisCompression,
)
from qiskit_addon_hgle.systems.base import SystemDefinition
from qiskit_addon_hgle.systems.maxcut import MaxCutSystem
from qiskit_addon_hgle.systems.mis import MISSystem

REPO_ROOT = Path(__file__).resolve().parents[3]
INSTANCES_BASE = REPO_ROOT / "QAOA-Parameter-Setting" / "instances"
MINMAX_BASE = REPO_ROOT / "QAOA-Parameter-Setting" / "data" / "minmax_cuts"

INSTANCE_SIZES = [10, 12, 16, 20, 24]
GRAPH_TYPES = {
    "erdos_renyi": "erdosrenyi30percent",
    "random_regular": "random3regular",
}

METHOD_NAMES = [
    "VanillaQAOA",
    "HGLE-SVD",
    "HGLE-ParityBasis",
    "HGLE-AdaptiveRank",
    "HGLE-Direct",
    "HGLE-Cached",
    "HGLE-MultiFidelity",
    "AdaptiveHGLE",
    "HGLE-MultiFidelity+TrustRegion",
    "HGLE+QFI-TrustRegion",
]


@dataclass
class BenchmarkResult:
    method: str
    problem: str
    graph_type: str
    instance: str
    n_qubits: int
    depth: int
    best_ar: float
    mean_ar: float
    best_value: float
    mean_value: float
    optimal_value: float
    n_circuit_evals: int
    energy_history: list[float]
    duration: float
    seed: int
    axis_model_mismatch: bool = False


class TimeBudget:
    """Wall-clock cutoff tracker. Call `.expired()` between runs to bail out early."""

    def __init__(self, budget_seconds: float | None):
        self.budget_seconds = budget_seconds
        self.start = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start

    def remaining(self) -> float | None:
        if self.budget_seconds is None:
            return None
        return self.budget_seconds - self.elapsed()

    def expired(self) -> bool:
        remaining = self.remaining()
        return remaining is not None and remaining <= 0


def parse_instance_file(path: Path) -> tuple[int, list[tuple[int, int, float]]]:
    """Parse a QAOA-Parameter-Setting instance JSON into (n_qubits, edges)."""
    with open(path) as f:
        data = json.load(f)

    edges: list[tuple[int, int, float]] = []
    nodes: set[int] = set()
    for e in data.get("edge list", []):
        if isinstance(e, dict):
            i, j = e["nodes"]
            w = e.get("weight", 1.0)
        else:
            i, j = e[0], e[1]
            w = e[2] if len(e) > 2 else 1.0
        nodes.add(i)
        nodes.add(j)
        edges.append((i, j, float(w)))

    n_qubits = max(nodes) + 1 if nodes else 0
    return n_qubits, edges


def find_instance_path(graph_type: str, n_qubits: int, variant: str) -> Path:
    """Find a QAOA-Parameter-Setting instance file matching graph_type/n_qubits/variant."""
    candidates = sorted(INSTANCES_BASE.glob(f"{graph_type}/000_{n_qubits}nodes_{variant}.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No instance found for graph_type={graph_type!r}, n_qubits={n_qubits}, variant={variant!r}"
        )
    return candidates[0]


def load_optimal_maxcut(path: Path) -> float | None:
    graph_type = path.parent.name
    minmax_path = MINMAX_BASE / graph_type / f"{path.stem}_maxmin_cut.json"
    if minmax_path.exists():
        with open(minmax_path) as f:
            return float(json.load(f)["max_cut"])
    return None


def brute_force_mis_size(n_qubits: int, edges: list[tuple[int, int, float]]) -> int:
    """Brute-force the maximum independent set size for small (<=20 qubit) instances."""
    adjacency = [[False] * n_qubits for _ in range(n_qubits)]
    for i, j, _ in edges:
        adjacency[i][j] = True
        adjacency[j][i] = True

    best = 0
    for mask in range(2**n_qubits):
        bits = [(mask >> k) & 1 for k in range(n_qubits)]
        selected = [k for k in range(n_qubits) if bits[k]]
        if all(not adjacency[a][b] for idx, a in enumerate(selected) for b in selected[idx + 1 :]):
            best = max(best, len(selected))
    return best


def build_system(problem: str, n_qubits: int, edges: list[tuple[int, int, float]]) -> SystemDefinition:
    if problem == "maxcut":
        return MaxCutSystem(n_qubits, edges)
    if problem == "mis":
        unweighted_edges = [(i, j) for i, j, _ in edges]
        return MISSystem(n_qubits, unweighted_edges, penalty=2.0)
    raise ValueError(f"Unknown problem: {problem!r}")


def build_sampler(n_qubits: int, shots: int, seed: int):
    """statevector for <=20 qubits, matrix_product_state above that (matches run_dimacs_graph.py)."""
    if n_qubits <= 20:
        backend = AerSimulator(method="statevector")
    else:
        backend = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=64)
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


def sample_solution_set(sampler, circuit, system: SystemDefinition, problem: str, shots: int) -> dict:
    """Draw final samples and summarize best/mean solution value. Mirrors run_dimacs_graph.py."""
    measured = circuit.copy()
    if not measured.cregs:
        measured.measure_all()

    job = sampler.run([(measured,)], shots=shots)
    counts = _extract_counts(job.result()[0])

    values: list[float] = []
    weights: list[int] = []
    best_value = None

    for bitstring, count in counts.items():
        if problem == "maxcut":
            value = system.cut_value(bitstring)
        else:
            if not system.is_independent_set(bitstring):
                continue
            value = system.set_size(bitstring)

        values.append(value)
        weights.append(count)
        if best_value is None or value > best_value:
            best_value = value

    n_valid = sum(weights)
    if n_valid == 0:
        return {"best_value": 0.0, "mean_value": 0.0, "n_valid": 0}

    values_arr = np.asarray(values, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    mean_value = float(np.average(values_arr, weights=weights_arr))
    return {"best_value": float(best_value), "mean_value": mean_value, "n_valid": n_valid}


class SampleMeanObjective:
    """Plain sample-mean QAOA energy estimator (VanillaQAOA baseline, no HGLE)."""

    def __init__(self, sampler, ansatz, system: SystemDefinition, n_samples: int):
        self.sampler = sampler
        self.n_samples = n_samples
        self.system = system
        self.eval_count = 0
        self.energy_history: list[float] = []
        self.circuit = ansatz.copy()
        if not self.circuit.cregs:
            self.circuit.measure_all()

    def __call__(self, params: np.ndarray) -> float:
        self.eval_count += 1
        job = self.sampler.run([(self.circuit, params)], shots=self.n_samples)
        counts = _extract_counts(job.result()[0])
        total = sum(counts.values())
        energy = sum(
            (count / total) * self.system.compute_energy(bitstring) for bitstring, count in counts.items()
        )
        self.energy_history.append(energy)
        return energy


class MultiFidelityObjective:
    """Wraps HGLESampler + AdaptiveMultiFidelityCompression, driving set_context per eval."""

    def __init__(self, hgle_sampler, strategy, total_budget: int):
        self.hgle_sampler = hgle_sampler
        self.strategy = strategy
        self.total_budget = total_budget
        self.iteration = 0

    def __call__(self, params: np.ndarray) -> float:
        self.strategy.set_context(iteration=self.iteration, total_budget=self.total_budget)
        result = self.hgle_sampler.evaluate(params)
        self.iteration += 1
        return result.energy

    @property
    def eval_count(self) -> int:
        return self.hgle_sampler.eval_count

    @property
    def energy_history(self) -> list[float]:
        return self.hgle_sampler.energy_history


def run_method(
    method: str,
    system: SystemDefinition,
    problem: str,
    n_qubits: int,
    depth: int,
    seed: int,
    shots: int,
    maxiter: int,
    tr_max_iterations: int,
    final_shots: int = 2048,
) -> dict:
    """Run one method on one problem instance. Returns a dict of raw fields for BenchmarkResult."""
    from scipy.optimize import minimize

    cost_op = system.get_hamiltonian()
    sampler = build_sampler(n_qubits, shots, seed)
    ansatz = QAOAAnsatz(cost_op, reps=depth).decompose(reps=3)

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)

    start = time.time()

    if method == "VanillaQAOA":
        objective = SampleMeanObjective(sampler, ansatz, system, shots)
        res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = objective.eval_count
        energy_history = objective.energy_history

    elif method == "HGLE-SVD":
        cfg = HGLEConfig(n_samples=shots, rank_fraction=0.5, tau=1.0)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=LeverageCompression())
        res = minimize(hgle_sampler, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = hgle_sampler.eval_count
        energy_history = hgle_sampler.energy_history

    elif method == "HGLE-ParityBasis":
        cfg = HGLEConfig(n_samples=shots, tau=1.0)
        hgle_sampler = HGLESampler(
            sampler, ansatz, cost_op, config=cfg, strategy=ParityBasisCompression(rank_mode="exact")
        )
        res = minimize(hgle_sampler, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = hgle_sampler.eval_count
        energy_history = hgle_sampler.energy_history

    elif method == "HGLE-AdaptiveRank":
        cfg = HGLEConfig(n_samples=shots, tau=1.0)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=AdaptiveRankCompression())
        res = minimize(hgle_sampler, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = hgle_sampler.eval_count
        energy_history = hgle_sampler.energy_history

    elif method == "HGLE-Direct":
        cfg = HGLEConfig(n_samples=shots, tau=1.0)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=DirectCompression())
        res = minimize(hgle_sampler, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = hgle_sampler.eval_count
        energy_history = hgle_sampler.energy_history

    elif method == "HGLE-Cached":
        cfg = HGLEConfig(n_samples=shots, rank_fraction=0.5, tau=1.0)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=CachedCompression())
        res = minimize(hgle_sampler, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = hgle_sampler.eval_count
        energy_history = hgle_sampler.energy_history

    elif method == "HGLE-MultiFidelity":
        svd_rank = max(int(len(cost_op) * 0.5), 1)
        strategy = AdaptiveMultiFidelityCompression(svd_rank=svd_rank)
        cfg = HGLEConfig(
            n_samples=shots,
            multi_fidelity=AdaptiveMultiFidelityConfig(total_budget=maxiter, svd_rank=svd_rank),
        )
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=strategy)
        objective = MultiFidelityObjective(hgle_sampler, strategy, total_budget=maxiter)
        res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = objective.eval_count
        energy_history = objective.energy_history

    elif method == "AdaptiveHGLE":
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=AdaptiveConfig())
        res = minimize(adaptive, x0, method="COBYLA", options={"maxiter": maxiter})
        optimal_params = res.x
        eval_count = adaptive.eval_count
        energy_history = [entry.energy for entry in adaptive.history]

    elif method == "HGLE-MultiFidelity+TrustRegion":
        from qiskit_addon_hgle.trust_region import HGLETrustRegion, TrustRegionConfig

        svd_rank = max(int(len(cost_op) * 0.5), 1)
        strategy = AdaptiveMultiFidelityCompression(svd_rank=svd_rank)
        cfg = HGLEConfig(
            n_samples=shots,
            multi_fidelity=AdaptiveMultiFidelityConfig(total_budget=tr_max_iterations, svd_rank=svd_rank),
        )
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=strategy)
        objective = MultiFidelityObjective(hgle_sampler, strategy, total_budget=tr_max_iterations)
        tr = HGLETrustRegion(
            objective=objective,
            n_params=ansatz.num_parameters,
            config=TrustRegionConfig(max_iterations=tr_max_iterations),
        )
        tr_res = tr.minimize(x0)
        optimal_params = tr_res.optimal_params
        eval_count = objective.eval_count
        energy_history = objective.energy_history

    elif method == "HGLE+QFI-TrustRegion":
        from qiskit_addon_hgle import AxisModelMismatchError
        from qiskit_addon_hgle.qfi_trust_region import QFIConfig, QFITrustRegion

        cfg = HGLEConfig(n_samples=shots, rank_fraction=0.5, tau=1.0)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=cfg, strategy=LeverageCompression())
        # QAOAAnsatz (even pre-decomposed) triggers a parameter-name collision
        # inside qiskit_algorithms' LinCombQGT preprocessing, so lincomb_qgt
        # (the O(n) default) is unusable here -- verified directly against
        # this ansatz shape. manual_overlap is O(n^2) but QAOA's parameter
        # count is fixed at 2*depth regardless of n_qubits (6 params at
        # depth=3), far below HIGH_DIM_THRESHOLD, so the O(n^2) cost is cheap
        # at every instance size this suite uses.
        #
        # check_axis_model=True is load-bearing here, not a nicety: QAOA's
        # mixer angle (one RX(2*beta) per qubit -> pure 4th harmonic) and
        # cost angle (shared RZZ(gamma) per edge -> pure 2nd harmonic) both
        # have zero fundamental-harmonic content, so QFITrustRegion's
        # exact-sinusoid per-axis model fits an identically-zero gradient
        # at every point and would otherwise silently report false
        # convergence at iteration 0 (see AxisModelMismatchError). Without
        # this check the benchmark would record misleadingly tiny eval
        # counts and mediocre AR as if the optimizer were simply fast, not
        # structurally inapplicable to this ansatz family.
        qfi_cfg = QFIConfig(
            max_iterations=tr_max_iterations,
            qfi_method="manual_overlap",
            check_axis_model=True,
        )
        qfi_optimizer = QFITrustRegion(
            hgle_sampler,
            ansatz.num_parameters,
            qfi_cfg,
            ansatz=ansatz,
            sampler=sampler,
        )
        try:
            tr_res = qfi_optimizer.minimize(x0)
            optimal_params = tr_res.optimal_params
            axis_model_mismatch = False
        except AxisModelMismatchError:
            # Confirmed structural mismatch (see module docstring above):
            # report the initial random point as the "optimum" rather than
            # fabricating a result, and flag it so downstream analysis
            # excludes this method's AR from head-to-head comparisons on
            # QAOA instances instead of silently averaging in a null result.
            optimal_params = x0
            axis_model_mismatch = True
        eval_count = hgle_sampler.eval_count
        energy_history = hgle_sampler.energy_history

    else:
        raise ValueError(f"Unknown method: {method!r}")

    duration = time.time() - start

    optimal_circuit = ansatz.assign_parameters(optimal_params)
    solution_stats = sample_solution_set(sampler, optimal_circuit, system, problem, final_shots)

    return {
        "best_value": solution_stats["best_value"],
        "mean_value": solution_stats["mean_value"],
        "n_circuit_evals": eval_count,
        "energy_history": [float(e) for e in energy_history],
        "duration": duration,
        "axis_model_mismatch": axis_model_mismatch if method == "HGLE+QFI-TrustRegion" else False,
    }


def save_results(results: list[BenchmarkResult], output_dir: Path, prefix: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = output_dir / f"{prefix}_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    return out_file
