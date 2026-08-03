#!/usr/bin/env python3
"""
Run QAOA (optionally HGLE-optimized) on a graph given in DIMACS format.

Supports two problem types on the same DIMACS edge list:
- maxcut: standard MaxCut.
- mis: Maximum Independent Set (DIMACS edges are read as the conflict graph
  — an edge means the two vertices cannot both be selected).

DIMACS edge-list format (the common MaxCut/graph benchmark convention):
    c  this is a comment
    p edge <n_vertices> <n_edges>
    e <u> <v> [weight]

Vertices are 1-indexed in the file and converted to 0-indexed qubits. An
edge line with no weight is treated as unit weight (weights are ignored
for --problem mis).

Simulator choices (--simulator):
    statevector           Exact statevector simulation via StatevectorSampler.
    aer_statevector        AerSimulator, method="statevector".
    matrix_product_state  AerSimulator, method="matrix_product_state"
                           (approximate; supports --bond-dimension for
                           large qubit counts).

HGLE can be disabled entirely with --no-hgle to run a plain sample-mean
QAOA baseline (no compression) for comparison.

--optimizer multi_fidelity runs AdaptiveMultiFidelityCompression, which
affinely combines SVD/Parity-Basis/Direct energy estimators with weights
that adapt over the optimization (exploration -> exploitation). This is a
compression *strategy*, not one of HGLE's built-in optimizers, so it is
driven by a separate inner optimizer chosen via --mf-inner-optimizer
("dfo" for DFOTrustRegion, "spsa" for qiskit_algorithms.optimizers.SPSA, or
a scipy method name such as "COBYLA"). Tune it further with
--mf-initial-weights and --mf-svd-rank-fraction.

Ansatz choices (--ansatz):
    qaoa             QAOAAnsatz built from the problem's cost Hamiltonian
                      (default).
    efficient_su2    Hardware-efficient EfficientSU2, built from n_qubits
                      alone (problem-agnostic).
    real_amplitudes  RealAmplitudes (RY + CX only), also problem-agnostic.
    two_local        TwoLocal with configurable rotation/entanglement
                      blocks (--rotation-blocks, --entanglement-blocks,
                      --entanglement).

HGLE's energy estimation only depends on measurement outcomes via the
problem's feature map, not on ansatz structure, so any of the above works
with HGLE on or off.

--warmstart biases the ansatz's initial state toward a classical approximate
solution, computed via a cheap greedy heuristic (local-search cut for
maxcut, min-degree independent set for mis). For --ansatz qaoa, this pairs
the biased state with a matching mixer Hamiltonian (full Egger et al. 2021
warm-start QAOA, satisfying the annealing-condition ground-state property).
For the other ansätze (no mixer concept), it just prepends a biased RY
layer ahead of the chosen ansatz -- a simpler "biased starting point" with
no annealing-condition guarantee. Tune the bias strength with
--warmstart-epsilon.

A live single-line progress bar tracks sampler evaluations during
optimization (based on an estimated budget, since exact evaluation counts
vary by optimizer); disable it with --no-progress.

Usage:
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --problem maxcut
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --problem mis \\
        --simulator matrix_product_state --bond-dimension 64
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --optimizer crvg
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --optimizer spsa
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --no-hgle --optimizer COBYLA
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs --ansatz efficient_su2
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \\
        --optimizer multi_fidelity --mf-inner-optimizer dfo
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \\
        --optimizer multi_fidelity --mf-inner-optimizer spsa
    uv run python examples/scripts/run_dimacs_graph.py graph.dimacs \\
        --warmstart --warmstart-epsilon 0.25
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from _utils import (
    bias_initial_state,
    classical_relaxation_maxcut,
    classical_relaxation_mis,
    create_efficient_su2,
    create_qaoa_ansatz,
    create_real_amplitudes,
    create_two_local,
    create_warmstart_qaoa_ansatz,
)

from qiskit_addon_hgle import HGLE, HGLEConfig
from qiskit_addon_hgle.systems.base import SystemDefinition
from qiskit_addon_hgle.systems.maxcut import MaxCutSystem
from qiskit_addon_hgle.systems.mis import MISSystem


def read_dimacs_graph(path: str) -> tuple[int, list[tuple[int, int, float]]]:
    """Parse a DIMACS edge-list graph file.

    Args:
        path: Path to a DIMACS-format file (``c`` comments, one ``p edge N M``
            problem line, and ``e u v [weight]`` edge lines, 1-indexed).

    Returns:
        Tuple of (n_vertices, edges) with edges as 0-indexed
        ``(u, v, weight)`` triples.
    """
    n_vertices = None
    edges: list[tuple[int, int, float]] = []

    with open(path) as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("c"):
                continue
            tokens = line.split()
            if tokens[0] == "p":
                if len(tokens) < 3:
                    raise ValueError(f"{path}:{lineno}: malformed problem line: {line!r}")
                n_vertices = int(tokens[2])
            elif tokens[0] == "e":
                if len(tokens) < 3:
                    raise ValueError(f"{path}:{lineno}: malformed edge line: {line!r}")
                u, v = int(tokens[1]), int(tokens[2])
                weight = float(tokens[3]) if len(tokens) > 3 else 1.0
                edges.append((u - 1, v - 1, weight))
            # Other DIMACS line types (n, x, ...) are ignored.

    if n_vertices is None:
        raise ValueError(f"{path}: missing 'p edge <n> <m>' problem line")

    for u, v, _ in edges:
        if not (0 <= u < n_vertices) or not (0 <= v < n_vertices):
            raise ValueError(
                f"{path}: edge ({u + 1}, {v + 1}) references a vertex outside 1..{n_vertices}"
            )

    return n_vertices, edges


def build_system(
    problem: str,
    n_vertices: int,
    edges: list[tuple[int, int, float]],
    mis_penalty: float,
) -> SystemDefinition:
    """Build the problem's SystemDefinition from a parsed DIMACS graph.

    Args:
        problem: "maxcut" or "mis".
        n_vertices: Number of vertices/qubits.
        edges: 0-indexed weighted edges as parsed by `read_dimacs_graph`.
        mis_penalty: Penalty coefficient for MIS (ignored for maxcut).

    Returns:
        A `MaxCutSystem` or `MISSystem` instance.
    """
    if problem == "maxcut":
        return MaxCutSystem(n_vertices, edges)
    if problem == "mis":
        # MIS is unweighted; drop DIMACS edge weights (conflict graph only).
        unweighted_edges = [(u, v) for u, v, _ in edges]
        return MISSystem(n_vertices, unweighted_edges, penalty=mis_penalty)
    raise ValueError(f"Unknown problem type: {problem!r}. Choose 'maxcut' or 'mis'.")


def build_ansatz(
    ansatz_type: str,
    cost_op,
    n_qubits: int,
    reps: int,
    rotation_blocks: list[str],
    entanglement_blocks: list[str],
    entanglement: str,
    warmstart: bool = False,
    warmstart_classical_solution=None,
    warmstart_epsilon: float = 0.25,
):
    """Construct the requested ansatz circuit.

    Args:
        ansatz_type: "qaoa", "efficient_su2", "real_amplitudes", or "two_local".
        cost_op: Problem cost Hamiltonian, used only by "qaoa".
        n_qubits: Number of qubits, used by the problem-agnostic ansätze.
        reps: Circuit depth/repetitions.
        rotation_blocks: Rotation gate names for "two_local" (e.g. ["ry"]).
        entanglement_blocks: Entanglement gate names for "two_local" (e.g. ["cx"]).
        entanglement: Entanglement pattern for "two_local" (e.g. "linear").
        warmstart: If True, bias the ansatz's initial state toward
            warmstart_classical_solution. For "qaoa", this pairs the biased
            state with a matching mixer Hamiltonian (Egger et al. warm-start
            QAOA, satisfying the annealing-condition ground-state property).
            For "efficient_su2"/"real_amplitudes"/"two_local", there is no
            mixer concept, so this instead just prepends a biased RY layer
            ahead of the chosen ansatz (a simpler "biased starting point"
            warm-start with no annealing-condition guarantee).
        warmstart_classical_solution: Per-qubit {0, 1} classical approximate
            solution, required when warmstart is True.
        warmstart_epsilon: Bias strength passed to create_warmstart_qaoa_ansatz
            or bias_initial_state.

    Returns:
        A parameterized QuantumCircuit.
    """
    if ansatz_type == "qaoa":
        if warmstart:
            return create_warmstart_qaoa_ansatz(
                cost_op, warmstart_classical_solution, reps=reps, epsilon=warmstart_epsilon
            )
        return create_qaoa_ansatz(cost_op, reps=reps)
    if ansatz_type == "efficient_su2":
        ansatz = create_efficient_su2(n_qubits, reps=reps)
        return bias_initial_state(ansatz, warmstart_classical_solution, warmstart_epsilon) if warmstart else ansatz
    if ansatz_type == "real_amplitudes":
        ansatz = create_real_amplitudes(n_qubits, reps=reps)
        return bias_initial_state(ansatz, warmstart_classical_solution, warmstart_epsilon) if warmstart else ansatz
    if ansatz_type == "two_local":
        ansatz = create_two_local(n_qubits, rotation_blocks, entanglement_blocks, entanglement, reps=reps)
        return bias_initial_state(ansatz, warmstart_classical_solution, warmstart_epsilon) if warmstart else ansatz
    raise ValueError(
        f"Unknown ansatz: {ansatz_type!r}. Choose 'qaoa', 'efficient_su2', "
        "'real_amplitudes', or 'two_local'."
    )


def build_sampler(simulator: str, shots: int, seed: int | None, bond_dimension: int | None):
    """Construct the requested sampler primitive.

    Args:
        simulator: "statevector" (exact, no shot noise, no shots argument),
            "aer_statevector" (AerSimulator, method="statevector"), or
            "matrix_product_state" (AerSimulator MPS method).
        shots: Default shots per evaluation (ignored for "statevector").
        seed: Optional seed for the sampler's RNG.
        bond_dimension: MPS bond dimension. Only valid with
            simulator="matrix_product_state".

    Returns:
        A `BaseSamplerV2`-compatible sampler instance.
    """
    if bond_dimension is not None and simulator != "matrix_product_state":
        raise ValueError("--bond-dimension is only valid with --simulator matrix_product_state")

    if simulator == "statevector":
        from qiskit.primitives import StatevectorSampler

        return StatevectorSampler(seed=seed)

    if simulator in ("aer_statevector", "matrix_product_state"):
        try:
            from qiskit_aer import AerSimulator
            from qiskit_aer.primitives import SamplerV2 as AerSampler
        except ImportError as exc:
            raise ImportError(
                "The 'aer_statevector' and 'matrix_product_state' simulators require "
                "qiskit-aer. Install with: uv sync --extra aer  "
                "(or: pip install qiskit-addon-hgle[aer])"
            ) from exc

        if simulator == "matrix_product_state":
            backend = AerSimulator(
                method="matrix_product_state",
                matrix_product_state_max_bond_dimension=bond_dimension or 64,
            )
        else:
            backend = AerSimulator(method="statevector")

        return AerSampler.from_backend(backend, default_shots=shots, seed=seed)

    raise ValueError(
        f"Unknown simulator: {simulator!r}. Choose 'statevector', 'aer_statevector', "
        "or 'matrix_product_state'."
    )


class ProgressBar:
    """Minimal single-line progress bar driven by sampler evaluations.

    Wraps a sampler's ``.run`` method to tick once per call, since every
    optimizer path (scipy, adaptive, trust-region, crvg) ultimately drives
    the optimization loop through sampler evaluations. The total is a
    rough budget (``maxiter`` scaled by evaluations-per-iteration for the
    chosen optimizer), so the bar may finish early or hit "100%+" rather
    than lining up exactly with the true evaluation count.
    """

    def __init__(self, total: int, width: int = 30):
        self.total = max(total, 1)
        self.width = width
        self.count = 0
        self._last_len = 0

    def wrap_sampler(self, sampler):
        original_run = sampler.run

        def run_and_tick(*args, **kwargs):
            result = original_run(*args, **kwargs)
            self.tick()
            return result

        sampler.run = run_and_tick
        return sampler

    def tick(self) -> None:
        self.count += 1
        fraction = min(self.count / self.total, 1.0)
        filled = int(self.width * fraction)
        bar = "#" * filled + "-" * (self.width - filled)
        line = f"[{bar}] {self.count}/{self.total} evals"
        pad = max(self._last_len - len(line), 0)
        print(f"\r{line}{' ' * pad}", end="", flush=True)
        self._last_len = len(line)

    def close(self) -> None:
        print()


class SampleMeanObjective:
    """Plain sample-mean QAOA energy estimator (no HGLE compression).

    Used as the --no-hgle baseline: evaluates the cost Hamiltonian's energy
    directly from measurement counts, with no leverage-score compression.
    """

    def __init__(self, sampler, ansatz, system: SystemDefinition, n_samples: int):
        self.sampler = sampler
        self.ansatz = ansatz
        self.system = system
        self.n_samples = n_samples
        self.eval_count = 0
        self.energy_history: list[float] = []

        self.circuit = ansatz.copy()
        if not self.circuit.cregs:
            self.circuit.measure_all()

    def _extract_counts(self, pub_result):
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

    def __call__(self, params: np.ndarray) -> float:
        self.eval_count += 1
        job = self.sampler.run([(self.circuit, params)], shots=self.n_samples)
        result = job.result()[0]
        counts = self._extract_counts(result)

        total = sum(counts.values())
        energy = 0.0
        for bitstring, count in counts.items():
            energy += (count / total) * self.system.compute_energy(bitstring)

        self.energy_history.append(energy)
        return energy


class MultiFidelityObjective:
    """Wraps an HGLESampler + AdaptiveMultiFidelityCompression strategy.

    AdaptiveMultiFidelityCompression needs iteration/budget context to
    transition its SVD/Parity-Basis/Direct weights from exploration to
    exploitation, but that context isn't supplied by HGLESampler.evaluate()
    itself. This wrapper calls strategy.set_context(...) before every
    evaluation so an external optimizer (DFO or scipy) can drive it exactly
    like any other objective.
    """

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
    def kappa_history(self) -> list[float]:
        return self.hgle_sampler.kappa_history


def _extract_counts(pub_result):
    """Extract measurement counts from a single sampler PUB result."""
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


def sample_solution_set(
    sampler,
    circuit,
    system: SystemDefinition,
    problem: str,
    shots: int,
) -> dict:
    """Sample the optimized circuit and summarize the resulting solution set.

    Args:
        sampler: Sampler primitive to draw final measurement samples from.
        circuit: Ansatz circuit with optimal parameters already bound (no
            free parameters left) and measurements included.
        system: The problem's SystemDefinition.
        problem: "maxcut" or "mis".
        shots: Number of samples to draw.

    Returns:
        Dict with "best_value", "best_bitstring", "mean", "variance", and
        "n_valid" (number of samples contributing to the statistics; for
        "mis" this excludes samples that violate the independent-set
        constraint, for "maxcut" it equals the total shot count).
    """
    measured = circuit.copy()
    if not measured.cregs:
        measured.measure_all()

    job = sampler.run([(measured,)], shots=shots)
    counts = _extract_counts(job.result()[0])

    values: list[float] = []
    weights: list[int] = []
    best_value = None
    best_bitstring = None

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
            best_bitstring = bitstring

    n_valid = sum(weights)
    if n_valid == 0:
        return {
            "best_value": None,
            "best_bitstring": None,
            "mean": None,
            "variance": None,
            "n_valid": 0,
            "n_total": sum(counts.values()),
        }

    values_arr = np.asarray(values, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    mean = float(np.average(values_arr, weights=weights_arr))
    variance = float(np.average((values_arr - mean) ** 2, weights=weights_arr))

    return {
        "best_value": best_value,
        "best_bitstring": best_bitstring,
        "mean": mean,
        "variance": variance,
        "n_valid": n_valid,
        "n_total": sum(counts.values()),
    }


def brute_force_optimum(system: SystemDefinition, problem: str, n_vertices: int):
    """Brute-force the optimal solution for small instances (<=20 vertices).

    Returns:
        Tuple of (objective_value, bitstring) where objective_value is the
        max cut weight (maxcut) or max independent-set size (mis).
    """
    best_value = -np.inf
    best_bitstring = None

    for i in range(2**n_vertices):
        bitstring = format(i, f"0{n_vertices}b")
        if problem == "maxcut":
            value = system.cut_value(bitstring)
        else:
            if not system.is_independent_set(bitstring):
                continue
            value = system.set_size(bitstring)

        if value > best_value:
            best_value = value
            best_bitstring = bitstring

    return best_value, best_bitstring


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QAOA (optionally HGLE-optimized) MaxCut/MIS on a DIMACS-format graph.",
    )
    parser.add_argument("graph", type=Path, help="Path to a DIMACS edge-list graph file.")
    parser.add_argument(
        "--problem",
        choices=["maxcut", "mis"],
        default="maxcut",
        help="Problem type. For 'mis', DIMACS edges are the conflict graph (default: maxcut).",
    )
    parser.add_argument(
        "--mis-penalty",
        type=float,
        default=2.0,
        help="Penalty coefficient for MIS's edge-conflict term (default: 2.0).",
    )
    parser.add_argument(
        "--simulator",
        choices=["statevector", "aer_statevector", "matrix_product_state"],
        default="statevector",
        help="Sampler backend to run circuits on (default: statevector).",
    )
    parser.add_argument(
        "--bond-dimension",
        type=int,
        default=None,
        help="MPS max bond dimension. Only valid with "
        "--simulator matrix_product_state (default: 64).",
    )
    parser.add_argument(
        "--no-hgle",
        action="store_true",
        help="Disable HGLE compression and run a plain sample-mean QAOA baseline. "
        "Only 'spsa', 'crvg', or a scipy optimizer method (e.g. COBYLA) are "
        "valid in this mode.",
    )
    parser.add_argument(
        "--optimizer",
        default="adaptive",
        help="Optimizer: 'adaptive', 'trust-region', 'crvg', 'spsa' "
        "(qiskit_algorithms.optimizers.SPSA), 'multi_fidelity' "
        "(AdaptiveMultiFidelityCompression, driven by --mf-inner-optimizer), "
        "or a scipy method name such as 'COBYLA' (default: adaptive). With "
        "--no-hgle, must be 'spsa', 'crvg', or a scipy method name.",
    )
    parser.add_argument(
        "--mf-inner-optimizer",
        default="dfo",
        help="Optimizer driving --optimizer multi_fidelity: 'dfo' "
        "(DFOTrustRegion, default), 'spsa' (qiskit_algorithms.optimizers.SPSA), "
        "or a scipy method name (e.g. 'COBYLA'). "
        "Ignored unless --optimizer multi_fidelity.",
    )
    parser.add_argument(
        "--mf-initial-weights",
        type=float,
        nargs=3,
        default=[0.5, 0.3, 0.2],
        metavar=("ALPHA_SVD", "ALPHA_PB", "ALPHA_DIRECT"),
        help="Initial (SVD, Parity-Basis, Direct) weights for multi_fidelity "
        "(default: 0.5 0.3 0.2). Ignored unless --optimizer multi_fidelity.",
    )
    parser.add_argument(
        "--mf-svd-rank-fraction",
        type=float,
        default=0.8,
        help="Fraction of Hamiltonian terms kept as the SVD rank within "
        "multi_fidelity's affine combination (default: 0.8). Ignored unless "
        "--optimizer multi_fidelity.",
    )
    parser.add_argument(
        "--ansatz",
        choices=["qaoa", "efficient_su2", "real_amplitudes", "two_local"],
        default="qaoa",
        help="Ansatz circuit. 'qaoa' is built from the cost Hamiltonian; the "
        "others are problem-agnostic, built from n_qubits alone (default: qaoa).",
    )
    parser.add_argument(
        "--rotation-blocks",
        nargs="+",
        default=["ry"],
        help="Rotation gate name(s) for --ansatz two_local (default: ry).",
    )
    parser.add_argument(
        "--entanglement-blocks",
        nargs="+",
        default=["cx"],
        help="Entanglement gate name(s) for --ansatz two_local (default: cx).",
    )
    parser.add_argument(
        "--entanglement",
        default="linear",
        help="Entanglement pattern for --ansatz two_local, e.g. 'linear', "
        "'full', 'circular' (default: linear).",
    )
    parser.add_argument(
        "--warmstart",
        action="store_true",
        help="Bias the ansatz's initial state toward a classical approximate "
        "solution (greedy local-search cut for maxcut, greedy min-degree "
        "independent set for mis). With --ansatz qaoa, this is full "
        "warm-start QAOA (Egger et al. 2021): the biased state is paired "
        "with a matching mixer Hamiltonian, replacing the uniform "
        "superposition and X-mixer. With efficient_su2/real_amplitudes/"
        "two_local (no mixer concept), it instead just prepends a biased "
        "RY layer ahead of the chosen ansatz.",
    )
    parser.add_argument(
        "--warmstart-epsilon",
        type=float,
        default=0.25,
        help="Warm-start bias strength in [0, 0.5]. 0 biases the initial "
        "state fully toward the classical solution; 0.5 recovers the "
        "unbiased ansatz (default: 0.25). Ignored unless "
        "--warmstart.",
    )
    parser.add_argument(
        "--reps", type=int, default=2, help="Circuit depth/repetitions p (default: 2)."
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=1024,
        help="Shots per circuit evaluation (default: 1024).",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=200,
        help="Maximum optimizer iterations (default: 200).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the live progress bar during optimization.",
    )
    return parser.parse_args(argv)


# Rough per-iteration sampler-evaluation multipliers, used only to size the
# progress bar's total budget (evaluation counts vary by optimizer and are
# not known in advance). Gradient-based/CRVG methods take several
# evaluations per reported "iteration"; the bar is an estimate, not exact.
_EVALS_PER_ITER = {
    "L-BFGS-B": 3,
    "BFGS": 3,
    "CG": 3,
    "SLSQP": 3,
    "TNC": 3,
    "crvg": 4,
    "trust-region": 4,
    "adaptive": 2,
    "spsa": 2,
    "multi_fidelity": 3,
}

# SPSA.minimize() auto-calibrates its learning rate/perturbation (since we
# don't pass explicit values), which costs a fixed 50 extra evaluations
# up front (25 steps x 2 evals each in SPSA.calibrate), on top of the ~2
# evals/iteration main loop below.
_SPSA_CALIBRATION_EVALS = 50


def estimate_progress_total(optimizer: str, maxiter: int, inner_optimizer: str | None = None) -> int:
    """Estimate a progress-bar budget (total sampler evaluations) for an optimizer."""
    total = maxiter * _EVALS_PER_ITER.get(optimizer, 1)
    if optimizer == "spsa" or inner_optimizer == "spsa":
        total += _SPSA_CALIBRATION_EVALS
    return total


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.no_hgle and args.optimizer in ("adaptive", "trust-region", "multi_fidelity"):
        raise ValueError(
            f"--optimizer {args.optimizer!r} requires HGLE; pass 'spsa', 'crvg', or a "
            "scipy method name (e.g. COBYLA) together with --no-hgle, or drop --no-hgle."
        )

    n_vertices, edges = read_dimacs_graph(str(args.graph))
    print(f"Loaded {args.graph}: {n_vertices} vertices, {len(edges)} edges")

    system = build_system(args.problem, n_vertices, edges, args.mis_penalty)
    cost_op = system.get_hamiltonian()

    warmstart_solution = None
    if args.warmstart:
        if args.problem == "maxcut":
            warmstart_solution = classical_relaxation_maxcut(n_vertices, edges, seed=args.seed or 0)
            classical_bitstring = "".join(str(int(b)) for b in warmstart_solution)[::-1]
            classical_value = system.cut_value(classical_bitstring)
            print(f"Warm-start classical relaxation (greedy local search): cut value = {classical_value}")
        else:
            unweighted_edges = [(u, v) for u, v, _ in edges]
            warmstart_solution = classical_relaxation_mis(n_vertices, unweighted_edges)
            classical_bitstring = "".join(str(int(b)) for b in warmstart_solution)[::-1]
            classical_size = system.set_size(classical_bitstring)
            print(f"Warm-start classical relaxation (greedy min-degree): independent set size = {classical_size}")

    ansatz = build_ansatz(
        args.ansatz,
        cost_op,
        n_vertices,
        args.reps,
        args.rotation_blocks,
        args.entanglement_blocks,
        args.entanglement,
        warmstart=args.warmstart,
        warmstart_classical_solution=warmstart_solution,
        warmstart_epsilon=args.warmstart_epsilon,
    )
    if args.simulator in ("aer_statevector", "matrix_product_state"):
        ansatz = ansatz.decompose(reps=3)  # Aer requires a decomposed circuit.

    sampler = build_sampler(args.simulator, args.shots, args.seed, args.bond_dimension)

    if args.seed is not None:
        np.random.seed(args.seed)
    initial_point = np.random.uniform(-np.pi, np.pi, ansatz.num_parameters)

    label = f"problem={args.problem}, ansatz={args.ansatz}, simulator={args.simulator}"
    if args.simulator == "matrix_product_state":
        label += f", bond_dimension={args.bond_dimension or 64}"
    label += f", hgle={'off' if args.no_hgle else 'on'}, optimizer={args.optimizer}"
    print(f"Running QAOA ({label}, reps={args.reps}, shots={args.shots}, maxiter={args.maxiter})...")

    kappa_history: list[float] = []
    selected_regime = None

    progress = None
    if not args.no_progress:
        progress = ProgressBar(
            estimate_progress_total(args.optimizer, args.maxiter, args.mf_inner_optimizer)
        )
        progress.wrap_sampler(sampler)

    start = time.time()
    try:
        if args.no_hgle:
            objective = SampleMeanObjective(sampler, ansatz, system, args.shots)

            if args.optimizer == "spsa":
                from qiskit_algorithms.optimizers import SPSA

                spsa = SPSA(maxiter=args.maxiter)
                opt_result = spsa.minimize(objective, initial_point)
                optimal_value = opt_result.fun
                optimal_point_final = opt_result.x
            elif args.optimizer == "crvg":
                from qiskit_addon_hgle import CRVGConfig, CRVGTrustRegion

                crvg = CRVGTrustRegion(
                    objective,
                    ansatz.num_parameters,
                    config=CRVGConfig(max_iterations=args.maxiter),
                )
                opt_result = crvg.minimize(initial_point, track_history=True)
                optimal_value = opt_result.optimal_value
                optimal_point_final = opt_result.optimal_params
            else:
                from scipy.optimize import minimize

                opt_result = minimize(
                    objective,
                    initial_point,
                    method=args.optimizer,
                    options={"maxiter": args.maxiter},
                )
                optimal_value = opt_result.fun
                optimal_point_final = opt_result.x

            eval_count = objective.eval_count
            optimal_circuit = objective.circuit.assign_parameters(optimal_point_final)
        elif args.optimizer == "multi_fidelity":
            from qiskit_addon_hgle import (
                AdaptiveMultiFidelityCompression,
                AdaptiveMultiFidelityConfig,
                DFOConfig,
                DFOTrustRegion,
                HGLESampler,
            )

            svd_rank = max(int(len(cost_op) * args.mf_svd_rank_fraction), 1)
            initial_weights = tuple(args.mf_initial_weights)
            strategy = AdaptiveMultiFidelityCompression(
                initial_weights=initial_weights,
                svd_rank=svd_rank,
            )
            hgle_config = HGLEConfig(
                n_samples=args.shots,
                multi_fidelity=AdaptiveMultiFidelityConfig(
                    initial_weights=initial_weights,
                    total_budget=args.maxiter,
                    svd_rank=svd_rank,
                ),
            )
            hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=hgle_config, strategy=strategy)
            objective = MultiFidelityObjective(hgle_sampler, strategy, total_budget=args.maxiter)

            if args.mf_inner_optimizer == "dfo":
                dfo = DFOTrustRegion(
                    objective,
                    ansatz.num_parameters,
                    config=DFOConfig(max_iterations=args.maxiter),
                )
                opt_result = dfo.minimize(initial_point)
                optimal_value = opt_result.optimal_value
                optimal_params = opt_result.optimal_params
            elif args.mf_inner_optimizer == "spsa":
                from qiskit_algorithms.optimizers import SPSA

                spsa = SPSA(maxiter=args.maxiter)
                opt_result = spsa.minimize(objective, initial_point)
                optimal_value = opt_result.fun
                optimal_params = opt_result.x
            else:
                from scipy.optimize import minimize

                opt_result = minimize(
                    objective,
                    initial_point,
                    method=args.mf_inner_optimizer,
                    options={"maxiter": args.maxiter},
                )
                optimal_value = opt_result.fun
                optimal_params = opt_result.x

            eval_count = objective.eval_count
            kappa_history = objective.kappa_history or []
            optimal_circuit = ansatz.assign_parameters(optimal_params)
        else:
            hgle = HGLE(
                sampler,
                ansatz,
                optimizer=args.optimizer,
                hgle_config=HGLEConfig(n_samples=args.shots, track_diagnostics=True),
                optimizer_options={"maxiter": args.maxiter},
                initial_point=initial_point,
            )
            result = hgle.compute_minimum_eigenvalue(cost_op)
            optimal_value = result.eigenvalue
            eval_count = result.optimizer_evals
            kappa_history = result.kappa_history or []
            selected_regime = result.selected_regime
            optimal_circuit = result.optimal_circuit
    finally:
        if progress is not None:
            progress.close()
    elapsed = time.time() - start

    best_value = None
    best_bitstring = None
    if n_vertices <= 20:
        best_value, best_bitstring = brute_force_optimum(system, args.problem, n_vertices)

    solution_stats = sample_solution_set(sampler, optimal_circuit, system, args.problem, args.shots)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Energy (eigenvalue):     {optimal_value:.4f}")
    if args.problem == "maxcut":
        print(f"Estimated cut value:     {-optimal_value:.4f}")
    print(f"Optimizer evaluations:   {eval_count}")
    print(f"Wall time:               {elapsed:.2f}s")
    if selected_regime:
        print(f"Selected HGLE regime:    {selected_regime}")
    if kappa_history:
        print(f"Mean kappa_r:            {np.mean(kappa_history):.4f}")

    label = "cut value" if args.problem == "maxcut" else "independent-set size"
    print(f"\nOptimized solution set ({solution_stats['n_total']} samples from final circuit):")
    if args.problem == "mis":
        print(f"  Valid independent sets: {solution_stats['n_valid']}/{solution_stats['n_total']}")
    if solution_stats["n_valid"] == 0:
        print(f"  No valid samples to compute {label} statistics from.")
    else:
        print(f"  Best {label}:          {solution_stats['best_value']:.0f}")
        print(f"  Best bitstring:          {solution_stats['best_bitstring']}")
        print(f"  Mean {label}:          {solution_stats['mean']:.4f}")
        print(f"  Variance:                {solution_stats['variance']:.4f}")

    if best_value is not None:
        if args.problem == "maxcut":
            print(f"\nBrute-force optimal cut: {best_value:.4f}")
            if best_value > 0:
                print(f"Approximation ratio:     {(-optimal_value) / best_value:.4f}")
        else:
            print(f"\nBrute-force optimal MIS size: {best_value:.0f}")


if __name__ == "__main__":
    main()
