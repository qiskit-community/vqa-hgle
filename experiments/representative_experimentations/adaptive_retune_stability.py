#!/usr/bin/env python3
"""Control experiment: does periodic re-tuning of AdaptiveHGLE destabilize
HGLETrustRegion's accept/reject optimization loop, versus AdaptiveHGLE's
current one-shot pilot-based design?

Background. AdaptiveHGLE (qiskit_addon_hgle/adaptive.py) runs a single
HES-diagnostic pilot phase on its first call, picks one HGLEConfig +
CompressionStrategy regime, and freezes it for the rest of the run --
nothing re-tunes automatically unless .reset() is called. There is no
documented rationale in the architecture docs for why this is one-shot
rather than periodic. The mechanistic concern (not yet empirically tested
before this script): HGLETrustRegion's accept/reject rule computes

    rho_k = (f(theta_k) - f(theta_k + d_k)) / (m(0) - m(d_k))

by comparing two evaluations of the *same* objective f. If f's own
definition changes between those two evaluations -- exactly what happens
if AdaptiveHGLE swaps its frozen HGLEConfig/CompressionStrategy mid-run --
the numerator no longer measures "improvement", it partly measures
"regime changed". That can produce a spurious rho_k (falsely accepting a
worse point, or falsely rejecting a better one), and a HES threshold that
sits close to a re-tune boundary could flip regimes repeatedly under
sampling noise, compounding the effect ("chatter").

This script tests that mechanism directly and honestly: it does NOT
modify AdaptiveHGLE's real pilot/regime-selection logic (HES computation,
thresholds, per-regime HGLEConfig/CompressionStrategy choices are all
reused unmodified from qiskit_addon_hgle.adaptive) -- it only changes
*when* AdaptiveHGLE._initialize() is allowed to re-fire, via a thin
subclass that calls .reset() on a fixed evaluation-count interval. Both
arms are then driven through the same real HGLETrustRegion optimizer
(qiskit_addon_hgle/trust_region.py), same instance, same seed, same x0 --
isolating "one-shot vs. periodic re-tune" as the only variable.

Problem set: 5 MaxCut + 5 MIS instances, n_qubits in {10,12,14,16,18},
erdos_renyi(30%) graphs, 3 seeds each. Retune interval: every 10 objective
evaluations (the user-specified "fixed iteration interval").

Metrics captured per run: full radius_history, value_history from
HGLETrustRegion (track_history=True), regime_history (which AdaptiveHGLE
regime was active at each evaluation) with re-tune event markers, and
summary stability indicators: number of trust-radius collapses to
min_radius, number of accepted steps that were immediately followed by an
objective *increase* at the next accepted point (non-monotonicity -- a
lower bound on rho_k corruption, since accepted steps should be
non-worsening on a stable objective), and total regime-switch count.

Reports whichever way the data actually falls, including a null result.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import warnings

warnings.filterwarnings("ignore")

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_addon_hgle.adaptive import AdaptiveConfig, AdaptiveHGLE
from qiskit_addon_hgle.trust_region import HGLETrustRegion, TrustRegionConfig

from common import (
    GRAPH_TYPES,
    build_system,
    find_instance_path,
    parse_instance_file,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
INSTANCE_SIZES = [10, 12, 14, 16, 18]
PROBLEMS = ["maxcut", "mis"]
GRAPH_TYPE = "erdos_renyi"  # matches common.GRAPH_TYPES key
SEEDS = [1, 2, 3]
SHOTS = 1024
RETUNE_INTERVAL = 10  # evaluations, per user's "fixed iteration interval" spec
TR_MAX_ITERATIONS = 40


class RetuningAdaptiveHGLE(AdaptiveHGLE):
    """AdaptiveHGLE that forces a fresh pilot + regime re-selection every
    `retune_interval` calls, instead of the base class's one-shot freeze.

    Reuses AdaptiveHGLE.__init__/_initialize/reset entirely unmodified --
    only __call__ is overridden to add the interval check before
    delegating. This is the minimal change needed to test "periodic"
    against "one-shot" without touching the actual HES/regime logic.
    """

    def __init__(self, *args, retune_interval: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.retune_interval = retune_interval
        self._call_count = 0
        self.regime_history: list[str] = []
        self.retune_events: list[int] = []

    def __call__(self, params):
        if self._initialized and self._call_count > 0 and self._call_count % self.retune_interval == 0:
            self.reset()
            self.retune_events.append(self._call_count)
        value = super().__call__(params)
        self._call_count += 1
        self.regime_history.append(self._selected_regime)
        return value


@dataclass
class RunResult:
    problem: str
    graph_type: str
    n_qubits: int
    seed: int
    mode: str  # "one_shot" or "periodic_retune"
    optimal_value: float
    n_iterations: int
    converged: bool
    n_circuit_evals: int
    duration: float
    value_history: list[float] = field(default_factory=list)
    radius_history: list[float] = field(default_factory=list)
    regime_history: list[str] = field(default_factory=list)
    retune_events: list[int] = field(default_factory=list)
    n_radius_collapses: int = 0
    n_regime_switches: int = 0
    n_nonmonotone_accepts: int = 0


def build_vqe_ansatz(n_qubits: int):
    from qiskit.circuit import Parameter, QuantumCircuit

    thetas = [Parameter(f"t{i}") for i in range(n_qubits)]
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(thetas[i], i)
    return qc


def count_radius_collapses(radius_history: list[float], min_radius: float) -> int:
    """Count distinct episodes where the trust radius hits min_radius (a
    stall signal -- the optimizer repeatedly rejecting steps)."""
    collapses = 0
    was_at_min = False
    for r in radius_history:
        at_min = r <= min_radius * 1.001
        if at_min and not was_at_min:
            collapses += 1
        was_at_min = at_min
    return collapses


def count_nonmonotone(value_history: list[float]) -> int:
    """Count increases in the recorded value trace. HGLETrustRegion only
    appends to value_history on accepted steps (or the initial point), so
    on a stable objective this trace should be non-increasing; any
    increase is direct evidence the accept/reject decision was corrupted
    by the objective changing definition between the two evaluations
    rho_k compares."""
    return sum(1 for a, b in zip(value_history[:-1], value_history[1:]) if b > a)


def run_one(problem: str, n_qubits: int, edges, seed: int, mode: str) -> RunResult:
    system = build_system(problem, n_qubits, edges)
    cost_op = system.get_hamiltonian()
    ansatz = build_vqe_ansatz(n_qubits)

    backend = AerSimulator(method="statevector")
    sampler = AerSampler.from_backend(backend, default_shots=SHOTS, seed=seed)

    adaptive_config = AdaptiveConfig()

    if mode == "one_shot":
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=adaptive_config)
        adaptive.regime_history = []  # populated manually below
        adaptive.retune_events = []
    else:
        adaptive = RetuningAdaptiveHGLE(
            sampler, ansatz, cost_op, config=adaptive_config, retune_interval=RETUNE_INTERVAL
        )

    tr_config = TrustRegionConfig(max_iterations=TR_MAX_ITERATIONS)

    def objective(params):
        value = adaptive(params)
        if mode == "one_shot":
            adaptive.regime_history.append(adaptive._selected_regime)
        return value

    tr = HGLETrustRegion(objective, n_params=n_qubits, config=tr_config)

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-np.pi, np.pi, n_qubits)

    t0 = time.time()
    result = tr.minimize(x0, track_history=True)
    duration = time.time() - t0

    n_evals = len(adaptive.regime_history)
    n_regime_switches = sum(
        1
        for a, b in zip(adaptive.regime_history[:-1], adaptive.regime_history[1:])
        if a != b
    )

    return RunResult(
        problem=problem,
        graph_type=GRAPH_TYPE,
        n_qubits=n_qubits,
        seed=seed,
        mode=mode,
        optimal_value=result.optimal_value,
        n_iterations=result.n_iterations,
        converged=result.converged,
        n_circuit_evals=n_evals,
        duration=duration,
        value_history=result.value_history or [],
        radius_history=result.radius_history or [],
        regime_history=adaptive.regime_history,
        retune_events=list(adaptive.retune_events),
        n_radius_collapses=count_radius_collapses(result.radius_history or [], tr_config.min_radius),
        n_regime_switches=n_regime_switches,
        n_nonmonotone_accepts=count_nonmonotone(result.value_history or []),
    )


def main():
    all_results: list[RunResult] = []

    for problem in PROBLEMS:
        for n_qubits in INSTANCE_SIZES:
            variant = GRAPH_TYPES[GRAPH_TYPE]
            path = find_instance_path(GRAPH_TYPE, n_qubits, variant)
            parsed_n, edges = parse_instance_file(path)
            assert parsed_n == n_qubits

            for seed in SEEDS:
                for mode in ["one_shot", "periodic_retune"]:
                    r = run_one(problem, n_qubits, edges, seed, mode)
                    all_results.append(r)
                    print(
                        f"{problem:7s} n={n_qubits:2d} seed={seed} {mode:16s} "
                        f"final={r.optimal_value:+.4f} evals={r.n_circuit_evals:3d} "
                        f"regime_switches={r.n_regime_switches} "
                        f"radius_collapses={r.n_radius_collapses} "
                        f"nonmonotone_accepts={r.n_nonmonotone_accepts} "
                        f"converged={r.converged}"
                    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"adaptive_retune_stability_{timestamp}.json"
    import json

    with open(out_file, "w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    print(f"\nWrote {len(all_results)} runs to {out_file}")

    print_summary(all_results)


def print_summary(all_results: list[RunResult]):
    print("\n=== Summary: one_shot vs periodic_retune ===")
    for mode in ["one_shot", "periodic_retune"]:
        subset = [r for r in all_results if r.mode == mode]
        n = len(subset)
        mean_switches = np.mean([r.n_regime_switches for r in subset])
        mean_collapses = np.mean([r.n_radius_collapses for r in subset])
        mean_nonmono = np.mean([r.n_nonmonotone_accepts for r in subset])
        mean_evals = np.mean([r.n_circuit_evals for r in subset])
        converged_frac = np.mean([1.0 if r.converged else 0.0 for r in subset])
        print(
            f"{mode:16s} n_runs={n:3d}  mean_regime_switches={mean_switches:.2f}  "
            f"mean_radius_collapses={mean_collapses:.2f}  "
            f"mean_nonmonotone_accepts={mean_nonmono:.2f}  "
            f"mean_evals={mean_evals:.1f}  converged_frac={converged_frac:.2f}"
        )

    # Paired comparison per (problem, n_qubits, seed)
    print("\n=== Paired deltas (periodic_retune - one_shot), per instance/seed ===")
    by_key = {}
    for r in all_results:
        key = (r.problem, r.n_qubits, r.seed)
        by_key.setdefault(key, {})[r.mode] = r

    nonmono_deltas = []
    collapse_deltas = []
    final_value_deltas = []
    for key, modes in sorted(by_key.items()):
        if "one_shot" not in modes or "periodic_retune" not in modes:
            continue
        os_, pr = modes["one_shot"], modes["periodic_retune"]
        d_nonmono = pr.n_nonmonotone_accepts - os_.n_nonmonotone_accepts
        d_collapse = pr.n_radius_collapses - os_.n_radius_collapses
        d_final = pr.optimal_value - os_.optimal_value
        nonmono_deltas.append(d_nonmono)
        collapse_deltas.append(d_collapse)
        final_value_deltas.append(d_final)
        print(
            f"{key[0]:7s} n={key[1]:2d} seed={key[2]}  "
            f"d_nonmonotone={d_nonmono:+d}  d_radius_collapse={d_collapse:+d}  "
            f"d_final_value={d_final:+.4f}"
        )

    print(
        f"\nMean d_nonmonotone={np.mean(nonmono_deltas):+.3f}  "
        f"Mean d_radius_collapse={np.mean(collapse_deltas):+.3f}  "
        f"Mean d_final_value={np.mean(final_value_deltas):+.4f}"
    )
    print(
        "Positive d_nonmonotone / d_radius_collapse means periodic re-tuning "
        "showed MORE instability signal than one-shot on that instance/seed."
    )


if __name__ == "__main__":
    main()
