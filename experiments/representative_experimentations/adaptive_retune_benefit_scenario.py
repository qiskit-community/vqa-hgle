#!/usr/bin/env python3
"""Targeted scenario test: does periodic re-tuning of AdaptiveHGLE help when
the pilot's regime choice at x0 is known to go stale?

adaptive_retune_stability.py found no benefit from periodic re-tuning on
random x0 + moderate-density graphs, because the pilot HES score barely
moved across the optimization trajectory (25/30 runs never even swapped
regime). A follow-up spot check here shows HES *does* swap regimes hard
when x0 is a trivial product state (all-zero angles -- HES=0.000,
regime="alternative", the most aggressive/lossy compression) on a denser
graph (50% edge probability instead of 20-30%): as soon as the optimizer
moves away from x0, HES jumps to 0.5-0.6+ ("standard"/"tuned"). One-shot
AdaptiveHGLE freezes into "alternative" -- its most aggressive compression
-- based on a start point that is atypically easy to compress, and never
notices the rest of the trajectory needs something less aggressive.

This script tests that specific, mechanistically-motivated scenario:
x0 = all-zero angles (trivial product state), on 50%-density Erdos-Renyi
MaxCut/MIS instances, n in {12,14,16,18}, 3 seeds each (via the RNG used
only to perturb x0 by a tiny amount so seeds are not literally identical
runs -- x0 stays near-zero, not the wide uniform draw used previously).
Same one_shot vs. periodic_retune comparison, same HGLETrustRegion, same
metrics as adaptive_retune_stability.py, plus: the pilot HES score logged
at every retune event (not just the resulting regime label), so the HES
trajectory itself is inspectable afterward.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_addon_hgle.adaptive import AdaptiveConfig, AdaptiveHGLE
from qiskit_addon_hgle.trust_region import HGLETrustRegion, TrustRegionConfig

from adaptive_retune_stability import build_vqe_ansatz, count_radius_collapses, count_nonmonotone
from common import find_instance_path, parse_instance_file, build_system

RESULTS_DIR = Path(__file__).resolve().parent / "results"
INSTANCE_SIZES = [12, 14, 16, 18]
PROBLEMS = ["maxcut", "mis"]
VARIANT = "erdosrenyi50percent"  # denser graph -> more entanglement pressure away from x0
SEEDS = [1, 2, 3]
SHOTS = 1024
RETUNE_INTERVAL = 10
TR_MAX_ITERATIONS = 40
X0_JITTER = 0.0  # exact all-zero product state -- seeds only vary the sampler/shot noise


class RetuningAdaptiveHGLE(AdaptiveHGLE):
    """Same as adaptive_retune_stability.py's version, plus logs the raw HES
    score (not just the resulting regime) at every retune event."""

    def __init__(self, *args, retune_interval: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.retune_interval = retune_interval
        self._call_count = 0
        self.regime_history: list[str] = []
        self.retune_events: list[int] = []
        self.hes_at_retune: list[float] = []

    def __call__(self, params):
        if self._initialized and self._call_count > 0 and self._call_count % self.retune_interval == 0:
            self.reset()
            self.retune_events.append(self._call_count)
        value = super().__call__(params)
        self._call_count += 1
        self.regime_history.append(self._selected_regime)
        self.hes_at_retune.append(self._pilot_diagnostics.hes if self._pilot_diagnostics else None)
        return value


@dataclass
class RunResult:
    problem: str
    n_qubits: int
    seed: int
    mode: str
    optimal_value: float
    n_iterations: int
    converged: bool
    n_circuit_evals: int
    duration: float
    value_history: list[float] = field(default_factory=list)
    radius_history: list[float] = field(default_factory=list)
    regime_history: list[str] = field(default_factory=list)
    hes_trace: list[float] = field(default_factory=list)
    retune_events: list[int] = field(default_factory=list)
    n_radius_collapses: int = 0
    n_regime_switches: int = 0
    n_nonmonotone_accepts: int = 0
    initial_regime: str = ""
    initial_hes: float = 0.0


def run_one(problem: str, n_qubits: int, edges, seed: int, mode: str) -> RunResult:
    system = build_system(problem, n_qubits, edges)
    cost_op = system.get_hamiltonian()
    ansatz = build_vqe_ansatz(n_qubits)

    backend = AerSimulator(method="statevector")
    sampler = AerSampler.from_backend(backend, default_shots=SHOTS, seed=seed)

    adaptive_config = AdaptiveConfig()

    if mode == "one_shot":
        adaptive = AdaptiveHGLE(sampler, ansatz, cost_op, config=adaptive_config)
        adaptive.regime_history = []
        adaptive.retune_events = []
        adaptive.hes_at_retune = []
    else:
        adaptive = RetuningAdaptiveHGLE(
            sampler, ansatz, cost_op, config=adaptive_config, retune_interval=RETUNE_INTERVAL
        )

    tr_config = TrustRegionConfig(max_iterations=TR_MAX_ITERATIONS)

    def objective(params):
        value = adaptive(params)
        if mode == "one_shot":
            adaptive.regime_history.append(adaptive._selected_regime)
            adaptive.hes_at_retune.append(
                adaptive._pilot_diagnostics.hes if adaptive._pilot_diagnostics else None
            )
        return value

    tr = HGLETrustRegion(objective, n_params=n_qubits, config=tr_config)

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-X0_JITTER, X0_JITTER, n_qubits)  # near-trivial product state

    t0 = time.time()
    result = tr.minimize(x0, track_history=True)
    duration = time.time() - t0

    n_evals = len(adaptive.regime_history)
    n_regime_switches = sum(
        1 for a, b in zip(adaptive.regime_history[:-1], adaptive.regime_history[1:]) if a != b
    )

    return RunResult(
        problem=problem,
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
        hes_trace=adaptive.hes_at_retune,
        retune_events=list(adaptive.retune_events),
        n_radius_collapses=count_radius_collapses(result.radius_history or [], tr_config.min_radius),
        n_regime_switches=n_regime_switches,
        n_nonmonotone_accepts=count_nonmonotone(result.value_history or []),
        initial_regime=adaptive.regime_history[0] if adaptive.regime_history else "",
        initial_hes=adaptive.hes_at_retune[0] if adaptive.hes_at_retune else 0.0,
    )


def main():
    all_results: list[RunResult] = []

    for problem in PROBLEMS:
        for n_qubits in INSTANCE_SIZES:
            path = find_instance_path("erdos_renyi", n_qubits, VARIANT)
            parsed_n, edges = parse_instance_file(path)
            assert parsed_n == n_qubits

            for seed in SEEDS:
                for mode in ["one_shot", "periodic_retune"]:
                    r = run_one(problem, n_qubits, edges, seed, mode)
                    all_results.append(r)
                    print(
                        f"{problem:7s} n={n_qubits:2d} seed={seed} {mode:16s} "
                        f"initial_regime={r.initial_regime:11s} initial_hes={r.initial_hes:.3f} "
                        f"final={r.optimal_value:+.4f} evals={r.n_circuit_evals:3d} "
                        f"regime_switches={r.n_regime_switches} "
                        f"radius_collapses={r.n_radius_collapses} "
                        f"nonmonotone_accepts={r.n_nonmonotone_accepts} "
                        f"converged={r.converged}"
                    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"adaptive_retune_benefit_scenario_{timestamp}.json"
    import json

    with open(out_file, "w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    print(f"\nWrote {len(all_results)} runs to {out_file}")

    print_summary(all_results)


def print_summary(all_results: list[RunResult]):
    print("\n=== Initial regime distribution (x0 = near-zero angles) ===")
    for mode in ["one_shot", "periodic_retune"]:
        subset = [r for r in all_results if r.mode == mode]
        from collections import Counter

        counts = Counter(r.initial_regime for r in subset)
        print(f"{mode:16s} {dict(counts)}")

    print("\n=== Summary: one_shot vs periodic_retune ===")
    for mode in ["one_shot", "periodic_retune"]:
        subset = [r for r in all_results if r.mode == mode]
        n = len(subset)
        mean_switches = np.mean([r.n_regime_switches for r in subset])
        mean_collapses = np.mean([r.n_radius_collapses for r in subset])
        mean_nonmono = np.mean([r.n_nonmonotone_accepts for r in subset])
        mean_evals = np.mean([r.n_circuit_evals for r in subset])
        mean_iters = np.mean([r.n_iterations for r in subset])
        converged_frac = np.mean([1.0 if r.converged else 0.0 for r in subset])
        print(
            f"{mode:16s} n_runs={n:3d}  mean_regime_switches={mean_switches:.2f}  "
            f"mean_radius_collapses={mean_collapses:.2f}  "
            f"mean_nonmonotone_accepts={mean_nonmono:.2f}  "
            f"mean_evals={mean_evals:.1f}  mean_iters={mean_iters:.1f}  "
            f"converged_frac={converged_frac:.2f}"
        )

    print("\n=== Paired deltas (periodic_retune - one_shot), per instance/seed ===")
    by_key = {}
    for r in all_results:
        key = (r.problem, r.n_qubits, r.seed)
        by_key.setdefault(key, {})[r.mode] = r

    d_finals, d_iters, d_evals = [], [], []
    both_converged_d_finals = []
    for key, modes in sorted(by_key.items()):
        if "one_shot" not in modes or "periodic_retune" not in modes:
            continue
        os_, pr = modes["one_shot"], modes["periodic_retune"]
        d_final = pr.optimal_value - os_.optimal_value
        d_iter = pr.n_iterations - os_.n_iterations
        d_eval = pr.n_circuit_evals - os_.n_circuit_evals
        d_finals.append(d_final)
        d_iters.append(d_iter)
        d_evals.append(d_eval)
        if os_.converged and pr.converged:
            both_converged_d_finals.append(d_final)
        print(
            f"{key[0]:7s} n={key[1]:2d} seed={key[2]}  initial_regime(os)={os_.initial_regime:11s}  "
            f"d_final={d_final:+.4f}  d_iters={d_iter:+d}  d_evals={d_eval:+d}  "
            f"os_conv={os_.converged}  pr_conv={pr.converged}"
        )

    print(f"\nMean d_final_value={np.mean(d_finals):+.4f}  Mean d_iters={np.mean(d_iters):+.2f}  "
          f"Mean d_evals={np.mean(d_evals):+.1f}")
    print(f"# periodic better final value: {sum(1 for d in d_finals if d < -1e-9)}  "
          f"# periodic worse: {sum(1 for d in d_finals if d > 1e-9)}  "
          f"# tied: {sum(1 for d in d_finals if abs(d) <= 1e-9)}")
    if both_converged_d_finals:
        print(f"Restricted to both-converged pairs (n={len(both_converged_d_finals)}): "
              f"mean d_final={np.mean(both_converged_d_finals):+.4f}")
    print(
        "Negative d_final / d_iters means periodic re-tuning found a BETTER "
        "value / converged FASTER than one-shot on that instance/seed."
    )


if __name__ == "__main__":
    main()
