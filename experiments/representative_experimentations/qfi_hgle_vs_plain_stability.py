"""HGLE-backed vs. plain-sampler-backed QFITrustRegion, VQE-style ansatz only.

Answers: does wrapping QFITrustRegion's objective in HGLE compression change
the optimizer's *stability*, relative to a plain (uncompressed) sample-mean
objective, once the harmonic-mismatch applicability problem (see
`QFITrustRegion`'s QAOA incompatibility, documented in this directory's
README) is set aside by using a genuine VQE-style ansatz (one native
rotation gate per parameter) instead of QAOA?

Design: for each seed, build ONE seeded sampler and ONE HGLESampler instance
around it (`LeverageCompression`, no pipeline strategies). Each call to that
single instance draws one shot batch and internally computes BOTH the
compressed energy (`HGLEEvaluation.energy`) and the plain, uncompressed
sample-mean energy (`HGLEEvaluation.raw_mean_energy`) from that same draw
(see `HGLESampler._evaluate_simple` in `qiskit_addon_hgle/sampler.py`).
Two thin wrapper objectives read `.energy` and `.raw_mean_energy`
respectively off *independent* HGLESampler instances (each with its own
seeded sampler, so each arm's shot noise is independent -- the point of the
comparison is how compression changes noise propagation into the fitted
per-axis QFI model, not whether two arms share a random draw), and each
drives its own `QFITrustRegion` run from the same x0.

Metrics per (seed, shots) cell, both arms: optimal_value, n_iterations,
converged, and the fitted axis-0 gradient at x0. Stability is read from the
variance of these quantities ACROSS seeds, not from repeated draws within
one seed: `AerSampler.from_backend(..., seed=seed)` fixes the entire shot-
noise realization for every call in that run (confirmed empirically -- the
same params always return bit-identical counts under a fixed seed), which
matches how every other method in this benchmark suite already measures
"seed robustness" (see seed_robustness.py) -- there is no fresh-shot-noise-
per-call primitive available here to isolate fit noise from a single seed.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.optimizers.qfi import fit_axis_model
from qiskit_addon_hgle.qfi_trust_region import QFIConfig, QFITrustRegion

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def build_vqe_ansatz() -> QuantumCircuit:
    """One native RY rotation per parameter -- the model class QFITrustRegion's
    fixed 3-probe sinusoid fit is exact for (see README's robustness verdict)."""
    theta1 = Parameter("theta1")
    theta2 = Parameter("theta2")
    ansatz = QuantumCircuit(2)
    ansatz.x(0)
    ansatz.ry(theta1, 0)
    ansatz.cx(0, 1)
    ansatz.ry(theta2, 1)
    ansatz.x(0)
    return ansatz


def build_ising_hamiltonian() -> SparsePauliOp:
    """Z/ZZ-only, since HGLESampler's ising-structure extraction rejects X/Y
    terms (confirmed via qiskit_addon_hgle/features.py:extract_ising_structure)
    -- the H2 Hamiltonian used elsewhere in the test suite has an XX term and
    is NOT usable with HGLESampler, so this is a different, HGLE-compatible
    2-qubit Ising instance instead."""
    return SparsePauliOp.from_list(
        [
            ("ZI", 0.6),
            ("IZ", -0.4),
            ("ZZ", 0.9),
        ]
    )


def build_sampler(seed: int):
    backend = AerSimulator(method="statevector")
    return AerSampler.from_backend(backend, default_shots=1024, seed=seed)


class RawEnergyObjective:
    """Wraps an HGLESampler, exposing the plain uncompressed sample-mean
    energy (`.raw_mean_energy`) as the callable's return value instead of
    the compressed energy -- both computed from the same measured shots.
    Exposes `_ansatz`/`_sampler` so QFITrustRegion's auto-detection
    (qfi_trust_region.py:230-231) works identically to a bare HGLESampler."""

    def __init__(self, hgle_sampler: HGLESampler):
        self._hgle_sampler = hgle_sampler
        self._ansatz = hgle_sampler._ansatz
        self._sampler = hgle_sampler._sampler

    def __call__(self, params: np.ndarray) -> float:
        evaluation = self._hgle_sampler.evaluate(params)
        return float(evaluation.raw_mean_energy)


@dataclass
class StabilityResult:
    label: str
    seed: int
    shots: int
    optimal_value: float
    n_iterations: int
    converged: bool
    n_evals: int
    gradient_at_x0: float


def run_one(label: str, objective, ansatz_n_params: int, x0: np.ndarray, seed: int, shots: int) -> StabilityResult:
    config = QFIConfig(max_iterations=15, qfi_method="manual_overlap")

    model = fit_axis_model(objective, x0, axis=0, shift=config.axis_shift)
    gradient_at_x0 = model.D

    qfi_opt = QFITrustRegion(objective, n_params=ansatz_n_params, config=config)
    result = qfi_opt.minimize(x0)

    n_evals = getattr(objective, "_hgle_sampler", objective)
    n_evals = getattr(n_evals, "eval_count", -1)

    return StabilityResult(
        label=label,
        seed=seed,
        shots=shots,
        optimal_value=result.optimal_value,
        n_iterations=result.n_iterations,
        converged=result.converged,
        n_evals=n_evals,
        gradient_at_x0=gradient_at_x0,
    )


def main(seeds: list[int], shot_settings: list[int]) -> list[StabilityResult]:
    ansatz = build_vqe_ansatz()
    hamiltonian = build_ising_hamiltonian()
    x0 = np.array([np.pi / 3, np.pi / 5])
    n_params = ansatz.num_parameters

    results: list[StabilityResult] = []

    for shots in shot_settings:
        for seed in seeds:
            t0 = time.time()

            hgle_sampler_a = HGLESampler(
                build_sampler(seed),
                ansatz,
                hamiltonian,
                config=HGLEConfig(n_samples=shots, rank_fraction=0.5),
            )
            results.append(run_one("HGLE (compressed)", hgle_sampler_a, n_params, x0, seed, shots))

            hgle_sampler_b = HGLESampler(
                build_sampler(seed + 100_000),
                ansatz,
                hamiltonian,
                config=HGLEConfig(n_samples=shots, rank_fraction=0.5),
            )
            plain_objective = RawEnergyObjective(hgle_sampler_b)
            results.append(run_one("Plain (uncompressed)", plain_objective, n_params, x0, seed, shots))

            print(
                f"shots={shots} seed={seed} done in {time.time() - t0:.1f}s: "
                f"HGLE optimal={results[-2].optimal_value:.4f} n_iter={results[-2].n_iterations} | "
                f"Plain optimal={results[-1].optimal_value:.4f} n_iter={results[-1].n_iterations}"
            )

    return results


def summarize(results: list[StabilityResult]) -> None:
    print("\n=== Summary (mean +/- std across seeds, per label/shots) ===")
    labels = sorted({r.label for r in results})
    shot_settings = sorted({r.shots for r in results})
    for shots in shot_settings:
        for label in labels:
            subset = [r for r in results if r.label == label and r.shots == shots]
            if not subset:
                continue
            optimal_values = np.array([r.optimal_value for r in subset])
            n_iters = np.array([r.n_iterations for r in subset])
            grads = np.array([r.gradient_at_x0 for r in subset])
            print(
                f"shots={shots:5d} | {label:22s} | "
                f"optimal_value={optimal_values.mean():+.4f} +/- {optimal_values.std():.4f} | "
                f"n_iterations={n_iters.mean():.1f} +/- {n_iters.std():.1f} | "
                f"gradient_at_x0={grads.mean():+.5f} +/- {grads.std():.5f} (across seeds)"
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--shots", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--output_dir", type=str, default=str(RESULTS_DIR))
    args = parser.parse_args()

    all_results = main(args.seeds, args.shots)
    summarize(all_results)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"qfi_hgle_vs_plain_stability_{int(time.time())}.json"
    with open(out_path, "w") as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    print(f"\nSaved {len(all_results)} results to {out_path}")
