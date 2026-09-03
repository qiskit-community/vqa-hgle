#!/usr/bin/env python3
"""
HGLE on GPU tensor_network (cuTensorNet) via direct AerSimulator.run(), bypassing SamplerV2.

Works around Qiskit/qiskit-aer#2382: on some GPU + cuStateVec_enable configurations,
a cuTensorNet contraction-optimize allocation failure causes the simulator to return
an empty result array, which qiskit_aer.primitives.SamplerV2's post-processing then
crashes on trying to broadcast into the requested shots shape (ValueError: could not
broadcast input array from shape (0,3) into shape (500,3)).

This script avoids that SamplerV2 post-processing path entirely by calling
AerSimulator.run() directly and reading result.get_counts(), then wrapping that in a
minimal object shaped enough for HGLESampler's _extract_counts() helper (it just needs
`.data.<attr>.get_counts()` for one of "meas", "c", "cr", or any other attribute
exposing get_counts()).

Usage:
    python examples/tensor_network_gpu_direct_run.py
"""

import time
from types import SimpleNamespace

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer import AerSimulator

from qiskit_addon_hgle import HGLEConfig, HGLESampler
from qiskit_addon_hgle.utils import maxcut_operator


class DirectAerRunSampler:
    """Minimal BaseSamplerV2-shaped adapter around AerSimulator.run().

    Bypasses qiskit_aer.primitives.SamplerV2 entirely, so its post-processing
    (the code path that crashes under qiskit-aer#2382) never runs. HGLESampler
    only ever calls `.run(pubs, shots=...)` then `.result()[i]`, and reads
    counts off `.data.<attr>.get_counts()` -- both are reproduced here with the
    minimum needed shape.
    """

    def __init__(self, backend: AerSimulator, seed: int | None = None):
        self._backend = backend
        self._seed = seed

    def run(self, pubs, shots: int):
        circuits = []
        param_values = []
        for pub in pubs:
            circuit, params = pub
            circuits.append(circuit.assign_parameters(params))
            param_values.append(params)

        run_kwargs = {"shots": shots}
        if self._seed is not None:
            run_kwargs["seed_simulator"] = self._seed

        job = self._backend.run(circuits, **run_kwargs)
        aer_result = job.result()

        pub_results = []
        for i in range(len(circuits)):
            counts = aer_result.get_counts(i)
            meas = SimpleNamespace(get_counts=lambda c=counts: c)
            pub_results.append(SimpleNamespace(data=SimpleNamespace(meas=meas)))

        return _StaticJob(pub_results)


class _StaticJob:
    """Job-shaped wrapper so `.result()[i]` matches BaseSamplerV2's contract."""

    def __init__(self, pub_results):
        self._pub_results = pub_results

    def result(self):
        return self._pub_results


def run(n_nodes: int = 12, reps: int = 2, n_samples: int = 500, seed: int = 42):
    print("=" * 70)
    print(f"HGLE on GPU tensor_network via direct AerSimulator.run() (no SamplerV2)")
    print("=" * 70)

    rng = np.random.default_rng(seed)
    edges = [
        (i, j)
        for i in range(n_nodes)
        for j in range(i + 1, n_nodes)
        if rng.random() < 0.3
    ]
    cost_op = maxcut_operator(edges, n_qubits=n_nodes)

    ansatz = QAOAAnsatz(cost_op, reps=reps)
    ansatz = ansatz.decompose(reps=3)
    ansatz.measure_all()

    backend = AerSimulator(
        method="tensor_network",
        device="GPU",
        cuStateVec_enable=True,
    )
    sampler = DirectAerRunSampler(backend, seed=seed)

    hgle_config = HGLEConfig(n_samples=n_samples, rank_fraction=0.5, track_diagnostics=True)
    hgle_sampler = HGLESampler(
        sampler=sampler,
        ansatz=ansatz,
        cost_operator=cost_op,
        config=hgle_config,
    )

    params = rng.uniform(-0.3, 0.3, 2 * reps)

    start = time.time()
    evaluation = hgle_sampler.evaluate(params)
    elapsed = time.time() - start

    print(f"\nEnergy (HGLE):      {evaluation.energy:.4f}")
    print(f"Energy (raw mean):  {evaluation.raw_mean_energy:.4f}")
    print(f"kappa_r:            {evaluation.compression.kappa_r:.4f}")
    print(f"Elapsed:            {elapsed:.2f}s")
    return evaluation


if __name__ == "__main__":
    run()
