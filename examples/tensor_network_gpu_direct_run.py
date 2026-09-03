#!/usr/bin/env python3
"""
HGLE on GPU tensor_network (cuTensorNet) via DirectAerSamplerAdapter, bypassing SamplerV2.

Works around Qiskit/qiskit-aer#2382: on some GPU + cuStateVec_enable configurations,
a cuTensorNet contraction-optimize allocation failure causes the simulator to return
an empty result array, which qiskit_aer.primitives.SamplerV2's post-processing then
crashes on trying to broadcast into the requested shots shape (ValueError: could not
broadcast input array from shape (0,3) into shape (500,3)).

DirectAerSamplerAdapter (qiskit_addon_hgle.direct_aer_sampler) avoids that SamplerV2
post-processing path entirely by calling AerSimulator.run() directly.

Usage:
    python examples/tensor_network_gpu_direct_run.py
"""

import time

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit_aer import AerSimulator

from qiskit_addon_hgle import DirectAerSamplerAdapter, HGLEConfig, HGLESampler
from qiskit_addon_hgle.utils import maxcut_operator


def run(n_nodes: int = 12, reps: int = 2, n_samples: int = 500, seed: int = 42):
    print("=" * 70)
    print("HGLE on GPU tensor_network via DirectAerSamplerAdapter (no SamplerV2)")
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
    sampler = DirectAerSamplerAdapter(backend, seed=seed)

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
