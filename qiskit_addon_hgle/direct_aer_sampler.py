# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Direct AerSimulator adapter, as an alternate to qiskit_aer.primitives.SamplerV2.

Some AerSimulator configurations -- notably `method="tensor_network"` on GPU with
`cuStateVec_enable=True` -- can hit an internal cuTensorNet contraction-optimize
allocation failure (see Qiskit/qiskit-aer#2382). Instead of surfacing that error,
the simulator returns an empty result array, and `qiskit_aer.primitives.SamplerV2`'s
post-processing then crashes trying to broadcast the empty array into the requested
shots shape (e.g. "ValueError: could not broadcast input array from shape (0,3) into
shape (500,3)"), masking the real error.

DirectAerSamplerAdapter bypasses that post-processing path entirely by calling
`AerSimulator.run()` directly and reading `AerResult.get_counts()`, while presenting
the minimal `BaseSamplerV2`-shaped interface (`.run(pubs, shots=...)` -> job with
`.result()[i].data.meas.get_counts()`) that HGLESampler requires.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import qiskit_aer  # noqa: F401

    _HAS_AER = True
except ImportError:
    _HAS_AER = False

if TYPE_CHECKING:
    from qiskit_aer import AerSimulator


class _StaticJob:
    """Job-shaped wrapper so `.result()[i]` matches BaseSamplerV2's contract."""

    def __init__(self, pub_results: list[Any]):
        self._pub_results = pub_results

    def result(self) -> list[Any]:
        return self._pub_results


class DirectAerSamplerAdapter:
    """Minimal BaseSamplerV2-shaped adapter around AerSimulator.run().

    Bypasses qiskit_aer.primitives.SamplerV2 entirely, so its post-processing (the
    code path that crashes under qiskit-aer#2382) never runs. HGLESampler only ever
    calls `.run(pubs, shots=...)` then `.result()[i]`, and reads counts off
    `.data.<attr>.get_counts()` for one of "meas", "c", "cr" (see
    `qiskit_addon_hgle.sampler._extract_counts`) -- both are reproduced here with
    the minimum shape needed.

    Each `.run()` call draws a fresh simulator seed from an internal
    `numpy.random.Generator` unless `seed_simulator` is fixed explicitly, so
    repeated evaluations at the same parameters are statistically independent
    (as with any real sampler backend), which several HGLE strategies rely on --
    e.g. warmstart's sample merging and adaptive-shots variance estimation both
    assume a "fresh" evaluation is not a deterministic replay of a prior one.

    Args:
        backend: An AerSimulator instance (any method/device, e.g.
            `AerSimulator(method="tensor_network", device="GPU")`).
        seed: Optional fixed seed for the *seed generator* (not passed directly
            to the simulator) for reproducible-but-independent draws across
            calls. If None, seeding is left to Aer's own default randomness.
        fixed_seed_simulator: Advanced/debug only. If set, this exact
            `seed_simulator` value is passed to every `.run()` call, making all
            evaluations at the same parameters deterministic and identical --
            this reproduces the seed-reuse bug this class otherwise avoids, and
            should not be used for optimization runs that rely on statistical
            independence between evaluations (e.g. warmstart, adaptive_shots).

    Example:
        >>> from qiskit_aer import AerSimulator
        >>> backend = AerSimulator(method="tensor_network", device="GPU",
        ...                        cuStateVec_enable=True)
        >>> sampler = DirectAerSamplerAdapter(backend, seed=42)
        >>> hgle = HGLESampler(sampler, ansatz, cost_op)
    """

    def __init__(
        self,
        backend: AerSimulator,
        seed: int | None = None,
        fixed_seed_simulator: int | None = None,
    ):
        if not _HAS_AER:
            raise ImportError(
                "DirectAerSamplerAdapter requires qiskit-aer. "
                "Install it with: pip install qiskit-addon-hgle[aer]"
            )
        self._backend = backend
        self._fixed_seed_simulator = fixed_seed_simulator
        self._rng = np.random.default_rng(seed)

    def run(self, pubs: Any, shots: int) -> _StaticJob:
        """Run a batch of (circuit, params) pubs and return counts.

        Args:
            pubs: Iterable of (circuit, params) tuples, or (circuit, params,
                pub_shots) triples to override `shots` for that pub -- matching
                the subset of the SamplerPub contract that HGLESampler uses.
            shots: Default number of shots for pubs that don't specify their own.

        Returns:
            A job-shaped object whose `.result()` returns a list of PubResult-shaped
            objects, one per pub, each exposing `.data.meas.get_counts()`.
        """
        circuits = []
        pub_shots = []
        for pub in pubs:
            if len(pub) == 3:
                circuit, params, this_shots = pub
            else:
                circuit, params = pub
                this_shots = shots
            circuits.append(circuit.assign_parameters(params))
            pub_shots.append(this_shots)

        pub_results = []
        for circuit, this_shots in zip(circuits, pub_shots, strict=True):
            run_kwargs: dict[str, Any] = {"shots": this_shots}
            if self._fixed_seed_simulator is not None:
                run_kwargs["seed_simulator"] = self._fixed_seed_simulator
            else:
                run_kwargs["seed_simulator"] = int(self._rng.integers(0, 2**31 - 1))

            job = self._backend.run([circuit], **run_kwargs)
            aer_result = job.result()
            counts = aer_result.get_counts(0)

            meas = SimpleNamespace(get_counts=lambda c=counts: c)
            pub_results.append(SimpleNamespace(data=SimpleNamespace(meas=meas)))

        return _StaticJob(pub_results)
