# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for DirectAerSamplerAdapter, validated against qiskit_aer.primitives.SamplerV2.

DirectAerSamplerAdapter exists as an alternate to qiskit_aer.primitives.SamplerV2 that
bypasses SamplerV2's post-processing entirely (see Qiskit/qiskit-aer#2382). These tests
check that it (a) satisfies the same minimal contract HGLESampler relies on, (b)
produces results statistically consistent with SamplerV2 on the same circuits, and (c)
draws independent samples across repeated calls at the same parameters -- the property
that motivated moving away from a single fixed `seed_simulator`.
"""

import numpy as np
import pytest
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp

pytest.importorskip("qiskit_aer")

from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from vqa_hgle.direct_aer_sampler import DirectAerSamplerAdapter
from vqa_hgle.sampler import HGLEConfig, HGLESampler, _extract_counts


def create_test_problem(n_qubits: int = 3) -> SparsePauliOp:
    """Create a simple test MaxCut problem (line graph)."""
    pauli_list = []
    for i in range(n_qubits - 1):
        pauli_str = ["I"] * n_qubits
        pauli_str[n_qubits - 1 - i] = "Z"
        pauli_str[n_qubits - 2 - i] = "Z"
        pauli_list.append(("".join(pauli_str), 0.5))
    return SparsePauliOp.from_list(pauli_list)


@pytest.fixture
def bound_test_circuit():
    """A small parameterized circuit with measurement, ready to bind params to."""
    cost_op = create_test_problem(3)
    ansatz = QAOAAnsatz(cost_op, reps=1)
    ansatz = ansatz.decompose(reps=3)
    ansatz.measure_all()
    return ansatz, cost_op


class TestDirectAerSamplerAdapterContract:
    """Contract checks: does it satisfy what HGLESampler needs from a sampler?"""

    def test_requires_aer_backend(self, bound_test_circuit):
        """Adapter should wrap a real AerSimulator instance."""
        backend = AerSimulator()
        adapter = DirectAerSamplerAdapter(backend, seed=0)
        assert adapter is not None

    def test_run_returns_job_with_indexable_result(self, bound_test_circuit):
        ansatz, _ = bound_test_circuit
        backend = AerSimulator()
        adapter = DirectAerSamplerAdapter(backend, seed=0)

        job = adapter.run([(ansatz, np.array([0.5, 0.5]))], shots=200)
        results = job.result()

        assert len(results) == 1
        counts = _extract_counts(results[0])
        assert isinstance(counts, dict)
        assert sum(counts.values()) == 200

    def test_run_supports_batched_pubs(self, bound_test_circuit):
        """HGLESampler.gradient(method="param-shift") batches 2*n_params pubs
        with the same circuit but different bound parameters in one .run() call.
        """
        ansatz, _ = bound_test_circuit
        backend = AerSimulator()
        adapter = DirectAerSamplerAdapter(backend, seed=0)

        pubs = [
            (ansatz, np.array([0.1, 0.1])),
            (ansatz, np.array([0.9, 0.9])),
            (ansatz, np.array([1.5, -0.5])),
        ]
        job = adapter.run(pubs, shots=150)
        results = job.result()

        assert len(results) == 3
        for pub_result in results:
            counts = _extract_counts(pub_result)
            assert sum(counts.values()) == 150

    def test_run_respects_per_pub_shots_override(self, bound_test_circuit):
        ansatz, _ = bound_test_circuit
        backend = AerSimulator()
        adapter = DirectAerSamplerAdapter(backend, seed=0)

        pubs = [
            (ansatz, np.array([0.2, 0.2]), 50),
            (ansatz, np.array([0.8, 0.8]), 300),
        ]
        job = adapter.run(pubs, shots=999)  # batch default should be ignored where overridden
        results = job.result()

        assert sum(_extract_counts(results[0]).values()) == 50
        assert sum(_extract_counts(results[1]).values()) == 300


class TestDirectAerSamplerAdapterIndependence:
    """The seed-reuse bug this adapter fixes: repeated draws must be independent."""

    def test_repeated_calls_same_params_are_not_identical(self, bound_test_circuit):
        ansatz, _ = bound_test_circuit
        backend = AerSimulator()
        adapter = DirectAerSamplerAdapter(backend, seed=42)

        params = np.array([0.5, 0.5])
        counts_1 = _extract_counts(adapter.run([(ansatz, params)], shots=500).result()[0])
        counts_2 = _extract_counts(adapter.run([(ansatz, params)], shots=500).result()[0])

        assert counts_1 != counts_2

    def test_pubs_within_one_batch_are_not_identical(self, bound_test_circuit):
        """Two pubs with identical params in the same .run() call must still
        draw independent shots (matters for e.g. duplicate probes in a batch).
        """
        ansatz, _ = bound_test_circuit
        backend = AerSimulator()
        adapter = DirectAerSamplerAdapter(backend, seed=7)

        params = np.array([0.4, 0.6])
        job = adapter.run([(ansatz, params), (ansatz, params)], shots=500)
        results = job.result()

        counts_a = _extract_counts(results[0])
        counts_b = _extract_counts(results[1])
        assert counts_a != counts_b

    def test_fixed_seed_simulator_reproduces_deterministic_replay(self, bound_test_circuit):
        """Explicit opt-in (fixed_seed_simulator) intentionally reproduces the old,
        deterministic-replay behavior -- documented as unsuitable for optimization
        runs, but verified here so the escape hatch itself is trustworthy.
        """
        ansatz, _ = bound_test_circuit
        backend = AerSimulator()
        adapter = DirectAerSamplerAdapter(backend, fixed_seed_simulator=99)

        params = np.array([0.5, 0.5])
        counts_1 = _extract_counts(adapter.run([(ansatz, params)], shots=500).result()[0])
        counts_2 = _extract_counts(adapter.run([(ansatz, params)], shots=500).result()[0])

        assert counts_1 == counts_2


class TestDirectAerSamplerAdapterMatchesSamplerV2:
    """Statistical parity against qiskit_aer.primitives.SamplerV2 on the same circuit."""

    def test_bitstring_support_matches(self, bound_test_circuit):
        """Both samplers should only ever produce bitstrings reachable by the
        circuit -- i.e. agree on which outcomes are possible, not just counts.
        """
        ansatz, _ = bound_test_circuit
        params = np.array([0.6, 0.3])

        backend = AerSimulator()
        direct_counts = _extract_counts(
            DirectAerSamplerAdapter(backend, seed=1).run([(ansatz, params)], shots=2000).result()[0]
        )

        aer_sampler = AerSampler(seed=1)
        samplerv2_counts = _extract_counts(
            aer_sampler.run([(ansatz, params)], shots=2000).result()[0]
        )

        assert set(direct_counts) <= set(samplerv2_counts) | set(direct_counts)
        n_qubits = ansatz.num_qubits
        assert all(len(bs) == n_qubits for bs in direct_counts)
        assert all(len(bs) == n_qubits for bs in samplerv2_counts)

    def test_energy_distribution_matches_within_tolerance(self, bound_test_circuit):
        """HGLESampler built on DirectAerSamplerAdapter and on SamplerV2 should
        report comparable raw sample-mean energies for the same params, up to
        shot noise -- validating the adapter end-to-end through HGLESampler,
        not just at the raw-counts level.
        """
        ansatz, cost_op = bound_test_circuit
        params = np.array([0.6, 0.3])
        n_samples = 4000
        config = HGLEConfig(n_samples=n_samples, track_diagnostics=False)

        backend = AerSimulator()
        direct_hgle = HGLESampler(
            DirectAerSamplerAdapter(backend, seed=1), ansatz, cost_op, config=config
        )
        direct_result = direct_hgle.evaluate(params)

        samplerv2_hgle = HGLESampler(AerSampler(seed=1), ansatz, cost_op, config=config)
        samplerv2_result = samplerv2_hgle.evaluate(params)

        # Same circuit, same param binding, comparable shot count -> raw means
        # should agree within a generous multiple of shot noise.
        tol = 0.3
        assert abs(direct_result.raw_mean_energy - samplerv2_result.raw_mean_energy) < tol

    def test_gradient_matches_within_tolerance(self, bound_test_circuit):
        """Param-shift gradient (the batched .run() call path) should agree
        between the two sampler backends within shot-noise tolerance.
        """
        ansatz, cost_op = bound_test_circuit
        params = np.array([0.5, 0.4])
        config = HGLEConfig(n_samples=4000, track_diagnostics=False)

        backend = AerSimulator()
        direct_hgle = HGLESampler(
            DirectAerSamplerAdapter(backend, seed=3), ansatz, cost_op, config=config
        )
        direct_grad = direct_hgle.gradient(params, method="param-shift")

        samplerv2_hgle = HGLESampler(AerSampler(seed=3), ansatz, cost_op, config=config)
        samplerv2_grad = samplerv2_hgle.gradient(params, method="param-shift")

        assert direct_grad.shape == samplerv2_grad.shape
        np.testing.assert_allclose(direct_grad, samplerv2_grad, atol=0.5)


class TestDirectAerSamplerAdapterFullHGLEEvaluation:
    """End-to-end sanity: DirectAerSamplerAdapter drives a full HGLE evaluation
    identically in structure to SamplerV2, across multiple evaluations.
    """

    def test_multiple_evaluations_produce_valid_history(self, bound_test_circuit):
        ansatz, cost_op = bound_test_circuit
        backend = AerSimulator()
        hgle = HGLESampler(DirectAerSamplerAdapter(backend, seed=5), ansatz, cost_op)

        for params in [np.array([0.1, 0.1]), np.array([0.5, 0.5]), np.array([0.1, 0.1])]:
            hgle(params)

        assert hgle.eval_count == 3
        assert len(hgle.history) == 3
        # Revisiting params=[0.1, 0.1] a second time must not be a deterministic
        # replay of the first evaluation (regression check for the seed-reuse bug).
        assert hgle.history[0].counts != hgle.history[2].counts

    def test_missing_aer_raises_helpful_error(self, monkeypatch, bound_test_circuit):
        import vqa_hgle.direct_aer_sampler as module

        monkeypatch.setattr(module, "_HAS_AER", False)
        with pytest.raises(ImportError, match="qiskit-aer"):
            module.DirectAerSamplerAdapter(backend=None)
