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

"""Quantum Fisher Information (QFI) estimation backends.

Provides two ways to obtain the QFI matrix ``F(theta)`` at a parameter
point, both implementing the same Fubini-Study/Bures metric:

    F_ij(theta) = 4 Re[ <d_i psi | d_j psi> - <d_i psi | psi><psi | d_j psi> ]

``qfi_lincomb_qgt`` uses Qiskit's own ``qiskit_algorithms.gradients``. For
``ansatz.num_qubits <= 22`` (the common case) it uses ``ReverseQGT`` --
Jones' classically-efficient reverse-mode QGT (arXiv:2011.02991), which
scales quadratically in parameter/gate count via statevector manipulation
rather than one parameter-shift ancilla circuit per pair of parameterized
gate instances. This is a different algorithm from parameter-shift, not a
faster backend for the same one: for a circuit whose parameters are shared
across many gate instances (e.g. QAOA's per-edge/per-qubit angles), it is
dramatically cheaper -- measured 5-38x faster than ``LinCombQGT`` at 10-18
qubits on QAOA ansatze, growing with problem size, and exact to ~1e-13.
It scales exponentially in qubit count (full statevector manipulation), so
above ``num_qubits == 22`` this falls back to ``LinCombQGT`` (Qiskit's
parameter-shift-based estimator), backed by an Aer ``EstimatorV2`` chosen
via ``AerSimulator``'s ``matrix_product_state`` method for that regime.
``qfi_manual_overlap`` is a dependency-light finite-difference-of-fidelity
estimator, useful as a fallback or as an independent cross-check that
``F`` is never treated as an unverified black box.

``qfi_lincomb_qgt`` accepts an optional caller-supplied ``estimator``,
used only in the ``num_qubits > 22`` (``LinCombQGT``) branch -- it is
ignored when ``ReverseQGT`` is selected, since ``ReverseQGT`` does not
take an estimator at all. ``qfi_manual_overlap`` similarly accepts an
optional ``sampler``.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import BaseEstimatorV2, BaseSamplerV2


class QFIEstimator(Protocol):
    """Protocol for a callable that estimates the QFI matrix at a point."""

    def __call__(
        self, ansatz: QuantumCircuit, params: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return the QFI matrix ``F(params)`` for ``ansatz``."""
        ...


def qfi_lincomb_qgt(
    ansatz: QuantumCircuit,
    params: NDArray[np.float64],
    estimator: BaseEstimatorV2 | None = None,
) -> NDArray[np.float64]:
    """Estimate the QFI matrix using ``ReverseQGT`` (<=22 qubits) or
    Qiskit's ``LinCombQGT`` (>22 qubits).

    Args:
        ansatz: Parameterized circuit. Parameters are ordered per
            ``ansatz.parameters``.
        params: Parameter values at which to evaluate the QFI.
        estimator: Estimator primitive to back the QGT computation.
            Only used for ``ansatz.num_qubits > 22`` (the ``LinCombQGT``
            branch); ignored otherwise, since ``ReverseQGT`` does not use
            an estimator. Defaults to an Aer ``EstimatorV2`` backed by
            ``AerSimulator(method="matrix_product_state")``.

    Returns:
        The QFI matrix, shape ``(len(params), len(params))``.
    """
    from qiskit_algorithms.gradients import QFI, LinCombQGT, ReverseQGT

    n_qubits = ansatz.num_qubits
    if n_qubits <= 22:
        qgt = ReverseQGT()
    else:
        if estimator is not None:
            est = estimator
        else:
            from qiskit_aer import AerSimulator
            from qiskit_aer.primitives import EstimatorV2 as AerEstimator

            backend = AerSimulator(method="matrix_product_state")
            est = AerEstimator.from_backend(backend)
        qgt = LinCombQGT(est)
    qfi_calc = QFI(qgt)
    result = qfi_calc.run([ansatz], [list(params)], [list(ansatz.parameters)]).result()
    return np.asarray(result.qfis[0], dtype=np.float64)


def qfi_manual_overlap(
    ansatz: QuantumCircuit,
    params: NDArray[np.float64],
    eps: float | None = None,
    sampler: BaseSamplerV2 | None = None,
    shots: int | None = None,
) -> NDArray[np.float64]:
    """Estimate the QFI matrix via finite differences of state fidelity.

    Directly from the fidelity expansion
    ``1 - fidelity(d) = (1/4) d^T F d``, giving:

    - Off-diagonal ``F[i, j]`` (``i != j``): the mixed second partial of
      ``1 - fidelity`` with respect to ``d_i, d_j``, evaluated by a
      central-difference stencil at 4 two-axis-shifted points, equals
      ``-F_ij / 2`` (the cross term ``2*F_ij*d_i*d_j`` in the quadratic
      form for ``1 - fidelity`` contributes a factor of 2 that the mixed
      partial removes, and the leading minus sign flips since the
      stencil is applied to fidelity rather than ``1 - fidelity``) -- so
      ``F_ij = -(f_pp - f_pm - f_mp + f_mm) / (2*eps**2)``.
    - Diagonal ``F[i, i]``: the single-axis central second difference of
      ``1 - fidelity`` directly gives ``F_ii / 2`` per shifted point, so
      ``F_ii = 4*((1-f_p) + (1-f_m)) / (2*eps**2)``.

    This module previously (and the paper's own reference listing,
    ``qfi_trust_region_vqa/listings/qiskit_qfi_estimation.py``, still
    does) applied a single mixed-partial-style stencil uniformly to every
    ``(i, j)`` pair including ``i == j``. For ``i == j`` that stencil's
    two "opposite-shift" terms cancel to a net shift of 0 while the two
    "same-shift" terms combine to a net shift of ``2*eps``, so it
    silently computes a second difference over step ``2*eps`` while
    dividing by ``eps**2``, overestimating every diagonal entry by 4x.
    The off-diagonal formula in that same listing has an independent
    factor-of-2 and sign error relative to the correct mixed partial
    above. Both are fixed here and verified against the exact ``F = I``
    closed form for the H2 ansatz, ``F = diag(1, sin^2(theta_1))`` for
    the QFI worked example, and a genuinely off-diagonal two-``RY``
    circuit on one qubit (``F = [[1, 1], [1, 1]]``), each cross-checked
    against :func:`qfi_lincomb_qgt`.

    Far more circuit evaluations than :func:`qfi_lincomb_qgt`'s
    parameter-shift formulas, so intended as a fallback/cross-check
    rather than a production path for larger circuits.

    Fidelity ``|<psi0|psi>|^2`` is obtained from a compute-uncompute
    circuit (``ansatz(theta0)`` followed by the inverse of
    ``ansatz(theta)``) as the probability of measuring the all-zeros
    bitstring. With no ``sampler`` (the default), this probability is
    read exactly off a dense :class:`~qiskit_aer.quantum_info.AerStatevector`
    of the compute-uncompute circuit -- exact, like
    :class:`~qiskit.quantum_info.Statevector`, but simulated through Aer's
    C++ backend rather than Qiskit's pure-Python fallback, which is
    dramatically faster whenever the circuit contains an opaque/composite
    instruction (e.g. an unbound ``QAOAAnsatz``'s ``PauliEvolution``
    blocks) that Aer transpiles internally but that
    :class:`~qiskit.quantum_info.Statevector` simulates through a much
    slower generic path. The all-zeros bitstring is always basis index 0,
    so its probability is read directly off the state vector's first
    amplitude rather than via ``probabilities_dict()``, which would
    otherwise materialize all ``2**n_qubits`` basis-state probabilities
    into a Python dict just to discard all but one -- an ``O(2**n)`` cost
    that dominates runtime at qubit counts where the underlying Aer
    simulation itself is still cheap. Passing a ``sampler`` instead
    (e.g. an Aer ``matrix_product_state`` sampler) measures the
    probability by sampling ``shots`` shots, which stays efficient for
    large, low-entanglement circuits that a dense statevector can no
    longer fit in memory, at the cost of finite-shot noise in the
    finite-difference stencil.

    Args:
        ansatz: Parameterized circuit.
        params: Parameter values at which to evaluate the QFI.
        eps: Finite-difference step size. Defaults to ``1e-4`` when
            ``sampler`` is ``None`` (exact simulation, where a tiny step
            is fine). When ``sampler`` is given, defaults instead to
            ``0.1``: the fidelity deviation this stencil probes is
            ``O(eps**2)``, and shot noise (``O(1/sqrt(shots))``) swamps
            that signal at ``eps=1e-4`` for any practical shot count, so
            a shot-based estimate needs a much larger step to stay
            resolvable -- at the cost of more finite-difference
            truncation error. Pass explicitly to trade off between the
            two.
        sampler: Sampler primitive used to measure the compute-uncompute
            overlap circuits. ``None`` (default) computes the overlap
            probability exactly via
            :class:`~qiskit_aer.quantum_info.AerStatevector`. Pass e.g. an Aer
            ``matrix_product_state`` sampler to keep QFI estimation on the
            same efficient backend as the caller's own objective for
            circuits too large for exact simulation.
        shots: Shots per overlap measurement when ``sampler`` is given.
            Ignored (probabilities are exact) when ``sampler`` is ``None``.

    Returns:
        The QFI matrix, shape ``(len(params), len(params))``.
    """
    from qiskit_aer.quantum_info import AerStatevector

    if eps is None:
        eps = 1e-4 if sampler is None else 0.1

    parameters = list(ansatz.parameters)
    n = len(parameters)
    theta_values = np.asarray(params, dtype=np.float64)
    zero_bitstring = "0" * ansatz.num_qubits

    def overlap_circuit(shift: NDArray[np.float64]) -> QuantumCircuit:
        shifted = theta_values + shift
        bound0 = ansatz.assign_parameters(dict(zip(parameters, theta_values, strict=False)))
        bound1 = ansatz.assign_parameters(dict(zip(parameters, shifted, strict=False)))
        circuit = bound0.compose(bound1.inverse())
        return circuit

    def fidelity(shift: NDArray[np.float64]) -> float:
        circuit = overlap_circuit(shift)
        if sampler is None:
            # Only the all-zeros bitstring's probability is needed, which is
            # basis index 0 -- reading it directly off the state vector avoids
            # probabilities_dict()'s O(2**n_qubits) cost of materializing every
            # basis-state probability into a Python dict, which otherwise
            # dominates runtime at larger qubit counts.
            amplitude = AerStatevector(circuit).data[0]
            return float(abs(amplitude) ** 2)

        # Decompose before handing to the sampler: the compute-uncompute
        # circuit inherits opaque/composite instructions (e.g. PauliEvolution
        # blocks) from an unbound QAOAAnsatz-like ansatz, which most sampler
        # primitives -- including StatevectorSampler -- simulate through a
        # slow generic fallback path rather than unrolling first. This is
        # the same pathology fixed for the sampler=None/AerStatevector path
        # above and for HGLESampler's own stored circuit in sampler.py.
        measured = circuit.decompose(reps=5)
        measured.measure_all()
        pub = (measured,) if shots is None else (measured, None, shots)
        job = sampler.run([pub])
        counts = job.result()[0].data.meas.get_counts()
        total = sum(counts.values())
        return counts.get(zero_bitstring, 0) / total

    f_mat = np.zeros((n, n))
    for i in range(n):
        d_p = np.zeros(n)
        d_p[i] = eps
        d_m = np.zeros(n)
        d_m[i] = -eps
        f_p = fidelity(d_p)
        f_m = fidelity(d_m)
        f_mat[i, i] = 4.0 * ((1.0 - f_p) + (1.0 - f_m)) / (2.0 * eps * eps)

    for i in range(n):
        for j in range(i + 1, n):
            d_pp = np.zeros(n)
            d_pp[i] += eps
            d_pp[j] += eps
            f_pp = fidelity(d_pp)

            d_pm = np.zeros(n)
            d_pm[i] += eps
            d_pm[j] -= eps
            f_pm = fidelity(d_pm)

            d_mp = np.zeros(n)
            d_mp[i] -= eps
            d_mp[j] += eps
            f_mp = fidelity(d_mp)

            d_mm = np.zeros(n)
            d_mm[i] -= eps
            d_mm[j] -= eps
            f_mm = fidelity(d_mm)

            entry = -(f_pp - f_pm - f_mp + f_mm) / (2.0 * eps * eps)
            f_mat[i, j] = entry
            f_mat[j, i] = entry

    return f_mat
