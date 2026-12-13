# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for QFI estimation backends and the per-axis sinusoid model fit."""

from __future__ import annotations

import numpy as np
import pytest

from vqa_hgle.optimizers.qfi.axis_model import AxisModel, fit_axis_model


class TestFitAxisModel:
    """Tests for fit_axis_model against a verified H2 oracle.

    Oracle values below are computed directly from the real ansatz/
    Hamiltonian in qfi_trust_region_vqa/listings/qiskit_h2_hamiltonian_ansatz.py
    via qiskit.primitives.StatevectorEstimator -- NOT copied from the paper's
    printed closed-form/table values. The paper's own closed_form_cost has a
    sign error on the cos(theta1)*(1+cos(theta2)) coefficient (should be
    -0.397937, printed as +0.3979374), which flips the sign of the axis-1 D
    coefficient relative to what's printed in the paper. A/B are unaffected
    and match the paper's printed values exactly.
    """

    @pytest.fixture
    def h2_setup(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit
        from qiskit.primitives import StatevectorEstimator
        from qiskit.quantum_info import SparsePauliOp

        hamiltonian = SparsePauliOp.from_list(
            [
                ("II", -1.052373),
                ("ZI", 0.397937),
                ("IZ", -0.397937),
                ("ZZ", -0.011280),
                ("XX", 0.180931),
            ]
        )
        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.x(0)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.ry(theta2, 1)
        ansatz.x(0)

        estimator = StatevectorEstimator()

        def energy(theta):
            job = estimator.run([(ansatz, hamiltonian, list(theta))])
            return float(job.result()[0].data.evs)

        return energy, ansatz

    def test_axis_0_model(self, h2_setup):
        """Verified oracle: A=-1.044397, B=-0.127938, D=+0.679321."""
        energy, _ = h2_setup
        x0 = np.array([np.pi / 2, np.pi / 4])
        model = fit_axis_model(energy, x0, axis=0)

        assert isinstance(model, AxisModel)
        np.testing.assert_allclose(model.A, -1.044397, atol=1e-5)
        np.testing.assert_allclose(model.B, -0.127938, atol=1e-5)
        np.testing.assert_allclose(model.D, 0.679321, atol=1e-5)

    def test_axis_1_model(self, h2_setup):
        """Verified oracle: A=-1.052373, B=-0.119961, D=0.119961."""
        energy, _ = h2_setup
        x0 = np.array([np.pi / 2, np.pi / 4])
        model = fit_axis_model(energy, x0, axis=1)

        np.testing.assert_allclose(model.A, -1.052373, atol=1e-5)
        np.testing.assert_allclose(model.B, -0.119961, atol=1e-5)
        np.testing.assert_allclose(model.D, 0.119961, atol=1e-5)

    def test_reuses_f_center(self, h2_setup):
        """Passing f_center should avoid re-evaluating bb_func at x."""
        energy, _ = h2_setup
        x0 = np.array([np.pi / 2, np.pi / 4])
        calls = {"count": 0}

        def counting_energy(x):
            calls["count"] += 1
            return energy(x)

        f0 = counting_energy(x0)
        calls["count"] = 0
        fit_axis_model(counting_energy, x0, axis=0, f_center=f0)

        assert calls["count"] == 2  # only the two shifted evals, not the center

    def test_non_pi_half_shift(self):
        """Generic (non-pi/2) shift path should still exactly fit a sinusoid.

        The model is expressed relative to the offset from the fit point
        (AxisModel's documented convention: theta=0 recovers C(x)), so the
        underlying absolute-angle function used here must be probed at the
        same x0 the model is fit at for A, B, D to come out as the raw
        coefficients of that absolute-angle sinusoid.
        """

        def cost(x):
            return 0.5 + 0.3 * np.cos(x[0]) - 0.2 * np.sin(x[0])

        x0 = np.array([0.0])
        model = fit_axis_model(cost, x0, axis=0, shift=0.3)

        np.testing.assert_allclose(model.A, 0.5, atol=1e-8)
        np.testing.assert_allclose(model.B, 0.3, atol=1e-8)
        np.testing.assert_allclose(model.D, -0.2, atol=1e-8)

    def test_zero_shift_raises(self):
        """A shift with sin(shift) == 0 cannot solve for D and must raise."""

        def cost(x):
            return np.cos(x[0])

        with pytest.raises(ValueError):
            fit_axis_model(cost, np.array([0.0]), axis=0, shift=np.pi)


class TestQFILincombQGT:
    """Tests for qfi_lincomb_qgt against exact closed-form QFI matrices."""

    def test_h2_ansatz_identity_qfi(self):
        """The H2 ansatz's QFI is exactly F = I at every parameter point.

        (X-RY(theta1)-CNOT-RY(theta2)-X: each RY generator has unit norm
        and the two parameters address orthogonal, uncorrelated directions
        in state space for this specific circuit.)
        """
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        from vqa_hgle.qfi import qfi_lincomb_qgt

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.x(0)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.ry(theta2, 1)
        ansatz.x(0)

        for point in (
            [np.pi / 2, np.pi / 4],
            [0.1, 2.5],
            [-1.0, 1.0],
        ):
            f_mat = qfi_lincomb_qgt(ansatz, np.array(point))
            np.testing.assert_allclose(f_mat, np.eye(2), atol=1e-8)

    def test_worked_example_diag_qfi(self):
        """RY(theta1)-CNOT-RZ(theta2) circuit: F = diag(1, sin^2(theta1))."""
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        from vqa_hgle.qfi import qfi_lincomb_qgt

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.rz(theta2, 1)

        for t1 in (0.3, 1.0, 2.0):
            f_mat = qfi_lincomb_qgt(ansatz, np.array([t1, 0.5]))
            expected = np.diag([1.0, np.sin(t1) ** 2])
            np.testing.assert_allclose(f_mat, expected, atol=1e-6)


class TestQFIManualOverlap:
    """Tests for qfi_manual_overlap, cross-checked against qfi_lincomb_qgt."""

    def test_h2_ansatz_identity_qfi(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        from vqa_hgle.qfi import qfi_manual_overlap

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.x(0)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.ry(theta2, 1)
        ansatz.x(0)

        f_mat = qfi_manual_overlap(ansatz, np.array([np.pi / 2, np.pi / 4]))
        np.testing.assert_allclose(f_mat, np.eye(2), atol=1e-3)

    def test_worked_example_diag_qfi(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        from vqa_hgle.qfi import qfi_manual_overlap

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.rz(theta2, 1)

        f_mat = qfi_manual_overlap(ansatz, np.array([1.0, 0.5]))
        expected = np.diag([1.0, np.sin(1.0) ** 2])
        np.testing.assert_allclose(f_mat, expected, atol=1e-3)

    def test_off_diagonal_circuit_matches_lincomb_qgt(self):
        """Two RY rotations on the same qubit give a genuinely off-diagonal
        QFI (F = [[1, 1], [1, 1]]): the two parameters address the exact
        same rotation generator, so they are maximally correlated.

        This regression-tests the off-diagonal stencil fix directly: the
        previous (paper-derived) formula produced [[1, 2], [2, 1]] then,
        after a first incorrect fix attempt, [[1, -1], [-1, 1]].
        """
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        from vqa_hgle.qfi import qfi_lincomb_qgt, qfi_manual_overlap

        a = Parameter("a")
        b = Parameter("b")
        ansatz = QuantumCircuit(1)
        ansatz.ry(a, 0)
        ansatz.ry(b, 0)

        point = np.array([0.4, -0.7])
        f_manual = qfi_manual_overlap(ansatz, point)
        f_reference = qfi_lincomb_qgt(ansatz, point)

        np.testing.assert_allclose(f_manual, [[1.0, 1.0], [1.0, 1.0]], atol=1e-3)
        np.testing.assert_allclose(f_manual, f_reference, atol=1e-3)

    @pytest.mark.parametrize("seed", range(5))
    def test_off_diagonal_circuit_random_points(self, seed):
        """Cross-check manual_overlap vs lincomb_qgt at random points."""
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        from vqa_hgle.qfi import qfi_lincomb_qgt, qfi_manual_overlap

        a = Parameter("a")
        b = Parameter("b")
        ansatz = QuantumCircuit(1)
        ansatz.ry(a, 0)
        ansatz.ry(b, 0)

        rng = np.random.default_rng(seed)
        point = rng.uniform(-np.pi, np.pi, 2)

        f_manual = qfi_manual_overlap(ansatz, point)
        f_reference = qfi_lincomb_qgt(ansatz, point)

        np.testing.assert_allclose(f_manual, f_reference, atol=1e-3)


class TestSignConventionRegression:
    """Guards against reintroducing the paper reference code's abs(B_j) bug.

    The paper's reference fit_gradient_and_diagonal_model builds
    M = diag(abs(B_j)), which silently flips the curvature sign whenever
    B_j > 0 (a locally dome-shaped axis), routing the subproblem solver
    into the interior Newton branch when it should instead fall through
    to the boundary/secular-equation branch. The correct convention is
    M_jj = -B_j, treated honestly (M_jj <= 0 means "not interior"), which
    is what qfi_tr._fit_gradient_and_diagonal_model implements.
    """

    def test_dome_shaped_axis_is_not_treated_as_interior(self):
        from vqa_hgle.optimizers.qfi.qfi_tr import (
            _fit_gradient_and_diagonal_model,
        )

        # A dome-shaped axis: C(theta) = cos(theta) has B > 0 at theta=0
        # (a local maximum of the cosine term), so the correct M_jj = -B_j
        # must be negative (not interior), while abs(B_j) would incorrectly
        # report a positive (interior-looking) curvature.
        def dome(x):
            return float(np.cos(x[0]))

        x0 = np.array([0.0])
        _g, m_diag, _, _ = _fit_gradient_and_diagonal_model(
            dome, x0, n=1, shift=np.pi / 2, f_center=dome(x0)
        )

        # B_0 = cos(0) - 0.5*(cos(pi/2)+cos(-pi/2)) = 1.0 - 0 = 1.0 > 0
        # Correct: M_00 = -B_0 = -1.0 (not interior)
        # Buggy (abs): M_00 = abs(B_0) = 1.0 (incorrectly "interior")
        assert m_diag[0] < 0
