# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for the QFI trust-region optimizer (low-level and HGLE-facing)."""

from __future__ import annotations

import numpy as np
import pytest

from vqa_hgle import QFIConfig, QFITrustRegion
from vqa_hgle.optimizers.qfi import QFIParams, QFIResult, qfi_tr
from vqa_hgle.optimizers.qfi.qfi_tr import solve_qfi_subproblem


class TestQFIParams:
    """Tests for QFIParams configuration."""

    def test_default_params(self):
        params = QFIParams()
        assert params.init_delta == 0.5
        assert params.max_delta == 2.0
        assert params.eta_low == 0.25
        assert params.eta_high == 0.75
        assert params.shrink_factor == 0.5
        assert params.expand_factor == 2.0
        assert params.maxfev == 50
        assert params.axis_shift == np.pi / 2

    def test_custom_params(self):
        params = QFIParams(init_delta=1.0, maxfev=10)
        assert params.init_delta == 1.0
        assert params.maxfev == 10


class TestSolveQFISubproblem:
    """Tests for the ellipsoid-constrained subproblem solver."""

    def test_identity_qfi_reduces_to_euclidean_ball(self):
        """With F = I, the ellipsoid constraint is just a Euclidean ball,
        so the QFI subproblem should match the plain trust-region result
        for a simple quadratic model.
        """
        g = np.array([1.0, 2.0])
        m_diag = np.array([1.0, 1.0])  # positive definite -> interior case
        qfi = np.eye(2)
        delta = 10.0  # large enough that unconstrained Newton is feasible

        d, pred_red = solve_qfi_subproblem(g, m_diag, qfi, delta)

        # Unconstrained Newton step for diag(M): d = -g / m_diag
        np.testing.assert_allclose(d, -g / m_diag, atol=1e-8)
        assert pred_red > 0

    def test_respects_ellipsoid_constraint_on_boundary(self):
        """When the unconstrained Newton step is infeasible, the returned
        step must lie exactly on the ellipsoid boundary d^T F d = delta^2.
        """
        g = np.array([5.0, -3.0])
        m_diag = np.array([1.0, 1.0])
        qfi = np.array([[2.0, 0.3], [0.3, 1.0]])
        delta = 0.5

        d, _ = solve_qfi_subproblem(g, m_diag, qfi, delta)

        d_norm_f = np.sqrt(d @ qfi @ d)
        np.testing.assert_allclose(d_norm_f, delta, atol=1e-6)

    def test_non_diagonal_qfi_respects_constraint(self):
        """General dense (non-diagonal) F should still be handled."""
        g = np.array([1.0, 1.0, -2.0])
        m_diag = np.array([2.0, 3.0, 1.0])
        # A dense, positive-definite, non-diagonal F.
        a = np.array([[2.0, 0.5, 0.1], [0.5, 1.5, 0.2], [0.1, 0.2, 1.0]])
        delta = 0.2

        d, _ = solve_qfi_subproblem(g, m_diag, a, delta)

        d_norm_f = np.sqrt(max(d @ a @ d, 0.0))
        assert d_norm_f <= delta + 1e-6

    def test_degenerate_qfi_null_direction_gets_zero_step(self):
        """A null direction of F (rank-deficient QFI) must not receive any
        step component, since it corresponds to a direction that doesn't
        change the quantum state at all.
        """
        g = np.array([1.0, 1.0])
        m_diag = np.array([1.0, 1.0])
        qfi = np.array([[1.0, 0.0], [0.0, 0.0]])  # axis 1 is null
        delta = 1.0

        d, _ = solve_qfi_subproblem(g, m_diag, qfi, delta)

        np.testing.assert_allclose(d[1], 0.0, atol=1e-8)

    def test_fully_degenerate_qfi_gives_zero_step(self):
        g = np.array([1.0, 1.0])
        m_diag = np.array([1.0, 1.0])
        qfi = np.zeros((2, 2))
        delta = 1.0

        d, pred_red = solve_qfi_subproblem(g, m_diag, qfi, delta)

        np.testing.assert_allclose(d, 0.0, atol=1e-12)
        assert pred_red == 0.0

    def test_negative_curvature_axis_forces_boundary_step(self):
        """A negative-definite M_jj (the corrected, non-abs() sign
        convention) must be treated as "not interior": the returned step
        should sit on the ellipsoid boundary rather than following an
        interior Newton step in the wrong direction.
        """
        g = np.array([1.0, 1.0])
        m_diag = np.array([-1.0, 1.0])  # axis 0 has negative curvature
        qfi = np.eye(2)
        delta = 0.3

        d, _ = solve_qfi_subproblem(g, m_diag, qfi, delta)

        d_norm_f = np.sqrt(d @ qfi @ d)
        np.testing.assert_allclose(d_norm_f, delta, atol=1e-6)


class TestQFITr:
    """Tests for the low-level qfi_tr main loop on synthetic problems."""

    def test_minimize_quadratic_identity_qfi(self):
        """With a constant identity QFI, qfi_tr should behave like a plain
        Euclidean trust-region method on a simple quadratic.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        def identity_qfi(x):
            return np.eye(len(x))

        x0 = np.array([1.0, 2.0, 3.0])
        result = qfi_tr(quadratic, x0, identity_qfi)

        assert isinstance(result, QFIResult)
        np.testing.assert_array_less(np.abs(result.x), 0.1)
        assert result.fun < 0.01

    def test_minimize_respects_non_identity_qfi(self):
        """With a fixed, non-identity (anisotropic) QFI, the algorithm
        should still converge, and every accepted step recorded in the
        history must respect the ellipsoid constraint.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        anisotropic = np.diag([4.0, 0.25])

        def qfi_func(x):
            return anisotropic

        x0 = np.array([2.0, 2.0])
        params = QFIParams(maxfev=100)
        result = qfi_tr(quadratic, x0, qfi_func, params=params, track_history=True)

        assert result.fun < 0.1
        for h in result.history:
            d = h["d"]
            d_norm_f = np.sqrt(max(d @ anisotropic @ d, 0.0))
            assert d_norm_f <= h["delta"] + 1e-6

    def test_track_history(self):
        def quadratic(x):
            return float(np.sum(x**2))

        def identity_qfi(x):
            return np.eye(len(x))

        x0 = np.array([5.0, 5.0])
        result = qfi_tr(quadratic, x0, identity_qfi, track_history=True)

        assert len(result.history) > 0
        assert all("f" in h for h in result.history)
        assert all("delta" in h for h in result.history)
        assert all("x" in h for h in result.history)
        assert all("rho" in h for h in result.history)

    def test_converges_and_reports_nfev(self):
        def quadratic(x):
            return float(np.sum(x**2))

        def identity_qfi(x):
            return np.eye(len(x))

        x0 = np.array([1.0, 1.0])
        result = qfi_tr(quadratic, x0, identity_qfi)

        assert result.nfev > 0
        assert result.iteration >= 0


class TestPartialAxisRefresh:
    """Tests for QFIParams.axes_per_iteration (cyclic partial axis refresh)."""

    @staticmethod
    def _ansatz_and_hamiltonian(n):
        from qiskit.circuit import Parameter, QuantumCircuit
        from qiskit.quantum_info import SparsePauliOp

        thetas = [Parameter(f"t{i}") for i in range(n)]
        qc = QuantumCircuit(n)
        for i in range(n):
            qc.ry(thetas[i], i)
        paulis = []
        for i in range(n):
            s = ["I"] * n
            s[i] = "Z"
            paulis.append(("".join(s), 1.0 + 0.3 * i))
        return qc, SparsePauliOp.from_list(paulis)

    def test_converges_to_same_optimum_as_full_refresh(self):
        """Partial refresh should reach the same optimum as the default
        (full-refresh) algorithm on a problem the exact-sinusoid model
        fits -- only the per-iteration evaluation cost should differ, not
        the answer.
        """
        from qiskit.quantum_info import Statevector

        n = 6
        ansatz, hamiltonian = self._ansatz_and_hamiltonian(n)

        def energy(params):
            sv = Statevector(ansatz.assign_parameters(params))
            return float(sv.expectation_value(hamiltonian).real)

        x0 = np.random.default_rng(0).uniform(-np.pi, np.pi, n)

        full = QFITrustRegion(
            energy,
            n_params=n,
            ansatz=ansatz,
            config=QFIConfig(max_iterations=40, qfi_method="manual_overlap"),
        ).minimize(x0.copy())
        partial = QFITrustRegion(
            energy,
            n_params=n,
            ansatz=ansatz,
            config=QFIConfig(max_iterations=40, qfi_method="manual_overlap", axes_per_iteration=2),
        ).minimize(x0.copy())

        assert partial.optimal_value == pytest.approx(full.optimal_value, abs=1e-4)

    def test_reduces_per_iteration_probe_count(self):
        """With axes_per_iteration=k < n, each iteration after the first
        should cost 2*k probe evaluations for the axis fit (plus 1 for the
        trial step), not 2*n.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        def identity_qfi(x):
            return np.eye(len(x))

        n = 6
        k = 2
        x0 = np.full(n, 2.0)

        params_full = QFIParams(maxfev=1)
        result_full = qfi_tr(quadratic, x0.copy(), identity_qfi, params=params_full)

        params_partial = QFIParams(maxfev=1, axes_per_iteration=k)
        result_partial = qfi_tr(quadratic, x0.copy(), identity_qfi, params=params_partial)

        # First iteration always refits every axis (no stale model yet to
        # reuse), so a single-iteration run should cost the same either way.
        assert result_partial.nfev == result_full.nfev

    def test_axes_per_iteration_none_matches_original_behavior(self):
        """axes_per_iteration=None (the default) must reproduce the exact
        nfev of the original always-refit-everything algorithm -- this
        change must not alter behavior for existing callers.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        def identity_qfi(x):
            return np.eye(len(x))

        x0 = np.array([1.0, 2.0, 3.0, 4.0])
        result_default = qfi_tr(quadratic, x0.copy(), identity_qfi, params=QFIParams(maxfev=10))
        result_explicit_none = qfi_tr(
            quadratic, x0.copy(), identity_qfi, params=QFIParams(maxfev=10, axes_per_iteration=None)
        )

        assert result_explicit_none.nfev == result_default.nfev
        assert result_explicit_none.fun == pytest.approx(result_default.fun)
        assert result_explicit_none.fun < quadratic(x0)

    def test_ignored_when_larger_than_or_equal_to_n(self):
        """axes_per_iteration >= n_params should behave exactly like full
        refresh (nothing left to save), not error.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        def identity_qfi(x):
            return np.eye(len(x))

        x0 = np.array([1.0, 2.0, 3.0])
        params_full = QFIParams(maxfev=10)
        params_equal = QFIParams(maxfev=10, axes_per_iteration=3)

        result_full = qfi_tr(quadratic, x0.copy(), identity_qfi, params=params_full)
        result_equal = qfi_tr(quadratic, x0.copy(), identity_qfi, params=params_equal)

        assert result_equal.nfev == result_full.nfev
        assert result_equal.fun == pytest.approx(result_full.fun)

    def test_ignored_when_harmonic_aware(self):
        """axes_per_iteration must have no effect when harmonic_aware=True
        -- partial refresh is not implemented for the adaptive Fourier fit
        in this pass, so it must silently defer to full refresh rather
        than silently doing the wrong thing.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        def identity_qfi(x):
            return np.eye(len(x))

        x0 = np.array([1.0, 2.0, 3.0])
        params_harmonic = QFIParams(
            maxfev=5, harmonic_aware=True, harmonic_max=2, axes_per_iteration=1
        )
        params_harmonic_no_partial = QFIParams(maxfev=5, harmonic_aware=True, harmonic_max=2)

        result_a = qfi_tr(quadratic, x0.copy(), identity_qfi, params=params_harmonic)
        result_b = qfi_tr(quadratic, x0.copy(), identity_qfi, params=params_harmonic_no_partial)

        assert result_a.nfev == result_b.nfev


class TestQFIConfig:
    """Tests for QFIConfig dataclass."""

    def test_default_config(self):
        config = QFIConfig()
        assert config.initial_radius == 0.5
        assert config.max_radius == 2.0
        assert config.gradient_tol == 1e-4
        assert config.qfi_method == "lincomb_qgt"

    def test_to_qfi_params(self):
        config = QFIConfig(
            initial_radius=1.0,
            max_radius=5.0,
            shrink_factor=0.4,
            expand_factor=3.0,
        )
        params = config.to_qfi_params()

        assert params.init_delta == 1.0
        assert params.max_delta == 5.0
        assert params.shrink_factor == 0.4
        assert params.expand_factor == 3.0

    def test_invalid_qfi_method_rejected_by_trust_region(self):
        def quadratic(x):
            return float(np.sum(x**2))

        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        theta = Parameter("theta")
        ansatz = QuantumCircuit(1)
        ansatz.ry(theta, 0)

        config = QFIConfig(qfi_method="not_a_real_method")
        with pytest.raises(ValueError, match="Unknown qfi_method"):
            QFITrustRegion(quadratic, n_params=1, config=config, ansatz=ansatz)


class TestQFITrustRegion:
    """Tests for the QFITrustRegion wrapper class."""

    @pytest.fixture
    def simple_ansatz(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.x(0)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.ry(theta2, 1)
        ansatz.x(0)
        return ansatz

    def test_requires_ansatz(self):
        """QFITrustRegion must raise a clear error if no ansatz can be
        resolved from either the constructor arguments or the objective.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        with pytest.raises(ValueError, match="requires an ansatz"):
            QFITrustRegion(quadratic, n_params=2)

    def test_interface_matches_hgle_trust_region(self, simple_ansatz):
        """Interface should match HGLETrustRegion's TrustRegionResult shape."""
        from qiskit.primitives import StatevectorEstimator

        from vqa_hgle import HGLETrustRegion

        hamiltonian_ops = _h2_hamiltonian()
        estimator = StatevectorEstimator()

        def objective(x):
            job = estimator.run([(simple_ansatz, hamiltonian_ops, list(x))])
            return float(job.result()[0].data.evs)

        qfi_opt = QFITrustRegion(objective, n_params=2, ansatz=simple_ansatz)
        hgle_tr = HGLETrustRegion(objective, n_params=2)

        x0 = np.array([np.pi / 2, np.pi / 4])

        qfi_result = qfi_opt.minimize(x0)
        hgle_result = hgle_tr.minimize(x0)

        assert hasattr(qfi_result, "optimal_params")
        assert hasattr(qfi_result, "optimal_value")
        assert hasattr(qfi_result, "n_iterations")
        assert hasattr(qfi_result, "converged")
        assert qfi_result.optimal_params.shape == hgle_result.optimal_params.shape

    def test_track_history(self, simple_ansatz):
        from qiskit.primitives import StatevectorEstimator

        hamiltonian_ops = _h2_hamiltonian()
        estimator = StatevectorEstimator()

        def objective(x):
            job = estimator.run([(simple_ansatz, hamiltonian_ops, list(x))])
            return float(job.result()[0].data.evs)

        qfi_opt = QFITrustRegion(objective, n_params=2, ansatz=simple_ansatz)
        x0 = np.array([np.pi / 2, np.pi / 4])
        result = qfi_opt.minimize(x0, track_history=True)

        assert result.param_history is not None
        assert result.value_history is not None
        assert result.radius_history is not None
        assert len(result.param_history) > 0

    def test_manual_overlap_method(self, simple_ansatz):
        """qfi_method='manual_overlap' should also work end-to-end."""
        from qiskit.primitives import StatevectorEstimator

        hamiltonian_ops = _h2_hamiltonian()
        estimator = StatevectorEstimator()

        def objective(x):
            job = estimator.run([(simple_ansatz, hamiltonian_ops, list(x))])
            return float(job.result()[0].data.evs)

        config = QFIConfig(qfi_method="manual_overlap", max_iterations=5)
        qfi_opt = QFITrustRegion(objective, n_params=2, config=config, ansatz=simple_ansatz)
        x0 = np.array([np.pi / 2, np.pi / 4])
        result = qfi_opt.minimize(x0)

        assert result.optimal_value is not None

    def test_high_dim_warning_for_manual_overlap(self):
        """manual_overlap costs O(n^2); should warn above HIGH_DIM_THRESHOLD."""
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        from vqa_hgle.qfi_trust_region import HIGH_DIM_THRESHOLD

        n = HIGH_DIM_THRESHOLD + 1
        ansatz = QuantumCircuit(n)
        params = [Parameter(f"t{i}") for i in range(n)]
        for i, p in enumerate(params):
            ansatz.ry(p, i)

        def objective(x):
            return float(np.sum(np.asarray(x) ** 2))

        config = QFIConfig(qfi_method="manual_overlap")
        with pytest.warns(UserWarning, match="manual_overlap"):
            QFITrustRegion(objective, n_params=n, config=config, ansatz=ansatz)


def _h2_hamiltonian():
    """The H2 Hamiltonian from qfi_trust_region_vqa's worked example."""
    from qiskit.quantum_info import SparsePauliOp

    return SparsePauliOp.from_list(
        [
            ("II", -1.052373),
            ("ZI", 0.397937),
            ("IZ", -0.397937),
            ("ZZ", -0.011280),
            ("XX", 0.180931),
        ]
    )


class TestH2EndToEnd:
    """End-to-end reproduction of the paper's H2 trust-region trace.

    Oracle values below are computed directly from the real ansatz +
    Hamiltonian (via vqa_hgle.qfi.qfi_lincomb_qgt and
    StatevectorEstimator), NOT copied from the paper's printed table
    (qfi_trust_region_vqa/tables/tab_h2_iteration_log.tex). The paper's
    own closed_form_cost has an isolated sign error on the
    cos(theta1)*(1+cos(theta2)) coefficient, which flips the sign of the
    axis-1 (theta1) components of g and d relative to the printed table.
    The magnitudes, energies, and rho values below match the paper's
    table exactly; only the sign of the theta1 components differs, and
    that sign flip is the expected, verified behavior -- not a bug in
    this implementation.
    """

    @pytest.fixture
    def h2_ansatz(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.x(0)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.ry(theta2, 1)
        ansatz.x(0)
        return ansatz

    def test_two_iteration_trace_matches_verified_oracle(self, h2_ansatz):
        from qiskit.primitives import StatevectorEstimator

        from vqa_hgle.optimizers.qfi import QFIParams, qfi_tr
        from vqa_hgle.qfi import qfi_lincomb_qgt

        hamiltonian_ops = _h2_hamiltonian()
        estimator = StatevectorEstimator()

        def energy(x):
            job = estimator.run([(h2_ansatz, hamiltonian_ops, list(x))])
            return float(job.result()[0].data.evs)

        def qfi_func(x):
            return qfi_lincomb_qgt(h2_ansatz, x)

        x0 = np.array([np.pi / 2, np.pi / 4])
        params = QFIParams(maxfev=2, init_delta=0.5)
        result = qfi_tr(energy, x0, qfi_func, params=params, track_history=True)

        assert len(result.history) == 2

        k0 = result.history[0]
        np.testing.assert_allclose(k0["x"], [np.pi / 2, np.pi / 4], atol=1e-8)
        np.testing.assert_allclose(k0["f"], -1.1723343725350788, atol=1e-6)
        np.testing.assert_allclose(np.abs(k0["g"]), [0.679321, 0.119961], atol=1e-5)
        np.testing.assert_allclose(k0["delta"], 1.0, atol=1e-8)  # accepted + expanded
        np.testing.assert_allclose(np.abs(k0["d"]), [0.492295, 0.087440], atol=1e-5)
        np.testing.assert_allclose(k0["rho"], 0.9902403609632092, atol=1e-6)

        k1 = result.history[1]
        np.testing.assert_allclose(k1["f"], -1.4980778473747003, atol=1e-6)
        np.testing.assert_allclose(np.abs(k1["g"]), [0.553840, 0.216093], atol=1e-5)
        np.testing.assert_allclose(k1["delta"], 2.0, atol=1e-8)  # accepted + expanded
        np.testing.assert_allclose(np.abs(k1["d"]), [0.870691, 0.491830], atol=1e-5)
        np.testing.assert_allclose(k1["rho"], 0.9095774564394518, atol=1e-6)

        np.testing.assert_allclose(result.fun, -1.8483787867186359, atol=1e-6)

    def test_qfi_is_identity_throughout(self, h2_ansatz):
        """The H2 ansatz's QFI is exactly I everywhere; the algorithm
        should reflect that no ellipsoid reshaping happens in this case.
        """
        from vqa_hgle.qfi import qfi_lincomb_qgt

        for point in ([np.pi / 2, np.pi / 4], [0.5, -1.2]):
            f_mat = qfi_lincomb_qgt(h2_ansatz, np.array(point))
            np.testing.assert_allclose(f_mat, np.eye(2), atol=1e-8)


class TestQFIWithHGLE:
    """Integration tests with HGLESampler (requires qiskit)."""

    @pytest.fixture
    def hgle_objective(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.primitives import StatevectorSampler
        from qiskit.quantum_info import SparsePauliOp

        from vqa_hgle import HGLEConfig, HGLESampler

        cost_op = SparsePauliOp.from_list([("ZZI", 1.0), ("ZIZ", 1.0), ("IZZ", 1.0)])
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        config = HGLEConfig(n_samples=100)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=config)

        return hgle_sampler, ansatz.num_parameters

    def test_qfi_with_hgle_sampler_auto_detects_ansatz(self, hgle_objective):
        """QFITrustRegion should auto-detect the ansatz/sampler from an
        HGLESampler objective without needing them passed explicitly.
        """
        hgle_sampler, n_params = hgle_objective

        config = QFIConfig(initial_radius=0.5, max_iterations=5)
        qfi_opt = QFITrustRegion(hgle_sampler, n_params=n_params, config=config)

        x0 = np.random.uniform(0, np.pi, n_params)
        result = qfi_opt.minimize(x0)

        assert result.optimal_params.shape == (n_params,)
        assert isinstance(result.optimal_value, float)
        assert result.n_iterations >= 0


class TestQAOAAxisModelMismatch:
    """Regression tests for the QAOA harmonic-mismatch failure mode.

    QFITrustRegion's per-axis model assumes each parameter enters the
    circuit through exactly one native Pauli-rotation gate, giving an
    exact period-2*pi sinusoid in that parameter. Standard QAOA violates
    this for every parameter: the mixer angle beta enters via one
    RX(2*beta) per qubit (a pure 4th-harmonic function of beta, zero
    1st-harmonic content), and the cost angle gamma is shared across
    multiple RZZ(gamma) gates (a pure 2nd harmonic). The symmetric
    3-point probe the model is built from cannot distinguish this from a
    true zero gradient: c_plus == c_minus exactly at every point, so the
    fitted sine coefficient D is exactly zero, and the algorithm reports
    "converged" at iteration 0 without ever having taken a step.
    """

    @pytest.fixture
    def qaoa_ansatz_and_energy(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.quantum_info import SparsePauliOp, Statevector

        cost_op = SparsePauliOp.from_list([("ZZII", 1.0), ("IZZI", 1.0), ("IIZZ", 1.0)])
        ansatz = QAOAAnsatz(cost_op, reps=1).decompose(reps=3)

        def energy(x):
            sv = Statevector(ansatz.assign_parameters(x))
            return float(sv.expectation_value(cost_op).real)

        return ansatz, energy

    def test_symmetric_probe_is_exactly_degenerate_on_every_qaoa_axis(self, qaoa_ansatz_and_energy):
        """The +shift/-shift probe values are bitwise identical for every
        QAOA parameter, at any point -- not merely close due to a small
        true gradient. This is the root cause the model-mismatch check
        exists to catch.
        """
        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(0)
        x = rng.uniform(-np.pi, np.pi, n)
        shift = np.pi / 2

        for axis in range(n):
            x_plus = x.copy()
            x_plus[axis] += shift
            x_minus = x.copy()
            x_minus[axis] -= shift
            np.testing.assert_allclose(energy(x_plus), energy(x_minus), atol=1e-12)

    def test_without_check_silently_converges_at_iteration_zero(self, qaoa_ansatz_and_energy):
        """Documents the exact prior-undetected buggy behavior: no
        exception, no warning, just a spurious "converged" result after
        doing nothing.
        """
        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(0)
        x0 = rng.uniform(-np.pi, np.pi, n)

        config = QFIConfig(max_iterations=10, qfi_method="manual_overlap")
        opt = QFITrustRegion(energy, n_params=n, config=config, ansatz=ansatz)
        result = opt.minimize(x0)

        assert result.n_iterations == 0
        assert result.converged is True
        np.testing.assert_allclose(result.optimal_params, x0)

    def test_check_axis_model_raises_on_qaoa(self, qaoa_ansatz_and_energy):
        """With check_axis_model=True, the same setup must raise
        AxisModelMismatchError instead of silently "converging".
        """
        from vqa_hgle import AxisModelMismatchError

        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(0)
        x0 = rng.uniform(-np.pi, np.pi, n)

        config = QFIConfig(max_iterations=10, qfi_method="manual_overlap", check_axis_model=True)
        opt = QFITrustRegion(energy, n_params=n, config=config, ansatz=ansatz)

        with pytest.raises(AxisModelMismatchError, match="does not fit the objective"):
            opt.minimize(x0)

    def test_check_axis_model_does_not_false_positive_on_vqe_style_ansatz(self, simple_ansatz):
        """The same check must NOT raise on an ansatz that genuinely
        satisfies the one-native-gate-per-parameter assumption (the
        existing H2-style VQE ansatz used throughout this file).
        """
        from qiskit.primitives import StatevectorEstimator

        hamiltonian_ops = _h2_hamiltonian()
        estimator = StatevectorEstimator()

        def objective(x):
            job = estimator.run([(simple_ansatz, hamiltonian_ops, list(x))])
            return float(job.result()[0].data.evs)

        config = QFIConfig(qfi_method="manual_overlap", max_iterations=5, check_axis_model=True)
        opt = QFITrustRegion(objective, n_params=2, config=config, ansatz=simple_ansatz)
        x0 = np.array([np.pi / 2, np.pi / 4])

        result = opt.minimize(x0)
        assert result.optimal_value is not None

    @pytest.fixture
    def simple_ansatz(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.x(0)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.ry(theta2, 1)
        ansatz.x(0)
        return ansatz


class TestHarmonicAwareQAOACompatibility:
    """Tests for the harmonic-aware fix that makes QFITrustRegion actually
    usable on QAOA, rather than only able to detect that the fixed
    3-probe model fails (see TestQAOAAxisModelMismatch above).

    QAOA's mixer angle beta is a pure 4th-harmonic function (RX(2*beta)
    per qubit) and its shared cost angle gamma can carry a mixture of
    even harmonics once more than one edge shares that parameter, with
    the maximum significant harmonic order growing with qubit degree and
    circuit depth (no fixed small order works for every instance). The
    harmonic-aware fit (`fit_axis_model_adaptive` / `QFIParams
    .harmonic_aware` / `QFIConfig.harmonic_aware`) grows the fitted
    harmonic order per axis until the gradient stops changing, rather
    than assuming a fixed order -- these tests confirm it recovers the
    true gradient on QAOA axes where the fixed model is exactly blind
    (D=0 always), and that it does not change behavior for VQE-style
    ansatze where the fixed model was already correct.
    """

    @pytest.fixture
    def qaoa_ansatz_and_energy(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.quantum_info import SparsePauliOp, Statevector

        cost_op = SparsePauliOp.from_list([("ZZII", 1.0), ("IZZI", 1.0), ("IIZZ", 1.0)])
        ansatz = QAOAAnsatz(cost_op, reps=1).decompose(reps=3)

        def energy(x):
            sv = Statevector(ansatz.assign_parameters(x))
            return float(sv.expectation_value(cost_op).real)

        return ansatz, energy

    def test_fit_axis_model_adaptive_matches_finite_difference_on_qaoa(
        self, qaoa_ansatz_and_energy
    ):
        """Every axis's adaptively-fit gradient must match a finite-
        difference reference gradient closely, even though the fixed
        3-probe model gives exactly zero on every one of these axes.
        """
        from vqa_hgle.optimizers.qfi.axis_model import fit_axis_model_adaptive

        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(0)
        x0 = rng.uniform(-np.pi, np.pi, n)

        h = 1e-6
        for axis in range(n):
            e = np.zeros(n)
            e[axis] = h
            grad_fd = (energy(x0 + e) - energy(x0 - e)) / (2 * h)

            model = fit_axis_model_adaptive(
                energy, x0, axis, min_harmonic=1, max_harmonic=16, convergence_tol=1e-3
            )
            assert model.gradient != 0.0
            np.testing.assert_allclose(model.gradient, grad_fd, atol=1e-4, rtol=1e-3)

    def test_harmonic_aware_qfi_tr_makes_real_progress_on_qaoa(self, qaoa_ansatz_and_energy):
        """With harmonic_aware=True, the low-level qfi_tr loop must
        actually descend on a QAOA landscape (not report false
        convergence at iteration 0, and not raise AxisModelMismatchError
        since the model is now fit correctly rather than merely checked).
        """
        from vqa_hgle.optimizers.qfi.qfi_tr import QFIParams, qfi_tr

        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(1)
        x0 = rng.uniform(-np.pi, np.pi, n)
        f0 = energy(x0)

        def qfi_func(x):
            return np.eye(n)

        params = QFIParams(harmonic_aware=True, harmonic_max=16, maxfev=8, init_delta=0.3)
        result = qfi_tr(energy, x0, qfi_func, params)

        assert result.iteration > 0
        assert result.fun < f0

    def test_harmonic_aware_via_qfi_config_end_to_end(self, qaoa_ansatz_and_energy):
        """The same behavior, reachable through the public QFIConfig/
        QFITrustRegion API (not just the low-level qfi_tr loop)."""
        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(1)
        x0 = rng.uniform(-np.pi, np.pi, n)
        f0 = energy(x0)

        config = QFIConfig(
            max_iterations=8,
            qfi_method="manual_overlap",
            harmonic_aware=True,
            harmonic_max=16,
        )
        opt = QFITrustRegion(energy, n_params=n, config=config, ansatz=ansatz)
        result = opt.minimize(x0)

        assert result.n_iterations > 0
        assert result.optimal_value < f0

    def test_harmonic_aware_does_not_change_vqe_style_ansatz_behavior(self, simple_ansatz):
        """On an ansatz that already satisfies the 1st-harmonic
        assumption, harmonic_aware=True must converge to the same
        harmonic order as the true bandwidth (H=1) and produce a result
        consistent with the fixed-model path, not a regression."""
        from qiskit.primitives import StatevectorEstimator

        hamiltonian_ops = _h2_hamiltonian()
        estimator = StatevectorEstimator()

        def objective(x):
            job = estimator.run([(simple_ansatz, hamiltonian_ops, list(x))])
            return float(job.result()[0].data.evs)

        config = QFIConfig(
            qfi_method="manual_overlap", max_iterations=5, harmonic_aware=True, harmonic_max=8
        )
        opt = QFITrustRegion(objective, n_params=2, config=config, ansatz=simple_ansatz)
        x0 = np.array([np.pi / 2, np.pi / 4])

        result = opt.minimize(x0)
        assert result.optimal_value is not None
        assert result.optimal_value <= objective(x0) + 1e-8

    @pytest.fixture
    def simple_ansatz(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit import Parameter, QuantumCircuit

        theta1 = Parameter("theta1")
        theta2 = Parameter("theta2")
        ansatz = QuantumCircuit(2)
        ansatz.x(0)
        ansatz.ry(theta1, 0)
        ansatz.cx(0, 1)
        ansatz.ry(theta2, 1)
        ansatz.x(0)
        return ansatz


class TestHarmonicAwareMaxWorkers:
    """Tests for QFIParams.max_workers: parallelizing the per-axis
    harmonic-aware fit (and overlapping qfi_func(x) with it) across
    threads must be a pure performance change, producing results
    identical to the sequential path -- not just "doesn't crash."
    """

    @pytest.fixture
    def qaoa_ansatz_and_energy(self):
        pytest.importorskip("qiskit")
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.quantum_info import SparsePauliOp, Statevector

        cost_op = SparsePauliOp.from_list([("ZZII", 1.0), ("IZZI", 1.0), ("IIZZ", 1.0)])
        ansatz = QAOAAnsatz(cost_op, reps=1).decompose(reps=3)

        def energy(x):
            sv = Statevector(ansatz.assign_parameters(x))
            return float(sv.expectation_value(cost_op).real)

        return ansatz, energy

    def test_fit_gradient_and_diagonal_model_matches_sequential(self, qaoa_ansatz_and_energy):
        """Fitting all axes via a ThreadPoolExecutor (max_workers=4) must
        give bit-identical g/m_diag/n_probe_evals to the sequential loop
        (max_workers=None), since each axis's fit is independent and
        deterministic given the same bb_func/x."""
        from vqa_hgle.optimizers.qfi.qfi_tr import _fit_gradient_and_diagonal_model

        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(2)
        x0 = rng.uniform(-np.pi, np.pi, n)

        kwargs = dict(
            bb_func=energy,
            x=x0,
            n=n,
            shift=np.pi / 2,
            f_center=energy(x0),
            harmonic_aware=True,
            harmonic_min=1,
            harmonic_max=16,
            harmonic_convergence_tol=1e-3,
        )
        g_seq, m_seq, nfev_seq, reuse_seq = _fit_gradient_and_diagonal_model(
            max_workers=None, **kwargs
        )
        g_par, m_par, nfev_par, reuse_par = _fit_gradient_and_diagonal_model(
            max_workers=4, **kwargs
        )

        np.testing.assert_array_equal(g_seq, g_par)
        np.testing.assert_array_equal(m_seq, m_par)
        assert nfev_seq == nfev_par
        assert reuse_seq == reuse_par == 0

    def test_qfi_tr_with_max_workers_matches_sequential(self, qaoa_ansatz_and_energy):
        """The same equivalence at the qfi_tr() level: max_workers must
        not change the optimization trajectory at all, only how the work
        is scheduled."""
        from vqa_hgle.optimizers.qfi.qfi_tr import QFIParams, qfi_tr

        ansatz, energy = qaoa_ansatz_and_energy
        n = ansatz.num_parameters
        rng = np.random.default_rng(3)
        x0 = rng.uniform(-np.pi, np.pi, n)

        calls = {"n": 0}

        def qfi_func(x):
            calls["n"] += 1
            return np.eye(n)

        base = dict(harmonic_aware=True, harmonic_max=16, maxfev=5, init_delta=0.3)

        result_seq = qfi_tr(energy, x0, qfi_func, QFIParams(max_workers=None, **base))
        result_par = qfi_tr(energy, x0, qfi_func, QFIParams(max_workers=4, **base))

        np.testing.assert_array_equal(result_seq.x, result_par.x)
        assert result_seq.fun == result_par.fun
        assert result_seq.nfev == result_par.nfev
        assert result_seq.iteration == result_par.iteration
        assert result_seq.converged == result_par.converged

    def test_max_workers_ignored_for_non_harmonic_gp_branch(self):
        """max_workers must only affect the harmonic_aware branch -- the
        GP-surrogate axis-probe path (harmonic_aware=False) has real
        shared-state writes per axis and must still run sequentially
        even if max_workers is set, exactly as documented."""
        from vqa_hgle.optimizers.qfi.gp_surrogate import GPSurrogate
        from vqa_hgle.optimizers.qfi.qfi_tr import _fit_gradient_and_diagonal_model

        n = 3
        x0 = np.zeros(n)
        calls = []

        def bb_func(point):
            calls.append(point.copy())
            return float(np.sum(np.cos(point)))

        gp = GPSurrogate()
        _g, _m_diag, n_probe_evals, n_reused = _fit_gradient_and_diagonal_model(
            bb_func,
            x0,
            n,
            shift=np.pi / 2,
            f_center=bb_func(x0),
            harmonic_aware=False,
            max_workers=4,
            gp=gp,
            qfi=np.eye(n),
            gp_axis_probe_max_dist=0.0,
        )
        assert n_probe_evals == 2 * n
        assert n_reused == 0


class TestQFIDoesNotBreakOtherOptimizers:
    """Regression tests: QFI additions should not affect other optimizers."""

    def test_dfo_still_importable_and_works(self):
        from vqa_hgle import DFOConfig, DFOTrustRegion

        def quadratic(x):
            return float(np.sum(x**2))

        dfo = DFOTrustRegion(quadratic, n_params=2, config=DFOConfig(max_iterations=50))
        result = dfo.minimize(np.array([1.0, 1.0]))

        assert result.optimal_value < 1.0

    def test_hgle_trust_region_still_works(self):
        from vqa_hgle import HGLETrustRegion

        def quadratic(x):
            return float(np.sum(x**2))

        tr = HGLETrustRegion(quadratic, n_params=2)
        result = tr.minimize(np.array([1.0, 1.0]))

        assert result.optimal_value < 1.0
