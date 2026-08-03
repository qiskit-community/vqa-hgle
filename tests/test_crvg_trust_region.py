"""Tests for CRVG trust-region optimizer."""

from __future__ import annotations

import numpy as np
import pytest

from qiskit_addon_hgle import CRVGConfig, CRVGTrustRegion, crvg_minimize
from qiskit_addon_hgle.optimizers.crvg import CRVGParams, CRVGResult, crvg_tr


class TestCRVGParams:
    """Tests for CRVGParams configuration."""

    def test_default_params(self):
        """Test default parameter values."""
        params = CRVGParams()
        assert params.learning_rate == 0.05
        assert params.epsilon == 0.05
        assert params.clip_value == 2.0
        assert params.maxfev == 1000

    def test_custom_params(self):
        """Test custom parameter values."""
        params = CRVGParams(learning_rate=0.1, maxfev=100)
        assert params.learning_rate == 0.1
        assert params.maxfev == 100


class TestCRVGTr:
    """Tests for the low-level crvg_tr function."""

    def test_minimize_quadratic(self):
        """Test minimization of simple quadratic function."""

        def quadratic(x):
            return float(np.sum(x**2))

        x0 = np.array([1.0, 2.0, 3.0])
        params = CRVGParams(maxfev=500)
        result = crvg_tr(quadratic, x0, params=params)

        assert isinstance(result, CRVGResult)
        assert result.fun <= quadratic(x0)
        np.testing.assert_array_less(np.abs(result.x), 2.0)

    def test_minimize_sphere_with_explicit_gradient(self):
        """Test with an explicit full-gradient function (exact snapshot)."""

        def sphere(x):
            return float(np.sum(x**2))

        def grad(x):
            return 2 * x

        x0 = np.array([1.0, -2.0, 0.5])
        params = CRVGParams(maxfev=300, learning_rate=0.1)
        result = crvg_tr(sphere, x0, grad_func=grad, params=params)

        assert result.fun < sphere(x0)

    def test_track_history(self):
        """Test iteration history tracking."""

        def quadratic(x):
            return float(np.sum(x**2))

        x0 = np.array([5.0, 5.0])
        params = CRVGParams(maxfev=100)
        result = crvg_tr(quadratic, x0, params=params, track_history=True)

        assert len(result.history) > 0
        assert all("f" in h for h in result.history)
        assert all("x" in h for h in result.history)

    def test_no_history_by_default(self):
        """Test that history is empty unless requested."""

        def quadratic(x):
            return float(np.sum(x**2))

        x0 = np.array([1.0, 1.0])
        result = crvg_tr(quadratic, x0, params=CRVGParams(maxfev=50))

        assert result.history == []

    def test_convergence_counts(self):
        """Test that result tracks correct counts.

        The snapshot check happens before the per-epoch full-gradient
        evaluation (2n finite-difference calls when no grad_func is given),
        so nfev can overshoot maxfev by up to that snapshot cost.
        """

        def quadratic(x):
            return float(np.sum(x**2))

        n = 2
        params = CRVGParams(maxfev=200)
        x0 = np.array([1.0, 1.0])
        result = crvg_tr(quadratic, x0, params=params)

        assert result.nfev > 0
        assert result.nfev <= params.maxfev + 2 * n
        assert result.nit >= 0

    def test_respects_maxfev_budget(self):
        """Test that the evaluation budget is not grossly exceeded."""

        def quadratic(x):
            return float(np.sum(x**2))

        n = 6
        x0 = np.ones(n)
        params = CRVGParams(maxfev=60)
        result = crvg_tr(quadratic, x0, params=params)

        assert result.nfev <= params.maxfev + 2 * n

    def test_single_parameter(self):
        """Test CRVG on a 1D problem (edge case for Hadamard sizing)."""

        def quadratic(x):
            return float(np.sum(x**2))

        x0 = np.array([3.0])
        params = CRVGParams(maxfev=100)
        result = crvg_tr(quadratic, x0, params=params)

        assert result.fun < quadratic(x0)


class TestCRVGConfig:
    """Tests for CRVGConfig dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = CRVGConfig()
        assert config.learning_rate == 0.05
        assert config.epsilon == 0.05
        assert config.clip_value == 2.0
        assert config.max_iterations == 1000

    def test_to_crvg_params(self):
        """Test conversion to CRVGParams."""
        config = CRVGConfig(
            learning_rate=0.2,
            epsilon=0.01,
            clip_value=5.0,
            max_iterations=200,
            func_tol=1e-8,
        )
        params = config.to_crvg_params()

        assert params.learning_rate == 0.2
        assert params.epsilon == 0.01
        assert params.clip_value == 5.0
        assert params.maxfev == 200
        assert params.tol_f == 1e-8


class TestCRVGTrustRegion:
    """Tests for CRVGTrustRegion wrapper class."""

    def test_interface_matches_hgle_trust_region(self):
        """Test that interface matches HGLETrustRegion."""
        from qiskit_addon_hgle import HGLETrustRegion

        def quadratic(x):
            return float(np.sum(x**2))

        crvg = CRVGTrustRegion(quadratic, n_params=2)
        hgle_tr = HGLETrustRegion(quadratic, n_params=2)

        x0 = np.array([1.0, 1.0])

        crvg_result = crvg.minimize(x0)
        hgle_result = hgle_tr.minimize(x0)

        assert hasattr(crvg_result, "optimal_params")
        assert hasattr(crvg_result, "optimal_value")
        assert hasattr(crvg_result, "n_iterations")
        assert hasattr(crvg_result, "converged")

        assert crvg_result.optimal_params.shape == hgle_result.optimal_params.shape

    def test_minimize_quadratic(self):
        """Test minimization of quadratic function."""

        def quadratic(x):
            return float((x[0] - 1) ** 2 + (x[1] - 2) ** 2)

        config = CRVGConfig(max_iterations=500)
        crvg = CRVGTrustRegion(quadratic, n_params=2, config=config)
        x0 = np.array([0.0, 0.0])
        result = crvg.minimize(x0)

        assert result.optimal_value < quadratic(x0)

    def test_with_custom_config(self):
        """Test with custom configuration."""

        def quadratic(x):
            return float(np.sum(x**2))

        config = CRVGConfig(learning_rate=0.1, max_iterations=200)
        crvg = CRVGTrustRegion(quadratic, n_params=2, config=config)
        x0 = np.array([1.0, 1.0])
        result = crvg.minimize(x0)

        assert result.optimal_value < quadratic(x0)

    def test_track_history(self):
        """Test history tracking."""

        def quadratic(x):
            return float(np.sum(x**2))

        crvg = CRVGTrustRegion(quadratic, n_params=2, config=CRVGConfig(max_iterations=100))
        x0 = np.array([5.0, 5.0])
        result = crvg.minimize(x0, track_history=True)

        assert result.param_history is not None
        assert result.value_history is not None
        assert result.radius_history is not None
        assert len(result.param_history) > 0

    def test_no_history_by_default(self):
        """Test that history fields are None when not requested."""

        def quadratic(x):
            return float(np.sum(x**2))

        crvg = CRVGTrustRegion(quadratic, n_params=2, config=CRVGConfig(max_iterations=50))
        x0 = np.array([1.0, 1.0])
        result = crvg.minimize(x0)

        assert result.param_history is None
        assert result.value_history is None
        assert result.radius_history is None

    def test_uses_objective_gradient_when_available(self):
        """Test that CRVGTrustRegion prefers objective.gradient over finite diff."""

        calls = {"gradient": 0}

        class ObjectiveWithGradient:
            def __call__(self, x):
                return float(np.sum(x**2))

            def gradient(self, x, method="param-shift"):
                calls["gradient"] += 1
                return 2 * np.asarray(x, dtype=np.float64)

        objective = ObjectiveWithGradient()
        config = CRVGConfig(max_iterations=60)
        crvg = CRVGTrustRegion(objective, n_params=2, config=config)
        x0 = np.array([1.0, 1.0])
        result = crvg.minimize(x0)

        assert calls["gradient"] > 0
        assert result.optimal_value < objective(x0)

    def test_falls_back_to_finite_diff_without_gradient_method(self):
        """Test that a plain callable (no .gradient) still optimizes correctly."""

        def quadratic(x):
            return float(np.sum(x**2))

        crvg = CRVGTrustRegion(quadratic, n_params=2, config=CRVGConfig(max_iterations=200))
        x0 = np.array([1.0, 1.0])
        result = crvg.minimize(x0)

        assert result.optimal_value < quadratic(x0)


class TestCRVGVsHGLETrustRegion:
    """Comparative tests between CRVG and HGLETrustRegion."""

    @pytest.mark.parametrize("n_params", [2, 4, 6])
    def test_both_minimize_sphere(self, n_params):
        """Both optimizers should reduce the sphere function's value."""
        from qiskit_addon_hgle import HGLETrustRegion, TrustRegionConfig

        def sphere(x):
            return float(np.sum(x**2))

        x0 = np.ones(n_params)

        crvg = CRVGTrustRegion(sphere, n_params=n_params, config=CRVGConfig(max_iterations=300))
        hgle_tr = HGLETrustRegion(
            sphere,
            n_params=n_params,
            config=TrustRegionConfig(max_iterations=100),
        )

        crvg_result = crvg.minimize(x0)
        hgle_result = hgle_tr.minimize(x0)

        assert crvg_result.optimal_value < sphere(x0)
        assert hgle_result.optimal_value < 1.0


class TestCRVGWithHGLE:
    """Integration tests with HGLE sampler (requires qiskit)."""

    @pytest.fixture
    def hgle_objective(self):
        """Create a simple HGLE-based objective function."""
        pytest.importorskip("qiskit")
        from qiskit.circuit.library import QAOAAnsatz
        from qiskit.primitives import StatevectorSampler
        from qiskit.quantum_info import SparsePauliOp

        from qiskit_addon_hgle import HGLEConfig, HGLESampler

        cost_op = SparsePauliOp.from_list([("ZZI", 1.0), ("ZIZ", 1.0), ("IZZ", 1.0)])
        ansatz = QAOAAnsatz(cost_op, reps=1)
        sampler = StatevectorSampler()

        config = HGLEConfig(n_samples=100)
        hgle_sampler = HGLESampler(sampler, ansatz, cost_op, config=config)

        return hgle_sampler, ansatz.num_parameters

    def test_crvg_with_hgle_sampler(self, hgle_objective):
        """Test CRVG optimizer with HGLE sampler objective, using its .gradient."""
        hgle_sampler, n_params = hgle_objective

        config = CRVGConfig(max_iterations=30)
        crvg = CRVGTrustRegion(hgle_sampler, n_params=n_params, config=config)

        x0 = np.random.uniform(0, np.pi, n_params)
        result = crvg.minimize(x0)

        assert result.optimal_params.shape == (n_params,)
        assert isinstance(result.optimal_value, float)
        assert result.n_iterations > 0


class TestCRVGMinimizeScipyProtocol:
    """Tests for the crvg_minimize scipy custom-minimizer entry point."""

    def test_basic_minimize(self):
        """Test crvg_minimize as a scipy.optimize.minimize method."""
        from scipy.optimize import minimize

        def sphere(x):
            return float(np.sum(x**2))

        x0 = np.array([1.0, -2.0, 0.5])
        result = minimize(sphere, x0, method=crvg_minimize, options={"max_iterations": 300})

        assert result.success
        assert result.fun < sphere(x0)
        assert result.x.shape == x0.shape

    def test_result_has_scipy_fields(self):
        """Test that the returned OptimizeResult exposes the expected fields."""
        from scipy.optimize import minimize

        def quadratic(x):
            return float(np.sum((x - 1.0) ** 2))

        x0 = np.zeros(2)
        result = minimize(quadratic, x0, method=crvg_minimize, options={"max_iterations": 100})

        assert hasattr(result, "x")
        assert hasattr(result, "fun")
        assert hasattr(result, "nit")
        assert hasattr(result, "nfev")
        assert hasattr(result, "success")

    def test_with_args(self):
        """Test that extra args are forwarded to the objective."""
        from scipy.optimize import minimize

        def shifted_sphere(x, shift):
            return float(np.sum((x - shift) ** 2))

        shift = np.array([2.0, -1.0])
        x0 = np.zeros(2)
        result = minimize(
            shifted_sphere,
            x0,
            args=(shift,),
            method=crvg_minimize,
            options={"max_iterations": 400, "learning_rate": 0.1},
        )

        np.testing.assert_allclose(result.x, shift, atol=0.5)

    def test_with_explicit_jacobian(self):
        """Test that an explicit jac callable is used for the gradient snapshot."""
        from scipy.optimize import minimize

        def sphere(x):
            return float(np.sum(x**2))

        def sphere_grad(x):
            return 2 * x

        x0 = np.array([1.0, 1.0])
        result = minimize(
            sphere,
            x0,
            jac=sphere_grad,
            method=crvg_minimize,
            options={"max_iterations": 200},
        )

        assert result.fun < sphere(x0)

    def test_maxiter_alias_respected(self):
        """Test that scipy's conventional maxiter option is honored."""
        from scipy.optimize import minimize

        def quadratic(x):
            return float(np.sum(x**2))

        x0 = np.ones(3)
        result = minimize(quadratic, x0, method=crvg_minimize, options={"maxiter": 20})

        assert result.nfev <= 20 + 10


class TestCRVGDoesNotBreakOtherOptimizers:
    """Regression tests: CRVG additions should not affect other optimizers."""

    def test_dfo_still_importable_and_works(self):
        """Test DFOTrustRegion still works after CRVG integration."""
        from qiskit_addon_hgle import DFOConfig, DFOTrustRegion

        def quadratic(x):
            return float(np.sum(x**2))

        dfo = DFOTrustRegion(quadratic, n_params=2, config=DFOConfig(max_iterations=50))
        result = dfo.minimize(np.array([1.0, 1.0]))

        assert result.optimal_value < 1.0

    def test_hgle_trust_region_still_works(self):
        """Test HGLETrustRegion still works after CRVG integration."""
        from qiskit_addon_hgle import HGLETrustRegion

        def quadratic(x):
            return float(np.sum(x**2))

        tr = HGLETrustRegion(quadratic, n_params=2)
        result = tr.minimize(np.array([1.0, 1.0]))

        assert result.optimal_value < 1.0
