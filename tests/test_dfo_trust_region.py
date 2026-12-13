# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for DFO trust-region optimizer."""

from __future__ import annotations

import numpy as np
import pytest

from vqa_hgle import DFOConfig, DFOTrustRegion
from vqa_hgle.optimizers.dfo import DFOParams, DFOResult, dfo_tr


class TestDFOParams:
    """Tests for DFOParams configuration."""

    def test_default_params(self):
        """Test default parameter values."""
        params = DFOParams()
        assert params.init_delta == 1.0
        assert params.max_delta == 100.0
        assert params.gamma1 == 0.8
        assert params.gamma2 == 1.5
        assert params.eta1 == 0.25
        assert params.eta2 == 0.75
        assert params.maxfev == 1000

    def test_custom_params(self):
        """Test custom parameter values."""
        params = DFOParams(init_delta=0.5, maxfev=100)
        assert params.init_delta == 0.5
        assert params.maxfev == 100


class TestDFOTr:
    """Tests for the low-level dfo_tr function."""

    def test_minimize_quadratic(self):
        """Test minimization of simple quadratic function."""

        def quadratic(x):
            return np.sum(x**2)

        x0 = np.array([1.0, 2.0, 3.0])
        result = dfo_tr(quadratic, x0)

        assert isinstance(result, DFOResult)
        np.testing.assert_array_less(np.abs(result.x), 0.1)
        assert result.fun < 0.01

    def test_minimize_rosenbrock_2d(self):
        """Test on 2D Rosenbrock function."""

        def rosenbrock(x):
            return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

        x0 = np.array([0.0, 0.0])
        params = DFOParams(maxfev=500)
        result = dfo_tr(rosenbrock, x0, params=params)

        assert result.fun < 1.0  # Should get close to minimum

    def test_track_history(self):
        """Test iteration history tracking."""

        def quadratic(x):
            return np.sum(x**2)

        x0 = np.array([5.0, 5.0])
        result = dfo_tr(quadratic, x0, track_history=True)

        assert len(result.history) > 0
        assert all("f" in h for h in result.history)
        assert all("delta" in h for h in result.history)
        assert all("x" in h for h in result.history)

    def test_convergence_counts(self):
        """Test that result tracks correct counts."""

        def quadratic(x):
            return np.sum(x**2)

        x0 = np.array([1.0, 1.0])
        result = dfo_tr(quadratic, x0)

        assert result.func_eval > 0
        assert result.iteration >= 0
        assert result.iter_suc <= result.iteration


class TestDFOConfig:
    """Tests for DFOConfig dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = DFOConfig()
        assert config.initial_radius == 1.0
        assert config.max_radius == 100.0
        assert config.gradient_tol == 1e-4

    def test_to_dfo_params(self):
        """Test conversion to DFOParams."""
        config = DFOConfig(
            initial_radius=0.5,
            max_radius=10.0,
            shrink_factor=0.5,
            expand_factor=2.0,
        )
        params = config.to_dfo_params()

        assert params.init_delta == 0.5
        assert params.max_delta == 10.0
        assert params.gamma1 == 0.5
        assert params.gamma2 == 2.0


class TestDFOTrustRegion:
    """Tests for DFOTrustRegion wrapper class."""

    def test_interface_matches_hgle_trust_region(self):
        """Test that interface matches HGLETrustRegion."""
        from vqa_hgle import HGLETrustRegion

        def quadratic(x):
            return np.sum(x**2)

        dfo = DFOTrustRegion(quadratic, n_params=2)
        hgle_tr = HGLETrustRegion(quadratic, n_params=2)

        x0 = np.array([1.0, 1.0])

        dfo_result = dfo.minimize(x0)
        hgle_result = hgle_tr.minimize(x0)

        assert hasattr(dfo_result, "optimal_params")
        assert hasattr(dfo_result, "optimal_value")
        assert hasattr(dfo_result, "n_iterations")
        assert hasattr(dfo_result, "converged")

        assert dfo_result.optimal_params.shape == hgle_result.optimal_params.shape

    def test_minimize_quadratic(self):
        """Test minimization of quadratic function."""

        def quadratic(x):
            return (x[0] - 1) ** 2 + (x[1] - 2) ** 2

        dfo = DFOTrustRegion(quadratic, n_params=2)
        x0 = np.array([0.0, 0.0])
        result = dfo.minimize(x0)

        np.testing.assert_allclose(result.optimal_params, [1.0, 2.0], atol=0.1)
        assert result.optimal_value < 0.1

    def test_with_custom_config(self):
        """Test with custom configuration."""

        def quadratic(x):
            return np.sum(x**2)

        config = DFOConfig(
            initial_radius=0.5,
            max_iterations=50,
            gradient_tol=1e-3,
        )
        dfo = DFOTrustRegion(quadratic, n_params=2, config=config)
        x0 = np.array([1.0, 1.0])
        result = dfo.minimize(x0)

        assert result.optimal_value < 0.1

    def test_track_history(self):
        """Test history tracking."""

        def quadratic(x):
            return np.sum(x**2)

        dfo = DFOTrustRegion(quadratic, n_params=2)
        x0 = np.array([5.0, 5.0])
        result = dfo.minimize(x0, track_history=True)

        assert result.param_history is not None
        assert result.value_history is not None
        assert result.radius_history is not None
        assert len(result.param_history) > 0

    def test_verbosity(self):
        """Test verbose output (should not crash)."""

        def quadratic(x):
            return np.sum(x**2)

        config = DFOConfig(max_iterations=5)
        dfo = DFOTrustRegion(quadratic, n_params=2, config=config)
        x0 = np.array([1.0, 1.0])

        result = dfo.minimize(x0, verbosity=0)
        assert result is not None


class TestDFOVsHGLETrustRegion:
    """Comparative tests between DFO and HGLETrustRegion."""

    @pytest.mark.parametrize("n_params", [2, 4, 6])
    def test_both_minimize_sphere(self, n_params):
        """Both optimizers should minimize sphere function."""
        from vqa_hgle import HGLETrustRegion, TrustRegionConfig

        def sphere(x):
            return np.sum(x**2)

        x0 = np.ones(n_params)

        dfo = DFOTrustRegion(sphere, n_params=n_params)
        hgle_tr = HGLETrustRegion(
            sphere,
            n_params=n_params,
            config=TrustRegionConfig(max_iterations=100),
        )

        dfo_result = dfo.minimize(x0)
        hgle_result = hgle_tr.minimize(x0)

        assert dfo_result.optimal_value < 1.0
        assert hgle_result.optimal_value < 1.0

    def test_booth_function(self):
        """Test on Booth function: f(x,y) = (x + 2y - 7)^2 + (2x + y - 5)^2."""

        def booth(x):
            return (x[0] + 2 * x[1] - 7) ** 2 + (2 * x[0] + x[1] - 5) ** 2

        x0 = np.array([0.0, 0.0])

        dfo = DFOTrustRegion(booth, n_params=2)
        result = dfo.minimize(x0)

        np.testing.assert_allclose(result.optimal_params, [1.0, 3.0], atol=0.1)
        assert result.optimal_value < 0.1


class TestDFOWithHGLE:
    """Integration tests with HGLE sampler (requires qiskit)."""

    @pytest.fixture
    def hgle_objective(self):
        """Create a simple HGLE-based objective function."""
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

        def objective(params):
            result = hgle_sampler.evaluate(params)
            return result.energy

        return objective, ansatz.num_parameters

    def test_dfo_with_hgle_sampler(self, hgle_objective):
        """Test DFO optimizer with HGLE sampler objective."""
        objective, n_params = hgle_objective

        config = DFOConfig(
            initial_radius=0.5,
            max_iterations=20,
        )
        dfo = DFOTrustRegion(objective, n_params=n_params, config=config)

        x0 = np.random.uniform(0, np.pi, n_params)
        result = dfo.minimize(x0)

        assert result.optimal_params.shape == (n_params,)
        assert isinstance(result.optimal_value, float)
        assert result.n_iterations > 0


class TestDFODimensionWarning:
    """Tests for high-dimensional problem warnings."""

    def test_warning_issued_for_high_dimensional_problem(self):
        """Test that a warning is issued for n_params > HIGH_DIM_THRESHOLD."""
        import warnings

        def quadratic(x):
            return np.sum(x**2)

        # Test with high-dimensional problem (n=100)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DFOTrustRegion(quadratic, n_params=100)

            assert len(w) == 1
            assert issubclass(w[0].category, UserWarning)
            assert "DFO is designed for low-dimensional problems" in str(w[0].message)
            assert "n_params=100" in str(w[0].message)
            assert "COBYLA" in str(w[0].message)

    def test_no_warning_for_low_dimensional_problem(self):
        """Test that no warning is issued for small n_params."""
        import warnings

        def quadratic(x):
            return np.sum(x**2)

        # Test with low-dimensional problem (n=10)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DFOTrustRegion(quadratic, n_params=10)

            # Should have no warnings
            dfo_warnings = [
                warning
                for warning in w
                if "DFO is designed for low-dimensional" in str(warning.message)
            ]
            assert len(dfo_warnings) == 0

    def test_warning_at_threshold_boundary(self):
        """Test warning behavior at the threshold boundary."""
        import warnings

        from vqa_hgle.dfo_trust_region import HIGH_DIM_THRESHOLD

        def quadratic(x):
            return np.sum(x**2)

        # At threshold - no warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DFOTrustRegion(quadratic, n_params=HIGH_DIM_THRESHOLD)

            dfo_warnings = [
                warning
                for warning in w
                if "DFO is designed for low-dimensional" in str(warning.message)
            ]
            assert len(dfo_warnings) == 0

        # Above threshold - warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DFOTrustRegion(quadratic, n_params=HIGH_DIM_THRESHOLD + 1)

            dfo_warnings = [
                warning
                for warning in w
                if "DFO is designed for low-dimensional" in str(warning.message)
            ]
            assert len(dfo_warnings) == 1
