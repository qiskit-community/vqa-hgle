"""Tests for trust_region module."""

import numpy as np
import pytest

from qiskit_addon_hgle.trust_region import (
    HGLETrustRegion,
    TrustRegionConfig,
    TrustRegionResult,
)


class TestTrustRegionConfig:
    """Tests for TrustRegionConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = TrustRegionConfig()

        assert config.initial_radius == 0.5
        assert config.max_radius == 2.0
        assert config.min_radius == 1e-4
        assert config.eta_accept == 0.1
        assert config.eta_good == 0.75
        assert config.max_iterations == 50
        assert config.gradient_tol == 1e-4

    def test_custom_values(self):
        """Test custom configuration values."""
        config = TrustRegionConfig(
            initial_radius=1.0,
            max_iterations=100,
        )

        assert config.initial_radius == 1.0
        assert config.max_iterations == 100


class TestTrustRegionResult:
    """Tests for TrustRegionResult."""

    def test_creation(self):
        """Test creating a result."""
        result = TrustRegionResult(
            optimal_params=np.array([1.0, 2.0]),
            optimal_value=0.5,
            n_iterations=10,
            converged=True,
        )

        assert np.allclose(result.optimal_params, [1.0, 2.0])
        assert result.optimal_value == 0.5
        assert result.n_iterations == 10
        assert result.converged is True


class TestHGLETrustRegion:
    """Tests for HGLETrustRegion optimizer."""

    def test_quadratic_minimization(self):
        """Test minimization of a simple quadratic."""

        def quadratic(x):
            return np.sum((x - 1.0) ** 2)

        optimizer = HGLETrustRegion(
            quadratic,
            n_params=2,
            config=TrustRegionConfig(max_iterations=100, gradient_tol=1e-3),
        )

        x0 = np.array([0.0, 0.0])
        result = optimizer.minimize(x0)

        assert np.allclose(result.optimal_params, [1.0, 1.0], atol=0.1)
        assert result.optimal_value < 0.1

    def test_rosenbrock_like(self):
        """Test on a Rosenbrock-like function."""

        def rosenbrock(x):
            return (1 - x[0]) ** 2 + 10 * (x[1] - x[0] ** 2) ** 2

        optimizer = HGLETrustRegion(
            rosenbrock,
            n_params=2,
            config=TrustRegionConfig(max_iterations=200, initial_radius=1.0),
        )

        x0 = np.array([0.0, 0.0])
        result = optimizer.minimize(x0)

        assert result.optimal_value < rosenbrock(x0)

    def test_tracks_history(self):
        """Test that history is tracked when requested."""

        def quadratic(x):
            return np.sum(x**2)

        optimizer = HGLETrustRegion(quadratic, n_params=2)

        x0 = np.array([1.0, 1.0])
        result = optimizer.minimize(x0, track_history=True)

        assert result.param_history is not None
        assert result.value_history is not None
        assert result.radius_history is not None
        assert len(result.param_history) > 1
        assert len(result.value_history) > 1

    def test_no_history_by_default(self):
        """Test that history is not tracked by default."""

        def quadratic(x):
            return np.sum(x**2)

        optimizer = HGLETrustRegion(quadratic, n_params=2)

        x0 = np.array([1.0, 1.0])
        result = optimizer.minimize(x0)

        assert result.param_history is None
        assert result.value_history is None

    def test_respects_max_iterations(self):
        """Test that max_iterations is respected."""

        call_count = [0]

        def slow_converging(x):
            call_count[0] += 1
            return np.sum(x**2) + 0.01 * np.sin(100 * np.sum(x))

        config = TrustRegionConfig(max_iterations=5, gradient_tol=1e-10)
        optimizer = HGLETrustRegion(slow_converging, n_params=2, config=config)

        x0 = np.array([1.0, 1.0])
        result = optimizer.minimize(x0)

        assert result.n_iterations <= 5

    def test_converges_flag(self):
        """Test convergence detection."""

        def quadratic(x):
            return np.sum((x - 1.0) ** 2)

        config = TrustRegionConfig(gradient_tol=1e-2, max_iterations=100)
        optimizer = HGLETrustRegion(quadratic, n_params=2, config=config)

        x0 = np.array([0.9, 0.9])
        result = optimizer.minimize(x0)

        assert result.converged or result.n_iterations == 100

    def test_trust_region_expansion(self):
        """Test trust region expands on good steps."""

        def quadratic(x):
            return np.sum(x**2)

        config = TrustRegionConfig(initial_radius=0.1, max_radius=2.0)
        optimizer = HGLETrustRegion(quadratic, n_params=2, config=config)

        x0 = np.array([5.0, 5.0])
        result = optimizer.minimize(x0, track_history=True)

        assert max(result.radius_history) > config.initial_radius

    def test_handles_flat_objective(self):
        """Test handling of flat objective."""

        def flat(x):
            return 1.0

        optimizer = HGLETrustRegion(flat, n_params=2)

        x0 = np.array([1.0, 1.0])
        result = optimizer.minimize(x0)

        assert result.optimal_value == 1.0

    def test_single_parameter(self):
        """Test with single parameter."""

        def quadratic(x):
            return (x[0] - 2.0) ** 2

        optimizer = HGLETrustRegion(
            quadratic,
            n_params=1,
            config=TrustRegionConfig(gradient_tol=1e-3),
        )

        x0 = np.array([0.0])
        result = optimizer.minimize(x0)

        assert np.isclose(result.optimal_params[0], 2.0, atol=0.2)

    def test_many_parameters(self):
        """Test with many parameters."""

        def quadratic(x):
            return np.sum((x - np.arange(len(x))) ** 2)

        optimizer = HGLETrustRegion(
            quadratic,
            n_params=10,
            config=TrustRegionConfig(max_iterations=100),
        )

        x0 = np.zeros(10)
        result = optimizer.minimize(x0)

        assert result.optimal_value < quadratic(x0)
