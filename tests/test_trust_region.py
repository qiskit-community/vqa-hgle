# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for trust_region module."""

import numpy as np

from vqa_hgle.trust_region import (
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


class TestHGLETrustRegionGPSurrogate:
    """Tests for the opt-in GP-surrogate probe-skipping mode."""

    def test_disabled_by_default(self):
        """Test that gp_surrogate defaults to off and skips nothing."""

        def quadratic(x):
            return np.sum((x - 1.0) ** 2)

        optimizer = HGLETrustRegion(quadratic, n_params=3)
        result = optimizer.minimize(np.zeros(3))

        assert optimizer.config.gp_surrogate is False
        assert optimizer.n_gp_skips == 0
        assert result.optimal_value < quadratic(np.zeros(3))

    def test_gp_surrogate_still_converges(self):
        """Test that enabling gp_surrogate still finds the minimum."""

        def quadratic(x):
            return np.sum((x - 1.0) ** 2)

        config = TrustRegionConfig(
            max_iterations=100,
            gradient_tol=1e-3,
            gp_surrogate=True,
            gp_min_points=5,
        )
        optimizer = HGLETrustRegion(quadratic, n_params=2, config=config)

        x0 = np.array([0.0, 0.0])
        result = optimizer.minimize(x0)

        assert np.allclose(result.optimal_params, [1.0, 1.0], atol=0.1)
        assert result.optimal_value < 0.1

    def test_gp_surrogate_skips_some_evaluations(self):
        """Test that the surrogate actually reuses predictions for probes."""

        def quadratic(x):
            return np.sum((x - 1.0) ** 2)

        config = TrustRegionConfig(
            max_iterations=40,
            gradient_tol=1e-6,
            gp_surrogate=True,
            gp_min_points=4,
            gp_warmstart_points=6,
        )
        optimizer = HGLETrustRegion(quadratic, n_params=3, config=config)
        optimizer.minimize(np.zeros(3))

        assert optimizer.n_gp_skips > 0

    def test_gp_surrogate_reduces_objective_calls(self):
        """Test that probe skips reduce real objective calls net of warm-start cost.

        A pure quadratic is fit exactly by the quadratic model on the first
        iteration and converges in a handful of steps regardless, leaving no
        room for steady-state probe reuse to show up net of the one-time
        warm-start cost. A harder, slowly-converging objective (Rosenbrock)
        that runs many iterations is used instead so per-iteration savings
        can compound and dominate that fixed cost.
        """

        def make_counter():
            count = [0]

            def rosenbrock(x):
                count[0] += 1
                return (1 - x[0]) ** 2 + 10 * (x[1] - x[0] ** 2) ** 2

            return rosenbrock, count

        config_kwargs = dict(max_iterations=200, initial_radius=1.0, gradient_tol=1e-6)

        obj_off, count_off = make_counter()
        optimizer_off = HGLETrustRegion(
            obj_off, n_params=2, config=TrustRegionConfig(**config_kwargs)
        )
        optimizer_off.minimize(np.zeros(2))

        obj_on, count_on = make_counter()
        optimizer_on = HGLETrustRegion(
            obj_on,
            n_params=2,
            config=TrustRegionConfig(
                **config_kwargs, gp_surrogate=True, gp_min_points=6, gp_warmstart_points=8
            ),
        )
        optimizer_on.minimize(np.zeros(2))

        assert optimizer_on.n_gp_skips > 0
        assert count_on[0] < count_off[0]

    def test_gp_warmstart_evaluates_extra_points(self):
        """Test that warm-start points are evaluated upfront."""

        call_count = [0]

        def quadratic(x):
            call_count[0] += 1
            return np.sum((x - 1.0) ** 2)

        config = TrustRegionConfig(
            max_iterations=0,
            gp_surrogate=True,
            gp_warmstart_points=5,
        )
        optimizer = HGLETrustRegion(quadratic, n_params=2, config=config)
        optimizer.minimize(np.zeros(2))

        # 1 initial center evaluation + 5 warm-start points.
        assert call_count[0] == 6

    def test_gp_surrogate_single_parameter(self):
        """Test gp_surrogate mode works with a single parameter."""

        def quadratic(x):
            return (x[0] - 2.0) ** 2

        config = TrustRegionConfig(
            gradient_tol=1e-3,
            gp_surrogate=True,
            gp_min_points=3,
            gp_warmstart_points=4,
        )
        optimizer = HGLETrustRegion(quadratic, n_params=1, config=config)

        result = optimizer.minimize(np.array([0.0]))

        assert np.isclose(result.optimal_params[0], 2.0, atol=0.2)
