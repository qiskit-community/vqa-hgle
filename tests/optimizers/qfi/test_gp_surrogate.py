# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for the RBF-kernel GP surrogate used by qfi_tr's trial-step filtering."""

import numpy as np
import pytest

from vqa_hgle.optimizers.qfi.gp_surrogate import (
    GPSurrogate,
    _whiten,
    warm_start_points,
)


def _isotropic_qfi(n: int) -> np.ndarray:
    return np.eye(n)


def _quadratic(x: np.ndarray) -> float:
    return float(np.sum(x**2))


class TestWhiten:
    def test_identity_metric_preserves_norms(self):
        vecs = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])
        qfi = _isotropic_qfi(2)
        whitened = _whiten(vecs, qfi)
        assert np.allclose(np.linalg.norm(whitened, axis=1), np.linalg.norm(vecs, axis=1))

    def test_degenerate_metric_returns_empty_columns(self):
        vecs = np.array([[1.0, 2.0], [3.0, 4.0]])
        qfi = np.zeros((2, 2))
        whitened = _whiten(vecs, qfi)
        assert whitened.shape == (2, 0)

    def test_anisotropic_metric_scales_axes_differently(self):
        qfi = np.diag([1.0, 4.0])
        vecs = np.array([[1.0, 0.0], [0.0, 1.0]])
        whitened = _whiten(vecs, qfi)
        # ||v||_F = sqrt(v^T F v): axis 0 -> sqrt(1), axis 1 -> sqrt(4) = 2
        norms = np.linalg.norm(whitened, axis=1)
        assert np.isclose(norms[0], 1.0)
        assert np.isclose(norms[1], 2.0)


class TestWarmStartPoints:
    def test_generates_requested_count(self):
        rng = np.random.default_rng(0)
        x0 = np.zeros(3)
        qfi = _isotropic_qfi(3)
        points = warm_start_points(x0, qfi, radius=0.5, n_points=6, rng=rng)
        assert len(points) == 6
        for p in points:
            assert p.shape == (3,)

    def test_points_spread_across_radii(self):
        rng = np.random.default_rng(1)
        x0 = np.zeros(2)
        qfi = _isotropic_qfi(2)
        radius = 1.0
        points = warm_start_points(x0, qfi, radius=radius, n_points=4, rng=rng)
        dists = [np.linalg.norm(p - x0) for p in points]
        # Fractions are (i+1)/n_points for i in 0..n_points-1, strictly increasing.
        assert dists == sorted(dists)
        assert dists[-1] <= radius + 1e-9

    def test_degenerate_qfi_returns_empty(self):
        rng = np.random.default_rng(2)
        x0 = np.zeros(2)
        qfi = np.zeros((2, 2))
        points = warm_start_points(x0, qfi, radius=1.0, n_points=5, rng=rng)
        assert points == []


class TestGPSurrogateAddAndPredict:
    def test_predict_uncertain_below_min_points(self):
        gp = GPSurrogate(min_points=8)
        for i in range(3):
            gp.add(np.array([float(i), 0.0]), _quadratic(np.array([float(i), 0.0])))

        mean, std = gp.predict(np.array([0.5, 0.0]), _isotropic_qfi(2))
        assert np.isnan(mean)
        assert std == float("inf")

    def test_predict_fits_smooth_function_reasonably(self):
        gp = GPSurrogate(min_points=5, noise=1e-8)
        rng = np.random.default_rng(42)
        qfi = _isotropic_qfi(2)

        xs = [rng.uniform(-1, 1, size=2) for _ in range(20)]
        for x in xs:
            gp.add(x, _quadratic(x))

        query = np.array([0.1, -0.1])
        mean, std = gp.predict(query, qfi)

        assert not np.isnan(mean)
        assert std >= 0.0
        # Loose sanity bound: GP mean should be in the right ballpark
        # for a quadratic sampled densely in [-1, 1]^2.
        assert abs(mean - _quadratic(query)) < 1.0

    def test_predict_variance_shrinks_near_observed_points(self):
        gp = GPSurrogate(min_points=5, noise=1e-8)
        qfi = _isotropic_qfi(2)
        rng = np.random.default_rng(7)
        xs = [rng.uniform(-1, 1, size=2) for _ in range(15)]
        for x in xs:
            gp.add(x, _quadratic(x))

        _, std_far = gp.predict(np.array([5.0, 5.0]), qfi)
        _, std_near = gp.predict(xs[0], qfi)

        assert std_near < std_far

    def test_predict_rejects_beyond_max_dist(self):
        gp = GPSurrogate(min_points=5, noise=1e-8)
        qfi = _isotropic_qfi(2)
        rng = np.random.default_rng(3)
        xs = [rng.uniform(-0.1, 0.1, size=2) for _ in range(10)]
        for x in xs:
            gp.add(x, _quadratic(x))

        mean, std = gp.predict(np.array([100.0, 100.0]), qfi, max_dist=1.0)
        assert np.isnan(mean)
        assert std == float("inf")

    def test_predict_accepts_within_max_dist(self):
        gp = GPSurrogate(min_points=5, noise=1e-8)
        qfi = _isotropic_qfi(2)
        rng = np.random.default_rng(4)
        xs = [rng.uniform(-0.1, 0.1, size=2) for _ in range(10)]
        for x in xs:
            gp.add(x, _quadratic(x))

        mean, _std = gp.predict(np.array([0.01, 0.01]), qfi, max_dist=1.0)
        assert not np.isnan(mean)

    def test_n_points_tracks_added_points(self):
        gp = GPSurrogate()
        assert gp.n_points == 0
        gp.add(np.array([0.0, 0.0]), 0.0)
        gp.add(np.array([1.0, 0.0]), 1.0)
        assert gp.n_points == 2


class TestGPSurrogatePrune:
    def test_prune_noop_below_budget(self):
        gp = GPSurrogate(pool_budget=10)
        for i in range(5):
            gp.add(np.array([float(i), 0.0]), float(i))
        gp.prune(np.array([0.0, 0.0]), _isotropic_qfi(2))
        assert gp.n_points == 5

    def test_prune_keeps_nearest_points_to_center(self):
        gp = GPSurrogate(pool_budget=3)
        # Points at increasing distance from origin along axis 0.
        for i in range(6):
            gp.add(np.array([float(i), 0.0]), float(i))

        gp.prune(np.array([0.0, 0.0]), _isotropic_qfi(2))

        assert gp.n_points == 3
        # The 3 nearest to the origin are x=0,1,2.
        remaining_x = sorted(x[0] for x in gp._xs)
        assert remaining_x == [0.0, 1.0, 2.0]

    def test_prune_forces_length_scale_refit(self):
        gp = GPSurrogate(pool_budget=3, min_points=1, noise=1e-8)
        for i in range(6):
            gp.add(np.array([float(i), 0.0]), float(i))
        # Force a fit so _length_scale is populated before pruning.
        gp.predict(np.array([0.0, 0.0]), _isotropic_qfi(2))
        assert gp._length_scale is not None

        gp.prune(np.array([0.0, 0.0]), _isotropic_qfi(2))
        assert gp._length_scale is None
        assert gp._dirty is True


class TestGPSurrogateAxisProbes:
    def test_lookup_returns_none_when_empty(self):
        gp = GPSurrogate()
        result = gp.axis_probe_lookup(
            axis=0, sign=1, x_query=np.array([0.1, 0.0]), qfi=_isotropic_qfi(2), max_dist=1.0
        )
        assert result is None

    def test_record_then_lookup_hits_when_close(self):
        gp = GPSurrogate()
        x_probe = np.array([0.1, 0.0])
        gp.record_axis_probe(axis=0, sign=1, x=x_probe, f=3.14)

        result = gp.axis_probe_lookup(
            axis=0, sign=1, x_query=x_probe, qfi=_isotropic_qfi(2), max_dist=1.0
        )
        assert result == pytest.approx(3.14)

    def test_lookup_misses_when_too_far(self):
        gp = GPSurrogate()
        gp.record_axis_probe(axis=0, sign=1, x=np.array([0.0, 0.0]), f=1.0)

        result = gp.axis_probe_lookup(
            axis=0, sign=1, x_query=np.array([10.0, 0.0]), qfi=_isotropic_qfi(2), max_dist=0.5
        )
        assert result is None

    def test_lookup_only_matches_same_axis_and_sign(self):
        gp = GPSurrogate()
        gp.record_axis_probe(axis=0, sign=1, x=np.array([0.0, 0.0]), f=1.0)

        # Different sign, same axis, same location: should not match.
        result = gp.axis_probe_lookup(
            axis=0, sign=-1, x_query=np.array([0.0, 0.0]), qfi=_isotropic_qfi(2), max_dist=1.0
        )
        assert result is None

        # Different axis, same sign, same location: should not match.
        result = gp.axis_probe_lookup(
            axis=1, sign=1, x_query=np.array([0.0, 0.0]), qfi=_isotropic_qfi(2), max_dist=1.0
        )
        assert result is None

    def test_refresh_streak_forces_real_eval_after_limit(self):
        gp = GPSurrogate(axis_probe_refresh_every=2)
        x_probe = np.array([0.0, 0.0])
        gp.record_axis_probe(axis=0, sign=1, x=x_probe, f=1.0)

        # First two lookups hit (streak goes 0->1->2).
        r1 = gp.axis_probe_lookup(0, 1, x_probe, _isotropic_qfi(2), max_dist=1.0)
        r2 = gp.axis_probe_lookup(0, 1, x_probe, _isotropic_qfi(2), max_dist=1.0)
        assert r1 is not None
        assert r2 is not None

        # Third lookup should be forced to miss (streak reached the cap).
        r3 = gp.axis_probe_lookup(0, 1, x_probe, _isotropic_qfi(2), max_dist=1.0)
        assert r3 is None

    def test_record_axis_probe_resets_streak(self):
        gp = GPSurrogate(axis_probe_refresh_every=2)
        x_probe = np.array([0.0, 0.0])
        gp.record_axis_probe(axis=0, sign=1, x=x_probe, f=1.0)

        gp.axis_probe_lookup(0, 1, x_probe, _isotropic_qfi(2), max_dist=1.0)
        gp.axis_probe_lookup(0, 1, x_probe, _isotropic_qfi(2), max_dist=1.0)

        # Recording a fresh real evaluation should reset the streak,
        # allowing lookups to hit again immediately afterward.
        gp.record_axis_probe(axis=0, sign=1, x=x_probe, f=1.5)
        result = gp.axis_probe_lookup(0, 1, x_probe, _isotropic_qfi(2), max_dist=1.0)
        assert result is not None

    def test_bucket_capped_at_pool_budget(self):
        gp = GPSurrogate(pool_budget=3)
        for i in range(6):
            gp.record_axis_probe(axis=0, sign=1, x=np.array([float(i), 0.0]), f=float(i))

        bucket = gp._axis_probes[(0, 1)]
        assert len(bucket) == 3
        # Oldest entries should have been evicted, keeping the most recent.
        assert [f for _, f in bucket] == [3.0, 4.0, 5.0]
