# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for diagnostics module."""

import numpy as np

from vqa_hgle.diagnostics import (
    HESDiagnostics,
    compute_eds,
    compute_hes,
    compute_scs,
    compute_sss,
    compute_wcs,
)


class TestHESDiagnostics:
    """Tests for HESDiagnostics dataclass."""

    def test_creation(self):
        """Test creating HESDiagnostics."""
        diag = HESDiagnostics(eds=0.8, scs=0.7, wcs=0.6, sss=0.5, hes=0.65)

        assert diag.eds == 0.8
        assert diag.scs == 0.7
        assert diag.wcs == 0.6
        assert diag.sss == 0.5
        assert diag.hes == 0.65

    def test_bottleneck(self):
        """Test bottleneck identification."""
        diag = HESDiagnostics(eds=0.8, scs=0.7, wcs=0.3, sss=0.5, hes=0.5)

        assert diag.bottleneck == "WCS"

    def test_regime_standard(self):
        """Test standard regime identification (HES >= 0.6)."""
        diag = HESDiagnostics(eds=0.8, scs=0.8, wcs=0.8, sss=0.8, hes=0.7)

        assert diag.regime == "standard"

    def test_regime_tuned(self):
        """Test tuned regime identification (HES >= 0.4)."""
        diag = HESDiagnostics(eds=0.8, scs=0.8, wcs=0.8, sss=0.8, hes=0.5)

        assert diag.regime == "tuned"

    def test_regime_aggressive(self):
        """Test aggressive regime identification (HES >= 0.2)."""
        diag = HESDiagnostics(eds=0.8, scs=0.8, wcs=0.8, sss=0.8, hes=0.3)

        assert diag.regime == "aggressive"

    def test_regime_alternative(self):
        """Test alternative regime identification (HES < 0.2)."""
        diag = HESDiagnostics(eds=0.8, scs=0.8, wcs=0.8, sss=0.8, hes=0.1)

        assert diag.regime == "alternative"

    def test_to_dict(self):
        """Test dictionary conversion."""
        diag = HESDiagnostics(eds=0.8, scs=0.7, wcs=0.6, sss=0.5, hes=0.65)

        d = diag.to_dict()

        assert d["eds"] == 0.8
        assert d["hes"] == 0.65


class TestComputeEDS:
    """Tests for compute_eds function (matching hgle_qaoa implementation)."""

    def test_wide_spread(self):
        """Test EDS with wide energy spread relative to std."""
        energies = np.array([-10.0, 10.0])

        eds = compute_eds(energies)

        assert eds > 0

    def test_narrow_spread(self):
        """Test EDS with narrow energy spread relative to std."""
        energies = np.array([1.0, 1.0001, 1.0002, 0.9999, 0.9998])

        eds = compute_eds(energies)

        assert eds > 0

    def test_empty(self):
        """Test EDS with empty array."""
        energies = np.array([])

        eds = compute_eds(energies)

        assert eds == 0.0

    def test_degenerate(self):
        """Test EDS with degenerate (constant) energies."""
        energies = np.array([1.0, 1.0, 1.0, 1.0])

        eds = compute_eds(energies)

        assert eds == 0.0

    def test_formula_delta_norm(self):
        """Test EDS formula: 1 - exp(-δ_norm² / (2 * δ_ref²))."""
        energies = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        e_std = np.std(energies)
        e_range = 4.0
        delta_norm = e_range / e_std
        delta_ref = 4.0

        expected_eds = 1.0 - np.exp(-(delta_norm**2) / (2 * delta_ref**2))

        eds = compute_eds(energies, delta_ref=delta_ref)

        assert np.isclose(eds, expected_eds, rtol=1e-5)

    def test_bounded(self):
        """Test that EDS is bounded in [0, 1]."""
        for _ in range(10):
            energies = np.random.randn(50)
            eds = compute_eds(energies)
            assert 0 <= eds <= 1


class TestComputeSCS:
    """Tests for compute_scs function (using participation ratio)."""

    def test_low_rank_matrix(self):
        """Test SCS for low-rank matrix (high compressibility)."""
        np.random.seed(42)
        v = np.random.randn(50)
        A = np.outer(v, np.random.randn(10))

        scs = compute_scs(A)

        assert scs > 0.7

    def test_full_rank_random_matrix(self):
        """Test SCS for random matrix."""
        np.random.seed(42)
        A = np.random.randn(50, 10)

        scs = compute_scs(A)

        assert 0 < scs < 1

    def test_empty_matrix(self):
        """Test SCS for empty matrix."""
        A = np.array([]).reshape(0, 5)

        scs = compute_scs(A)

        assert scs == 0.0

    def test_participation_ratio_formula(self):
        """Test SCS uses participation ratio: (Σσ²)² / Σσ⁴."""
        np.random.seed(42)
        A = np.random.randn(30, 10)
        _, S, _ = np.linalg.svd(A, full_matrices=False)

        sv_squared = S**2
        total_var = np.sum(sv_squared)
        expected_eff_rank = total_var**2 / np.sum(sv_squared**2)
        expected_scs = 1.0 - expected_eff_rank / 10

        scs = compute_scs(A)

        assert np.isclose(scs, expected_scs, rtol=1e-5)

    def test_bounded(self):
        """Test that SCS is bounded in [0, 1]."""
        for _ in range(10):
            A = np.random.randn(30, 10)
            scs = compute_scs(A)
            assert 0 <= scs <= 1


class TestComputeWCS:
    """Tests for compute_wcs function (using parabola formula)."""

    def test_optimal_distribution(self):
        """Test WCS with distribution giving n_eff/N ~ 0.5."""
        energies = np.linspace(-1, 1, 30)
        counts = np.ones(30)

        wcs = compute_wcs(energies, counts, tau=0.5)

        assert wcs >= 0

    def test_empty(self):
        """Test WCS with empty arrays."""
        energies = np.array([])
        counts = np.array([])

        wcs = compute_wcs(energies, counts)

        assert wcs == 0.0

    def test_parabola_formula(self):
        """Test WCS = 4 * (n_eff/N) * (1 - n_eff/N)."""
        energies = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
        counts = np.ones(5)

        wcs = compute_wcs(energies, counts, tau=1.0)

        from vqa_hgle.diagnostics import _scaled_softmax

        weights = _scaled_softmax(energies, tau=1.0)
        n_eff = 1.0 / np.sum(weights**2)
        n_eff_ratio = n_eff / 5
        expected_wcs = 4.0 * n_eff_ratio * (1.0 - n_eff_ratio)

        assert np.isclose(wcs, np.clip(expected_wcs, 0, 1), rtol=1e-5)

    def test_bounded(self):
        """Test that WCS is bounded in [0, 1]."""
        for _ in range(10):
            energies = np.random.randn(30)
            counts = np.random.randint(1, 100, 30).astype(float)
            wcs = compute_wcs(energies, counts)
            assert 0 <= wcs <= 1

    def test_tau_effect(self):
        """Test that tau affects the weighting."""
        energies = np.array([0.0, 1.0, 2.0, 3.0])
        counts = np.ones(4)

        wcs_low_tau = compute_wcs(energies, counts, tau=0.1)
        wcs_high_tau = compute_wcs(energies, counts, tau=10.0)

        assert wcs_low_tau != wcs_high_tau


class TestComputeSSS:
    """Tests for compute_sss function (using projection matrix distance)."""

    def test_stable_subspace(self):
        """Test SSS for matrix with stable subspace."""
        np.random.seed(42)
        U = np.linalg.qr(np.random.randn(100, 10))[0]
        A = U @ np.diag(np.arange(10, 0, -1)) @ np.random.randn(10, 10)

        sss = compute_sss(A, np.zeros(100), seed=42)

        assert sss > 0.5

    def test_small_matrix(self):
        """Test SSS returns 1.0 for very small matrix."""
        A = np.random.randn(1, 3)

        sss = compute_sss(A, np.zeros(1))

        assert sss == 1.0

    def test_bounded(self):
        """Test that SSS is bounded in [0, 1]."""
        np.random.seed(42)
        for _ in range(5):
            A = np.random.randn(50, 10)
            sss = compute_sss(A, np.zeros(50), n_bootstrap=5, seed=42)
            assert 0 <= sss <= 1

    def test_deterministic_with_seed(self):
        """Test that SSS is deterministic with same seed."""
        np.random.seed(42)
        A = np.random.randn(50, 10)

        sss1 = compute_sss(A, np.zeros(50), seed=123)
        sss2 = compute_sss(A, np.zeros(50), seed=123)

        assert sss1 == sss2


class TestComputeHES:
    """Tests for compute_hes function."""

    def test_returns_diagnostics(self):
        """Test that compute_hes returns HESDiagnostics."""
        np.random.seed(42)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        counts = np.random.randint(1, 100, 50).astype(float)
        coefficients = np.random.randn(10)

        diag = compute_hes(A, energies, counts, coefficients, seed=42)

        assert isinstance(diag, HESDiagnostics)
        assert 0 <= diag.hes <= 1
        assert 0 <= diag.eds <= 1
        assert 0 <= diag.scs <= 1
        assert 0 <= diag.wcs <= 1
        assert 0 <= diag.sss <= 1

    def test_weighted_geometric_mean(self):
        """Test that HES is a weighted geometric mean."""
        np.random.seed(42)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        counts = np.random.randint(1, 100, 50).astype(float)
        coefficients = np.random.randn(10)

        diag = compute_hes(
            A,
            energies,
            counts,
            coefficients,
            seed=42,
            weights_eds=1.5,
            weights_scs=1.5,
            weights_wcs=1.0,
            weights_sss=1.0,
        )

        if diag.eds > 0 and diag.scs > 0 and diag.wcs > 0 and diag.sss > 0:
            total_weight = 1.5 + 1.5 + 1.0 + 1.0
            log_hes = (
                1.5 * np.log(diag.eds)
                + 1.5 * np.log(diag.scs)
                + 1.0 * np.log(diag.wcs)
                + 1.0 * np.log(diag.sss)
            ) / total_weight
            expected_hes = np.exp(log_hes)
            assert np.isclose(diag.hes, expected_hes, rtol=0.01)

    def test_degenerate_components_drive_hes_near_zero(self):
        """Several near-zero components should drive HES close to 0 via the
        geometric mean itself, continuously -- not snap to exactly 0 via a
        discontinuous override (that discontinuity made HES un-usable as a
        smooth retuning signal: a point one ULP away from perfectly
        degenerate scored identically to a point that was mildly
        degenerate)."""
        A = np.zeros((10, 5))
        energies = np.ones(10)
        counts = np.ones(10)
        coefficients = np.ones(5)

        diag = compute_hes(A, energies, counts, coefficients)

        assert diag.hes < 0.01
        assert diag.hes >= 0.0

    def test_hes_is_continuous_when_one_component_is_zero(self):
        """A sample with EDS/WCS exactly 0 but SCS/SSS high (e.g. a
        product-state pilot measurement: every shot returns the same
        energy, so EDS=WCS=0, yet the feature matrix is still trivially
        low-rank and subspace-stable) must not collapse to exactly the
        same HES as a sample where every component is degenerate. Before
        this fix, both cases hit the same hard `hes = 0.0` override and
        were indistinguishable; the composite score should instead reflect
        that two of the four components are still informative."""
        rng = np.random.default_rng(0)
        # Rank-1 feature matrix (a single dominant direction plus tiny
        # noise) -- trivially compressible/stable, so SCS and SSS stay
        # high, mirroring the real degenerate case this test is modeling:
        # a product-state pilot measurement's feature matrix is likewise
        # near rank-1 even though its energies carry no spread.
        u = rng.standard_normal((50, 1))
        v = rng.standard_normal((1, 10))
        A = u @ v + 1e-6 * rng.standard_normal((50, 10))
        counts = np.ones(50)

        # All shots see the identical energy -> EDS=0 (e_std=0), WCS also
        # degenerates (constant-energy Boltzmann weights -> point mass).
        energies_degenerate = np.full(50, 3.0)
        diag_one_component_family_zero = compute_hes(A, energies_degenerate, counts, np.ones(10))

        # Fully degenerate on every axis (SCS/SSS collapse too, since A
        # itself is all-zero).
        diag_fully_degenerate = compute_hes(
            np.zeros((50, 10)), energies_degenerate, counts, np.ones(10)
        )

        assert diag_one_component_family_zero.scs > 0.5
        assert diag_one_component_family_zero.sss > 0.5
        # A case with two informative components should score strictly
        # higher than a case where every component is degenerate.
        assert diag_one_component_family_zero.hes > diag_fully_degenerate.hes

    def test_with_custom_tau(self):
        """Test compute_hes with custom tau."""
        np.random.seed(42)
        A = np.random.randn(50, 10)
        energies = np.random.randn(50)
        counts = np.random.randint(1, 100, 50).astype(float)
        coefficients = np.random.randn(10)

        diag1 = compute_hes(A, energies, counts, coefficients, tau=0.5, seed=42)
        diag2 = compute_hes(A, energies, counts, coefficients, tau=2.0, seed=42)

        assert diag1.wcs != diag2.wcs
