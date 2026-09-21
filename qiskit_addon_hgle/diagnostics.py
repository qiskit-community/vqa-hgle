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

"""HES (HGLE Effectiveness Score) diagnostic functions.

This module provides the diagnostic scoring system for predicting
HGLE effectiveness on a given problem instance.

Implementation matches the validated hgle_qaoa codebase.
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from qiskit_addon_hgle.linalg import safe_svd


@dataclass(frozen=True)
class HESDiagnostics:
    """HES (HGLE Effectiveness Score) diagnostic components.

    HES is computed as a weighted geometric mean:
    HES = exp((w_eds*log(EDS) + w_scs*log(SCS) + w_wcs*log(WCS) + w_sss*log(SSS)) / total_weight)

    Default weights: EDS=1.5, SCS=1.5, WCS=1.0, SSS=1.0

    Interpretation:
    - HES ≥ 0.6: HGLE is appropriate, proceed with standard settings
    - HES ∈ [0.4, 0.6): HGLE is viable but not ideal, monitor carefully
    - HES ∈ [0.2, 0.4): HGLE may provide limited benefit
    - HES < 0.2: Do not use HGLE, assumptions severely violated

    Attributes:
        eds: Energy Discriminability Score - measures energy spread.
        scs: Spectral Compressibility Score - measures low-rank approximability.
        wcs: Weight Concentration Score - measures effective sample utilization.
        sss: Subspace Stability Score - measures robustness to resampling.
        hes: Composite HES score.
    """

    eds: float
    scs: float
    wcs: float
    sss: float
    hes: float

    @property
    def bottleneck(self) -> str:
        """Identify the lowest-scoring component (the bottleneck)."""
        scores = {"EDS": self.eds, "SCS": self.scs, "WCS": self.wcs, "SSS": self.sss}
        return min(scores, key=lambda k: scores[k])

    @property
    def regime(self) -> str:
        """Determine the HES regime for configuration selection."""
        if self.hes >= 0.6:
            return "standard"
        elif self.hes >= 0.4:
            return "tuned"
        elif self.hes >= 0.2:
            return "aggressive"
        else:
            return "alternative"

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary for serialization."""
        return {
            "eds": self.eds,
            "scs": self.scs,
            "wcs": self.wcs,
            "sss": self.sss,
            "hes": self.hes,
        }


def compute_eds(
    energies: NDArray[np.float64],
    counts: NDArray[np.float64] | None = None,
    delta_ref: float = 4.0,
) -> float:
    """Compute Energy Discriminability Score (EDS).

    Measures how well-separated the energy values are. Higher EDS means
    the τ-weighting in HGLE can effectively distinguish good from bad samples.

    Formula: EDS = 1 - exp(-δ_norm² / (2 * δ_ref²))
    where δ_norm = (E_max - E_min) / E_std

    Args:
        energies: Energy values for each sample.
        counts: Optional sample counts (unused, for API compatibility).
        delta_ref: Reference value for normalization (default: 4.0).

    Returns:
        EDS in [0, 1]. Higher is better.
    """
    if len(energies) == 0:
        return 0.0

    e_std = np.std(energies)
    e_range = np.max(energies) - np.min(energies)

    if e_std < 1e-10:
        return 0.0

    delta_norm = e_range / e_std
    eds = 1.0 - np.exp(-(delta_norm**2) / (2 * delta_ref**2))

    return float(eds)


def compute_scs(
    A: NDArray[np.float64],
    *,
    target_rank: int | None = None,
) -> float:
    """Compute Spectral Compressibility Score (SCS).

    Measures how well the feature matrix can be approximated by a low-rank
    matrix. Higher SCS means HGLE's SVD truncation loses less information.

    Uses participation ratio for effective rank:
    r_eff = (Σσ²)² / Σσ⁴
    SCS = 1 - r_eff / d

    Args:
        A: Feature matrix.
        target_rank: Target rank for compression (unused, for API compatibility).

    Returns:
        SCS in [0, 1]. Higher is better (more compressible).
    """
    m, d = A.shape
    if min(m, d) == 0:
        return 0.0

    try:
        _, S, _ = safe_svd(A, full_matrices=False)
    except (np.linalg.LinAlgError, RuntimeError):
        return 0.0

    sv_squared = S**2
    total_var = np.sum(sv_squared)

    if total_var < 1e-10:
        return 0.0

    effective_rank = total_var**2 / np.sum(sv_squared**2)

    scs = float(1.0 - effective_rank / d)
    scs = float(np.clip(scs, 0.0, 1.0))

    return scs


def compute_wcs(
    energies: NDArray[np.float64],
    counts: NDArray[np.float64],
    tau: float = 1.0,
) -> float:
    """Compute Weight Concentration Score (WCS).

    Measures whether the weighting produces a useful distribution.
    Uses parabola formula peaking at n_eff/N = 0.5:
    WCS = 4 * (n_eff/N) * (1 - n_eff/N)

    Args:
        energies: Energy values for each sample.
        counts: Sample counts (used to compute weights via scaled_softmax).
        tau: Temperature parameter for Boltzmann weighting.

    Returns:
        WCS in [0, 1]. Higher is better (good weight distribution).
    """
    if len(energies) == 0 or len(counts) == 0:
        return 0.0

    weights = _scaled_softmax(energies, tau=tau)

    n_samples = len(weights)

    n_eff = 1.0 / np.sum(weights**2)
    n_eff_ratio = n_eff / n_samples

    wcs = float(4.0 * n_eff_ratio * (1.0 - n_eff_ratio))
    wcs = float(np.clip(wcs, 0.0, 1.0))

    return wcs


def _scaled_softmax(
    energies: NDArray[np.float64],
    tau: float = 1.0,
) -> NDArray[np.float64]:
    """Compute scaled softmax weights (matching hgle_qaoa implementation).

    Args:
        energies: Energy values.
        tau: Temperature parameter.

    Returns:
        Normalized weights summing to 1.
    """
    e_min = np.min(energies)
    log_w = -tau * (energies - e_min)
    log_w = log_w - np.max(log_w)
    w = np.exp(log_w)
    return cast(NDArray[np.float64], w / np.sum(w))


def compute_sss(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    *,
    n_bootstrap: int = 10,
    rank: int | None = None,
    seed: int = 42,
) -> float:
    """Compute Subspace Stability Score (SSS).

    Measures how stable the principal subspace is under resampling.
    Uses projection matrix Frobenius norm distance.

    Args:
        A: Feature matrix.
        energies: Energy values (unused, for API compatibility).
        n_bootstrap: Number of bootstrap resamples.
        rank: Rank for subspace comparison.
        seed: Random seed for reproducibility.

    Returns:
        SSS in [0, 1]. Higher is better (more stable subspace).
    """
    m, d = A.shape

    if rank is None:
        rank = max(1, min(m, d) // 4)
    rank = min(rank, min(m, d) - 1)

    if rank < 1 or m < 2:
        return 1.0

    try:
        _, _, Vt_ref = safe_svd(A, full_matrices=False)
        V_r = Vt_ref[:rank, :].T
    except (np.linalg.LinAlgError, RuntimeError):
        return 0.0

    rng = np.random.default_rng(seed)

    distances = []
    for _ in range(n_bootstrap):
        idx = rng.choice(m, size=m, replace=True)
        A_boot = A[idx, :]

        try:
            _, _, Vt_boot = safe_svd(A_boot, full_matrices=False)
            V_r_boot = Vt_boot[:rank, :].T

            P_V = V_r @ V_r.T
            P_V_boot = V_r_boot @ V_r_boot.T
            dist = np.linalg.norm(P_V - P_V_boot, "fro") / np.sqrt(2 * rank)
            distances.append(dist)
        except (np.linalg.LinAlgError, RuntimeError):
            continue

    if len(distances) == 0:
        return 0.0

    mean_dist = np.mean(distances)
    sss = float(1.0 - np.clip(mean_dist, 0.0, 1.0))

    return sss


def compute_hes(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    counts: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    *,
    tau: float = 1.0,
    rank: int | None = None,
    n_bootstrap: int = 10,
    seed: int = 42,
    weights_eds: float = 1.5,
    weights_scs: float = 1.5,
    weights_wcs: float = 1.0,
    weights_sss: float = 1.0,
) -> HESDiagnostics:
    """Compute full HES diagnostics.

    HES (HGLE Effectiveness Score) predicts how well HGLE will perform
    on a given problem instance. It combines four component scores using
    a weighted geometric mean.

    Args:
        A: Feature matrix.
        energies: Energy values.
        counts: Sample counts.
        coefficients: Hamiltonian coefficients.
        tau: Temperature for Boltzmann weighting.
        rank: Rank for SCS and SSS computation.
        n_bootstrap: Number of bootstrap samples for SSS.
        seed: Random seed for SSS bootstrap.
        weights_eds: Weight for EDS in composite score (default: 1.5).
        weights_scs: Weight for SCS in composite score (default: 1.5).
        weights_wcs: Weight for WCS in composite score (default: 1.0).
        weights_sss: Weight for SSS in composite score (default: 1.0).

    Returns:
        HESDiagnostics with all component scores and composite HES.

    Example:
        >>> diag = compute_hes(A, E, counts, coefficients)
        >>> print(f"HES: {diag.hes:.2f}, regime: {diag.regime}")
        >>> print(f"Bottleneck: {diag.bottleneck}")
    """
    eds = compute_eds(energies, counts)
    scs = compute_scs(A, target_rank=rank)
    wcs = compute_wcs(energies, counts, tau)
    sss = compute_sss(A, energies, rank=rank, n_bootstrap=n_bootstrap, seed=seed)

    total_weight = weights_eds + weights_scs + weights_wcs + weights_sss

    # Floor used only to keep log() finite; deliberately larger than machine
    # epsilon so a single near-zero component drives HES steeply toward 0
    # *continuously* in log-space rather than the composite score jumping
    # discontinuously to exactly 0 the moment any one component underflows
    # a hard-zero guard. A truly degenerate sample (several components at
    # or near 0, e.g. a constant-energy product-state measurement) still
    # lands at ~0 through the geometric mean itself -- no separate override
    # is needed for that case.
    floor = 1e-3
    log_hes = (
        weights_eds * np.log(max(eds, floor))
        + weights_scs * np.log(max(scs, floor))
        + weights_wcs * np.log(max(wcs, floor))
        + weights_sss * np.log(max(sss, floor))
    ) / total_weight
    hes = float(np.exp(log_hes))

    return HESDiagnostics(eds=eds, scs=scs, wcs=wcs, sss=sss, hes=hes)
