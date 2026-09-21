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

"""Core HGLE compression functions using leverage-score sampling.

This module provides the fundamental compression primitives for HGLE.
Implementation matches the validated hgle_qaoa codebase.
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from qiskit_addon_hgle.linalg import safe_svd


@dataclass(frozen=True)
class CompressionResult:
    """Result from feature matrix compression.

    Attributes:
        energy: Compressed energy estimate.
        kappa_r: Residual fraction measuring compression quality.
        rank: Actual SVD rank used.
        singular_values: Full singular value spectrum.
        leverage_scores: Per-sample leverage scores.
    """

    energy: float
    kappa_r: float
    rank: int
    singular_values: NDArray[np.float64]
    leverage_scores: NDArray[np.float64]


def compress_feature_matrix(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    *,
    rank: int | None = None,
    rank_fraction: float = 0.5,
) -> CompressionResult:
    """Compress feature matrix using truncated SVD and leverage scores.

    This is the core HGLE compression algorithm. Given a feature matrix A
    built from QAOA samples, it computes a low-rank approximation and
    estimates the energy using leverage-score weighting.

    Args:
        A: Feature matrix of shape (n_samples, n_features).
           Rows should be weighted by sqrt(weight) for proper importance.
        energies: Energy values for each unique sample, shape (n_samples,).
        coefficients: Hamiltonian coefficient vector, shape (n_features,).
        rank: Target SVD rank. If None, uses rank_fraction * n_features.
        rank_fraction: Fraction of features to keep if rank is None.

    Returns:
        CompressionResult with energy estimate, κ_r, and diagnostics.

    Example:
        >>> A, E = build_ising_features(counts, edges, coefficients)
        >>> result = compress_feature_matrix(A, E, coefficients, rank=10)
        >>> print(f"Energy: {result.energy:.4f}, κ_r: {result.kappa_r:.4f}")
    """
    m, d = A.shape

    if m == 0 or d == 0:
        return CompressionResult(
            energy=0.0,
            kappa_r=1.0,
            rank=0,
            singular_values=np.array([]),
            leverage_scores=np.array([]),
        )

    if rank is None:
        rank = max(1, int(rank_fraction * d))
    rank = max(1, min(rank, min(m, d) - 1))

    U, S, Vt = safe_svd(A, full_matrices=False)

    U_r = U[:, :rank]
    V_r = Vt[:rank, :]

    leverage_scores = np.sum(U_r**2, axis=1)

    c_r = V_r.T @ (V_r @ coefficients)
    c_norm = np.linalg.norm(coefficients)
    kappa_r = float(np.linalg.norm(coefficients - c_r) / (c_norm + 1e-10))

    weights = leverage_scores / (np.sum(leverage_scores) + 1e-10)
    energy = float(np.sum(weights * energies))

    return CompressionResult(
        energy=energy,
        kappa_r=kappa_r,
        rank=rank,
        singular_values=S,
        leverage_scores=leverage_scores,
    )


def hgle_energy_estimate(
    A: NDArray[np.float64],
    energies: NDArray[np.float64],
    weights: NDArray[np.float64],
    coefficients: NDArray[np.float64],
    *,
    rank: int,
    eps: float = 0.3,
    delta: float = 0.1,
    c: float = 3.0,
    seed: int | None = None,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """HGLE energy estimate with leverage embedding (matching hgle_qaoa).

    This implements the full HGLE algorithm with subsampling based on
    leverage scores, as in the original hgle_qaoa implementation.

    Args:
        A: Weighted feature matrix of shape (n_samples, n_features).
        energies: Energy values for each sample.
        weights: Sample weights (should sum to 1).
        coefficients: Hamiltonian coefficient vector.
        rank: Target rank for reduced basis.
        eps: Approximation parameter for leverage embedding.
        delta: Failure probability parameter.
        c: Constant for sample size computation.
        seed: Random seed for sampling.

    Returns:
        Tuple of (energy_estimate, leverage_scores, reduced_basis).
    """
    rng = np.random.default_rng(seed)
    n_samples, d = A.shape

    r_eff = max(1, min(rank, min(n_samples, d) - 1))

    leverage_scores, _U_r = _compute_leverage_scores_with_basis(A, r_eff)

    lev_sum = np.sum(leverage_scores)
    if lev_sum < 1e-12:
        pt = np.ones(n_samples) / n_samples
    else:
        pt = leverage_scores / lev_sum

    m_min = int(np.ceil(c * r_eff * np.log(max(r_eff / delta, 2)) / (eps**2)))
    m = max(m_min, r_eff + 1)
    m = min(m, n_samples)

    xi = rng.choice(n_samples, size=m, replace=True, p=pt)

    S_matrix = np.zeros((m, n_samples))
    for j, t in enumerate(xi):
        S_matrix[j, t] = 1.0 / np.sqrt(m * pt[t])
    A_tilde = S_matrix @ A

    _, _, Vt_tilde = safe_svd(A_tilde, full_matrices=False)
    r_actual = min(r_eff, Vt_tilde.shape[0])
    V_r_hat = Vt_tilde[:r_actual].T

    c_r = V_r_hat.T @ coefficients

    phi_mean = np.average(A / np.sqrt(weights[:, np.newaxis] + 1e-10), weights=weights, axis=0)
    z_bar = V_r_hat.T @ phi_mean

    energy = float(np.dot(c_r, z_bar))

    return energy, leverage_scores, V_r_hat


def _compute_leverage_scores_with_basis(
    A: NDArray[np.float64],
    rank: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute leverage scores and return the truncated U matrix.

    Args:
        A: Feature matrix.
        rank: Target rank.

    Returns:
        Tuple of (leverage_scores, U_r).
    """
    U, _, _ = safe_svd(A, full_matrices=False)
    U_r = U[:, :rank]
    leverage_scores = np.sum(U_r**2, axis=1)
    return leverage_scores, U_r


def compute_leverage_scores(
    A: NDArray[np.float64],
    *,
    rank: int | None = None,
) -> NDArray[np.float64]:
    """Compute leverage scores for rows of a feature matrix.

    Leverage scores measure the "importance" of each sample for the
    low-rank approximation. Higher leverage = more informative sample.

    Args:
        A: Feature matrix of shape (n_samples, n_features).
        rank: Rank for truncated SVD. If None, uses full rank.

    Returns:
        Leverage scores of shape (n_samples,), summing to `rank`.

    Example:
        >>> scores = compute_leverage_scores(A, rank=10)
        >>> top_samples = np.argsort(scores)[-20:]  # Most important samples
    """
    m, d = A.shape

    if m == 0 or d == 0:
        return np.array([])

    rank = rank or min(m, d)
    rank = min(rank, min(m, d))

    U, _, _ = safe_svd(A, full_matrices=False)
    U_r = U[:, :rank]

    return cast(NDArray[np.float64], np.sum(U_r**2, axis=1))


def compute_effective_rank(A: NDArray[np.float64]) -> float:
    """Compute the effective rank using participation ratio.

    The participation ratio is defined as:
    r_eff = (Σσ²)² / Σσ⁴

    This matches the hgle_qaoa implementation used in SCS.

    Args:
        A: Input matrix.

    Returns:
        Effective rank (continuous value).
    """
    m, d = A.shape
    if min(m, d) == 0:
        return 0.0

    try:
        _, S, _ = safe_svd(A, full_matrices=False)
    except (np.linalg.LinAlgError, RuntimeError):
        return float(d)

    sv_squared = S**2
    total_var = np.sum(sv_squared)

    if total_var < 1e-10:
        return 0.0

    effective_rank = total_var**2 / np.sum(sv_squared**2)
    return float(effective_rank)


def compute_kappa_r(
    coefficients: NDArray[np.float64],
    V_r: NDArray[np.float64],
) -> float:
    """Compute the residual fraction κ_r.

    κ_r = ‖c - V_r V_r^T c‖ / ‖c‖

    Args:
        coefficients: Hamiltonian coefficient vector.
        V_r: Reduced basis matrix (d × r).

    Returns:
        Residual fraction in [0, 1].
    """
    c_norm = np.linalg.norm(coefficients)
    if c_norm < 1e-10:
        return 0.0

    c_r = V_r @ (V_r.T @ coefficients)
    kappa_r = np.linalg.norm(coefficients - c_r) / c_norm

    return float(kappa_r)
