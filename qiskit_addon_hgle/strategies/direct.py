# This code is a Qiskit project.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Direct energy estimation without compression.

This module implements direct sample mean estimation, which serves as the
full-fidelity baseline in the adaptive multi-fidelity compression framework.
Direct estimation has zero compression bias (κ_r = 0) but highest variance.

From the theoretical framework:
- Direct estimation: E_D = Σ w_t * E_t where w_t are leverage/count weights
- Used during exploitation phase when precision matters more than variance reduction
- Provides unbiased energy estimates at the cost of higher variance

Note: The weighting must match LeverageCompression at full rank. This means
using count-proportional weights (derived from the sqrt(count)-weighted feature
matrix), NOT Boltzmann weights. Boltzmann weighting biases toward minimum energy.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult


@dataclass
class DirectCompression:
    """Direct sample mean estimation (no compression).

    Implements the full-fidelity estimator E_D = Σ w_t * E_t where w_t are
    count-proportional weights (matching the leverage scores of LeverageCompression
    at full rank). Has κ_r = 0 (zero bias) but highest variance among
    the three strategies in the multi-fidelity framework.

    This strategy is used as the exploitation-phase strategy in adaptive
    multi-fidelity optimization when precision matters more than variance
    reduction.

    At full rank, LeverageCompression leverage scores correlate highly with
    sample counts (r > 0.99), so DirectCompression uses count-proportional
    weights to ensure consistency. This guarantees that:
    - DirectCompression ≈ LeverageCompression(rank=full)
    - The multi-fidelity combination is well-defined

    Args:
        tau: Temperature parameter (kept for API compatibility but NOT used
            for Boltzmann weighting). Set to 0.0 to indicate count-based
            weighting. Default: 0.0.

    Example:
        >>> strategy = DirectCompression()
        >>> result = strategy.compress(A, energies, coefficients)
        >>> assert result.kappa_r == 0.0  # No compression bias
    """

    tau: float = 0.0  # Not used for Boltzmann; kept for API compatibility

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        """Compute direct count-weighted sample mean (no compression).

        The algorithm:
        1. Extract counts from sqrt(count)-weighted feature matrix A
        2. Compute weights proportional to counts
        3. Return weighted mean energy E_D = Σ w_t * E_t
        4. κ_r = 0 since no compression is applied

        This matches LeverageCompression at full rank, where leverage scores
        are highly correlated with sample counts.

        Note: The rank and rank_fraction parameters are accepted for API
        compatibility with CompressionStrategy protocol but are ignored
        since direct estimation uses all features.

        Args:
            A: Feature matrix (n_samples × n_features). Rows are weighted by
               sqrt(count), which is used to extract count information.
            energies: Energy values for each sample.
            coefficients: Hamiltonian coefficient vector (not used directly,
                but accepted for protocol compatibility).
            rank: Ignored (no compression).
            rank_fraction: Ignored (no compression).

        Returns:
            CompressionResult with:
            - energy: Count-weighted mean energy
            - kappa_r: Always 0.0 (no compression bias)
            - rank: Full feature dimension
            - singular_values: Empty array (no SVD performed)
            - leverage_scores: Count-proportional weights
        """
        n_samples = A.shape[0] if A.ndim == 2 else len(A)
        n_features = A.shape[1] if A.ndim == 2 else 0

        if n_samples == 0:
            return CompressionResult(
                energy=0.0,
                kappa_r=0.0,
                rank=n_features,
                singular_values=np.array([]),
                leverage_scores=np.array([]),
            )

        # Extract counts from sqrt(count)-weighted feature matrix
        counts = self._extract_counts(A)

        # Compute count-proportional weights (matching leverage scores at full rank)
        weights = counts / (np.sum(counts) + 1e-10)

        # Direct weighted mean
        energy = float(np.dot(weights, energies))

        return CompressionResult(
            energy=energy,
            kappa_r=0.0,  # No compression bias
            rank=n_features,  # "Full rank" - all features retained conceptually
            singular_values=np.array([]),  # No SVD performed
            leverage_scores=weights,  # Return weights for diagnostics
        )

    def _extract_counts(
        self,
        A: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Extract sample counts from sqrt(count)-weighted feature matrix.

        The feature matrix A has rows weighted by sqrt(count). For Ising
        features where each entry is ±1, the row norm is sqrt(n_features * count).

        Args:
            A: Feature matrix with rows weighted by sqrt(count).

        Returns:
            Array of counts for each unique bitstring.
        """
        if A.size == 0:
            return np.array([1.0])

        n_features = A.shape[1] if A.ndim == 2 else 1
        row_norms_sq = np.sum(A**2, axis=1) if A.ndim == 2 else A**2
        # row_norm^2 = n_features * count
        counts = row_norms_sq / max(n_features, 1)
        return np.maximum(counts, 1e-10)
