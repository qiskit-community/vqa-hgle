"""Direct energy estimation without compression.

This module implements direct sample mean estimation, which serves as the
full-fidelity baseline in the adaptive multi-fidelity compression framework.
Direct estimation has zero compression bias (κ_r = 0) but highest variance.

From the theoretical framework:
- Direct estimation: E_D = Σ w_t * E_t where w_t are Boltzmann weights
- Used during exploitation phase when precision matters more than variance reduction
- Provides unbiased energy estimates at the cost of higher variance
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult


@dataclass
class DirectCompression:
    """Direct sample mean estimation (no compression).

    Implements the full-fidelity estimator E_D = Σ w_t * E_t where w_t are
    Boltzmann weights. Has κ_r = 0 (zero bias) but highest variance among
    the three strategies in the multi-fidelity framework.

    This strategy is used as the exploitation-phase strategy in adaptive
    multi-fidelity optimization when precision matters more than variance
    reduction.

    Args:
        tau: Boltzmann temperature for energy weighting. Higher values give
            more uniform weights; lower values concentrate on low-energy
            samples. Default: 1.0.

    Example:
        >>> strategy = DirectCompression(tau=1.0)
        >>> result = strategy.compress(A, energies, coefficients)
        >>> assert result.kappa_r == 0.0  # No compression bias
    """

    tau: float = 1.0

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        """Compute direct weighted sample mean (no compression).

        The algorithm:
        1. Compute Boltzmann weights w_t = exp(-τ * E_t) / Z
        2. Return weighted mean energy E_D = Σ w_t * E_t
        3. κ_r = 0 since no compression is applied

        Note: The rank and rank_fraction parameters are accepted for API
        compatibility with CompressionStrategy protocol but are ignored
        since direct estimation uses all features.

        Args:
            A: Feature matrix (n_samples × n_features). Used only for
               determining sample count; features themselves are not used.
            energies: Energy values for each sample.
            coefficients: Hamiltonian coefficient vector (not used directly,
                but accepted for protocol compatibility).
            rank: Ignored (no compression).
            rank_fraction: Ignored (no compression).

        Returns:
            CompressionResult with:
            - energy: Boltzmann-weighted mean energy
            - kappa_r: Always 0.0 (no compression bias)
            - rank: Full feature dimension
            - singular_values: Empty array (no SVD performed)
            - leverage_scores: Boltzmann weights (for consistency)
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

        # Compute Boltzmann weights
        weights = self._compute_boltzmann_weights(energies)

        # Direct weighted mean
        energy = float(np.dot(weights, energies))

        return CompressionResult(
            energy=energy,
            kappa_r=0.0,  # No compression bias
            rank=n_features,  # "Full rank" - all features retained conceptually
            singular_values=np.array([]),  # No SVD performed
            leverage_scores=weights,  # Return weights as "leverage scores" for diagnostics
        )

    def _compute_boltzmann_weights(
        self,
        energies: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute normalized Boltzmann weights.

        w_t = exp(-τ * (E_t - E_min)) / Z

        The shift by E_min prevents numerical overflow for large energies.

        Args:
            energies: Energy values for each sample.

        Returns:
            Normalized weight array summing to 1.
        """
        if len(energies) == 0:
            return np.array([])

        # Shift by minimum for numerical stability
        e_min = np.min(energies)
        log_weights = -self.tau * (energies - e_min)

        # Additional shift for stability
        log_weights = log_weights - np.max(log_weights)

        weights = np.exp(log_weights)
        weights = weights / (np.sum(weights) + 1e-10)

        return weights
