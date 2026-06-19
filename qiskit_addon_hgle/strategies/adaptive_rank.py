"""VC-adaptive rank selection strategy."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult
from ..linalg import safe_svd


@dataclass
class AdaptiveRankCompression:
    """VC-adaptive rank selection.

    Automatically selects compression rank based on κ_r threshold,
    following the VC dimension analysis.

    The algorithm performs binary search for the minimum rank that
    achieves the target κ_r (residual fraction).

    Args:
        kappa_threshold: Target maximum κ_r (default: 0.3).
        min_rank: Minimum rank to try.
        max_rank: Maximum rank to try.

    Example:
        >>> strategy = AdaptiveRankCompression(kappa_threshold=0.2)
        >>> result = strategy.compress(A, energies, coefficients)
        >>> print(f"Selected rank: {result.rank}, κ_r: {result.kappa_r:.4f}")
    """

    kappa_threshold: float = 0.3
    min_rank: int = 2
    max_rank: int = 50

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        """Compress with adaptive rank selection.

        Finds the minimum rank that achieves kappa_threshold, then
        compresses using that rank.

        Args:
            A: Feature matrix (n_samples × n_features).
            energies: Energy for each sample.
            coefficients: Hamiltonian coefficient vector.
            rank: Ignored (rank is selected adaptively).
            rank_fraction: Ignored (rank is selected adaptively).

        Returns:
            CompressionResult with adaptively selected rank.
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

        max_r = min(self.max_rank, min(m, d) - 1)
        max_r = max(max_r, self.min_rank)

        U, S, Vt = safe_svd(A, full_matrices=False)

        c_norm = np.linalg.norm(coefficients)
        if c_norm < 1e-10:
            return CompressionResult(
                energy=0.0,
                kappa_r=0.0,
                rank=self.min_rank,
                singular_values=S,
                leverage_scores=np.sum(U[:, : self.min_rank] ** 2, axis=1),
            )

        best_rank = max_r
        best_kappa = 1.0

        for r in range(self.min_rank, max_r + 1):
            V_r = Vt[:r, :]
            c_r = V_r.T @ (V_r @ coefficients)
            kappa_r = np.linalg.norm(coefficients - c_r) / c_norm

            if kappa_r <= self.kappa_threshold:
                best_rank = r
                best_kappa = kappa_r
                break

            if kappa_r < best_kappa:
                best_rank = r
                best_kappa = kappa_r

        U_r = U[:, :best_rank]
        leverage_scores = np.sum(U_r**2, axis=1)
        weights = leverage_scores / (np.sum(leverage_scores) + 1e-10)
        energy = float(np.sum(weights * energies))

        return CompressionResult(
            energy=energy,
            kappa_r=best_kappa,
            rank=best_rank,
            singular_values=S,
            leverage_scores=leverage_scores,
        )
