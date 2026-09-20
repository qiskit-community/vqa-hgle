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

"""Cached SVD compression strategy for improved efficiency."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult
from ..linalg import safe_svd


@dataclass
class CachedCompression:
    """SVD-caching compression strategy.

    Caches the SVD decomposition when the feature matrix structure
    is similar between evaluations, reducing computation time.

    The cache is invalidated when the feature matrix shape changes
    or when the Frobenius norm difference exceeds the threshold.

    Args:
        cache_threshold: Maximum relative Frobenius norm difference
            for cache reuse (default: 0.1).
        max_cache_size: Maximum number of cached SVDs to keep.

    Example:
        >>> strategy = CachedCompression(cache_threshold=0.15)
        >>> # First call computes SVD
        >>> result1 = strategy.compress(A1, energies1, coefficients)
        >>> # Second call may reuse cached SVD if A2 is similar
        >>> result2 = strategy.compress(A2, energies2, coefficients)
    """

    cache_threshold: float = 0.1
    max_cache_size: int = 5
    _cache: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def _find_cached_svd(
        self, A: NDArray[np.float64]
    ) -> tuple[NDArray, NDArray, NDArray] | None:
        """Find a cached SVD that's similar enough to reuse."""
        A_norm = np.linalg.norm(A, "fro")
        if A_norm < 1e-10:
            return None

        for cache_entry in self._cache:
            if cache_entry["shape"] != A.shape:
                continue

            diff_norm = np.linalg.norm(A - cache_entry["A"], "fro")
            relative_diff = diff_norm / A_norm

            if relative_diff < self.cache_threshold:
                return cache_entry["U"], cache_entry["S"], cache_entry["Vt"]

        return None

    def _cache_svd(
        self,
        A: NDArray[np.float64],
        U: NDArray[np.float64],
        S: NDArray[np.float64],
        Vt: NDArray[np.float64],
    ) -> None:
        """Cache an SVD result."""
        if len(self._cache) >= self.max_cache_size:
            self._cache.pop(0)

        self._cache.append(
            {
                "A": A.copy(),
                "shape": A.shape,
                "U": U,
                "S": S,
                "Vt": Vt,
            }
        )

    def clear_cache(self) -> None:
        """Clear all cached SVDs."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        """Current number of cached SVDs."""
        return len(self._cache)

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        """Compress with optional SVD caching.

        Args:
            A: Feature matrix (n_samples × n_features).
            energies: Energy for each sample.
            coefficients: Hamiltonian coefficient vector.
            rank: Target rank (None = use rank_fraction).
            rank_fraction: Fraction of features if rank is None.

        Returns:
            CompressionResult with energy and diagnostics.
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
        rank = min(rank, min(m, d))

        cached = self._find_cached_svd(A)
        if cached is not None:
            U, S, Vt = cached
        else:
            U, S, Vt = safe_svd(A, full_matrices=False)
            self._cache_svd(A, U, S, Vt)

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
