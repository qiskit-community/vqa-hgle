"""Parity-basis HGLE compression using fixed Walsh-Hadamard basis.

This module implements the Parity-Basis HGLE algorithm from the companion
theoretical analysis. Instead of data-dependent SVD, it exploits the exact
sparsity of the coefficient vector in the fixed parity (Walsh-Hadamard) basis.

Key result (Theorem 4.5): At rank r = |supp(c)|, the residual fraction
κ_r^PB = 0 exactly, independent of the sampling distribution.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult


@dataclass
class ParityBasisCompression:
    """Parity-basis HGLE compression using fixed Walsh-Hadamard basis.

    Instead of learning a data-dependent subspace via SVD, this strategy
    projects onto the fixed parity basis where the Hamiltonian coefficient
    vector is exactly sparse. The active set F = supp(c) contains exactly
    one coordinate per Hamiltonian term.

    At rank r = |supp(c)|, achieves κ_r = 0 exactly (Theorem 4.5), independent
    of the sampling distribution. This provides:
    - Cheaper computation (no per-iteration SVD)
    - Exact representation at moderate rank
    - Controllable smoothing via rank selection

    Args:
        rank_mode: How to select the compression rank:
            - "exact": Use r = |supp(c)| for zero residual (default)
            - "top_k": Keep top-k parities by squared coefficient magnitude
        smoothing_rank: If set, cap rank at this value for deliberate smoothing.
            Only used when rank_mode="top_k". Enables controlled frequency-selective
            smoothing with known, closed-form residual.
        tau: Temperature parameter for weighting. Default: 0.0, which gives
            count-proportional weights (matching LeverageCompression at full rank).
            Higher values bias toward low-energy samples (NOT recommended for
            expected energy estimation).
        eps: Threshold for detecting non-zero coefficients (default: 1e-10).

    Example:
        >>> # Exact representation (κ_r = 0)
        >>> strategy = ParityBasisCompression(rank_mode="exact")
        >>> result = strategy.compress(A, energies, coefficients)
        >>> assert result.kappa_r < 1e-10  # Zero residual

        >>> # Deliberate smoothing
        >>> strategy = ParityBasisCompression(rank_mode="top_k", smoothing_rank=5)
        >>> result = strategy.compress(A, energies, coefficients)
        >>> # κ_r is now controllable and known in closed form
    """

    rank_mode: Literal["exact", "top_k"] = "exact"
    smoothing_rank: int | None = None
    tau: float = 0.0  # Default to count-weighted (tau→0 gives sample mean)
    eps: float = 1e-10

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        *,
        rank: int | None = None,
        rank_fraction: float = 0.5,
    ) -> CompressionResult:
        """Compress using parity-basis projection.

        The algorithm (from Algorithm 1 in the companion document):
        1. Identify active set F = supp(c) from non-zero coefficients
        2. Select rank r (either |F| for exact, or capped for smoothing)
        3. If r < |F|: select top-r parities by c_S^2 (Theorem 4.8)
        4. Compute c_r^PB = restriction of c to selected coordinates
        5. Compute Boltzmann weights w_t from energies
        6. Compute reduced features z(s^t) = φ(s^t)[selected_indices]
        7. Energy = c_r^T @ z̄ where z̄ = Σ w_t * z(s^t)
        8. κ_r = sqrt(1 - π_r(c)) where π_r(c) = Σ c_S^2 / ||c||^2

        Args:
            A: Feature matrix (n_samples × n_features). Rows are sqrt(count)-weighted.
            energies: Energy for each sample.
            coefficients: Hamiltonian coefficient vector (sparse in parity basis).
            rank: Override rank selection (ignored if smoothing_rank is set).
            rank_fraction: Fraction of features if using fallback (rarely used).

        Returns:
            CompressionResult with energy, κ_r (closed-form), and diagnostics.
        """
        n_samples, n_features = A.shape

        if n_samples == 0 or n_features == 0:
            return CompressionResult(
                energy=0.0,
                kappa_r=1.0,
                rank=0,
                singular_values=np.array([]),
                leverage_scores=np.array([]),
            )

        c_norm_sq = np.sum(coefficients**2)
        if c_norm_sq < self.eps:
            return CompressionResult(
                energy=0.0,
                kappa_r=0.0,
                rank=0,
                singular_values=np.array([]),
                leverage_scores=np.ones(n_samples) / n_samples,
            )

        support = np.where(np.abs(coefficients) > self.eps)[0]
        sparse_rank = len(support)

        if sparse_rank == 0:
            return CompressionResult(
                energy=0.0,
                kappa_r=0.0,
                rank=0,
                singular_values=np.array([]),
                leverage_scores=np.ones(n_samples) / n_samples,
            )

        actual_rank = self._select_rank(
            sparse_rank, n_features, rank, rank_fraction
        )

        selected_indices = self._select_parities(coefficients, support, actual_rank)

        c_r = coefficients[selected_indices]

        captured_mass = np.sum(coefficients[selected_indices] ** 2)
        kappa_r = np.sqrt(max(0.0, 1.0 - captured_mass / c_norm_sq))

        # Extract counts from feature matrix (rows are sqrt(count)-weighted)
        # For Ising features, each row has norm sqrt(n_features * count)
        counts = self._extract_counts(A)

        weights = self._compute_boltzmann_weights(energies, counts)

        A_unweighted = self._unweight_features(A)

        z_bar = np.sum(weights[:, np.newaxis] * A_unweighted[:, selected_indices], axis=0)

        energy = float(np.dot(c_r, z_bar))

        leverage_scores = np.ones(n_samples) / n_samples

        return CompressionResult(
            energy=energy,
            kappa_r=float(kappa_r),
            rank=actual_rank,
            singular_values=weights,
            leverage_scores=leverage_scores,
        )

    def _select_rank(
        self,
        sparse_rank: int,
        n_features: int,
        rank: int | None,
        rank_fraction: float,
    ) -> int:
        """Select the compression rank based on mode and constraints."""
        if self.rank_mode == "exact":
            return sparse_rank

        if self.smoothing_rank is not None:
            return min(self.smoothing_rank, sparse_rank)

        if rank is not None:
            return min(rank, sparse_rank)

        return min(max(1, int(rank_fraction * n_features)), sparse_rank)

    def _select_parities(
        self,
        coefficients: NDArray[np.float64],
        support: NDArray[np.intp],
        actual_rank: int,
    ) -> NDArray[np.intp]:
        """Select which parities to retain (Theorem 4.8: top by c_S^2)."""
        if actual_rank >= len(support):
            return support

        c_squared_on_support = coefficients[support] ** 2
        top_k_in_support = np.argsort(c_squared_on_support)[-actual_rank:][::-1]

        return support[top_k_in_support]

    def _compute_boltzmann_weights(
        self,
        energies: NDArray[np.float64],
        counts: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute normalized Boltzmann weights with sample counts.

        Algorithm 1, line 30: w_t = exp(-τ(E^(t) - E_min)), normalized.

        When counts are provided, we weight by count * exp(-τE) to properly
        account for sample frequency. This ensures that with τ → 0, the
        weighted mean converges to the sample mean (vanilla QAOA).

        Args:
            energies: Energy for each unique bitstring.
            counts: Sample count for each unique bitstring (optional).
                If None, all bitstrings are weighted equally by Boltzmann factor.

        Returns:
            Normalized weights array.
        """
        if len(energies) == 0:
            return np.array([])

        e_min = np.min(energies)
        log_weights = -self.tau * (energies - e_min)
        log_weights = log_weights - np.max(log_weights)
        weights = np.exp(log_weights)

        # Incorporate sample counts: w_t ∝ count_t * exp(-τ * E_t)
        # With τ → 0, this gives count-proportional weights (sample mean)
        if counts is not None:
            weights = weights * counts

        weights = weights / (np.sum(weights) + 1e-10)

        return weights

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
            return np.array([])

        n_features = A.shape[1]
        row_norms_sq = np.sum(A**2, axis=1)
        # row_norm^2 = n_features * count
        counts = row_norms_sq / max(n_features, 1)
        return np.maximum(counts, 1e-10)

    def _unweight_features(
        self,
        A: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Remove sqrt(count) weighting from feature matrix.

        The feature matrix A has rows weighted by sqrt(count). To compute
        the mean feature vector, we need the unweighted features.
        """
        row_norms = np.linalg.norm(A, axis=1, keepdims=True)
        row_norms = np.maximum(row_norms, 1e-10)

        n_features = A.shape[1]
        expected_norm = np.sqrt(n_features)

        scale = expected_norm / row_norms

        return A * scale
