"""Adaptive shots strategy handler for variance-aware sample weighting.

This module implements the adaptive shots strategy that reweights samples
based on their importance to the energy estimate, effectively concentrating
precision where it matters most.

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import register_handler
from .configs import AdaptiveShotsConfig


@register_handler(AdaptiveShotsConfig)
class _AdaptiveShotsHandler(StrategyHandler[AdaptiveShotsConfig]):
    """Handler for adaptive shot allocation strategy.

    This handler computes importance weights for samples based on their
    contribution to the energy estimate. Samples that contribute more
    to distinguishing good from bad parameter regions get higher weights.

    The importance of sample i is computed as:
        w_i ∝ |E_i - E_mean|^α * exp(-d_i^2 / (2 * σ^2))

    where:
    - E_i is the energy of sample i
    - E_mean is the mean energy
    - α is the importance_exponent (controls energy-based weighting)
    - d_i is the distance from current best parameters (if available)
    - σ is controlled by distance_decay
    """

    def __init__(self, config: AdaptiveShotsConfig) -> None:
        """Initialize adaptive shots handler.

        Args:
            config: AdaptiveShotsConfig with weighting parameters.
        """
        super().__init__(config)
        self._best_params: NDArray[np.float64] | None = None
        self._best_energy: float = float("inf")
        self._energy_history: list[float] = []

    def compute_weights(self, ctx: EvaluationContext) -> NDArray[np.float64] | None:
        """Compute adaptive importance weights for samples.

        Args:
            ctx: Context with features, energies, and counts.

        Returns:
            Normalized importance weights.
        """
        if ctx.energies is None or ctx.counts is None:
            return None

        return self.compute_importance_weights(
            ctx.features,
            ctx.energies,
            ctx.counts,
            ctx.transformed_params,
        )

    def on_evaluation_complete(
        self, ctx: EvaluationContext, energy: float
    ) -> None:
        """Update best tracking after evaluation.

        Args:
            ctx: Final evaluation context.
            energy: Compressed energy estimate.
        """
        self.update_best(ctx.transformed_params, energy)

    def compute_importance_weights(
        self,
        features: NDArray[np.float64] | None,
        energies: NDArray[np.float64],
        counts: NDArray[np.int64],
        current_params: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute importance weights for samples.

        Args:
            features: Feature matrix (n_samples x n_features).
            energies: Energy values for each sample.
            counts: Raw counts for each sample.
            current_params: Current parameter values (optional, for distance weighting).

        Returns:
            Normalized importance weights for each sample.
        """
        n_samples = len(energies)
        if n_samples == 0:
            return np.array([])

        # Start with count-based weights (baseline)
        weights = counts.astype(np.float64)

        # Energy-based importance: samples far from mean are more informative
        E_mean = np.average(energies, weights=counts)
        E_std = np.sqrt(np.average((energies - E_mean) ** 2, weights=counts))

        if E_std > 1e-10:
            # Normalized deviation from mean
            energy_deviation = np.abs(energies - E_mean) / E_std
            # Apply importance exponent
            energy_importance = (1 + energy_deviation) ** self.config.importance_exponent
            weights = weights * energy_importance

        # Distance-based weighting (if we have parameter history)
        if current_params is not None and self._best_params is not None:
            param_distance = np.linalg.norm(current_params - self._best_params)
            # Decay factor based on how far we are from best known point
            # Closer to best = higher weights for distinguishing samples
            distance_factor = np.exp(
                -(param_distance**2) / (2 * self.config.distance_decay**2)
            )
            # Boost weights when close to optimum (precision matters more)
            weights = weights * (1 + distance_factor)

        # Ensure minimum weight
        min_weight = self.config.min_shots_per_probe / np.sum(counts)
        weights = np.maximum(weights, min_weight * np.sum(weights) / n_samples)

        # Normalize
        weights = weights / np.sum(weights)

        return weights

    def compute_leverage_adjusted_weights(
        self,
        features: NDArray[np.float64],
        energies: NDArray[np.float64],
        counts: NDArray[np.int64],
        leverage_scores: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute weights adjusted by leverage scores.

        Leverage scores indicate how much each sample influences the
        compressed energy estimate. High-leverage samples should get
        more precise estimates (higher effective weight).

        Args:
            features: Feature matrix.
            energies: Energy values.
            counts: Raw counts.
            leverage_scores: Leverage scores from compression (optional).

        Returns:
            Normalized weights incorporating leverage information.
        """
        # Start with basic importance weights
        weights = self.compute_importance_weights(features, energies, counts)

        if leverage_scores is not None and len(leverage_scores) == len(energies):
            # High leverage = high influence on result = needs precision
            # Scale weights by leverage (samples with high leverage get boosted)
            leverage_factor = 1 + leverage_scores / (np.mean(leverage_scores) + 1e-10)
            weights = weights * leverage_factor
            weights = weights / np.sum(weights)

        return weights

    def update_best(
        self,
        params: NDArray[np.float64],
        energy: float,
    ) -> None:
        """Update best known parameters and energy.

        Args:
            params: Parameter values.
            energy: Energy at these parameters.
        """
        self._energy_history.append(energy)

        if energy < self._best_energy:
            self._best_energy = energy
            self._best_params = params.copy()

    def get_shot_allocation(
        self,
        n_total_shots: int,
        n_probes: int,
    ) -> NDArray[np.int64]:
        """Compute shot allocation across multiple probes.

        For trust-region style optimization with multiple probe points,
        allocate shots non-uniformly based on expected information gain.

        Args:
            n_total_shots: Total shots budget.
            n_probes: Number of probe points.

        Returns:
            Array of shot counts for each probe.
        """
        if n_probes <= 0:
            return np.array([], dtype=np.int64)

        # Minimum shots per probe
        min_shots = self.config.min_shots_per_probe
        min_total = min_shots * n_probes

        if n_total_shots <= min_total:
            # Not enough budget - distribute evenly
            base = n_total_shots // n_probes
            remainder = n_total_shots % n_probes
            shots = np.full(n_probes, base, dtype=np.int64)
            shots[:remainder] += 1
            return shots

        # Allocate minimum to each, then distribute remainder
        shots = np.full(n_probes, min_shots, dtype=np.int64)
        remaining = n_total_shots - min_total

        # Without probe-specific information, distribute remaining evenly
        # (In practice, this would use probe importance from history)
        extra_per_probe = remaining // n_probes
        extra_remainder = remaining % n_probes

        shots += extra_per_probe
        shots[:extra_remainder] += 1

        return shots

    def clear(self) -> None:
        """Clear all history and reset state."""
        self._best_params = None
        self._best_energy = float("inf")
        self._energy_history = []

    @property
    def best_energy(self) -> float:
        """Best energy observed."""
        return self._best_energy

    @property
    def n_updates(self) -> int:
        """Number of updates recorded."""
        return len(self._energy_history)
