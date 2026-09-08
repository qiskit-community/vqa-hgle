"""Warmstart strategy handler for sample reuse via importance sampling.

This module implements the warmstart strategy that reuses samples from
previous iterations with importance weights, reducing the number of
fresh circuit evaluations needed.

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import register_handler
from .configs import WarmstartConfig


@dataclass
class CachedSamples:
    """Cached samples from a previous evaluation.

    Attributes:
        params: Parameters used to generate these samples.
        bitstrings: List of measurement bitstrings.
        counts: Count for each bitstring.
        features: Feature matrix rows for each unique bitstring.
        energies: Energy for each unique bitstring.
    """

    params: NDArray[np.float64]
    bitstrings: list[str]
    counts: NDArray[np.int64]
    features: NDArray[np.float64]
    energies: NDArray[np.float64]


@register_handler(WarmstartConfig)
class _WarmstartHandler(StrategyHandler[WarmstartConfig]):
    """Handler for warmstart sample reuse strategy.

    This handler manages caching samples from previous iterations and
    computing importance weights for sample reuse. It implements the
    importance sampling approach where samples from iteration k are
    reweighted to approximate the distribution at iteration k+1.

    The importance weight for sample i is computed as:
        w_i = exp(-tau * (E_i(θ_new) - E_i(θ_old)))

    where E_i is the energy contribution from sample i, and tau is the
    Boltzmann temperature. Weights are clipped to prevent extreme values.
    """

    def __init__(self, config: WarmstartConfig) -> None:
        """Initialize warmstart handler.

        Args:
            config: WarmstartConfig with reuse parameters.
        """
        super().__init__(config)
        self._cache: CachedSamples | None = None
        self._n_reuses: int = 0

    def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
        """Decide, before circuit execution, whether to reuse cached samples.

        `HGLESampler._evaluate_with_pipeline` reads `should_reuse` off the
        context dict returned by `prepare_evaluation` (built from `ctx.extra`
        *before* the circuit runs) to decide whether to call
        `merge_warmstart_samples` after collecting fresh samples. That flag
        must therefore be set here, in `on_prepare` -- setting it only in
        `on_samples_collected` (as this handler used to) has no effect, since
        that hook runs after the merge decision has already been read.

        Args:
            ctx: Context with the params about to be evaluated.

        Returns:
            Context with `should_reuse` set in `extra`.
        """
        ctx.extra["should_reuse"] = self._cache is not None and self.should_reuse(
            ctx.transformed_params, ctx.tau
        )
        return ctx

    def on_samples_collected(self, ctx: EvaluationContext) -> EvaluationContext:
        """Merge fresh samples with cached samples if available.

        Args:
            ctx: Context with fresh features, energies, counts.

        Returns:
            Context with merged samples if warmstart applies.
        """
        if ctx.features is None or ctx.energies is None or ctx.counts is None:
            return ctx

        # Check if we should merge with cached samples
        if self._cache is not None and self.should_reuse(ctx.transformed_params, ctx.tau):
            cached = self.get_reweighted_samples(ctx.transformed_params, ctx.tau)
            if cached is not None:
                cached_features, cached_energies, cached_weights = cached
                merged_features, merged_energies, merged_weights = self.merge_samples(
                    ctx.features,
                    ctx.energies,
                    ctx.counts,
                    cached_features,
                    cached_energies,
                    cached_weights,
                )
                ctx.features = merged_features
                ctx.energies = merged_energies
                ctx.weights = merged_weights
                ctx.extra["warmstart_merged"] = True
                ctx.extra["warmstart_enabled"] = True
                ctx.extra["should_reuse"] = True

        return ctx

    def on_evaluation_complete(
        self, ctx: EvaluationContext, energy: float
    ) -> None:
        """Cache samples for next iteration.

        Args:
            ctx: Final evaluation context with samples.
            energy: Compressed energy (not used here).
        """
        # Cache using the counts from extra if available (original counts before merge)
        counts_dict = ctx.extra.get("original_counts")
        if counts_dict and ctx.extra.get("original_features") is not None:
            self.cache_samples(
                ctx.transformed_params,
                counts_dict,
                ctx.extra["original_features"],
                ctx.extra["original_energies"],
            )

    def cache_samples(
        self,
        params: NDArray[np.float64],
        counts: dict[str, int],
        features: NDArray[np.float64],
        energies: NDArray[np.float64],
    ) -> None:
        """Cache samples from current evaluation for future reuse.

        Args:
            params: Parameters used to generate these samples.
            counts: Measurement counts {bitstring: count}.
            features: Feature matrix (n_unique_samples, n_features).
            energies: Energy array (n_unique_samples,).
        """
        bitstrings = list(counts.keys())
        counts_array = np.array(list(counts.values()), dtype=np.int64)

        self._cache = CachedSamples(
            params=params.copy(),
            bitstrings=bitstrings,
            counts=counts_array,
            features=features.copy(),
            energies=energies.copy(),
        )
        self._n_reuses = 0

    def compute_importance_weights(
        self,
        new_params: NDArray[np.float64],
        tau: float = 1.0,
    ) -> tuple[NDArray[np.float64], float]:
        """Compute importance weights for cached samples at new parameters.

        The importance weight approximates the ratio of probabilities:
            w_i ≈ P(s_i | θ_new) / P(s_i | θ_old)

        For QAOA, we use energy-based weighting:
            w_i = exp(-tau * ΔE_i)

        where ΔE_i is the energy difference. Since we don't have the exact
        energy at new params without running the circuit, we approximate
        using the parameter difference scaled by a sensitivity factor.

        Args:
            new_params: New parameter values.
            tau: Boltzmann temperature for weighting.

        Returns:
            Tuple of (weights, effective_sample_size).
            Weights are normalized to sum to 1.
        """
        if self._cache is None:
            return np.array([]), 0.0

        # Compute parameter change magnitude
        param_diff = new_params - self._cache.params
        param_distance = np.linalg.norm(param_diff)

        # For small parameter changes, weights should be close to uniform
        # For larger changes, weights should decay based on energy
        # We use: w_i ∝ exp(-tau * param_distance * |E_i - E_mean|)
        energies = self._cache.energies
        energy_mean = np.mean(energies)
        energy_deviation = np.abs(energies - energy_mean)

        # Compute log-weights (for numerical stability)
        log_weights = -tau * param_distance * energy_deviation

        # Clip log-weights to prevent extreme values
        max_log_weight = np.log(self.config.max_weight_ratio)
        log_weights = np.clip(log_weights, -max_log_weight, max_log_weight)

        # Convert to weights and normalize
        weights = np.exp(log_weights - np.max(log_weights))  # Shift for stability
        weights = weights / np.sum(weights)

        # Compute effective sample size: n_eff = (Σw)² / Σw²
        # For normalized weights: n_eff = 1 / Σw²
        n_samples = len(weights)
        effective_sample_size = 1.0 / np.sum(weights**2)

        # Scale by actual sample count
        total_counts = np.sum(self._cache.counts)
        effective_sample_size = effective_sample_size * (total_counts / n_samples)

        return weights, effective_sample_size

    def should_reuse(
        self,
        new_params: NDArray[np.float64],
        tau: float = 1.0,
    ) -> bool:
        """Determine if cached samples should be reused.

        Reuse is recommended when:
        1. Cache exists
        2. Effective sample size is above threshold
        3. Parameter change is not too large

        Args:
            new_params: New parameter values.
            tau: Boltzmann temperature.

        Returns:
            True if samples should be reused, False otherwise.
        """
        if self._cache is None:
            return False

        _, effective_sample_size = self.compute_importance_weights(new_params, tau)

        return effective_sample_size >= self.config.min_effective_samples

    def get_reweighted_samples(
        self,
        new_params: NDArray[np.float64],
        tau: float = 1.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Get cached samples with importance weights applied.

        Returns feature matrix and energies with rows weighted by importance
        weights and sample counts.

        Args:
            new_params: New parameter values.
            tau: Boltzmann temperature.

        Returns:
            Tuple of (weighted_features, weighted_energies, sample_weights).
            Sample weights incorporate both importance weights and counts.
        """
        if self._cache is None:
            raise ValueError("No cached samples available")

        weights, _ = self.compute_importance_weights(new_params, tau)

        # Combine importance weights with sample counts
        # Each unique bitstring's weight = importance_weight * count
        combined_weights = weights * self._cache.counts
        combined_weights = combined_weights / np.sum(combined_weights)

        self._n_reuses += 1

        return self._cache.features, self._cache.energies, combined_weights

    def merge_samples(
        self,
        fresh_features: NDArray[np.float64],
        fresh_energies: NDArray[np.float64],
        fresh_counts: NDArray[np.int64],
        cached_features: NDArray[np.float64],
        cached_energies: NDArray[np.float64],
        cached_weights: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Merge fresh samples with reweighted cached samples.

        Combines fresh circuit samples with importance-weighted cached samples.
        The reuse_fraction determines the relative weight given to cached vs fresh.

        Args:
            fresh_features: Feature matrix from fresh samples.
            fresh_energies: Energies from fresh samples.
            fresh_counts: Counts for fresh samples.
            cached_features: Feature matrix from cache.
            cached_energies: Energies from cache.
            cached_weights: Importance weights for cached samples.

        Returns:
            Tuple of (merged_features, merged_energies, merged_weights).
        """
        reuse_fraction = self.config.reuse_fraction

        # Normalize fresh counts to weights
        fresh_weights = fresh_counts.astype(np.float64)
        fresh_weights = fresh_weights / np.sum(fresh_weights)

        # Scale weights by reuse fraction
        # Fresh samples get (1 - reuse_fraction) weight
        # Cached samples get reuse_fraction weight
        fresh_weights = fresh_weights * (1 - reuse_fraction)
        cached_weights = cached_weights * reuse_fraction

        # Concatenate features, energies, and weights
        merged_features = np.vstack([fresh_features, cached_features])
        merged_energies = np.concatenate([fresh_energies, cached_energies])
        merged_weights = np.concatenate([fresh_weights, cached_weights])

        # Renormalize weights
        merged_weights = merged_weights / np.sum(merged_weights)

        return merged_features, merged_energies, merged_weights

    def clear_cache(self) -> None:
        """Clear the sample cache."""
        self._cache = None
        self._n_reuses = 0

    def clear(self) -> None:
        """Reset handler state."""
        self.clear_cache()

    @property
    def has_cache(self) -> bool:
        """Whether samples are cached."""
        return self._cache is not None

    @property
    def cache_size(self) -> int:
        """Number of unique samples in cache."""
        if self._cache is None:
            return 0
        return len(self._cache.bitstrings)

    @property
    def n_reuses(self) -> int:
        """Number of times current cache has been reused."""
        return self._n_reuses
