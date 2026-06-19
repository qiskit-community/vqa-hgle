"""Internal strategy pipeline for composable strategies.

This module provides the internal orchestration layer that combines multiple
strategies. Users configure strategies via HGLEConfig; this class handles
the composition internally.

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult
from .base import CompressionStrategy
from ._warmstart import _WarmstartHandler

if TYPE_CHECKING:
    from ..sampler import HGLEConfig, HGLEEvaluation


class _StrategyPipeline:
    """Internal orchestration of multiple strategies.

    This class is an implementation detail - users configure strategies
    via HGLEConfig fields, and this class handles composition internally.

    The pipeline operates across multiple layers:
    - Circuit layer: parameter transformation (e.g., layer collapse)
    - Sampling layer: sample management (e.g., warmstart, adaptive shots)
    - Compression layer: feature matrix compression (delegated to strategy)
    - Optimization layer: evaluation decisions (e.g., surrogate screening)
    """

    def __init__(
        self,
        config: HGLEConfig,
        compression_strategy: CompressionStrategy,
    ) -> None:
        """Initialize the strategy pipeline.

        Args:
            config: HGLEConfig with strategy settings.
            compression_strategy: The compression strategy to delegate to.
        """
        self._config = config
        self._compression = compression_strategy

        # Track state across iterations
        self._iteration = 0
        self._prev_params: NDArray[np.float64] | None = None
        self._history: list[HGLEEvaluation] = []

        # Initialize warmstart handler if enabled
        self._warmstart: _WarmstartHandler | None = None
        if config.warmstart is not None:
            self._warmstart = _WarmstartHandler(config.warmstart)

        # Surrogate state (placeholder for future implementation)
        self._surrogate_observations: list[tuple[NDArray[np.float64], float]] = []

    def prepare_evaluation(
        self,
        params: NDArray[np.float64],
        iteration: int,
        prev_params: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Prepare for evaluation by applying circuit and sampling strategies.

        This method applies parameter transformations and prepares sampling context.

        Args:
            params: Current parameter values.
            iteration: Current iteration number.
            prev_params: Parameters from previous iteration (for warmstart).

        Returns:
            Tuple of (transformed_params, context_dict).
            The context dict contains information for downstream processing.
        """
        context: dict[str, Any] = {}
        transformed_params = params.copy()

        # Circuit layer: Layer collapse
        if self._config.layer_collapse is not None:
            transformed_params = self._apply_layer_collapse(transformed_params, iteration)
            context["layer_collapse_active"] = True

        # Sampling layer: Warmstart preparation
        if self._config.warmstart is not None and prev_params is not None:
            warmstart_context = self._prepare_warmstart(params, prev_params)
            context.update(warmstart_context)

        # Sampling layer: Adaptive shots
        if self._config.adaptive_shots is not None:
            shots_context = self._allocate_adaptive_shots(params)
            context.update(shots_context)

        self._prev_params = params.copy()
        self._iteration = iteration

        return transformed_params, context

    def should_evaluate(
        self,
        params: NDArray[np.float64],
        iteration: int,
        history: list[HGLEEvaluation],
    ) -> bool:
        """Check if surrogate screening recommends evaluation.

        When surrogate is enabled, this uses the GP model to decide whether
        a quantum evaluation is worthwhile for the given parameters.

        Args:
            params: Parameter values to potentially evaluate.
            iteration: Current iteration number.
            history: History of past evaluations.

        Returns:
            True if evaluation should proceed, False to skip.
        """
        if self._config.surrogate is None:
            return True

        # Always evaluate during initial phase
        if iteration <= self._config.surrogate.n_initial:
            return True

        # Placeholder: Future implementation will use GP prediction here
        # For now, always evaluate
        return True

    def compress(
        self,
        A: NDArray[np.float64],
        energies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        **kwargs: Any,
    ) -> CompressionResult:
        """Delegate compression to the underlying strategy.

        Args:
            A: Feature matrix.
            energies: Energy values.
            coefficients: Hamiltonian coefficients.
            **kwargs: Additional arguments (rank, rank_fraction).

        Returns:
            CompressionResult from the compression strategy.
        """
        return self._compression.compress(A, energies, coefficients, **kwargs)

    def update_history(self, evaluation: HGLEEvaluation) -> None:
        """Update internal history after an evaluation.

        Args:
            evaluation: The evaluation result to record.
        """
        self._history.append(evaluation)

        # Update surrogate observations if enabled
        if self._config.surrogate is not None and self._prev_params is not None:
            self._surrogate_observations.append(
                (self._prev_params.copy(), evaluation.energy)
            )

    def _apply_layer_collapse(
        self,
        params: NDArray[np.float64],
        iteration: int,
    ) -> NDArray[np.float64]:
        """Apply layer collapse transformation to parameters.

        Fixes early QAOA layers to universal parameter values.

        Args:
            params: Original parameters [γ₁, ..., γₚ, β₁, ..., βₚ].
            iteration: Current iteration (for potential warmup phase).

        Returns:
            Parameters with early layers fixed to universal values.
        """
        config = self._config.layer_collapse
        if config is None:
            return params

        n_params = len(params)
        p = n_params // 2  # Number of QAOA layers

        if config.n_layers_to_fix >= p:
            return params

        result = params.copy()

        if config.use_universal_params:
            # Fix gamma values for early layers
            for i in range(config.n_layers_to_fix):
                result[i] = config.gamma_universal
            # Fix beta values for early layers
            for i in range(config.n_layers_to_fix):
                result[p + i] = config.beta_universal

        return result

    def _prepare_warmstart(
        self,
        params: NDArray[np.float64],
        prev_params: NDArray[np.float64],
        tau: float = 1.0,
    ) -> dict[str, Any]:
        """Prepare warmstart context for sample reuse.

        Args:
            params: Current parameters.
            prev_params: Previous iteration parameters.
            tau: Boltzmann temperature for importance weighting.

        Returns:
            Context dict with warmstart information including whether
            to reuse samples and the importance weights.
        """
        if self._warmstart is None:
            return {}

        config = self._config.warmstart
        param_diff = np.linalg.norm(params - prev_params)

        # Check if we should reuse cached samples
        should_reuse = self._warmstart.should_reuse(params, tau)

        context: dict[str, Any] = {
            "warmstart_enabled": True,
            "param_diff": param_diff,
            "reuse_fraction": config.reuse_fraction,
            "should_reuse": should_reuse,
        }

        if should_reuse:
            _, effective_sample_size = self._warmstart.compute_importance_weights(
                params, tau
            )
            context["effective_sample_size"] = effective_sample_size

        return context

    def _allocate_adaptive_shots(
        self,
        params: NDArray[np.float64],
    ) -> dict[str, Any]:
        """Compute adaptive shot allocation.

        Args:
            params: Current parameters.

        Returns:
            Context dict with shot allocation information.
        """
        config = self._config.adaptive_shots
        if config is None:
            return {}

        # Placeholder: actual shot allocation will be computed when
        # adaptive shots handler is fully implemented
        return {
            "adaptive_shots_enabled": True,
            "min_shots": config.min_shots_per_probe,
        }

    def cache_samples_for_warmstart(
        self,
        params: NDArray[np.float64],
        counts: dict[str, int],
        features: NDArray[np.float64],
        energies: NDArray[np.float64],
    ) -> None:
        """Cache samples for warmstart reuse in next iteration.

        Args:
            params: Parameters used to generate samples.
            counts: Measurement counts {bitstring: count}.
            features: Feature matrix.
            energies: Energy array.
        """
        if self._warmstart is not None:
            self._warmstart.cache_samples(params, counts, features, energies)

    def get_warmstart_reweighted_samples(
        self,
        new_params: NDArray[np.float64],
        tau: float = 1.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
        """Get cached samples with importance weights for reuse.

        Args:
            new_params: New parameter values.
            tau: Boltzmann temperature.

        Returns:
            Tuple of (features, energies, weights) if cache exists, None otherwise.
        """
        if self._warmstart is None or not self._warmstart.has_cache:
            return None

        if not self._warmstart.should_reuse(new_params, tau):
            return None

        return self._warmstart.get_reweighted_samples(new_params, tau)

    def merge_warmstart_samples(
        self,
        fresh_features: NDArray[np.float64],
        fresh_energies: NDArray[np.float64],
        fresh_counts: NDArray[np.int64],
        new_params: NDArray[np.float64],
        tau: float = 1.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Merge fresh samples with cached warmstart samples.

        Args:
            fresh_features: Feature matrix from fresh circuit run.
            fresh_energies: Energies from fresh samples.
            fresh_counts: Counts for fresh samples.
            new_params: New parameter values.
            tau: Boltzmann temperature.

        Returns:
            Tuple of (merged_features, merged_energies, merged_weights).
            If no warmstart or reuse not recommended, returns fresh samples
            with uniform weights.
        """
        cached = self.get_warmstart_reweighted_samples(new_params, tau)

        if cached is None:
            # No warmstart reuse - return fresh samples with uniform weights
            weights = fresh_counts.astype(np.float64)
            weights = weights / np.sum(weights)
            return fresh_features, fresh_energies, weights

        cached_features, cached_energies, cached_weights = cached
        return self._warmstart.merge_samples(
            fresh_features,
            fresh_energies,
            fresh_counts,
            cached_features,
            cached_energies,
            cached_weights,
        )

    @property
    def iteration(self) -> int:
        """Current iteration count."""
        return self._iteration

    @property
    def has_warmstart(self) -> bool:
        """Whether warmstart is enabled."""
        return self._config.warmstart is not None

    @property
    def has_layer_collapse(self) -> bool:
        """Whether layer collapse is enabled."""
        return self._config.layer_collapse is not None

    @property
    def has_surrogate(self) -> bool:
        """Whether surrogate screening is enabled."""
        return self._config.surrogate is not None

    @property
    def has_adaptive_shots(self) -> bool:
        """Whether adaptive shots is enabled."""
        return self._config.adaptive_shots is not None
