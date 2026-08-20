"""Internal strategy pipeline for composable strategies.

This module provides the internal orchestration layer that combines multiple
strategies using a registry-based approach. Users configure strategies via
HGLEConfig; this class handles the composition internally.

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, get_type_hints

import numpy as np
from numpy.typing import NDArray

from ..compression import CompressionResult
from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import get_handler_for_config
from .base import CompressionStrategy

# Import handlers to trigger registration
from . import _layer_collapse  # noqa: F401
from . import _warmstart  # noqa: F401
from . import _surrogate  # noqa: F401
from . import _adaptive_shots  # noqa: F401
from . import _multi_fidelity_handler  # noqa: F401

if TYPE_CHECKING:
    from ..sampler import HGLEConfig, HGLEEvaluation


class _StrategyPipeline:
    """Internal orchestration of multiple strategies using registry pattern.

    This class is an implementation detail - users configure strategies
    via HGLEConfig fields, and this class handles composition internally.

    The pipeline auto-discovers handlers based on which config fields are set,
    instantiates them via the registry, and orchestrates their lifecycle hooks.

    Lifecycle phases:
    1. prepare_evaluation: Call on_prepare hooks (parameter transformation)
    2. should_evaluate: Check should_skip_evaluation hooks (surrogate screening)
    3. After circuit execution: Call on_samples_collected hooks (warmstart merge)
    4. compress: Delegate to compression strategy
    5. update_history: Call on_evaluation_complete hooks (caching, training)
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
        self._handlers: list[StrategyHandler] = []

        # Track state across iterations
        self._iteration = 0
        self._prev_params: NDArray[np.float64] | None = None
        self._history: list[HGLEEvaluation] = []

        # Auto-discover and instantiate handlers from config fields
        self._discover_handlers(config)

        # Keep references to specific handlers for backward-compatible methods
        self._warmstart: StrategyHandler | None = None
        self._surrogate: StrategyHandler | None = None
        self._adaptive_shots: StrategyHandler | None = None

        for handler in self._handlers:
            handler_type = type(handler).__name__
            if "Warmstart" in handler_type:
                self._warmstart = handler
            elif "Surrogate" in handler_type:
                self._surrogate = handler
            elif "AdaptiveShots" in handler_type:
                self._adaptive_shots = handler

    def _discover_handlers(self, config: HGLEConfig) -> None:
        """Auto-discover and instantiate handlers from config fields.

        Iterates over config fields, and for each non-None value that has
        a registered handler, instantiates the handler.

        Args:
            config: HGLEConfig instance.
        """
        # Get type hints for config fields
        try:
            hints = get_type_hints(type(config))
        except Exception:
            hints = {}

        # Check each field that could be a strategy config
        strategy_fields = ["warmstart", "layer_collapse", "surrogate", "adaptive_shots", "multi_fidelity"]

        for field_name in strategy_fields:
            if field_name not in hints:
                continue

            field_value = getattr(config, field_name, None)
            if field_value is not None:
                handler = get_handler_for_config(field_value)
                if handler is not None:
                    self._handlers.append(handler)

    def prepare_evaluation(
        self,
        params: NDArray[np.float64],
        iteration: int,
        prev_params: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Prepare for evaluation by calling on_prepare hooks.

        Args:
            params: Current parameter values.
            iteration: Current iteration number.
            prev_params: Parameters from previous iteration.

        Returns:
            Tuple of (transformed_params, context_dict).
        """
        ctx = EvaluationContext(
            params=params,
            transformed_params=params.copy(),
            iteration=iteration,
            prev_params=prev_params,
            tau=self._config.tau,
        )

        # Call on_prepare hooks in order
        for handler in self._handlers:
            ctx = handler.on_prepare(ctx)

        self._prev_params = params.copy()
        self._iteration = iteration

        # Build backward-compatible context dict
        context = dict(ctx.extra)
        if self._config.warmstart is not None:
            context["warmstart_enabled"] = True
            context["should_reuse"] = ctx.extra.get("should_reuse", False)
        if self._config.adaptive_shots is not None:
            context["adaptive_shots_enabled"] = True
            context["min_shots"] = self._config.adaptive_shots.min_shots_per_probe

        return ctx.transformed_params, context

    def should_evaluate(
        self,
        params: NDArray[np.float64],
        iteration: int,
        history: list[HGLEEvaluation],
    ) -> bool:
        """Check if any handler wants to skip evaluation.

        Args:
            params: Parameter values to potentially evaluate.
            iteration: Current iteration number.
            history: History of past evaluations.

        Returns:
            True if evaluation should proceed, False to skip.
        """
        ctx = EvaluationContext(
            params=params,
            transformed_params=params,
            iteration=iteration,
            prev_params=self._prev_params,
            tau=self._config.tau,
        )

        for handler in self._handlers:
            if handler.should_skip_evaluation(ctx):
                return False
        return True

    def get_surrogate_prediction(
        self,
        params: NDArray[np.float64],
    ) -> float | None:
        """Get surrogate's predicted energy when skipping.

        Args:
            params: Parameter values.

        Returns:
            Predicted energy, or None if unavailable.
        """
        ctx = EvaluationContext(
            params=params,
            transformed_params=params,
            iteration=self._iteration,
            prev_params=self._prev_params,
            tau=self._config.tau,
        )

        for handler in self._handlers:
            result = handler.get_skip_result(ctx)
            if result is not None:
                return result
        return None

    def process_samples(
        self,
        features: NDArray[np.float64],
        energies: NDArray[np.float64],
        counts: NDArray[np.int64],
        params: NDArray[np.float64],
        counts_dict: dict[str, int],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Process samples through on_samples_collected hooks.

        Args:
            features: Feature matrix from fresh samples.
            energies: Energy values.
            counts: Count array.
            params: Parameters used for evaluation.
            counts_dict: Original counts dictionary.

        Returns:
            Tuple of (processed_features, processed_energies, weights).
        """
        ctx = EvaluationContext(
            params=params,
            transformed_params=params,
            iteration=self._iteration,
            prev_params=self._prev_params,
            tau=self._config.tau,
            features=features,
            energies=energies,
            counts=counts,
            extra={
                "original_features": features.copy(),
                "original_energies": energies.copy(),
                "original_counts": counts_dict,
            },
        )

        # Call on_samples_collected hooks
        for handler in self._handlers:
            ctx = handler.on_samples_collected(ctx)

        # Compute weights from handlers
        weights = None
        for handler in self._handlers:
            w = handler.compute_weights(ctx)
            if w is not None:
                weights = w
                break

        # Default to uniform weights based on counts
        if weights is None:
            if ctx.weights is not None:
                weights = ctx.weights
            else:
                weights = counts.astype(np.float64)
                weights = weights / np.sum(weights)

        return ctx.features, ctx.energies, weights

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

    def update_history(
        self,
        evaluation: HGLEEvaluation,
        params: NDArray[np.float64] | None = None,
    ) -> tuple[float, float] | None:
        """Update internal history and call on_evaluation_complete hooks.

        Args:
            evaluation: The evaluation result.
            params: Parameters used for this evaluation.

        Returns:
            (predicted_mean, predicted_std) from the surrogate if it had
            cached a prediction for these exact params, else None.
        """
        self._history.append(evaluation)

        obs_params = params if params is not None else self._prev_params
        if obs_params is None:
            return None

        # Surrogate's prediction for this point (if any) must be read out
        # before on_evaluation_complete trains the GP on the real energy.
        calibration = None
        if self._surrogate is not None and hasattr(self._surrogate, "pop_matching_prediction"):
            prediction = self._surrogate.pop_matching_prediction(obs_params)
            if prediction is not None:
                calibration = (prediction.mean, prediction.std)

        ctx = EvaluationContext(
            params=obs_params,
            transformed_params=obs_params,
            iteration=self._iteration,
            prev_params=self._prev_params,
            tau=self._config.tau,
        )

        for handler in self._handlers:
            handler.on_evaluation_complete(ctx, evaluation.energy)

        return calibration

    # Backward-compatible methods for existing code

    def cache_samples_for_warmstart(
        self,
        params: NDArray[np.float64],
        counts: dict[str, int],
        features: NDArray[np.float64],
        energies: NDArray[np.float64],
    ) -> None:
        """Cache samples for warmstart (backward compatibility).

        Args:
            params: Parameters used to generate samples.
            counts: Measurement counts.
            features: Feature matrix.
            energies: Energy array.
        """
        if self._warmstart is not None and hasattr(self._warmstart, "cache_samples"):
            self._warmstart.cache_samples(params, counts, features, energies)

    def merge_warmstart_samples(
        self,
        fresh_features: NDArray[np.float64],
        fresh_energies: NDArray[np.float64],
        fresh_counts: NDArray[np.int64],
        new_params: NDArray[np.float64],
        tau: float = 1.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Merge fresh samples with cached warmstart samples (backward compatibility).

        Args:
            fresh_features: Feature matrix from fresh samples.
            fresh_energies: Energies from fresh samples.
            fresh_counts: Counts for fresh samples.
            new_params: New parameter values.
            tau: Boltzmann temperature.

        Returns:
            Tuple of (merged_features, merged_energies, merged_weights).
        """
        if self._warmstart is None:
            weights = fresh_counts.astype(np.float64)
            return fresh_features, fresh_energies, weights / np.sum(weights)

        # Check if warmstart has the required methods
        if not hasattr(self._warmstart, "should_reuse"):
            weights = fresh_counts.astype(np.float64)
            return fresh_features, fresh_energies, weights / np.sum(weights)

        if not self._warmstart.should_reuse(new_params, tau):
            weights = fresh_counts.astype(np.float64)
            return fresh_features, fresh_energies, weights / np.sum(weights)

        cached = self._warmstart.get_reweighted_samples(new_params, tau)
        cached_features, cached_energies, cached_weights = cached

        return self._warmstart.merge_samples(
            fresh_features,
            fresh_energies,
            fresh_counts,
            cached_features,
            cached_energies,
            cached_weights,
        )

    def clear_warmstart_cache(self) -> None:
        """Clear warmstart sample cache (backward compatibility)."""
        if self._warmstart is not None and hasattr(self._warmstart, "clear_cache"):
            self._warmstart.clear_cache()

    def compute_adaptive_weights(
        self,
        features: NDArray[np.float64],
        energies: NDArray[np.float64],
        counts: NDArray[np.int64],
        params: NDArray[np.float64] | None = None,
        leverage_scores: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Compute adaptive weights (backward compatibility).

        Args:
            features: Feature matrix.
            energies: Energy values.
            counts: Raw counts.
            params: Current parameters.
            leverage_scores: Leverage scores from compression.

        Returns:
            Normalized importance weights.
        """
        if self._adaptive_shots is None:
            weights = counts.astype(np.float64)
            return weights / np.sum(weights)

        if leverage_scores is not None and hasattr(
            self._adaptive_shots, "compute_leverage_adjusted_weights"
        ):
            return self._adaptive_shots.compute_leverage_adjusted_weights(
                features, energies, counts, leverage_scores
            )
        elif hasattr(self._adaptive_shots, "compute_importance_weights"):
            return self._adaptive_shots.compute_importance_weights(
                features, energies, counts, params
            )
        else:
            weights = counts.astype(np.float64)
            return weights / np.sum(weights)

    def update_adaptive_shots_history(
        self,
        params: NDArray[np.float64],
        energy: float,
    ) -> None:
        """Update adaptive shots history (backward compatibility).

        Args:
            params: Parameter values.
            energy: Energy at these parameters.
        """
        if self._adaptive_shots is not None and hasattr(
            self._adaptive_shots, "update_best"
        ):
            self._adaptive_shots.update_best(params, energy)

    # Properties for backward compatibility

    @property
    def surrogate_n_observations(self) -> int:
        """Number of observations in surrogate training set."""
        if self._surrogate is not None and hasattr(self._surrogate, "n_observations"):
            return self._surrogate.n_observations
        return 0

    @property
    def surrogate_is_ready(self) -> bool:
        """Whether surrogate has enough data for predictions."""
        if self._surrogate is not None and hasattr(self._surrogate, "is_ready"):
            return self._surrogate.is_ready
        return False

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

    @property
    def handlers(self) -> list[StrategyHandler]:
        """List of active handlers."""
        return self._handlers
