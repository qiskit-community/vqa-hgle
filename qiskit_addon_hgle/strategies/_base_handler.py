"""Base class for strategy handlers with lifecycle hooks.

This module provides the foundation for the strategy registry pattern,
enabling easy addition of new strategies with minimal boilerplate.

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

C = TypeVar("C")  # Config type


@dataclass
class EvaluationContext:
    """Context passed through strategy pipeline during evaluation.

    This dataclass carries all state needed by strategy handlers during
    the evaluation lifecycle. Handlers can read and modify fields as
    the context flows through the pipeline.

    Attributes:
        params: Original parameters passed to evaluate().
        transformed_params: Parameters after transformation (e.g., layer collapse).
        iteration: Current evaluation iteration number.
        prev_params: Parameters from previous iteration (for warmstart).
        tau: Boltzmann temperature for weighting.
        features: Feature matrix after circuit execution (n_samples x n_features).
        energies: Energy values for each sample.
        counts: Raw measurement counts for each sample.
        weights: Sample weights (may be modified by handlers).
        extra: Arbitrary extra data for handler communication.
    """

    params: NDArray[np.float64]
    transformed_params: NDArray[np.float64]
    iteration: int
    prev_params: NDArray[np.float64] | None
    tau: float
    features: NDArray[np.float64] | None = None
    energies: NDArray[np.float64] | None = None
    counts: NDArray[np.int64] | None = None
    weights: NDArray[np.float64] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class StrategyHandler(ABC, Generic[C]):
    """Base class for all strategy handlers.

    Strategy handlers implement specific optimization strategies (warmstart,
    surrogate, adaptive shots, etc.) by overriding lifecycle hooks. The
    pipeline calls these hooks at appropriate points during evaluation.

    To create a new strategy:
    1. Create a config dataclass in configs.py
    2. Create a handler extending this class
    3. Decorate with @register_handler(YourConfig)
    4. Override the lifecycle hooks you need

    Lifecycle hooks (called in order):
    - on_prepare: Before circuit execution, can transform params
    - should_skip_evaluation: Decide whether to skip quantum eval
    - get_skip_result: Provide predicted energy when skipping
    - on_samples_collected: After circuit execution with fresh samples
    - compute_weights: Compute sample importance weights
    - on_evaluation_complete: After compression with final energy

    Type Parameters:
        C: The configuration dataclass type for this handler.
    """

    def __init__(self, config: C) -> None:
        """Initialize handler with configuration.

        Args:
            config: Configuration dataclass for this strategy.
        """
        self.config = config

    def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
        """Called before circuit execution.

        Use this hook to transform parameters (e.g., layer collapse fixes
        early layers to universal values).

        Args:
            ctx: Evaluation context with params to potentially transform.

        Returns:
            Modified context (update transformed_params if needed).
        """
        return ctx

    def should_skip_evaluation(self, ctx: EvaluationContext) -> bool:
        """Decide whether to skip quantum evaluation.

        Use this hook to implement surrogate-based screening that decides
        if a parameter point is worth evaluating on quantum hardware.

        Args:
            ctx: Evaluation context with current parameters.

        Returns:
            True to skip quantum evaluation, False to proceed.
        """
        return False

    def get_skip_result(self, ctx: EvaluationContext) -> float | None:
        """Return predicted energy when skipping evaluation.

        Called when should_skip_evaluation returns True. Provides the
        predicted energy to use instead of quantum evaluation.

        Args:
            ctx: Evaluation context.

        Returns:
            Predicted energy value, or None if unavailable.
        """
        return None

    def on_samples_collected(self, ctx: EvaluationContext) -> EvaluationContext:
        """Called after circuit execution with fresh samples.

        Use this hook to process or augment samples (e.g., warmstart merges
        fresh samples with cached samples).

        Args:
            ctx: Context with features, energies, and counts populated.

        Returns:
            Modified context (can update features, energies, weights).
        """
        return ctx

    def compute_weights(self, ctx: EvaluationContext) -> NDArray[np.float64] | None:
        """Compute sample importance weights.

        Use this hook to provide non-uniform sample weights (e.g., adaptive
        shots weights samples by importance).

        Args:
            ctx: Context with features and energies.

        Returns:
            Normalized weight array, or None to use default uniform weights.
        """
        return None

    def on_evaluation_complete(
        self, ctx: EvaluationContext, energy: float
    ) -> None:
        """Called after compression with final energy.

        Use this hook to update internal state based on evaluation result
        (e.g., warmstart caches samples, surrogate adds observation).

        Args:
            ctx: Final evaluation context.
            energy: Compressed energy estimate.
        """
        pass

    def clear(self) -> None:
        """Reset handler state.

        Called when HGLESampler.reset() is invoked. Override to clear
        any cached state (samples, training data, etc.).
        """
        pass
