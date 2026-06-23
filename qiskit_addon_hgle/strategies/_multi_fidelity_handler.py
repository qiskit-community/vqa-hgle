"""Handler for adaptive multi-fidelity compression in the pipeline.

This module provides the pipeline integration for AdaptiveMultiFidelityCompression,
managing optimization context (iteration, best energy, EES) and coordinating
weight updates across the evaluation lifecycle.

The handler:
1. Tracks iteration count and best energy across evaluations
2. Computes EES (Exploration-Exploitation Score) based on progress
3. Updates the strategy's context before each compression
4. Optionally estimates LSS from gradient samples

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import register_handler
from .configs import AdaptiveMultiFidelityConfig
from .multi_fidelity import AdaptiveMultiFidelityCompression


@register_handler(AdaptiveMultiFidelityConfig)
class _MultiFidelityHandler(StrategyHandler[AdaptiveMultiFidelityConfig]):
    """Handler for adaptive multi-fidelity strategy in the pipeline.

    This handler integrates the multi-fidelity compression strategy with the
    HGLESampler pipeline, managing:
    - Iteration counting and progress tracking
    - Best energy tracking for EES computation
    - Initial energy gap estimation
    - Context injection into the strategy before compression

    The handler operates at the lifecycle level, not the compression level.
    It prepares context that the AdaptiveMultiFidelityCompression strategy
    uses to compute dynamic weights.
    """

    def __init__(self, config: AdaptiveMultiFidelityConfig) -> None:
        """Initialize the handler with configuration.

        Args:
            config: AdaptiveMultiFidelityConfig with all parameters.
        """
        super().__init__(config)

        # Create the strategy instance
        self._strategy = AdaptiveMultiFidelityCompression(
            initial_weights=config.initial_weights,
            weight_bounds=config.weight_bounds,
            tau_css=config.tau_css,
            lambda_lss=config.lambda_lss,
            tau_lss=config.tau_lss,
            svd_rank=config.svd_rank,
            parity_rank_mode=config.parity_rank_mode,
            tau_boltzmann=config.tau_boltzmann,
        )

        # Tracking state
        self._iteration = 0
        self._best_energy = float("inf")
        self._initial_energy_gap: float | None = None
        self._energy_history: list[float] = []
        self._gradient_samples: list[NDArray[np.float64]] = []
        self._cached_lss: float = 1.0

    def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
        """Prepare context for evaluation - update strategy context.

        Called before circuit execution. Updates the strategy with current
        optimization context (iteration, best energy, EES) so it can compute
        appropriate weights.

        Args:
            ctx: Evaluation context with params.

        Returns:
            Modified context with strategy reference in extra dict.
        """
        # Update LSS if configured and we have gradient samples
        if self.config.estimate_lss and len(self._gradient_samples) >= 3:
            self._cached_lss = self._estimate_lss()

        # Inject context into strategy
        self._strategy.set_context(
            iteration=self._iteration,
            total_budget=self.config.total_budget,
            best_energy=self._best_energy if self._best_energy < float("inf") else None,
            initial_energy_gap=self._initial_energy_gap,
            lss=self._cached_lss,
        )

        # Store strategy reference for use by compression step
        ctx.extra["multi_fidelity_strategy"] = self._strategy
        ctx.extra["multi_fidelity_iteration"] = self._iteration
        ctx.extra["multi_fidelity_best_energy"] = self._best_energy
        ctx.extra["multi_fidelity_ees"] = self._compute_ees()

        return ctx

    def on_evaluation_complete(
        self, ctx: EvaluationContext, energy: float
    ) -> None:
        """Track energy for diagnostic updates.

        Called after compression with final energy. Updates internal tracking
        for EES computation and initial energy gap estimation.

        Args:
            ctx: Final evaluation context.
            energy: Compressed energy estimate.
        """
        self._iteration += 1
        self._energy_history.append(energy)

        if energy < self._best_energy:
            self._best_energy = energy

        # Set initial energy gap after a few iterations
        if len(self._energy_history) == 5 and self._initial_energy_gap is None:
            self._initial_energy_gap = (
                max(self._energy_history) - min(self._energy_history)
            )

        # Optionally collect gradient samples for LSS
        if self.config.estimate_lss and "gradient" in ctx.extra:
            self._gradient_samples.append(ctx.extra["gradient"])
            # Keep only recent samples
            if len(self._gradient_samples) > 20:
                self._gradient_samples = self._gradient_samples[-20:]

    def clear(self) -> None:
        """Reset handler state for new optimization run."""
        self._iteration = 0
        self._best_energy = float("inf")
        self._initial_energy_gap = None
        self._energy_history = []
        self._gradient_samples = []
        self._cached_lss = 1.0
        self._strategy.reset()

    def _compute_ees(self) -> float:
        """Compute Exploration-Exploitation Score.

        EES = σ(steepness * (0.5 - progress))

        Returns:
            EES value in (0, 1). Higher = exploration, Lower = exploitation.
        """
        if self.config.total_budget <= 0:
            return 0.5

        progress = self._iteration / self.config.total_budget
        steepness = 5.0  # Standard sigmoid steepness

        x = steepness * (0.5 - progress)
        return float(1.0 / (1.0 + np.exp(-x)))

    def _estimate_lss(self) -> float:
        """Estimate Landscape Smoothness Score from gradient samples.

        LSS = ||ḡ|| / std(||g_i||)

        Returns:
            Estimated LSS. Higher = smoother landscape.
        """
        if len(self._gradient_samples) < 2:
            return 1.0

        gradients = self._gradient_samples

        # Mean gradient
        g_mean = np.mean(gradients, axis=0)
        g_mean_norm = np.linalg.norm(g_mean)

        # Standard deviation of gradient norms
        g_norms = [np.linalg.norm(g) for g in gradients]
        g_norms_std = np.std(g_norms)

        eps = 1e-10
        return float(g_mean_norm / (g_norms_std + eps))

    @property
    def strategy(self) -> AdaptiveMultiFidelityCompression:
        """Access the underlying strategy instance."""
        return self._strategy

    @property
    def iteration(self) -> int:
        """Current iteration count."""
        return self._iteration

    @property
    def best_energy(self) -> float:
        """Best energy seen so far."""
        return self._best_energy

    @property
    def weights(self) -> tuple[float, float, float]:
        """Current strategy weights (α_SVD, α_PB, α_D)."""
        return self._strategy.weights

    @property
    def diagnostics(self):
        """Most recent diagnostic scores from the strategy."""
        return self._strategy.diagnostics
