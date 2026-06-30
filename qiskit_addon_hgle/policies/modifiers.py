"""Weight modifiers for post-processing computed weights.

Modifiers transform weights after they're computed by the policy.
They can add smoothing, respond to stagnation, or apply other
adjustments based on optimization state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from .base import PolicyInput


@runtime_checkable
class WeightModifier(Protocol):
    """Protocol for weight post-processing.

    Modifiers transform weights based on additional logic after
    the main policy computation. They can be chained together.

    Example:
        >>> modifiers = [EMASmoothing(alpha=0.3), StagnationShift()]
        >>> for modifier in modifiers:
        ...     weights = modifier.apply(weights, inp, scores)
    """

    def apply(
        self,
        weights: dict[str, float],
        inp: "PolicyInput",
        scores: dict[str, float],
    ) -> dict[str, float]:
        """Modify weights based on additional logic.

        Args:
            weights: Current weights from policy.
            inp: PolicyInput with context.
            scores: Computed diagnostic scores.

        Returns:
            Modified weights (should still sum to 1.0).
        """
        ...

    def reset(self) -> None:
        """Reset internal state for new optimization run."""
        ...


@dataclass
class EMASmoothing:
    """Exponential Moving Average smoothing for weight stability.

    Smooths weight updates over time to reduce oscillations:
        w_new = α * w_computed + (1 - α) * w_previous

    Args:
        alpha: Smoothing factor in (0, 1]. Higher values = less smoothing.
            α = 1.0: No smoothing (use computed weights directly)
            α = 0.3: Moderate smoothing (default)
            α = 0.1: Heavy smoothing

    Example:
        >>> modifier = EMASmoothing(alpha=0.3)
        >>> weights = modifier.apply(computed_weights, inp, scores)
    """

    alpha: float = 0.3

    # Internal state
    _prev_weights: dict[str, float] | None = field(default=None, init=False, repr=False)

    def apply(
        self,
        weights: dict[str, float],
        inp: "PolicyInput",
        scores: dict[str, float],
    ) -> dict[str, float]:
        """Apply EMA smoothing to weights."""
        if self._prev_weights is None:
            self._prev_weights = weights.copy()
            return weights

        smoothed = {}
        for name, w in weights.items():
            prev_w = self._prev_weights.get(name, w)
            smoothed[name] = self.alpha * w + (1 - self.alpha) * prev_w

        # Normalize to ensure sum = 1
        total = sum(smoothed.values())
        if total > 0:
            smoothed = {k: v / total for k, v in smoothed.items()}

        self._prev_weights = smoothed.copy()
        return smoothed

    def reset(self) -> None:
        """Clear previous weights for new run."""
        self._prev_weights = None


@dataclass
class StagnationShift:
    """Shift toward exploration when stagnation is detected.

    Detects when optimization is stagnating (low energy improvement rate)
    and shifts weights toward exploration (higher SVD weight) to escape
    local minima.

    Args:
        threshold: EIR below which stagnation is detected. Default: 0.01.
        adaptation_rate: Rate of shift toward exploration (η). Default: 0.3.
        exploration_weights: Target weights for exploration phase.
            Default: {"svd": 0.7, "parity": 0.2, "direct": 0.1}
        window_size: Window for computing energy improvement rate. Default: 10.
        min_iterations: Minimum iterations before checking stagnation. Default: 15.

    Example:
        >>> modifier = StagnationShift(threshold=0.01)
        >>> # If stagnating, shifts weights toward SVD-heavy exploration
    """

    threshold: float = 0.01
    adaptation_rate: float = 0.3
    exploration_weights: dict[str, float] = field(
        default_factory=lambda: {"svd": 0.7, "parity": 0.2, "direct": 0.1}
    )
    window_size: int = 10
    min_iterations: int = 15

    # Internal state
    _energy_history: list[float] = field(default_factory=list, init=False, repr=False)

    def apply(
        self,
        weights: dict[str, float],
        inp: "PolicyInput",
        scores: dict[str, float],
    ) -> dict[str, float]:
        """Apply stagnation shift if detected."""
        # Track energy (prefer affine, fall back to direct)
        energy = inp.extra.get("affine_energy", inp.energies.get("direct", 0.0))
        self._energy_history.append(energy)

        # Only check after minimum iterations and during exploitation phase
        ees = scores.get("ees", 0.5)
        if len(self._energy_history) < self.min_iterations or ees >= 0.5:
            return weights

        # Compute energy improvement rate
        eir = self._compute_eir()

        if eir >= self.threshold:
            return weights  # Not stagnating

        # Stagnating: blend toward exploration weights
        result = {}
        for name, w in weights.items():
            explore_w = self.exploration_weights.get(name, w)
            result[name] = (1 - self.adaptation_rate) * w + self.adaptation_rate * explore_w

        # Normalize
        total = sum(result.values())
        if total > 0:
            result = {k: v / total for k, v in result.items()}

        return result

    def _compute_eir(self) -> float:
        """Compute Energy Improvement Rate from recent history."""
        if len(self._energy_history) < 2:
            return 1.0

        recent = self._energy_history[-self.window_size :]
        if len(recent) < 2:
            return 1.0

        e_old = recent[0]
        e_new = recent[-1]

        if abs(e_old) < 1e-10:
            return float(e_old - e_new)

        return float((e_old - e_new) / abs(e_old))

    def reset(self) -> None:
        """Clear energy history for new run."""
        self._energy_history = []
