"""Landscape Smoothness Score (LSS) scorer.

LSS measures gradient consistency:
    LSS = ||ḡ|| / std(||g_i||)

High LSS indicates smooth landscape (consistent gradients).
Low LSS indicates rugged landscape (variable gradients).

When gradient samples aren't available, LSS can be approximated
from energy history variation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..policies.base import PolicyInput


@dataclass
class LSSScorer:
    """Landscape Smoothness Score from energy history.

    LSS measures how smooth the optimization landscape is. On smooth
    landscapes, compressed estimates are reliable; on rugged landscapes,
    high-fidelity strategies are needed.

    This scorer approximates LSS from energy variation when gradient
    samples are not available:
        LSS_approx = |ΔE_trend| / std(E_residuals)

    Reference: Prop. 6.7 in adaptive_compression_theory document.

    Args:
        window_size: Number of recent energy values to consider. Default: 10.
        default_lss: Default value when insufficient data. Default: 1.0.

    Example:
        >>> scorer = LSSScorer(window_size=10)
        >>> # After accumulating history, returns smoothness estimate
    """

    window_size: int = 10
    default_lss: float = 1.0

    # Internal state
    _energy_history: list[float] = field(default_factory=list, init=False, repr=False)

    def compute(self, inp: "PolicyInput") -> dict[str, float]:
        """Compute LSS from energy history.

        Uses the affine combination energy from inp.extra if available,
        otherwise uses direct energy.

        Args:
            inp: PolicyInput with energy values.

        Returns:
            Dictionary with "lss" key.
        """
        # Get current energy (prefer affine combination)
        energy = inp.extra.get("affine_energy", inp.energies.get("direct", 0.0))
        self._energy_history.append(energy)

        if len(self._energy_history) < 3:
            return {"lss": self.default_lss}

        return {"lss": self._estimate_lss()}

    def _estimate_lss(self) -> float:
        """Estimate LSS from energy variation."""
        recent = np.array(self._energy_history[-self.window_size :])
        n = len(recent)

        if n < 3:
            return self.default_lss

        # Fit linear trend
        x = np.arange(n)
        slope, intercept = np.polyfit(x, recent, 1)
        trend = slope * x + intercept

        # Compute residuals
        residuals = recent - trend
        residual_std = np.std(residuals)

        # LSS = trend magnitude / residual noise
        trend_magnitude = abs(slope * n)

        eps = 1e-10
        return float(trend_magnitude / (residual_std + eps))

    def reset(self) -> None:
        """Clear energy history for new optimization run."""
        self._energy_history = []
