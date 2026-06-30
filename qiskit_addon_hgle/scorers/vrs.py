"""Variance Reduction Score (VRS) scorer.

VRS measures how much a strategy reduces variance compared to direct:
    VRS_i = σ_D² / σ_i²

A VRS > 1 indicates variance reduction (good for exploration phase).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..policies.base import PolicyInput


@dataclass
class VRSScorer:
    """Variance Reduction Score with rolling estimation.

    VRS measures how much each strategy reduces variance compared to
    direct estimation. Higher VRS means better variance reduction.

    This scorer is stateful - it tracks energy histories to compute
    rolling variance estimates. During warmup (before sufficient history
    is accumulated), it returns default theoretical values.

    Reference: Eq. 6.8 in adaptive_compression_theory document.

    Args:
        warmup: Iterations before using measured variance. Default: 15.
        cap: Maximum VRS value to prevent extreme weights. Default: 5.0.
        window_size: Rolling window size for variance estimation. Default: 10.
        default_vrs: Default VRS values during warmup.
            Default: {"svd": 2.0, "parity": 1.1, "direct": 1.0}

    Example:
        >>> scorer = VRSScorer(warmup=15, cap=5.0)
        >>> for i in range(20):
        ...     scores = scorer.compute(policy_input)
        >>> # After warmup, returns measured variance ratios
    """

    warmup: int = 15
    cap: float = 5.0
    window_size: int = 10
    default_vrs: dict[str, float] = field(
        default_factory=lambda: {"svd": 2.0, "parity": 1.1, "direct": 1.0}
    )

    # Internal state
    _energy_histories: dict[str, list[float]] = field(
        default_factory=dict, init=False, repr=False
    )

    def compute(self, inp: "PolicyInput") -> dict[str, float]:
        """Compute VRS for each strategy.

        Args:
            inp: PolicyInput with energy values.

        Returns:
            Dictionary mapping "vrs_{strategy}" to VRS value.
        """
        # Update energy histories
        for name, energy in inp.energies.items():
            if name not in self._energy_histories:
                self._energy_histories[name] = []
            self._energy_histories[name].append(energy)

        # Check if we have enough history
        direct_history = self._energy_histories.get("direct", [])
        if len(direct_history) < self.warmup:
            # Return default values during warmup
            return {f"vrs_{name}": self.default_vrs.get(name, 1.0) for name in inp.energies}

        # Compute rolling variances
        var_direct = self._rolling_variance("direct")

        result = {}
        for name in inp.energies:
            if name == "direct":
                result["vrs_direct"] = 1.0
            else:
                var_i = self._rolling_variance(name)
                # VRS = σ_D² / σ_i², capped
                vrs = var_direct / max(var_i, 1e-10)
                result[f"vrs_{name}"] = min(vrs, self.cap)

        return result

    def _rolling_variance(self, name: str) -> float:
        """Compute rolling variance from recent history."""
        history = self._energy_histories.get(name, [])
        if len(history) < 2:
            return 1.0

        recent = history[-self.window_size :]
        return float(np.var(recent)) + 1e-10  # Add small constant for stability

    def reset(self) -> None:
        """Clear energy histories for new optimization run."""
        self._energy_histories = {}
