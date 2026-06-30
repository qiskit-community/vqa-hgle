"""Bias Detection Score (BDS) scorer.

BDS detects systematic deviation of compressed estimates from direct:
    BDS_i = 1 - |E_i - E_D| / scale

BDS near 1.0 indicates low bias (estimate agrees with direct).
BDS near 0.0 indicates high bias (significant systematic deviation).

This is particularly important for irregular topologies (e.g., Heavy Hex)
where SVD can capture variance well but introduce systematic bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..policies.base import PolicyInput


@dataclass
class BDSScorer:
    """Bias Detection Score for irregular topologies.

    BDS measures the systematic deviation of compressed estimates from
    the direct (unbiased) estimate. Unlike CQS which measures variance
    captured, BDS detects when compression introduces systematic bias.

    This scorer is stateful - it uses rolling windows to detect
    persistent bias (not random fluctuations).

    Reference: docs/proposals/bias_detection_score_proposal.md

    Args:
        warmup: Iterations before computing rolling BDS. Default: 5.
        threshold: Fraction of energy magnitude that constitutes
            significant bias. Default: 0.2 (20% deviation triggers BDS=0).
        window_size: Rolling window size. Default: 10.

    Example:
        >>> scorer = BDSScorer(warmup=5, threshold=0.2)
        >>> # After warmup, detects if SVD consistently deviates from direct
    """

    warmup: int = 5
    threshold: float = 0.2
    window_size: int = 10

    # Internal state
    _energy_histories: dict[str, list[float]] = field(
        default_factory=dict, init=False, repr=False
    )

    def compute(self, inp: "PolicyInput") -> dict[str, float]:
        """Compute BDS for each strategy.

        Args:
            inp: PolicyInput with energy values.

        Returns:
            Dictionary mapping "bds_{strategy}" to BDS value.
        """
        # Update energy histories
        for name, energy in inp.energies.items():
            if name not in self._energy_histories:
                self._energy_histories[name] = []
            self._energy_histories[name].append(energy)

        direct_history = self._energy_histories.get("direct", [])

        # Return default (no bias detected) during warmup
        if len(direct_history) < self.warmup:
            return {f"bds_{name}": 1.0 for name in inp.energies}

        # Compute rolling BDS
        return self._compute_rolling_bds(inp.energies.keys())

    def _compute_rolling_bds(self, strategy_names) -> dict[str, float]:
        """Compute rolling BDS from energy histories."""
        result = {}

        # Get recent windows
        direct_recent = np.array(self._energy_histories["direct"][-self.window_size :])
        mean_direct = np.mean(direct_recent)

        # Scale is a fraction of energy magnitude
        scale = max(self.threshold * abs(mean_direct), 1e-10)

        for name in strategy_names:
            if name == "direct":
                result["bds_direct"] = 1.0
                continue

            recent = np.array(self._energy_histories[name][-self.window_size :])
            # Ensure same length
            min_len = min(len(recent), len(direct_recent))
            if min_len < 2:
                result[f"bds_{name}"] = 1.0
                continue

            recent = recent[-min_len:]
            direct_window = direct_recent[-min_len:]

            # Mean deviation captures systematic bias (not random fluctuation)
            mean_dev = np.mean(recent - direct_window)

            # BDS = 1 - |mean_deviation| / scale
            bds = max(0.0, min(1.0, 1.0 - abs(mean_dev) / scale))
            result[f"bds_{name}"] = float(bds)

        return result

    def reset(self) -> None:
        """Clear energy histories for new optimization run."""
        self._energy_histories = {}
