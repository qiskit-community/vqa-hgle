"""Fixed weight policy for baselines and ablations.

A simple policy that returns constant weights regardless of
diagnostic scores. Useful for:
- Baseline comparisons
- Ablation studies
- Testing specific weight configurations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from .base import PolicyInput, PolicyOutput


@dataclass
class FixedWeightPolicy:
    """Fixed weight policy returning constant weights.

    This policy ignores all diagnostic information and returns
    the same weights every iteration. Useful for baselines and
    ablation studies.

    Args:
        weights: Fixed weights keyed by strategy name.
            Default: {"svd": 0.5, "parity": 0.3, "direct": 0.2}

    Example:
        >>> policy = FixedWeightPolicy({"svd": 0.33, "parity": 0.33, "direct": 0.34})
        >>> output = policy.update(any_input)
        >>> output.weights  # Always {"svd": 0.33, "parity": 0.33, "direct": 0.34}
    """

    weights: dict[str, float] = field(
        default_factory=lambda: {"svd": 0.5, "parity": 0.3, "direct": 0.2}
    )

    def __post_init__(self) -> None:
        """Normalize weights to sum to 1.0."""
        total = sum(self.weights.values())
        if total > 0 and abs(total - 1.0) > 1e-6:
            self.weights = {k: v / total for k, v in self.weights.items()}

    def update(self, inp: PolicyInput) -> PolicyOutput:
        """Return fixed weights regardless of input.

        Args:
            inp: PolicyInput (ignored).

        Returns:
            PolicyOutput with fixed weights and minimal diagnostics.
        """
        return PolicyOutput(
            weights=self.weights.copy(),
            diagnostics={"policy": "fixed"},
        )

    def reset(self) -> None:
        """No-op for stateless policy."""
        pass

    @classmethod
    def uniform(cls, strategies: list[str] | None = None) -> "FixedWeightPolicy":
        """Create a policy with uniform weights.

        Args:
            strategies: Strategy names. Default: ["svd", "parity", "direct"]

        Returns:
            FixedWeightPolicy with equal weights.
        """
        if strategies is None:
            strategies = ["svd", "parity", "direct"]
        n = len(strategies)
        return cls(weights={s: 1.0 / n for s in strategies})

    @classmethod
    def svd_only(cls) -> "FixedWeightPolicy":
        """Create a policy that uses only SVD compression."""
        return cls(weights={"svd": 1.0, "parity": 0.0, "direct": 0.0})

    @classmethod
    def direct_only(cls) -> "FixedWeightPolicy":
        """Create a policy that uses only direct estimation."""
        return cls(weights={"svd": 0.0, "parity": 0.0, "direct": 1.0})

    @classmethod
    def parity_only(cls) -> "FixedWeightPolicy":
        """Create a policy that uses only parity basis compression."""
        return cls(weights={"svd": 0.0, "parity": 1.0, "direct": 0.0})
