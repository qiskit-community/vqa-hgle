"""Base protocol and data structures for weight policies.

This module defines the core abstractions for weight policies:
- PolicyInput: Input data for policy decisions
- PolicyOutput: Output weights and diagnostics
- WeightPolicy: Protocol for all weight policies
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class PolicyInput:
    """Input data for weight policy decisions.

    Contains all information a policy needs to compute weights:
    - Energy estimates from each strategy
    - Compression quality metrics (kappa values)
    - Optimization progress (iteration, budget, best energy)
    - Optional extra data (variances, gradients, etc.)

    Attributes:
        energies: Energy estimates keyed by strategy name.
            Example: {"svd": -5.0, "parity": -4.9, "direct": -5.1}
        kappas: Residual fractions (κ_r) keyed by strategy name.
            Example: {"svd": 0.1, "parity": 0.0, "direct": 0.0}
        iteration: Current optimization iteration (0-indexed).
        total_budget: Total planned iterations for this optimization run.
        best_energy: Best energy seen so far in this run.
        extra: Optional additional data for advanced policies.
            May include: variances, gradients, LSS, initial_energy_gap, etc.
    """

    energies: dict[str, float]
    kappas: dict[str, float]
    iteration: int
    total_budget: int
    best_energy: float
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def strategy_names(self) -> list[str]:
        """List of strategy names in consistent order."""
        return sorted(self.energies.keys())

    @property
    def progress(self) -> float:
        """Optimization progress as fraction [0, 1]."""
        if self.total_budget <= 0:
            return 0.5
        return min(1.0, self.iteration / self.total_budget)


@dataclass(frozen=True)
class PolicyOutput:
    """Output from a weight policy.

    Contains the computed weights and all diagnostic scores
    for logging and debugging.

    Attributes:
        weights: Normalized weights keyed by strategy name.
            Example: {"svd": 0.5, "parity": 0.3, "direct": 0.2}
            Weights should sum to 1.0.
        diagnostics: All computed diagnostic scores.
            Includes CQS, VRS, BDS, EES, CSS, etc.
    """

    weights: dict[str, float]
    diagnostics: dict[str, float]

    def weights_tuple(self, order: list[str] | None = None) -> tuple[float, ...]:
        """Get weights as a tuple in specified order.

        Args:
            order: Strategy names in desired order.
                Default: ["svd", "parity", "direct"]

        Returns:
            Tuple of weights in the specified order.
        """
        if order is None:
            order = ["svd", "parity", "direct"]
        return tuple(self.weights.get(name, 0.0) for name in order)


@runtime_checkable
class WeightPolicy(Protocol):
    """Protocol for weight adaptation policies.

    A WeightPolicy computes strategy weights from diagnostic information.
    This abstraction separates weight logic from compression execution,
    enabling independent testing and easy swapping of policies.

    Implementations:
        - CSSWeightPolicy: Theory-aligned CSS formula from the paper
        - FixedWeightPolicy: Fixed weights for baselines/ablations
        - (Future) BanditWeightPolicy: Multi-armed bandit adaptation
        - (Future) RLWeightPolicy: Reinforcement learning adaptation

    Example:
        >>> policy = CSSWeightPolicy(tau_css=1.0)
        >>> output = policy.update(policy_input)
        >>> weights = output.weights  # {"svd": 0.5, "parity": 0.3, "direct": 0.2}
    """

    def update(self, inp: PolicyInput) -> PolicyOutput:
        """Compute new weights given current state.

        Args:
            inp: PolicyInput with energies, kappas, and context.

        Returns:
            PolicyOutput with weights and diagnostics.
        """
        ...

    def reset(self) -> None:
        """Reset internal state for a new optimization run.

        Called when starting a new optimization. Implementations should
        clear any accumulated history (energy histories, variance estimates,
        etc.) but preserve configuration parameters.
        """
        ...
