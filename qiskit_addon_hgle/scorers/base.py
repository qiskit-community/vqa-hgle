"""Base protocol for diagnostic scorers.

Scorers compute individual diagnostic metrics from PolicyInput data.
They are designed to be stateful (can track history) and composable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..policies.base import PolicyInput


@runtime_checkable
class DiagnosticScorer(Protocol):
    """Protocol for computing diagnostic scores.

    A DiagnosticScorer computes one or more diagnostic metrics from
    the policy input. Scorers can be stateful (tracking history for
    rolling estimates) or stateless.

    The scorer returns a dictionary of named scores that can be used
    by weight policies to compute CSS and final weights.

    Example:
        >>> scorer = CQSScorer()
        >>> scores = scorer.compute(policy_input)
        >>> # Returns: {"cqs_svd": 0.9, "cqs_parity": 1.0, "cqs_direct": 1.0}
    """

    def compute(self, inp: "PolicyInput") -> dict[str, float]:
        """Compute diagnostic scores from policy input.

        Args:
            inp: PolicyInput with energies, kappas, and context.

        Returns:
            Dictionary of score_name -> score_value.
            Keys should be descriptive (e.g., "cqs_svd", "vrs_parity").
        """
        ...

    def reset(self) -> None:
        """Reset internal state for a new optimization run.

        Stateful scorers (VRS, BDS) should clear their history.
        Stateless scorers (CQS, EES) can implement this as a no-op.
        """
        ...
