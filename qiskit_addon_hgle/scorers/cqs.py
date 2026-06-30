"""Compression Quality Score (CQS) scorer.

CQS measures the fidelity of compression: CQS = 1 - κ_r

A CQS of 1.0 means perfect compression (no information loss).
A CQS of 0.0 means complete loss of information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..policies.base import PolicyInput


@dataclass
class CQSScorer:
    """Compression Quality Score: CQS = 1 - κ_r.

    This is a stateless scorer - it computes CQS directly from
    the kappa values in the policy input without tracking history.

    The CQS measures how much of the signal is captured by compression.
    Higher CQS means better compression quality (less residual).

    Reference: Eq. 6.7 in adaptive_compression_theory document.

    Example:
        >>> scorer = CQSScorer()
        >>> inp = PolicyInput(kappas={"svd": 0.1, "parity": 0.0, "direct": 0.0}, ...)
        >>> scores = scorer.compute(inp)
        >>> # Returns: {"cqs_svd": 0.9, "cqs_parity": 1.0, "cqs_direct": 1.0}
    """

    def compute(self, inp: "PolicyInput") -> dict[str, float]:
        """Compute CQS for each strategy.

        Args:
            inp: PolicyInput with kappa values.

        Returns:
            Dictionary mapping "cqs_{strategy}" to CQS value.
        """
        return {f"cqs_{name}": 1.0 - kappa for name, kappa in inp.kappas.items()}

    def reset(self) -> None:
        """No-op for stateless scorer."""
        pass
