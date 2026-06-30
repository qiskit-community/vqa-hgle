"""Exploration-Exploitation Score (EES) scorer.

EES indicates the optimization phase:
    EES = σ(steepness * (0.5 - progress))

EES ≈ 1 during exploration (early optimization)
EES ≈ 0 during exploitation (late optimization)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..policies.base import PolicyInput


@dataclass
class EESScorer:
    """Exploration-Exploitation Score based on iteration progress.

    EES measures optimization progress, transitioning from exploration
    (high EES, favor variance reduction) to exploitation (low EES,
    favor fidelity).

    The basic formula is iteration-based:
        EES = σ(steepness * (0.5 - t/T))

    Optionally incorporates energy progress for more adaptive behavior:
        EES = σ(steepness * ((E_current - E_best)/ΔE_0 - t/T))

    Reference: Eq. 6.11 in adaptive_compression_theory document.

    Args:
        steepness: Sigmoid steepness parameter. Higher values give
            sharper transition. Default: 5.0.
        use_energy_progress: Whether to incorporate energy-based
            progress in addition to iteration-based. Default: False.

    Example:
        >>> scorer = EESScorer(steepness=5.0)
        >>> inp = PolicyInput(iteration=0, total_budget=100, ...)
        >>> scores = scorer.compute(inp)  # {"ees": 0.99...}
        >>> inp = PolicyInput(iteration=100, total_budget=100, ...)
        >>> scores = scorer.compute(inp)  # {"ees": 0.006...}
    """

    steepness: float = 5.0
    use_energy_progress: bool = False

    def compute(self, inp: "PolicyInput") -> dict[str, float]:
        """Compute EES from optimization progress.

        Args:
            inp: PolicyInput with iteration and budget info.

        Returns:
            Dictionary with "ees" key.
        """
        if inp.total_budget <= 0:
            return {"ees": 0.5}

        progress = inp.progress

        if self.use_energy_progress and inp.best_energy < float("inf"):
            # Energy-based EES (theory-aligned but noisier)
            initial_gap = inp.extra.get("initial_energy_gap")
            current_energy = inp.energies.get("direct", inp.best_energy)

            if initial_gap is not None and initial_gap > 1e-10:
                energy_progress = (current_energy - inp.best_energy) / initial_gap
                # Clamp to prevent extreme values
                energy_progress = max(-1.0, min(1.0, energy_progress))
                x = self.steepness * (energy_progress - progress)
            else:
                x = self.steepness * (0.5 - progress)
        else:
            # Pure iteration-based (simpler, more stable)
            x = self.steepness * (0.5 - progress)

        # Sigmoid
        ees = 1.0 / (1.0 + np.exp(-x))

        return {"ees": float(ees)}

    def reset(self) -> None:
        """No-op for stateless scorer."""
        pass
