"""Layer collapse strategy handler for fixing early QAOA layers.

This module implements the layer collapse strategy that fixes early QAOA
layers to universal parameter values, reducing the effective optimization
dimension.

This is a private module - the underscore prefix indicates it is not part
of the public API.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._base_handler import EvaluationContext, StrategyHandler
from ._registry import register_handler
from .configs import LayerCollapseConfig


@register_handler(LayerCollapseConfig)
class _LayerCollapseHandler(StrategyHandler[LayerCollapseConfig]):
    """Handler for layer collapse parameter transformation.

    This handler fixes early QAOA layers to universal parameter values,
    reducing the effective optimization dimension from 2p to 2(p - n_fixed).

    The universal values (γ=0.6155, β=0.3927) are optimal for p=1 MaxCut
    on 3-regular graphs. For arbitrary graphs, set use_universal_params=False
    to disable the automatic value setting.
    """

    def on_prepare(self, ctx: EvaluationContext) -> EvaluationContext:
        """Apply layer collapse transformation to parameters.

        Fixes early QAOA layers to universal parameter values.

        Args:
            ctx: Evaluation context with params to transform.

        Returns:
            Context with transformed_params updated.
        """
        ctx.transformed_params = self._apply_layer_collapse(
            ctx.transformed_params, ctx.iteration
        )
        ctx.extra["layer_collapse_active"] = True
        return ctx

    def _apply_layer_collapse(
        self,
        params: NDArray[np.float64],
        iteration: int,
    ) -> NDArray[np.float64]:
        """Apply layer collapse transformation to parameters.

        Args:
            params: Original parameters [γ₁, ..., γₚ, β₁, ..., βₚ].
            iteration: Current iteration (for potential warmup phase).

        Returns:
            Parameters with early layers fixed to universal values.
        """
        n_params = len(params)
        p = n_params // 2  # Number of QAOA layers

        if self.config.n_layers_to_fix >= p:
            return params

        result = params.copy()

        if self.config.use_universal_params:
            # Fix gamma values for early layers
            for i in range(self.config.n_layers_to_fix):
                result[i] = self.config.gamma_universal
            # Fix beta values for early layers
            for i in range(self.config.n_layers_to_fix):
                result[p + i] = self.config.beta_universal

        return result

    def clear(self) -> None:
        """Reset handler state (no state to clear)."""
        pass
