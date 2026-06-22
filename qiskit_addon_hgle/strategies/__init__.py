"""Pluggable compression strategies for HGLE.

This module provides the strategy protocol and implementations for
different compression approaches, as well as configuration classes
for composable strategy support.
"""

from .adaptive_rank import AdaptiveRankCompression
from .base import CompressionStrategy
from .cached import CachedCompression
from .configs import (
    AdaptiveShotsConfig,
    LayerCollapseConfig,
    SurrogateConfig,
    WarmstartConfig,
)
from .leverage import LeverageCompression
from .parity_basis import ParityBasisCompression

__all__ = [
    # Strategy protocol and implementations
    "CompressionStrategy",
    "LeverageCompression",
    "AdaptiveRankCompression",
    "CachedCompression",
    "ParityBasisCompression",
    # Strategy configuration classes
    "WarmstartConfig",
    "LayerCollapseConfig",
    "SurrogateConfig",
    "AdaptiveShotsConfig",
]
