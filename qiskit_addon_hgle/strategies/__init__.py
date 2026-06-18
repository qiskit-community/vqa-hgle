"""Pluggable compression strategies for HGLE.

This module provides the strategy protocol and implementations for
different compression approaches.
"""

from .adaptive_rank import AdaptiveRankCompression
from .base import CompressionStrategy
from .cached import CachedCompression
from .leverage import LeverageCompression

__all__ = [
    "CompressionStrategy",
    "LeverageCompression",
    "AdaptiveRankCompression",
    "CachedCompression",
]
