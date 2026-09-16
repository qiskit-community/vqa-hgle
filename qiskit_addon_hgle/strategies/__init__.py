"""Pluggable compression strategies for HGLE.

This module provides the strategy protocol and implementations for
different compression approaches.
"""

from .base import CompressionStrategy
from .cached import CachedCompression
from .direct import DirectCompression
from .leverage import LeverageCompression

__all__ = [
    # Strategy protocol and implementations
    "CompressionStrategy",
    "LeverageCompression",
    "DirectCompression",
    "CachedCompression",
]
