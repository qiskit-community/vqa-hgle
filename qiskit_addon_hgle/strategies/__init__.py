# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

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
