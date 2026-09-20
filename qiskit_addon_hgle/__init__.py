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

"""HGLE: Hamiltonian-Guided Leverage Embedding for QAOA.

This package provides tools for QAOA parameter optimization using
Hamiltonian-Guided Leverage Embedding (HGLE), a compression technique
that uses leverage-score sampling to enable efficient energy landscape
approximation.

Architecture:
    Layer 1 (Pure Functions): Core compression primitives
    Layer 2 (HGLESampler): Stateful compression wrapper
    Layer 3 (AdaptiveHGLE): Self-tuning based on HES diagnostics
    Layer 4 (HGLE): MinimumEigensolver-like interface

Example:
    >>> from qiskit.circuit.library import QAOAAnsatz
    >>> from qiskit.primitives import StatevectorSampler
    >>> from qiskit_addon_hgle import HGLE
    >>>
    >>> # Create ansatz and cost operator
    >>> ansatz = QAOAAnsatz(cost_op, reps=2)
    >>>
    >>> # Use HGLE with adaptive configuration
    >>> hgle = HGLE(StatevectorSampler(), ansatz)
    >>> result = hgle.compute_minimum_eigenvalue(cost_op)
    >>>
    >>> print(f"Energy: {result.eigenvalue:.4f}")
"""

from .adaptive import (
    AdaptiveConfig,
    AdaptiveHGLE,
    CELAdaptiveHGLE,
    CELConfig,
    CELRetuneConfig,
    CELRetuneResult,
    run_with_cel_retuning,
)
from .compression import (
    CompressionResult,
    compress_feature_matrix,
    compute_effective_rank,
    compute_kappa_r,
    compute_leverage_scores,
    hgle_energy_estimate,
)
from .dfo_trust_region import DFOConfig, DFOTrustRegion
from .diagnostics import (
    HESDiagnostics,
    compute_eds,
    compute_hes,
    compute_scs,
    compute_sss,
    compute_wcs,
)
from .direct_aer_sampler import DirectAerSamplerAdapter
from .features import (
    build_ising_features,
    build_ising_features_with_counts,
    compute_ising_energy,
    extract_ising_structure,
)
from .features_higher_order import (
    build_higher_order_features,
    build_higher_order_features_with_counts,
    compute_higher_order_energy,
    extract_higher_order_structure,
    get_hamiltonian_locality,
    is_ising_hamiltonian,
)
from .hgle import HGLE, HGLEResult
from .linalg import get_svd_backend, is_gpu_available, safe_svd
from .qfi import qfi_lincomb_qgt, qfi_manual_overlap
from .qfi_trust_region import AxisModelMismatchError, QFIConfig, QFITrustRegion
from .sampler import HGLEConfig, HGLEEvaluation, HGLESampler
from .strategies import (
    CachedCompression,
    CompressionStrategy,
    DirectCompression,
    LeverageCompression,
)
from .systems import LABSSystem, MaxCutSystem, MISSystem, SystemDefinition
from .transpilation import (
    HAS_ANNOTATED_ANSATZ,
    HAS_QOPT_BEST_PRACTICES,
    HAS_TRANSPILATION_PASSES,
    TranspilationConfig,
    create_pass_manager,
    create_qaoa_ansatz,
    get_optimization_status,
    transpile_qaoa_circuit,
)
from .trust_region import HGLETrustRegion, TrustRegionConfig, TrustRegionResult

__all__ = [
    "HAS_ANNOTATED_ANSATZ",
    # Transpilation Utilities
    "HAS_QOPT_BEST_PRACTICES",
    "HAS_TRANSPILATION_PASSES",
    # Layer 4: Algorithm Interface
    "HGLE",
    "AdaptiveConfig",
    # Layer 3: Adaptive HGLE
    "AdaptiveHGLE",
    "AxisModelMismatchError",
    "CELAdaptiveHGLE",
    "CELConfig",
    "CELRetuneConfig",
    "CELRetuneResult",
    "CachedCompression",
    "CompressionResult",
    # Compression Strategies
    "CompressionStrategy",
    "DFOConfig",
    # DFO Trust-Region Optimizer
    "DFOTrustRegion",
    "DirectAerSamplerAdapter",
    "DirectCompression",
    "HESDiagnostics",
    "HGLEConfig",
    "HGLEEvaluation",
    "HGLEResult",
    # Layer 2: HGLE Sampler
    "HGLESampler",
    # Trust-Region Optimizer
    "HGLETrustRegion",
    "LABSSystem",
    "LeverageCompression",
    "MISSystem",
    "MaxCutSystem",
    "QFIConfig",
    # QFI Trust-Region Optimizer
    "QFITrustRegion",
    # Problem-Specific Systems
    "SystemDefinition",
    "TranspilationConfig",
    "TrustRegionConfig",
    "TrustRegionResult",
    # Layer 1: Pure Functions - Features (Higher-order/k-local)
    "build_higher_order_features",
    "build_higher_order_features_with_counts",
    # Layer 1: Pure Functions - Features (Ising/2-local)
    "build_ising_features",
    "build_ising_features_with_counts",
    # Layer 1: Pure Functions - Compression
    "compress_feature_matrix",
    # Layer 1: Pure Functions - Diagnostics
    "compute_eds",
    "compute_effective_rank",
    "compute_hes",
    "compute_higher_order_energy",
    "compute_ising_energy",
    "compute_kappa_r",
    "compute_leverage_scores",
    "compute_scs",
    "compute_sss",
    "compute_wcs",
    "create_pass_manager",
    "create_qaoa_ansatz",
    "extract_higher_order_structure",
    "extract_ising_structure",
    "get_hamiltonian_locality",
    "get_optimization_status",
    "get_svd_backend",
    "hgle_energy_estimate",
    "is_gpu_available",
    "is_ising_hamiltonian",
    "qfi_lincomb_qgt",
    "qfi_manual_overlap",
    "run_with_cel_retuning",
    # Linear Algebra Utilities (GPU-accelerated SVD)
    "safe_svd",
    "transpile_qaoa_circuit",
]

__version__ = "0.1.0"
