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
from .linalg import get_svd_backend, is_gpu_available, safe_svd
from .compression import (
    CompressionResult,
    compress_feature_matrix,
    compute_effective_rank,
    compute_kappa_r,
    compute_leverage_scores,
    hgle_energy_estimate,
)
from .diagnostics import (
    HESDiagnostics,
    compute_eds,
    compute_hes,
    compute_scs,
    compute_sss,
    compute_wcs,
)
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
from .direct_aer_sampler import DirectAerSamplerAdapter
from .hgle import HGLE, HGLEResult
from .sampler import HGLEConfig, HGLEEvaluation, HGLESampler
from .strategies import (
    AdaptiveMultiFidelityCompression,
    AdaptiveMultiFidelityConfig,
    AdaptiveRankCompression,
    AdaptiveShotsConfig,
    CachedCompression,
    CompressionStrategy,
    DirectCompression,
    LayerCollapseConfig,
    LeverageCompression,
    ParityBasisCompression,
    SurrogateConfig,
    WarmstartConfig,
)
from .diagnostics_multi_fidelity import (
    MultiFidelityDiagnostics,
    compute_cqs,
    compute_css,
    compute_ees,
    compute_lss,
    compute_multi_fidelity_diagnostics,
    compute_vrs,
    compute_weights_from_css,
)
from .policies import (
    CSSWeightPolicy,
    FixedWeightPolicy,
    PolicyInput,
    PolicyOutput,
    WeightPolicy,
)
from .scorers import (
    BDSScorer,
    CQSScorer,
    DiagnosticScorer,
    EESScorer,
    LSSScorer,
    VRSScorer,
)
from .systems import LABSSystem, MarketSplitSystem, MaxCutSystem, MISSystem, SystemDefinition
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
from .dfo_trust_region import DFOConfig, DFOTrustRegion
from .crvg_trust_region import CRVGConfig, CRVGTrustRegion, crvg_minimize
from .qfi_trust_region import AxisModelMismatchError, QFIConfig, QFITrustRegion
from .qfi import qfi_lincomb_qgt, qfi_manual_overlap

__all__ = [
    # Linear Algebra Utilities (GPU-accelerated SVD)
    "safe_svd",
    "get_svd_backend",
    "is_gpu_available",
    # Layer 1: Pure Functions - Compression
    "compress_feature_matrix",
    "compute_leverage_scores",
    "compute_effective_rank",
    "compute_kappa_r",
    "hgle_energy_estimate",
    "CompressionResult",
    # Layer 1: Pure Functions - Features (Ising/2-local)
    "build_ising_features",
    "build_ising_features_with_counts",
    "extract_ising_structure",
    "compute_ising_energy",
    # Layer 1: Pure Functions - Features (Higher-order/k-local)
    "build_higher_order_features",
    "build_higher_order_features_with_counts",
    "extract_higher_order_structure",
    "compute_higher_order_energy",
    "get_hamiltonian_locality",
    "is_ising_hamiltonian",
    # Layer 1: Pure Functions - Diagnostics
    "compute_eds",
    "compute_scs",
    "compute_wcs",
    "compute_sss",
    "compute_hes",
    "HESDiagnostics",
    # Layer 2: HGLE Sampler
    "HGLESampler",
    "HGLEConfig",
    "HGLEEvaluation",
    "DirectAerSamplerAdapter",
    # Layer 3: Adaptive HGLE
    "AdaptiveHGLE",
    "AdaptiveConfig",
    "CELAdaptiveHGLE",
    "CELConfig",
    "CELRetuneConfig",
    "CELRetuneResult",
    "run_with_cel_retuning",
    # Layer 4: Algorithm Interface
    "HGLE",
    "HGLEResult",
    # Trust-Region Optimizer
    "HGLETrustRegion",
    "TrustRegionConfig",
    "TrustRegionResult",
    # DFO Trust-Region Optimizer
    "DFOTrustRegion",
    "DFOConfig",
    # CRVG Optimizer
    "CRVGTrustRegion",
    "CRVGConfig",
    "crvg_minimize",
    # QFI Trust-Region Optimizer
    "QFITrustRegion",
    "QFIConfig",
    "AxisModelMismatchError",
    "qfi_lincomb_qgt",
    "qfi_manual_overlap",
    # Compression Strategies
    "CompressionStrategy",
    "LeverageCompression",
    "AdaptiveRankCompression",
    "CachedCompression",
    "ParityBasisCompression",
    "DirectCompression",
    "AdaptiveMultiFidelityCompression",
    # Strategy Configuration Classes
    "WarmstartConfig",
    "LayerCollapseConfig",
    "SurrogateConfig",
    "AdaptiveShotsConfig",
    "AdaptiveMultiFidelityConfig",
    # Multi-Fidelity Diagnostics
    "MultiFidelityDiagnostics",
    "compute_cqs",
    "compute_vrs",
    "compute_lss",
    "compute_ees",
    "compute_css",
    "compute_weights_from_css",
    "compute_multi_fidelity_diagnostics",
    # Weight Policies
    "WeightPolicy",
    "PolicyInput",
    "PolicyOutput",
    "CSSWeightPolicy",
    "FixedWeightPolicy",
    # Diagnostic Scorers
    "DiagnosticScorer",
    "CQSScorer",
    "VRSScorer",
    "BDSScorer",
    "EESScorer",
    "LSSScorer",
    # Problem-Specific Systems
    "SystemDefinition",
    "MaxCutSystem",
    "MISSystem",
    "LABSSystem",
    "MarketSplitSystem",
    # Transpilation Utilities
    "HAS_QOPT_BEST_PRACTICES",
    "HAS_ANNOTATED_ANSATZ",
    "HAS_TRANSPILATION_PASSES",
    "TranspilationConfig",
    "create_qaoa_ansatz",
    "create_pass_manager",
    "transpile_qaoa_circuit",
    "get_optimization_status",
]

__version__ = "0.1.0"
