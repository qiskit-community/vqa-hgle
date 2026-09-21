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

"""Linear algebra utilities with optional GPU acceleration.

This module provides SVD computation with automatic backend selection:
- PyTorch with CUDA (NVIDIA GPU)
- PyTorch with MPS (Apple Silicon)
- PyTorch CPU
- SciPy/NumPy CPU fallback

The best available backend is selected automatically.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    from scipy.linalg import svd as _scipy_svd

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _select_torch_device() -> torch.device:
    """Select the best available torch device.

    Returns:
        torch.device: cuda > mps > cpu

    Note: As of PyTorch 2.x, MPS does not support linalg_svd and falls
    back to CPU automatically. We still attempt MPS first so that when
    support is added, it will be used automatically.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        if torch.backends.mps.is_built():
            return torch.device("mps")
    return torch.device("cpu")


def _svd_torch(
    matrix: NDArray[np.float64],
    full_matrices: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """SVD using PyTorch with GPU acceleration when available.

    On CUDA GPUs, this provides significant speedup for large matrices.
    On MPS (Apple Silicon), PyTorch currently falls back to CPU for SVD,
    but this may change in future versions.
    On CPU, PyTorch's SVD may still be faster than NumPy for large matrices
    due to different BLAS optimizations.

    Args:
        matrix: Input matrix.
        full_matrices: If False, returns reduced SVD.

    Returns:
        Tuple of (U, S, Vh).
    """
    import warnings

    tensor = torch.as_tensor(np.asarray(matrix))

    try:
        device = _select_torch_device()
        x = tensor.float().to(device=device)
        with warnings.catch_warnings():
            # Suppress MPS fallback warning until PyTorch adds SVD support
            warnings.filterwarnings("ignore", message=".*MPS backend.*")
            u, s, vh = torch.linalg.svd(x, full_matrices=full_matrices)
    except (RuntimeError, NotImplementedError):
        x_cpu = tensor.float().to(device="cpu")
        u, s, vh = torch.linalg.svd(x_cpu, full_matrices=full_matrices)

    return u.cpu().numpy(), s.cpu().numpy(), vh.cpu().numpy()


def _svd_numpy_scipy(
    matrix: NDArray[np.float64],
    full_matrices: bool = False,
    lapack_driver: Literal["gesdd", "gesvd"] = "gesdd",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """CPU-only SVD using SciPy (preferred) or NumPy.

    Args:
        matrix: Input matrix.
        full_matrices: If False, returns reduced SVD.
        lapack_driver: LAPACK driver to use (gesdd is faster, gesvd more stable).

    Returns:
        Tuple of (U, S, Vh).
    """
    arr = np.asarray(matrix)
    if _HAS_SCIPY:
        u, s, vh = _scipy_svd(arr, full_matrices=full_matrices, lapack_driver=lapack_driver)
    else:
        u, s, vh = np.linalg.svd(arr, full_matrices=full_matrices)
    return u, s, vh


_AUTO_TORCH_MIN_ELEMENTS = 100_000


def safe_svd(
    matrix: NDArray[np.float64],
    full_matrices: bool = False,
    prefer: Literal["auto", "numpy", "torch"] = "auto",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute SVD with the best available backend.

    Automatically selects GPU acceleration if PyTorch is available
    and a compatible device (CUDA or MPS) is present.

    Args:
        matrix: 2D array of shape (m, n).
        full_matrices: If False, returns reduced SVD (default).
        prefer: Backend preference:
            - "auto": Use torch for large matrices (>100k elements) if available
            - "torch": Force torch backend (raises if unavailable)
            - "numpy": Force numpy/scipy backend

    Returns:
        Tuple of (U, S, Vh) where:
            - U: Left singular vectors, shape (m, k) where k = min(m, n)
            - S: Singular values, shape (k,)
            - Vh: Right singular vectors, shape (k, n)

    Raises:
        RuntimeError: If torch backend requested but not installed.

    Example:
        >>> A = np.random.randn(1000, 500)
        >>> U, S, Vh = safe_svd(A)  # Auto-selects GPU if available and matrix is large
        >>> U_cpu, S_cpu, Vh_cpu = safe_svd(A, prefer="numpy")  # Force CPU
    """
    if prefer == "torch" and not _HAS_TORCH:
        raise RuntimeError("PyTorch backend requested but torch is not installed.")

    use_torch = False
    if prefer == "torch":
        use_torch = True
    elif prefer == "auto" and _HAS_TORCH:
        n_elements = matrix.shape[0] * matrix.shape[1]
        use_torch = n_elements >= _AUTO_TORCH_MIN_ELEMENTS

    if use_torch:
        return _svd_torch(matrix, full_matrices=full_matrices)
    return _svd_numpy_scipy(matrix, full_matrices=full_matrices)


def get_svd_backend() -> str:
    """Return the SVD backend that will be used.

    Returns:
        String describing the backend: "torch-cuda", "torch-mps", "torch-cpu",
        "scipy", or "numpy".
    """
    if _HAS_TORCH:
        device = _select_torch_device()
        return f"torch-{device.type}"
    if _HAS_SCIPY:
        return "scipy"
    return "numpy"


def is_gpu_available() -> bool:
    """Check if GPU/accelerator is available for SVD.

    Note: As of PyTorch 2.x, MPS (Apple Silicon) does not support
    linalg_svd and falls back to CPU. This function still returns True
    for MPS so that when support is added, no code changes are needed.

    Returns:
        True if CUDA or MPS is available via PyTorch.
    """
    if not _HAS_TORCH:
        return False
    if torch.cuda.is_available():
        return True
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return bool(torch.backends.mps.is_built())
    return False
