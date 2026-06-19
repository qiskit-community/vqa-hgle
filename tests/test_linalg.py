"""Tests for linalg module with GPU-accelerated SVD."""

import numpy as np
import pytest

from qiskit_addon_hgle.linalg import (
    safe_svd,
    get_svd_backend,
    is_gpu_available,
    _HAS_TORCH,
    _HAS_SCIPY,
)


class TestSafeSVD:
    """Tests for safe_svd function."""

    def test_basic_svd(self):
        """Test basic SVD computation."""
        A = np.random.randn(50, 30)
        U, S, Vh = safe_svd(A)

        assert U.shape == (50, 30)
        assert S.shape == (30,)
        assert Vh.shape == (30, 30)

    def test_svd_reconstruction(self):
        """Test that SVD can reconstruct the original matrix."""
        A = np.random.randn(40, 25)
        U, S, Vh = safe_svd(A)

        reconstructed = U @ np.diag(S) @ Vh
        error = np.linalg.norm(A - reconstructed) / np.linalg.norm(A)

        assert error < 1e-5

    def test_singular_values_sorted(self):
        """Test that singular values are sorted in descending order."""
        A = np.random.randn(30, 20)
        _, S, _ = safe_svd(A)

        assert np.all(S[:-1] >= S[1:])

    def test_singular_values_non_negative(self):
        """Test that singular values are non-negative."""
        A = np.random.randn(25, 15)
        _, S, _ = safe_svd(A)

        assert np.all(S >= 0)

    def test_orthonormal_u(self):
        """Test that U has orthonormal columns."""
        A = np.random.randn(50, 30)
        U, _, _ = safe_svd(A)

        identity = U.T @ U
        assert np.allclose(identity, np.eye(30), atol=1e-5)

    def test_orthonormal_vh(self):
        """Test that Vh has orthonormal rows."""
        A = np.random.randn(50, 30)
        _, _, Vh = safe_svd(A)

        identity = Vh @ Vh.T
        assert np.allclose(identity, np.eye(30), atol=1e-5)

    def test_tall_matrix(self):
        """Test SVD on tall matrix (m > n)."""
        A = np.random.randn(100, 20)
        U, S, Vh = safe_svd(A)

        assert U.shape == (100, 20)
        assert S.shape == (20,)
        assert Vh.shape == (20, 20)

    def test_wide_matrix(self):
        """Test SVD on wide matrix (m < n)."""
        A = np.random.randn(20, 100)
        U, S, Vh = safe_svd(A)

        assert U.shape == (20, 20)
        assert S.shape == (20,)
        assert Vh.shape == (20, 100)

    def test_square_matrix(self):
        """Test SVD on square matrix."""
        A = np.random.randn(30, 30)
        U, S, Vh = safe_svd(A)

        assert U.shape == (30, 30)
        assert S.shape == (30,)
        assert Vh.shape == (30, 30)

    def test_full_matrices_false(self):
        """Test reduced SVD (default)."""
        A = np.random.randn(50, 30)
        U, S, Vh = safe_svd(A, full_matrices=False)

        assert U.shape == (50, 30)
        assert S.shape == (30,)
        assert Vh.shape == (30, 30)

    def test_full_matrices_true(self):
        """Test full SVD."""
        A = np.random.randn(50, 30)
        U, S, Vh = safe_svd(A, full_matrices=True)

        assert U.shape == (50, 50)
        assert S.shape == (30,)
        assert Vh.shape == (30, 30)

    def test_prefer_numpy(self):
        """Test forcing numpy backend."""
        A = np.random.randn(30, 20)
        U, S, Vh = safe_svd(A, prefer="numpy")

        reconstructed = U @ np.diag(S) @ Vh
        error = np.linalg.norm(A - reconstructed) / np.linalg.norm(A)

        assert error < 1e-5

    @pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
    def test_prefer_torch(self):
        """Test forcing torch backend."""
        A = np.random.randn(30, 20)
        U, S, Vh = safe_svd(A, prefer="torch")

        reconstructed = U @ np.diag(S) @ Vh
        error = np.linalg.norm(A - reconstructed) / np.linalg.norm(A)

        assert error < 1e-5

    def test_prefer_torch_without_torch_raises(self):
        """Test that requesting torch without it installed raises."""
        if _HAS_TORCH:
            pytest.skip("PyTorch is installed")

        A = np.random.randn(30, 20)
        with pytest.raises(RuntimeError, match="torch is not installed"):
            safe_svd(A, prefer="torch")

    def test_deterministic_results(self):
        """Test that SVD produces deterministic results."""
        A = np.random.randn(30, 20)

        U1, S1, Vh1 = safe_svd(A)
        U2, S2, Vh2 = safe_svd(A)

        assert np.allclose(S1, S2)
        # U and Vh may differ by sign, but U @ diag(S) @ Vh should be same
        reconstructed1 = U1 @ np.diag(S1) @ Vh1
        reconstructed2 = U2 @ np.diag(S2) @ Vh2
        assert np.allclose(reconstructed1, reconstructed2)

    def test_rank_deficient_matrix(self):
        """Test SVD on rank-deficient matrix."""
        # Create a rank-2 matrix
        A = np.outer(np.random.randn(30), np.random.randn(20))
        A += np.outer(np.random.randn(30), np.random.randn(20))

        U, S, Vh = safe_svd(A)

        # Should have only 2 significant singular values
        assert S[0] > 1e-10
        assert S[1] > 1e-10
        assert S[2] < 1e-10

    def test_zero_matrix(self):
        """Test SVD on zero matrix."""
        A = np.zeros((20, 15))
        U, S, Vh = safe_svd(A)

        assert np.allclose(S, 0)

    def test_identity_matrix(self):
        """Test SVD on identity matrix."""
        A = np.eye(20)
        U, S, Vh = safe_svd(A)

        assert np.allclose(S, 1)


class TestAutoBackendSelection:
    """Tests for automatic backend selection based on matrix size."""

    def test_small_matrix_uses_numpy(self):
        """Test that small matrices use numpy/scipy backend."""
        # 50x50 = 2500 elements, below 100k threshold
        A = np.random.randn(50, 50)
        U, S, Vh = safe_svd(A, prefer="auto")

        # Just verify it works - we can't easily check which backend was used
        assert U.shape == (50, 50)

    def test_large_matrix_uses_torch_if_available(self):
        """Test that large matrices use torch backend if available."""
        # 500x500 = 250k elements, above 100k threshold
        A = np.random.randn(500, 500)
        U, S, Vh = safe_svd(A, prefer="auto")

        assert U.shape == (500, 500)

    def test_results_match_between_backends(self):
        """Test that numpy and torch backends produce matching results."""
        if not _HAS_TORCH:
            pytest.skip("PyTorch not installed")

        A = np.random.randn(50, 30)

        U_np, S_np, Vh_np = safe_svd(A, prefer="numpy")
        U_torch, S_torch, Vh_torch = safe_svd(A, prefer="torch")

        # Singular values should match (torch uses float32, so looser tolerance)
        assert np.allclose(S_np, S_torch, rtol=1e-4, atol=1e-5)

        # Reconstructions should match
        recon_np = U_np @ np.diag(S_np) @ Vh_np
        recon_torch = U_torch @ np.diag(S_torch) @ Vh_torch
        # Torch uses float32 internally, so allow slightly larger tolerance
        assert np.allclose(recon_np, recon_torch, rtol=1e-4, atol=1e-5)


class TestGetSVDBackend:
    """Tests for get_svd_backend function."""

    def test_returns_string(self):
        """Test that get_svd_backend returns a string."""
        backend = get_svd_backend()
        assert isinstance(backend, str)

    def test_valid_backend_name(self):
        """Test that backend name is one of the expected values."""
        backend = get_svd_backend()
        valid_backends = ["torch-cuda", "torch-mps", "torch-cpu", "scipy", "numpy"]
        assert backend in valid_backends

    @pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
    def test_torch_backend_prefix(self):
        """Test that torch backend starts with 'torch-'."""
        backend = get_svd_backend()
        assert backend.startswith("torch-")

    @pytest.mark.skipif(_HAS_TORCH, reason="PyTorch is installed")
    def test_no_torch_returns_scipy_or_numpy(self):
        """Test that without torch, returns scipy or numpy."""
        backend = get_svd_backend()
        assert backend in ["scipy", "numpy"]


class TestIsGPUAvailable:
    """Tests for is_gpu_available function."""

    def test_returns_bool(self):
        """Test that is_gpu_available returns a boolean."""
        result = is_gpu_available()
        assert isinstance(result, bool)

    @pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")
    def test_consistent_with_backend(self):
        """Test that GPU availability is consistent with backend."""
        backend = get_svd_backend()
        gpu_available = is_gpu_available()

        if backend in ["torch-cuda", "torch-mps"]:
            assert gpu_available is True
        # Note: torch-cpu can have gpu_available=True if MPS is available
        # but falls back to CPU for SVD

    @pytest.mark.skipif(_HAS_TORCH, reason="PyTorch is installed")
    def test_no_torch_no_gpu(self):
        """Test that without torch, GPU is not available."""
        assert is_gpu_available() is False


class TestIntegrationWithCompression:
    """Integration tests with compression module."""

    def test_compression_uses_safe_svd(self):
        """Test that compression module works with safe_svd."""
        from qiskit_addon_hgle.compression import compress_feature_matrix

        A = np.random.randn(100, 50)
        energies = np.random.randn(100)
        coefficients = np.random.randn(50)

        result = compress_feature_matrix(A, energies, coefficients, rank=10)

        assert result.rank == 10
        assert 0 <= result.kappa_r <= 1
        assert len(result.leverage_scores) == 100

    def test_diagnostics_uses_safe_svd(self):
        """Test that diagnostics module works with safe_svd."""
        from qiskit_addon_hgle.diagnostics import compute_scs, compute_sss

        A = np.random.randn(100, 50)
        energies = np.random.randn(100)

        scs = compute_scs(A)
        assert 0 <= scs <= 1

        sss = compute_sss(A, energies, rank=10, n_bootstrap=5)
        assert 0 <= sss <= 1
