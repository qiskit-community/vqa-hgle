# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for linalg module with GPU-accelerated SVD."""

import numpy as np
import pytest

import vqa_hgle.linalg as linalg_module
from vqa_hgle.linalg import (
    _HAS_TORCH,
    get_svd_backend,
    is_gpu_available,
    safe_svd,
)


class _FakeDevice:
    """Stand-in for torch.device: just remembers its type string."""

    def __init__(self, type_: str):
        self.type = type_

    def __eq__(self, other):
        return isinstance(other, _FakeDevice) and other.type == self.type


class _FakeTensor:
    """Minimal stand-in for a torch.Tensor, enough for _svd_torch's chain of
    .float().to(device=...) calls and the final .cpu().numpy().
    """

    def __init__(self, array: np.ndarray):
        self._array = np.asarray(array, dtype=np.float64)

    def float(self):
        return self

    def to(self, device=None):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakeCuda:
    def __init__(self, available: bool):
        self._available = available

    def is_available(self):
        return self._available


class _FakeMPS:
    def __init__(self, available: bool, built: bool):
        self._available = available
        self._built = built

    def is_available(self):
        return self._available

    def is_built(self):
        return self._built


class _FakeBackends:
    def __init__(self, mps: "_FakeMPS | None"):
        if mps is not None:
            self.mps = mps


class _FakeLinalg:
    """Stand-in for torch.linalg, driving _svd_torch's success/failure path."""

    def __init__(self, raise_on_device: str | None = None):
        # If set, calling svd() on a tensor "placed" on this device raises,
        # forcing _svd_torch's CPU fallback branch.
        self._raise_on_device = raise_on_device

    def svd(self, x, full_matrices=False):
        u, s, vh = np.linalg.svd(x._array, full_matrices=full_matrices)
        return _FakeTensor(u), _FakeTensor(s), _FakeTensor(vh)


class _FakeTorch:
    """A minimal fake of the torch module, just enough surface area for
    linalg.py's _select_torch_device, _svd_torch, get_svd_backend, and
    is_gpu_available -- used to exercise those branches in an environment
    where real PyTorch is not installed.
    """

    def __init__(
        self,
        cuda_available: bool = False,
        mps_available: bool = False,
        mps_built: bool = False,
        has_mps_attr: bool = True,
        svd_error: Exception | None = None,
    ):
        self.cuda = _FakeCuda(cuda_available)
        self.backends = _FakeBackends(_FakeMPS(mps_available, mps_built) if has_mps_attr else None)
        self.linalg = _FakeLinalg()
        self._svd_error = svd_error
        self._svd_call_count = 0

    def device(self, type_: str):
        return _FakeDevice(type_)

    def as_tensor(self, array):
        return _FakeTensor(array)


class _FakeTorchWithSVDFailure(_FakeTorch):
    """A fake torch whose first SVD call raises, to exercise _svd_torch's
    except-and-retry-on-CPU fallback branch.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        outer_self = self

        class _FailOnceLinalg(_FakeLinalg):
            def svd(self, x, full_matrices=False):
                outer_self._svd_call_count += 1
                if outer_self._svd_call_count == 1:
                    raise RuntimeError("simulated device failure")
                return super().svd(x, full_matrices=full_matrices)

        self.linalg = _FailOnceLinalg()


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

        _U, S, _Vh = safe_svd(A)

        # Should have only 2 significant singular values
        assert S[0] > 1e-10
        assert S[1] > 1e-10
        assert S[2] < 1e-10

    def test_zero_matrix(self):
        """Test SVD on zero matrix."""
        A = np.zeros((20, 15))
        _U, S, _Vh = safe_svd(A)

        assert np.allclose(S, 0)

    def test_identity_matrix(self):
        """Test SVD on identity matrix."""
        A = np.eye(20)
        _U, S, _Vh = safe_svd(A)

        assert np.allclose(S, 1)

    def test_falls_back_to_numpy_without_scipy(self, monkeypatch):
        """Without scipy, _svd_numpy_scipy uses np.linalg.svd directly."""
        monkeypatch.setattr(linalg_module, "_HAS_SCIPY", False)

        A = np.random.randn(20, 12)
        U, S, Vh = safe_svd(A, prefer="numpy")

        reconstructed = U @ np.diag(S) @ Vh
        assert np.allclose(reconstructed, A, atol=1e-5)


class TestAutoBackendSelection:
    """Tests for automatic backend selection based on matrix size."""

    def test_small_matrix_uses_numpy(self):
        """Test that small matrices use numpy/scipy backend."""
        # 50x50 = 2500 elements, below 100k threshold
        A = np.random.randn(50, 50)
        U, _S, _Vh = safe_svd(A, prefer="auto")

        # Just verify it works - we can't easily check which backend was used
        assert U.shape == (50, 50)

    def test_large_matrix_uses_torch_if_available(self):
        """Test that large matrices use torch backend if available."""
        # 500x500 = 250k elements, above 100k threshold
        A = np.random.randn(500, 500)
        U, _S, _Vh = safe_svd(A, prefer="auto")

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

    def test_no_torch_no_scipy_returns_numpy(self, monkeypatch):
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", False)
        monkeypatch.setattr(linalg_module, "_HAS_SCIPY", False)

        assert get_svd_backend() == "numpy"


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


class TestSelectTorchDeviceWithFakeTorch:
    """Exercises _select_torch_device's cuda > mps > cpu priority using a
    fake torch module, since real PyTorch is not installed in this
    environment and these branches would otherwise be entirely uncovered.
    """

    def test_prefers_cuda_when_available(self, monkeypatch):
        fake = _FakeTorch(cuda_available=True, mps_available=True, mps_built=True)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)

        device = linalg_module._select_torch_device()
        assert device.type == "cuda"

    def test_falls_back_to_mps_when_built(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=True, mps_built=True)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)

        device = linalg_module._select_torch_device()
        assert device.type == "mps"

    def test_mps_available_but_not_built_falls_back_to_cpu(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=True, mps_built=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)

        device = linalg_module._select_torch_device()
        assert device.type == "cpu"

    def test_no_cuda_no_mps_falls_back_to_cpu(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)

        device = linalg_module._select_torch_device()
        assert device.type == "cpu"

    def test_backends_without_mps_attribute_falls_back_to_cpu(self, monkeypatch):
        """hasattr(torch.backends, "mps") guards platforms without any MPS
        backend object at all (e.g. older/non-Apple torch builds).
        """
        fake = _FakeTorch(cuda_available=False, has_mps_attr=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)

        device = linalg_module._select_torch_device()
        assert device.type == "cpu"


class TestSVDTorchWithFakeTorch:
    """Exercises _svd_torch's happy path and CPU-fallback-on-error path
    using a fake torch module.
    """

    def test_svd_torch_returns_correct_shapes(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        A = np.random.randn(20, 10)
        U, S, Vh = linalg_module._svd_torch(A)

        assert U.shape == (20, 10)
        assert S.shape == (10,)
        assert Vh.shape == (10, 10)

        reconstructed = U @ np.diag(S) @ Vh
        assert np.allclose(reconstructed, A, atol=1e-5)

    def test_svd_torch_falls_back_to_cpu_on_runtime_error(self, monkeypatch):
        """If the selected-device SVD call raises RuntimeError or
        NotImplementedError (e.g. an unsupported op on that backend),
        _svd_torch retries on CPU rather than propagating.
        """
        fake = _FakeTorchWithSVDFailure(cuda_available=True)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        A = np.random.randn(15, 8)
        U, S, Vh = linalg_module._svd_torch(A)

        assert fake._svd_call_count == 2
        reconstructed = U @ np.diag(S) @ Vh
        assert np.allclose(reconstructed, A, atol=1e-5)


class TestSafeSVDAutoSelectsFakeTorch:
    """Exercises safe_svd's "auto" branch actually dispatching to the torch
    path for large matrices, and "torch" explicitly, using a fake torch.
    """

    def test_auto_uses_torch_for_large_matrix(self, monkeypatch):
        fake = _FakeTorch()
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        # 400x300 = 120_000 elements, above the 100_000 auto-torch threshold.
        A = np.random.randn(400, 300)
        U, S, _Vh = safe_svd(A, prefer="auto")

        assert U.shape == (400, 300)
        assert S.shape == (300,)

    def test_explicit_torch_preference_dispatches_to_torch(self, monkeypatch):
        fake = _FakeTorch()
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        A = np.random.randn(10, 6)
        U, S, Vh = safe_svd(A, prefer="torch")

        reconstructed = U @ np.diag(S) @ Vh
        assert np.allclose(reconstructed, A, atol=1e-5)


class TestGetSVDBackendWithFakeTorch:
    """Exercises get_svd_backend's torch-present branch."""

    def test_reports_torch_cuda(self, monkeypatch):
        fake = _FakeTorch(cuda_available=True)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        assert get_svd_backend() == "torch-cuda"

    def test_reports_torch_cpu(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        assert get_svd_backend() == "torch-cpu"


class TestIsGPUAvailableWithFakeTorch:
    """Exercises is_gpu_available's torch-present branches."""

    def test_cuda_available_returns_true(self, monkeypatch):
        fake = _FakeTorch(cuda_available=True)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        assert is_gpu_available() is True

    def test_mps_available_and_built_returns_true(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=True, mps_built=True)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        assert is_gpu_available() is True

    def test_mps_available_but_not_built_returns_false(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=True, mps_built=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        assert is_gpu_available() is False

    def test_no_cuda_no_mps_returns_false(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, mps_available=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        assert is_gpu_available() is False

    def test_backends_without_mps_attribute_returns_false(self, monkeypatch):
        fake = _FakeTorch(cuda_available=False, has_mps_attr=False)
        monkeypatch.setattr(linalg_module, "torch", fake, raising=False)
        monkeypatch.setattr(linalg_module, "_HAS_TORCH", True)

        assert is_gpu_available() is False


class TestIntegrationWithCompression:
    """Integration tests with compression module."""

    def test_compression_uses_safe_svd(self):
        """Test that compression module works with safe_svd."""
        from vqa_hgle.compression import compress_feature_matrix

        A = np.random.randn(100, 50)
        energies = np.random.randn(100)
        coefficients = np.random.randn(50)

        result = compress_feature_matrix(A, energies, coefficients, rank=10)

        assert result.rank == 10
        assert 0 <= result.kappa_r <= 1
        assert len(result.leverage_scores) == 100

    def test_diagnostics_uses_safe_svd(self):
        """Test that diagnostics module works with safe_svd."""
        from vqa_hgle.diagnostics import compute_scs, compute_sss

        A = np.random.randn(100, 50)
        energies = np.random.randn(100)

        scs = compute_scs(A)
        assert 0 <= scs <= 1

        sss = compute_sss(A, energies, rank=10, n_bootstrap=5)
        assert 0 <= sss <= 1
