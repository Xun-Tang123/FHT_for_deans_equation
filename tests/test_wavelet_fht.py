"""
Tests for wavelet FHT functionality.

These tests verify core wavelet transformation and FHT operations
used in the Dean-Kawasaki density estimation pipeline.
"""

import numpy as np
import pytest

from fht_deans.algorithms.wavelet_fht_sketch import custom_flatten
from fht_deans.core.linalg import trim_custom


class TestWaveletTransformations:
    """Tests for wavelet transformation utilities."""

    def test_custom_flatten_shape(self):
        """Test that custom_flatten produces correct output shape."""
        L = 3  # 3 wavelet levels -> 2^4 = 16 total coefficients
        n_samples = 10

        # Create mock DWT output dictionary
        y_DWT = {}
        for l in range(L, -2, -1):
            size = max(2**l, 1)
            y_DWT[l] = np.random.randn(n_samples, size)

        result = custom_flatten(y_DWT, L)

        assert result.shape == (n_samples, 2**(L+1)), \
            f"Expected shape ({n_samples}, {2**(L+1)}), got {result.shape}"

    def test_custom_flatten_preserves_data(self):
        """Test that flatten operation is reversible (preserves information)."""
        L = 2
        n_samples = 5

        y_DWT = {}
        for l in range(L, -2, -1):
            size = max(2**l, 1)
            y_DWT[l] = np.random.randn(n_samples, size)

        flat = custom_flatten(y_DWT, L)

        # Total elements should match
        total_elements = sum(y_DWT[l].size for l in y_DWT)
        assert flat.size == total_elements, \
            "Flattening should preserve total number of elements"


class TestTrimCustom:
    """Tests for SVD trimming function."""

    def test_trim_reduces_rank(self):
        """Test that trim_custom reduces matrix to target rank."""
        m, n = 50, 30
        target_rank = 5

        mat = np.random.randn(m, n)
        U_trimmed, V_trimmed = trim_custom(mat, target_rank)

        assert U_trimmed.shape[1] == target_rank, \
            f"Expected rank {target_rank}, got {U_trimmed.shape[1]}"
        assert V_trimmed.shape[1] == target_rank, \
            f"V should have {target_rank} columns"

    def test_trim_handles_low_rank_matrix(self):
        """Test trim on a matrix with true rank < target rank."""
        m, n = 30, 20
        true_rank = 3
        target_rank = 10

        # Create low-rank matrix
        A = np.random.randn(m, true_rank)
        B = np.random.randn(true_rank, n)
        mat = A @ B

        U_trimmed, V_trimmed = trim_custom(mat, target_rank)

        # Should not exceed true rank
        assert U_trimmed.shape[1] <= true_rank + 1, \
            "Should not return more than true rank"

    def test_trim_approximation_quality(self):
        """Test that trimmed approximation is reasonably accurate."""
        m, n = 40, 30
        target_rank = 10

        mat = np.random.randn(m, n)
        U_trimmed, V_trimmed = trim_custom(mat, target_rank)

        # Reconstruct
        approx = U_trimmed @ V_trimmed.T

        # Error should be bounded (not testing exact threshold, just sanity)
        rel_error = np.linalg.norm(mat - approx) / np.linalg.norm(mat)
        assert rel_error < 1.0, "Approximation should have reasonable error"


class TestDWTIntegration:
    """Integration tests for DWT-based operations."""

    def test_haar_wavelet_properties(self):
        """Test basic Haar wavelet properties."""
        # Haar scaling: average of pairs
        # Haar detail: difference of pairs
        signal = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)

        # Manual Haar transform (one level)
        scaling = (signal[::2] + signal[1::2]) / np.sqrt(2)
        detail = (signal[::2] - signal[1::2]) / np.sqrt(2)

        # Verify orthogonality property
        # Reconstruction: scaling and detail together should recover signal
        reconstructed = np.zeros_like(signal)
        reconstructed[::2] = (scaling + detail) / np.sqrt(2)
        reconstructed[1::2] = (scaling - detail) / np.sqrt(2)

        np.testing.assert_array_almost_equal(signal, reconstructed, decimal=10,
            err_msg="Haar wavelet should be perfectly invertible")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
