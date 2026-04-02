"""
Tests for core module utilities.

Tests the consolidated linear algebra, basis, and tree functions.
"""

import numpy as np
import pytest

from fht_deans.core.linalg import (
    trimming_custom,
    compress_custom,
    einsum,
    DEFAULT_SVD_CUTOFF,
)
from fht_deans.core.basis import (
    fourier_function,
    fourier_custom,
    legendre_eval,
)
from fht_deans.core.tree import parent, child, is_root


class TestLinalgTrimCustomWithSign:
    """Tests for trimming_custom with sign alignment."""

    def test_sign_alignment(self):
        """Test that sign alignment is applied."""
        m, n = 30, 20
        mat = np.random.randn(m, n)

        B, Q, rank = trimming_custom(mat, rank=5)

        # Check that B has expected shape
        assert B.shape[0] == m
        assert B.shape[1] == rank

        # Check column sums are non-negative (sign alignment)
        col_sums = np.sum(B, axis=0)
        assert np.all(col_sums >= 0) or np.all(col_sums <= 0)


class TestEinsum:
    """Tests for optimized einsum."""

    def test_matrix_multiply(self):
        """Test matrix multiplication."""
        A = np.random.randn(5, 4)
        B = np.random.randn(4, 3)

        result = einsum('ij,jk->ik', A, B)
        expected = A @ B

        np.testing.assert_array_almost_equal(result, expected)

    def test_tensor_contraction(self):
        """Test 3-way tensor contraction."""
        A = np.random.randn(3, 4)
        B = np.random.randn(4, 5)
        C = np.random.randn(5, 6)

        result = einsum('ij,jk,kl->il', A, B, C)
        expected = A @ B @ C

        np.testing.assert_array_almost_equal(result, expected)


class TestBasisFourier:
    """Tests for Fourier basis functions."""

    def test_fourier_function_shape(self):
        """Test output shape of fourier_function."""
        x = np.linspace(-1, 1, 50)
        deg = 5

        result = fourier_function(x, deg)

        assert result.shape == (50, 2 * deg + 1)

    def test_fourier_function_constant_term(self):
        """Test that first column is normalized constant."""
        x = np.linspace(-1, 1, 50)
        deg = 5

        result = fourier_function(x, deg)

        expected_const = 1 / np.sqrt(2)
        np.testing.assert_array_almost_equal(
            result[:, 0], np.full(50, expected_const)
        )

    def test_fourier_function_trig_values(self):
        """Test trigonometric values."""
        x = np.array([0.0, 0.5, 1.0])
        deg = 2

        result = fourier_function(x, deg)

        # sin(pi*0) = 0, cos(pi*0) = 1
        np.testing.assert_almost_equal(result[0, 1], 0.0)  # sin(pi*0)
        np.testing.assert_almost_equal(result[0, 2], 1.0)  # cos(pi*0)

        # sin(pi*0.5) = 1, cos(pi*0.5) = 0
        np.testing.assert_almost_equal(result[1, 1], 1.0, decimal=10)
        np.testing.assert_almost_equal(result[1, 2], 0.0, decimal=10)


class TestBasisLegendre:
    """Tests for Legendre basis functions."""

    def test_legendre_eval_shape(self):
        """Test output shape."""
        x = np.linspace(-1, 1, 50)
        deg = 5

        result = legendre_eval(x, deg)

        assert result.shape == (50, deg + 1)

    def test_legendre_orthonormality(self):
        """Test approximate orthonormality."""
        # Use many points for good integration
        x = np.linspace(-1, 1, 1000)
        dx = 2.0 / 1000
        deg = 5

        P = legendre_eval(x, deg)

        # Numerical integration for Gram matrix
        gram = P.T @ P * dx

        # Should be approximately identity
        np.testing.assert_array_almost_equal(gram, np.eye(deg + 1), decimal=1)


class TestTree2Tuple:
    """Tests for tree navigation with 2-tuple nodes."""

    def test_parent_basic(self):
        """Test parent of non-root node."""
        node = (3, 2)  # Node 3 at level 2
        p = parent(node)

        assert p == (2, 1)

    def test_parent_root(self):
        """Test parent of root returns None."""
        node = (1, 0)
        p = parent(node)

        assert p is None

    def test_child_left(self):
        """Test left child."""
        node = (2, 1)
        c = child(node, 1)

        assert c == (3, 2)

    def test_child_right(self):
        """Test right child."""
        node = (2, 1)
        c = child(node, 2)

        assert c == (4, 2)

    def test_is_root(self):
        """Test is_root function."""
        assert is_root((1, 0)) is True
        assert is_root((2, 1)) is False


class TestTree3Tuple:
    """Tests for tree navigation with 3-tuple nodes (wavelet FHT)."""

    def test_parent_physical_to_internal(self):
        """Test parent of physical node goes to internal."""
        node = (2, 1, 'physical')
        p = parent(node)

        assert p == (1, 0, 'internal')

    def test_parent_internal_to_physical(self):
        """Test parent of internal node goes to physical at same position."""
        node = (2, 1, 'internal')
        p = parent(node)

        assert p == (2, 1, 'physical')

    def test_child_internal(self):
        """Test children of internal node."""
        node = (1, 0, 'internal')

        c1 = child(node, 1)
        c2 = child(node, 2)

        assert c1 == (1, 1, 'physical')
        assert c2 == (2, 1, 'physical')

    def test_child_physical(self):
        """Test child of physical node goes to internal at same position."""
        node = (2, 1, 'physical')
        c = child(node)

        assert c == (2, 1, 'internal')

    def test_is_root_3tuple(self):
        """Test is_root for 3-tuple nodes."""
        assert is_root((1, -1, 'physical')) is True
        assert is_root((1, 0, 'physical')) is False
        assert is_root((1, 0, 'internal')) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
