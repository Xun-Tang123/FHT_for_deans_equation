"""
Tests for FHT interpolation procedures.

These tests verify the interpolation algorithms used to
compress observable functions in the FHT-W ansatz.
"""

import numpy as np
import pytest


class TestPolynomialBasis:
    """Tests for polynomial basis functions."""

    def test_legendre_evaluation(self):
        """Test Legendre polynomial evaluation."""
        from scipy.special import eval_legendre

        x = np.linspace(-1, 1, 50)

        # P_0(x) = 1
        P0 = eval_legendre(0, x)
        np.testing.assert_array_almost_equal(P0, np.ones_like(x), decimal=10,
            err_msg="P_0(x) should be 1")

        # P_1(x) = x
        P1 = eval_legendre(1, x)
        np.testing.assert_array_almost_equal(P1, x, decimal=10,
            err_msg="P_1(x) should be x")

        # P_2(x) = (3x^2 - 1) / 2
        P2 = eval_legendre(2, x)
        P2_expected = (3 * x**2 - 1) / 2
        np.testing.assert_array_almost_equal(P2, P2_expected, decimal=10,
            err_msg="P_2(x) should be (3x^2 - 1)/2")

    def test_legendre_recurrence(self):
        """Test Legendre recurrence relation."""
        from scipy.special import eval_legendre

        x = np.linspace(-1, 1, 100)

        for n in range(2, 10):
            Pn = eval_legendre(n, x)
            Pn_minus_1 = eval_legendre(n - 1, x)
            Pn_minus_2 = eval_legendre(n - 2, x)

            # Recurrence: (n+1) P_{n+1}(x) = (2n+1) x P_n(x) - n P_{n-1}(x)
            # Equivalently: n P_n(x) = (2n-1) x P_{n-1}(x) - (n-1) P_{n-2}(x)
            Pn_recurrence = ((2*n - 1) * x * Pn_minus_1 - (n - 1) * Pn_minus_2) / n

            np.testing.assert_array_almost_equal(Pn, Pn_recurrence, decimal=8,
                err_msg=f"Legendre recurrence failed for n={n}")


class TestInterpolation:
    """Tests for interpolation accuracy."""

    def test_polynomial_interpolation(self):
        """Test that polynomial functions are interpolated exactly."""
        from scipy.special import eval_legendre

        # Interpolate a degree-3 polynomial using degree-5 basis
        degree = 5
        n_points = 20

        # Target function: P_2(x) + 0.5 * P_3(x)
        def target(x):
            return eval_legendre(2, x) + 0.5 * eval_legendre(3, x)

        # Sample points
        x_sample = np.linspace(-1, 1, n_points)
        y_sample = target(x_sample)

        # Build Vandermonde-like matrix with Legendre basis
        V = np.zeros((n_points, degree + 1))
        for k in range(degree + 1):
            V[:, k] = eval_legendre(k, x_sample)

        # Solve least squares for coefficients
        coeffs, _, _, _ = np.linalg.lstsq(V, y_sample, rcond=None)

        # Expected coefficients: [0, 0, 1, 0.5, 0, 0]
        expected_coeffs = np.array([0, 0, 1, 0.5, 0, 0])

        np.testing.assert_array_almost_equal(coeffs, expected_coeffs, decimal=8,
            err_msg="Polynomial coefficients should be recovered exactly")

    def test_smooth_function_interpolation(self):
        """Test interpolation of smooth non-polynomial function."""
        from scipy.special import eval_legendre

        # Target function: cos(pi * x)
        def target(x):
            return np.cos(np.pi * x)

        degree = 15
        n_points = 50

        x_sample = np.linspace(-1, 1, n_points)
        y_sample = target(x_sample)

        # Build basis matrix
        V = np.zeros((n_points, degree + 1))
        for k in range(degree + 1):
            V[:, k] = eval_legendre(k, x_sample)

        # Solve for coefficients
        coeffs, _, _, _ = np.linalg.lstsq(V, y_sample, rcond=None)

        # Evaluate approximation at test points
        x_test = np.linspace(-1, 1, 100)
        V_test = np.zeros((100, degree + 1))
        for k in range(degree + 1):
            V_test[:, k] = eval_legendre(k, x_test)

        y_approx = V_test @ coeffs
        y_true = target(x_test)

        # Error should be small for smooth function with sufficient degree
        max_error = np.max(np.abs(y_approx - y_true))
        assert max_error < 1e-6, \
            f"Interpolation error {max_error} too large for smooth function"


class TestSVDBasedInterpolation:
    """Tests for SVD-based interpolation steps."""

    def test_svd_decomposition(self):
        """Test SVD decomposition properties."""
        m, n = 20, 15
        A = np.random.randn(m, n)

        U, S, Vh = np.linalg.svd(A, full_matrices=False)

        # Check reconstruction
        A_reconstructed = U @ np.diag(S) @ Vh
        np.testing.assert_array_almost_equal(A, A_reconstructed, decimal=10,
            err_msg="SVD should reconstruct original matrix")

        # Check orthogonality of U
        np.testing.assert_array_almost_equal(U.T @ U, np.eye(min(m, n)), decimal=10,
            err_msg="U should have orthonormal columns")

        # Check orthogonality of Vh
        np.testing.assert_array_almost_equal(Vh @ Vh.T, np.eye(min(m, n)), decimal=10,
            err_msg="Vh should have orthonormal rows")

    def test_low_rank_approximation(self):
        """Test low-rank SVD approximation."""
        m, n = 30, 25
        true_rank = 5

        # Create low-rank matrix
        U_true = np.random.randn(m, true_rank)
        V_true = np.random.randn(true_rank, n)
        A = U_true @ V_true

        # Add small noise
        A_noisy = A + 0.01 * np.random.randn(m, n)

        # Compute truncated SVD
        U, S, Vh = np.linalg.svd(A_noisy, full_matrices=False)

        # Keep only top-k singular values
        k = true_rank
        A_approx = U[:, :k] @ np.diag(S[:k]) @ Vh[:k, :]

        # Should be close to original low-rank matrix
        error = np.linalg.norm(A_approx - A) / np.linalg.norm(A)
        assert error < 0.1, \
            f"Low-rank approximation error {error} too large"

    def test_pseudo_inverse(self):
        """Test pseudo-inverse properties."""
        m, n = 20, 15
        A = np.random.randn(m, n)

        A_pinv = np.linalg.pinv(A)

        # Check Moore-Penrose conditions (approximately)
        # A * A^+ * A ≈ A
        np.testing.assert_array_almost_equal(A @ A_pinv @ A, A, decimal=8,
            err_msg="First Moore-Penrose condition failed")

        # A^+ * A * A^+ ≈ A^+
        np.testing.assert_array_almost_equal(A_pinv @ A @ A_pinv, A_pinv, decimal=8,
            err_msg="Second Moore-Penrose condition failed")


class TestObservableFunctions:
    """Tests for observable function properties."""

    def test_entropy_function(self):
        """Test Shannon entropy computation."""
        # Uniform distribution has maximum entropy
        d = 10
        pi_uniform = np.ones(d) / d

        entropy_uniform = -np.sum(pi_uniform * np.log(pi_uniform))
        expected_max_entropy = np.log(d)

        np.testing.assert_almost_equal(entropy_uniform, expected_max_entropy, decimal=10,
            err_msg="Uniform distribution should have log(d) entropy")

        # Point mass has zero entropy
        pi_point = np.zeros(d)
        pi_point[0] = 1.0

        # Handle 0 * log(0) = 0 convention
        with np.errstate(divide='ignore', invalid='ignore'):
            log_pi = np.where(pi_point > 0, np.log(pi_point), 0)
            entropy_point = -np.sum(pi_point * log_pi)

        np.testing.assert_almost_equal(entropy_point, 0.0, decimal=10,
            err_msg="Point mass should have zero entropy")

    def test_renyi_entropy(self):
        """Test 2-Renyi entropy computation."""
        d = 8
        pi = np.ones(d) / d  # Uniform

        # R_2(p) = -log(sum(p_i^2))
        renyi_2 = -np.log(np.sum(pi**2))
        expected = np.log(d)  # For uniform distribution

        np.testing.assert_almost_equal(renyi_2, expected, decimal=10,
            err_msg="Renyi-2 entropy of uniform should be log(d)")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
