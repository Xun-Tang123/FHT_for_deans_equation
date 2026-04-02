"""
Linear algebra utilities for FHT-Deans.

This module consolidates SVD-based trimming and tensor contraction operations
that were previously duplicated across multiple files.
"""

import numpy as np

try:
    import opt_einsum as oe
    _HAS_OPT_EINSUM = True
except ImportError:
    _HAS_OPT_EINSUM = False


# Default SVD cutoff - standardized across the package
DEFAULT_SVD_CUTOFF = 1e-8

# Cache for precomputed einsum contraction paths
_expression_cache = {}


def einsum(subscripts, *operands, use_opt_einsum=True):
    """
    Perform tensor contraction using einsum notation.

    Uses opt_einsum for better performance when available, falls back to numpy.
    Caches contraction paths for repeated (subscripts, shapes) combinations.

    Parameters
    ----------
    subscripts : str
        Einsum subscript notation (e.g., 'ij,jk->ik')
    *operands : array_like
        Input arrays for the contraction
    use_opt_einsum : bool, optional
        Whether to use opt_einsum if available. Default True.

    Returns
    -------
    ndarray
        Result of the tensor contraction
    """
    if use_opt_einsum and _HAS_OPT_EINSUM:
        shapes = tuple(op.shape for op in operands)
        key = (subscripts, shapes)
        if key not in _expression_cache:
            _expression_cache[key] = oe.contract_expression(subscripts, *shapes)
        try:
            return _expression_cache[key](*operands)
        except Exception:
            operands_float = [op.astype('float64') for op in operands]
            return _expression_cache[key](*operands_float)
    else:
        return np.einsum(subscripts, *operands, optimize='optimal')


def trim_custom(mat_, rank_, cutoff=5e-3):
    """
    SVD-based rank trimming.

    Decomposes ``mat_`` into ``US @ V.T`` where ``US = U @ diag(S)`` and ``V`` contains the right singular vectors, with adaptive rank reduction.

    Parameters
    ----------
    mat_ : ndarray
        Input matrix of shape (m, n).
    rank_ : int
        Target rank.
    cutoff : float, optional
        Relative singular value cutoff. Singular values below
        cutoff * S[0] are discarded. Default 5e-3 (sketching).
        Use 1e-8 for interpolation.

    Returns
    -------
    US : ndarray
        Left singular vectors scaled by singular values, shape (m, k).
    V : ndarray
        Right singular vectors, shape (n, k).
    """
    rank_ = min(rank_, mat_.shape[1], mat_.shape[0])
    rank_ = int(rank_)
    U, S, Vh = np.linalg.svd(mat_, full_matrices=False)
    V = Vh.T
    if S[rank_ - 1] < cutoff * S[0]:
        new_rank = np.sum(S > cutoff * S[0])
        rank_ = max(new_rank, 1)
    U = U[:, :rank_]
    S = S[:rank_]
    V = V[:, :rank_]
    return U @ np.diag(S), V


def trimming_custom(mat, rank, cutoff=DEFAULT_SVD_CUTOFF):
    """
    Perform SVD trimming with sign alignment for TT-Sketching.

    Similar to trim_custom but includes sign alignment to ensure
    consistent orientation of singular vectors.

    Parameters
    ----------
    mat : ndarray
        Input matrix of shape (m, n)
    rank : int
        Target rank for approximation
    cutoff : float, optional
        Relative cutoff threshold. Default is 1e-8.

    Returns
    -------
    B : ndarray
        Left factor with sign-aligned columns, shape (m, k)
    Q : ndarray
        Right factor scaled by inverse singular values, shape (n, k)
    rank : int
        Actual rank used (may be less than requested)

    Notes
    -----
    The approximation satisfies: mat ≈ B @ diag(S) @ Q.T
    Sign alignment ensures sum of each column of U is non-negative.
    """
    rank = min(rank, mat.shape[1], mat.shape[0])
    rank = int(rank)

    U, S, Vh = np.linalg.svd(mat, full_matrices=False)
    V = Vh.T

    # Adaptive rank reduction based on cutoff
    if S[rank - 1] < cutoff * S[0]:
        new_rank = np.sum(S > cutoff * S[0])
        rank = max(new_rank, 1)

    # Truncate to rank
    U = U[:, :rank]
    V = V[:, :rank]
    S = S[:rank]

    # Sign alignment for reproducibility
    sign = np.sign(np.sum(U, axis=0)).reshape(U.shape[1])
    sign[sign == 0] = 1  # Handle zero case
    U = np.einsum('ij, j -> ij', U, sign)
    V = np.einsum('ij, j -> ij', V, sign)

    B = U
    Q = V / S

    return B, Q, rank


def compress_custom(mat, rank, cutoff=DEFAULT_SVD_CUTOFF):
    """
    Compress a matrix to a low-rank approximation.

    Parameters
    ----------
    mat : ndarray
        Input matrix of shape (m, n)
    rank : int
        Target rank for approximation
    cutoff : float, optional
        Relative cutoff threshold. Default is 1e-8.

    Returns
    -------
    ndarray
        Low-rank approximation of mat with shape (m, n)
    """
    rank = min(rank, mat.shape[1], mat.shape[0])
    rank = int(rank)

    U, S, Vh = np.linalg.svd(mat, full_matrices=False)
    V = Vh.T

    # Adaptive rank reduction
    if S[rank - 1] < cutoff * S[0]:
        new_rank = np.sum(S > cutoff * S[0])
        rank = max(new_rank, 1)

    U = U[:, :rank]
    V = V[:, :rank]
    S = S[:rank]

    return U @ np.diag(S) @ V.T


def custom_lstsq(A, b):
    """
    Solve least squares problem A @ x = b with shape preservation.

    Parameters
    ----------
    A : ndarray
        Coefficient matrix of shape (m, n)
    b : ndarray
        Right-hand side, first dimension must be m

    Returns
    -------
    ndarray
        Solution x with first dimension n, remaining dimensions from b
    """
    x, _, _, _ = np.linalg.lstsq(A, b.reshape([b.shape[0], -1]), rcond=None)
    shape_spec = list(b.shape)
    shape_spec[0] = A.shape[1]
    return x.reshape(shape_spec)
