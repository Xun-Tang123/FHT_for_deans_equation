"""
Haar wavelet transform utilities.

Implements normalized discrete wavelet transform (DWT) using Haar wavelets,
with automatic scaling for numerical stability.

The Haar wavelet transform at each level:
    detail:  x = (y[0::2] - y[1::2]) / sqrt(2)
    scaling: y = (y[0::2] + y[1::2]) / sqrt(2)

References
----------
Paper: "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
        with functional hierarchical tensor"
"""

import numpy as np
from copy import deepcopy

# Normalization constants for the DWT transform.
# DWT_BOUND: coefficients are scaled to lie in [-DWT_BOUND, DWT_BOUND].
# DWT_EPSILON: small constant to prevent division by zero when max_abs is tiny.
DWT_BOUND = 0.9
DWT_EPSILON = 0.001


def normalized_DWT_transform_haar(y, L):
    """
    Perform normalized Haar DWT transformation.

    Computes multi-level Haar wavelet transform with automatic normalization
    to ensure values are bounded in [-0.9, 0.9] for numerical stability.

    Parameters
    ----------
    y : ndarray
        Input signal, shape (N, 2^(L+1)) where N is batch size.
    L : int
        Number of wavelet decomposition levels.

    Returns
    -------
    y_DWT : dict
        Dictionary of wavelet coefficients.
        - y_DWT[l] for l = L, L-1, ..., 0: detail coefficients at level l
        - y_DWT[-1]: scaling coefficients (coarsest level)
    weights : dict
        Normalization weights for each level.
        Used to invert the transformation.

    Notes
    -----
    The normalization ensures max|y_DWT[l]| <= 0.9 for numerical stability
    in the sketching algorithms. The original signal can be recovered using
    inverse_normalized_DWT_transform_haar with the weights.

    Examples
    --------
    >>> y = np.random.randn(100, 64)  # 100 samples, d=64=2^6, so L=5
    >>> y_DWT, weights = normalized_DWT_transform_haar(y, L=5)
    >>> y_rec = inverse_normalized_DWT_transform_haar(y_DWT, weights, L=5)
    >>> np.allclose(y, y_rec)
    True
    """
    y = y.copy()
    y_DWT = {}
    weights = {}

    for l in range(L, -1, -1):
        # Detail coefficients
        x = (y[:, 0::2] - y[:, 1::2]) / np.sqrt(2)

        # Normalize to [-0.9, 0.9]
        max_abs = np.max(np.abs(x), axis=0)
        scale = DWT_BOUND / (DWT_EPSILON + max_abs)

        y_DWT[l] = x * scale
        weights[l] = scale.reshape(1, -1)

        # Scaling coefficients for next level
        y = (y[:, 0::2] + y[:, 1::2]) / np.sqrt(2)

        if l == 0:
            # Store coarsest scaling coefficients
            max_abs = np.max(np.abs(y), axis=0)
            scale = DWT_BOUND / (DWT_EPSILON + max_abs)
            y_DWT[-1] = y * scale
            weights[-1] = scale.reshape(1, -1)

    return y_DWT, weights


def inverse_normalized_DWT_transform_haar(y_DWT, weights, L):
    """
    Perform inverse normalized Haar DWT transformation.

    Reconstructs the original signal from wavelet coefficients.

    Parameters
    ----------
    y_DWT : dict
        Wavelet coefficients from normalized_DWT_transform_haar.
    weights : dict
        Normalization weights from normalized_DWT_transform_haar.
    L : int
        Number of decomposition levels.

    Returns
    -------
    y : ndarray
        Reconstructed signal, shape (N, 2^(L+1)).

    Notes
    -----
    This inverts normalized_DWT_transform_haar exactly (up to numerical precision).
    """
    y_IDWT = {}

    for l in reversed(range(L, -1, -1)):
        if l == 0:
            # Reconstruct from coarsest level
            y = y_DWT[-1] / weights[-1]
            x = y_DWT[0] / weights[0]
            y_IDWT[-1] = (y - x) / np.sqrt(2)
            y_IDWT[0] = (y + x) / np.sqrt(2)
            y = np.concatenate([y_IDWT[0], y_IDWT[-1]], axis=1)
        else:
            # Un-normalize detail coefficients
            x = y_DWT[l] / weights[l]

            # Inverse Haar transform step
            y_IDWT[l] = (y + x) / np.sqrt(2)
            y = (y - x) / np.sqrt(2)

            # Interleave to reconstruct signal
            y_new = np.zeros([y.shape[0], 2 * y.shape[1]])
            y_new[:, 0::2] = y_IDWT[l]
            y_new[:, 1::2] = y
            y = deepcopy(y_new)

    return y


def custom_flatten(y_DWT, L):
    """
    Flatten DWT dictionary to a matrix.

    Concatenates wavelet coefficients in a specific order for tensor processing:
    [detail level L, detail level L-1, ..., detail level 0, scaling level -1]

    Parameters
    ----------
    y_DWT : dict
        Dictionary of wavelet coefficients.
    L : int
        Number of decomposition levels.

    Returns
    -------
    y_flat : ndarray
        Flattened coefficients, shape (N, 2^(L+1)).

    Notes
    -----
    The layout is:
        y_flat[:, 0:2^L] = y_DWT[L]          (detail at level L)
        y_flat[:, 2^L:2^L+2^(L-1)] = y_DWT[L-1]  (detail at level L-1)
        ...
        y_flat[:, -1:] = y_DWT[-1]           (scaling coefficients)
    """
    N = y_DWT[-1].shape[0]
    total_size = 2 ** (L + 1)
    y_flat = np.zeros([N, total_size])

    curr_idx = 0
    for l in range(L, -2, -1):
        increment = 2 ** max(l, 0)
        end_idx = curr_idx + increment
        y_flat[:, curr_idx:end_idx] = y_DWT[l]
        curr_idx += increment

    return y_flat


def custom_unflatten(y_flat, L):
    """
    Unflatten matrix back to DWT dictionary.

    Inverse of custom_flatten.

    Parameters
    ----------
    y_flat : ndarray
        Flattened coefficients, shape (N, 2^(L+1)).
    L : int
        Number of decomposition levels.

    Returns
    -------
    y_DWT : dict
        Dictionary of wavelet coefficients.
    """
    y_DWT = {}
    curr_idx = 0

    for l in range(L, -2, -1):
        increment = 2 ** max(l, 0)
        end_idx = curr_idx + increment
        y_DWT[l] = y_flat[:, curr_idx:end_idx]
        curr_idx += increment

    return y_DWT


def haar_wavelet_matrix(n):
    """
    Construct the Haar wavelet transform matrix.

    Parameters
    ----------
    n : int
        Size of the transform (must be power of 2).

    Returns
    -------
    W : ndarray
        Orthogonal Haar wavelet matrix, shape (n, n).

    Notes
    -----
    W @ x computes the single-level Haar transform of x.
    """
    if n & (n - 1) != 0:
        raise ValueError(f"n must be a power of 2, got {n}")

    W = np.zeros((n, n))

    # Scaling (averaging) part
    for i in range(n // 2):
        W[i, 2 * i] = 1 / np.sqrt(2)
        W[i, 2 * i + 1] = 1 / np.sqrt(2)

    # Detail (differencing) part
    for i in range(n // 2):
        W[n // 2 + i, 2 * i] = 1 / np.sqrt(2)
        W[n // 2 + i, 2 * i + 1] = -1 / np.sqrt(2)

    return W


def whitened_DWT_transform_haar(y, L):
    """
    Perform whitened Haar DWT transformation.

    Like normalized_DWT_transform_haar but also subtracts the mean (offset)
    at each level before normalizing. This centers each level's coefficients
    around zero, which can improve numerical conditioning.

    Parameters
    ----------
    y : ndarray
        Input signal, shape (N, 2^(L+1)) where N is batch size.
    L : int
        Number of wavelet decomposition levels.

    Returns
    -------
    y_DWT : dict
        Dictionary of whitened wavelet coefficients.
        - y_DWT[l] for l = L, L-1, ..., 0: detail coefficients at level l
        - y_DWT[-1]: scaling coefficients (coarsest level)
    weights : dict
        Normalization weights for each level.
    offsets : dict
        Mean offsets subtracted at each level, shape (1, n_coeffs).

    Examples
    --------
    >>> y = np.random.randn(100, 64)  # 100 samples, d=64=2^6, so L=5
    >>> y_DWT, weights, offsets = whitened_DWT_transform_haar(y, L=5)
    >>> y_rec = inverse_whitened_DWT_transform_haar(y_DWT, weights, offsets, L=5)
    >>> np.allclose(y, y_rec)
    True
    """
    y = y.copy()
    y_DWT = {}
    weights = {}
    offsets = {}

    for l in range(L, -1, -1):
        # Detail coefficients
        x = (y[:, 0::2] - y[:, 1::2]) / np.sqrt(2)

        # Subtract mean (whitening step)
        offset = np.mean(x, axis=0, keepdims=True)
        x = x - offset
        offsets[l] = offset

        # Normalize to [-0.9, 0.9]
        max_abs = np.max(np.abs(x), axis=0)
        scale = DWT_BOUND / (DWT_EPSILON + max_abs)

        y_DWT[l] = x * scale
        weights[l] = scale.reshape(1, -1)

        # Scaling coefficients for next level
        y = (y[:, 0::2] + y[:, 1::2]) / np.sqrt(2)

        if l == 0:
            # Store coarsest scaling coefficients
            offset = np.mean(y, axis=0, keepdims=True)
            y = y - offset
            offsets[-1] = offset

            max_abs = np.max(np.abs(y), axis=0)
            scale = DWT_BOUND / (DWT_EPSILON + max_abs)
            y_DWT[-1] = y * scale
            weights[-1] = scale.reshape(1, -1)

    return y_DWT, weights, offsets


def inverse_whitened_DWT_transform_haar(y_DWT, weights, offsets, L):
    """
    Perform inverse whitened Haar DWT transformation.

    Reconstructs the original signal from whitened wavelet coefficients
    by un-normalizing, adding back offsets, and applying inverse Haar steps.

    Parameters
    ----------
    y_DWT : dict
        Whitened wavelet coefficients from whitened_DWT_transform_haar.
    weights : dict
        Normalization weights from whitened_DWT_transform_haar.
    offsets : dict
        Mean offsets from whitened_DWT_transform_haar.
    L : int
        Number of decomposition levels.

    Returns
    -------
    y : ndarray
        Reconstructed signal, shape (N, 2^(L+1)).
    """
    y_IDWT = {}

    for l in reversed(range(L, -1, -1)):
        if l == 0:
            # Reconstruct from coarsest level
            y = y_DWT[-1] / weights[-1] + offsets[-1]
            x = y_DWT[0] / weights[0] + offsets[0]
            y_IDWT[-1] = (y - x) / np.sqrt(2)
            y_IDWT[0] = (y + x) / np.sqrt(2)
            y = np.concatenate([y_IDWT[0], y_IDWT[-1]], axis=1)
        else:
            # Un-normalize and add offset
            x = y_DWT[l] / weights[l] + offsets[l]

            # Inverse Haar transform step
            y_IDWT[l] = (y + x) / np.sqrt(2)
            y = (y - x) / np.sqrt(2)

            # Interleave to reconstruct signal
            y_new = np.zeros([y.shape[0], 2 * y.shape[1]])
            y_new[:, 0::2] = y_IDWT[l]
            y_new[:, 1::2] = y
            y = deepcopy(y_new)

    return y
