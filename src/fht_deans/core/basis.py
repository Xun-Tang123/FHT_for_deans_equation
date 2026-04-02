"""
Basis function utilities for FHT-Deans.

This module consolidates basis function evaluations (Fourier, Legendre, Hermite)
that were previously duplicated across multiple files.
"""

import random

import numpy as np
from scipy.special import eval_legendre, eval_hermitenorm, factorial

try:
    from scipy.special import legendre, hermite
    _HAS_SCIPY_POLY = True
except ImportError:
    _HAS_SCIPY_POLY = False

# Note: legendre_custom and hermite_custom use eval_legendre/eval_hermitenorm
# (vectorized), not the polynomial object constructors above. The above imports
# are kept for backward compatibility with any external code that may import them.


def fourier_function(x, deg):
    """
    Evaluate normalized Fourier basis functions.

    Computes [1/sqrt(2), sin(pi*x), cos(pi*x), ..., sin(deg*pi*x), cos(deg*pi*x)]
    for each input point.

    Parameters
    ----------
    x : ndarray
        Input values, shape (batch_size,) or scalar
    deg : int
        Maximum Fourier degree

    Returns
    -------
    ndarray
        Fourier basis evaluations, shape (batch_size, 2*deg + 1)
        Columns are: [const, sin(pi*x), cos(pi*x), sin(2*pi*x), cos(2*pi*x), ...]
    """
    x = np.atleast_1d(x).ravel()
    batch_size = x.shape[0]

    # Pre-allocate result array
    result = np.empty((batch_size, 2 * deg + 1))
    result[:, 0] = 1 / np.sqrt(2)  # Normalized constant term

    if deg > 0:
        values = np.arange(1, deg + 1)

        # Compute sines and cosines
        sines = np.sin(np.pi * x[:, np.newaxis] * values[np.newaxis, :])
        cosines = np.cos(np.pi * x[:, np.newaxis] * values[np.newaxis, :])

        # Interleave: sin, cos, sin, cos, ...
        result[:, 1::2] = sines
        result[:, 2::2] = cosines

    return result


def fourier_custom(y_column, fourier_modes):
    """
    Evaluate custom Fourier sketching on data.

    Computes products of trigonometric functions across dimensions based on
    specified mode indices.

    Parameters
    ----------
    y_column : ndarray
        Input data, shape (N, P) where N is samples, P is dimensions
    fourier_modes : ndarray
        Mode specification, shape (M, P) where M is number of basis functions.
        For each entry:
        - 0: contributes factor 1/sqrt(2)
        - odd k: contributes sin((k+1)/2 * pi * x)
        - even k: contributes cos(k/2 * pi * x)

    Returns
    -------
    ndarray
        Evaluated basis functions, shape (N, M)
    """
    y_column = np.atleast_2d(y_column)
    fourier_modes = np.atleast_2d(fourier_modes)

    # Determine frequency and transformation type
    deg = np.where(fourier_modes == 0, 0, (fourier_modes + 1) // 2)
    if_sin = np.where(fourier_modes == 0, -1, (fourier_modes % 2) == 1)

    # Initialize result
    result = np.ones([y_column.shape[0], fourier_modes.shape[0]])
    c_mode = np.ones(fourier_modes.shape[0])

    # Apply transformation for each dimension and mode
    for dim in range(y_column.shape[1]):
        for mode in range(fourier_modes.shape[0]):
            if if_sin[mode, dim] == -1:
                c_mode[mode] *= 1 / np.sqrt(2)
            else:
                transformation = np.sin if if_sin[mode, dim] else np.cos
                result[:, mode] *= transformation(
                    np.pi * deg[mode, dim] * y_column[:, dim]
                )

    # Apply normalization coefficients
    for mode in range(fourier_modes.shape[0]):
        result[:, mode] *= c_mode[mode]

    return result


def legendre_eval(vec, deg):
    """
    Evaluate normalized Legendre polynomials.

    Parameters
    ----------
    vec : ndarray
        Input values, shape (batch_size,)
    deg : int
        Maximum polynomial degree

    Returns
    -------
    ndarray
        Normalized Legendre evaluations, shape (batch_size, deg + 1)
    """
    vec = np.atleast_1d(vec).ravel()
    result = eval_legendre(
        np.arange(deg + 1), vec.reshape(-1, 1)
    ).reshape(vec.shape[0], -1)

    # Normalization coefficients for orthonormality on [-1, 1]
    coeff = np.sqrt((2 * np.arange(deg + 1) + 1) / 2)
    result = result * coeff[np.newaxis, :]

    return result


def legendre_custom(y_column, normalize, legendre_modes):
    """
    Evaluate custom Legendre sketching on data.

    Parameters
    ----------
    y_column : ndarray
        Input data, shape (N, P)
    normalize : bool
        If True, apply orthonormal normalization.
        If False, normalize each mode to have max absolute value 1.
    legendre_modes : ndarray
        Mode specification, shape (M, P). Entry (m, p) gives the degree
        of Legendre polynomial to apply to dimension p for basis function m.

    Returns
    -------
    ndarray
        Evaluated basis functions, shape (N, M)
    """
    y_column = np.atleast_2d(y_column)
    legendre_modes = np.atleast_2d(legendre_modes)
    N, P = y_column.shape
    M = legendre_modes.shape[0]

    result = np.ones((N, M))
    c_mode = np.ones(M)

    for dim in range(P):
        degs = legendre_modes[:, dim].astype(int)  # (M,)
        # Vectorized evaluation: eval_legendre broadcasts over (M,) degrees and (N,1) points
        vals = eval_legendre(degs[np.newaxis, :], y_column[:, dim:dim + 1])  # (N, M)

        # For degree-0 terms, eval_legendre returns 1.0 — multiply into result as identity
        # For non-zero degrees, multiply the polynomial value
        result *= vals

        # Normalization coefficients
        nonzero = degs > 0
        c_mode[nonzero] *= 1 / np.sqrt(2 / (2 * degs[nonzero] + 1))
        c_mode[~nonzero] *= 1 / np.sqrt(2)

    if normalize:
        result *= c_mode[np.newaxis, :]
    else:
        max_vals = np.max(np.abs(result), axis=0, keepdims=True)
        max_vals[max_vals == 0] = 1
        result /= max_vals

    return result


def hermite_eval(vec, deg):
    """
    Evaluate normalized probabilist's Hermite polynomials.

    Parameters
    ----------
    vec : ndarray
        Input values, shape (batch_size,)
    deg : int
        Maximum polynomial degree

    Returns
    -------
    ndarray
        Normalized Hermite evaluations, shape (batch_size, deg + 1)
    """
    vec = np.atleast_1d(vec).ravel()
    result = eval_hermitenorm(
        np.arange(deg + 1), vec.reshape(-1, 1)
    ).reshape(vec.shape[0], -1)

    # Normalization for orthonormality with Gaussian weight
    coeff = 1 / np.sqrt(np.sqrt(2 * np.pi) * factorial(np.arange(deg + 1)))
    result = result * coeff[np.newaxis, :]

    return result


def hermite_custom(y_column, normalize, hermite_modes):
    """
    Evaluate custom Hermite sketching on data.

    Parameters
    ----------
    y_column : ndarray
        Input data, shape (N, P)
    normalize : bool
        If True, apply orthonormal normalization (always applied for Hermite)
    hermite_modes : ndarray
        Mode specification, shape (M, P)

    Returns
    -------
    ndarray
        Evaluated basis functions, shape (N, M)
    """
    y_column = np.atleast_2d(y_column)
    hermite_modes = np.atleast_2d(hermite_modes)
    N, P = y_column.shape
    M = hermite_modes.shape[0]

    result = np.ones((N, M))
    c_mode = np.ones(M)

    for dim in range(P):
        degs = hermite_modes[:, dim].astype(int)  # (M,)
        # Vectorized evaluation: eval_hermitenorm broadcasts over degrees and points
        # hermite(deg, monic=True) is the probabilist's Hermite = He_n, same as eval_hermitenorm
        vals = eval_hermitenorm(degs[np.newaxis, :], y_column[:, dim:dim + 1])  # (N, M)
        result *= vals

        # Normalization coefficients
        c_mode *= 1 / np.sqrt(np.sqrt(2 * np.pi) * factorial(degs))

    # Always normalize for Hermite
    result *= c_mode[np.newaxis, :]

    return result


def generate_vectors_fourier(d, r, N=float('inf')):
    """
    Generate Fourier mode vectors for sketching, ordered by total degree.

    Produces a set of multi-dimensional Fourier mode indices for use
    in sketching algorithms. Modes are ordered by total degree with
    random shuffling within each degree level.

    Parameters
    ----------
    d : int
        Number of dimensions.
    r : int
        Maximum total degree and target number of modes.
    N : float, optional
        Maximum number of modes to generate. Default inf.

    Returns
    -------
    modes_chosen : ndarray
        Mode indices, shape (M, d) where M <= r.
        Entry encoding: 0 = constant, odd = sin, even = cos.
    """
    queue = [[(0, None)] * d]
    visited = set()
    results = []

    current_sum = 0
    deg_mode = lambda x: sum([x[i][0] for i in range(len(x))])

    while queue and len(results) < r and len(results) <= N:
        vec = queue.pop(0)
        vec_sum = deg_mode(vec)

        if tuple(vec) in visited or vec_sum > r:
            continue

        visited.add(tuple(vec))

        if vec_sum > current_sum:
            current_sum = vec_sum
            random.shuffle(queue)

        results.append(vec)

        if vec_sum + 1 <= r:
            for i in range(d):
                offspring_c, offspring_s = vec.copy(), vec.copy()
                offspring_c[i] = (offspring_c[i][0] + 1, 'cos')
                offspring_s[i] = (offspring_s[i][0] + 1, 'sin')
                for offspring in [offspring_c, offspring_s]:
                    if tuple(offspring) not in visited:
                        queue.append(offspring)

    modes_chosen = np.zeros((len(results), d))
    for i, vec in enumerate(results):
        for k in range(d):
            modes_chosen[i, k] = 2 * vec[k][0]
            if vec[k][1] == 'sin':
                modes_chosen[i, k] -= 1

    return modes_chosen


def generate_vectors_legendre(d, r, N=float('inf')):
    """
    Generate Legendre mode vectors for sketching, ordered by total degree.

    Produces a set of multi-dimensional Legendre polynomial degree indices
    for use in sketching algorithms.

    Parameters
    ----------
    d : int
        Number of dimensions.
    r : int
        Maximum total degree and target number of modes.
    N : float, optional
        Maximum number of modes to generate. Default inf.

    Returns
    -------
    modes_chosen : ndarray
        Mode indices, shape (M, d) where M <= r.
        Each entry is the Legendre polynomial degree for that dimension.
    """
    queue = [[0] * d]
    visited = set()
    results = []
    current_sum = 0

    while queue and len(results) < r and len(results) <= N:
        vec = queue.pop(0)
        vec_sum = sum(vec)
        if tuple(vec) in visited or vec_sum > N:
            continue
        visited.add(tuple(vec))

        if vec_sum > current_sum:
            current_sum = vec_sum
            random.shuffle(queue)

        results.append(vec)

        for i in range(d):
            offspring = vec.copy()
            offspring[i] += 1
            if sum(offspring) <= r and tuple(offspring) not in visited:
                queue.append(offspring)

    modes_chosen = np.array(results)
    return modes_chosen


def average_fourier(y, node, L, arg, deg=1, level=1):
    """
    Compute average of sin(y) over specified region for multi-scale sketching.

    Parameters
    ----------
    y : ndarray
        Input data, shape (N, d).
    node : tuple
        Current node (k, l) in the hierarchical tree.
    L : int
        Total level of hierarchy.
    arg : str
        Argument type (unused, kept for API compatibility).
    deg : int, optional
        Polynomial degree of the output. Default 1.
    level : int, optional
        Number of hierarchical levels for sub-blocking. Default 1.

    Returns
    -------
    output : ndarray
        Evaluation result, shape (N, n_blocks * (2 + 2*deg)).
    """
    k, l = node
    N = y.shape[0]
    indices_half = np.arange(2 ** (L - l) * (k - 1) + 1, 2 ** (L - l) * k, 2)
    indices_other = np.arange(2 ** (L - l) * (k - 1), 2 ** (L - l) * k, 2)

    level = int(min(L - l - 1, level))
    n_blocks = 2 ** level
    mean_y_indices_half = np.mean(
        np.sin(np.pi * y[:, indices_half]).reshape((N, n_blocks, -1)), axis=2
    )
    mean_y_indices_other = np.mean(
        np.sin(np.pi * y[:, indices_other]).reshape((N, n_blocks, -1)), axis=2
    )

    output = np.zeros([N, n_blocks * (2 + 2 * deg)])
    for i in range(deg + 1):
        output[:, (2 * i) * n_blocks:(2 * i + 1) * n_blocks] = np.power(
            (mean_y_indices_half + mean_y_indices_other) / 2, i + 1
        )
        output[:, (2 * i + 1) * n_blocks:(2 * i + 2) * n_blocks] = np.power(
            (mean_y_indices_half - mean_y_indices_other) / 2, i + 1
        )

    return output
