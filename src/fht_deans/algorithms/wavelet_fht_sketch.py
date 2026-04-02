"""
Wavelet FHT sketching algorithm.

Implements the sketching-based construction of wavelet-domain functional
hierarchical tensors. Given DWT-transformed sample data, this module builds
tensor cores via randomized sketching with Fourier, Legendre, or Hermite bases.

References
----------
Paper: "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
        with functional hierarchical tensor"
"""

import random
from functools import partial
import numpy as np
from copy import deepcopy
from fht_deans.core.linalg import einsum, trim_custom
from fht_deans.core.basis import (
    fourier_custom, hermite_custom, legendre_custom,
    generate_vectors_fourier, generate_vectors_legendre,
    average_fourier,
)
from fht_deans.core.tree import parent, child
from fht_deans.wavelets.haar import custom_flatten
from scipy.linalg import qr
from scipy.special import eval_legendre
from sklearn.utils.extmath import randomized_svd


def average_legendre(y, node, L, arg, deg=1, level=1):
    """
    Compute Legendre polynomial averages over a node's region for extra sketching.

    Parameters
    ----------
    y : dict
        DWT-transformed data (must include 'flat' key).
    node : tuple
        Node (k, l, node_type).
    L : int
        Total number of levels.
    arg : {'self', 'parent'}
        Whether to use the node's own indices or the complementary indices.
    deg : int, optional
        Maximum Legendre degree. Default 1.
    level : int, optional
        Number of SVD components to retain. Default 1.

    Returns
    -------
    ndarray
        Sketching features, shape (N, level).
    """
    k, l, node_type = node
    N = y[0].shape[0]
    if l == L:
        indices_self = np.arange(k - 1, k)
        indices_self_chosen = indices_self
    elif l == -1:
        indices_self = np.arange(2**(L+1))
        indices_self_chosen = indices_self
    else:
        indices_self = np.concatenate([
            np.sum(2**np.arange(L, l_idx, -1)) + \
            np.arange(2 ** (l_idx - l) * (k - 1), 2 ** (l_idx - l) * k)  for l_idx in range(L, l, -1)
        ] + [np.sum(2**np.arange(L, l, -1)) + np.arange(k - 1, k)]
        )
        indices_self_chosen = np.concatenate([
            np.sum(2**np.arange(L, l_idx, -1)) + \
            np.arange(2 ** (l_idx - l) * (k - 1), 2 ** (l_idx - l) * k)  for l_idx in range(int(np.minimum(L, l + 3)), l, -1)
        ] + [np.sum(2**np.arange(L, l, -1)) + np.arange(k - 1, k)]
        )


    indices_other = np.setdiff1d(np.arange(2**(L+1)), indices_self)

    if arg == 'self':
        indices = indices_self
    elif arg == 'parent':
        indices = indices_other
    else:
        raise ValueError('Arg can be either parent or self.')

    y_used = y['flat'][:, indices]
    y_eval = np.concatenate([1 / np.sqrt(2 / (2 * i + 1))*eval_legendre(i, y_used) for i in range(1, 1 + deg)], axis = 1)

    # Use subsampled randomized SVD to determine a coefficient
    S, coeff = randomized_svd(y_eval[:int(2*y_eval.shape[1])], n_components=level, random_state=0)[-2:]

    output = y_eval@coeff.T/S
    output /= np.max(np.abs(output), axis = 0, keepdims=True)

    return output



def sketching_fourier(y, arg, normalize=None, extra_function=None, batch_size=50000):
    """Sketching with Fourier basis. normalize is unused (Fourier basis is always normalized)."""
    return sketching(y, arg, normalize=None, extra_function=extra_function, basis_type='Fourier', batch_size=batch_size)


def sketching_legendre(y, arg, normalize=None, extra_function=None, batch_size=50000):
    """Sketching with Legendre basis. See ``sketching`` for parameters."""
    return sketching(y, arg, normalize, extra_function, basis_type='Legendre', batch_size=batch_size)

def sketching_hermite(y, arg, normalize=None, extra_function=None, batch_size=50000):
    """Sketching with Hermite basis. See ``sketching`` for parameters."""
    return sketching(y, arg, normalize, extra_function, basis_type='Hermite', batch_size=batch_size)


def sketching(y, arg, normalize, extra_function=None, basis_type='Fourier', batch_size=50000):
    """
    Generate a sketch for a given input tensor, `y`, using the specified basis
    modes and indices in `arg`.

    Computes mean and squared-mean by contracting over the sample axis directly,
    avoiding the full (N, a, b) or (N, a, b, c) outer-product tensor.
    For 2-way this reduces to a BLAS matrix multiply; for 3-way the contraction
    is batched to bound the O(batch * mode^2) intermediate.

    Parameters
    ----------
    y : dict
        Custom DWT transformation result, keyed by level.
    arg : list of tuples
        Specifies which basis modes and which columns of y to use. Each tuple
        is (functional_modes, index_list).
    normalize : list of bool or None
        Per-argument normalization flags.
    extra_function : list of callables or None, optional
        Extra sketching functions. Default None.
    basis_type : {'Fourier', 'Legendre', 'Hermite'}, optional
        Basis type. Default 'Fourier'.
    batch_size : int, optional
        Samples per batch for 3-way contraction. Default 50000.

    Returns
    -------
    ndarray
        Sketched result after thresholding.

    Raises
    ------
    ValueError
        If arg contains more than three tuples.
    """
    if len(arg) > 3:
        raise ValueError('Calling sketching for more than a three-way tensor.')

    N = y[0].shape[0]

    # Evaluate basis functions upfront for all N samples
    functional_sketch = []
    for i, (functional_modes, idx) in enumerate(arg):
        y_column = np.concatenate([y[l][:, k - 1].reshape(N, -1) for (k, l) in idx], axis=1)

        if basis_type == 'Fourier':
            functional_sketch.append(fourier_custom(y_column, functional_modes))
        elif basis_type == 'Legendre':
            norm_flag = normalize[i] if normalize is not None else True
            functional_sketch.append(
                legendre_custom(y_column, norm_flag, functional_modes))
        elif basis_type == 'Hermite':
            norm_flag = normalize[i] if normalize is not None else True
            functional_sketch.append(
                hermite_custom(y_column, norm_flag, functional_modes))
        del y_column

    if extra_function is not None:
        for i, func in enumerate(extra_function):
            if func is not None:
                functional_sketch[i] = np.concatenate((functional_sketch[i], func(y)), axis=1)

    # Compute mean and squared-mean by contracting over the sample axis.
    #   mean[a,b] = sum_n A[n,a]*B[n,b] / N   (= A.T @ B / N, a BLAS matmul)
    #   sq_mean[a,b] = sum_n A[n,a]^2*B[n,b]^2 / N
    # This avoids forming the (N, a, b, ...) outer-product tensor entirely.
    if len(arg) == 1:
        result_mean = np.mean(functional_sketch[0], axis=0)
        result_squared_mean = np.mean(functional_sketch[0] ** 2, axis=0)
    elif len(arg) == 2:
        A, B = functional_sketch[0], functional_sketch[1]
        result_mean = einsum('na,nb->ab', A, B) / N
        result_squared_mean = einsum('na,nb->ab', A ** 2, B ** 2) / N
    elif len(arg) == 3:
        # 3-way contraction na,nb,nc->abc has an O(N * mode^2) intermediate,
        # so batch over samples to bound memory.
        A, B, C = functional_sketch[0], functional_sketch[1], functional_sketch[2]
        num_batches = int(np.ceil(N / batch_size))
        sum_acc = None
        sum_sq_acc = None
        for b_idx in range(num_batches):
            sl = slice(b_idx * batch_size, min((b_idx + 1) * batch_size, N))
            Ab, Bb, Cb = A[sl], B[sl], C[sl]
            chunk_sum = einsum('na,nb,nc->abc', Ab, Bb, Cb)
            chunk_sq_sum = einsum('na,nb,nc->abc', Ab ** 2, Bb ** 2, Cb ** 2)
            if sum_acc is None:
                sum_acc = chunk_sum
                sum_sq_acc = chunk_sq_sum
            else:
                sum_acc += chunk_sum
                sum_sq_acc += chunk_sq_sum
        result_mean = sum_acc / N
        result_squared_mean = sum_sq_acc / N

    result_std = (1 / np.sqrt(N)) * np.sqrt(result_squared_mean - result_mean ** 2)
    result_mean[np.abs(result_mean) < 2 * result_std] = 0

    return result_mean



def wavelet_FHT_sketch(y, d, L, deg, r, s=None, debug=False, nbhd_fun=None, nbhd_int_fun=None,
                                basis_type='Fourier', use_extra_function=False, report_progress=False,
                                batch_size=50000):
    """
    Construct a WaveletFHT via randomized sketching from DWT-transformed samples.

    Parameters
    ----------
    y : dict
        DWT-transformed sample data, keyed by level.
    d : int
        Dimension of the input space. Must equal 2^(L+1).
    L : int
        Number of hierarchical levels.
    deg : int
        Maximum polynomial degree for basis functions.
    r : dict or int
        Bond dimensions. If dict, keyed by node tuples with list values
        specifying dimensions for each bond. If int, uniform rank everywhere.
    s : dict or None, optional
        Sketching sizes (same format as r). If None, uses r. Default None.
    debug : bool, optional
        If True, return intermediate dictionaries. Default False.
    nbhd_fun : callable, optional
        Custom neighborhood function for physical nodes. Default None.
    nbhd_int_fun : callable, optional
        Custom neighborhood function for internal nodes. Default None.
    basis_type : {'Fourier', 'Legendre', 'Hermite'}, optional
        Polynomial basis to use. Default 'Fourier'.
    use_extra_function : bool, optional
        Whether to include extra averaging-based sketching features. Default False.
    report_progress : bool, optional
        If True, print progress messages. Default False.
    batch_size : int, optional
        Number of samples to process per batch in sketching. Controls the
        trade-off between memory usage and overhead. Default 5000.

    Returns
    -------
    c : dict
        Tensor cores for WaveletFHT, keyed by node tuples.
    V_dict, G_dict, A_dict, B_dict, S_dict, T_dict : dict, optional
        Intermediate results (only if debug=True).
    """
    if d != 2 ** (L + 1):
        raise ValueError('Input dimension size wrong')
    c = dict()  # holding the result for c
    if basis_type == 'Fourier':
        n = 2 * deg + 1  # core dimension on node level
        generate_vectors = generate_vectors_fourier
        averaging_function = average_fourier
        sketching_custom = partial(sketching_fourier, batch_size=batch_size)
        normalize = None
    elif basis_type == 'Legendre':
        n = deg + 1  # core dimension on node level
        generate_vectors = generate_vectors_legendre
        averaging_function = average_legendre
        sketching_custom = partial(sketching_legendre, batch_size=batch_size)
    elif basis_type == 'Hermite':
        n = deg + 1  # core dimension on node level
        generate_vectors = generate_vectors_legendre
        averaging_function = average_legendre
        sketching_custom = partial(sketching_hermite, batch_size=batch_size)
    else:
        raise ValueError('Basis type can be either Legendre or Fourier.')

    # change degree information and rank information to vector format
    if np.size(r) == 1 and type(r) != dict:
        r_scalar = deepcopy(r)
        r = dict()
        for l in range(-1, L + 1):
            for k in range(1, 2**max(l,0) + 1):
                for node_type in ['internal', 'physical']:
                    node = (k, l, node_type)
                    if node_type == 'physical':
                        if l == L:
                            r[node] = [n, r_scalar]
                        elif l == -1:
                            r[node] = [n, r_scalar]
                        else:
                            r[node] = [n, r_scalar, r_scalar]
                    if node_type == 'internal':
                        if l == L or l == -1:
                            continue
                        else:
                            r[node] = [r_scalar, r_scalar, r_scalar]
    if s is None:
        s = r
    y['flat'] = custom_flatten(y, L = L)
    # Prepare sketching function
    S_dict = dict()  # S_dict[node] encodes the child sketch function of parent(node)
    T_dict = dict()  # T_dict[node] encodes the parent sketch function of node
    I_v_dict = dict()  # number of up-sketching modes

    for l in reversed(range(-1, L + 1)):
        for k in range(1, 2**max(l,0) + 1):

            if l == L:
                node = (k, l, 'physical')
                I_v_dict[node] = int(s[node][1])
                if nbhd_fun is None:
                    idx_nbhd = [(i % int(2**L), L) for i in [k - 2, k - 1, k + 1, k + 2]]
                    parent_node = parent(node)
                    idx_nbhd += [(parent_node[0], L - 1)]
                else:
                    idx_nbhd = nbhd_fun(node, L)
                mode_nbhd = generate_vectors(len(idx_nbhd), I_v_dict[node])
                T_dict[node] = (mode_nbhd, idx_nbhd)
                mode_mid = np.arange(0, n).reshape(-1, 1)
                S_dict[node] = (mode_mid, [(k, L)])  # Not called for sketching, but used for message aggregation
            elif l == -1:
                node = (k, l, 'physical')
                I_v_dict[node] = None
                T_dict[node] = None
            else:

                node_physical = (k, l, 'physical')
                node_internal = (k, l, 'internal')

                # Determine parent sketching
                node = node_physical
                I_v_dict[node] = int(s[node][1])
                if nbhd_fun is None:
                    idx_nbhd = list(set([(i % int(2**max(l,0)), l) for i in [k - 2, k - 1, k + 1, k + 2]]))
                    parent_node = parent(node)
                    idx_nbhd += [(parent_node[0], l - 1)]
                    if l == 0:
                        idx_nbhd = [(1, -1)]
                else:
                    idx_nbhd = nbhd_fun(node, L)
                mode_nbhd = generate_vectors(len(idx_nbhd), I_v_dict[node])
                T_dict[node] = (deepcopy(mode_nbhd), deepcopy(idx_nbhd))

                node = node_internal
                I_v_dict[node] = int(s[node][0])
                idx_nbhd += [(k, l)]
                mode_nbhd = deepcopy(generate_vectors(len(idx_nbhd), I_v_dict[node]))
                T_dict[node] = (deepcopy(mode_nbhd), deepcopy(idx_nbhd))

                # Determine parent sketching for child node

                node = node_internal
                if nbhd_int_fun is None:
                    _, idx_1 = S_dict[child(node, 1)]
                    _, idx_2 = S_dict[child(node, 2)]
                    idx_combined = idx_1 + idx_2
                else:
                    idx_combined = nbhd_int_fun(node, L)

                idx_chosen = random.sample(idx_combined, min(2 + 1 * (L - l), len(idx_combined)))
                idx_chosen = list(set(idx_chosen + [(2*k - 1, l + 1)] + [(2*k, l + 1)]))
                mode_child = generate_vectors(len(idx_chosen), I_v_dict[node])
                S_dict[node] = (deepcopy(mode_child), deepcopy(idx_chosen))

                node = node_physical
                idx_chosen = deepcopy(idx_chosen + [(k, l)])
                mode_child = generate_vectors(len(idx_chosen), I_v_dict[node])
                S_dict[node] = (deepcopy(mode_child), deepcopy(idx_chosen))


    # System forming
    A_dict = dict()  # Dictionary holding the LHS of system of the queried node's parent node
    W_dict = dict()  # Dictionary holding the trimmed LHS
    B_dict = dict()  # Dictionary holding the RHS of system of the queried node
    G_dict = dict()  # Dictionary holding the solved linear system of queries node
    V_dict = dict()  # Dictionary holding gauge correction from trimming
    for l in reversed(range(-1, L + 1)):
        for k in range(1, 2**max(l,0) + 1):
            if report_progress:
                print(f'Start sketching at node {(k, l)}.')

            # Define usage of extra_functions
            if use_extra_function:

                # Set parameter for extra function
                extra_function_degree = 3  # Use monomial of up to 3 Legendre degree
                extra_rank = 30  # Use 10 ranks

                if l == L:
                    # No internal node on this level
                    extra_function_A_internal, extra_function_B_internal = None, None
                    node = (k, l, 'physical')
                    extra_function_A_physical, extra_function_B_physical = [], []
                    extra_function_A_physical.append(None)
                    extra_function_A_physical.append(
                        lambda x: averaging_function(x, node, L, 'parent', level=extra_rank, deg=extra_function_degree)
                    )
                    extra_function_B_physical.append(None)
                    extra_function_B_physical.append(extra_function_A_physical[-1])
                elif l != -1:
                    node = (k, l, 'internal')
                    extra_function_A_internal = []
                    extra_function_A_internal.append(
                        lambda x: averaging_function(x, node, L, 'self', level=extra_rank, deg=extra_function_degree)
                    )
                    extra_function_A_internal.append(
                        lambda x: averaging_function(x, node, L, 'parent', level=extra_rank, deg=extra_function_degree)
                    )
                    extra_function_B_internal = []
                    extra_function_B_internal.append(extra_function_A_internal[-1])
                    if L - l > 1:
                        extra_function_B_internal.append(
                            lambda x: averaging_function(x, child(node, 1), L, 'self', level=extra_rank, deg=extra_function_degree)
                        )
                        extra_function_B_internal.append(
                            lambda x: averaging_function(x, child(node, 2), L, 'self', level=extra_rank, deg=extra_function_degree)
                        )
                    else:
                        extra_function_B_internal.append(None)
                        extra_function_B_internal.append(None)

                    node = (k, l, 'physical')
                    extra_function_A_physical = []
                    extra_function_A_physical.append(
                        lambda x: averaging_function(x, node, L, 'self', level=extra_rank, deg=extra_function_degree)
                    )
                    extra_function_A_physical.append(
                        lambda x: averaging_function(x, node, L, 'parent', level=extra_rank, deg=extra_function_degree)
                    )
                    extra_function_B_physical = []
                    extra_function_B_physical.append(None)
                    extra_function_B_physical.append(extra_function_A_physical[-1])
                    extra_function_B_physical.append(
                        lambda x: averaging_function(x, node, L, 'self', level=extra_rank, deg=extra_function_degree)
                    )
                else:
                    # No internal node on this level
                    extra_function_A_internal, extra_function_B_internal = None, None
                    extra_function_A_physical = None
                    node = (k, l, 'physical')
                    extra_function_B_physical = []
                    extra_function_B_physical.append(None)
                    extra_function_B_physical.append(
                        lambda x: averaging_function(x, child(node), L, 'self', level=extra_rank, deg=extra_function_degree)
                    )
            else:
                extra_function_A_physical, extra_function_B_physical = None, None
                extra_function_A_internal, extra_function_B_internal = None, None

            if l == L:
                node = (k, l, 'physical')
                mode_mid = np.arange(0, n).reshape(-1, 1)
                idx_mid = [(k, L)]
                B_dict[node] = sketching_custom(y, [(mode_mid, idx_mid), T_dict[node]],
                                                normalize=[True, False], extra_function=extra_function_B_physical)
                A_dict[node] = sketching_custom(y, [(mode_mid, idx_mid), T_dict[node]],
                                                normalize=[False, False], extra_function=extra_function_A_physical)
            elif l != -1:
                node = (k, l, 'internal')
                normalize_B = [False, False, False]
                B_dict[node] = sketching_custom(y, [T_dict[node], S_dict[child(node, 1)], S_dict[child(node, 2)]],
                                                normalize=normalize_B,
                                                extra_function=extra_function_B_internal)
                A_dict[node] = sketching_custom(y, [S_dict[node], T_dict[node]],
                                                normalize=[False, False],
                                                extra_function=extra_function_A_internal)

                mode_mid = np.arange(0, n).reshape(-1, 1)
                idx_mid = [(k, l)]
                node = (k, l, 'physical')
                normalize_B = [True, False, False]
                B_dict[node] = sketching_custom(y, [(mode_mid, idx_mid), T_dict[node], S_dict[child(node)]],
                                                normalize=normalize_B,
                                                extra_function=extra_function_B_physical)
                A_dict[node] = sketching_custom(y, [S_dict[node], T_dict[node]],
                                                normalize=[False, False],
                                                extra_function=extra_function_A_physical)
            else:
                node = (k, l, 'physical')
                mode_mid = np.arange(0, n).reshape(-1, 1)
                idx_mid = [(k, l)]
                B_dict[node] = sketching_custom(y, [(mode_mid, idx_mid), S_dict[child(node)]],
                                                normalize=[True, False],
                                                extra_function=extra_function_B_physical)
                A_dict[node] = None


    for l in reversed(range(-1, L + 1)):
        for k in range(1, 2**max(l,0) + 1):
            for node_type in ['internal', 'physical']:
                if node_type == 'internal' and l in [-1, L]:
                    continue
                node = (k, l, node_type)
                if A_dict[node] is None:
                    V_dict[node] = None
                else:
                    if node_type == 'physical':
                        W_dict[node], V_dict[node] = trim_custom(A_dict[node], rank_=r[node][1])
                    elif node_type == 'internal':
                        W_dict[node], V_dict[node] = trim_custom(A_dict[node], rank_=r[node][0])
                    else:
                        raise ValueError('node type must be internal or physical.')

    # Solving for G_dict
    for l in reversed(range(-1, L + 1)):
        for k in range(1, 2**max(l,0) + 1):
            node_physical = (k, l, 'physical')
            node_internal = (k, l, 'internal')
            if l == L:
                node = node_physical
                G_dict[node] = B_dict[node]
            elif l != -1:
                node = node_internal
                inv1 = np.linalg.pinv(W_dict[child(node, 1)])
                inv2 = np.linalg.pinv(W_dict[child(node, 2)])
                G_dict[node] = einsum('ij, ajk, lk -> ail', inv1, B_dict[node], inv2)

                node = node_physical
                inv1 = np.linalg.pinv(W_dict[child(node)])
                G_dict[node] = einsum('ij, akj -> aki', inv1, B_dict[node])

            else:
                node = node_physical
                inv1 = np.linalg.pinv(W_dict[child(node)])
                G_dict[node] = einsum('ij, aj -> ai', inv1, B_dict[node])

    # Solve for c
    for l in reversed(range(-1, L + 1)):
        for k in range(1, 2**max(l,0) + 1):
            node_physical = (k, l, 'physical')
            node_internal = (k, l, 'internal')
            if l == L:
                node = node_physical
                c[node] = einsum('ba, nb -> na', V_dict[node], G_dict[node])
            elif l != -1:
                node = node_internal
                c[node] = einsum('ba, bij -> aij', V_dict[node], G_dict[node])

                node = node_physical
                c[node] = einsum('ba, nbi -> nai', V_dict[node], G_dict[node])
            else:
                node = node_physical
                c[node] = G_dict[node]

    if debug:
        return c, V_dict, G_dict, A_dict, B_dict, S_dict, T_dict
    else:
        return c
