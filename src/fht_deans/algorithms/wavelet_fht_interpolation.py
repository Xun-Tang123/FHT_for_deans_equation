"""
Wavelet FHT interpolation algorithm.

Implements the interpolation-based construction of wavelet-domain functional
hierarchical tensors. Given a function handle, this module builds tensor cores
by evaluating the function at carefully chosen interpolation points.

References
----------
Paper: "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
        with functional hierarchical tensor"
"""

import random

import numpy as np
from copy import deepcopy
from fht_deans.core.linalg import einsum, trim_custom as _trim_custom_core
from fht_deans.core.basis import fourier_function, fourier_custom, legendre_eval
from fht_deans.core.tree import parent, child
from scipy.linalg import qr


def fourier_custom_local(vec, deg):
    """Evaluate Fourier basis on a flattened vector."""
    vec = vec.reshape(-1)
    return fourier_function(vec, deg)


def legendre_custom(vec, deg):
    """Evaluate normalized Legendre polynomials (delegates to core.basis.legendre_eval)."""
    return legendre_eval(vec, deg)


def trim_custom(mat_, rank_):
    """SVD-based rank trimming with interpolation cutoff (1e-8)."""
    return _trim_custom_core(mat_, rank_, cutoff=1e-8)


def pad_custom(x):
    """Ensure x is 2D by adding a trailing dimension if needed."""
    return x if np.ndim(x) == 2 else x.reshape([x.shape[0], 1])



def custom_concatenate_2(A, B, idx_A=None, idx_B=None):
    """Create an outer-product-like tensor of all row combinations from A and B."""
    if idx_A is None:
        idx_A = np.arange(0, A.shape[1])
    if idx_B is None:
        idx_B = np.arange(A.shape[1], A.shape[1] + B.shape[1])
    A, B = pad_custom(A), pad_custom(B)
    nA, nB = A.shape[0], B.shape[0]
    out = np.empty((nA, nB, A.shape[1] + B.shape[1]), dtype=A.dtype)
    out[:, :, idx_A] = A[:, None, :]
    out[:, :, idx_B] = B[None, :, :]
    return out


def custom_concatenate_3(A, B, C, idx_A=None, idx_B=None, idx_C=None):
    """Create an outer-product-like tensor of all row combinations from A, B, and C."""
    if A is None:
        return custom_concatenate_2(B, C, idx_A=idx_B, idx_B=idx_C)
    elif B is None:
        return custom_concatenate_2(A, C, idx_A=idx_A, idx_B=idx_C)
    elif C is None:
        return custom_concatenate_2(A, B, idx_A=idx_A, idx_B=idx_B)
    if idx_A is None:
        idx_A = np.arange(0, A.shape[1])
    if idx_B is None:
        idx_B = np.arange(A.shape[1], A.shape[1] + B.shape[1])
    if idx_C is None:
        idx_C = np.arange(A.shape[1] + B.shape[1], A.shape[1] + B.shape[1] + C.shape[1])
    A, B, C = pad_custom(A), pad_custom(B), pad_custom(C)
    nA, nB, nC = A.shape[0], B.shape[0], C.shape[0]
    out = np.empty((nA, nB, nC, A.shape[1] + B.shape[1] + C.shape[1]), dtype=A.dtype)
    out[:, :, :, idx_A] = A[:, None, None, :]
    out[:, :, :, idx_B] = B[None, :, None, :]
    out[:, :, :, idx_C] = C[None, None, :, :]
    return out


def sketching_custom(fun, arg):
    """
    Evaluate a function on outer products of interpolation point sets.

    Parameters
    ----------
    fun : callable
        Function to evaluate, takes ndarray of shape (M, d) and returns shape (M,).
    arg : list of tuple
        Each element is (points, indices) where points is an ndarray and indices
        specifies which dimensions of the full d-dimensional input they fill.

    Returns
    -------
    ndarray
        Function evaluations reshaped to shape (n1,), (n1, n2), or (n1, n2, n3).
    """

    # argument
    if len(arg) == 1:
        y = arg[0][0]
        result = fun(y)
    elif len(arg) == 2:
        y1, y2 = arg[0][0], arg[1][0]
        idx1, idx2 = arg[0][1], arg[1][1]
        d = y1.shape[1] + y2.shape[1]
        y = custom_concatenate_2(y1, y2, idx_A=idx1, idx_B=idx2).reshape([-1, d])
        result = fun(y).reshape(y1.shape[0], y2.shape[0])
    elif len(arg) == 3:
        y1, y2, y3 = arg[0][0], arg[1][0], arg[2][0]
        idx1, idx2, idx3 = arg[0][1], arg[1][1], arg[2][1]

        d = y1.shape[1] + y2.shape[1] + y3.shape[1]
        y = custom_concatenate_3(y1, y2, y3, idx_A=idx1, idx_B=idx2, idx_C=idx3).reshape([-1, d])
        result = fun(y).reshape(y1.shape[0], y2.shape[0], y3.shape[0])
    else:
        raise ValueError('Calling sketching for more than a three-way tensor.')
    return result


def wavelet_fht_sketch_interpolation(fun, L, d, deg, r, s=None, debug=False, basis_type='Fourier', seed='None'):
    """
    Construct a WaveletFHT via interpolation from a function handle.

    Parameters
    ----------
    fun : callable
        Target function. Takes ndarray of shape (M, d) and returns shape (M,).
    L : int
        Number of hierarchical levels.
    d : int
        Dimension of the input space. Must equal 2^(L+1).
    deg : int
        Maximum polynomial degree.
    r : dict or int
        Bond dimensions (see wavelet_FHT_sketch for format).
    s : dict or None, optional
        Sketching/interpolation sizes. If None, uses r. Default None.
    debug : bool, optional
        If True, return intermediate dictionaries. Default False.
    basis_type : {'Fourier', 'Legendre'}, optional
        Polynomial basis. Default 'Fourier'.
    seed : int or str, optional
        Random seed. Default 'None' (uses seed 1).

    Returns
    -------
    c : dict
        Tensor cores for WaveletFHT.
    V_dict, G_dict, A_dict, B_dict, S_dict, T_dict : dict, optional
        Intermediate results (only if debug=True).
    """
    if seed:
        rng = np.random.RandomState(seed)  # Seed for reproducibility
    else:
        rng = np.random.RandomState(1)

    rand_custom = lambda x, y: 2 * rng.rand(int(x), int(y)) - 1  # generate samples from -1 to 1 of given shape

    if d != 2 ** (L + 1):
        raise ValueError('Input dimension size wrong')
    c = dict()  # holding the result for c
    # change degree information and rank information to vector format

    if basis_type == 'Fourier':
        n = 2 * deg + 1  # core dimension on node level
    elif basis_type == 'Legendre':
        n = deg + 1  # core dimension on node level
    else:
        raise ValueError('Basis type can be either Legendre or Fourier.')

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

    # Prepare sketching function
    S_dict = dict()  # <S_dict[node]> encodes sketching used for <parent(node)> that sketches out the <node> branch
    T_dict = dict()  # <T_dict[node]> encodes sketching of non-descendant variables for <node>
    node_sketch_dict = dict()  # Dictionary encoding sketching of physical bond on each non-internal node.

    # Select evaluation points randomly
    for l in reversed(range(-1, L + 1)):
        for k in range(1, 2**max(l,0) + 1):
            if l == L:
                node = (k, l, 'physical')
                x_parent = rand_custom(s[node][1], d - 1)
                node_dim = np.arange(k - 1, k)
                idx_parent = np.setdiff1d(np.arange(d), node_dim)

                T_dict[node] = [x_parent, idx_parent]
                x_mid = rand_custom(s[node][0], 1)
                S_dict[node] = [x_mid, node_dim]
                node_sketch_dict[node] = [x_mid, node_dim]
            elif l == -1:
                node = (k, l, 'physical')
                T_dict[node] = None
                x_mid = rand_custom(s[node][0], 1)
                node_dim = np.arange(d - 1, d)
                node_sketch_dict[node] = [x_mid, node_dim]
            else:
                node_physical = (k, l, 'physical')
                node_internal = (k, l, 'internal')
                # Determine sketching for internal node
                node = deepcopy(node_internal)
                # Build total indices from child node
                idx_1, idx_2 = S_dict[child(node, 1)][1], S_dict[child(node, 2)][1]
                idx_node = np.concatenate([idx_1, idx_2])
                # Build evaluation point from child node
                x_child = rand_custom(s[node][0], len(idx_node))
                S_dict[node] = deepcopy([x_child, idx_node])
                # Generate parent sketching from scratch
                idx_parent = np.setdiff1d(np.arange(d), idx_node)
                x_parent = rand_custom(s[node][0], len(idx_parent))
                T_dict[node] = deepcopy([x_parent, idx_parent])

                # Determine parent sketching for physical node
                node = deepcopy(node_physical)
                idx_node_internal = S_dict[child(node)][1]
                # Load idx of the physical bond on the node
                node_dim = np.arange(k - 1, k) + np.sum(np.power(2, np.arange(L, l, -1)))
                idx_node = np.concatenate([idx_node_internal, node_dim])
                x_child = rand_custom(s[node][1], len(idx_node))
                S_dict[node] = deepcopy([x_child, idx_node])

                x_mid = rand_custom(s[node][0], 1)
                node_sketch_dict[node] = [x_mid, node_dim]

                # Build parent sketching from scratch
                idx_parent_internal = T_dict[child(node)][1]
                idx_parent = np.setdiff1d(idx_parent_internal, node_dim)
                x_parent = rand_custom(s[node][1], len(idx_parent))

                T_dict[node] = deepcopy([x_parent, idx_parent])
    # System forming
    A_dict = dict()  # Dictionary holding the LHS of system of the queried node's parent node
    W_dict = dict()  # Dictionary holding the trimmed LHS
    B_dict = dict()  # Dictionary holding the RHS of system of the queried node
    G_dict = dict()  # Dictionary holding the solved linear system of queries node
    V_dict = dict()  # Dictionary holding gauge correction from trimming

    for l in reversed(range(-1, L + 1)):
        for k in range(1, 2**max(l,0) + 1):

            if l == L:
                node = (k, l, 'physical')
                B_dict[node] = sketching_custom(fun, [node_sketch_dict[node], T_dict[node]])
                A_dict[node] = sketching_custom(fun, [S_dict[node], T_dict[node]])
            elif l != -1:
                node = (k, l, 'internal')
                B_dict[node] = sketching_custom(fun, [T_dict[node], S_dict[child(node, 1)], S_dict[child(node, 2)]])
                A_dict[node] = sketching_custom(fun, [S_dict[node], T_dict[node]])

                node = (k, l, 'physical')
                B_dict[node] = sketching_custom(fun, [node_sketch_dict[node], T_dict[node], S_dict[child(node)]])
                A_dict[node] = sketching_custom(fun, [S_dict[node], T_dict[node]])
            else:
                node = (k, l, 'physical')
                B_dict[node] = sketching_custom(fun, [node_sketch_dict[node], S_dict[child(node)]])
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
            if basis_type == 'Legendre':
                x_v_eval = legendre_custom(node_sketch_dict[node_physical][0], deg=deg)
                inv_x_v_eval = np.linalg.pinv(x_v_eval)
            elif basis_type == 'Fourier':
                x_v_eval = fourier_custom_local(node_sketch_dict[node_physical][0], deg=deg)
                inv_x_v_eval = np.linalg.pinv(x_v_eval)
            else:
                raise ValueError('Not implemented yet')

            if l == L:
                node = node_physical
                c[node] = einsum('ba, mb, nm -> na', V_dict[node], G_dict[node], inv_x_v_eval)
            elif l != -1:
                node = node_internal
                c[node] = einsum('ba, bij -> aij', V_dict[node], G_dict[node])

                node = node_physical
                c[node] = einsum('ba, mbi, nm -> nai', V_dict[node], G_dict[node], inv_x_v_eval)
            else:
                node = node_physical
                c[node] = einsum('ma, nm -> na', G_dict[node], inv_x_v_eval)


    if debug:
        return c, V_dict, G_dict, A_dict, B_dict, S_dict, T_dict
    else:
        return c
