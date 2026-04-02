"""
Wavelet-domain Functional Hierarchical Tensor (WaveletFHT).

This module implements the WaveletFHT class, which represents a probability
density (or general function) as a hierarchical tensor network in wavelet
coordinates.

Tensor core index conventions
-----------------------------
- Internal node: (parent_bond, child1_bond, child2_bond)
- Leaf physical node: (functional_bond, parent_bond)
- Middle physical node: (functional_bond, parent_bond, child_bond)
- Root physical node: (functional_bond, child_bond)

The wavelet transform maps samples y to multi-level detail and scaling
coefficients via iterated Haar filtering:

    x_{i+1} = (y_i[0::2] - y_i[1::2]) / sqrt(2)
    y_{i+1} = (y_i[0::2] + y_i[1::2]) / sqrt(2)

Physical nodes at level l correspond to detail coefficients x_{L-l}.

References
----------
Paper: "Solving the Fokker-Planck equation of discretized Dean-Kawasaki models
        with functional hierarchical tensor"
"""

import warnings

import numpy as np
from copy import deepcopy
from fht_deans.core.linalg import compress_custom, trimming_custom, einsum
from fht_deans.core.basis import fourier_function
from fht_deans.core.tree import is_root
from scipy.special import eval_legendre, eval_hermitenorm, factorial


class WaveletFHT:
    """
    Wavelet-domain Functional Hierarchical Tensor.

    Represents a function (typically a probability density) as a hierarchical
    tensor network over wavelet-transformed coordinates. Supports Fourier,
    Legendre, and Hermite polynomial bases.

    Parameters
    ----------
    d : int
        Dimension of the input space. Must equal 2^(L+1).
    L : int
        Number of hierarchical levels.
    deg : int
        Maximum polynomial degree for the basis functions.
    c : dict
        Dictionary of tensor cores, keyed by node tuples (k, l, node_type).
    ghost_pt : list, optional
        Ghost points to exclude (unused, kept for API compatibility).
    basis_type : {'Fourier', 'Legendre', 'Hermite'}, optional
        Polynomial basis to use. Default 'Fourier'.

    Notes
    -----
    Node indexing is 1-based: horizontal index k ranges from 1 to 2^max(l,0).
    """

    def __init__(self, d, L, deg, c, ghost_pt = None, basis_type = 'Fourier'):
        self.d = d  # Input number for tensor
        self.L = L
        self.basis_type = basis_type

        if self.d != np.power(2, L+1):
            raise ValueError('Input dimension should equal 2**(L+1).')
        if self.basis_type == 'Fourier':
            self.n = 2 * deg + 1  # core dimension on node level
        elif self.basis_type == 'Legendre':
            self.n = deg + 1  # core dimension on node level
        elif self.basis_type == 'Hermite':
            self.n = deg + 1  # core dimension on node level
        else:
            raise ValueError('Basis type can be either Legendre or Fourier.')

        self.deg = deg  # maximal polynomial degree of mode
        self.c = deepcopy(c)  # list of cores
        self.l2_msg = dict()

    def check_node(self, node):
        """Validate that a node tuple (k, l, node_type) is within bounds."""
        k, l, node_type = node
        if l < -1 or l > self.L:
            raise ValueError('Wrong Value input for node')
        if l == self.L and node_type == 'internal':
            raise ValueError('Wrong Value input for node')
        if l == -1 and node_type == 'internal':
            raise ValueError('Wrong Value input for node')

        # Check that node k agrees with level
        if k < 1 or k > 2**max(l,0):
            raise ValueError('Wrong Value input for node')

    def check_node_verbose(self, node):
        """Validate node with verbose error messages for debugging."""
        k, l, node_type = node
        if l < -1 or l > self.L:
            raise ValueError(f'Invalid node {node}: l={l} out of range [{-1}, {self.L}]')
        if l == self.L and node_type == 'internal':
            raise ValueError(f'Invalid node {node}: no internal node at leaf level')
        if l == -1 and node_type == 'internal':
            raise ValueError(f'Invalid node {node}: no internal node at root level')
        if k < 1 or k > 2**max(l,0):
            raise ValueError(f'Invalid node {node}: k={k} out of range [1, {2**max(l,0)}]')

    def is_leaf(self, node):
        """Check if node is at the leaf level (l == L)."""
        k, l, node_type = node
        return l == self.L

    def is_middle(self, node):
        """Check if node is at an intermediate level (neither leaf nor root)."""
        k, l, node_type = node
        return l != self.L and l != -1

    def fourier_eval(self, vec, deg):
        """Evaluate normalized Fourier basis at given points."""
        return fourier_function(vec, deg)

    def legendre_eval(self, vec, deg):
        """Evaluate normalized Legendre polynomials at given points."""
        result = eval_legendre(np.arange(deg + 1), vec.reshape(-1, 1)).reshape(vec.shape[0], -1)
        coeff = np.sqrt((2 * np.arange(deg+ 1) + 1) / 2)
        result = result * coeff[np.newaxis, :]
        return result

    def hermite_eval(self, vec, deg):
        """Evaluate normalized probabilist's Hermite polynomials at given points."""
        result = eval_hermitenorm(np.arange(deg + 1), vec.reshape(-1, 1)).reshape(vec.shape[0], -1)
        coeff = 1/np.sqrt(np.sqrt(2*np.pi)*factorial(np.arange(deg + 1)))
        result = result * coeff[np.newaxis, :]
        return result

    def core_eval(self, x_n, k, l):
        """
        Evaluate the basis function at physical node (k, l).

        Parameters
        ----------
        x_n : dict
            DWT-transformed data, keyed by level.
        k : int
            Horizontal node index (1-indexed).
        l : int
            Level index.

        Returns
        -------
        ndarray
            Basis evaluations, shape (N, n).
        """
        if self.basis_type == 'Fourier':
            return self.fourier_eval(np.ravel(x_n[l][:, k - 1]), self.deg)
        elif self.basis_type == 'Legendre':
            return self.legendre_eval(np.ravel(x_n[l][:, k - 1]), self.deg)
        elif self.basis_type == 'Hermite':
            return self.hermite_eval(np.ravel(x_n[l][:, k - 1]), self.deg)
        else:
            raise ValueError('Basis type can be Fourier or Legendre or Hermite.')

    def parent(self, node):
        """
        Return the parent node.

        Parameters
        ----------
        node : tuple
            Node (k, l, node_type).

        Returns
        -------
        tuple or None
            Parent node, or None if at root.
        """
        k, l, node_type = node
        self.check_node(node)
        if l == -1:
            warnings.warn('Querying parent of root node returns None', stacklevel=2)
            return None
        else:
            if node_type == 'internal':
                parent_node = (k, l, 'physical')
            elif node_type == 'physical':
                if l == 0:
                    parent_node = (1, -1, 'physical')
                else:
                    parent_node = (int(np.ceil(k / 2)), l - 1, 'internal')
            else:
                raise ValueError(f"Invalid node_type '{node_type}' for node {node}")

            return parent_node

    def child(self, node, child_id=None):
        """
        Return a child node.

        Parameters
        ----------
        node : tuple
            Node (k, l, node_type).
        child_id : {1, 2}, optional
            Which child (required for internal nodes).

        Returns
        -------
        tuple or None
            Child node, or None if at leaf.
        """
        k, l, node_type = node
        self.check_node(node)
        if l == self.L:
            warnings.warn('Querying child of leaf node returns None', stacklevel=2)
            return None
        else:
            if node_type == 'internal':
                if child_id == 1:
                    return 2 * k - 1, l + 1, 'physical'
                elif child_id == 2:
                    return 2 * k, l + 1, 'physical'
                else:
                    raise ValueError('Wrong child id')
            elif node_type == 'physical':
                if l == -1:
                    child_node = (1, 0, 'physical')
                else:
                    child_node = (k, l, 'internal')
                return child_node

    def get_eval_msg(self, x_n):
        """
        Compute all evaluation messages via leaf-to-root then root-to-leaf sweeps.

        Parameters
        ----------
        x_n : dict
            DWT-transformed data, keyed by level.

        Returns
        -------
        dict
            Message dictionary keyed by (source_node, target_node) pairs.
        """
        eval_msg = dict()

        # Leaf to Root sweep
        orientation = 'L2R'
        for l in reversed(range(-1, self.L + 1)):
            for k in range(1, 2**max(l,0) + 1):
                for node_type in ['internal', 'physical']:
                    node = (k, l, node_type)
                    try:
                        self.check_node(node)
                    except ValueError:
                        continue
                    eval_msg = self.update_eval_msg(x_n, node, eval_msg, orientation)

        # Root to Leaf sweep
        orientation = 'R2L'
        for l in range(-1, self.L + 1):
            for k in range(1, 2**max(l,0) + 1):
                for node_type in ['internal', 'physical']:
                    node = (k, l, node_type)
                    try:
                        self.check_node(node)
                    except ValueError:
                        continue
                    eval_msg = self.update_eval_msg(x_n, node, eval_msg, orientation)

        return eval_msg

    def unpack_child_message(self, node, eval_msg):
        """Retrieve child-to-parent messages for a node from the message dict."""
        k, l, node_type = node
        if node_type == 'internal':
            msg1 = eval_msg[(self.child(node, 1), node)]
            msg2 = eval_msg[(self.child(node, 2), node)]
            return msg1, msg2
        if node_type == 'physical':
            msg1 = eval_msg[(self.child(node), node)]
            return msg1

    def evaluate_marginal(self, x_n, mask):
        """
        Evaluate the tensor with marginalization over specified dimensions.

        Parameters
        ----------
        x_n : dict
            DWT-transformed data, keyed by level.
        mask : list of tuple
            List of (k, l) pairs identifying dimensions to marginalize over.

        Returns
        -------
        ndarray
            Marginal evaluation, shape (N,).
        """
        eval_msg = dict()

        # Leaf to Root sweep
        orientation = 'L2R'
        for l in reversed(range(-1, self.L + 1)):
            for k in range(1, 2**max(l,0) + 1):
                for node_type in ['internal', 'physical']:
                    node = (k, l, node_type)
                    try:
                        self.check_node(node)
                    except ValueError:
                        continue
                    if node_type == 'physical' and (k, l) in mask:
                        eval_msg = self.update_eval_msg_masked(x_n[0].shape[0], node, eval_msg)
                    else:
                        eval_msg = self.update_eval_msg(x_n, node, eval_msg, orientation)
        return eval_msg[((1, -1, 'physical'), None)]

    def evaluate(self, x_n):
        """
        Evaluate the tensor network at given wavelet-transformed data points.

        Parameters
        ----------
        x_n : dict
            DWT-transformed data, keyed by level.

        Returns
        -------
        ndarray
            Function evaluations, shape (N,).
        """
        eval_msg = dict()

        # Leaf to Root sweep
        orientation = 'L2R'
        for l in reversed(range(-1, self.L + 1)):
            for k in range(1, 2**max(l,0) + 1):
                for node_type in ['internal', 'physical']:
                    node = (k, l, node_type)
                    try:
                        self.check_node(node)
                    except ValueError:
                        continue
                    eval_msg = self.update_eval_msg(x_n, node, eval_msg, orientation)
        return eval_msg[((1, -1, 'physical'), None)]

    def update_eval_msg(self, x_n, node, eval_msg, orientation):
        """
        Update evaluation messages for a single node.

        Parameters
        ----------
        x_n : dict
            DWT-transformed data.
        node : tuple
            Node (k, l, node_type).
        eval_msg : dict
            Message dictionary to update in-place.
        orientation : {'L2R', 'R2L'}
            Sweep direction: 'L2R' for leaf-to-root, 'R2L' for root-to-leaf.

        Returns
        -------
        dict
            Updated message dictionary.
        """
        N = x_n[0].shape[0]
        k, l, node_type = node
        self.check_node(node)
        if orientation == 'L2R':
            # Leaf to Root sweep
            if self.is_leaf(node):
                P = einsum('na, ab -> nb', self.core_eval(x_n, k, l), self.c[node])
                eval_msg[(node, self.parent(node))] = P.reshape((N, -1))
            elif self.is_middle(node):
                if node_type == 'internal':
                    msg1, msg2 = self.unpack_child_message(node, eval_msg)
                    eval_msg[(node, self.parent(node))] = einsum('na, nb, cab -> nc', msg1, msg2, self.c[node])
                elif node_type == 'physical':
                    msg1 = self.unpack_child_message(node, eval_msg)
                    eval_msg[(node, self.parent(node))] = einsum('na, nb, acb -> nc', self.core_eval(x_n, k, l), msg1, self.c[node])
            else:  # at root node
                msg1 = self.unpack_child_message(node, eval_msg)
                eval_msg[(node, None)] = einsum('na, nb, ab -> n', self.core_eval(x_n, k, l), msg1, self.c[node])
        elif orientation == 'R2L':
            # Root to Leaf sweep
            if is_root(node):
                # msg1 = self.unpack_child_message(node, eval_msg)
                eval_msg[(node, self.child(node))] = einsum('na, ab -> nb', self.core_eval(x_n, k, l), self.c[node])
            elif self.is_middle(node):
                if node_type == 'internal':
                    msg1, msg2 = self.unpack_child_message(node, eval_msg)
                    msg3 = eval_msg[(self.parent(node), node)]
                    eval_msg[(node, self.child(node, 1))] = einsum('nb, nc, cab -> na', msg2, msg3, self.c[node])
                    eval_msg[(node, self.child(node, 2))] = einsum('na, nc, cab -> nb', msg1, msg3, self.c[node])
                elif node_type == 'physical':
                    msg1 = eval_msg[(self.parent(node), node)]
                    eval_msg[(node, self.child(node))] = einsum('na, nc, acb -> nb', self.core_eval(x_n, k, l), msg1, self.c[node])
            else:
                eval_msg[(node, None)] = eval_msg[((1, -1, 'physical'), None)]
        else:
            raise ValueError('update_eval_msg: Orientation argument must be either L2R or R2L.')
        return eval_msg


    def update_eval_msg_masked(self, N, node, eval_msg):
        """
        Update evaluation messages for a marginalized node.

        Replaces the basis evaluation with the integral of the basis function
        (constant term only), effectively marginalizing out this dimension.

        Parameters
        ----------
        N : int
            Batch size.
        node : tuple
            Node (k, l, node_type).
        eval_msg : dict
            Message dictionary to update in-place.

        Returns
        -------
        dict
            Updated message dictionary.
        """
        self.check_node(node)
        if self.basis_type == 'Fourier' or self.basis_type == 'Legendre':
            msg_core = np.sqrt(2)*np.ones(N)
        elif self.basis_type == 'Hermite':
            msg_core = np.sqrt(np.sqrt(2*np.pi))*np.ones(N)
        # Leaf to Root sweep
        if self.is_leaf(node):
            P = einsum('n, b -> nb', msg_core, self.c[node][0, :])
            eval_msg[(node, self.parent(node))] = P.reshape((N, -1))
        elif self.is_middle(node):
            msg1 = self.unpack_child_message(node, eval_msg)
            eval_msg[(node, self.parent(node))] = einsum('n, nb, cb -> nc', msg_core, msg1, self.c[node][0, :, :])
        else:  # at root node
            msg1 = self.unpack_child_message(node, eval_msg)
            eval_msg[(node, None)] = einsum('n, nb, b -> n', msg_core, msg1, self.c[node][0, :])
        return eval_msg

    def inner_prod(self, c_wave_fht, debug=False):
        """
        Compute the inner product with another WaveletFHT tensor.

        Computes <f, g> = int f(x) g(x) dx, where f is self and g is defined
        by the tensor cores in c_wave_fht.

        Parameters
        ----------
        c_wave_fht : dict
            Dictionary of tensor cores for the second tensor, same format as self.c.
        debug : bool, optional
            If True, also return the intermediate message dictionary. Default False.

        Returns
        -------
        result : float
            The inner product value.
        inner_product_msg : dict, optional
            Intermediate messages (only if debug=True).
        """
        result = None
        inner_product_msg = dict()
        n_used = np.min([self.n, c_wave_fht[(1, -1, 'physical')].shape[0]])
        for l in reversed(range(-1, self.L + 1)):
            for k in range(1, 2**max(l,0) + 1):
                for node_type in ['internal', 'physical']:
                    if node_type == 'internal' and l in [-1, self.L]:
                        continue
                    node = (k, l, node_type)
                    if self.is_leaf(node):
                        inner_product_msg[(node, self.parent(node))] =\
                              einsum('na, nc -> ac', self.c[node][:n_used, :], c_wave_fht[node][:n_used, :])
                    elif self.is_middle(node):
                        if node_type == 'internal':
                            msg1, msg2 = self.unpack_child_message(node, inner_product_msg)
                            inner_product_msg[(node, self.parent(node))] =\
                            einsum('ac, bd, xab, ycd  -> xy', msg1, msg2, self.c[node], c_wave_fht[node])
                        else:
                            msg1 = self.unpack_child_message(node, inner_product_msg)
                            inner_product_msg[(node, self.parent(node))] =\
                                  einsum('ac, nba, ndc -> bd', msg1, self.c[node][:n_used, :, :], c_wave_fht[node][:n_used, :, :])
                    else:  # at root node
                        msg1 = self.unpack_child_message(node, inner_product_msg)
                        inner_product_msg[(node, 'None')] =\
                                einsum('ac, na, nc', msg1, self.c[node][:n_used, :], c_wave_fht[node][:n_used, :])
        result = inner_product_msg[((1, -1, 'physical'), 'None')]
        if debug:
            return result, inner_product_msg
        else:
            return result
