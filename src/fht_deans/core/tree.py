"""
Tree navigation utilities for FHT-Deans.

This module provides functions for navigating hierarchical tensor tree structures.
Supports both 2-tuple nodes (k, l) and 3-tuple nodes (k, l, node_type).

Node conventions:
- 2-tuple ``(k, l)`` for standard FHT; here ``k`` is the 1-indexed horizontal position and ``l`` is the level with ``0`` as the root and ``L`` as the leaves.
- 3-tuple ``(k, l, node_type)`` for wavelet FHT; here ``k`` is the 1-indexed horizontal position, ``l`` is the level with ``-1`` as the root and ``L`` as the leaves, and ``node_type`` is ``physical`` or ``internal``.
"""

import numpy as np


def is_root(node):
    """
    Check if a node is the root of the tree.

    Parameters
    ----------
    node : tuple
        Either (k, l) or (k, l, node_type)

    Returns
    -------
    bool
        True if node is the root
    """
    if len(node) == 2:
        k, l = node
        return l == 0
    elif len(node) == 3:
        k, l, node_type = node
        return l == -1
    else:
        raise ValueError(f"Node must be 2-tuple or 3-tuple, got {len(node)}-tuple")


def parent(node, L=None):
    """
    Get the parent node in the hierarchical tree.

    Parameters
    ----------
    node : tuple
        Either (k, l) for standard FHT or (k, l, node_type) for wavelet FHT
    L : int, optional
        Maximum level (required for bounds checking in 2-tuple mode)

    Returns
    -------
    tuple or None
        Parent node, or None if at root

    Examples
    --------
    2-tuple mode (standard FHT):
    >>> parent((3, 2))  # Node 3 at level 2
    (2, 1)              # Parent is node 2 at level 1

    3-tuple mode (wavelet FHT):
    >>> parent((2, 1, 'internal'))
    (2, 1, 'physical')
    >>> parent((2, 1, 'physical'))
    (1, 0, 'internal')
    """
    if len(node) == 2:
        return _parent_2tuple(node)
    elif len(node) == 3:
        return _parent_3tuple(node)
    else:
        raise ValueError(f"Node must be 2-tuple or 3-tuple, got {len(node)}-tuple")


def _parent_2tuple(node):
    """Parent for 2-tuple nodes (k, l)."""
    k, l = node
    if l == 0:
        return None
    else:
        return int(np.ceil(k / 2)), l - 1


def _parent_3tuple(node):
    """Parent for 3-tuple nodes (k, l, node_type)."""
    k, l, node_type = node
    if l == -1:
        return None

    if node_type == 'internal':
        # Internal node's parent is the physical node at same (k, l)
        return (k, l, 'physical')
    elif node_type == 'physical':
        if l == 0:
            # Physical node at level 0, parent is root
            return (1, -1, 'physical')
        else:
            # Physical node's parent is internal node at parent position
            return (int(np.ceil(k / 2)), l - 1, 'internal')
    else:
        raise ValueError(f"node_type must be 'internal' or 'physical', got {node_type}")


def child(node, child_id=None, L=None):
    """
    Get a child node in the hierarchical tree.

    Parameters
    ----------
    node : tuple
        Either (k, l) for standard FHT or (k, l, node_type) for wavelet FHT
    child_id : int, optional
        For internal nodes: 1 for left child, 2 for right child
        For physical nodes in 3-tuple mode: not needed
    L : int, optional
        Maximum level (to check if at leaf level)

    Returns
    -------
    tuple or None
        Child node, or None if at leaf level

    Examples
    --------
    2-tuple mode (standard FHT):
    >>> child((2, 1), 1)  # Left child of node 2 at level 1
    (3, 2)
    >>> child((2, 1), 2)  # Right child
    (4, 2)

    3-tuple mode (wavelet FHT):
    >>> child((1, 0, 'internal'), 1)
    (1, 1, 'physical')
    >>> child((2, 1, 'physical'))  # Physical node's child is internal at same position
    (2, 1, 'internal')
    """
    if len(node) == 2:
        return _child_2tuple(node, child_id)
    elif len(node) == 3:
        return _child_3tuple(node, child_id)
    else:
        raise ValueError(f"Node must be 2-tuple or 3-tuple, got {len(node)}-tuple")


def _child_2tuple(node, child_id):
    """Child for 2-tuple nodes (k, l)."""
    k, l = node
    if child_id == 1:
        return 2 * k - 1, l + 1
    elif child_id == 2:
        return 2 * k, l + 1
    else:
        raise ValueError(f"child_id must be 1 or 2, got {child_id}")


def _child_3tuple(node, child_id=None):
    """Child for 3-tuple nodes (k, l, node_type)."""
    k, l, node_type = node

    if node_type == 'internal':
        # Internal node has two children (physical nodes at next level)
        if child_id == 1:
            return (2 * k - 1, l + 1, 'physical')
        elif child_id == 2:
            return (2 * k, l + 1, 'physical')
        else:
            raise ValueError(f"child_id must be 1 or 2 for internal nodes, got {child_id}")
    elif node_type == 'physical':
        # Physical node's child is internal node at same position
        if l == -1:
            # Root's child
            return (1, 0, 'physical')
        else:
            return (k, l, 'internal')
    else:
        raise ValueError(f"node_type must be 'internal' or 'physical', got {node_type}")


def parse_none_message(msg1, msg2):
    """
    Handle None message propagation in message passing.

    Used when one of two child messages is 'None' (representing a ghost point).

    Parameters
    ----------
    msg1, msg2 : str or ndarray
        Messages from children. 'None' string indicates ghost point.

    Returns
    -------
    str or ndarray
        The non-None message, or 'None' if both are None

    Raises
    ------
    ValueError
        If neither message is 'None'
    """
    if msg1 == 'None' and msg2 == 'None':
        return 'None'
    elif msg1 == 'None' and msg2 != 'None':
        return msg2
    elif msg2 == 'None' and msg1 != 'None':
        return msg1
    else:
        raise ValueError('parse_none_message should only be called when at least one msg is None')
