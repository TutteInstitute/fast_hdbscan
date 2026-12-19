"""Variable-depth KD-trees for the short 4D and 5D Borůvka leaf queries."""

from collections import namedtuple

import numba
import numpy as np

from .numba_kdtree import (
    _PARTITION_BLOCK,
    _STACK_SIZE,
    _introselect,
    _partition_blocks,
    _small_bounds,
)
from .variables import NUMBA_CACHE


# Siblings occupy consecutive slots, left child first. Parents always precede
# children so the same bottom-up reductions work on both tree layouts.
_AdaptiveTree = namedtuple(
    "_AdaptiveTree",
    "data idx_array idx_start idx_end is_leaf node_bounds children parents leaves",
)
_MIN_LEAF = 8


@numba.njit(cache=NUMBA_CACHE)
def _sliding_split(tree, node, axis, minimum):
    start, end = tree.idx_start[node], tree.idx_end[node]
    lo, hi = tree.node_bounds[0, node, axis], tree.node_bounds[1, node, axis]
    data, order = tree.data, tree.idx_array
    if lo == hi:
        # Coincident points can be bisected without changing their order.
        return (start + end) // 2

    # Split large boxes at the midpoint of the widest coordinate range.
    # Near the leaves, move the cut to the local mean so a few outliers
    # don't force repeated splits through the sparse side of a cluster.
    if end - start < 256:
        total = np.float64(0)
        for pos in range(start, end):
            total += data[order[pos], axis]
        pivot = np.float32(total / (end - start))
    else:
        pivot = np.float32((np.float64(lo) + np.float64(hi)) * 0.5)
    # The midpoint of adjacent floats can round up to the upper endpoint.
    if pivot >= hi:
        pivot = np.nextafter(hi, np.float32(-np.inf))

    i, j = start, end - 1
    if j - i >= 4 * _PARTITION_BLOCK:
        # A sentinel larger than any row ID places all ties on the left.
        i, j = _partition_blocks(data, order, axis, i, j, pivot, len(order))
    while i <= j:
        while i <= j and data[order[i], axis] <= pivot:
            i += 1
        while i <= j and data[order[j], axis] > pivot:
            j -= 1
        if i < j:
            order[i], order[j] = order[j], order[i]
            i += 1
            j -= 1

    # Slide to the nearest permitted rank, selecting only in the larger
    # partition. Original row IDs resolve ties at the new boundary.
    if i < start + minimum:
        _introselect(data, order, axis, i, end, start + minimum)
        return start + minimum
    if i > end - minimum:
        _introselect(data, order, axis, start, i, end - minimum)
        return end - minimum
    return i


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _split_node(tree, node, capacity, child_capacity):
    start, end = tree.idx_start[node], tree.idx_end[node]
    lo, hi = tree.node_bounds[0, node], tree.node_bounds[1, node]
    if tree.data.shape[1] == 4:
        _small_bounds(tree, start, end, lo, hi, 4)
    else:
        _small_bounds(tree, start, end, lo, hi, 5)
    tree.is_leaf[node] = end - start <= capacity
    if tree.is_leaf[node]:
        tree.children[node] = -1
        return
    axis = 0
    for j in range(1, tree.data.shape[1]):
        if hi[j] - lo[j] > hi[axis] - lo[axis]:
            axis = j
    # Both children must fit in the remaining traversal depth, including
    # when the data are exponentially spaced along a single axis.
    minimum = max(_MIN_LEAF, end - start - child_capacity)
    tree.children[node] = _sliding_split(tree, node, axis, minimum)


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _split_level(tree, first, stop, capacity, child_capacity):
    for node in numba.prange(first, stop):
        _split_node(tree, node, capacity, child_capacity)


def _build_adaptive_kdtree(data, capacity):
    # The compiled selection and distance kernels require writable C arrays.
    # Only the permutation is modified. Normal float32 inputs need no copy.
    data = np.require(data, dtype=np.float32, requirements=["C", "W", "A"])
    parallel = len(data) >= 16384 and numba.get_num_threads() > 1
    return _build_levels(data, capacity, parallel)


@numba.njit(cache=NUMBA_CACHE)
def _build_levels(data, capacity, parallel):
    """Build disjoint levels and fix the leaf order independently of workers."""
    n, dim = data.shape
    if dim not in (4, 5) or n == 0 or not 2 * _MIN_LEAF <= capacity <= 64:
        raise ValueError("Expected nonempty 4D or 5D data and leaf capacity 16 to 64")
    max_leaves = max(1, n // _MIN_LEAF)
    size = 2 * max_leaves - 1
    tree = _AdaptiveTree(
        data,
        np.arange(n, dtype=np.intp),
        np.empty(size, np.intp),
        np.empty(size, np.intp),
        np.empty(size, np.bool_),
        np.empty((2, size, dim), np.float32),
        np.empty(size, np.intp),
        np.empty(size, np.int32),
        np.empty(max_leaves, np.int32),
    )
    tree.idx_start[0], tree.idx_end[0], tree.parents[0] = 0, n, -1
    first, stop, depth = 0, 1, 0
    while first < stop:
        child_capacity = capacity << max(0, _STACK_SIZE - 2 - depth)
        if parallel and stop - first >= 4:
            _split_level(tree, first, stop, capacity, child_capacity)
        else:
            for node in range(first, stop):
                _split_node(tree, node, capacity, child_capacity)

        # Each worker temporarily stored a split position. Assign the next
        # level's node IDs in parent order only after all writers finish.
        used = stop
        for node in range(first, stop):
            cut = tree.children[node]
            if cut < 0:
                continue
            tree.children[node] = used
            tree.parents[used] = tree.parents[used + 1] = node
            tree.idx_start[used], tree.idx_end[used] = tree.idx_start[node], cut
            tree.idx_start[used + 1], tree.idx_end[used + 1] = cut, tree.idx_end[node]
            used += 2
        first, stop = stop, used
        depth += 1

    # Spatially adjacent leaves can be at different levels. Keep them in
    # fixed blocks for both the kNN pass and the shared component caps.
    stack = np.empty(_STACK_SIZE, np.int32)
    stack[0] = 0
    pending, count = 1, 0
    while pending:
        pending -= 1
        node = stack[pending]
        left = tree.children[node]
        if left < 0:
            tree.leaves[count] = node
            count += 1
        else:
            stack[pending], stack[pending + 1] = left + 1, left
            pending += 2

    return _AdaptiveTree(
        data,
        tree.idx_array,
        tree.idx_start[:stop],
        tree.idx_end[:stop],
        tree.is_leaf[:stop],
        np.ascontiguousarray(tree.node_bounds[:, :stop]),
        tree.children[:stop],
        tree.parents[:stop],
        tree.leaves[:count],
    )
