import sys
from collections import namedtuple

import numba
import numpy as np
from llvmlite import ir
from numba.extending import intrinsic, overload

from .variables import NUMBA_CACHE

NumbaKDTree = namedtuple(
    "NumbaKDTree",
    ["data", "idx_array", "idx_start", "idx_end", "radius", "is_leaf", "node_bounds"],
)
NodeData = namedtuple("NodeData", ["idx_start", "idx_end", "radius", "is_leaf"])

NodeDataType = numba.types.NamedTuple(
    [
        numba.types.intp[::1],
        numba.types.intp[::1],
        numba.types.float32[::1],
        numba.types.bool_[::1],
    ],
    NodeData,
)
NumbaKDTreeType = numba.types.NamedTuple(
    [
        numba.types.float32[:, ::1],
        numba.types.intp[::1],
        numba.types.intp[::1],
        numba.types.intp[::1],
        numba.types.float32[::1],
        numba.types.bool_[::1],
        numba.types.float32[:, :, ::1],
    ],
    NumbaKDTree,
)


def kdtree_to_numba(sklearn_kdtree):
    data, idx_array, node_data, node_bounds = sklearn_kdtree.get_arrays()

    if (
        hasattr(node_data, "dtype")
        and hasattr(node_data.dtype, "names")
        and node_data.dtype.names is not None
    ):
        # Structured array: access by field name (current sklearn versions)
        idx_start = np.asarray(node_data["idx_start"], dtype=np.intp)
        idx_end = np.asarray(node_data["idx_end"], dtype=np.intp)
        radius = np.asarray(node_data["radius"], dtype=np.float32)
        is_leaf = np.asarray(node_data["is_leaf"], dtype=np.bool_)
    else:
        # Named tuple or object with attributes (older sklearn versions)
        idx_start = np.asarray(node_data.idx_start, dtype=np.intp)
        idx_end = np.asarray(node_data.idx_end, dtype=np.intp)
        radius = np.asarray(node_data.radius, dtype=np.float32)
        is_leaf = np.asarray(node_data.is_leaf, dtype=np.bool_)

    return NumbaKDTree(
        data,
        idx_array,
        idx_start,
        idx_end,
        radius,
        is_leaf,
        node_bounds,
    )


@numba.njit(inline="always")
def _small_bounds(tree, start, end, lo, hi, dim):
    # Keep both extrema in registers across the indirect row loads. Literal
    # widths let LLVM remove the dimension checks from the scan.
    l0 = l1 = l2 = l3 = l4 = np.float32(np.inf)
    h0 = h1 = h2 = h3 = h4 = np.float32(-np.inf)
    for pos in range(start, end):
        row = tree.data[tree.idx_array[pos]]
        l0, h0 = min(l0, row[0]), max(h0, row[0])
        l1, h1 = min(l1, row[1]), max(h1, row[1])
        if dim >= 3:
            l2, h2 = min(l2, row[2]), max(h2, row[2])
        if dim >= 4:
            l3, h3 = min(l3, row[3]), max(h3, row[3])
        if dim >= 5:
            l4, h4 = min(l4, row[4]), max(h4, row[4])
    lo[0], hi[0] = l0, h0
    lo[1], hi[1] = l1, h1
    if dim >= 3:
        lo[2], hi[2] = l2, h2
    if dim >= 4:
        lo[3], hi[3] = l3, h3
    if dim >= 5:
        lo[4], hi[4] = l4, h4


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _scan_bounds(tree, start, end, lo, hi):
    for j in range(tree.data.shape[1]):
        lo[j] = np.inf
        hi[j] = -np.inf
    for pos in range(start, end):
        row = tree.data[tree.idx_array[pos]]
        for j in range(tree.data.shape[1]):
            lo[j] = min(lo[j], row[j])
            hi[j] = max(hi[j], row[j])


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _build_node(tree, node):
    start = tree.idx_start[node]
    end = tree.idx_end[node]
    lo = tree.node_bounds[0, node]
    hi = tree.node_bounds[1, node]
    dim = tree.data.shape[1]
    if dim == 2:
        _small_bounds(tree, start, end, lo, hi, 2)
    elif dim == 3:
        _small_bounds(tree, start, end, lo, hi, 3)
    elif dim == 4:
        _small_bounds(tree, start, end, lo, hi, 4)
    elif dim == 5:
        _small_bounds(tree, start, end, lo, hi, 5)
    else:
        _scan_bounds(tree, start, end, lo, hi)

    # The widest axis is available from the bounds. Avoid a second scan
    # of the points in every internal node.
    radius = np.float32(0)
    max_spread = np.float32(0)
    axis = 0
    for j in range(tree.data.shape[1]):
        spread = hi[j] - lo[j]
        if spread > max_spread:
            axis = j
            max_spread = spread
        radius += (np.float32(0.5) * spread) ** 2
    tree.radius[node] = np.sqrt(radius)

    left = 2 * node + 1
    tree.is_leaf[node] = left >= len(tree.is_leaf)
    if not tree.is_leaf[node]:
        mid = (start + end) // 2
        _introselect(tree.data, tree.idx_array, axis, start, end, mid)
        tree.idx_start[left], tree.idx_end[left] = start, mid
        tree.idx_start[left + 1], tree.idx_end[left + 1] = mid, end


@numba.njit(cache=NUMBA_CACHE)
def _build_serial(tree):
    for node in range(len(tree.is_leaf)):
        _build_node(tree, node)


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _build_parallel(tree, n_levels):
    # Siblings partition disjoint ranges. Each level must finish before
    # its children can read the new ranges.
    _build_node(tree, 0)
    for level in range(1, n_levels):
        first = (1 << level) - 1
        for node in numba.prange(first, 2 * first + 1):
            _build_node(tree, node)


@numba.njit(
    "int8(float32[:,::1], intp, intp, intp)",
    fastmath=True,
    cache=NUMBA_CACHE,
    locals={
        "val1": numba.types.float32,
        "val2": numba.types.float32,
    },
)
def _compare_indices(data, axis, idx1, idx2):
    val1 = data[idx1, axis]
    val2 = data[idx2, axis]

    if val1 < val2:
        return -1
    elif val1 > val2:
        return 1
    else:
        # Break ties using original index values (like sklearn)
        if idx1 < idx2:
            return -1
        elif idx1 > idx2:
            return 1
        else:
            return 0


@numba.njit(
    "void(float32[:,::1], intp[::1], intp, intp, intp)",
    fastmath=True,
    cache=NUMBA_CACHE,
    locals={
        "i": numba.types.intp,
        "key_idx": numba.types.intp,
        "j": numba.types.intp,
    },
)
def _insertion_sort_indices(data, idx_array, axis, left, right):
    for i in range(left + 1, right):
        key_idx = idx_array[i]
        j = i - 1

        while j >= left and _compare_indices(data, axis, idx_array[j], key_idx) > 0:
            idx_array[j + 1] = idx_array[j]
            j -= 1

        idx_array[j + 1] = key_idx


@numba.njit(
    "void(float32[:,::1], intp[::1], intp, intp, intp, intp)",
    fastmath=True,
    cache=NUMBA_CACHE,
    locals={
        "root": numba.types.intp,
        "child": numba.types.intp,
        "swap": numba.types.intp,
    },
)
def _sift_down_indices(data, idx_array, axis, offset, start, end):
    root = start

    while root * 2 + 1 < end:
        child = root * 2 + 1
        swap = root

        if (
            _compare_indices(
                data, axis, idx_array[offset + swap], idx_array[offset + child]
            )
            < 0
        ):
            swap = child

        if (
            child + 1 < end
            and _compare_indices(
                data, axis, idx_array[offset + swap], idx_array[offset + child + 1]
            )
            < 0
        ):
            swap = child + 1

        if swap == root:
            return

        idx_array[offset + root], idx_array[offset + swap] = (
            idx_array[offset + swap],
            idx_array[offset + root],
        )
        root = swap


@numba.njit(
    "void(float32[:,::1], intp[::1], intp, intp, intp)",
    cache=NUMBA_CACHE,
    locals={
        "size": numba.types.intp,
        "i": numba.types.intp,
    },
)
def _heapsort_indices(data, idx_array, axis, left, right):
    size = right - left

    # Build heap
    for i in range(size // 2 - 1, -1, -1):
        _sift_down_indices(data, idx_array, axis, left, i, size)

    # Extract elements
    for i in range(size - 1, 0, -1):
        idx_array[left], idx_array[left + i] = idx_array[left + i], idx_array[left]
        _sift_down_indices(data, idx_array, axis, left, 0, i)


@numba.njit(
    "intp(float32[:,::1], intp[::1], intp, intp, intp)",
    fastmath=True,
    cache=NUMBA_CACHE,
    locals={
        "mid": numba.types.intp,
        "idx_left": numba.types.intp,
        "idx_mid": numba.types.intp,
        "idx_right": numba.types.intp,
    },
)
def _median_of_three_pivot(data, idx_array, axis, left, right):
    mid = (left + right - 1) // 2

    idx_left = idx_array[left]
    idx_mid = idx_array[mid]
    idx_right = idx_array[right - 1]

    # Sort the three candidates
    if _compare_indices(data, axis, idx_left, idx_mid) > 0:
        idx_array[left], idx_array[mid] = idx_array[mid], idx_array[left]
        idx_left, idx_mid = idx_mid, idx_left

    if _compare_indices(data, axis, idx_mid, idx_right) > 0:
        idx_array[mid], idx_array[right - 1] = idx_array[right - 1], idx_array[mid]
        idx_mid, idx_right = idx_right, idx_mid

        if _compare_indices(data, axis, idx_left, idx_mid) > 0:
            idx_array[left], idx_array[mid] = idx_array[mid], idx_array[left]

    return mid


_PARTITION_BLOCK = 32


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _partition_blocks(data, order, axis, i, j, pivot, pivot_idx):
    # Collect misplaced positions in scan order. Incrementing a count by
    # the comparison result avoids an unpredictable branch on each point.
    left = np.empty(_PARTITION_BLOCK, np.intp)
    right = np.empty(_PARTITION_BLOCK, np.intp)
    n_left = n_right = used_left = used_right = 0
    while j - i >= 2 * _PARTITION_BLOCK:
        if used_left == n_left:
            used_left = n_left = 0
            for pos in range(i, i + _PARTITION_BLOCK):
                idx = order[pos]
                x = data[idx, axis]
                left[n_left] = pos
                n_left += (x > pivot) | ((x == pivot) & (idx >= pivot_idx))
            i += _PARTITION_BLOCK
        if used_right == n_right:
            used_right = n_right = 0
            for pos in range(j, j - _PARTITION_BLOCK, -1):
                idx = order[pos]
                x = data[idx, axis]
                right[n_right] = pos
                n_right += (x < pivot) | ((x == pivot) & (idx < pivot_idx))
            j -= _PARTITION_BLOCK

        count = min(n_left - used_left, n_right - used_right)
        for k in range(count):
            a, b = left[used_left + k], right[used_right + k]
            order[a], order[b] = order[b], order[a]
        used_left += count
        used_right += count

    # Resume at the first unmatched position, if any. This reproduces
    # the scalar partition's swaps, including the order within each leaf.
    if used_left < n_left:
        i = left[used_left]
    if used_right < n_right:
        j = right[used_right]
    return i, j


@numba.njit(
    "intp(float32[:,::1], intp[::1], intp, intp, intp, intp)",
    fastmath=True,
    cache=NUMBA_CACHE,
    locals={
        "pivot_value": numba.types.float32,
        "pivot_original_idx": numba.types.intp,
        "i": numba.types.intp,
        "j": numba.types.intp,
    },
)
def _partition_indices(data, idx_array, axis, left, right, pivot_idx):
    # Move pivot to end
    idx_array[pivot_idx], idx_array[right - 1] = (
        idx_array[right - 1],
        idx_array[pivot_idx],
    )
    pivot_value = data[idx_array[right - 1], axis]
    pivot_original_idx = idx_array[right - 1]

    i = left
    j = right - 2
    if j - i >= 4 * _PARTITION_BLOCK:
        i, j = _partition_blocks(
            data, idx_array, axis, i, j, pivot_value, pivot_original_idx
        )

    while True:
        # Find element from left that should be on right
        while (
            i <= j
            and _compare_indices(data, axis, idx_array[i], pivot_original_idx) < 0
        ):
            i += 1

        # Find element from right that should be on left
        while (
            i <= j
            and _compare_indices(data, axis, idx_array[j], pivot_original_idx) >= 0
        ):
            j -= 1

        if i >= j:
            break

        # Swap elements
        idx_array[i], idx_array[j] = idx_array[j], idx_array[i]
        i += 1
        j -= 1

    # Move pivot to final position
    idx_array[i], idx_array[right - 1] = idx_array[right - 1], idx_array[i]
    return i


@numba.njit(
    "void(float32[:,::1], intp[::1], intp, intp, intp, intp, intp)",
    cache=NUMBA_CACHE,
    locals={
        "pivot_idx": numba.types.intp,
        "pivot_pos": numba.types.intp,
    },
)
def _introselect_impl(data, idx_array, axis, left, right, nth, depth_limit):
    while right - left > 16:
        if depth_limit == 0:
            # Fall back to heapsort when recursion gets too deep
            _heapsort_indices(data, idx_array, axis, left, right)
            return

        depth_limit -= 1

        # Choose pivot using median-of-three
        pivot_idx = _median_of_three_pivot(data, idx_array, axis, left, right)

        # Partition around pivot
        pivot_pos = _partition_indices(data, idx_array, axis, left, right, pivot_idx)

        # Recurse on the appropriate side
        if nth < pivot_pos:
            right = pivot_pos
        elif nth > pivot_pos:
            left = pivot_pos + 1
        else:
            # Found the nth element
            return

    # Use insertion sort for small subarrays
    _insertion_sort_indices(data, idx_array, axis, left, right)


@numba.njit(
    "void(float32[:,::1], intp[::1], intp, intp, intp, intp)",
    cache=NUMBA_CACHE,
    locals={
        "size": numba.types.intp,
        "max_depth": numba.types.intp,
    },
)
def _introselect(data, idx_array, axis, left, right, nth):
    size = right - left

    # Use heapsort for small arrays or when recursion depth is too high
    if size <= 16:
        _insertion_sort_indices(data, idx_array, axis, left, right)
        return

    # Calculate maximum recursion depth (2 * log2(size))
    max_depth = 2 * int(np.log2(size))
    _introselect_impl(data, idx_array, axis, left, right, nth, max_depth)


def build_kdtree(data, leaf_size=40):
    data = data.astype(np.float32, order="C")

    if leaf_size < 1:
        raise ValueError("leaf_size must be greater than or equal to 1")
    tree, n_levels = _allocate_kdtree(data, leaf_size)
    if len(data) >= 16384 and numba.get_num_threads() > 1:
        _build_parallel(tree, n_levels)
    else:
        _build_serial(tree)
    return tree


@numba.njit(cache=NUMBA_CACHE)
def _allocate_kdtree(data, leaf_size):
    n_samples = data.shape[0]
    n_features = data.shape[1]

    # determine number of levels in the tree, and from this
    # the number of nodes in the tree.  This results in leaf nodes
    # with numbers of points between leaf_size and 2 * leaf_size
    n_levels = int(np.log2(max(1, (n_samples - 1) / leaf_size)) + 1)
    n_nodes = np.int32((2**n_levels) - 1)

    # allocate arrays for storage
    idx_array = np.arange(n_samples, dtype=np.intp)
    idx_start_array = np.zeros(n_nodes, dtype=np.intp)
    idx_end_array = np.zeros(n_nodes, dtype=np.intp)
    radius_array = np.zeros(n_nodes, dtype=np.float32)
    is_leaf_array = np.zeros(n_nodes, dtype=np.bool_)
    node_bounds = np.zeros((2, n_nodes, n_features), dtype=np.float32)

    idx_end_array[0] = n_samples
    tree = NumbaKDTree(
        data,
        idx_array,
        idx_start_array,
        idx_end_array,
        radius_array,
        is_leaf_array,
        node_bounds,
    )
    return tree, n_levels


@numba.njit(cache=NUMBA_CACHE)
def _build_kdtree(data, leaf_size):
    tree, _ = _allocate_kdtree(data, leaf_size)
    _build_serial(tree)
    return tree


# With Numba 0.56 a fresh compilation can reassociate this reduction
# differently in the projection and tree kernels. A rounding difference
# larger than one ULP can exclude the edge that supplied a search cap.
@numba.njit(
    [
        "f4(f4[::1],f4[::1])",
        "f8(f8[::1],f8[::1])",
        "f8(f4[::1],f8[::1])",
    ],
    fastmath=numba.version_info[:2] > (0, 56),
    locals={
        "dim": numba.types.intp,
        "i": numba.types.intp,
        "diff": numba.types.float32,
        "result": numba.types.float32,
    },
    cache=NUMBA_CACHE,
)
def rdist(x, y):
    result = 0.0
    dim = x.shape[0]
    for i in range(dim):
        diff = x[i] - y[i]
        result += diff * diff

    return result


@numba.njit(
    [
        "f4(f4[::1],f4[::1],f4[::1])",
        "f4(f8[::1],f8[::1],f4[::1])",
        "f4(f8[::1],f8[::1],f8[::1])",
    ],
    fastmath=True,
    locals={
        "dim": numba.types.intp,
        "i": numba.types.intp,
        "d_lo": numba.types.float32,
        "d_hi": numba.types.float32,
        "d": numba.types.float32,
        "result": numba.types.float32,
    },
    cache=NUMBA_CACHE,
)
def point_to_node_lower_bound_rdist(upper, lower, pt):
    result = 0.0
    dim = pt.shape[0]
    for i in range(dim):
        d_lo = upper[i] - pt[i] if upper[i] > pt[i] else 0.0
        d_hi = pt[i] - lower[i] if pt[i] > lower[i] else 0.0
        d = d_lo + d_hi
        result += d * d

    return result


@numba.njit(
    [
        "i4(f4[::1],i4[::1],f4,i4)",
        "i4(f8[::1],i4[::1],f8,i4)",
    ],
    fastmath=True,
    locals={
        "size": numba.types.intp,
        "i": numba.types.intp,
        "ic1": numba.types.intp,
        "ic2": numba.types.intp,
        "i_swap": numba.types.intp,
    },
    cache=NUMBA_CACHE,
)
def simple_heap_push(priorities, indices, p, n):
    if p >= priorities[0]:
        return 0

    size = priorities.shape[0]

    # insert val at position zero
    priorities[0] = p
    indices[0] = n

    # descend the heap, swapping values until the max heap criterion is met
    i = 0
    while True:
        ic1 = 2 * i + 1
        ic2 = ic1 + 1

        if ic1 >= size:
            break
        elif ic2 >= size:
            if priorities[ic1] > p:
                i_swap = ic1
            else:
                break
        elif priorities[ic1] >= priorities[ic2]:
            if p < priorities[ic1]:
                i_swap = ic1
            else:
                break
        else:
            if p < priorities[ic2]:
                i_swap = ic2
            else:
                break

        priorities[i] = priorities[i_swap]
        indices[i] = indices[i_swap]

        i = i_swap

    priorities[i] = p
    indices[i] = n

    return 1


@numba.njit(
    fastmath=True,
    cache=NUMBA_CACHE,
    locals={
        "left_child": numba.types.intp,
        "right_child": numba.types.intp,
        "swap": numba.types.intp,
    },
)
def siftdown(heap1, heap2, elt):
    while elt * 2 + 1 < heap1.shape[0]:
        left_child = elt * 2 + 1
        right_child = left_child + 1
        swap = elt

        if heap1[swap] < heap1[left_child]:
            swap = left_child

        if right_child < heap1.shape[0] and heap1[swap] < heap1[right_child]:
            swap = right_child

        if swap == elt:
            break
        else:
            heap1[elt], heap1[swap] = heap1[swap], heap1[elt]
            heap2[elt], heap2[swap] = heap2[swap], heap2[elt]
            elt = swap


@numba.njit(inline="always")
def _deheap_sort_row(distances, indices):
    for j in range(len(indices) - 1, 0, -1):
        indices[0], indices[j] = indices[j], indices[0]
        distances[0], distances[j] = distances[j], distances[0]
        siftdown(distances[:j], indices[:j], 0)


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def deheap_sort(distances, indices):
    for i in numba.prange(indices.shape[0]):
        _deheap_sort_row(distances[i], indices[i])
    return distances, indices


# Depth-first search needs at most one pending sibling per level. The
# adaptive builder also enforces this limit on unbalanced paths.
_STACK_SIZE = 32
_SORTED_QUERY_WIDTH = 32

# Self queries use sorted insertion through 64 neighbors plus the point
# itself. Wider requests retain the general heap-based query.
_SELF_QUERY_WIDTH = 65


# Resolve these layout choices from the named tuple type. This also works
# on Numba 0.56, which cannot compile hasattr in nopython mode.
def _is_adaptive(tree):
    return hasattr(tree, "leaves")


@overload(_is_adaptive)
def _is_adaptive_overload(tree):
    adaptive = "leaves" in tree.fields
    return lambda tree: adaptive


def _left_child(tree, node):
    return tree.children[node] if _is_adaptive(tree) else 2 * node + 1


@overload(_left_child, inline="always")
def _left_child_overload(tree, node):
    if "children" in tree.fields:
        return lambda tree, node: tree.children[node]
    return lambda tree, node: 2 * node + 1


def _parent(tree, node):
    return tree.parents[node] if _is_adaptive(tree) else (node - 1) // 2


@overload(_parent, inline="always")
def _parent_overload(tree, node):
    if "parents" in tree.fields:
        return lambda tree, node: tree.parents[node]
    return lambda tree, node: (node - 1) // 2


def _leaf_at(tree, rank):
    """Translate a position in spatial order to its node index."""
    if _is_adaptive(tree):
        return tree.leaves[rank]
    return len(tree.is_leaf) // 2 + np.intp(rank)


@overload(_leaf_at, inline="always")
def _leaf_at_overload(tree, rank):
    if "leaves" in tree.fields:
        return lambda tree, rank: tree.leaves[rank]
    return lambda tree, rank: len(tree.is_leaf) // 2 + np.intp(rank)


@numba.njit(inline="always")
def _short_box_distance(lo, hi, point, dim):
    distance = np.float32(0)
    for axis in range(dim):
        gap = max(np.float32(0), lo[axis] - point[axis], point[axis] - hi[axis])
        distance += gap * gap
    return distance


# Numba 0.56 deep-copies the IR at every level of nested inlining. Break
# up the traversal on that release to bound compiler time and memory.
_QUERY_INLINE = "never" if numba.version_info[:2] <= (0, 56) else "always"


@numba.njit(inline=_QUERY_INLINE, cache=NUMBA_CACHE)
def _node_distance(tree, node, point, leaf_query):
    lo = tree.node_bounds[0, node]
    hi = tree.node_bounds[1, node]
    # Match the constant-width distance loops in the packed leaf scan.
    if leaf_query:
        if point.size == 2:
            return _short_box_distance(lo, hi, point, 2)
        if point.size == 3:
            return _short_box_distance(lo, hi, point, 3)
    return point_to_node_lower_bound_rdist(lo, hi, point)


@numba.njit(inline="always", cache=NUMBA_CACHE)
def _descend(tree, node, point, limit, stack, bounds, size, leaf_query=False):
    left = _left_child(tree, node)
    right = left + 1
    dl = _node_distance(tree, left, point, leaf_query)
    dr = _node_distance(tree, right, point, leaf_query)
    if dl > dr:
        left, right = right, left
        dl, dr = dr, dl
    # Recheck the farther child against the tightened limit on pop.
    if dr < limit:
        stack[size], bounds[size] = right, dr
        size += 1
    # The nearer child can be visited directly without a stack round trip.
    return (left if dl < limit else -1), size


@numba.njit(inline="always", cache=NUMBA_CACHE)
def _insert_neighbor(distances, indices, d, j):
    pos = len(distances) - 1
    while pos > 0 and d < distances[pos - 1]:
        distances[pos] = distances[pos - 1]
        indices[pos] = indices[pos - 1]
        pos -= 1
    distances[pos] = d
    indices[pos] = j


_SHORT_LIST_SIZE = 16


@intrinsic
def _insert_short(typingctx, distances, indices, d, j):
    """Stable insertion into a full, private 16-slot distance/ID buffer."""
    if (
        distances.dtype != numba.float32
        or indices.dtype != numba.int32
        or distances.layout != "C"
        or indices.layout != "C"
        or d != numba.float32
    ):
        return None

    def codegen(context, builder, sig, args):
        n = _SHORT_LIST_SIZE
        i32 = ir.IntType(32)
        lanes = ir.VectorType(i32, n)

        def pointer(k, dtype):
            array = context.make_array(sig.args[k])(context, builder, args[k])
            return builder.bitcast(array.data, ir.VectorType(dtype, n).as_pointer())

        def broadcast(value):
            undef = ir.Constant(ir.VectorType(value.type, n), ir.Undefined)
            first = builder.insert_element(undef, value, i32(0))
            return builder.shuffle_vector(first, undef, ir.Constant(lanes, [0] * n))

        dp = pointer(0, ir.FloatType())
        ip = pointer(1, i32)
        old_d = builder.load(dp, align=4)
        old_i = builder.load(ip, align=4)
        new_d = broadcast(args[2])
        new_i = broadcast(context.cast(builder, args[3], sig.args[3], numba.int32))

        # Each slot keeps its value, takes the new pair, or shifts its
        # predecessor right. Strict comparisons leave equal keys in order.
        order = ir.Constant(lanes, [n] + list(range(n - 1)))
        prev_d = builder.shuffle_vector(old_d, new_d, order)
        prev_i = builder.shuffle_vector(old_i, new_i, order)
        change = builder.fcmp_ordered("<", new_d, old_d)
        shift = builder.fcmp_ordered("<", new_d, prev_d)
        for ptr, old, prev, new in (
            (dp, old_d, prev_d, new_d),
            (ip, old_i, prev_i, new_i),
        ):
            value = builder.select(shift, prev, new)
            builder.store(builder.select(change, value, old), ptr, align=4)
        return context.get_dummy_value()

    return numba.types.void(distances, indices, d, j), codegen


@numba.njit(inline="always", fastmath=True)
def _leaf_distances(data, point, start, end, scratch, dim):
    # Keep this loop independent of the branchy sorted-list updates. Constant
    # widths let LLVM unroll the inner loop and vectorize across points.
    for pos in range(start, end):
        d = np.float32(0)
        for axis in range(dim):
            delta = point[axis] - data[pos, axis]
            d += delta * delta
        scratch[pos - start] = d


@intrinsic
def _mask_eight(typingctx, packed, point, start, bound, columns):
    """Screen eight 4D rows or eight positions in each of five columns."""
    by_axis = isinstance(columns, numba.types.Array)
    source = columns if by_axis else packed
    if (
        source.dtype != numba.float32
        or point.dtype != numba.float32
        or source.layout != "C"
        or point.layout != "C"
        or bound != numba.float32
    ):
        return None

    def codegen(context, builder, sig, args):
        src = 4 if by_axis else 0
        values = context.make_array(sig.args[src])(context, builder, args[src])
        query = context.make_array(sig.args[1])(context, builder, args[1])
        f32, i32 = ir.FloatType(), ir.IntType(32)
        vector = ir.VectorType(f32, 8)
        lanes = ir.VectorType(i32, 8)

        def broadcast(value):
            undef = ir.Constant(vector, ir.Undefined)
            first = builder.insert_element(undef, value, i32(0))
            return builder.shuffle_vector(first, undef, ir.Constant(lanes, [0] * 8))

        # LLVM chooses the native vector width. Four interleaved coordinates
        # shuffle cheaply. For five, load a contiguous vector per coordinate.
        if by_axis:
            length = builder.extract_value(values.shape, 1)
        else:
            offset = builder.mul(args[2], args[2].type(4))
            ptr = builder.gep(values.data, [offset])
            block = ir.VectorType(f32, 32)
            data = builder.load(builder.bitcast(ptr, block.as_pointer()), align=4)
        total = ir.Constant(vector, None)
        for axis in range(5 if by_axis else 4):
            if by_axis:
                offset = builder.add(args[2], builder.mul(length, length.type(axis)))
                ptr = builder.gep(values.data, [offset])
                coords = builder.load(
                    builder.bitcast(ptr, vector.as_pointer()), align=4
                )
            else:
                order = ir.Constant(lanes, list(range(axis, 32, 4)))
                coords = builder.shuffle_vector(data, data, order)
            x = builder.load(builder.gep(query.data, [i32(axis)]))
            diff = builder.fsub(broadcast(x), coords)
            term = builder.fmul(diff, diff, flags=("contract",))
            total = builder.fadd(total, term, flags=("contract",))
        hits = builder.fcmp_ordered("<=", total, broadcast(args[3]))
        if sys.byteorder == "big":
            reverse = ir.Constant(lanes, list(range(7, -1, -1)))
            hits = builder.shuffle_vector(hits, hits, reverse)
        return builder.zext(builder.bitcast(hits, ir.IntType(8)), ir.IntType(64))

    return numba.types.uint64(packed, point, start, bound, columns), codegen


@intrinsic
def _first_set_bit(typingctx, bits):
    """Index of the lowest set bit in a nonzero uint64."""

    def codegen(context, builder, sig, args):
        return builder.cttz(args[0], ir.IntType(1)(1))

    return numba.types.int64(bits), codegen


@numba.njit(inline=_QUERY_INLINE, fastmath=True, cache=NUMBA_CACHE)
def _screen_leaf(
    packed, point, start, end, distances, indices, limit, dim, columns=None
):
    # Constant-width arithmetic can be reassociated. Use it only to reject
    # candidates, with slack for both reductions of at most five squared
    # terms and a floor for underflow. Only rdist may accept a neighbor.
    scale = np.float32(1 + 32 * np.finfo(np.float32).eps)
    floor = np.float32(32 * np.finfo(np.float32).tiny)
    bound = limit * scale + floor
    if (
        not numba.config.DISABLE_JIT
        and (dim == 4 or columns is not None)
        and 8 <= end - start <= 64
    ):
        # A single mask covers this leaf. Overlap the last group with the
        # previous one to stay inside the leaf, combining duplicate bits.
        bits = np.uint64(0)
        pos = start
        while pos < end - 8:
            group = _mask_eight(packed, point, pos, bound, columns)
            bits |= group << np.uint64(pos - start)
            pos += 8
        tail = _mask_eight(packed, point, end - 8, bound, columns)
        bits |= tail << np.uint64(end - 8 - start)
        # The radius can only shrink. Recheck survivors in packed order so
        # equal distances have the same priority as in the scalar search.
        while bits:
            pos = start + _first_set_bit(bits)
            bits &= bits - np.uint64(1)
            d = rdist(point, packed[pos])
            if d < limit:
                _insert_neighbor(distances, indices, d, pos)
                limit = distances[-1]
        return limit
    for pos in range(start, end):
        estimate = np.float32(0)
        for axis in range(dim):
            delta = point[axis] - packed[pos, axis]
            estimate += delta * delta
        if estimate <= bound:
            d = rdist(point, packed[pos])
            if d < limit:
                _insert_neighbor(distances, indices, d, pos)
                limit = distances[-1]
                # Tighten the screen immediately, without a second leaf scan.
                bound = limit * scale + floor
    return limit


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _query_point(
    tree,
    point,
    distances,
    indices,
    stack,
    bounds,
    packed=None,
    scratch=None,
    home=None,
    columns=None,
    sample_weights=None,
):
    return _query_point_impl(
        tree,
        point,
        distances,
        indices,
        stack,
        bounds,
        packed,
        scratch,
        home,
        columns,
        None,
        sample_weights,
    )


@numba.njit(inline=_QUERY_INLINE, fastmath=True, cache=NUMBA_CACHE)
def _query_point_impl(
    tree,
    point,
    distances,
    indices,
    stack,
    bounds,
    packed,
    scratch,
    home,
    columns,
    width,
    sample_weights=None,
):
    # Sorted insertion keeps small neighbor lists in order. Larger k
    # needs logarithmic updates to avoid quadratic work per query.
    small = packed is not None or len(distances) <= _SORTED_QUERY_WIDTH
    worst = len(distances) - 1 if small else 0
    if width is not None:
        # The SIMD list is padded. Only its requested prefix sets the radius.
        worst = width - 1
    limit = distances[worst]
    visited = 0
    size = 0
    ancestor = 0 if home is None else home
    node = ancestor
    while True:
        if tree.is_leaf[node]:
            start = tree.idx_start[node]
            end = tree.idx_end[node]
            visited += end - start
            if packed is not None:
                dim = packed.shape[1]
                if home is not None and home and node == home:
                    # The caller has already filled this row of the symmetric
                    # tile. Consume it in the same order as a regular scan.
                    pass
                elif (
                    width is None
                    and home is not None
                    and (
                        # Adaptive trees serve only the short 4D and 5D scans.
                        _is_adaptive(tree)
                        or (dim == 4 and len(distances) <= 10)
                        or (dim == 5 and len(distances) <= 16)
                    )
                ):
                    if dim == 4:
                        limit = _screen_leaf(
                            packed, point, start, end, distances, indices, limit, 4
                        )
                    else:
                        limit = _screen_leaf(
                            packed,
                            point,
                            start,
                            end,
                            distances,
                            indices,
                            limit,
                            5,
                            columns,
                        )
                    # The screen has already inserted all qualifying points.
                    end = start
                elif dim == 2:
                    _leaf_distances(packed, point, start, end, scratch, 2)
                elif dim == 3:
                    _leaf_distances(packed, point, start, end, scratch, 3)
                else:
                    # Keep the same reduction order as the outgoing-edge
                    # search for wider vectors, including near-ties in 5D.
                    for pos in range(start, end):
                        scratch[pos - start] = rdist(point, packed[pos])
                for pos in range(start, end):
                    d = scratch[pos - start]
                    if d < limit:
                        if width is not None:
                            _insert_short(distances, indices, d, pos)
                        else:
                            _insert_neighbor(distances, indices, d, pos)
                        limit = distances[worst]
            else:
                for pos in range(start, end):
                    j = tree.idx_array[pos]
                    if sample_weights is not None and sample_weights[j] == 0:
                        continue
                    d = rdist(point, tree.data[j])
                    if d < limit:
                        if small:
                            _insert_neighbor(distances, indices, d, j)
                        else:
                            simple_heap_push(distances, indices, d, j)
                        limit = distances[worst]
        else:
            node, size = _descend(
                tree, node, point, limit, stack, bounds, size, home is not None
            )
            if node >= 0:
                continue
        while size:
            size -= 1
            if bounds[size] < limit:
                node = stack[size]
                break
        else:
            # The containing branch is already exhausted. Climb until a
            # sibling can improve the current radius, then descend normally.
            while ancestor:
                sibling = ancestor - 1 if ancestor % 2 == 0 else ancestor + 1
                ancestor = _parent(tree, ancestor)
                if _node_distance(tree, sibling, point, True) < limit:
                    node = sibling
                    break
            else:
                return visited


@numba.njit(inline="always")
def _packed_row(
    tree, packed, pos, distances, indices, stack, bounds, scratch, home, columns=None
):
    row = tree.idx_array[pos]
    distances[row, :] = np.inf
    indices[row, :] = -1
    _query_point(
        tree,
        packed[pos],
        distances[row],
        indices[row],
        stack,
        bounds,
        packed,
        scratch,
        home,
        columns,
    )
    for col in range(indices.shape[1]):
        idx = indices[row, col]
        if idx >= 0:
            indices[row, col] = tree.idx_array[idx]


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _packed_self_query(tree, k):
    # Store the coordinates in leaf order for this pass only. Map the few
    # retained IDs back to input order instead of gathering every candidate.
    packed = tree.data[tree.idx_array]
    n = len(packed)
    distances = np.empty((n, k), dtype=np.float32)
    indices = np.empty((n, k), dtype=np.int32)
    n_leaves = (len(tree.is_leaf) + 1) // 2
    max_size = 0
    for rank in range(n_leaves):
        leaf = _leaf_at(tree, rank)
        max_size = max(max_size, tree.idx_end[leaf] - tree.idx_start[leaf])
    for rank in numba.prange(n_leaves):
        leaf = _leaf_at(tree, rank)
        stack = np.empty(_STACK_SIZE, np.int32)
        bounds = np.empty(_STACK_SIZE, np.float32)
        scratch = np.empty(max_size, np.float32)
        for pos in range(tree.idx_start[leaf], tree.idx_end[leaf]):
            _packed_row(
                tree, packed, pos, distances, indices, stack, bounds, scratch, None
            )
    return distances, indices


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def parallel_tree_query(tree, data, k=10, output_rdist=False):
    distances = np.full((data.shape[0], k), np.inf, dtype=np.float32)
    indices = np.full((data.shape[0], k), -1, dtype=np.int32)
    # For self queries, consecutive points access nearby subtrees. The
    # permutation only changes scheduling, never the row IDs in the result.
    for pos in numba.prange(data.shape[0]):
        i = (
            tree.idx_array[pos]
            if data.shape[0] == tree.data.shape[0]
            else np.int64(pos)
        )
        stack = np.empty(_STACK_SIZE, dtype=np.int32)
        bounds = np.empty(_STACK_SIZE, dtype=np.float32)
        _query_point(tree, data[i], distances[i], indices[i], stack, bounds)

    if not output_rdist:
        distances = np.sqrt(distances)
    if k > _SORTED_QUERY_WIDTH:
        return deheap_sort(distances, indices)
    return distances, indices


_PACKED_QUERY = 0
_PRUNED_QUERY = 1
_SYMMETRIC_QUERY = 2


@numba.njit(cache=NUMBA_CACHE)
def _self_query_mode(tree, k):
    """Choose a kernel by the amount of work left after KD-tree pruning."""
    n, dim = tree.data.shape
    if n < 2048 or dim < 8 or dim > 30 or k > _SELF_QUERY_WIDTH:
        return _PACKED_QUERY

    # Keep dot products and the norm arithmetic far from float32 overflow.
    max_coord = np.float64(0)
    for axis in range(dim):
        max_coord = max(
            max_coord,
            abs(tree.node_bounds[0, 0, axis]),
            abs(tree.node_bounds[1, 0, axis]),
        )
    if max_coord * max_coord * dim > np.finfo(np.float32).max / 8:
        return _PACKED_QUERY

    # Stratify across the KD permutation for deterministic coverage of
    # clusters. Probe work affects dispatch only, never the neighbor sets.
    probes = 16
    visits = 0
    distances = np.empty(k, np.float32)
    indices = np.empty(k, np.int32)
    stack = np.empty(_STACK_SIZE, np.int32)
    bounds = np.empty(_STACK_SIZE, np.float32)
    for q in range(probes):
        i = tree.idx_array[(2 * q + 1) * n // (2 * probes)]
        distances[:] = np.inf
        visits += _query_point(tree, tree.data[i], distances, indices, stack, bounds)
        # A zero radius can be a small group of duplicates, even when the
        # tree scans nearly every point for the rest of the data.
        radius = distances[-1] if k <= 32 else distances[0]
        if radius == 0:
            continue
        # Large common offsets make norm-based screening ineffective.
        # Compare the sampled radius against the scale of its error bound.
        norm = 0.0
        for axis in range(dim):
            x = np.float64(tree.data[i, axis])
            norm += x * x
        if radius <= 16 * (dim + 2) * np.finfo(np.float32).eps * norm:
            return _PACKED_QUERY
    # A dense search benefits from using each dot product in both
    # directions. At intermediate densities, batch only the queries that
    # reach each subtree. Packing those batches needs enough leaf work to
    # pay off, particularly for wider lists with more sorted insertions.
    cutoff = min(0.95, 0.27 + 25.0 * k / n)
    if visits >= cutoff * probes * n:
        return _SYMMETRIC_QUERY
    # A custom tree may stop before the level needed to bound tile sizes.
    leaves = (len(tree.is_leaf) + 1) // 2
    if leaves * 256 >= n and visits >= probes * (512 + 16 * k):
        return _PRUNED_QUERY
    return _PACKED_QUERY


@numba.njit(cache=NUMBA_CACHE)
def _screen_block(
    points, norms, dots, order, distances, indices, queries, start, reverse=None
):
    """Reject a pair only if it cannot improve either requested direction.

    Coordinates and reverse bounds use KD order. Neighbor lists use input
    rows and store KD positions until the final conversion. A reverse bound
    is half the current squared radius minus the deflated half-norm.
    """
    half = np.float32(0.5)
    for row in range(dots.shape[0]):
        i = queries[row]
        ds = distances[order[i]]
        js = indices[order[i]]
        bound = half * ds[-1] - norms[i]
        for col in range(0, dots.shape[1], 16):
            # Test a group with no loop-carried updates to the neighbor list.
            # Most groups contain no possible improvement at small k.
            if col + 16 <= dots.shape[1]:
                possible = False
                for offset in range(16):
                    v = col + offset
                    possible |= norms[start + v] - dots[row, v] <= bound
                    if reverse is not None:
                        possible |= norms[i] - dots[row, v] <= reverse[start + v]
                if not possible:
                    continue
            for v in range(col, min(col + 16, dots.shape[1])):
                j = start + v
                check = norms[j] - dots[row, v] <= bound
                if reverse is not None:
                    check |= norms[i] - dots[row, v] <= reverse[j]
                if check:
                    # Dot products can lose precision through cancellation.
                    # Compare and store only the ordinary squared distance.
                    d = rdist(points[i], points[j])
                    if d < ds[-1]:
                        _insert_neighbor(ds, js, d, j)
                        bound = half * ds[-1] - norms[i]
                    if reverse is not None and d < distances[order[j], -1]:
                        _insert_neighbor(distances[order[j]], indices[order[j]], d, i)
                        reverse[j] = half * distances[order[j], -1] - norms[j]
        if reverse is not None:
            reverse[i] = bound


@numba.njit(cache=NUMBA_CACHE)
def _query_subtree_batch(tree, points, norms, distances, indices, source, first_leaf):
    """Descend with a batch of queries, retaining eligible rows at each level."""
    lo, hi = tree.idx_start[source], tree.idx_end[source]
    ids = np.empty((_STACK_SIZE, hi - lo), np.intp)
    counts = np.empty(_STACK_SIZE, np.intp)
    stack = np.empty((_STACK_SIZE, 2), np.intp)
    for q in range(hi - lo):
        ids[0, q] = lo + q
    counts[0] = hi - lo
    stack[0, 0], stack[0, 1] = 0, 1
    size = 1
    while size:
        size -= 1
        node, depth = stack[size, 0], stack[size, 1]
        count = 0
        for q in range(counts[depth - 1]):
            i = ids[depth - 1, q]
            lower = point_to_node_lower_bound_rdist(
                tree.node_bounds[0, node], tree.node_bounds[1, node], points[i]
            )
            if lower < distances[tree.idx_array[i], -1]:
                ids[depth, count] = i
                count += 1
        if not count:
            continue
        if node < first_leaf:
            # Visit the source subtree first to establish small radii. The
            # sibling rechecks the parent's rows against the updated radii.
            counts[depth] = count
            left = 2 * node + 1
            right = left + 1
            if lo >= tree.idx_end[left]:
                left, right = right, left
            stack[size, 0], stack[size, 1] = right, depth + 1
            stack[size + 1, 0], stack[size + 1, 1] = left, depth + 1
            size += 2
        else:
            start, end = tree.idx_start[node], tree.idx_end[node]
            queries = ids[depth, :count]
            dots = np.dot(points[queries], points[start:end].T)
            _screen_block(
                points, norms, dots, tree.idx_array, distances, indices, queries, start
            )


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _pruned_blocks(tree, points, norms, distances, indices):
    # Treat subtrees of up to 256 points as leaves. The KD permutation
    # makes their coordinates contiguous. Workers own disjoint query rows.
    blocks = 1
    while blocks * 256 < len(points) and 4 * blocks - 1 <= len(tree.is_leaf):
        blocks *= 2
    for source in numba.prange(blocks - 1, 2 * blocks - 1):
        _query_subtree_batch(
            tree, points, norms, distances, indices, source, blocks - 1
        )


@numba.njit(cache=NUMBA_CACHE)
def _block_pair(
    points, norms, order, distances, indices, ids, lo, start, width, reverse=None
):
    end = min(start + width, len(points))
    last = min(lo + width, len(points))
    for i in range(lo, last, 256):
        stop = min(i + 256, last)
        for j in range(start, end, 512):
            dots = np.dot(points[i:stop], points[j : min(j + 512, end)].T)
            _screen_block(
                points, norms, dots, order, distances, indices, ids[i:stop], j, reverse
            )


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _symmetric_blocks(points, norms, order, distances, indices):
    # Partition independently of thread count so ties are reproducible.
    n = len(points)
    blocks = 8
    while blocks * 2048 < n:
        blocks *= 2
    width = ((n + blocks * 16 - 1) // (blocks * 16)) * 16
    ids = np.arange(n)
    reverse = np.empty(n, np.float32)
    # Seed the radii within each block. Here both directions are scanned
    # explicitly, so a point can never enter the same neighbor list twice.
    for block in numba.prange(blocks):
        lo = np.int64(block) * width
        _block_pair(points, norms, order, distances, indices, ids, lo, lo, width)
        for i in range(lo, min(lo + width, n)):
            reverse[i] = np.float32(0.5) * distances[order[i], -1] - norms[i]

    # XOR with a nonzero mask pairs every block with exactly one partner.
    # Enumerate only the endpoint with the mask's lowest set bit clear.
    # Each pair can update both lists without locks. The next mask starts
    # after the parallel loop, and every unordered pair occurs once.
    for mask in range(1, blocks):
        bit = mask & -mask
        for pair in numba.prange(blocks // 2):
            x = np.int64(pair)
            left = x + (x & -bit)
            right = left ^ mask
            _block_pair(
                points,
                norms,
                order,
                distances,
                indices,
                ids,
                left * width,
                right * width,
                width,
                reverse,
            )


@numba.njit(cache=NUMBA_CACHE)
def _blocked_self_query(tree, k, prune=False):
    """Filter candidates in small matrix products and verify hits with rdist."""
    points = tree.data[tree.idx_array]
    n, dim = points.shape
    distances = np.full((n, k), np.inf, np.float32)
    indices = np.full((n, k), -1, np.int32)

    # Half the squared distance is (||x||² + ||y||²)/2 - x.y. Under
    # float32 accumulation, dot error is bounded by gamma_dim times
    # sum(abs(x*y)), itself at most (||x||² + ||y||²)/2. Deflate both
    # norms to cover this, the two subtractions, and rounding in rdist.
    # Compute norms in float64 and allow absolute slack near underflow.
    margin = 8 * (dim + 2) * np.finfo(np.float32).eps
    tiny = 8 * (dim + 2) * np.finfo(np.float32).tiny
    norms = np.empty(n, np.float32)
    for i in range(n):
        norm = 0.0
        for axis in range(dim):
            x = np.float64(points[i, axis])
            norm += x * x
        norms[i] = (0.5 * (1.0 - margin)) * norm - tiny

    if prune:
        _pruned_blocks(tree, points, norms, distances, indices)
    else:
        _symmetric_blocks(points, norms, tree.idx_array, distances, indices)
    for i in range(n):
        for col in range(k):
            indices[i, col] = tree.idx_array[indices[i, col]]
    return distances, indices
