import numba
import numpy as np

from collections import namedtuple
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


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _build_node(tree, node):
    start = tree.idx_start[node]
    end = tree.idx_end[node]
    lo = tree.node_bounds[0, node]
    hi = tree.node_bounds[1, node]
    for j in range(tree.data.shape[1]):
        lo[j] = np.inf
        hi[j] = -np.inf
    for pos in range(start, end):
        row = tree.data[tree.idx_array[pos]]
        for j in range(tree.data.shape[1]):
            lo[j] = min(lo[j], row[j])
            hi[j] = max(hi[j], row[j])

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
    n_samples = data.shape[0]
    n_features = data.shape[1]
    data = data.astype(np.float32, order="C")

    if leaf_size < 1:
        raise ValueError("leaf_size must be greater than or equal to 1")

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
    if n_samples >= 16384 and numba.get_num_threads() > 1:
        _build_parallel(tree, n_levels)
    else:
        _build_serial(tree)
    return tree


@numba.njit(
    [
        "f4(f4[::1],f4[::1])",
        "f8(f8[::1],f8[::1])",
        "f8(f4[::1],f8[::1])",
    ],
    fastmath=True,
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


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def deheap_sort(distances, indices):
    for i in numba.prange(indices.shape[0]):
        # starting from the end of the array and moving back
        for j in range(indices.shape[1] - 1, 0, -1):
            indices[i, 0], indices[i, j] = indices[i, j], indices[i, 0]
            distances[i, 0], distances[i, j] = distances[i, j], distances[i, 0]

            siftdown(distances[i, :j], indices[i, :j], 0)

    return distances, indices


# Depth-first search needs at most one pending sibling per level. The
# balanced, heap-indexed tree is limited to int32 node counts.
_STACK_SIZE = 32


@numba.njit(inline="always", cache=NUMBA_CACHE)
def _descend(tree, node, point, limit, stack, bounds, size):
    left = 2 * node + 1
    right = left + 1
    dl = point_to_node_lower_bound_rdist(
        tree.node_bounds[0, left], tree.node_bounds[1, left], point
    )
    dr = point_to_node_lower_bound_rdist(
        tree.node_bounds[0, right], tree.node_bounds[1, right], point
    )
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


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _query_point(
    tree, point, distances, indices, stack, bounds, packed=None, scratch=None
):
    # Sorted insertion keeps small neighbor lists in order. Larger k
    # needs logarithmic updates to avoid quadratic work per query.
    small = len(distances) <= 32
    worst = len(distances) - 1 if small else 0
    limit = distances[worst]
    size = 0
    node = 0
    while True:
        if tree.is_leaf[node]:
            start = tree.idx_start[node]
            end = tree.idx_end[node]
            if packed is not None:
                dim = packed.shape[1]
                if dim == 2:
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
                        _insert_neighbor(distances, indices, d, pos)
                        limit = distances[-1]
            else:
                for pos in range(start, end):
                    j = tree.idx_array[pos]
                    d = rdist(point, tree.data[j])
                    if d < limit:
                        if small:
                            _insert_neighbor(distances, indices, d, j)
                        else:
                            simple_heap_push(distances, indices, d, j)
                        limit = distances[worst]
        else:
            node, size = _descend(tree, node, point, limit, stack, bounds, size)
            if node >= 0:
                continue
        while size:
            size -= 1
            if bounds[size] < limit:
                node = stack[size]
                break
        else:
            return


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _packed_self_query(tree, k):
    # Store the coordinates in leaf order for this pass only. Map the few
    # retained IDs back to input order instead of gathering every candidate.
    packed = tree.data[tree.idx_array]
    n = len(packed)
    distances = np.empty((n, k), dtype=np.float32)
    indices = np.empty((n, k), dtype=np.int32)
    first_leaf = len(tree.is_leaf) // 2
    max_size = 0
    for leaf in range(first_leaf, len(tree.is_leaf)):
        max_size = max(max_size, tree.idx_end[leaf] - tree.idx_start[leaf])
    for leaf in numba.prange(first_leaf, len(tree.is_leaf)):
        stack = np.empty(_STACK_SIZE, np.int32)
        bounds = np.empty(_STACK_SIZE, np.float32)
        scratch = np.empty(max_size, np.float32)
        for pos in range(tree.idx_start[leaf], tree.idx_end[leaf]):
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
            )
            for col in range(k):
                idx = indices[row, col]
                if idx >= 0:
                    indices[row, col] = tree.idx_array[idx]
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
    if k > 32:
        return deheap_sort(distances, indices)
    return distances, indices
