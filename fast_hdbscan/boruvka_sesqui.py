"""Leaf-to-tree queries for exact Euclidean Borůvka rounds."""

import numba
import numpy as np
from llvmlite import ir
from numba.extending import intrinsic

from .numba_kdtree import (
    _SHORT_LIST_SIZE,
    _is_adaptive,
    _STACK_SIZE,
    _leaf_at,
    _leaf_distances,
    _left_child,
    _packed_row,
    _packed_self_query,
    _parent,
    _query_point_impl,
    point_to_node_lower_bound_rdist,
    rdist,
)
from .variables import NUMBA_CACHE


@numba.njit(cache=NUMBA_CACHE)
def _node_min_cores(tree, core):
    """Minimum squared core distance under each node, fixed across rounds."""
    minima = np.empty(len(tree.is_leaf), np.float32)
    for node in range(len(minima) - 1, -1, -1):
        if tree.is_leaf[node]:
            value = np.float32(np.inf)
            for pos in range(tree.idx_start[node], tree.idx_end[node]):
                value = min(value, core[tree.idx_array[pos]])
            minima[node] = value
        else:
            left = _left_child(tree, node)
            minima[node] = min(minima[left], minima[left + 1])
    return minima


@numba.njit(cache=NUMBA_CACHE)
def _reference_exclusions(tree, components, node_components, lower, upper):
    """Identify a component that can skip each subtree as a search target."""
    # A mixed leaf can contain a dense cluster and a few distant outliers.
    # For the component with the smallest lower bound, only the smallest
    # bound from a *different* component can limit an outgoing edge.
    excluded = node_components.copy()
    for node in range(len(excluded) - 1, -1, -1):
        if node_components[node] >= 0:
            continue
        if not tree.is_leaf[node]:
            left = _left_child(tree, node)
            if excluded[left] == excluded[left + 1]:
                excluded[node] = excluded[left]
            continue

        start = tree.idx_start[node]
        first = tree.idx_array[start]
        component = components[first]
        best = lower[first]
        outside = np.float32(np.inf)
        for pos in range(start + 1, tree.idx_end[node]):
            i = tree.idx_array[pos]
            if lower[i] < best:
                if components[i] != component:
                    outside = best
                    component = components[i]
                best = lower[i]
            elif components[i] != component:
                outside = min(outside, lower[i])
        # lower[i] bounds every external edge incident on i, in either
        # direction. Caps can only shrink during the subsequent searches.
        if outside >= upper[component]:
            excluded[node] = component
    return excluded


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _box_gap(bounds, a, b):
    """Squared distance between two axis-aligned boxes."""
    result = np.float32(0)
    for axis in range(bounds.shape[2]):
        gap = max(
            bounds[0, a, axis] - bounds[1, b, axis],
            bounds[0, b, axis] - bounds[1, a, axis],
            np.float32(0),
        )
        result += gap * gap
    return result


@intrinsic
def _prefetch_write(typingctx, array, offset):
    """Hint that a flat offset in a contiguous output will be written soon."""

    def codegen(context, builder, sig, args):
        values = context.make_array(sig.args[0])(context, builder, args[0])
        address = builder.gep(values.data, [args[1]])
        i32 = ir.IntType(32)
        ptr = ir.IntType(8).as_pointer()
        typ = ir.FunctionType(ir.VoidType(), [ptr, i32, i32, i32])
        # LLVM selects the target instruction or drops the hint on CPUs
        # without a suitable prefetch instruction.
        fn = builder.module.declare_intrinsic("llvm.prefetch", [ptr], fnty=typ)
        # Write, high temporal locality, data cache.
        builder.call(fn, [builder.bitcast(address, ptr), i32(1), i32(3), i32(1)])
        return context.get_dummy_value()

    return numba.types.void(array, offset), codegen


@numba.njit(cache=NUMBA_CACHE)
def _query_start(tree, leaf):
    # A root-down search visits the containing child first, except that
    # equal distances favor the left child. Keep that order for the entire
    # leaf if any point could tie with a left sibling on the path.
    node = leaf
    while node:
        if node % 2 == 0 and _box_gap(tree.node_bounds, leaf, node - 1) == 0:
            return 0
        node = _parent(tree, node)
    return leaf


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _home_distances(packed, start, end, tile):
    """Compute each unordered pair in the query leaf once, in packed order."""
    dim = packed.shape[1]
    for i in range(end - start):
        p = start + i
        tile[i, i] = np.float32(0)
        # Use the same distance kernels as an ordinary packed leaf scan.
        if dim == 2:
            _leaf_distances(packed, packed[p], p + 1, end, tile[i, i + 1 :], 2)
        elif dim == 3:
            _leaf_distances(packed, packed[p], p + 1, end, tile[i, i + 1 :], 3)
        else:
            for j in range(i + 1, end - start):
                tile[i, j] = rdist(packed[p], packed[start + j])
        for j in range(i):
            tile[i, j] = tile[j, i]


@numba.njit(cache=NUMBA_CACHE)
def _max_leaf_size(tree):
    max_size = 0
    for rank in range((len(tree.is_leaf) + 1) // 2):
        leaf = _leaf_at(tree, rank)
        max_size = max(max_size, tree.idx_end[leaf] - tree.idx_start[leaf])
    return max_size


def _make_leaf_query(short):
    # Capture the row strategy before compilation. Numba can then discard the
    # unused traversal while keeping the short list inline in the worker loop.
    @numba.njit(parallel=True, fastmath=True, cache=NUMBA_CACHE)
    def query(tree, k, max_size):
        n_leaves = (len(tree.is_leaf) + 1) // 2
        packed = tree.data[tree.idx_array]
        # Keep rows for exact checks and the symmetric tile. Only 5D screens
        # need another layout, shared by all workers for this query.
        columns = packed
        if not short and packed.shape[1] == 5 and (
            _is_adaptive(tree) or k <= 16
        ):
            columns = np.ascontiguousarray(packed.T)
        n = len(packed)
        distances = np.empty((n, k), np.float32)
        indices = np.empty((n, k), np.int32)
        block = 8
        for chunk in numba.prange((n_leaves + block - 1) // block):
            first = chunk * block
            stack = np.empty(_STACK_SIZE, np.int32)
            bounds = np.empty(_STACK_SIZE, np.float32)
            tile = np.empty((max_size, max_size), np.float32)
            local_d = np.empty(_SHORT_LIST_SIZE, np.float32)
            local_i = np.empty(_SHORT_LIST_SIZE, np.int32)
            for rank in range(first, min(first + block, n_leaves)):
                leaf = _leaf_at(tree, rank)
                home = _query_start(tree, leaf)
                start, end = tree.idx_start[leaf], tree.idx_end[leaf]
                if home:
                    _home_distances(packed, start, end, tile)
                for pos in range(start, end):
                    # Coordinates are sequential, but result rows are scattered.
                    if not numba.config.DISABLE_JIT and pos + 4 < n:
                        offset = tree.idx_array[pos + 4] * k
                        _prefetch_write(distances, offset)
                        _prefetch_write(indices, offset)
                    # Each row is private and becomes scratch after the first scan.
                    if short:
                        # Keep the padded list local throughout the traversal.
                        # Only scatter the requested prefix after the last update.
                        local_d[:] = np.inf
                        local_i[:] = -1
                        _query_point_impl(
                            tree,
                            packed[pos],
                            local_d,
                            local_i,
                            stack,
                            bounds,
                            packed,
                            tile[pos - start],
                            home,
                            None,
                            k,
                        )
                        row = tree.idx_array[pos]
                        for col in range(k):
                            idx = local_i[col]
                            distances[row, col] = local_d[col]
                            indices[row, col] = tree.idx_array[idx] if idx >= 0 else -1
                        continue
                    _packed_row(
                        tree,
                        packed,
                        pos,
                        distances,
                        indices,
                        stack,
                        bounds,
                        tile[pos - start],
                        home,
                        columns,
                    )
        return distances, indices

    return query


_short_leaf_query = _make_leaf_query(True)
_general_leaf_query = _make_leaf_query(False)


def _leaf_self_query(tree, k):
    """Share the initial descent and distances within each query leaf."""
    max_size = _max_leaf_size(tree)
    # Bound per-worker storage to 16 KiB even for unusually large leaves.
    if max_size > 64:
        return _packed_self_query(tree, k)
    if (
        not numba.config.DISABLE_JIT
        and not _is_adaptive(tree)
        and 2 <= tree.data.shape[1] <= 3
        and k <= _SHORT_LIST_SIZE
    ):
        return _short_leaf_query(tree, k, max_size)
    return _general_leaf_query(tree, k, max_size)


@numba.njit(inline="always", cache=NUMBA_CACHE)
def _batch_bound(tree, query, node, node_components, minima):
    if node_components[node] == node_components[query]:
        return np.float32(np.inf)
    return max(minima[node], _box_gap(tree.node_bounds, query, node))


@numba.njit(cache=NUMBA_CACHE)
def _query_batch(
    tree,
    query,
    components,
    node_components,
    core,
    minima,
    targets,
    lower,
    cap,
    stack,
    bounds,
):
    """Find one cheapest outgoing edge for a single-component query box."""
    start, end = tree.idx_start[query], tree.idx_end[query]
    for pos in range(start, end):
        if lower[tree.idx_array[pos]] < cap:
            break
    else:
        return -1

    component = node_components[query]
    source = target = -1
    node = size = 0
    while True:
        if tree.is_leaf[node]:
            # One reference point can be rejected for the entire batch.
            for pos in range(tree.idx_start[node], tree.idx_end[node]):
                j = tree.idx_array[pos]
                if components[j] == component or core[j] >= cap:
                    continue
                point = tree.data[j]
                if (
                    point_to_node_lower_bound_rdist(
                        tree.node_bounds[0, query], tree.node_bounds[1, query], point
                    )
                    >= cap
                ):
                    continue
                for row in range(start, end):
                    i = tree.idx_array[row]
                    if lower[i] >= cap:
                        continue
                    weight = max(rdist(tree.data[i], point), core[i], core[j])
                    if weight < cap:
                        source, target, cap = i, j, weight
        else:
            left = _left_child(tree, node)
            right = left + 1
            dl = _batch_bound(tree, query, left, node_components, minima)
            dr = _batch_bound(tree, query, right, node_components, minima)
            if dl > dr:
                left, right = right, left
                dl, dr = dr, dl
            if dr < cap:
                stack[size], bounds[size] = right, dr
                size += 1
            if dl < cap:
                node = left
                continue
        while size:
            size -= 1
            if bounds[size] < cap:
                node = stack[size]
                break
        else:
            break

    # Only the winner has a certified target. Every other point now has
    # a lower bound of at least cap, including when the whole batch missed.
    # Previously cached edges have lower[i] >= the original component cap.
    for row in range(start, end):
        i = tree.idx_array[row]
        lower[i] = max(lower[i], cap)
    if source >= 0:
        targets[source] = target
    return source


@numba.njit(cache=NUMBA_CACHE)
def _query_leaf(
    tree, leaf, components, node_components, core, minima, targets, lower, upper
):
    """Share one depth-first traversal among the active points of a leaf."""
    start, end = tree.idx_start[leaf], tree.idx_end[leaf]
    limits = np.empty(end - start, np.float32)
    # Each depth keeps its parent's active list intact for the second child.
    # Entries are offsets into the query leaf, including for a mixed leaf.
    active = np.empty((_STACK_SIZE, end - start), np.int32)
    count = 0
    for pos in range(start, end):
        i = tree.idx_array[pos]
        cap = upper[components[i]]
        if lower[i] < cap:
            slot = pos - start
            active[0, count] = slot
            limits[slot] = cap
            targets[i] = -1
            count += 1
    if count == 0:
        return

    stack = np.empty((_STACK_SIZE, 3), np.int32)
    stack[0, 0], stack[0, 1], stack[0, 2] = 0, 0, count
    size = 1
    while size:
        size -= 1
        node, depth, n_queries = stack[size, 0], stack[size, 1], stack[size, 2]
        component = node_components[node]
        if component >= 0 and component == node_components[leaf]:
            continue

        remaining = 0
        largest = np.float32(0)
        for q in range(n_queries):
            slot = active[depth, q]
            i = tree.idx_array[start + slot]
            cap = limits[slot]
            # lower[i] already includes the source core. A hit attaining
            # this bound cannot be improved anywhere else in the tree.
            if components[i] == component or max(lower[i], minima[node]) >= cap:
                continue
            point = tree.data[i]
            if (
                point_to_node_lower_bound_rdist(
                    tree.node_bounds[0, node], tree.node_bounds[1, node], point
                )
                >= cap
            ):
                continue
            if tree.is_leaf[node]:
                for pos in range(tree.idx_start[node], tree.idx_end[node]):
                    j = tree.idx_array[pos]
                    if components[j] == components[i] or core[j] >= cap:
                        continue
                    weight = max(rdist(point, tree.data[j]), core[i], core[j])
                    if weight < cap:
                        targets[i] = j
                        cap = weight
                        if cap == lower[i]:
                            break
                limits[slot] = cap
            else:
                active[depth + 1, remaining] = slot
                remaining += 1
                largest = max(largest, cap)
        if not remaining:
            continue

        # A child can be discarded for the whole leaf only if it cannot
        # improve even the loosest surviving radius. Push the farther first.
        left = _left_child(tree, node)
        right = left + 1
        dl = max(minima[left], _box_gap(tree.node_bounds, leaf, left))
        dr = max(minima[right], _box_gap(tree.node_bounds, leaf, right))
        if dl > dr:
            left, right = right, left
            dl, dr = dr, dl
        if dr < largest:
            stack[size, 0], stack[size, 1], stack[size, 2] = right, depth + 1, remaining
            size += 1
        if dl < largest:
            stack[size, 0], stack[size, 1], stack[size, 2] = left, depth + 1, remaining
            size += 1

    # A miss certifies the starting cap as a lower bound. Only an actual
    # hit has a target and can participate in the serial component merge.
    for q in range(count):
        slot = active[0, q]
        lower[tree.idx_array[start + slot]] = limits[slot]


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _search_leaves(
    tree, components, node_components, core, minima, targets, lower, upper
):
    # Components and their caps are frozen. Each point has exactly one
    # writer, even if its component spans many leaves.
    for rank in numba.prange((len(tree.is_leaf) + 1) // 2):
        leaf = _leaf_at(tree, rank)
        _query_leaf(
            tree, leaf, components, node_components, core, minima, targets, lower, upper
        )
