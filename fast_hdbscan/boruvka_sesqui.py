"""Leaf-to-tree queries for exact Euclidean Borůvka rounds."""

import numba
import numpy as np

from .numba_kdtree import _STACK_SIZE, point_to_node_lower_bound_rdist, rdist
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
            left = 2 * node + 1
            minima[node] = min(minima[left], minima[left + 1])
    return minima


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
            left = 2 * node + 1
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
        left = 2 * node + 1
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
    for leaf in numba.prange(len(tree.is_leaf) // 2, len(tree.is_leaf)):
        _query_leaf(
            tree, leaf, components, node_components, core, minima, targets, lower, upper
        )
