"""Exact single-tree Borůvka for Euclidean and mutual-reachability distances."""

import numba
import numpy as np

from .disjoint_set import ds_rank_create, ds_find, ds_union_by_rank
from .numba_kdtree import (
    NumbaKDTreeType,
    parallel_tree_query,
    rdist,
    _push_children,
    _STACK_SIZE,
)
from .variables import NUMBA_CACHE


@numba.njit(cache=NUMBA_CACHE)
def _join(disjoint_set, edges, count, i, j, distance):
    left = ds_find(disjoint_set, i)
    right = ds_find(disjoint_set, j)
    if left != right:
        ds_union_by_rank(disjoint_set, left, right)
        edges[count, 0] = i
        edges[count, 1] = j
        edges[count, 2] = distance
        count += 1
    return count


@numba.njit(cache=NUMBA_CACHE)
def initialize_boruvka_from_knn(
    knn_indices,
    knn_distances,
    core_distances,
    disjoint_set,
    euclidean=False,
    edges=None,
):
    """Append safe singleton edges, optionally into an existing MST buffer."""
    if edges is None:
        edges = np.empty((len(core_distances) - 1, 3), dtype=np.float64)
    count = 0
    for i in range(len(core_distances)):
        for col in range(1, knn_indices.shape[1]):
            j = knn_indices[i, col]
            if j < 0 or (not euclidean and knn_distances[i, col] > core_distances[i]):
                break
            if euclidean or core_distances[j] <= core_distances[i]:
                # A Euclidean nearest neighbor is optimal for k=1. Otherwise
                # the edge attains the lower bound given by the source core.
                weight = knn_distances[i, col] if euclidean else core_distances[i]
                count = _join(disjoint_set, edges, count, i, j, weight)
                break
    return edges[:count]


@numba.njit(cache=NUMBA_CACHE)
def update_component_vectors(tree, disjoint_set, node_components, point_components):
    for i in range(len(point_components)):
        point_components[i] = ds_find(disjoint_set, i)

    # Components only merge. A homogeneous subtree stays homogeneous.
    for node in range(len(node_components) - 1, -1, -1):
        prev = node_components[node]
        if prev >= 0:
            node_components[node] = point_components[prev]
        elif tree.is_leaf[node]:
            start = tree.idx_start[node]
            component = point_components[tree.idx_array[start]]
            for pos in range(start + 1, tree.idx_end[node]):
                if point_components[tree.idx_array[pos]] != component:
                    break
            else:
                node_components[node] = component
        else:
            left = 2 * node + 1
            if node_components[left] == node_components[left + 1]:
                node_components[node] = node_components[left]


@numba.njit(cache=NUMBA_CACHE)
def _refresh_bounds(components, targets, lower, upper, neighbors, distances, core):
    upper[:] = np.inf
    for i in range(len(components)):
        j = targets[i]
        a = components[i]
        if j >= 0 and components[j] == a:
            # The closest edge became internal. Its weight is still a lower
            # bound, since the set of points outside a component only shrinks.
            targets[i] = -1
            j = -1
        if j < 0 and lower[i] == core[i] and core[i] < upper[a]:
            # Reuse any remaining edge that attains this point's core radius.
            for col in range(1, neighbors.shape[1]):
                idx = neighbors[i, col]
                if idx < 0 or distances[i, col] > core[i]:
                    break
                if components[idx] != a and core[idx] <= core[i]:
                    j = idx
                    targets[i] = j
                    break
        if j >= 0:
            b = components[j]
            # Still the exact nearest external neighbor, and a valid upper
            # bound on the cheapest outgoing edge of BOTH components.
            upper[a] = min(upper[a], lower[i])
            upper[b] = min(upper[b], lower[i])


@numba.njit(cache=NUMBA_CACHE)
def _nearest_external(tree, i, components, node_components, core, limit, stack, bounds):
    point = tree.data[i]
    component = components[i]
    best = np.int32(-1)
    size = 1
    stack[0] = 0
    bounds[0] = 0
    while size:
        size -= 1
        node = stack[size]
        if bounds[size] >= limit or node_components[node] == component:
            continue
        if tree.is_leaf[node]:
            for pos in range(tree.idx_start[node], tree.idx_end[node]):
                j = tree.idx_array[pos]
                if components[j] == component or core[j] >= limit:
                    continue
                d = max(rdist(point, tree.data[j]), core[i], core[j])
                if d < limit:
                    limit = d
                    best = np.int32(j)
                    if limit == core[i]:
                        return best, limit
        else:
            size = _push_children(tree, node, point, limit, stack, bounds, size)
    return best, limit


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _search(tree, components, node_components, core, targets, lower, upper):
    # Each block owns its point results and a small cache of tighter bounds.
    # A colliding component evicts an entry, never borrowing another's bound.
    block = 2048
    for batch in numba.prange((len(core) + block - 1) // block):
        stack = np.empty(_STACK_SIZE, np.int32)
        bounds = np.empty(_STACK_SIZE, np.float32)
        recent = np.full(256, -1, np.int32)
        start = batch * block
        for pos in range(start, min(start + block, len(core))):
            i = tree.idx_array[pos]
            c = components[i]
            cap = upper[c]
            if lower[i] >= cap:
                continue
            slot = c % len(recent)
            prev = recent[slot]
            if prev >= 0 and components[prev] == c:
                cap = min(cap, lower[prev])
                if lower[i] >= cap:
                    continue
            j, d = _nearest_external(
                tree, i, components, node_components, core, cap, stack, bounds
            )
            # A bounded search without a hit proves every external edge
            # weighs at least cap. Keep that information for later rounds.
            lower[i] = d
            targets[i] = j
            if j >= 0:
                recent[slot] = i


@numba.njit(cache=NUMBA_CACHE)
def _merge(disjoint_set, components, targets, lower, best, edges, count):
    best[:] = -1
    for i in range(len(components)):
        j = targets[i]
        if j < 0:
            continue
        for c in (components[i], components[j]):
            if best[c] < 0 or lower[i] < lower[best[c]]:
                best[c] = i
    # Visit components by first input row, and orient each edge out of
    # the component that selected it. Linkage uses endpoint order to break
    # weight ties, even when the other endpoint supplied the cached edge.
    for c in components:
        i = best[c]
        if i >= 0:
            j = targets[i]
            if components[i] == c:
                count = _join(disjoint_set, edges, count, i, j, lower[i])
            else:
                count = _join(disjoint_set, edges, count, j, i, lower[i])
            best[c] = -1
    return count


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def sample_weight_core_distance(distances, neighbors, sample_weights, min_samples):
    core_distances = np.zeros(distances.shape[0], dtype=np.float32)
    for i in numba.prange(distances.shape[0]):
        total_weight = 0.0
        j = 0
        while total_weight < min_samples + 1 and j < neighbors.shape[1]:
            total_weight += sample_weights[neighbors[i, j]]
            j += 1

        core_distances[i] = distances[i, j - 1]

    return core_distances


@numba.njit(
    numba.types.Tuple((numba.float64[:, ::1], numba.int32[:, :], numba.float32[::1]))(
        NumbaKDTreeType,
        numba.int64,
        numba.int64,
        numba.float32[::1],
        numba.types.boolean,
    ),
    cache=NUMBA_CACHE,
)
def parallel_boruvka(
    tree,
    n_threads,
    min_samples=10,
    sample_weights=np.zeros(1, dtype=np.float32),
    reproducible=False,
):
    """Build the MST in squared units, with a single conversion at the end.

    Fixed query blocks and serial component reductions give both modes the
    same deterministic result. Keep n_threads and reproducible for callers
    of the existing compiled interface. Numba controls the worker count.
    """
    n = tree.data.shape[0]
    weighted = sample_weights.shape[0] > 1
    euclidean = not weighted and min_samples <= 1
    if weighted:
        min_weight = sample_weights[sample_weights > 0.0].min()
        k = min(n, int(np.ceil((min_samples + 1) / min_weight)) + 1)
    else:
        k = min(n, max(min_samples, 1) + 1)

    distances, neighbors = parallel_tree_query(tree, tree.data, k=k, output_rdist=True)
    # A self-query need not return its own ID first (or at all) among
    # zero-distance ties. Reserve column zero for it before slicing it away.
    for i in range(n):
        if neighbors[i, 0] != i:
            for col in range(1, k):
                if distances[i, col] != 0:
                    break
                if neighbors[i, col] == i:
                    neighbors[i, col] = neighbors[i, 0]
                    break
            neighbors[i, 0] = i

    edges = np.empty((n - 1, 3), dtype=np.float64)
    if weighted:
        core = sample_weight_core_distance(
            distances, neighbors, sample_weights, min_samples
        )
    elif min_samples >= n:
        # No kth other neighbor exists. All MR distances are infinite,
        # so every spanning tree is optimal.
        for i in range(n - 1):
            edges[i, 0] = 0
            edges[i, 1] = i + 1
            edges[i, 2] = np.inf
        return edges, neighbors[:, 1:], np.full(n, np.inf, dtype=np.float32)
    elif euclidean:
        core = np.zeros(n, dtype=np.float32)
    else:
        core = distances[:, -1].copy()

    disjoint_set = ds_rank_create(n)
    initial_edges = initialize_boruvka_from_knn(
        neighbors, distances, core, disjoint_set, euclidean, edges
    )
    count = len(initial_edges)
    components = np.empty(n, dtype=np.int32)
    node_components = np.full(tree.idx_start.size, -1, dtype=np.int32)
    best = np.empty(n, dtype=np.int32)
    # At k=1 the returned cores are zero, but the nearest other point
    # already supplies a tighter lower bound on any future outgoing edge.
    lower = distances[:, -1].copy() if euclidean else core.copy()
    targets = np.full(n, -1, dtype=np.int32)
    upper = np.empty(n, dtype=np.float32)
    while count < n - 1:
        update_component_vectors(tree, disjoint_set, node_components, components)
        _refresh_bounds(components, targets, lower, upper, neighbors, distances, core)
        _search(tree, components, node_components, core, targets, lower, upper)
        before = count
        count = _merge(disjoint_set, components, targets, lower, best, edges, count)
        if before == count:
            raise ValueError("Boruvka found no finite outgoing edge")

    edges[:, 2] = np.sqrt(edges[:, 2])
    return edges, neighbors[:, 1:], np.sqrt(core)
