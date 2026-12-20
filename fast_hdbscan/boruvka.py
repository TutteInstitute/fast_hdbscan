"""Exact point- and leaf-query Borůvka for Euclidean and mutual-reachability distances."""

from collections import namedtuple

import numba
import numpy as np

from .adaptive_kdtree import _build_adaptive_kdtree
from .boruvka_sesqui import (
    _leaf_self_query,
    _node_min_cores,
    _query_batch,
    _reference_exclusions,
    _search_leaves,
)
from .disjoint_set import ds_rank_create, ds_find, ds_union_by_rank
from .numba_kdtree import (
    build_kdtree,
    _build_kdtree,
    parallel_tree_query,
    _SELF_QUERY_WIDTH,
    _self_query_mode,
    _PACKED_QUERY,
    _PRUNED_QUERY,
    _blocked_self_query,
    rdist,
    _descend,
    _leaf_at,
    _left_child,
    _parent,
    _packed_self_query,
    _query_point,
    _STACK_SIZE,
)
from .variables import NUMBA_CACHE


_LATE_COMPONENT_LIMIT = 64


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
def update_component_vectors(
    tree, disjoint_set, node_components, point_components, reuse=False
):
    if reuse:
        # The previous partition starts at singletons. Each old representative
        # still represents itself in point_components until this pass finishes.
        # Resolve its new root once, including chains of unions in one round.
        parent = disjoint_set.parent
        for i in range(len(point_components)):
            if point_components[i] == i:
                parent[i] = ds_find(disjoint_set, i)
        for i in range(len(point_components)):
            point_components[i] = parent[point_components[i]]
    else:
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
            left = _left_child(tree, node)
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
        if j < 0 and lower[i] < upper[a] and lower[i] <= distances[i, -1]:
            # An unseen point is at least as far as the last stored neighbor.
            # For mutual reachability the first external ID need not be best:
            # a more distant point may have a much smaller core radius.
            radius = distances[i, -1]
            best = np.float32(np.inf)
            for col in range(1, neighbors.shape[1]):
                idx = neighbors[i, col]
                d = distances[i, col]
                if idx < 0 or d >= best:
                    break
                if components[idx] != a:
                    weight = max(d, core[i], core[idx])
                    if weight < best:
                        best = weight
                        j = idx
                        if best == core[i]:
                            break
            if j >= 0 and best <= radius:
                lower[i] = best
                targets[i] = j
            else:
                # No cached candidate is certified. The radius remains a
                # lower bound, even if all stored neighbors are internal.
                lower[i] = radius
                j = -1
        if j >= 0:
            b = components[j]
            # Still the exact nearest external neighbor, and a valid upper
            # bound on the cheapest outgoing edge of BOTH components.
            upper[a] = min(upper[a], lower[i])
            upper[b] = min(upper[b], lower[i])


# Freeze the partition once. Each group stays within a single component as
# Boruvka proceeds, even after a component grows to span several distant clouds.
_Projections = namedtuple(
    "_Projections",
    ["groups", "roots", "centers", "lengths", "maxima", "endpoints", "fringe"],
)


@numba.extending.register_jitable
def _projection_dimension(dim):
    return 5 <= dim <= 30


@numba.njit(cache=NUMBA_CACHE)
def _use_projections(dim, count, components, lower, upper):
    # Setup costs O(n * count * dim). Avoid it when cached edges already
    # give most points a tight cap, as is common on a single diffuse cloud.
    n = len(components)
    if n < 512 or not _projection_dimension(dim) or count > min(384, n // 8):
        return False
    loose = 0
    for i in range(n):
        if upper[components[i]] > 2.0 * lower[i]:
            loose += 1
            if loose * 32 >= n:
                return True
    return False


@numba.njit(cache=NUMBA_CACHE)
def _project(point, source, destination):
    # Leave the axis unnormalized. Scale the radius by its length instead.
    result = 0.0
    for axis in range(len(point)):
        result += point[axis] * (destination[axis] - source[axis])
    return result


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _extreme_points(data, groups, centers):
    # Each worker owns one destination at a time. This balances the work
    # even if nearly all the points belong to a single source group.
    count = len(centers)
    maxima = np.full((count, count), -np.inf)
    endpoints = np.full((count, count), -1, np.int32)
    for v in numba.prange(count):
        for i in range(len(data)):
            u = groups[i]
            if u >= 0 and u != v:
                p = _project(data[i], centers[u], centers[v])
                if p > maxima[v, u]:
                    maxima[v, u] = p
                    endpoints[v, u] = i
    return maxima.T, endpoints.T


@numba.njit(cache=NUMBA_CACHE, fastmath=True)
def _mean_squared_radius(data):
    # Shift the origin before accumulating moments to handle large offsets.
    n, dim = data.shape
    total = np.zeros(dim, np.float64)
    squared = 0.0
    for i in range(n):
        for axis in range(dim):
            x = np.float64(data[i, axis]) - data[0, axis]
            total[axis] += x
            squared += x * x
    return (squared - np.dot(total, total) / n) / n


@numba.njit(cache=NUMBA_CACHE)
def _projection_fringe(data, core):
    """Split off a small tail of large core distances for exact checks."""
    # A point in a lower-density cluster can have a large core relative
    # to the median yet still be close to its neighbors on the data scale.
    # These thresholds only select the search strategy, in squared units.
    largest = core.max()
    if largest <= 4.0 * core.min():
        return np.empty(0, np.intp)
    # Use a larger fraction of the RMS radius in higher dimensions, where
    # distances are more concentrated. Avoid the median on compact inputs.
    floor = min(0.25, 0.01 * data.shape[1]) * _mean_squared_radius(data)
    if largest <= floor:
        return np.empty(0, np.intp)
    fringe = np.flatnonzero(core > max(floor, 4.0 * np.median(core)))
    if len(fringe) > len(core) // 5:
        return np.empty(0, np.intp)
    return fringe


@numba.njit(cache=NUMBA_CACHE)
def _component_projections(data, components, count, core):
    """Find facing extreme points, keeping high-core points separate."""
    n, dim = data.shape
    roots = np.empty(count, np.int32)
    groups = np.empty(n, np.int32)
    group = 0
    for i in range(n):
        if components[i] == i:
            roots[group] = i
            groups[i] = group
            group += 1

    for i in range(n):
        groups[i] = groups[components[i]]
    fringe = _projection_fringe(data, core)
    groups[fringe] = -1

    centers = np.zeros((count, dim), np.float64)
    sizes = np.zeros(count, np.int32)
    for i in range(n):
        u = groups[i]
        if u < 0:
            continue
        sizes[u] += 1
        for axis in range(dim):
            centers[u, axis] += data[i, axis]
    # Coincident centers have zero projected gap, so never prune that pair.
    lengths = np.ones((count, count), np.float64)
    for u in range(count):
        if sizes[u]:
            centers[u] /= sizes[u]
        for v in range(u):
            squared = 0.0
            for axis in range(dim):
                delta = centers[v, axis] - centers[u, axis]
                squared += delta * delta
            if squared > 0:
                lengths[u, v] = lengths[v, u] = np.sqrt(squared)
    maxima, endpoints = _extreme_points(data, groups, centers)
    return _Projections(groups, roots, centers, lengths, maxima, endpoints, fringe)


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _fringe_bounds(data, components, core, lower, upper, fringe):
    """Bound each point's cheapest external edge to the projection fringe."""
    # For any crossing edge (i, j), lower[j] is at least core[j] and
    # cannot exceed the edge weight. Once it reaches the cap we can stop.
    order = fringe[np.argsort(lower[fringe])]
    bounds = np.empty(len(data), np.float32)
    targets = np.full(len(data), -1, np.int32)
    for i in numba.prange(len(data)):
        a = components[i]
        cap = upper[a]
        if lower[i] < cap:
            for j in order:
                if lower[j] >= cap:
                    break
                if components[j] == a:
                    continue
                weight = max(rdist(data[i], data[j]), core[i], core[j])
                if weight < cap:
                    cap = weight
                    targets[i] = j
        bounds[i] = cap

    # Tighten both component caps only after all parallel reads finish.
    # A fringe hit need not be the nearest outsider. The tree must still
    # be able to recover this edge, including exact ties.
    for i in range(len(data)):
        j = targets[i]
        if j >= 0:
            cap = np.nextafter(bounds[i], np.float32(np.inf))
            a, b = components[i], components[j]
            upper[a] = min(upper[a], cap)
            upper[b] = min(upper[b], cap)
    return bounds


@numba.njit(cache=NUMBA_CACHE)
def _prune_by_projection(tree, components, core, lower, upper, projections):
    """Screen point queries before entering the single-tree search."""
    groups, roots, centers, lengths, maxima, endpoints, fringe = projections
    count = len(roots)
    data = tree.data
    # The two extreme points give a real outgoing edge. Allow equality in
    # the strict tree search: this edge is only a cap, never a cached answer.
    for u in range(count):
        a = components[roots[u]]
        for v in range(u):
            b = components[roots[v]]
            if a != b:
                i, j = endpoints[u, v], endpoints[v, u]
                if i < 0 or j < 0:
                    # A group may consist entirely of high-core points.
                    continue
                w = max(rdist(data[i], data[j]), core[i], core[j])
                cap = np.nextafter(w, np.float32(np.inf))
                upper[a] = min(upper[a], cap)
                upper[b] = min(upper[b], cap)

    fringe_bounds = np.empty(0, np.float32)
    if len(fringe):
        fringe_bounds = _fringe_bounds(data, components, core, lower, upper, fringe)

    # A projected gap is a lower bound on Euclidean distance and hence on
    # mutual reachability. Expand the radius for float32 rdist rounding and
    # underflow, and for cancellation between two float64 dot products.
    dim = data.shape[1]
    scale = np.max(np.abs(tree.node_bounds[:, 0, :]))
    margin = 8 * (dim + 2) * np.finfo(np.float32).eps
    slack = 32 * (dim + 2) * dim * np.finfo(np.float64).eps * scale
    slack += np.sqrt(8 * (dim + 2) * np.finfo(np.float32).tiny)
    radii = np.empty(count, np.float64)
    candidates = np.empty((count, count), np.int32)
    sizes = np.zeros(count, np.int32)
    for u in range(count):
        a = components[roots[u]]
        radii[u] = np.sqrt(np.float64(upper[a])) * (1 + margin) + slack
        for v in range(count):
            # Opposite directions make -maxima[v,u] the minimum of v
            # projected on the axis pointing from u to v.
            if (
                components[roots[v]] != a
                and -maxima[v, u] - maxima[u, v] <= radii[u] * lengths[u, v]
            ):
                candidates[u, sizes[u]] = v
                sizes[u] += 1

    for i in range(len(data)):
        cap = upper[components[i]]
        if lower[i] >= cap:
            continue
        u = groups[i]
        # A fringe source is outside the projected interval. A possible
        # fringe target also requires the ordinary exact search.
        if u < 0 or (len(fringe) and fringe_bounds[i] < cap):
            continue
        for pos in range(sizes[u]):
            v = candidates[u, pos]
            gap = -maxima[v, u] - _project(data[i], centers[u], centers[v])
            if gap <= radii[u] * lengths[u, v]:
                break
        else:
            # All outside groups are too far. This proof survives merges.
            lower[i] = cap


@numba.njit(cache=NUMBA_CACHE)
def _nearest_external(tree, i, components, node_components, core, limit, stack, bounds):
    point = tree.data[i]
    component = components[i]
    best = np.int32(-1)
    size = 0
    node = 0
    while True:
        if node_components[node] != component:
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
                node, size = _descend(tree, node, point, limit, stack, bounds, size)
                if node >= 0:
                    continue
        while size:
            size -= 1
            if bounds[size] < limit:
                node = stack[size]
                break
        else:
            break
    return best, limit


@numba.njit(inline="always", cache=NUMBA_CACHE)
def _query_points(
    tree,
    components,
    node_components,
    core,
    targets,
    lower,
    upper,
    start,
    end,
    stack,
    bounds,
    recent,
):
    for pos in range(start, end):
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
        _query_points(
            tree,
            components,
            node_components,
            core,
            targets,
            lower,
            upper,
            start,
            min(start + block, len(core)),
            stack,
            bounds,
            recent,
        )


@numba.njit(cache=NUMBA_CACHE)
def _needs_batch_bounds(count, components, upper):
    # Early rounds are mostly mixed leaves. A second pass pays off late,
    # when a whole cluster can be missing a cached outgoing edge.
    if count > _LATE_COMPONENT_LIMIT:
        return False
    for c in components:
        if upper[c] == np.inf:
            return True
    return False


@numba.njit(cache=NUMBA_CACHE)
def _propagate_bounds(tree, components, node_components, targets, lower, upper):
    """Reduce certified mixed-leaf edges after all their writers have finished."""
    for rank in range((len(node_components) + 1) // 2):
        leaf = _leaf_at(tree, rank)
        if node_components[leaf] >= 0:
            continue
        for pos in range(tree.idx_start[leaf], tree.idx_end[leaf]):
            i = tree.idx_array[pos]
            j = targets[i]
            if j >= 0:
                a, b = components[i], components[j]
                upper[a] = min(upper[a], lower[i])
                upper[b] = min(upper[b], lower[i])


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _search_batch_pass(
    tree,
    components,
    node_components,
    excluded,
    core,
    minima,
    targets,
    lower,
    upper,
    mixed,
    homogeneous,
):
    """Share a shrinking radius across nearby points of one component."""
    block = 64
    n_leaves = (len(node_components) + 1) // 2
    for batch in numba.prange((n_leaves + block - 1) // block):
        stack = np.empty(_STACK_SIZE, np.int32)
        bounds = np.empty(_STACK_SIZE, np.float32)
        recent = np.full(256, -1, np.int32)
        start = batch * block
        for rank in range(start, min(start + block, n_leaves)):
            leaf = _leaf_at(tree, rank)
            c = node_components[leaf]
            if c < 0:
                if not mixed:
                    continue
                _query_points(
                    tree,
                    components,
                    excluded,
                    core,
                    targets,
                    lower,
                    upper,
                    tree.idx_start[leaf],
                    tree.idx_end[leaf],
                    stack,
                    bounds,
                    recent,
                )
                continue
            if not homogeneous:
                continue

            # The smaller leaves in 1-3D can be paired. Siblings are always
            # in the same even-sized block, so only the left one does work.
            query = leaf
            if (
                tree.data.shape[1] <= 3
                and leaf > 0
                and node_components[_parent(tree, leaf)] == c
            ):
                if leaf % 2 == 0:
                    continue
                query = _parent(tree, leaf)

            cap = upper[c]
            slot = c % len(recent)
            prev = recent[slot]
            if prev >= 0 and components[prev] == c:
                cap = min(cap, lower[prev])
            i = _query_batch(
                tree,
                query,
                components,
                excluded,
                core,
                minima,
                targets,
                lower,
                cap,
                stack,
                bounds,
            )
            if i >= 0:
                recent[slot] = i


@numba.njit(cache=NUMBA_CACHE)
def _search_batches(
    tree,
    components,
    node_components,
    core,
    minima,
    targets,
    lower,
    upper,
    split=False,
    filter_nodes=True,
):
    # Freeze target exclusions before workers update lower bounds. Source
    # batching must still use the true partition, even for excluded leaves.
    excluded = node_components
    if filter_nodes:
        excluded = _reference_exclusions(
            tree, components, node_components, lower, upper
        )
    # Mixed leaves straddle component boundaries. Search them first when
    # their edges can seed missing caps for entire homogeneous subtrees.
    # Both passes read frozen caps and write disjoint sets of source rows.
    if split:
        _search_batch_pass(
            tree,
            components,
            node_components,
            excluded,
            core,
            minima,
            targets,
            lower,
            upper,
            True,
            False,
        )
        _propagate_bounds(tree, components, node_components, targets, lower, upper)
    _search_batch_pass(
        tree,
        components,
        node_components,
        excluded,
        core,
        minima,
        targets,
        lower,
        upper,
        not split,
        True,
    )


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


@numba.njit(cache=NUMBA_CACHE)
def _retry_weighted_core(data, retry_tree, i, k, sample_weights, threshold):
    # The width bound counts positive weights. Zero-weight points can fill
    # the entire prefix, so search again without them for this core only.
    distances = np.full(min(k, len(sample_weights)), np.inf, np.float32)
    ids = np.full(len(distances), -1, np.int32)
    _query_point(
        retry_tree,
        data[i],
        distances,
        ids,
        np.empty(_STACK_SIZE, np.int32),
        np.empty(_STACK_SIZE, np.float32),
    )
    # Wide queries return a heap.
    total = 0.0
    for pos in np.argsort(distances):
        if ids[pos] < 0:
            break
        total += sample_weights[ids[pos]]
        if total >= threshold:
            return distances[pos]
    # As with a full-width query, clamp an unreachable rank to the last point.
    farthest = np.float32(0)
    for j in range(len(data)):
        farthest = max(farthest, rdist(data[i], data[j]))
    return farthest


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _retry_weighted_cores(data, retry_tree, weights, cores, k, threshold):
    for i in numba.prange(len(cores)):
        if cores[i] < 0:
            cores[i] = _retry_weighted_core(
                data, retry_tree, i, k, weights, threshold
            )


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def sample_weight_core_distance(
    distances, neighbors, sample_weights, min_samples, tree=None
):
    core_distances = np.zeros(distances.shape[0], dtype=np.float32)
    for i in numba.prange(distances.shape[0]):
        total_weight = 0.0
        j = 0
        while total_weight < min_samples + 1 and j < neighbors.shape[1]:
            total_weight += sample_weights[neighbors[i, j]]
            j += 1

        if (
            tree is not None
            and total_weight < min_samples + 1
            and j < len(sample_weights)
        ):
            core_distances[i] = -1
        else:
            core_distances[i] = distances[i, j - 1]

    if tree is not None and np.any(core_distances < 0):
        positive = sample_weights > 0
        retry_weights = sample_weights[positive]
        dim = tree.data.shape[1]
        retry_tree = _build_kdtree(
            tree.data[positive], 10 if dim <= 3 else 20 if dim <= 5 else 40
        )
        _retry_weighted_cores(
            tree.data, retry_tree, retry_weights, core_distances,
            neighbors.shape[1], min_samples + 1,
        )

    return core_distances


def _query_width(k, dim):
    """Include self and a few extra neighbors for later Boruvka rounds."""
    # A wider search pays off at small k in low dimensions. Above these
    # ranges the added kNN work outweighed the saved component queries.
    # In 5D, retaining more than five points is costly even for small k.
    if dim == 5:
        return max(5, k) + 1
    extra = 0
    if dim < 5:
        if k <= 2:
            extra = 6 if dim <= 2 else 4
        elif k <= 5:
            extra = 4 if dim <= 2 else 2
        elif k <= 10 and dim <= 2:
            extra = 2
    return k + 1 + extra


def _build_sesqui_tree(data, min_samples, sample_weights=None):
    """Select the tree for both the initial neighbors and the MST rounds."""
    dim = data.shape[1]
    # Weighted queries can require a wider list than min_samples implies.
    # Use the adaptive layout only for the small screened candidate lists.
    if sample_weights is None and (
        (dim == 4 and min_samples <= 9) or (dim == 5 and min_samples <= 15)
    ):
        # A cap near 50 balances box visits against candidate scans. Actual
        # leaf occupancy depends on the local distribution of the points.
        return _build_adaptive_kdtree(data, 52)
    return build_kdtree(data, leaf_size=10 if dim <= 3 else 20 if dim <= 5 else 40)


def _query_neighbors(tree, k, leaf_queries=True):
    if k > _SELF_QUERY_WIDTH:
        return parallel_tree_query(tree, tree.data, k=k, output_rdist=True)
    if leaf_queries and tree.data.shape[1] <= 5:
        return _leaf_self_query(tree, k)
    mode = _self_query_mode(tree, k)
    if mode != _PACKED_QUERY:
        return _blocked_self_query(tree, k, mode == _PRUNED_QUERY)
    return _packed_self_query(tree, k)


def _neighbors_with_self(tree, k, leaf_queries):
    """Return squared distances and reserve column zero for self, even on ties."""
    distances, neighbors = _query_neighbors(tree, k, leaf_queries)
    _reserve_self(distances, neighbors)
    return distances, neighbors


@numba.njit(cache=NUMBA_CACHE)
def _reserve_self(distances, neighbors):
    k = neighbors.shape[1]
    # A self-query need not return its own ID first (or at all) among
    # zero-distance ties. Reserve column zero for it before slicing it away.
    for i in range(len(neighbors)):
        if neighbors[i, 0] != i:
            for col in range(1, k):
                if distances[i, col] != 0:
                    break
                if neighbors[i, col] == i:
                    neighbors[i, col] = neighbors[i, 0]
                    break
            neighbors[i, 0] = i


def _boruvka_mst(tree, min_samples, sample_weights, leaf_queries):
    """Share initialization, bounds and component merges across both traversals."""
    n, dim = tree.data.shape
    # Match the former int64 entry point for NumPy integer arguments too.
    min_samples = int(min_samples)
    weighted = sample_weights.shape[0] > 1
    euclidean = not weighted and min_samples <= 1
    if weighted:
        min_weight = float(sample_weights[sample_weights > 0.0].min())
        k = min(n, int(np.ceil((min_samples + 1) / min_weight)) + 1)
    else:
        k = min(n, _query_width(max(min_samples, 1), dim))

    # Both traversals can share distances within the home leaf during kNN.
    distances, neighbors = _neighbors_with_self(tree, k, True)

    if weighted:
        core = sample_weight_core_distance(
            distances, neighbors, sample_weights, min_samples, tree
        )
    elif min_samples >= n:
        # No kth other neighbor exists. All MR distances are infinite,
        # so every spanning tree is optimal.
        edges = np.empty((n - 1, 3), dtype=np.float64)
        edges[:, 0] = 0
        edges[:, 1] = np.arange(1, n)
        edges[:, 2] = np.inf
        return edges, neighbors[:, 1:], np.full(n, np.inf, dtype=np.float32)
    elif euclidean:
        core = np.zeros(n, dtype=np.float32)
    else:
        # Extra neighbors accelerate the MST without changing the core rank.
        core = distances[:, min_samples].copy()

    output_k = k - 1 if weighted else max(min_samples, 1)
    if leaf_queries:
        run = _batched_mst if dim <= 5 else _leaf_mst
    elif _projection_dimension(dim):
        run = _projected_mst
    else:
        run = _point_mst
    return run(tree, distances, neighbors, core, euclidean, output_k)


def _make_mst(*, leaf_queries=False, batched=False, allow_projections=True):
    # These choices are fixed for every round of a fit. Keep one merge loop
    # but compile only the traversal that the caller will actually use.
    @numba.njit(cache=NUMBA_CACHE)
    def run(tree, distances, neighbors, core, euclidean, output_k):
        n, k = neighbors.shape
        edges = np.empty((n - 1, 3), dtype=np.float64)
        disjoint_set = ds_rank_create(n)
        initial_edges = initialize_boruvka_from_knn(
            neighbors, distances, core, disjoint_set, euclidean, edges
        )
        count = len(initial_edges)
        components = np.arange(n, dtype=np.int32)
        node_components = np.full(tree.idx_start.size, -1, dtype=np.int32)
        best = np.empty(n, dtype=np.int32)
        # At k=1 the returned cores are zero, but the nearest other point
        # already supplies a tighter lower bound on any future outgoing edge.
        lower = distances[:, 1].copy() if euclidean else core.copy()
        targets = np.full(n, -1, dtype=np.int32)
        upper = np.empty(n, dtype=np.float32)
        projections = None
        # Keep the array passed into the parallel kernel a concrete Numba type.
        minima = _node_min_cores(tree, core) if leaf_queries else np.empty(0, np.float32)
        while count < n - 1:
            update_component_vectors(
                tree, disjoint_set, node_components, components, reuse=True
            )
            _refresh_bounds(components, targets, lower, upper, neighbors, distances, core)
            seed = False
            if allow_projections:
                # In 5D the projection fringe can require a quadratic number of
                # checks. On large batches with finite caps, prefer the tree.
                # Keep the existing policy on small inputs and reuse built filters.
                seed = (
                    batched
                    and projections is None
                    and _needs_batch_bounds(n - count, components, upper)
                )
                if (
                    projections is None
                    and (not batched or n < 32768 or seed)
                    and _use_projections(
                        tree.data.shape[1], n - count, components, lower, upper
                    )
                ):
                    projections = _component_projections(
                        tree.data, components, n - count, core
                    )
                if projections is not None:
                    _prune_by_projection(tree, components, core, lower, upper, projections)
            # In higher dimensions the larger boxes admit too many pairs.
            # Keep independent point radii in the shared traversal there.
            if batched:
                _search_batches(
                    tree,
                    components,
                    node_components,
                    core,
                    minima,
                    targets,
                    lower,
                    upper,
                    seed and projections is None,
                    n - count <= _LATE_COMPONENT_LIMIT,
                )
            elif leaf_queries:
                _search_leaves(
                    tree, components, node_components, core, minima, targets, lower, upper
                )
            else:
                # Freeze exclusions before workers update their point bounds.
                # Keep the true subtree membership intact for the next round.
                excluded = node_components
                if n - count <= _LATE_COMPONENT_LIMIT:
                    excluded = _reference_exclusions(
                        tree, components, node_components, lower, upper
                    )
                _search(tree, components, excluded, core, targets, lower, upper)
            before = count
            count = _merge(disjoint_set, components, targets, lower, best, edges, count)
            if before == count:
                raise ValueError("Boruvka found no finite outgoing edge")

        edges[:, 2] = np.sqrt(edges[:, 2])
        result = neighbors[:, 1 : output_k + 1]
        if k > output_k + 1:
            # Do not retain the wider working buffer in the fitted estimator.
            result = result.copy()
        return edges, result, np.sqrt(core)

    return run


_point_mst = _make_mst(allow_projections=False)
_projected_mst = _make_mst()
_leaf_mst = _make_mst(leaf_queries=True)
_batched_mst = _make_mst(leaf_queries=True, batched=True)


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
    of the existing interface. Numba controls the worker count.
    """
    return _boruvka_mst(tree, min_samples, sample_weights, False)


def parallel_boruvka_sesqui(
    tree,
    n_threads,
    min_samples=10,
    sample_weights=np.zeros(1, dtype=np.float32),
    reproducible=False,
):
    """Exact Borůvka using leaf queries with deterministic component bounds."""
    return _boruvka_mst(tree, min_samples, sample_weights, True)
