"""Exact Euclidean and mutual-reachability MSTs via WSPD and MemoGFK.

Based on Wang, Yu, Gu and Shun (SIGMOD 2021), sections 3.1 and 3.2.
All bounds, core distances and edge weights are squared until the API boundary.
"""

from collections import namedtuple

import numba
import numpy as np

from .boruvka import _build_sesqui_tree, _neighbors_with_self
from .disjoint_set import ds_rank_create
from .mst_sort import sort_mst_edges
from .numba_kdtree import _introselect, _left_child, _scan_bounds
from .variables import NUMBA_CACHE


_PairTree = namedtuple(
    "_PairTree",
    "data idx_array idx_start idx_end children bounds diameter core minimum maximum roots depth",
)
_BatchStats = namedtuple(
    "_BatchStats", "band low high emitted sort_size cached_pairs overflows"
)


@numba.njit(cache=NUMBA_CACHE)
def _refine(tree, core):
    """Keep the query tree and subdivide its leaves down to singletons."""
    n, dim = tree.data.shape
    size = 2 * n - 1
    order = tree.idx_array.copy()
    start = np.empty(size, np.intp)
    end = np.empty(size, np.intp)
    children = np.full(size, -1, np.intp)
    bounds = np.empty((2, size, dim), np.float32)
    diameter = np.empty(size, np.float32)
    minimum = np.empty(size, np.float32)
    maximum = np.empty(size, np.float32)
    roots = np.empty(n - 1, np.intp)
    heights = np.zeros(size, np.int32)
    original = len(tree.is_leaf)
    start[:original] = tree.idx_start
    end[:original] = tree.idx_end
    bounds[:, :original] = tree.node_bounds
    result = _PairTree(
        tree.data,
        order,
        start,
        end,
        children,
        bounds,
        diameter,
        core,
        minimum,
        maximum,
        roots,
        0,
    )
    used = original
    count = 0
    for node in range(size):
        first, stop = start[node], end[node]
        if stop - first == 1:
            i = order[first]
            minimum[node] = maximum[node] = core[i]
            diameter[node] = 0
            bounds[0, node] = bounds[1, node] = tree.data[i]
            continue
        # Each unordered pair belongs to the two children of exactly one
        # ancestor. These sibling pairs are independent traversal roots.
        roots[count] = node
        count += 1
        lo, hi = bounds[0, node], bounds[1, node]
        if node >= original:
            _scan_bounds(result, first, stop, lo, hi)
        axis = 0
        span = np.float32(0)
        total = np.float32(0)
        for j in range(dim):
            delta = hi[j] - lo[j]
            total += delta * delta
            if delta > span:
                span, axis = delta, j
        diameter[node] = total
        if node < original and not tree.is_leaf[node]:
            children[node] = _left_child(tree, node)
        else:
            mid = (first + stop) // 2
            if stop - first > 2 and span > 0:
                _introselect(tree.data, order, axis, first, stop, mid)
            children[node] = used
            start[used], end[used] = first, mid
            start[used + 1], end[used + 1] = mid, stop
            used += 2

    for idx in range(n - 2, -1, -1):
        node = roots[idx]
        left = children[node]
        minimum[node] = min(minimum[left], minimum[left + 1])
        maximum[node] = max(maximum[left], maximum[left + 1])
        heights[node] = 1 + max(heights[left], heights[left + 1])
    return _PairTree(
        tree.data,
        order,
        start,
        end,
        children,
        bounds,
        diameter,
        core,
        minimum,
        maximum,
        roots,
        int(heights[0]),
    )


@numba.njit(inline="always")
def _box_gap(tree, a, b):
    # Use the same float32 accumulation order for gaps, diameters, and
    # point distances. Each term bounds the corresponding pointwise term.
    lower = np.float32(0)
    for j in range(tree.data.shape[1]):
        x = tree.bounds[0, a, j] - tree.bounds[1, b, j]
        y = tree.bounds[0, b, j] - tree.bounds[1, a, j]
        gap = max(np.float32(0), x, y)
        lower += gap * gap
    return lower


@numba.njit(inline="always")
def _separated(tree, a, b, gap, lower):
    # At any threshold admitting a cross edge, all active points on each
    # side connect internally. A single minimum cross edge therefore suffices.
    span = max(tree.diameter[a], tree.diameter[b])
    return gap >= span or lower >= max(span, tree.maximum[a], tree.maximum[b])


@numba.njit(inline="always")
def _split(tree, a, b, stack, top):
    if tree.children[a] < 0 or tree.diameter[b] > tree.diameter[a]:
        a, b = b, a
    left = tree.children[a]
    stack[top, 0], stack[top, 1] = left + 1, b
    stack[top + 1, 0], stack[top + 1, 1] = left, b
    return top + 2


@numba.njit(inline="always", cache=NUMBA_CACHE)
def _closest(tree, a, b, lower, high, stack):
    """Minimum mutual-reachability cross edge below high, in fixed DFS order."""
    best = high
    u = v = -1
    stack[0, 0], stack[0, 1] = a, b
    top = 1
    while top:
        top -= 1
        x, y = stack[top, 0], stack[top, 1]
        if (tree.idx_end[x] - tree.idx_start[x]) * (
            tree.idx_end[y] - tree.idx_start[y]
        ) > 32:
            gap = _box_gap(tree, x, y)
            if max(gap, tree.minimum[x], tree.minimum[y]) < best:
                top = _split(tree, x, y, stack, top)
            continue
        for p in range(tree.idx_start[x], tree.idx_end[x]):
            i = tree.idx_array[p]
            if tree.core[i] >= best:
                continue
            for q in range(tree.idx_start[y], tree.idx_end[y]):
                j = tree.idx_array[q]
                if tree.core[j] >= best:
                    continue
                distance = np.float32(0)
                for axis in range(tree.data.shape[1]):
                    delta = tree.data[i, axis] - tree.data[j, axis]
                    distance += delta * delta
                weight = max(distance, tree.core[i], tree.core[j])
                if weight < best:
                    u, v, best = min(i, j), max(i, j), weight
                    if best == lower:
                        return u, v, best
    return u, v, best


@numba.njit(inline="always")
def _root(parent, point):
    """Find a representative with path halving in the Kruskal inner loop."""
    while parent[point] != point:
        parent[point] = parent[parent[point]]
        point = parent[point]
    return point


@numba.njit(cache=NUMBA_CACHE)
def _components(tree, forest, labels):
    """Snapshot a component ID per homogeneous node, or -1 for a mixed node."""
    for node in range(len(labels) - 1, -1, -1):
        left = tree.children[node]
        if left < 0:
            i = tree.idx_array[tree.idx_start[node]]
            labels[node] = _root(forest.parent, i)
            # The next parallel pass can test point IDs with two reads.
            forest.parent[i] = labels[node]
        else:
            labels[node] = labels[left] if labels[left] == labels[left + 1] else -1


# Fixed KD-order regions give workers disjoint forests. Ignoring cross-region
# arcs or high-cost links can weaken the bounds, never exclude an MST edge.
_REGIONS = 4
_BUCKETS = 256
_KNNBounds = namedtuple("_KNNBounds", "labels limits")


@numba.njit(cache=NUMBA_CACHE)
def _connect_region(
    tree, neighbors, region, owner, ceiling, parent, size, height, link
):
    """Build a forest whose parent links have strictly bounded bottlenecks."""
    start = region * len(parent) // _REGIONS
    end = (region + 1) * len(parent) // _REGIONS
    heads = np.full(_BUCKETS, -1, np.int32)
    step = ceiling / _BUCKETS
    for pos in range(start, end):
        i = tree.idx_array[pos]
        if tree.core[i] < ceiling:
            bucket = min(_BUCKETS - 1, int(tree.core[i] / step))
            link[i] = heads[bucket]
            heads[bucket] = i

    # At each union all paths in the two components are already lighter
    # than limit. Thus limit also bounds a path between their roots. Keep
    # parent links intact until we have recorded all the merge thresholds.
    for bucket in range(_BUCKETS):
        limit = np.float32((bucket + 1) * step)
        i = heads[bucket]
        while i >= 0:
            x = i
            while parent[x] != x:
                x = parent[x]
            for col in range(min(5, neighbors.shape[1])):
                j = neighbors[i, col]
                if tree.core[j] >= limit or owner[j] != region:
                    continue
                y = j
                while parent[y] != y:
                    y = parent[y]
                if x == y:
                    continue
                # Recheck with _closest's accumulation order. Neither kNN
                # rounding nor an equal-weight edge may certify a shortcut.
                distance = np.float32(0)
                for axis in range(tree.data.shape[1]):
                    delta = tree.data[i, axis] - tree.data[j, axis]
                    distance += delta * delta
                if max(distance, tree.core[i]) >= limit:
                    continue
                if size[x] < size[y]:
                    x, y = y, x
                parent[y] = x
                size[x] += size[y]
                height[y] = limit
            i = link[i]

    # Compress paths only together with the maximum threshold along them.
    for pos in range(start, end):
        i = tree.idx_array[pos]
        x = i
        bound = height[i]
        while parent[x] != x:
            x = parent[x]
            bound = max(bound, height[x])
        parent[i] = x
        height[i] = bound


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _knn_bounds(tree, neighbors, scale):
    """Certify paths in the full graph without modifying Kruskal's forest."""
    n = len(tree.data)
    parent = np.arange(n, dtype=np.int32)
    size = np.ones(n, np.int32)
    height = np.zeros(n, np.float32)
    link = np.empty(n, np.int32)
    owner = np.empty(n, np.int32)
    for region in range(_REGIONS):
        for pos in range(region * n // _REGIONS, (region + 1) * n // _REGIONS):
            owner[tree.idx_array[pos]] = region
    # Limit the influence of sparse bridges on otherwise tight local bounds.
    ceiling = min(8.0 * np.float64(scale), np.finfo(np.float32).max)
    for region in numba.prange(_REGIONS):
        _connect_region(
            tree, neighbors, np.intp(region), owner, ceiling, parent, size, height, link
        )

    labels = np.empty(len(tree.children), np.int32)
    limits = np.empty(len(tree.children), np.float32)
    for node in range(len(labels) - 1, -1, -1):
        a = tree.children[node]
        if a < 0:
            i = tree.idx_array[tree.idx_start[node]]
            labels[node], limits[node] = parent[i], height[i]
        elif labels[a] == labels[a + 1]:
            labels[node] = labels[a]
            limits[node] = max(limits[a], limits[a + 1])
        else:
            labels[node], limits[node] = -1, np.inf
    return _KNNBounds(labels, limits)


@numba.njit(cache=NUMBA_CACHE)
def _walk(
    tree,
    labels,
    parents,
    low,
    high,
    stride,
    stack,
    top,
    edges,
    queue,
    head,
    size,
    cursor,
    saved,
    bounds,
):
    """Resolve one weight band, resuming mid-tree if the edge buffer filled.

    Each task owns a circular queue. Negative size requests a traversal
    from its original sibling pairs. Otherwise the input is the preceding
    band's unresolved pairs, starting at head. Append behind that input,
    reusing slots only after reading them.
    """
    capacity = len(queue)
    restart = size < 0
    stop = len(tree.roots) if restart else size
    tail = 0 if restart else head + size
    if tail >= capacity:
        tail -= capacity
    count = 0
    cross_stack = np.empty_like(stack)
    while top or cursor < stop:
        if top:
            top -= 1
            a, b = stack[top, 0], stack[top, 1]
        elif restart:
            root = tree.roots[cursor]
            cursor += stride
            if labels[root] >= 0:
                continue
            a = tree.children[root]
            b = a + 1
        else:
            pos = head + cursor
            if pos >= capacity:
                pos -= capacity
            a, b = queue[pos, 0], queue[pos, 1]
            cursor += 1
        if labels[a] >= 0 and labels[a] == labels[b]:
            continue
        lower = max(tree.minimum[a], tree.minimum[b])
        if lower < high:
            gap = _box_gap(tree, a, b)
            lower = max(gap, lower)
            # Every cross edge is at least lower. A strictly cheaper path
            # in the complete graph also exists in the WSPD graph at that
            # threshold. This excludes the pair even from future bands.
            if (
                bounds is not None
                and lower >= max(bounds.limits[a], bounds.limits[b])
                and bounds.labels[a] == bounds.labels[b]
            ):
                continue
            if lower < high:
                if not _separated(tree, a, b, gap, lower):
                    top = _split(tree, a, b, stack, top)
                    continue
                if tree.children[a] < 0 and tree.children[b] < 0:
                    i = tree.idx_array[tree.idx_start[a]]
                    j = tree.idx_array[tree.idx_start[b]]
                    u, v, weight = min(i, j), max(i, j), lower
                else:
                    u, v, weight = _closest(tree, a, b, lower, high, cross_stack)
                if weight < high:
                    # On a restart, smaller weights are already committed.
                    # The winning endpoints may also be connected even
                    # when one of their subtrees has mixed labels.
                    if weight >= low and parents[u] != parents[v]:
                        edges[count, 0], edges[count, 1], edges[count, 2] = u, v, weight
                        count += 1
                        if count == len(edges):
                            break
                    continue

        # Only a lower bound is known. Keep this entire pair for the
        # next band, including when the capped closest-edge search failed.
        if saved >= 0:
            unread = 0 if restart else stop - cursor
            if saved + unread >= capacity:
                # Never overwrite pending input. Finish this band normally
                # and restart only this task in the following band.
                saved = -1
            else:
                pos = tail + saved
                if pos >= capacity:
                    pos -= capacity
                queue[pos, 0], queue[pos, 1] = a, b
                saved += 1
    return count, cursor, top, saved


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _collect(
    tree,
    labels,
    parents,
    low,
    high,
    stacks,
    tops,
    buffers,
    queues,
    heads,
    sizes,
    cursors,
    saved,
    bounds,
):
    counts = np.empty(len(stacks), np.intp)
    for t in numba.prange(len(stacks)):
        counts[t], cursors[t], tops[t], saved[t] = _walk(
            tree,
            labels,
            parents,
            low,
            high,
            len(stacks),
            stacks[t],
            tops[t],
            buffers[t],
            queues[t],
            heads[t],
            sizes[t],
            cursors[t],
            saved[t],
            bounds,
        )
    return counts


@numba.njit(cache=NUMBA_CACHE)
def _merge(forest, output, count, edges):
    for i in range(len(edges)):
        if count == len(output):
            break
        u, v = int(edges[i, 0]), int(edges[i, 1])
        x, y = _root(forest.parent, u), _root(forest.parent, v)
        if x == y:
            continue
        # Link the two known representatives directly, without a second find.
        if forest.rank[x] < forest.rank[y]:
            x, y = y, x
        forest.parent[y] = x
        if forest.rank[x] == forest.rank[y]:
            forest.rank[x] += 1
        output[count, 0], output[count, 1], output[count, 2] = u, v, edges[i, 2]
        count += 1
    return count


def _all_candidates(tree):
    """Materialized WSPD reference for small inputs and differential tests."""
    n = len(tree.data)
    if n > 2048:
        raise ValueError("The materialized WSPD reference is limited to 2048 points.")
    edges = np.empty((n * (n - 1) // 2, 3), np.float64)
    labels = np.full(len(tree.children), -1, np.int32)
    stack = np.empty((2 * tree.depth + 1, 2), np.intp)
    count, _, _, _ = _walk(
        tree,
        labels,
        np.arange(n, dtype=np.int32),
        np.float32(0),
        np.float32(np.inf),
        1,
        stack,
        0,
        edges,
        np.empty((0, 2), np.int32),
        0,
        -1,
        0,
        0,
        None,
    )
    return edges[:count]


def _weight_limits(tree):
    """Batch by the observed distance scale instead of a second tree walk.

    Any increasing sequence ending at infinity is exact. The 60th percentile
    starts near the bulk of the core distances. For Euclidean MSTs (zero
    cores), use the smaller internal boxes to estimate the local scale.
    """
    rank = 3 * len(tree.core) // 5
    scale = np.partition(tree.core, rank)[rank]
    if scale == 0:
        spans = tree.diameter[tree.diameter > 0]
        if not len(spans):
            yield np.float32(np.inf)
            return
        rank = len(spans) // 4
        scale = np.partition(spans, rank)[rank]
    # Grow squared radii geometrically, bounding the number of passes even
    # for data with extreme outliers. No edge is excluded by this heuristic.
    limit = float(scale)
    for _ in range(12):
        if limit >= float(tree.diameter[0]):
            break
        yield np.float32(limit)
        limit *= 3.0
    yield np.float32(np.inf)


def _memo_gfk(tree, *, neighbors=None, block_size=None, cache_size=None, stats=None):
    """Kruskal over disjoint weight bands with bounded per-task frontiers."""
    n = len(tree.data)
    forest = ds_rank_create(n)
    output = np.empty((n - 1, 3), np.float64)
    labels = np.full(len(tree.children), -1, np.int32)
    # Fixed task ownership keeps the queue contents independent of scheduling.
    tasks = min(32, 1 + n // 512)
    stacks = np.empty((tasks, 2 * tree.depth + 1, 2), np.intp)
    if block_size is None:
        block_size = max(64, 4 * n // tasks)
    elif block_size < 1:
        raise ValueError("block_size must be positive.")
    if cache_size is None:
        # The 3D frontier is wider. In higher dimensions avoid reserving
        # more memory when tasks would typically overflow anyway.
        slots = 14 if tree.data.shape[1] == 3 else 4
        cache_size = slots * n // tasks
    elif cache_size < 0:
        raise ValueError("cache_size must be nonnegative.")
    # Float32 stores both squared weights and all integer IDs up to 2**24.
    dtype = np.float32 if n <= 2**24 else np.float64
    buffers = np.empty((tasks, block_size, 3), dtype)
    node_dtype = np.int32 if len(tree.children) <= 2**31 else np.intp
    queues = np.empty((tasks, cache_size, 2), node_dtype)
    heads = np.zeros(tasks, np.intp)
    sizes = np.full(tasks, -1, np.intp)
    count = 0
    low = np.float32(0)
    limits = list(_weight_limits(tree))
    bounds = None
    if neighbors is not None and np.isfinite(limits[0]):
        bounds = _knn_bounds(tree, neighbors, limits[0])
        # With the local paths certified, broader bands amortize traversal
        # and component snapshots without flooding the candidate buffers.
        limits = [
            np.float32(2.0 * float(h))
            for h in limits
            if 2.0 * float(h) < float(tree.diameter[0])
        ]
        limits.append(np.float32(np.inf))
    for band, high in enumerate(limits):
        cursors = np.where(sizes < 0, np.arange(tasks, dtype=np.intp), 0)
        ends = np.where(sizes < 0, len(tree.roots), sizes)
        tops = np.zeros(tasks, np.intp)
        saved = np.zeros(tasks, np.intp)
        pending = np.empty((0, 3), dtype)
        while True:
            counts = _collect(
                tree,
                labels,
                forest.parent,
                low,
                high,
                stacks,
                tops,
                buffers,
                queues,
                heads,
                sizes,
                cursors,
                saved,
                bounds,
            )
            parts = [pending] + [
                buffers[t, :size] for t, size in enumerate(counts) if size
            ]
            edges = sort_mst_edges(np.concatenate(parts))
            done = not np.any(tops) and np.all(cursors >= ends)
            if stats is not None:
                stats.append(
                    _BatchStats(
                        band,
                        float(low),
                        float(high),
                        int(counts.sum()),
                        len(edges),
                        int(np.maximum(sizes, 0).sum()),
                        int((saved < 0).sum()),
                    )
                )
            if done:
                count = _merge(forest, output, count, edges)
                break
            # A partial band is unordered relative to its remainder. Retain
            # its spanning forest until the complete band can be committed.
            pending = np.empty(output.shape, dtype)
            kept = _merge(ds_rank_create(n), pending, 0, edges)
            pending = pending[:kept]
        if count == n - 1:
            return output
        _components(tree, forest, labels)
        heads = np.where(sizes < 0, 0, heads + sizes)
        heads[heads >= cache_size] -= cache_size
        sizes = saved
        low = high
    raise RuntimeError("WSPD candidates did not span the input.")


def _prepare(data, min_samples):
    """Build the shared exact neighbor index, then refine it for the WSPD."""
    index = _build_sesqui_tree(data, min_samples)
    distances, ids = _neighbors_with_self(index, min_samples + 1, True)
    if not np.isfinite(distances[:, -1]).all():
        raise ValueError("Non-finite neighbor distance. Rescale the input data.")
    core = (
        np.zeros(len(data), np.float32)
        if min_samples == 1
        else distances[:, min_samples].copy()
    )
    tree = _refine(index, core)
    if not np.isfinite(tree.diameter[0]):
        raise ValueError("Non-finite squared diameter. Rescale the input data.")
    return tree, ids[:, 1:]


def wspd_mst(data, min_samples):
    """Compute an exact MST on dense, unweighted Euclidean input."""
    if min_samples < 1:
        raise ValueError("min_samples must be positive.")
    if len(data) == 1:
        return (
            np.empty((0, 3)),
            np.empty((1, 0), np.int32),
            np.full(1, np.inf, np.float32),
        )
    if min_samples >= len(data):
        raise ValueError("algorithm='wspd' requires min_samples < n_samples.")
    tree, neighbors = _prepare(data, min_samples)
    # The cheaper pair searches in 2D need a larger input to amortize
    # construction of the extra forest. These cutoffs only affect speed.
    n, dim = data.shape
    use_bounds = (dim == 2 and n >= 32768 and min_samples >= 5) or (
        3 <= dim <= 5 and n >= 4096 and min_samples >= 3
    )
    edges = _memo_gfk(tree, neighbors=neighbors if use_bounds else None)
    np.sqrt(edges[:, 2], out=edges[:, 2])
    return edges, neighbors, np.sqrt(tree.core)
