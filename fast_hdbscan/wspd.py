"""Exact Euclidean and mutual-reachability MSTs via WSPD and MemoGFK.

Based on Wang, Yu, Gu and Shun (SIGMOD 2021), sections 3.1 and 3.2.
All bounds, core distances and edge weights are squared until the API boundary.
"""

from collections import namedtuple

import numba
import numpy as np

from .boruvka import _build_sesqui_tree, _join, _neighbors_with_self
from .disjoint_set import ds_find, ds_rank_create
from .mst_sort import sort_mst_edges
from .numba_kdtree import _introselect, _left_child, _scan_bounds
from .variables import NUMBA_CACHE


_PairTree = namedtuple(
    "_PairTree",
    "data idx_array idx_start idx_end children bounds diameter core minimum maximum roots depth",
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
def _box_bounds(tree, a, b):
    # Use the same float32 accumulation order for gaps, diameters, and
    # point distances. Each term bounds the corresponding pointwise term.
    lower = np.float32(0)
    upper = np.float32(0)
    for j in range(tree.data.shape[1]):
        x = tree.bounds[0, a, j] - tree.bounds[1, b, j]
        y = tree.bounds[0, b, j] - tree.bounds[1, a, j]
        gap = max(np.float32(0), x, y)
        span = max(-x, -y)
        lower += gap * gap
        upper += span * span
    return lower, upper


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


@numba.njit(cache=NUMBA_CACHE)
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
            gap, _ = _box_bounds(tree, x, y)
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


@numba.njit(cache=NUMBA_CACHE)
def _components(tree, forest, labels):
    """Snapshot a component ID per homogeneous node, or -1 for a mixed node."""
    for node in range(len(labels) - 1, -1, -1):
        left = tree.children[node]
        if left < 0:
            labels[node] = ds_find(forest, tree.idx_array[tree.idx_start[node]])
        else:
            labels[node] = labels[left] if labels[left] == labels[left + 1] else -1


@numba.njit(cache=NUMBA_CACHE)
def _walk(tree, labels, beta, low, high, cursor, stride, stack, top, edges):
    """One resumable DFS. An empty buffer requests the GETRHO pass."""
    get_rho = len(edges) == 0
    count = 0
    cross_stack = np.empty_like(stack)
    while top or cursor < len(tree.roots):
        if not top:
            root = tree.roots[cursor]
            cursor += stride
            if labels[root] >= 0:
                continue
            left = tree.children[root]
            stack[0, 0], stack[0, 1] = left, left + 1
            top = 1
        top -= 1
        a, b = stack[top, 0], stack[top, 1]
        if labels[a] >= 0 and labels[a] == labels[b]:
            continue
        size = (tree.idx_end[a] - tree.idx_start[a]) + (
            tree.idx_end[b] - tree.idx_start[b]
        )
        if get_rho and size <= beta:
            continue
        gap, span = _box_bounds(tree, a, b)
        lower = max(gap, tree.minimum[a], tree.minimum[b])
        if lower >= high or max(span, tree.maximum[a], tree.maximum[b]) < low:
            continue
        if not _separated(tree, a, b, gap, lower):
            top = _split(tree, a, b, stack, top)
        elif get_rho:
            high = lower
        elif size <= beta:
            if size == 2:
                i = tree.idx_array[tree.idx_start[a]]
                j = tree.idx_array[tree.idx_start[b]]
                u, v, weight = min(i, j), max(i, j), lower
            else:
                u, v, weight = _closest(tree, a, b, lower, high, cross_stack)
            if low <= weight < high:
                edges[count, 0], edges[count, 1], edges[count, 2] = u, v, weight
                count += 1
                if count == len(edges):
                    break
    return high, cursor, top, count


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _next_bound(tree, labels, beta, stacks):
    high = np.float32(np.inf)
    for t in numba.prange(len(stacks)):
        bound, _, _, _ = _walk(
            tree,
            labels,
            beta,
            np.float32(0),
            np.float32(np.inf),
            np.intp(t),
            len(stacks),
            stacks[t],
            0,
            np.empty((0, 3), np.float64),
        )
        high = min(high, bound)
    return high


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _collect(tree, labels, beta, low, high, cursors, stacks, tops, buffers):
    counts = np.empty(len(stacks), np.intp)
    for t in numba.prange(len(stacks)):
        _, cursors[t], tops[t], counts[t] = _walk(
            tree,
            labels,
            beta,
            low,
            high,
            cursors[t],
            len(stacks),
            stacks[t],
            tops[t],
            buffers[t],
        )
    return counts


@numba.njit(cache=NUMBA_CACHE)
def _merge(forest, output, count, edges):
    for i in range(len(edges)):
        if count == len(output):
            break
        count = _join(
            forest, output, count, int(edges[i, 0]), int(edges[i, 1]), edges[i, 2]
        )
    return count


def _all_candidates(tree):
    """Materialized WSPD reference for small inputs and differential tests."""
    n = len(tree.data)
    if n > 2048:
        raise ValueError("The materialized WSPD reference is limited to 2048 points.")
    edges = np.empty((n * (n - 1) // 2, 3), np.float64)
    labels = np.full(len(tree.children), -1, np.int32)
    stack = np.empty((2 * tree.depth + 1, 2), np.intp)
    _, _, _, count = _walk(
        tree, labels, n, np.float32(0), np.float32(np.inf), 0, 1, stack, 0, edges
    )
    return edges[:count]


def _memo_gfk(tree, *, block_size=None, stats=None):
    """Kruskal on increasing half-open weight intervals, with a persistent forest."""
    n = len(tree.data)
    forest = ds_rank_create(n)
    output = np.empty((n - 1, 3), np.float64)
    labels = np.empty(len(tree.children), np.int32)
    # A split advances one of the two descents. Never store a stack per point.
    tasks = min(32, 1 + n // 512)
    stacks = np.empty((tasks, 2 * tree.depth + 1, 2), np.intp)
    if block_size is None:
        block_size = max(64, 4 * n // tasks)
    elif block_size < 1:
        raise ValueError("block_size must be positive.")
    buffers = np.empty((tasks, block_size, 3), np.float64)
    count = 0
    low = np.float32(0)
    beta = 2
    while count < n - 1:
        _components(tree, forest, labels)
        high = (
            np.float32(np.inf)
            if beta >= n
            else np.float32(_next_bound(tree, labels, beta, stacks))
        )
        if high > low:
            cursors = np.arange(tasks, dtype=np.intp)
            tops = np.zeros(tasks, np.intp)
            pending = np.empty((0, 3), np.float64)
            while True:
                counts = _collect(
                    tree, labels, beta, low, high, cursors, stacks, tops, buffers
                )
                parts = [pending] + [
                    buffers[t, :size] for t, size in enumerate(counts) if size
                ]
                edges = sort_mst_edges(np.concatenate(parts))
                done = not np.any(tops) and np.all(cursors >= len(tree.roots))
                if stats is not None:
                    stats.append(
                        (beta, float(low), float(high), int(counts.sum()), len(edges))
                    )
                if done:
                    count = _merge(forest, output, count, edges)
                    break
                # A partial interval is unordered relative to its remainder.
                # Retain its minimum spanning forest: any discarded edge has
                # a path of earlier edges even after more candidates arrive.
                pending = np.empty_like(output)
                kept = _merge(ds_rank_create(n), pending, 0, edges)
                pending = pending[:kept]
            low = high
        if np.isinf(high) and count < n - 1:
            raise RuntimeError("WSPD candidates did not span the input.")
        beta *= 2
    return output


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
    edges = _memo_gfk(tree)
    np.sqrt(edges[:, 2], out=edges[:, 2])
    return edges, neighbors, np.sqrt(tree.core)
