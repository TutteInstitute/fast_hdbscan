"""Approximate mutual-reachability Boruvka on a PyNNDescent index.

The local rounds assume the stored rows are exact kNN lists. A component
can take its best edge if no unseen neighbor could improve it. Defer the
other components, which often get absorbed without needing a search.

For the remaining cuts, use the index's RP leaf orders as entry points
and run best-first search on *pairs* of vertices. An ordinary point query
can return only internal neighbors for any k below the component size.
Here every search state crosses the cut, even on disconnected indexes.
"""

import numbers

import numba
import numpy as np

from pynndescent.distances import fast_distance_alternatives, named_distances
from pynndescent.utils import check_and_mark_visited

from .boruvka import _join
from .disjoint_set import ds_find, ds_rank_create
from .nndescent import build_knn_graph
from .variables import NUMBA_CACHE


@numba.njit(cache=NUMBA_CACHE)
def _local_candidates(ids, distances, core, labels, cursor, n_components):
    """Find the best known outgoing edge and a bound for unseen edges."""
    best = np.full((n_components, 3), np.inf)
    lower = np.full(n_components, np.inf)
    for i in range(len(labels)):
        c = labels[i]
        lower[c] = min(lower[c], distances[i, -1])
        if core[i] >= best[c, 2]:
            continue
        # Once an edge is internal it stays internal. The row is sorted
        # by raw distance, not by reachability, so keep looking past a
        # neighbor with a high core distance.
        for p in range(cursor[i], ids.shape[1]):
            d = distances[i, p]
            if d >= best[c, 2]:
                break
            j = ids[i, p]
            if labels[j] == c:
                if p == cursor[i]:
                    cursor[i] += 1
                continue
            w = max(d, core[i], core[j])
            if w < best[c, 2]:
                best[c, 0], best[c, 1], best[c, 2] = i, j, w
    return best, lower


@numba.njit(cache=NUMBA_CACHE)
def _contract(forest, labels, best, lower, edges, count):
    for c in range(len(best)):
        if best[c, 2] <= lower[c] and np.isfinite(best[c, 2]):
            u, v = int(best[c, 0]), int(best[c, 1])
            count = _join(forest, edges, count, u, v, best[c, 2])

    # Compact labels keep the per-tree search buffers proportional to
    # the number of remaining components.
    component = np.full(len(labels), -1, np.int32)
    size = 0
    for i in range(len(labels)):
        root = ds_find(forest, i)
        if component[root] == -1:
            component[root] = size
            size += 1
        labels[i] = component[root]
    return count


def _leaf_orders(index, n):
    """Construction leaves are padded arrays in 0.7+, trees in 0.6."""
    leaves = getattr(index, "_rp_forest", None)
    if leaves is not None:
        if not isinstance(leaves, np.ndarray):
            from pynndescent.rp_trees import rptree_leaf_array

            leaves = rptree_leaf_array(leaves)
        points = leaves[leaves >= 0]
        if points.size and points.size % n == 0:
            return points.astype(np.int32, copy=False).reshape(-1, n)
    # Any permutation meets every nontrivial cut. This also works with
    # indexes that discard their construction forest.
    return np.arange(n, dtype=np.int32).reshape(1, n)


@numba.njit(cache=NUMBA_CACHE)
def _reverse_arcs(ids):
    """Add reverse paths to points unreachable via outgoing kNN arcs."""
    n = len(ids)
    offsets = np.zeros(n + 1, np.intp)
    for i in range(n):
        for j in ids[i]:
            offsets[j + 1] += 1
    offsets = np.cumsum(offsets)
    cursor = offsets.copy()
    adjacent = np.empty(ids.size, np.int32)
    for i in range(n):
        for j in ids[i]:
            adjacent[cursor[j]] = i
            cursor[j] += 1
    return offsets, adjacent


@numba.njit(inline="always")
def _offer(best, c, i, j, w):
    if w < best[c, 2]:
        best[c, 0], best[c, 1], best[c, 2] = i, j, w


@numba.njit(cache=NUMBA_CACHE)
def _incoming_candidates(ids, distances, core, labels, cursor, best):
    # Unresolved cuts can have a cheaper incoming arc than anything
    # stored in their own rows. Most cursors are already at the end.
    for i in range(len(ids)):
        for p in range(cursor[i], ids.shape[1]):
            j = ids[i, p]
            if labels[i] != labels[j]:
                _offer(best, labels[j], j, i, max(core[i], core[j], distances[i, p]))


@numba.njit(inline="always")
def _probe(seeds, data, dist, labels, core, i, j):
    d = dist(data[i], data[j])
    if np.isfinite(d):
        w = max(core[i], core[j], d)
        _offer(seeds, labels[i], i, j, w)
        _offer(seeds, labels[j], j, i, w)


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _seed_cuts(orders, data, dist, labels, core, best, k):
    # Keep the best known kNN edge as a separate start for mixed cuts.
    seeds = np.full((len(orders) + 1, len(best), 3), np.inf)
    seeds[-1] = best
    for t in numba.prange(len(orders)):
        order = orders[t]
        # Long jumps prevent the same adjacent clusters from monopolizing
        # every tree when the leaf orders contain long homogeneous runs.
        for p in range(len(order)):
            i = order[p]
            for r in range(2 if len(best) > 64 else 1):
                # Multiplicative hashing scatters probes independently of
                # the number of rows, including when it is a power of two.
                h = ((p + r * len(order)) * 2654435761 + 2246822519 * t) & 0xFFFFFFFF
                j = order[(h * len(order)) >> 32]
                if labels[i] != labels[j]:
                    _probe(seeds[t], data, dist, labels, core, i, j)
        # With just one or two neighbors, the graph walk often stops
        # inside a tiny island. Also search a window in each leaf order.
        if k <= 2:
            for p in range(len(order)):
                i = order[p]
                for q in range(p + 1, min(p + 33, len(order))):
                    j = order[q]
                    if labels[i] != labels[j]:
                        _probe(seeds[t], data, dist, labels, core, i, j)
            continue
        # A run boundary in an RP tree gives a pair outside each
        # other's component. Probe further into homogeneous leaves too.
        for p in range(1, len(order)):
            a, b = labels[order[p - 1]], labels[order[p]]
            if a == b:
                continue
            for r in range(min(32, p, len(order) - p)):
                i, j = order[p - 1 - r], order[p + r]
                if labels[i] != a or labels[j] != b:
                    break
                _probe(seeds[t], data, dist, labels, core, i, j)
    return seeds


# PyNNDescent's graph_utils alternates batches of point queries between
# two fixed components. Here a single query can reach *any* component
# outside its cut. Bound both the number of switches and the work per
# query, even for ties, tiny components and very dense neighborhoods.
_EXPANSIONS = 8


@numba.njit(cache=NUMBA_CACHE)
def _search_pair(data, dist, labels, core, ids, offsets, adjacent, u, v, weight, seen):
    """Alternate best-first searches from each endpoint of a crossing edge."""
    c = labels[u]
    queue = np.empty(_EXPANSIONS, np.int32)
    costs = np.empty(_EXPANSIONS)
    for step in range(6):
        nearest, best = u, weight
        queue[0], costs[0] = u, weight
        check_and_mark_visited(seen, u)
        touched = [u >> 3]
        size = 1
        for limit in range(_EXPANSIONS - 1, -1, -1):
            if size == 0:
                break
            x = queue[0]
            size -= 1
            for r in range(size):
                queue[r], costs[r] = queue[r + 1], costs[r + 1]
            k = ids.shape[1]
            for p in range(k + offsets[x + 1] - offsets[x]):
                if p < k:
                    y = ids[x, p]
                else:
                    y = adjacent[offsets[x] + p - k]
                if (labels[y] == c) != (step % 2 == 0):
                    continue
                if check_and_mark_visited(seen, y):
                    continue
                touched.append(y >> 3)
                d = dist(data[y], data[v])
                if not np.isfinite(d):
                    continue
                w = max(core[y], core[v], d)
                if w < best:
                    best, nearest = w, y
                # At most 'limit' further pops. Keep just that many
                # promising vertices, sorted by mutual reachability.
                if size == limit and (limit == 0 or w >= costs[size - 1]):
                    continue
                r = min(size, limit - 1)
                while r > 0 and w < costs[r - 1]:
                    queue[r], costs[r] = queue[r - 1], costs[r - 1]
                    r -= 1
                queue[r], costs[r] = y, w
                size = min(size + 1, limit)
        for byte in touched:
            seen[byte] = 0
        if step and best >= weight:
            break
        weight = best
        u, v = v, nearest
    return weight, u, v


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _search_cuts(
    data, dist, labels, core, ids, offsets, adjacent, orders, best, n_threads
):
    seeds = _seed_cuts(orders, data, dist, labels, core, best, ids.shape[1])
    for worker in numba.prange(n_threads):
        seen = np.zeros((len(labels) + 7) // 8, np.uint8)
        for task in range(worker, len(seeds) * len(best), n_threads):
            t = task // len(best)
            c = task % len(best)
            if np.isfinite(seeds[t, c, 2]):
                u, v = int(seeds[t, c, 0]), int(seeds[t, c, 1])
                w, i, j = _search_pair(
                    data,
                    dist,
                    labels,
                    core,
                    ids,
                    offsets,
                    adjacent,
                    u,
                    v,
                    seeds[t, c, 2],
                    seen,
                )
                seeds[t, c, 0], seeds[t, c, 1], seeds[t, c, 2] = i, j, w

    # Reduce in a fixed order. Every edge is eligible on both cuts.
    for t in range(len(seeds)):
        for c in range(len(best)):
            if np.isfinite(seeds[t, c, 2]):
                i, j = int(seeds[t, c, 0]), int(seeds[t, c, 1])
                _offer(best, labels[i], i, j, seeds[t, c, 2])
                _offer(best, labels[j], j, i, seeds[t, c, 2])


def _boruvka(index, ids, distances, core, dist):
    n = len(core)
    edges = np.empty((n - 1, 3), np.float64)
    forest = ds_rank_create(n)
    labels = np.arange(n, dtype=np.int32)
    cursor = np.zeros(n, np.int32)
    count = 0
    orders = None
    while count < n - 1:
        best, lower = _local_candidates(ids, distances, core, labels, cursor, n - count)
        # Avoid a long tail of local rounds that absorb only one point.
        # With >= 1/4 of cuts ready, contraction removes >= 1/8 of roots.
        if 4 * np.count_nonzero(best[:, 2] <= lower) < len(best):
            if orders is None:
                orders = _leaf_orders(index, n)
                offsets, adjacent = _reverse_arcs(ids)
            _incoming_candidates(ids, distances, core, labels, cursor, best)
            _search_cuts(
                index._raw_data,
                dist,
                labels,
                core,
                ids,
                offsets,
                adjacent,
                orders,
                best,
                numba.get_num_threads(),
            )
            if not np.isfinite(best[:, 2]).all():
                raise ValueError("No finite outgoing edge found for a component.")
            lower.fill(np.inf)
        count = _contract(forest, labels, best, lower, edges, count)
    return edges


@numba.njit(cache=NUMBA_CACHE)
def _repair_rows(data, dist, ids, distances, cosine=False, rerank=False):
    """Repair missing neighbors and reconcile index and search distances."""
    for i in range(len(data)):
        # The fast cosine transform clips nonpositive similarities. Use
        # actual cosine for those rows, including antipodal vectors.
        rescore = rerank or (cosine and (distances[i, -1] >= 1 or distances[i, 0] < 0))
        for p in range(ids.shape[1]):
            j = ids[i, p]
            if j < 0 or j == i or not np.isfinite(distances[i, p]):
                # Only malformed rows need a full scan. Do not let a
                # padding sentinel become a real Python negative index.
                row = np.full(len(data), np.inf)
                for q in range(len(data)):
                    if q != i:
                        row[q] = dist(data[i], data[q])
                order = np.argsort(row)
                for s in range(ids.shape[1]):
                    ids[i, s] = order[s]
                    distances[i, s] = row[order[s]]
                if not np.isfinite(distances[i, -1]):
                    raise ValueError(
                        "Insufficient finite distances for the neighbor graph."
                    )
                break
        else:
            if rescore:
                for p in range(ids.shape[1]):
                    distances[i, p] = dist(data[i], data[ids[i, p]])
                    if not np.isfinite(distances[i, p]):
                        raise ValueError("Expected finite neighbor distances.")
                order = np.argsort(distances[i])
                ids[i] = ids[i, order]
                distances[i] = distances[i, order]


def nndescent_mst(data, min_samples, metric, metric_kwds, knn_k, random_state):
    """Build one index and return a finite tree in the original row order."""
    n = len(data)
    if not isinstance(min_samples, numbers.Integral) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer.")
    if n == 1:
        return np.empty((0, 3)), np.empty((1, 0), np.int32), np.full(1, np.inf)
    if min_samples >= n:
        raise ValueError(
            "algorithm='boruvka_nndescent' requires min_samples < n_samples."
        )
    if knn_k is None:
        knn_k = max(3 * min_samples, 15)
    if not isinstance(knn_k, numbers.Integral) or knn_k < 1:
        raise ValueError("knn_k must be a positive integer.")
    k = min(n - 1, max(min_samples, knn_k))
    index, ids, distances = build_knn_graph(data, k, metric, metric_kwds, random_state)
    # The public graph has already had distance corrections applied. Use
    # actual distances for new pairs too (e.g. Euclidean, not squared).
    dist = index._distance_func
    if metric in fast_distance_alternatives:
        dist = named_distances[metric]
    proxy = getattr(index, "_is_proxy_distance", False)
    if proxy:
        dist = index._true_distance_func
    _repair_rows(index._raw_data, dist, ids, distances, metric == "cosine", proxy)
    core = np.zeros(n) if min_samples == 1 else distances[:, min_samples - 1].copy()
    edges = _boruvka(index, ids, distances, core, dist)
    return edges, ids[:, :min_samples].copy(), core
