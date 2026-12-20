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

from pynndescent.distances import (
    fast_distance_alternatives,
    named_distances,
    squared_euclidean,
)
from pynndescent.kernels import _four_sqeuclidean
from pynndescent.utils import check_and_mark_visited, simple_heap_push

from .disjoint_set import ds_find, ds_rank_create, ds_union_by_rank
from .nndescent import build_knn_graph
from .variables import NUMBA_CACHE

_DEFAULT_REFINE_FRACTION = 0.02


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
def _contract(labels, best, lower, edges, count):
    # After the first round there are usually many fewer components
    # than points. Union only the current components, then relabel once.
    forest = ds_rank_create(len(best))
    for c in range(len(best)):
        if best[c, 2] <= lower[c] and np.isfinite(best[c, 2]):
            u, v = int(best[c, 0]), int(best[c, 1])
            left = ds_find(forest, labels[u])
            right = ds_find(forest, labels[v])
            if left != right:
                ds_union_by_rank(forest, left, right)
                edges[count, 0], edges[count, 1], edges[count, 2] = u, v, best[c, 2]
                count += 1

    component = np.full(len(best), -1, np.int32)
    size = 0
    for c in range(len(best)):
        root = ds_find(forest, c)
        if component[root] == -1:
            component[root] = size
            size += 1
        component[c] = component[root]
    for i in range(len(labels)):
        labels[i] = component[labels[i]]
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


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _core_risk(ids, distances, m):
    """Rank suspect rows using only their neighborhoods (m >= 3).

    A missed neighbor can inflate the m-th distance relative to nearby
    cores and open a gap just inside rank m. Discount this evidence
    when the retained row reaches well past the core radius.
    """
    scores = np.zeros(len(ids), np.float32)
    for i in numba.prange(len(ids)):
        core = distances[i, m - 1]
        tail = distances[i, -1]
        inner = distances[i, m - 3]
        if inner <= 0 or core < 0.8 * tail or not np.isfinite(tail):
            continue
        total = 0.0
        for p in range(m):
            total += distances[ids[i, p], m - 1]
        if total > 0:
            scores[i] = (core * m / total) * (core / tail) * (core / inner)
    return scores


@numba.njit(inline="always")
def _collect_new(seen, touched, end, neighbors):
    for j in neighbors:
        if not check_and_mark_visited(seen, j):
            touched[end] = j
            end += 1
    return end


@numba.njit(fastmath=True, inline="always")
def _batch_distances(x, i, touched, start, end, out):
    p = start
    while p + 4 <= end:
        out[p], out[p + 1], out[p + 2], out[p + 3] = _four_sqeuclidean(
            x[i], x, touched[p], touched[p + 1], touched[p + 2], touched[p + 3]
        )
        p += 4
    while p < end:
        out[p] = squared_euclidean(x[i], x[touched[p]])
        p += 1


@numba.njit(parallel=True, cache=NUMBA_CACHE, fastmath=True)
def _refine_rows(
    x,
    ids,
    distances,
    rows,
    offsets,
    adjacent,
    m,
    threads,
    n_probes,
    n_bridges,
    max_incoming,
):
    """Search from a frozen graph. Each worker writes only its own copies."""
    k = ids.shape[1]
    new_ids = ids[rows]
    new_ds = distances[rows]
    for t in numba.prange(threads):
        seen = np.zeros((len(ids) + 7) // 8, np.uint8)
        touched = np.empty(1 + k + n_probes * k + n_bridges * max_incoming, np.int32)
        squared = np.empty(len(touched), np.float32)
        frontier = np.empty(n_bridges, np.int32)
        costs = np.empty(n_bridges, np.float32)
        for h in range(t * len(rows) // threads, (t + 1) * len(rows) // threads):
            i = rows[h]
            check_and_mark_visited(seen, i)
            touched[0] = i
            start = _collect_new(seen, touched, 1, ids[i])

            # Use the nearest unseen two-hop neighbors as bridges even
            # if none of them improve the core distance directly.
            mid = start
            for j in ids[i, :n_probes]:
                mid = _collect_new(seen, touched, mid, ids[j])
            _batch_distances(x, i, touched, start, mid, squared)
            frontier.fill(-1)
            costs.fill(np.inf)
            for p in range(start, mid):
                if squared[p] < costs[0]:
                    simple_heap_push(costs, frontier, squared[p], touched[p])

            # On the third hop, follow only incoming arcs. This can
            # reach points that occur on no other outgoing lists.
            # Spread the budget over a hub's whole list, which is
            # ordered by input index, not distance.
            end = mid
            for j in frontier:
                if j >= 0:
                    a, b = offsets[j], offsets[j + 1]
                    if b - a <= max_incoming:
                        end = _collect_new(seen, touched, end, adjacent[a:b])
                    else:
                        step = (b - a) / max_incoming
                        for r in range(max_incoming):
                            v = adjacent[a + int(r * step)]
                            if not check_and_mark_visited(seen, v):
                                touched[end] = v
                                end += 1
            _batch_distances(x, i, touched, mid, end, squared)
            row, dist = new_ids[h], new_ds[h]
            for p in range(start, end):
                if squared[p] < dist[m - 1] * dist[m - 1]:
                    d = np.sqrt(squared[p])
                    if d >= dist[m - 1]:
                        continue
                    q = k - 1
                    while q > 0 and d < dist[q - 1]:
                        row[q] = row[q - 1]
                        dist[q] = dist[q - 1]
                        q -= 1
                    row[q] = touched[p]
                    dist[q] = d
            # Reset only the visited bytes, once the whole query is done.
            for p in range(end):
                seen[touched[p] >> 3] = 0
    return new_ids, new_ds


def _refine_cores(x, ids, distances, m, fraction=_DEFAULT_REFINE_FRACTION):
    """Revisit the riskiest Euclidean rows within a fixed row budget."""
    if fraction == 0:
        return 0
    scores = _core_risk(ids, distances, m)
    rank = len(ids) - int(len(ids) * fraction) - 1
    cutoff = max(1.10, np.partition(scores, rank)[rank])
    rows = np.flatnonzero(scores > cutoff)
    # Do not transpose the entire graph for a handful of queries.
    if len(rows) * 1000 < len(ids):
        return 0
    offsets, adjacent = _reverse_arcs(ids)
    ids[rows], distances[rows] = _refine_rows(
        x,
        ids,
        distances,
        rows,
        offsets,
        adjacent,
        m,
        numba.get_num_threads(),
        n_probes=min(12, ids.shape[1]),
        n_bridges=32,
        max_incoming=40,
    )
    return len(rows)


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
def _seed_cuts(orders, data, dist, labels, core, best, k, jumps, first):
    # Keep the best known kNN edge as a separate start for mixed cuts.
    seeds = np.full((len(orders) + 1, len(best), 3), np.inf)
    seeds[-1] = best
    for t in numba.prange(len(orders)):
        order = orders[t]
        # Long jumps prevent the same adjacent clusters from monopolizing
        # every tree when the leaf orders contain long homogeneous runs.
        if len(jumps) and not first:
            # A contraction only unites cuts. Of the fixed long jumps
            # between any two original components, only their minimum
            # can win again. Reuse that edge until it becomes internal.
            for p in range(jumps.shape[1]):
                w = jumps[t, p, 2]
                if np.isfinite(w):
                    i, j = int(jumps[t, p, 0]), int(jumps[t, p, 1])
                    if labels[i] != labels[j]:
                        _offer(seeds[t], labels[i], i, j, w)
                        _offer(seeds[t], labels[j], j, i, w)
        else:
            for p in range(len(order)):
                i = order[p]
                for r in range(2 if len(best) > 64 else 1):
                    h = (
                        (p + r * len(order)) * 2654435761 + 2246822519 * t
                    ) & 0xFFFFFFFF
                    j = order[(h * len(order)) >> 32]
                    a, b = labels[i], labels[j]
                    if a == b:
                        continue
                    d = dist(data[i], data[j])
                    if np.isfinite(d):
                        w = max(core[i], core[j], d)
                        _offer(seeds[t], a, i, j, w)
                        _offer(seeds[t], b, j, i, w)
                        if len(jumps):
                            pair = min(a, b) * len(best) + max(a, b)
                            _offer(jumps[t], pair, i, j, w)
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
    data,
    dist,
    labels,
    core,
    ids,
    offsets,
    adjacent,
    orders,
    best,
    n_threads,
    jumps,
    first,
):
    seeds = _seed_cuts(
        orders, data, dist, labels, core, best, ids.shape[1], jumps, first
    )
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
    labels = np.arange(n, dtype=np.int32)
    cursor = np.zeros(n, np.int32)
    count = 0
    orders = None
    jumps = np.empty((0, 0, 3))
    while count < n - 1:
        best, lower = _local_candidates(ids, distances, core, labels, cursor, n - count)
        # Avoid a long tail of local rounds that absorb only one point.
        # With >= 1/4 of cuts ready, contraction removes >= 1/8 of roots.
        if 4 * np.count_nonzero(best[:, 2] <= lower) < len(best):
            if orders is None:
                orders = _leaf_orders(index, n)
                offsets, adjacent = _reverse_arcs(ids)
            _incoming_candidates(ids, distances, core, labels, cursor, best)
            # Below 65 components every round uses the same probes.
            # Bound the cache by 64**2 edges per projection tree.
            first = not len(jumps) and 3 < len(best) <= 64 and n >= 4096
            if first:
                jumps = np.full((len(orders), len(best) ** 2, 3), np.inf)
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
                jumps,
                first,
            )
            if not np.isfinite(best[:, 2]).all():
                raise ValueError("No finite outgoing edge found for a component.")
            lower.fill(np.inf)
        count = _contract(labels, best, lower, edges, count)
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


def nndescent_mst(
    data,
    min_samples,
    metric,
    metric_kwds,
    knn_k,
    random_state,
    *,
    refine_fraction=_DEFAULT_REFINE_FRACTION,
):
    """Build one index and return a finite tree in the original row order.

    On eligible inputs, refine_fraction caps the fraction of rows revisited
    before computing core distances. It defaults to 2% and accepts values
    from zero (disable refinement) through 10%.
    """
    if not 0 <= refine_fraction <= 0.1:
        raise ValueError("refine_fraction must be between 0 and 0.1.")
    n = len(data)
    if not isinstance(min_samples, numbers.Integral) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer.")
    if n == 1:
        return np.empty((0, 3)), np.empty((1, 0), np.int32), np.full(1, np.inf)
    if min_samples >= n:
        raise ValueError(
            "algorithm='boruvka_nndescent' requires min_samples < n_samples."
        )
    # Keep the general builder for explicit widths, small inputs, large
    # neighborhoods and metrics with their own PyNNDescent build path.
    auto_index = (
        knn_k is None
        and n >= 1024
        and min_samples <= (20 if metric == "cosine" else 32)
        and metric in ("euclidean", "cosine")
        and not metric_kwds
        and data.shape[1] < 512
    )
    if auto_index:
        from ._nndescent_index import build_mst_index

        index, ids, distances = build_mst_index(data, min_samples, metric, random_state)
    else:
        if knn_k is None:
            knn_k = max(3 * min_samples, 15)
        if not isinstance(knn_k, numbers.Integral) or knn_k < 1:
            raise ValueError("knn_k must be a positive integer.")
        k = min(n - 1, max(min_samples, knn_k))
        index, ids, distances = build_knn_graph(
            data, k, metric, metric_kwds, random_state
        )
    # The graph has already had distance corrections applied. Use
    # actual distances for new pairs too (e.g. Euclidean, not squared).
    dist = index._distance_func
    if metric in fast_distance_alternatives:
        dist = named_distances[metric]
    proxy = getattr(index, "_is_proxy_distance", False)
    if proxy:
        dist = index._true_distance_func
    _repair_rows(index._raw_data, dist, ids, distances, metric == "cosine", proxy)
    if (
        auto_index
        and metric == "euclidean"
        and n >= 100_000
        and 20 <= data.shape[1] <= 64
        and 5 <= min_samples <= 16
    ):
        _refine_cores(index._raw_data, ids, distances, min_samples, refine_fraction)
    core = (
        np.zeros(n)
        if min_samples == 1
        else distances[:, min_samples - 1].astype(np.float64)
    )
    edges = _boruvka(index, ids, distances, core, dist)
    return edges, ids[:, :min_samples].copy(), core
