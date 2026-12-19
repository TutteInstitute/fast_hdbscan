"""A construction-only PyNNDescent index for the ANN Boruvka backend.

Keep the projection forest and the sorted rows. Use PyNNDescent's batched
distance kernels and heap updates, but sample join partners
from one reverse adjacency list instead of maintaining two more heaps
per point. The sampling width can exceed the degree we keep for search.
"""

from types import SimpleNamespace

import numba
import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array

from pynndescent.distances import (
    alternative_dot,
    fast_distance_alternatives,
    squared_euclidean,
)
from pynndescent.hybrid_forest import make_hybrid_leaf_array
from pynndescent.kernels import (
    KERNEL_SQEUCLIDEAN,
    _four_sqeuclidean,
    _join_row,
    select_kernel,
)
from pynndescent.pynndescent_ import init_rp_tree
from pynndescent.utils import (
    CANDIDATE_CAP_MULTIPLIER,
    _keep_candidate,
    apply_sorted_graph_update_array,
    checked_flagged_heap_push,
    deheap_sort,
    l2_normalize_rows_into,
    make_heap,
    sort_updates_by_block,
)

from .variables import NUMBA_CACHE


def _widths(min_samples, dimension, n, angular):
    """Return stored degree and per-list candidate capacity."""
    # Unit vectors have fewer hubs, so reverse candidates do less to
    # compensate for a short row. Keep the original propagation width.
    if angular:
        width = max(16, 3 * min_samples + 1)
        return width, width + 8

    # Low-dimensional neighborhoods overlap heavily. At higher dimensions,
    # keep room for more than two neighbors per requested core neighbor.
    m = min_samples
    if dimension <= 6:
        width = max(16, m + 8)
    elif dimension <= 12:
        width = max(16, min(24, 3 * m + 1), 2 * m)
    else:
        width = min(72, max(16, 4 * ((2 * m + 2) // 3)))
    # At large n, retain a little more of the tail in the two regimes
    # where cuts otherwise need extra searches or core recall falls.
    if n >= 100_000 and (dimension <= 6 or dimension > 12):
        width = min(72, width + 4)
    return width, min(80, width + min(16, width - 8))


@numba.njit(cache=NUMBA_CACHE)
def _transpose(ids, flags):
    """Pack the new-edge bit into the sign of each incoming point ID."""
    n, k = ids.shape
    degree = np.zeros(n, np.int32)
    occurrences = np.zeros(n, np.int32)
    for i in range(n):
        fresh = 0
        for p in range(k):
            j = ids[i, p]
            if j >= 0:
                degree[j] += 1
                occurrences[j] += flags[i, p]
                fresh += flags[i, p]
        occurrences[i] += fresh
    ends = np.cumsum(degree)
    incoming = np.empty(ends[-1], np.int32)
    for i in range(n):
        for p in range(k):
            j = ids[i, p]
            if j >= 0:
                incoming[ends[j] - degree[j]] = ~i if flags[i, p] else i
                degree[j] -= 1
    return ends, incoming, occurrences


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _sample_candidates(graph, new, old, seed):
    ids, _, flags = graph
    n, width = ids.shape
    capacity = new.shape[1]
    cap = capacity * CANDIDATE_CAP_MULTIPLIER
    ends, incoming, occurrences = _transpose(ids, flags)
    for i in numba.prange(n):
        # Forward neighbors fit without sampling. Apply PyNNDescent's
        # occurrence cap so hubs do not crowd out less common candidates.
        a = b = 0
        for p in range(width):
            j = ids[i, p]
            if j < 0:
                continue
            if flags[i, p]:
                if _keep_candidate(i, j, occurrences, cap, seed):
                    new[i, a] = j
                    a += 1
                flags[i, p] = 0
            else:
                old[i, b] = j
                b += 1

        # Reservoir sample the union, independently for new and old
        # candidates. The reciprocal of an outgoing arc adds no partner.
        rng = (i * 2654435761 + seed) & 0xFFFFFFFF
        start = 0 if i == 0 else ends[i - 1]
        for p in range(start, ends[i]):
            j = incoming[p]
            v = ~j if j < 0 else j
            duplicate = False
            for q in range(width):
                duplicate |= ids[i, q] == v
            if duplicate:
                continue
            if j < 0:
                if not _keep_candidate(i, v, occurrences, cap, seed):
                    continue
                row = new[i]
                pos = a
                a += 1
            else:
                row = old[i]
                pos = b
                b += 1
            if pos >= capacity:
                rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
                pos = (rng * (pos + 1)) >> 32
                if pos >= capacity:
                    continue
                if j < 0:
                    # Retry a displaced new outgoing neighbor next pass.
                    for q in range(width):
                        if ids[i, q] == row[pos]:
                            flags[i, q] = 1
            row[pos] = v
        for p in range(a, capacity):
            new[i, p] = -1
        for p in range(b, capacity):
            old[i, p] = -1


@numba.njit(inline="always")
def _try_pair(graph, i, j, distance):
    ids, priorities, flags = graph
    for u, v in ((i, j), (j, i)):
        if distance < priorities[u, 0]:
            checked_flagged_heap_push(
                priorities[u], ids[u], flags[u], np.float32(distance), v, np.uint8(1)
            )


@numba.njit(cache=NUMBA_CACHE, parallel=True, fastmath=True)
def _init_euclidean(data, graph, leaves, threads):
    """Join each tree separately. Its leaves partition the points.

    The dense hybrid forest stores whole trees consecutively with -1
    padding. Within a tree, no two leaves can write to the same heap.
    Gather a leaf in local memory for PyNNDescent's four-way kernel.
    """
    scratch = np.empty((threads, leaves.shape[1], data.shape[1]), np.float32)
    # Verify exclusive ownership before writing to shared heaps.
    seen = np.zeros(len(data), np.uint8)
    first = 0
    while first < len(leaves):
        seen.fill(0)
        end = first
        count = 0
        while count < len(data) and end < len(leaves):
            for idx in leaves[end]:
                if idx < 0:
                    break
                if idx >= len(data) or seen[idx]:
                    raise ValueError("Invalid projection tree partition.")
                seen[idx] = 1
                count += 1
            end += 1
        if count != len(data):
            raise ValueError("Expected one partition per projection tree.")
        for t in numba.prange(threads):
            local = scratch[t]
            start = first + t * (end - first) // threads
            stop = first + (t + 1) * (end - first) // threads
            for leaf in range(start, stop):
                points = leaves[leaf]
                size = 0
                for i in points:
                    if i < 0:
                        break
                    for col in range(data.shape[1]):
                        local[size, col] = data[i, col]
                    size += 1
                for p in range(size - 1):
                    i = points[p]
                    q = p + 1
                    while q + 4 <= size:
                        values = _four_sqeuclidean(
                            local[p], local, q, q + 1, q + 2, q + 3
                        )
                        for r in range(4):
                            _try_pair(graph, i, points[q + r], values[r])
                        q += 4
                    for r in range(q, size):
                        _try_pair(
                            graph, i, points[r], squared_euclidean(local[p], local[r])
                        )
        first = end


@numba.njit(cache=NUMBA_CACHE, parallel=True, fastmath=True)
def _join_candidates(updates, counts, new, old, graph, data, kernel, threads):
    """Pack active candidates so the pair kernel never traverses padding."""
    priorities = graph[1]
    size = len(new) // threads + 1
    for t in numba.prange(threads):
        packed = np.empty(2 * new.shape[1], np.int32)
        written = 0
        for i in range(t * size, min((t + 1) * size, len(new))):
            if new[i, 0] < 0:
                continue
            fresh = 0
            for j in new[i]:
                if j < 0:
                    break
                packed[fresh] = j
                fresh += 1
            end = fresh
            for j in old[i]:
                if j < 0:
                    break
                packed[end] = j
                end += 1
            # The new prefix visits exactly the new-new and new-old pairs.
            for p in range(fresh):
                v = packed[p]
                written = _join_row(
                    updates,
                    t,
                    written,
                    updates.shape[1],
                    v,
                    data[v],
                    priorities[v, 0],
                    packed[:end],
                    p + 1,
                    priorities,
                    data,
                    kernel,
                )
        counts[t] = written


@numba.njit(cache=NUMBA_CACHE)
def _descent(data, graph, leaves, dist, kernel, capacity, seed, threads):
    n, width = graph[0].shape
    if kernel == KERNEL_SQEUCLIDEAN:
        _init_euclidean(data, graph, leaves, threads)
    else:
        init_rp_tree(data, dist, graph, leaves, threads)
    new = np.empty((n, capacity), np.int32)
    old = np.empty_like(new)
    # Each pivot emits at most one update per new-new or new-old
    # pair. Bound the block size for wider rows. Each update may be
    # routed to both owners by PyNNDescent's update sorter.
    pairs = capacity * (3 * capacity - 1) // 2
    block = min(n, 4096, 8_000_000 // pairs)
    slots = (block // threads + 1) * pairs
    updates = np.empty((threads, slots, 3), np.float32)
    routed = np.empty((threads, 2 * slots, 3), np.float32)
    counts = np.empty(threads, np.int32)
    bounds = np.zeros((threads, threads + 1), np.int64)
    for iteration in range(max(5, round(np.log2(n)))):
        _sample_candidates(graph, new, old, seed + 7919 * iteration)
        changes = 0
        for start in range(0, n, block):
            end = start + block
            _join_candidates(
                updates,
                counts,
                new[start:end],
                old[start:end],
                graph,
                data,
                kernel,
                threads,
            )
            sort_updates_by_block(updates, counts, routed, bounds, n, threads)
            changes += apply_sorted_graph_update_array(graph, routed, bounds, threads)
        if changes <= 0.01 * width * n:
            break
    return deheap_sort(graph[0], graph[1])


def build_mst_index(data, min_samples, metric, random_state):
    x = check_array(data, dtype=np.float32, order="C")
    n, dimension = x.shape
    angular = metric == "cosine"
    if angular:
        x = l2_normalize_rows_into(x, np.empty_like(x))
    dist = alternative_dot if angular else squared_euclidean
    width, capacity = _widths(min_samples, dimension, n, angular)
    # Match PyNNDescent's forest for the original default k, including
    # its two three-word RNG states before drawing the projection seed.
    rng = check_random_state(random_state)
    info = np.iinfo(np.int32)
    states = rng.randint(info.min + 1, info.max - 1, 6)
    trees = max(3, min(12, round(2 * np.log10(n))))
    leaf_size = min(256, 5 * (max(3 * min_samples, 15) + 1))
    leaves = make_hybrid_leaf_array(
        x,
        trees,
        leaf_size,
        int(rng.randint(0, 2**62, dtype=np.int64)),
        angular=angular,
    )
    graph = make_heap(n, width)
    ids, reduced = _descent(
        x,
        graph,
        leaves,
        dist,
        select_kernel(dist, x),
        capacity,
        int(states[0]),
        numba.get_num_threads(),
    )
    distances = fast_distance_alternatives[metric]["correction"](reduced)
    index = SimpleNamespace(_raw_data=x, _rp_forest=leaves, _distance_func=dist)
    return index, ids, distances
