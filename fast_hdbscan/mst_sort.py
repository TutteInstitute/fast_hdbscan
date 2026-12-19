"""Stable sorting of MST rows by (weight, source, destination)."""

import numba
import numpy as np

from .variables import NUMBA_CACHE


@numba.njit(inline="always")
def _before(edges, i, j):
    if edges[i, 2] != edges[j, 2]:
        return edges[i, 2] < edges[j, 2]
    if edges[i, 0] != edges[j, 0]:
        return edges[i, 0] < edges[j, 0]
    return edges[i, 1] < edges[j, 1]


@numba.njit(inline="always")
def _copy_edge(dst, i, src, j):
    dst[i, 0] = src[j, 0]
    dst[i, 1] = src[j, 1]
    dst[i, 2] = src[j, 2]


@numba.njit(cache=NUMBA_CACHE)
def _refine(edges, start, stop):
    """Resolve prefix collisions using the full weight and both endpoints."""
    # Most groups contain only a few edges. Use a stable insertion sort.
    width = 16
    for lo in range(start, stop, width):
        for i in range(lo + 1, min(lo + width, stop)):
            j = i
            while j > lo and _before(edges, i, j - 1):
                j -= 1
            if j < i:
                u, v, w = edges[i, 0], edges[i, 1], edges[i, 2]
                for k in range(i, j, -1):
                    _copy_edge(edges, k, edges, k - 1)
                edges[j, 0], edges[j, 1], edges[j, 2] = u, v, w

    # Duplicates and infinite bridges can produce arbitrarily long runs.
    # Merge adjacent sorted blocks, taking the left edge first on ties.
    if stop - start <= width:
        return
    scratch = np.empty((stop - start, 3), edges.dtype)
    while width < stop - start:
        for lo in range(start, stop - width, 2 * width):
            mid = lo + width
            if not _before(edges, mid, mid - 1):
                continue
            hi = min(mid + width, stop)
            left, right = lo, mid
            for k in range(lo, hi):
                if right < hi and (left == mid or _before(edges, right, left)):
                    _copy_edge(scratch, k - lo, edges, right)
                    right += 1
                else:
                    _copy_edge(scratch, k - lo, edges, left)
                    left += 1
            for k in range(lo, hi):
                _copy_edge(edges, k, scratch, k - lo)
        width *= 2


@numba.njit(inline="always")
def _weight_key(weight, row):
    # The high 32 bits of an order-preserving IEEE float64 encoding give
    # a monotone prefix. Both signs of zero share a prefix. The low 32 bits
    # carry the row index so the radix passes never move whole edges.
    magnitude = np.float64(abs(weight)).view(np.uint64)
    sign = np.uint64(0x8000000000000000)
    key = sign - magnitude if weight < 0 else sign + magnitude
    return (key & np.uint64(0xFFFFFFFF00000000)) | np.uint64(row)


# Inline into both drivers so prange uses ordinary loops on smaller inputs.
@numba.njit(inline="always")
def _radix_sort(edges, blocks):
    n = len(edges)
    keys = np.empty(n, np.uint64)
    work = np.empty(n, np.uint64)
    block_size = (n + blocks - 1) // blocks
    for i in numba.prange(n):
        keys[i] = _weight_key(edges[i, 2], i)

    # Three stable counting passes, least significant digit first. Prefix
    # sums assign disjoint output ranges in input order, independent of
    # scheduling. Only the high half of each key participates in sorting.
    buckets = 1 << 11
    counts = np.empty((blocks, buckets), np.int64)
    for shift in range(32, 64, 11):
        for block in numba.prange(blocks):
            start = np.int64(block) * block_size
            for digit in range(buckets):
                counts[block, digit] = 0
            for i in range(start, min(n, start + block_size)):
                digit = (keys[i] >> np.uint64(shift)) & np.uint64(buckets - 1)
                counts[block, digit] += 1

        offset = 0
        for digit in range(buckets):
            for block in range(blocks):
                size = counts[block, digit]
                counts[block, digit] = offset
                offset += size

        for block in numba.prange(blocks):
            start = np.int64(block) * block_size
            for i in range(start, min(n, start + block_size)):
                digit = (keys[i] >> np.uint64(shift)) & np.uint64(buckets - 1)
                work[counts[block, digit]] = keys[i]
                counts[block, digit] += 1
        keys, work = work, keys

    result = np.empty((n, 3), edges.dtype)
    for block in numba.prange(blocks):
        start = np.int64(block) * block_size
        stop = min(n, start + block_size)
        # The block containing the first key owns the entire equal-prefix
        # run, even if it crosses several block boundaries.
        i = start
        while i > 0 and i < stop and keys[i] >> 32 == keys[i - 1] >> 32:
            i += 1
        while i < stop:
            j = i
            while j < n and keys[j] >> 32 == keys[i] >> 32:
                _copy_edge(result, j, edges, keys[j] & np.uint64(0xFFFFFFFF))
                j += 1
            if j > i + 1:
                _refine(result, i, j)
            i = j
    return result


@numba.njit(cache=NUMBA_CACHE)
def _serial_sort(edges):
    return _radix_sort(edges, 1)


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _parallel_sort(edges, blocks):
    return _radix_sort(edges, blocks)


@numba.njit(cache=NUMBA_CACHE)
def _check_weights(edges):
    """Detect ordered weights and NaNs without temporary arrays."""
    ordered = True
    has_nan = False
    previous = -np.inf
    for i in range(len(edges)):
        weight = edges[i, 2]
        ordered &= previous <= weight
        has_nan |= np.isnan(weight) | np.isnan(edges[i, 0]) | np.isnan(edges[i, 1])
        previous = weight
    return ordered, has_nan


@numba.njit(cache=NUMBA_CACHE)
def _sort_ties(edges):
    # Kruskal often emits edges already ordered by weight.
    result = edges.copy()
    i = 0
    while i < len(result):
        j = i + 1
        while j < len(result) and result[j, 2] == result[i, 2]:
            j += 1
        if j > i + 1:
            _refine(result, i, j)
        i = j
    return result


def sort_mst_edges(edges):
    """Return a copy ordered by weight, then the two endpoints as stored.

    Equivalent to edges[np.lexsort((edges[:, 1], edges[:, 0], edges[:, 2]))].
    Infinite bridge weights are ordinary keys. Keep NumPy's ordering for
    NaNs and inputs outside the packed key representation.
    """
    n = len(edges)
    if (
        256 <= n < 2**32
        and edges.shape[1] == 3
        and edges.dtype in (np.float64, np.float32)
        and not numba.config.DISABLE_JIT
    ):
        ordered, has_nan = _check_weights(edges)
        if not has_nan:
            if ordered:
                return _sort_ties(edges)
            # Amortize the barriers and per-worker histograms across
            # enough edges. Do not change the caller's thread count.
            threads = numba.get_num_threads()
            if threads > 1 and n >= max(131072, 8192 * threads):
                return _parallel_sort(edges, threads)
            return _serial_sort(edges)

    return edges[np.lexsort((edges[:, 1], edges[:, 0], edges[:, 2]))]
