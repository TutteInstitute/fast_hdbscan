"""Check the well-separated pair graph and incremental Kruskal independently."""

import numba
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from fast_hdbscan.hdbscan import compute_minimum_spanning_tree
from fast_hdbscan.kruskal import _kruskal_core
from fast_hdbscan.numba_kdtree import build_kdtree
from fast_hdbscan.wspd import (
    _all_candidates,
    _closest,
    _knn_bounds,
    _memo_gfk,
    _prepare,
    _refine,
)


def _bottlenecks(matrix):
    # Minimum path bottleneck between every two points. This encodes the
    # connected components at every distance threshold, including zero.
    result = matrix.copy()
    np.fill_diagonal(result, 0)
    for i in range(len(result)):
        via_i = np.maximum.outer(result[:, i], result[i])
        np.minimum(result, via_i, out=result)
    return result


@pytest.mark.parametrize(
    "x,k",
    [
        ([[1], [4]], 1),
        (np.zeros((37, 2)), 5),
        (np.indices((6, 7)).reshape(2, -1).T, 1),
        (np.arange(43)[:, None], 42),
        (np.random.default_rng(5).integers(-2, 3, size=(90, 3)), 5),
        (np.random.default_rng(21).normal(size=(98, 4)), 5),
        (np.random.default_rng(15).normal(size=(87, 5)), 15),
        (np.random.default_rng(3).integers(-8, 9, size=(38, 31)), 5),
    ],
)
def test_wspd_preserves_dense_threshold_components(x, k):
    x = np.asarray(x, np.float32)
    n = len(x)
    edges, ids, core = compute_minimum_spanning_tree(x, min_samples=k, algorithm="wspd")
    distances = np.sum((x[:, None] - x[None, :]) ** 2, axis=2)
    nearest = np.sort(distances, axis=1)[:, 1 : k + 1]
    rows = np.arange(n)[:, None]
    assert ids.shape == (n, k)
    assert np.all((ids >= 0) & (ids < n) & (ids != rows))
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    np.testing.assert_allclose(distances[rows, ids], nearest, rtol=1e-6)
    expected = nearest[:, -1] if k > 1 else np.zeros(n, np.float32)
    np.testing.assert_allclose(core, np.sqrt(expected), rtol=1e-6)

    graph = np.maximum(distances, np.maximum.outer(expected, expected))
    assert edges.shape == (n - 1, 3)
    u, v = edges[:, :2].astype(np.intp).T
    assert np.all((0 <= u) & (u < v) & (v < n))
    np.testing.assert_allclose(edges[:, 2] ** 2, graph[u, v], rtol=1e-6)
    spanning = np.full_like(graph, np.inf)
    spanning[u, v] = spanning[v, u] = edges[:, 2] ** 2
    np.testing.assert_allclose(_bottlenecks(spanning), _bottlenecks(graph), rtol=1e-6)


def test_reachability_cross_edge_can_skip_the_closest_euclidean_pair():
    x = np.array([[0], [1], [10], [12]], np.float32)
    tree = _refine(build_kdtree(x, leaf_size=1), np.array([0, 1000, 0, 0], np.float32))
    stack = np.empty((2 * tree.depth + 1, 2), np.intp)
    u, v, weight = _closest(tree, 1, 2, np.float32(81), np.float32(np.inf), stack)
    assert (u, v, weight) == (0, 2, 100)


@pytest.mark.parametrize("k", [1, 5, 15])
def test_memo_gfk_matches_materialized_kruskal_across_buffer_boundaries(k):
    x = np.indices((8, 8)).reshape(2, -1).T.copy().astype(np.float32)
    tree, ids = _prepare(x, k)
    edges = _all_candidates(tree)
    u, v, w = edges.T
    order = np.lexsort((v, u, w))
    reference, _ = _kruskal_core(
        w, u.astype(np.int32), v.astype(np.int32), order, len(x)
    )
    np.testing.assert_array_equal(_memo_gfk(tree), reference)
    np.testing.assert_array_equal(
        _memo_gfk(tree, neighbors=ids, block_size=3, cache_size=5), reference
    )
    stats = []
    np.testing.assert_array_equal(_memo_gfk(tree, block_size=2, stats=stats), reference)
    assert len(stats) > len(set(row[0] for row in stats))
    with pytest.raises(ValueError, match="block_size"):
        _memo_gfk(tree, block_size=0)
    with pytest.raises(ValueError, match="cache_size"):
        _memo_gfk(tree, cache_size=-1)


def test_cached_pairs_preserve_edge_order_across_restarts_and_spills():
    # The three tasks see different frontier sizes. Force edge spills while
    # older pairs are still unread, then vary the available queue space.
    x = np.random.default_rng(2).normal(size=(1051, 2)).astype(np.float32)
    x[::19] = x[0]
    tree, _ = _prepare(x, 5)
    expected = _memo_gfk(tree, cache_size=0)
    for capacity in (1, 256, 1024, 4096):
        stats = []
        result = _memo_gfk(tree, cache_size=capacity, block_size=97, stats=stats)
        np.testing.assert_array_equal(result, expected)
        assert any(a.band == b.band for a, b in zip(stats, stats[1:]))
        if capacity == 1:
            assert any(s.overflows for s in stats)
        else:
            assert any(s.cached_pairs for s in stats)


def test_cached_pairs_at_exact_band_boundary(monkeypatch):
    # On a grid many pairs hit the limit exactly. A capped cross search
    # may also see no eligible edge even though the boxes are closer.
    x = np.indices((9, 9)).reshape(2, -1).T.copy().astype(np.float32)
    tree, _ = _prepare(x, 5)
    expected = _memo_gfk(tree, cache_size=0)
    limits = np.array([1, 2, 3, 4, 5, 8, 9, np.inf], np.float32)
    monkeypatch.setattr("fast_hdbscan.wspd._weight_limits", lambda tree: limits)
    stats = []
    result = _memo_gfk(tree, block_size=7, cache_size=512, stats=stats)
    np.testing.assert_array_equal(result, expected)
    assert any(s.cached_pairs for s in stats)
    assert all(s.emitted == 0 for s in stats if s.high <= 2)


def test_knn_bounds_are_strict_even_at_bucket_edges():
    x = np.arange(16, dtype=np.float32)[:, None]
    tree = _refine(build_kdtree(x), np.zeros(len(x), np.float32))
    ids = (np.arange(len(x), dtype=np.int32) ^ 1)[:, None]
    leaves = np.flatnonzero(tree.children < 0)
    # Each suggested link has squared length one. At a threshold of one
    # it must leave both endpoints separate, even with zero cores.
    tight = _knn_bounds(tree, ids, 32.0)
    assert len(np.unique(tight.labels[leaves])) == len(x)
    loose = _knn_bounds(tree, ids, 64.0)
    assert len(np.unique(loose.labels[leaves])) == len(x) // 2
    assert np.max(loose.limits[leaves]) == 2


def test_knn_subtree_bounds_certify_dense_paths():
    x = np.random.default_rng(7).integers(-6, 7, (111, 3)).astype(np.float32)
    tree, ids = _prepare(x, 5)
    bounds = _knn_bounds(tree, ids, np.median(tree.core))
    graph = np.maximum.outer(tree.core, tree.core)
    graph = np.maximum(graph, ((x[:, None] - x[None, :]) ** 2).sum(axis=2))
    paths = _bottlenecks(graph)
    assert bounds.labels[0] == -1
    assert np.any(bounds.labels[tree.roots] >= 0)
    for node, root in enumerate(bounds.labels):
        if root == -1:
            assert np.isinf(bounds.limits[node])
            continue
        rows = tree.idx_array[tree.idx_start[node] : tree.idx_end[node]]
        assert np.all(paths[rows[rows != root], root] < bounds.limits[node])


def test_wspd_parallel_determinism():
    # Cross the public dispatch threshold and use many equal-weight links.
    x = np.random.default_rng(17).integers(-10, 11, (4097, 3)).astype(np.float32)
    original = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        expected = compute_minimum_spanning_tree(x, min_samples=5, algorithm="wspd")
        for threads in (2, 4):
            if threads <= numba.config.NUMBA_NUM_THREADS:
                numba.set_num_threads(threads)
                result = compute_minimum_spanning_tree(
                    x, min_samples=5, algorithm="wspd"
                )
                for left, right in zip(expected, result):
                    np.testing.assert_array_equal(left, right)
    finally:
        numba.set_num_threads(original)


def test_wspd_input_contract():
    x = np.eye(8)
    edges, ids, core = compute_minimum_spanning_tree(
        x[:1], min_samples=1, algorithm="wspd"
    )
    assert edges.shape == (0, 3) and ids.shape == (1, 0)
    np.testing.assert_array_equal(core, [np.inf])
    for k in (0, 1.5, len(x)):
        with pytest.raises(ValueError, match="min_samples"):
            compute_minimum_spanning_tree(x, min_samples=k, algorithm="wspd")
    for name, value in [
        ("metric", "cosine"),
        ("knn_k", 7),
        ("cannot_link", csr_matrix(x)),
    ]:
        with pytest.raises(ValueError, match=name):
            compute_minimum_spanning_tree(x, algorithm="wspd", **{name: value})
    with pytest.raises(NotImplementedError, match="sample_weights"):
        compute_minimum_spanning_tree(
            x, algorithm="wspd", sample_weights=np.ones(len(x))
        )
    with pytest.raises(ValueError, match="dense"):
        compute_minimum_spanning_tree(csr_matrix(x), algorithm="wspd")
