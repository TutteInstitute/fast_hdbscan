"""Regression and integration tests for leaf-query Borůvka."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.datasets import make_blobs

from fast_hdbscan import HDBSCAN, PLSCAN, approximate_predict, fast_hdbscan
from fast_hdbscan.boruvka import _query_neighbors, _search_batches
from fast_hdbscan.boruvka_sesqui import (
    _home_distances,
    _node_min_cores,
    _query_start,
    _reference_exclusions,
    _search_leaves,
)
from fast_hdbscan.hdbscan import compute_minimum_spanning_tree
from fast_hdbscan.numba_kdtree import (
    _SHORT_LIST_SIZE,
    _packed_self_query,
    build_kdtree,
    parallel_tree_query,
)


ALGORITHM = "boruvka_sesqui"


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("leaf_size,width", [(3, 2), (10, 10), (20, 31), (7, 65)])
def test_leaf_self_query_matches_root_order(dim, leaf_size, width):
    rng = np.random.default_rng(83)
    for points in (rng.normal(size=(1025, dim)), rng.integers(0, 5, (513, dim))):
        tree = build_kdtree(points.astype(np.float32), leaf_size=leaf_size)
        expected = _query_neighbors(tree, width, False)
        actual = _query_neighbors(tree, width, True)
        for result, reference in zip(actual, expected):
            np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("dim", [2, 3, 4, 5])
def test_home_distances_match_packed_scan(dim):
    x = np.random.default_rng(13).normal(size=(29, dim)).astype(np.float32)
    x[8] = x[3]
    tile = np.full((32, 32), -1, np.float32)
    _home_distances(x, 3, 26, tile)
    tree = build_kdtree(x[3:26], leaf_size=32)
    distances, ids = _query_neighbors(tree, 23)
    expected = np.empty_like(distances)
    np.put_along_axis(expected, ids, distances, axis=1)
    np.testing.assert_array_equal(tile[:23, :23], expected)
    assert (tile[23:] == -1).all() and (tile[:, 23:] == -1).all()


@pytest.mark.parametrize("dim", [2, 3])
def test_short_lists_match_packed_scan_at_every_width(dim):
    # Ties can straddle the cutoff and SIMD lane boundaries. Small leaves
    # also force the initial list to fill across multiple leaf visits.
    rng = np.random.default_rng(197)
    for x in (rng.integers(-2, 3, (257, dim)), rng.normal(size=(257, dim))):
        tree = build_kdtree(x.astype(np.float32), leaf_size=5)
        for width in range(1, _SHORT_LIST_SIZE + 2):
            expected = _packed_self_query(tree, width)
            actual = _query_neighbors(tree, width, True)
            for result, reference in zip(actual, expected):
                np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("scale", [1e-21, 1.0, 1e14])
@pytest.mark.parametrize(
    "dim,width",
    [
        (2, 10),
        (2, 16),
        (3, 8),
        (3, 16),
        (4, 8),
        (4, 10),
        (4, 11),
        (5, 6),
        (5, 16),
        (5, 17),
    ],
)
def test_leaf_screen_preserves_near_ties(scale, dim, width):
    # Almost equidistant candidates spread across many leaves. The screen
    # and the exact reduction can round to opposite sides of the radius.
    x = np.random.default_rng(15).normal(size=(537, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x[0] = 0
    x[1::5] *= 1 + np.finfo(np.float32).eps
    tree = build_kdtree((scale * x).astype(np.float32), leaf_size=20)
    expected = _query_neighbors(tree, width, False)
    actual = _query_neighbors(tree, width, True)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)


def test_oversized_leaf_uses_packed_query():
    x = np.random.default_rng(11).normal(size=(521, 5)).astype(np.float32)
    tree = build_kdtree(x, leaf_size=80)
    expected = _query_neighbors(tree, 6, False)
    actual = _query_neighbors(tree, 6, True)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)


def test_leaf_start_preserves_ties_across_ancestors():
    # Even a leaf that is itself a left child can have a right ancestor.
    # On coincident points the first neighbors all come from the far left.
    x = np.zeros((128, 2), np.float32)
    tree = build_kdtree(x, leaf_size=5)
    first = len(tree.is_leaf) // 2
    assert _query_start(tree, first) == first
    assert _query_start(tree, first + 2) == 0
    _, ids = _query_neighbors(tree, 6, True)
    np.testing.assert_array_equal(ids, np.broadcast_to(tree.idx_array[:6], ids.shape))
    x[:, 0] = np.arange(len(x))
    tree = build_kdtree(x, leaf_size=5)
    assert _query_start(tree, first + 2) == first + 2


def test_mixed_leaf_bounds_and_cached_targets():
    # A single leaf can contain several components with different search
    # radii. Some sources already have certified targets and must be skipped.
    rng = np.random.default_rng(83)
    x = rng.integers(0, 20, size=(151, 3)).astype(np.float32)
    tree = build_kdtree(x, leaf_size=6)
    ds, ids = parallel_tree_query(tree, tree.data, len(x), True)
    dense = np.empty_like(ds)
    np.put_along_axis(dense, ids, ds, axis=1)
    core = ds[:, 5].copy()
    components = np.arange(len(x), dtype=np.int32) % 4
    components[tree.idx_array[:50]] = 0
    nodes = np.full(len(tree.is_leaf), -1, np.int32)
    minima = _node_min_cores(tree, core)
    for node in range(len(nodes)):
        rows = tree.idx_array[tree.idx_start[node] : tree.idx_end[node]]
        if np.all(components[rows] == components[rows[0]]):
            nodes[node] = components[rows[0]]
        assert minima[node] == core[rows].min()

    graph = np.maximum(dense, np.maximum.outer(core, core))
    graph[components[:, None] == components[None, :]] = np.inf
    best = graph.min(axis=1)
    upper = np.array([np.inf, 35, 22, best[components == 3].min()], np.float32)
    caps = upper[components]
    lower = core.copy()
    targets = np.full(len(x), -1, np.int32)
    cached = best == caps
    assert cached.any()
    lower[cached] = best[cached]
    targets[cached] = graph[cached].argmin(axis=1)
    original = targets.copy()
    active = lower < caps
    expected = np.where(active, np.minimum(best, caps), lower)
    _search_leaves(tree, components, nodes, core, minima, targets, lower, upper)
    np.testing.assert_array_equal(lower, expected)
    np.testing.assert_array_equal(targets[~active], original[~active])
    hit = active & (best < caps)
    np.testing.assert_array_equal(targets >= 0, hit | cached)
    np.testing.assert_array_equal(graph[hit, targets[hit]], best[hit])


def test_reference_exclusions_are_directional_and_round_local():
    tree = build_kdtree(np.arange(8, dtype=np.float32)[:, None], leaf_size=3)
    nodes = np.full(3, -1, np.int32)
    # Both leaves contain an outlier. The best component changes during
    # the scan of the first leaf. Its runner-up ties the component cap.
    components = np.array([2, 1, 0, 0, 0, 0, 0, 1], np.int32)
    lower = np.array([9, 6, 2, 1, 3, 2, 1, 7], np.float32)
    upper = np.array([6, 10, 10], np.float32)
    excluded = _reference_exclusions(tree, components, nodes, lower, upper)
    np.testing.assert_array_equal(excluded, [0, 0, 0])
    # Relaxing the cap next round makes the first leaf eligible again.
    upper[0] = 7
    excluded = _reference_exclusions(tree, components, nodes, lower, upper)
    np.testing.assert_array_equal(excluded, [-1, -1, 0])
    np.testing.assert_array_equal(nodes, [-1, -1, -1])


def test_mixed_leaf_propagates_incoming_bound_across_blocks():
    # The final leaf is the only mixed one. The first 127 leaves belong to
    # component 0, which can use the incoming edge from component 1 even in
    # another worker block. Equality cannot yield a strictly better edge.
    n = 512
    x = np.arange(n, dtype=np.float32)[:, None]
    x[-3:] += 10
    tree = build_kdtree(x, leaf_size=3)
    components = np.zeros(n, np.int32)
    components[-4:] = [1, 2, 2, 2]
    nodes = np.zeros(len(tree.is_leaf), np.int32)
    nodes[tree.idx_end == n] = -1
    core = np.zeros(n, np.float32)
    minima = _node_min_cores(tree, core)
    targets = np.full(n, -1, np.int32)
    lower = core.copy()
    upper = np.full(3, np.inf, np.float32)
    _search_batches(tree, components, nodes, core, minima, targets, lower, upper, True)
    np.testing.assert_array_equal(upper, [1, 1, 121])
    assert targets[-4] == n - 5
    assert np.all(targets[:-4] == -1)
    assert np.all(lower[:-4] == 1)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("dim", [2, 4, 5])
def test_batch_bounds_survive_merges(dim, split):
    # Multiple worker blocks, homogeneous siblings, mixed leaves, and two
    # components that collide in the block's cache of recent winners.
    rng = np.random.default_rng(13)
    n = 521
    x = rng.integers(0, 40, (n, dim)).astype(np.float32)
    tree = build_kdtree(x, leaf_size=3)
    core = rng.integers(0, 80, n).astype(np.float32)
    minima = _node_min_cores(tree, core)
    distances = ((x[:, None] - x[None, :]) ** 2).sum(axis=2)
    graph = np.maximum(distances, np.maximum.outer(core, core))
    components = np.arange(n, dtype=np.int32) % 2 + 1
    components[tree.idx_array[: n // 4]] = 0
    components[tree.idx_array[n // 4 : n // 2]] = 256
    lower = core.copy()
    targets = np.full(n, -1, np.int32)
    for step in range(2):
        if step:
            components[components == 256] = 0
            components[components == 2] = 1
        nodes = np.full(len(tree.is_leaf), -1, np.int32)
        for node in range(len(nodes)):
            rows = tree.idx_array[tree.idx_start[node] : tree.idx_end[node]]
            if np.all(components[rows] == components[rows[0]]):
                nodes[node] = components[rows[0]]

        outside = np.where(components[:, None] != components[None, :], graph, np.inf)
        best = outside.min(axis=1)
        # Preserve still-external targets and their contribution to both caps.
        hits = np.flatnonzero(targets >= 0)
        internal = components[targets[hits]] == components[hits]
        targets[hits[internal]] = -1
        cached = np.flatnonzero(targets >= 0)
        if step:
            assert internal.any() and cached.size > 0
        previous = targets[cached].copy()
        upper = np.full(n, np.inf, np.float32)
        np.minimum.at(upper, components[cached], lower[cached])
        np.minimum.at(upper, components[previous], lower[cached])
        before = lower.copy()
        _search_batches(
            tree, components, nodes, core, minima, targets, lower, upper, split
        )
        np.testing.assert_array_equal(targets[cached], previous)
        assert np.all((before <= lower) & (lower <= best))
        hit = targets >= 0
        np.testing.assert_array_equal(outside[hit, targets[hit]], best[hit])
        np.testing.assert_array_equal(lower[hit], best[hit])
        for c in np.unique(components):
            group = components == c
            optimum = best[group].min()
            assert np.all(lower[group] >= optimum)
            assert min(upper[c], lower[group & hit].min(initial=np.inf)) == optimum


def test_leaf_minima_reach_compiled_parallel_search():
    # Passing an optional array into the compiled parallel traversal could
    # miss improvements in the first round, despite correct standalone calls.
    x = np.random.default_rng(5).normal(size=(2000, 2))
    x[:1000] += 10
    reference = compute_minimum_spanning_tree(x, min_samples=30)
    actual = compute_minimum_spanning_tree(x, min_samples=30, algorithm=ALGORITHM)
    np.testing.assert_array_equal(np.sort(actual[0][:, 2]), np.sort(reference[0][:, 2]))
    for a, b in zip(actual[1:], reference[1:]):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("algorithm", [ALGORITHM, "wspd"])
def test_leaf_estimator_consumers(algorithm):
    x, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.4, random_state=0)
    options = dict(algorithm=algorithm, min_samples=5, min_cluster_size=10)
    model = HDBSCAN(**options, prediction_data=True).fit(x)
    labels, probabilities = fast_hdbscan(x, **options)
    np.testing.assert_array_equal(model.labels_, labels)
    np.testing.assert_allclose(model.probabilities_, probabilities)
    predicted, _ = approximate_predict(model, x)
    certain = probabilities == 1
    assert certain.any()
    np.testing.assert_array_equal(predicted[certain], labels[certain])
    assert np.isfinite(model.relative_validity_)
    layered = PLSCAN(algorithm=algorithm, min_samples=5).fit(x)
    assert layered.cluster_layers_
    assert layered.labels_.shape == (len(x),)


def test_high_dimensional_leaf_queries_stay_exact():
    # An explicit choice must bypass the usual >30D graph dispatch.
    x = np.random.default_rng(7).normal(size=(127, 31)).astype(np.float32)
    edges, ids, core = compute_minimum_spanning_tree(
        x, min_samples=5, algorithm=ALGORITHM
    )
    assert edges.shape == (126, 3)
    tree = build_kdtree(x)
    ds, neighbors = parallel_tree_query(tree, tree.data, 6)
    np.testing.assert_array_equal(ids, neighbors[:, 1:])
    np.testing.assert_array_equal(core, ds[:, 5])


@pytest.mark.parametrize("metric", ["precomputed", "cosine"])
def test_leaf_backend_rejects_graph_dispatch(metric):
    x = np.eye(8)
    with pytest.raises(ValueError, match="requires metric='euclidean'"):
        compute_minimum_spanning_tree(x, metric=metric, algorithm=ALGORITHM)
    for estimator in (HDBSCAN, PLSCAN):
        with pytest.raises(ValueError, match="requires metric='euclidean'"):
            estimator(metric=metric, algorithm=ALGORITHM).fit(x)


def test_leaf_backend_rejects_incompatible_options():
    x = np.eye(8)
    with pytest.raises(ValueError, match="knn_k"):
        compute_minimum_spanning_tree(x, algorithm=ALGORITHM, knn_k=6)
    with pytest.raises(ValueError, match="cannot_link"):
        compute_minimum_spanning_tree(x, algorithm=ALGORITHM, cannot_link=csr_matrix(x))
    with pytest.raises(ValueError, match="dense"):
        HDBSCAN(algorithm=ALGORITHM).fit(csr_matrix(x))
    with pytest.raises(ValueError, match="min_samples"):
        compute_minimum_spanning_tree(x, algorithm=ALGORITHM, min_samples=0)
