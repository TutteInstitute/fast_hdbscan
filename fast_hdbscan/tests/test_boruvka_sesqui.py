"""Regression and integration tests for leaf-query Borůvka."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.datasets import make_blobs

from fast_hdbscan import HDBSCAN, PLSCAN, approximate_predict, fast_hdbscan
from fast_hdbscan.boruvka_sesqui import _node_min_cores, _search_leaves
from fast_hdbscan.hdbscan import compute_minimum_spanning_tree
from fast_hdbscan.numba_kdtree import build_kdtree, parallel_tree_query


ALGORITHM = "boruvka_sesqui"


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


def test_leaf_estimator_consumers():
    x, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.4, random_state=0)
    options = dict(algorithm=ALGORITHM, min_samples=5, min_cluster_size=10)
    model = HDBSCAN(**options, prediction_data=True).fit(x)
    labels, probabilities = fast_hdbscan(x, **options)
    np.testing.assert_array_equal(model.labels_, labels)
    np.testing.assert_allclose(model.probabilities_, probabilities)
    predicted, _ = approximate_predict(model, x)
    certain = probabilities == 1
    assert certain.any()
    np.testing.assert_array_equal(predicted[certain], labels[certain])
    assert np.isfinite(model.relative_validity_)
    layered = PLSCAN(algorithm=ALGORITHM, min_samples=5).fit(x)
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
