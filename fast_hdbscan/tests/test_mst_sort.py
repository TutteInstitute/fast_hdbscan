"""Ordering and stability of the shared MST-to-linkage step."""

import numba
import numpy as np
import pytest
from sklearn.datasets import make_blobs

from fast_hdbscan import HDBSCAN, layer_clusters
from fast_hdbscan.hdbscan import compute_minimum_spanning_tree
from fast_hdbscan.mst_sort import sort_mst_edges


def _check_order(edges):
    original = edges.copy()
    expected = edges[np.lexsort((edges[:, 1], edges[:, 0], edges[:, 2]))]
    result = sort_mst_edges(edges)
    assert result.dtype == edges.dtype
    assert not np.shares_memory(result, edges)
    # Include the sign of zero to catch changes of order on identical keys.
    assert result.tobytes() == expected.tobytes()
    assert edges.tobytes() == original.tobytes()


@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 4097])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sort_mst_edges(n, dtype):
    rng = np.random.default_rng(42)
    edges = rng.integers(0, 15, size=(n, 3)).astype(dtype)
    edges[::3, 2] = np.inf
    edges[::7, 2] = -np.inf
    edges[::11, 2] = -0.0
    edges[::13, 2] = 0.0
    _check_order(edges)
    _check_order(edges[np.argsort(edges[:, 2])])


def test_sort_mst_edge_layouts_and_nan_fallback():
    edges = np.random.default_rng(33).normal(size=(600, 3))
    edges.flags.writeable = False
    _check_order(edges[::-1])
    _check_order(np.asfortranarray(edges))
    for col in range(3):
        x = edges.copy()
        x[::5, col] = np.nan
        _check_order(x)


def test_parallel_mst_sort_stable_across_block_boundaries():
    rng = np.random.default_rng(345)
    edges = rng.integers(0, 12, size=(150013, 3)).astype(np.float64)
    # Three neighboring float64 weights have the same radix prefix. Their
    # run crosses multiple block boundaries and needs a full stable merge.
    bits = np.float64(1.0).view(np.uint64) + rng.integers(
        0, 3, size=len(edges), dtype=np.uint64
    )
    edges[:, 2] = bits.view(np.float64)
    edges[::7, 2] = np.inf
    edges[::11, 2] = -1
    edges[::17, 2] = -0.0
    edges[::19, 2] = 0.0
    previous = numba.get_num_threads()
    try:
        for threads in (1, 2, 4):
            if threads <= numba.config.NUMBA_NUM_THREADS:
                numba.set_num_threads(threads)
                _check_order(edges)
                assert numba.get_num_threads() == threads
    finally:
        numba.set_num_threads(previous)


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui", "wspd", "kruskal"])
def test_estimators_share_mst_order(algorithm, monkeypatch):
    data, _ = make_blobs(n_samples=700, n_features=4, centers=5, random_state=14)
    data = data.astype(np.float32)
    kwargs = {"algorithm": algorithm, "min_samples": 5}
    if algorithm == "kruskal":
        kwargs["knn_k"] = 30
    raw = compute_minimum_spanning_tree(data, **kwargs)[0]
    order = np.lexsort((raw[:, 1], raw[:, 0], raw[:, 2]))
    model = HDBSCAN(**kwargs).fit(data)
    np.testing.assert_array_equal(model._min_spanning_tree, raw[order])

    # PLSCAN rescales the weights before linkage. Check the keys at the
    # point of use, including the separate cluster-count search.
    observed = []
    linkage = layer_clusters.mst_to_linkage_tree

    def check_linkage(edges):
        order = np.lexsort((edges[:, 1], edges[:, 0], edges[:, 2]))
        np.testing.assert_array_equal(edges, edges[order])
        observed.append(len(edges))
        return linkage(edges)

    monkeypatch.setattr(layer_clusters, "mst_to_linkage_tree", check_linkage)
    layer_clusters.build_cluster_layers(data, **kwargs)
    if algorithm == "boruvka":
        layer_clusters.binary_search_for_n_clusters(data, 5, numba.get_num_threads())
    assert len(observed) == (2 if algorithm == "boruvka" else 1)
