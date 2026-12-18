"""Independent checks for the exact Euclidean Boruvka path."""

import numba
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from fast_hdbscan.hdbscan import compute_minimum_spanning_tree
from fast_hdbscan.numba_kdtree import build_kdtree, parallel_tree_query


def _minimax_paths(weights):
    # Two vertices are connected at threshold t iff the cheapest bottleneck
    # path between them has weight <= t. This also handles zero-weight edges.
    result = weights.copy()
    np.fill_diagonal(result, 0)
    for i in range(len(result)):
        via_i = np.maximum(result[:, i, None], result[None, i, :])
        np.minimum(result, via_i, out=result)
    return result


def _check_exact(x, k, weights=None):
    edges, neighbors, cores = compute_minimum_spanning_tree(
        x, min_samples=k, sample_weights=weights
    )
    n = len(x)
    dists = cdist(x.astype(np.float32), x.astype(np.float32))
    if weights is not None:
        order = np.argsort(dists, axis=1)
        cumulative = np.cumsum(weights[order], axis=1)
        reached = np.argmax(cumulative >= k + 1, axis=1)
        expected = dists[np.arange(n), order[np.arange(n), reached]]
    else:
        assert neighbors.shape == (n, k)
        expected = np.partition(dists, k, axis=1)[:, k] if k > 1 else np.zeros(n)
    np.testing.assert_allclose(cores, expected, rtol=1e-5)

    assert neighbors.dtype == np.int32
    assert np.all((neighbors >= 0) & (neighbors < n))
    assert not np.any(neighbors == np.arange(n)[:, None])
    assert np.all(np.diff(np.sort(neighbors, axis=1), axis=1) > 0)
    np.testing.assert_allclose(
        np.take_along_axis(dists, neighbors, axis=1),
        np.sort(dists, axis=1)[:, 1 : 1 + neighbors.shape[1]],
        rtol=1e-5,
    )

    assert edges.shape == (n - 1, 3)
    assert edges.dtype == np.float64
    src, dst = edges[:, :2].astype(np.intp).T
    assert np.all((src >= 0) & (src < n) & (dst >= 0) & (dst < n) & (src != dst))
    complete = np.maximum(dists, np.maximum.outer(expected, expected))
    np.testing.assert_allclose(edges[:, 2], complete[src, dst], rtol=1e-5)
    tree = np.full_like(complete, np.inf)
    tree[src, dst] = tree[dst, src] = edges[:, 2]
    np.testing.assert_allclose(
        _minimax_paths(tree), _minimax_paths(complete), rtol=1e-5
    )


@pytest.mark.parametrize("k", [1, 2, 9, 31, 32, 99])
@pytest.mark.parametrize("kind", ["normal", "grid", "duplicates", "line"])
def test_exact_mutual_reachability(kind, k):
    rng = np.random.default_rng(0)
    if kind == "normal":
        x = np.asfortranarray(rng.normal(size=(100, 5)))
    elif kind == "grid":
        x = np.indices((10, 10)).reshape(2, -1).T
    elif kind == "duplicates":
        x = np.repeat(rng.normal(size=(5, 2)), 20, axis=0)
    else:
        x = rng.normal(size=(100, 1))
    _check_exact(x, k)


@pytest.mark.parametrize("k", [1, 7, 30])
def test_weighted_core_and_edges(k):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(112, 3))
    x[::3] = x[0]
    weights = rng.choice([0.5, 1, 2, 13], size=len(x)).astype(np.float32)
    _check_exact(x, k, weights)


def test_two_points():
    _check_exact(np.array([[0, 0], [3, 4]]), 1)


@pytest.mark.parametrize("k", [1, 9, 33])
def test_zero_weight_edges_across_leaves(k):
    _check_exact(np.zeros((65, 2)), k)


def test_insufficient_neighbors():
    x = np.array([[0.0], [1.0], [10.0], [11.0]])
    edges, neighbors, cores = compute_minimum_spanning_tree(x, min_samples=8)
    assert neighbors.shape == (4, 3)
    assert edges.shape == (3, 3)
    assert np.isinf(edges[:, 2]).all()
    assert np.isinf(cores).all()


@pytest.mark.parametrize("k", [1, 10, 33])
def test_query_other_points(k):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(150, 3)).astype(np.float32)
    y = rng.normal(size=(48, 3)).astype(np.float32)
    tree = build_kdtree(x, leaf_size=8)
    dists, ids = parallel_tree_query(tree, y, k)
    reference = cdist(y, x)
    np.testing.assert_allclose(dists, np.sort(reference)[:, :k], rtol=1e-5)
    np.testing.assert_allclose(
        dists, np.take_along_axis(reference, ids, axis=1), rtol=1e-5
    )


def test_parallel_determinism():
    # Enough points for parallel construction and multiple query blocks.
    x = np.random.default_rng(4).integers(0, 150, size=(17000, 2))
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        reference = compute_minimum_spanning_tree(x, min_samples=5, reproducible=True)
        numba.set_num_threads(min(numba.config.NUMBA_NUM_THREADS, 4))
        for reproducible in (False, True):
            result = compute_minimum_spanning_tree(
                x, min_samples=5, reproducible=reproducible
            )
            for actual, expected in zip(result, reference):
                np.testing.assert_array_equal(actual, expected)
    finally:
        numba.set_num_threads(threads)
