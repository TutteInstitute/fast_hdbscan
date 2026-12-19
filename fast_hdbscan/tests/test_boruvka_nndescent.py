"""Connectivity, MRD weights and cut searches on the experimental ANN path."""

from types import SimpleNamespace

import numba
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs

pytest.importorskip("pynndescent")
from pynndescent.distances import euclidean

from fast_hdbscan import HDBSCAN, PLSCAN
from fast_hdbscan.boruvka_nndescent import _boruvka, _repair_rows
from fast_hdbscan.hdbscan import compute_minimum_spanning_tree

ALGORITHM = "boruvka_nndescent"


def _check_tree(edges, matrix, core, exact=False):
    n = len(core)
    assert edges.shape == (n - 1, 3)
    assert np.isfinite(edges).all()
    u, v = edges[:, :2].astype(np.intp).T
    assert np.all((u >= 0) & (v >= 0) & (u < n) & (v < n) & (u != v))
    # Check connectivity independently of weights, including zero edges.
    graph = csr_matrix((np.ones(n - 1), (u, v)), shape=(n, n))
    assert connected_components(graph, directed=False)[0] == 1
    mrd = np.maximum(matrix, np.maximum.outer(core, core))
    np.testing.assert_allclose(edges[:, 2], mrd[u, v], rtol=2e-5, atol=1e-6)
    if exact:
        # Every edge on the tree path i -> j must be no heavier than
        # the direct MRD edge. This also checks zero weights and ties.
        paths = np.full_like(mrd, np.inf)
        paths[u, v] = paths[v, u] = edges[:, 2]
        np.fill_diagonal(paths, 0)
        for i in range(n):
            np.minimum(paths, np.maximum.outer(paths[:, i], paths[i]), out=paths)
        assert np.all(paths <= mrd + 1e-5)


@pytest.mark.parametrize("min_samples", [1, 4, 12])
def test_full_rows_preserve_exact_mrd(min_samples):
    x = np.random.default_rng(42).integers(-2, 3, size=(70, 3)).astype(np.float32)
    matrix = cdist(x, x)
    # Supply exact, complete rows independently of PyNNDescent recall.
    ranked = matrix.copy()
    np.fill_diagonal(ranked, np.inf)
    ids = np.argsort(ranked, axis=1)[:, :-1].astype(np.int32)
    d = np.take_along_axis(matrix, ids, axis=1)
    core = np.zeros(len(x)) if min_samples == 1 else d[:, min_samples - 1].copy()
    edges = _boruvka(SimpleNamespace(_raw_data=x), ids, d, core, euclidean)
    _check_tree(edges, matrix, core, exact=True)


def test_search_can_improve_a_connected_graph():
    # The exact 2NN graph connects two triangles via (2, 3). The
    # lighter edge (0, 5) is absent from both endpoints' neighbor lists.
    x = np.array([[13, 21], [20, 29], [3, 29], [2, 13], [0, 4], [6, 10]], np.float32)
    matrix = cdist(x, x)
    ids = np.argsort(matrix, axis=1)[:, 1:3].astype(np.int32)
    d = np.take_along_axis(matrix, ids, axis=1)
    core = np.zeros(len(x))
    index = SimpleNamespace(_raw_data=x)
    edges = _boruvka(index, ids, d, core, euclidean)
    _check_tree(edges, matrix, core, exact=True)
    assert edges[:, 2].max() == pytest.approx(matrix[0, 5])


def test_two_point_islands_without_rp_forest():
    # A fixed number of distinct starting points per component would
    # hang on these islands. A single input permutation suffices.
    x = np.repeat(np.arange(97, dtype=np.float32), 2).reshape(-1, 1)
    ids = (np.arange(len(x), dtype=np.int32) ^ 1).reshape(-1, 1)
    core = np.zeros(len(x))
    edges = _boruvka(
        SimpleNamespace(_raw_data=x), ids, np.zeros(ids.shape), core, euclidean
    )
    _check_tree(edges, cdist(x, x), core, exact=True)


@pytest.mark.parametrize(
    "metric, scipy_metric, kwds",
    [
        ("euclidean", "euclidean", {}),
        ("cosine", "cosine", {}),
        ("manhattan", "cityblock", {}),
        ("minkowski", "minkowski", {"p": 1.5}),
    ],
)
def test_disconnected_index_has_real_cross_edges(metric, scipy_metric, kwds):
    x, y = make_blobs(252, centers=7, n_features=40, cluster_std=0.25, random_state=9)
    edges, ids, core = compute_minimum_spanning_tree(
        x,
        min_samples=4,
        metric=metric,
        metric_kwds=kwds,
        algorithm=ALGORITHM,
        knn_k=10,
        reproducible=True,
    )
    assert ids.shape == (len(x), 4)
    assert np.all(ids != np.arange(len(x))[:, None])
    assert np.all(y[ids] == y[:, None])
    matrix = cdist(x, x, metric=scipy_metric, **kwds)
    np.testing.assert_allclose(
        core, matrix[np.arange(len(x)), ids[:, -1]], atol=1e-6, rtol=2e-5
    )
    _check_tree(edges, matrix, core)
    u, v = edges[:, :2].astype(np.intp).T
    assert np.sum(y[u] != y[v]) == 6


def test_cosine_crosses_antipodal_groups():
    x = np.repeat(np.array([[1, 0], [-1, 0]], np.float32), 20, axis=0)
    edges, _, core = compute_minimum_spanning_tree(
        x,
        algorithm=ALGORITHM,
        metric="cosine",
        min_samples=1,
        knn_k=5,
        reproducible=True,
    )
    _check_tree(edges, cdist(x, x, "cosine"), core, exact=True)
    assert edges[:, 2].max() == pytest.approx(2.0)


def test_repair_incomplete_rows():
    x = np.array([[0], [1], [3]], np.float32)
    ids = np.array([[1], [1], [-1]], np.int32)
    distances = np.array([[1.0], [0.0], [np.inf]])
    _repair_rows(x, euclidean, ids, distances)
    np.testing.assert_array_equal(ids[:, 0], [1, 0, 1])
    np.testing.assert_array_equal(distances[:, 0], [1, 1, 2])


def test_parallel_search_is_repeatable_on_fixed_index():
    x, _ = make_blobs(400, centers=40, n_features=10, cluster_std=0.05, random_state=9)
    x = x.astype(np.float32)
    d = cdist(x, x)
    ids = np.argsort(d, axis=1)[:, 1:5].astype(np.int32)
    distances = np.take_along_axis(d, ids, axis=1)
    rng = np.random.default_rng(5)
    leaves = np.array([rng.permutation(len(x)) for _ in range(5)], np.int32)
    index = SimpleNamespace(_raw_data=x, _rp_forest=leaves)
    args = index, ids, distances, distances[:, -1].copy(), euclidean
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        expected = _boruvka(*args)
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        np.testing.assert_array_equal(_boruvka(*args), expected)
    finally:
        numba.set_num_threads(previous)


def test_estimators_and_reproducibility():
    x, _ = make_blobs(240, centers=4, n_features=3, random_state=4, cluster_std=0.2)
    kwargs = dict(algorithm=ALGORITHM, min_samples=5, reproducible=True)
    a = HDBSCAN(**kwargs).fit(x)
    b = HDBSCAN(**kwargs).fit(x)
    np.testing.assert_array_equal(a._min_spanning_tree, b._min_spanning_tree)
    assert np.isfinite(a._min_spanning_tree).all()
    assert PLSCAN(**kwargs).fit(x).labels_.shape == (len(x),)


def test_input_contract():
    x = np.eye(12)
    mst, ids, core = compute_minimum_spanning_tree(x[:1], algorithm=ALGORITHM)
    assert mst.shape == (0, 3) and ids.shape == (1, 0) and np.isinf(core[0])
    for kwargs in [
        dict(min_samples=0),
        dict(min_samples=len(x)),
        dict(knn_k=-1),
        dict(metric="precomputed"),
        dict(cannot_link=csr_matrix(x)),
    ]:
        with pytest.raises(ValueError):
            compute_minimum_spanning_tree(x, algorithm=ALGORITHM, **kwargs)
    with pytest.raises(ValueError, match="dense"):
        compute_minimum_spanning_tree(csr_matrix(x), algorithm=ALGORITHM)
    with pytest.raises(NotImplementedError, match="sample_weights"):
        compute_minimum_spanning_tree(
            x, algorithm=ALGORITHM, sample_weights=np.ones(len(x))
        )


def test_alternating_search_uses_reachability_and_reverse_arcs():
    from fast_hdbscan.boruvka_nndescent import _reverse_arcs, _search_pair

    # Vertex 1 is closest to the opposite side but has a large core.
    # The only route to vertex 2 is against a directed neighbor arc.
    x = np.array([[0], [4], [3], [10], [8]], np.float32)
    core = np.array([0.0, 15.0, 0.0, 0.0, 0.0])
    ids = np.array([[1], [0], [0], [4], [3]], np.int32)
    labels = np.array([0, 0, 0, 1, 1], np.int32)
    seen = np.zeros(1, np.uint8)
    w, i, j = _search_pair(
        x, euclidean, labels, core, ids, *_reverse_arcs(ids), 0, 3, 10.0, seen
    )
    assert w == 5.0 and {i, j} == {2, 4}
    assert not seen.any()


def test_tiny_islands_in_scrambled_leaf_order():
    # With a 1NN index every walk is confined to one pair on each
    # side. The closest two pairs may be far apart in the leaf order.
    x = np.repeat(np.arange(16, dtype=np.float32), 2).reshape(-1, 1)
    ids = (np.arange(len(x), dtype=np.int32) ^ 1).reshape(-1, 1)
    order = np.random.default_rng(721).permutation(len(x)).reshape(1, -1)
    index = SimpleNamespace(_raw_data=x, _rp_forest=order)
    core = np.zeros(len(x))
    edges = _boruvka(index, ids, np.zeros(ids.shape), core, euclidean)
    _check_tree(edges, cdist(x, x), core, exact=True)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_construction_only_index(metric):
    from fast_hdbscan._nndescent_index import build_mst_index

    x, _ = make_blobs(1200, centers=12, n_features=10, cluster_std=0.2, random_state=37)
    x = x.astype(np.float32)
    saved = x.copy()
    index, ids, d = build_mst_index(x, 9, metric, 0)
    assert ids.shape[1] == (28 if metric == "cosine" else 24)
    assert np.all(ids != np.arange(len(x))[:, None])
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    assert np.all(np.diff(d, axis=1) >= 0)
    assert np.all((ids >= 0) & (ids < len(x)))
    ref = cdist(x, x, metric=metric)
    ref_rows = np.take_along_axis(ref, ids, axis=1)
    np.testing.assert_allclose(d, ref_rows, rtol=2e-5, atol=1e-6)
    exact = np.argsort(ref, axis=1)[:, 1:10]
    assert (exact[:, :, None] == ids[:, None, :9]).any(axis=2).mean() > 0.995
    outputs = compute_minimum_spanning_tree(
        x, algorithm=ALGORITHM, min_samples=9, metric=metric, reproducible=True
    )
    edges, near, core = outputs
    np.testing.assert_array_equal(near, ids[:, :9])
    np.testing.assert_array_equal(core, d[:, 8])
    np.testing.assert_array_equal(x, saved)
    _check_tree(edges, ref, core)
    for a, b in zip(
        outputs,
        compute_minimum_spanning_tree(
            x, algorithm=ALGORITHM, min_samples=9, metric=metric, reproducible=True
        ),
    ):
        np.testing.assert_array_equal(a, b)


def test_candidate_lists_exclude_padding_and_reciprocal_duplicates():
    from fast_hdbscan._nndescent_index import _sample_candidates

    ids = np.array([[1, 2], [0, -1], [1, 3], [0, -1]], dtype=np.int32)
    flags = np.array([[1, 0], [1, 0], [1, 1], [0, 0]], dtype=np.uint8)
    new = np.empty((4, 4), np.int32)
    old = np.empty_like(new)
    _sample_candidates((ids, np.zeros_like(ids, dtype=np.float32), flags), new, old, 0)
    for i, (fresh, previous) in enumerate(
        [([1], [2, 3]), ([0, 2], []), ([1, 3], [0]), ([2], [0])]
    ):
        assert sorted(new[i][new[i] >= 0]) == fresh
        assert sorted(old[i][old[i] >= 0]) == previous
    assert not flags.any()


def test_jump_minima_survive_contraction():
    from fast_hdbscan.boruvka_nndescent import _seed_cuts

    rng = np.random.default_rng(822)
    x = rng.standard_normal((5000, 5)).astype(np.float32)
    orders = np.asarray([rng.permutation(len(x)) for _ in range(4)], np.int32)
    core = np.zeros(len(x))
    labels = np.arange(len(x), dtype=np.int32) % 16
    jumps = np.full((len(orders), 16**2, 3), np.inf)
    _seed_cuts(
        orders, x, euclidean, labels, core, np.full((16, 3), np.inf), 10, jumps, True
    )
    for count in (7, 3, 2):
        labels %= count
        args = orders, x, euclidean, labels, core, np.full((count, 3), np.inf), 10
        expected = _seed_cuts(*args, np.empty((0, 0, 3)), False)
        actual = _seed_cuts(*args, jumps, False)
        np.testing.assert_array_equal(actual, expected)


def test_explicit_width_selects_general_index(monkeypatch):
    from fast_hdbscan import boruvka_nndescent as backend

    original = backend.build_knn_graph
    widths = []

    def record(x, k, *args):
        widths.append(k)
        return original(x, k, *args)

    monkeypatch.setattr(backend, "build_knn_graph", record)
    x = np.random.default_rng(33).standard_normal((1100, 10))
    compute_minimum_spanning_tree(
        x, algorithm=ALGORITHM, min_samples=9, knn_k=27, reproducible=True
    )
    assert widths == [27]


@pytest.mark.parametrize("dimension", [5, 10, 20, 64])
def test_candidate_capacity_covers_all_outgoing_neighbors(dimension):
    from fast_hdbscan._nndescent_index import _widths

    for angular in (False, True):
        for n in (1024, 1_000_000):
            for m in range(1, 21 if angular else 33):
                width, capacity = _widths(m, dimension, n, angular)
                assert m <= width <= capacity


def test_selective_refinement_reaches_missing_neighbor_through_incoming_arc():
    from fast_hdbscan.boruvka_nndescent import _refine_cores

    # The only route from 0 to its missing nearest neighbor is via
    # an unseen point at distance >= 15 followed by an incoming arc.
    x = np.array([0, *range(10, 28), 0.5], np.float32)[:, None]
    matrix = cdist(x, x)
    ids = np.argsort(matrix, axis=1)[:, 1:6].astype(np.int32)
    ids[0] = np.arange(1, 6)
    ids[-1] = np.arange(6, 11)
    d = np.take_along_axis(matrix, ids, axis=1).astype(np.float32)
    old = d.copy()
    assert _refine_cores(x, ids, d, 5, fraction=0) == 0
    np.testing.assert_array_equal(old, d)
    assert _refine_cores(x, ids.copy(), d.copy(), 5, fraction=0.05) == 1
    assert _refine_cores(x, ids, d, 5, fraction=0.1) == 2
    np.testing.assert_array_equal(ids[0], [19, 1, 2, 3, 4])
    np.testing.assert_array_equal(d[0], [0.5, 10, 11, 12, 13])
    np.testing.assert_array_equal(old[1:-1], d[1:-1])
    assert (d <= old).all()
    np.testing.assert_array_equal(d, np.take_along_axis(matrix, ids, axis=1))


def test_refinement_is_bounded_and_uses_a_snapshot():
    from fast_hdbscan.boruvka_nndescent import _refine_cores

    rng = np.random.default_rng(872)
    x = rng.standard_normal((400, 24)).astype(np.float32)
    matrix = cdist(x, x)
    # Deliberately omit a close neighbor on many rows.
    ids = np.argsort(matrix, axis=1)[:, 2:22].astype(np.int32)
    ds = np.take_along_axis(matrix, ids, axis=1).astype(np.float32)
    previous = numba.get_num_threads()
    try:
        results = []
        for nt in (1, min(4, numba.config.NUMBA_NUM_THREADS)):
            numba.set_num_threads(nt)
            near, dist = ids.copy(), ds.copy()
            count = _refine_cores(x, near, dist, 9)
            assert count == 8  # Default budget of 2% on 400 rows
            assert 0 < (dist[:, 8] < ds[:, 8]).sum() <= count
            assert (dist <= ds).all()
            assert (np.diff(dist, axis=1) >= 0).all()
            assert (near != np.arange(len(x))[:, None]).all()
            assert (np.diff(np.sort(near, axis=1), axis=1) > 0).all()
            np.testing.assert_allclose(
                dist, np.take_along_axis(matrix, near, axis=1), rtol=1e-6
            )
            results.append((near, dist))
        for a, b in zip(*results):
            np.testing.assert_array_equal(a, b)
    finally:
        numba.set_num_threads(previous)


def test_refinement_skips_zero_cores_and_well_separated_tail(monkeypatch):
    from fast_hdbscan import boruvka_nndescent as backend

    def unexpected(*args):
        pytest.fail("No reverse graph is needed for these rows")

    monkeypatch.setattr(backend, "_reverse_arcs", unexpected)
    ids = (
        np.arange(40, dtype=np.int32)[:, None] + np.arange(1, 13, dtype=np.int32)
    ) % 40
    x = np.zeros((40, 20), np.float32)
    d = np.zeros(ids.shape, np.float32)
    assert backend._refine_cores(x, ids, d, 5) == 0
    d[:] = np.arange(1, 13)
    assert backend._refine_cores(x, ids, d, 5) == 0


def test_projection_leaves_update_disjoint_heaps():
    from fast_hdbscan._nndescent_index import _init_euclidean
    from pynndescent.utils import make_heap

    # Two trees with differently padded leaves. The second tree
    # contributes neighbors across the first tree's split.
    leaves = np.array(
        [[0, 1, 2, 3, 4], [5, 6, 7, -1, -1], [0, 2, 4, 6, -1], [1, 3, 5, 7, -1]],
        np.int32,
    )
    x = np.random.default_rng(28).normal(size=(8, 20)).astype(np.float32)
    graph = make_heap(8, 3)
    _init_euclidean(x, graph, leaves, numba.get_num_threads())
    ref = cdist(x, x)
    for i in range(len(x)):
        candidates = set(leaves[(leaves == i).any(axis=1)].ravel()) - {-1, i}
        expected = sorted(candidates, key=lambda j: ref[i, j])[:3]
        assert sorted(graph[0][i]) == sorted(expected)
        np.testing.assert_allclose(graph[1][i], ref[i, graph[0][i]] ** 2, rtol=1e-6)
    leaves[1, 0] = 0
    with pytest.raises(ValueError, match="partition"):
        _init_euclidean(x, make_heap(8, 3), leaves, numba.get_num_threads())
