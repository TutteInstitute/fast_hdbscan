"""Independent checks for the exact Euclidean Boruvka path."""

import numba
import numpy as np
import pytest
from scipy.spatial.distance import cdist

import fast_hdbscan.boruvka as boruvka
from fast_hdbscan.boruvka import (
    _component_projections,
    _projection_fringe,
    _prune_by_projection,
    _query_neighbors,
    _refresh_bounds,
    _use_projections,
)
from fast_hdbscan.hdbscan import compute_minimum_spanning_tree
from fast_hdbscan.numba_kdtree import (
    _PACKED_QUERY,
    _PRUNED_QUERY,
    _SYMMETRIC_QUERY,
    _blocked_self_query,
    _self_query_mode,
    build_kdtree,
    parallel_tree_query,
)


def _minimax_paths(weights):
    # Two vertices are connected at threshold t iff the cheapest bottleneck
    # path between them has weight <= t. This also handles zero-weight edges.
    result = weights.copy()
    np.fill_diagonal(result, 0)
    for i in range(len(result)):
        via_i = np.maximum(result[:, i, None], result[None, i, :])
        np.minimum(result, via_i, out=result)
    return result


def _check_exact(x, k, weights=None, algorithm="boruvka"):
    edges, neighbors, cores = compute_minimum_spanning_tree(
        x, min_samples=k, sample_weights=weights, algorithm=algorithm
    )
    n = len(x)
    dists = cdist(x.astype(np.float32), x.astype(np.float32))
    if weights is not None:
        order = np.argsort(dists, axis=1)
        cumulative = np.cumsum(weights[order], axis=1, dtype=np.float64)
        reached = np.minimum(np.sum(cumulative < k + 1, axis=1), n - 1)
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
    return neighbors


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
@pytest.mark.parametrize("k", [1, 2, 9, 31, 32, 99])
@pytest.mark.parametrize("kind", ["normal", "grid", "duplicates", "line"])
def test_exact_mutual_reachability(kind, k, algorithm):
    rng = np.random.default_rng(0)
    if kind == "normal":
        x = np.asfortranarray(rng.normal(size=(100, 5)))
    elif kind == "grid":
        x = np.indices((10, 10)).reshape(2, -1).T
    elif kind == "duplicates":
        x = np.repeat(rng.normal(size=(5, 2)), 20, axis=0)
    else:
        x = rng.normal(size=(100, 1))
    _check_exact(x, k, algorithm=algorithm)


@pytest.mark.parametrize("dim,n", [(3, 157), (6, 193)])
@pytest.mark.parametrize("k", [1, 5, 15])
def test_auto_exact_mutual_reachability(dim, n, k):
    # Small complete graphs exercise both sides of automatic dispatch.
    rng = np.random.default_rng(41)
    x = rng.integers(0, 12, size=(n, dim))
    x[::13] = x[0]
    weights = rng.choice([0, 0.5, 1, 2], size=n).astype(np.float32)
    _check_exact(x, k, algorithm="auto")
    _check_exact(x, k, weights, algorithm="auto")


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("k", [15, 16, 64, 65])
def test_neighbor_dispatch_boundaries(dim, k):
    # Query widths include self. Cross the padded short-list and heap
    # boundaries with enough coincident rows to displace self on ties.
    x = np.random.default_rng(15).integers(0, 12, size=(96, dim))
    x[:70] = x[0]
    _check_exact(x, np.int32(k))


def test_weighted_query_uses_actual_width():
    # The same min_samples needs either side of the 16-slot boundary.
    x = np.random.default_rng(16).normal(size=(96, 2))
    for weight in (0.5, 0.25, 1.0):
        _check_exact(x, 5, np.full(len(x), weight, dtype=np.float32))


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
@pytest.mark.parametrize("k", [1, 7, 30])
def test_weighted_core_and_edges(k, algorithm):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(112, 3))
    x[::3] = x[0]
    weights = rng.choice([0.5, 1, 2, 13], size=len(x)).astype(np.float32)
    _check_exact(x, k, weights, algorithm)


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui", "auto"])
def test_one_tiny_weight_keeps_unit_weight_neighbor_width(algorithm):
    x = np.random.default_rng(17).normal(size=(143, 2))
    weights = np.ones(len(x), dtype=np.float32)
    weights[0] = 0.001
    neighbors = _check_exact(x, 5, weights, algorithm)
    assert neighbors.shape == (len(x), 6)


@pytest.mark.parametrize("weight,width", [(2, 3), (1, 6), (0.5, 12), (1 / 16, 64)])
def test_uniform_weight_neighbor_width(weight, width):
    # The first three cases fit the exact rank in the initial query. The
    # last needs 96 points including self but stores just 64 neighbors.
    x = np.random.default_rng(31).normal(size=(149, 2))
    weights = np.full(len(x), weight, dtype=np.float32)
    neighbors = _check_exact(x, 5, weights)
    assert neighbors.shape[1] == width


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
@pytest.mark.parametrize("zeros", [False, True])
def test_fractional_weight_retries_past_heap_boundary(algorithm, zeros):
    # The near cloud cannot supply six units even in its entirety. Some
    # rows need over 80 neighbors, others finish in the initial query.
    x = np.random.default_rng(16).normal(size=(179, 3))
    x[80:] += 100
    x[1:6] = x[0]
    weights = np.ones(len(x), dtype=np.float32)
    weights[:80] = 1 / 16
    if zeros:
        weights[::11] = 0
    neighbors = _check_exact(x, 5, weights, algorithm)
    assert neighbors.shape[1] < 32


def test_tiny_weights_with_unreachable_rank():
    x = np.arange(91, dtype=np.float32)[:, None]
    weights = np.full(len(x), 0.001, dtype=np.float32)
    weights[-1] = 0  # The farthest original point must still count.
    neighbors = _check_exact(x, 5, weights)
    assert neighbors.shape[1] < len(x) - 1


@pytest.mark.parametrize("bad_weight", [-1.0, np.inf, np.nan])
def test_invalid_weights_raise_before_query(bad_weight):
    x = np.arange(16, dtype=np.float32)[:, None]
    weights = np.ones(len(x), dtype=np.float32)
    weights[0] = bad_weight
    with pytest.raises(ValueError, match="finite and non-negative"):
        compute_minimum_spanning_tree(x, min_samples=5, sample_weights=weights)


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
@pytest.mark.parametrize("dim,k", [(2, 5), (4, 5), (5, 15), (3, 30), (4, 32)])
def test_zero_weight_neighbors_do_not_truncate_core(dim, k, algorithm):
    # The first cloud has more zero-weight points than fit in a row. Only
    # the second cloud contributes to the core, but both must remain in kNN.
    rng = np.random.default_rng(13)
    x = rng.integers(0, 8, size=(157, dim))
    x[80:] += 100
    weights = np.zeros(len(x), dtype=np.float32)
    weights[80:] = rng.choice([0.5, 1, 2], size=len(x) - 80)
    _check_exact(x, k, weights, algorithm)


def test_insufficient_weight_uses_full_query_radius():
    # With fewer positive points than requested, even the second search
    # falls short. Match the farthest-point convention of a full query.
    x = np.arange(23, dtype=np.float32)[:, None]
    weights = np.zeros(len(x), dtype=np.float32)
    weights[11] = 1
    _, neighbors, cores = compute_minimum_spanning_tree(
        x, min_samples=5, sample_weights=weights
    )
    assert neighbors.shape == (len(x), 6)
    np.testing.assert_array_equal(cores, np.maximum(x[:, 0], 22 - x[:, 0]))


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
def test_six_positive_weights_reach_threshold(algorithm):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 2))
    x[-6:] += 20
    weights = np.zeros(len(x), dtype=np.float32)
    weights[-6:] = 1
    _check_exact(x, 5, weights, algorithm)


def test_weighted_retries_share_positive_only_tree(monkeypatch):
    x = np.arange(100, dtype=np.float32)[:, None]
    weights = np.zeros(len(x), dtype=np.float32)
    weights[-6:] = 1
    tree = build_kdtree(x)
    distances, neighbors = _query_neighbors(tree, 7)
    builds = []
    build = boruvka._build_kdtree

    def record_build(data, leaf_size):
        builds.append(data.copy())
        return build(data, leaf_size)

    monkeypatch.setattr(boruvka, "_build_kdtree", record_build)
    cores = boruvka.sample_weight_core_distance.py_func(
        distances, neighbors, weights, 5, tree
    )
    assert len(builds) == 1
    np.testing.assert_array_equal(builds[0], x[-6:])
    expected = np.maximum((x[:, 0] - 94) ** 2, (x[:, 0] - 99) ** 2)
    np.testing.assert_array_equal(cores, expected)


@pytest.mark.parametrize("dim", [2, 4, 5])
def test_weighted_point_parallel_determinism(dim):
    rng = np.random.default_rng(28)
    x = rng.integers(0, 32, size=(8201, dim))
    x += rng.integers(0, 500, size=(12, dim))[np.arange(len(x)) % 12]
    x[::23] = rng.integers(0, 500, size=x[::23].shape)
    weights = rng.choice([0, 0.5, 1, 2], size=len(x)).astype(np.float32)
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        reference = compute_minimum_spanning_tree(
            x, min_samples=5, sample_weights=weights, reproducible=True
        )
        for workers in (2, 4):
            numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
            result = compute_minimum_spanning_tree(
                x, min_samples=5, sample_weights=weights
            )
            for actual, expected in zip(result, reference):
                np.testing.assert_array_equal(actual, expected)
    finally:
        numba.set_num_threads(threads)


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
def test_two_points(algorithm):
    _check_exact(np.array([[0, 0], [3, 4]]), 1, algorithm=algorithm)


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
@pytest.mark.parametrize("k", [1, 9, 33])
def test_zero_weight_edges_across_leaves(k, algorithm):
    _check_exact(np.zeros((65, 2)), k, algorithm=algorithm)


@pytest.mark.parametrize(
    "dim,k", [(2, 1), (2, 10), (3, 5), (4, 3), (5, 2), (5, 4), (5, 5)]
)
def test_extra_neighbors_leave_output_rank_unchanged(dim, k):
    # Two separated clouds need at least one edge outside the retained lists.
    rng = np.random.default_rng(71)
    x = rng.normal(size=(137, dim))
    x[70:] += 50
    _check_exact(x, k)


@pytest.mark.parametrize("dim,width", [(2, 8), (3, 7), (5, 32), (10, 10)])
def test_self_query_preserves_input_ids(dim, width):
    x = np.random.default_rng(17).normal(size=(251, dim)).astype(np.float32)
    tree = build_kdtree(x, leaf_size=7)
    before = tree.data.copy()
    expected, ids = parallel_tree_query(tree, tree.data, width, True)
    actual, neighbors = _query_neighbors(tree, width)
    np.testing.assert_array_equal(tree.data, before)
    np.testing.assert_array_equal(neighbors, ids)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "dim,k,offset,scale",
    [(10, 5, 0, 1), (20, 30, 0, 1e14), (15, 64, 0, 1), (10, 5, 2**16, 1)],
)
@pytest.mark.parametrize("prune", [False, True])
def test_blocked_neighbors(dim, k, offset, scale, prune):
    # Incomplete row, column and screening blocks. Force the blocked kernel
    # even when the common offset would normally select the tree.
    x = np.random.default_rng(19).normal(size=(547, dim))
    x = (offset + scale * x).astype(np.float32)
    x[::7] = x[0]
    tree = build_kdtree(x, leaf_size=40)
    ds, ids = _blocked_self_query(tree, k + 1, prune)
    assert np.all((ids >= 0) & (ids < len(x)))
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    reference = cdist(x, x, metric="sqeuclidean")
    np.testing.assert_allclose(ds, np.sort(reference)[:, : k + 1], rtol=1e-5)
    np.testing.assert_allclose(
        ds, np.take_along_axis(reference, ids, axis=1), rtol=1e-5
    )


def test_self_query_selection():
    x = np.random.default_rng(27).normal(size=(2053, 20)).astype(np.float32)
    # One probe lands in a duplicate group with a zero fifth-neighbor radius.
    x[::40] = x[0]
    tree = build_kdtree(x, leaf_size=40)
    assert _self_query_mode(tree, 6) == _SYMMETRIC_QUERY
    # The same ambient dimension can still permit very effective pruning.
    line = np.repeat(x[:, :1], 20, axis=1)
    for data in (line, x + 1e6, x * 1e18):
        assert _self_query_mode(build_kdtree(data, leaf_size=40), 6) == _PACKED_QUERY
    for width in (6, 65):
        expected, _ = parallel_tree_query(tree, tree.data, width, True)
        actual, _ = _query_neighbors(tree, width)
        np.testing.assert_array_equal(actual, expected)


def test_pruned_subtree_batches():
    # Several subtrees per cluster, with a few much wider query radii.
    rng = np.random.default_rng(72)
    x = rng.normal(size=(8195, 15))
    x += rng.normal(size=(8, 15))[np.arange(len(x)) % 8] * 12
    x[::29] = rng.uniform(-20, 20, size=x[::29].shape)
    tree = build_kdtree(x.astype(np.float32))
    assert _self_query_mode(tree, 6) == _PRUNED_QUERY
    expected, ids = parallel_tree_query(tree, tree.data, 6, True)
    actual, neighbors = _query_neighbors(tree, 6)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(neighbors, ids)


def test_symmetric_reverse_only_neighbor():
    # The isolated point needs a neighbor in the dense block. No dense
    # point wants it back, so checking only the forward radius loses it.
    x = np.zeros((1024, 10), np.float32)
    x[:128, 0] = np.arange(128) / 256
    x[128:, 0] = np.arange(128, 1024) - 126
    tree = build_kdtree(x)
    ds, ids = _blocked_self_query(tree, 3, False)
    expected, _ = parallel_tree_query(tree, tree.data, 3, True)
    np.testing.assert_array_equal(ds, expected)
    assert 127 in ids[128]


def test_reuse_requires_proof_against_unseen_points():
    # Point 0's nearest external neighbor (1) has a large core. Point 3
    # is farther away but gives a cheaper edge. Point 2 is already internal.
    x = np.array([0, 1, -2, -2.5, -3, -3.5], dtype=np.float32)
    d = (x[:, None] - x) ** 2
    order = np.argsort(d, axis=1).astype(np.int32)
    distances = np.take_along_axis(d, order, axis=1)
    core = distances[:, 2].copy()
    components = np.array([0, 1, 0, 3, 3, 3], dtype=np.int32)
    targets = np.full(len(x), -1, np.int32)
    lower = core.copy()
    upper = np.empty_like(core)

    _refresh_bounds(
        components, targets, lower, upper, order[:, :3], distances[:, :3], core
    )
    assert targets[0] == -1
    assert lower[0] == 4
    _refresh_bounds(
        components, targets, lower, upper, order[:, :4], distances[:, :4], core
    )
    assert targets[0] == 3
    assert lower[0] == 6.25

    # After the edge becomes internal, the previous distance still rules
    # out anything cheaper, even though no retained edge attains it.
    components[3:] = 0
    _refresh_bounds(
        components, targets, lower, upper, order[:, :4], distances[:, :4], core
    )
    assert targets[0] == -1
    assert lower[0] == 6.25


def test_insufficient_neighbors():
    x = np.array([[0.0], [1.0], [10.0], [11.0]])
    edges, neighbors, cores = compute_minimum_spanning_tree(x, min_samples=8)
    assert neighbors.shape == (4, 3)
    assert edges.shape == (3, 3)
    assert np.isinf(edges[:, 2]).all()
    assert np.isinf(cores).all()


@pytest.mark.parametrize("offset,scale", [(0, 1), (2**16, 1), (0, 1e-19), (0, 1e14)])
def test_projection_bounds_survive_merges(offset, scale):
    rng = np.random.default_rng(16)
    groups = rng.permutation(np.repeat(np.arange(8), 17))
    roots = np.array([np.flatnonzero(groups == g)[-1] for g in range(8)], np.int32)
    centers = rng.normal(size=(8, 15)) * 10
    x = centers[groups] + rng.normal(size=(len(groups), 15))
    tree = build_kdtree((offset + scale * x).astype(np.float32))
    # Recover all direct float32 scores in input order, including self.
    ds, ids = parallel_tree_query(tree, tree.data, len(x), True)
    dense = np.empty_like(ds)
    np.put_along_axis(dense, ids, ds, axis=1)
    core = ds[:, 5].copy()
    projections = _component_projections(tree.data, roots[groups], len(roots), core)
    graph = np.maximum(dense, np.maximum.outer(core, core))
    lower = core.copy()
    for width in (1, 2, 4):
        # Reuse the original group geometry after representatives change.
        components = roots[groups // width * width]
        upper = np.full(len(x), np.inf, np.float32)
        _prune_by_projection(tree, components, core, lower, upper, projections)
        external = components[:, None] != components[None, :]
        best = np.where(external, graph, np.inf).min(axis=1)
        assert np.all(lower <= best)
        for c in np.unique(components):
            # Strict inequality leaves a witness for the tree to discover.
            assert best[components == c].min() < upper[c] < np.inf
        if width == 1 and scale == 1:
            assert np.count_nonzero(lower >= upper[components]) > len(x) // 2


def test_projection_coincident_centers_and_tied_edges():
    x = np.zeros((8, 10), np.float32)
    x[:, 0] = [-1, 1, -2, 2, 0, 0, 0, 0]
    components = np.repeat(np.arange(0, 8, 2, dtype=np.int32), 2)
    tree = build_kdtree(x)
    core = np.zeros(len(x), np.float32)
    projections = _component_projections(tree.data, components, 4, core)
    lower = core.copy()
    upper = np.full(len(x), np.inf, np.float32)
    _prune_by_projection(tree, components, core, lower, upper, projections)
    assert np.all(lower < upper[components])
    np.testing.assert_array_equal(lower, core)


@pytest.mark.parametrize("isolated", [False, True])
def test_high_core_point_can_supply_the_cheapest_edge(isolated):
    # The point at 12 either belongs to the left group or is a group
    # by itself. Its edge to 20 costs 10, less than the projected gap of
    # 20 between the two groups of low-core points.
    x = np.zeros((21, 10), np.float32)
    x[10:20, 0] = 20
    x[20, 0] = 12
    components = np.zeros(len(x), np.int32)
    components[10:20] = 10
    components[20] = 20 if isolated else 0
    core = np.ones(len(x), np.float32)
    core[20] = 100
    tree = build_kdtree(x)
    projections = _component_projections(x, components, 3 if isolated else 2, core)
    np.testing.assert_array_equal(projections.fringe, [20])
    lower = core.copy()
    upper = np.full_like(core, np.inf)
    _prune_by_projection(tree, components, core, lower, upper, projections)
    assert upper[10] == np.nextafter(np.float32(100), np.float32(np.inf))
    assert upper[components[20]] == upper[10]
    assert lower[20] < upper[components[20]]
    assert np.all(lower[10:20] < upper[10])
    assert np.all(lower[:10] <= (144 if isolated else 400))


def test_projection_fringe_respects_scale_and_size():
    x = np.zeros((100, 10), np.float32)
    x[50:, 0] = 100
    core = np.ones(len(x), np.float32)
    core[:10] = 25  # Less dense cluster, still compact on this data scale.
    assert not len(_projection_fringe(x, core))
    core[:10] = 2500
    np.testing.assert_array_equal(_projection_fringe(x, core), np.arange(10))
    np.testing.assert_array_equal(
        _projection_fringe(x * 2 + 2**16, core * 4), np.arange(10)
    )
    core[:30] = 2500
    assert not len(_projection_fringe(x, core))


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
@pytest.mark.parametrize("noisy", [False, True])
def test_clustered_projection_mst(noisy, algorithm):
    rng = np.random.default_rng(9)
    x = np.repeat(rng.normal(size=(8, 10)) * 10, 64, axis=0)
    x += rng.normal(size=x.shape)
    if noisy:
        x[::20] = rng.uniform(-20, 20, size=x[::20].shape)
    components = np.repeat(np.arange(0, len(x), 64, dtype=np.int32), 64)
    lower = np.ones(len(x), np.float32)
    upper = np.full_like(lower, np.inf)
    assert _use_projections(10, 8, components, lower, upper)
    assert not _use_projections(10, 8, components, lower, lower)
    _check_exact(x, 5, algorithm=algorithm)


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


@pytest.mark.parametrize("algorithm", ["boruvka", "boruvka_sesqui"])
@pytest.mark.parametrize(
    "dim,n,clustered",
    [
        (2, 17000, False),
        (3, 17000, True),
        (4, 17000, True),
        (5, 17000, True),
        (20, 2053, False),
        (15, 12289, True),
    ],
)
def test_parallel_determinism(dim, n, clustered, algorithm):
    # Exercise parallel construction, blocked kNN and component projections.
    rng = np.random.default_rng(4)
    x = rng.integers(0, 150, size=(n, dim))
    if clustered:
        x += rng.integers(0, 3000, size=(12, dim))[np.arange(n) % 12]
        x[::20] = rng.integers(0, 3000, size=x[::20].shape)
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        reference = compute_minimum_spanning_tree(
            x, min_samples=5, reproducible=True, algorithm=algorithm
        )
        numba.set_num_threads(min(numba.config.NUMBA_NUM_THREADS, 4))
        for reproducible in (False, True):
            result = compute_minimum_spanning_tree(
                x, min_samples=5, reproducible=reproducible, algorithm=algorithm
            )
            for actual, expected in zip(result, reference):
                np.testing.assert_array_equal(actual, expected)
    finally:
        numba.set_num_threads(threads)
