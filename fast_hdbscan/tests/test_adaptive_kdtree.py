"""Structure, exactness and scheduling checks for variable-depth leaves."""

import numpy as np
import pytest

from fast_hdbscan.adaptive_kdtree import _build_adaptive_kdtree, _build_levels
from fast_hdbscan.boruvka import _build_sesqui_tree, _query_neighbors
from fast_hdbscan.numba_kdtree import (
    _STACK_SIZE,
    _packed_self_query,
    _screen_leaf,
    rdist,
)


@pytest.mark.parametrize("dim", [4, 5])
def test_adaptive_structure_and_parallel_build(dim):
    rng = np.random.default_rng(10)
    x = rng.normal(size=(17011, dim)).astype(np.float32)
    x[::7] *= 100
    x[::19] = 0
    tree = _build_levels(x, 52, False)
    parallel = _build_levels(x, 52, True)
    for expected, actual in zip(tree, parallel):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.sort(tree.idx_array), np.arange(len(x)))
    starts = tree.idx_start[tree.leaves]
    ends = tree.idx_end[tree.leaves]
    assert starts[0] == 0 and ends[-1] == len(x)
    np.testing.assert_array_equal(ends[:-1], starts[1:])
    assert np.all((ends - starts >= 8) & (ends - starts <= 52))
    depths = np.zeros(len(tree.is_leaf), dtype=int)
    for node, (start, end) in enumerate(zip(tree.idx_start, tree.idx_end)):
        points = x[tree.idx_array[start:end]]
        np.testing.assert_array_equal(tree.node_bounds[0, node], points.min(axis=0))
        np.testing.assert_array_equal(tree.node_bounds[1, node], points.max(axis=0))
        left = tree.children[node]
        if tree.is_leaf[node]:
            assert left == -1
            continue
        assert left > node and left % 2 == 1
        assert tree.parents[left] == tree.parents[left + 1] == node
        assert tree.idx_start[left] == start and tree.idx_end[left + 1] == end
        assert tree.idx_end[left] == tree.idx_start[left + 1]
        depths[left : left + 2] = depths[node] + 1
    assert np.ptp(depths[tree.leaves]) > 0
    assert depths.max() < _STACK_SIZE


def test_midpoint_slides_and_depth_is_bounded():
    # A midpoint cut would leave just one point on the right.
    x = np.zeros((512, 4), np.float32)
    x[-1] = 1
    tree = _build_adaptive_kdtree(x, 52)
    assert tree.idx_end[1] == len(x) - 8
    assert tree.idx_array[-8:].max() == len(x) - 1

    # At each level the next group is much larger in magnitude. A naive
    # midpoint tree would overrun the fixed traversal stack.
    x = np.zeros((512, 5), np.float32)
    x[:, 0] = np.repeat(np.exp2(np.arange(-64, 64, 2)), 8)
    tree = _build_adaptive_kdtree(x, 16)
    depths = np.zeros(len(tree.is_leaf), dtype=int)
    for node in range(1, len(depths)):
        depths[node] = depths[tree.parents[node]] + 1
    assert depths.max() == _STACK_SIZE - 1
    assert np.all(tree.idx_end[tree.leaves] - tree.idx_start[tree.leaves] <= 16)
    for result, expected in zip(
        _query_neighbors(tree, 6, True), _packed_self_query(tree, 6)
    ):
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dim,width", [(4, 8), (4, 10), (5, 6), (5, 16)])
def test_adaptive_leaf_queries_match_root_on_ties(dim, width):
    rng = np.random.default_rng(141)
    for x in (
        rng.normal(size=(701, dim)),
        rng.integers(0, 4, size=(513, dim)),
        np.zeros((301, dim)),
        np.nextafter(
            np.ones((317, dim), np.float32), rng.integers(0, 3, (317, dim)).astype("f")
        ),
    ):
        tree = _build_adaptive_kdtree(x.astype(np.float32), 52)
        for result, expected in zip(
            _query_neighbors(tree, width, True), _packed_self_query(tree, width)
        ):
            np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dim", [4, 5])
@pytest.mark.parametrize("width", [6, 8, 64])
def test_screen_matches_stable_scan(dim, width):
    # Offset the leaf and end it at the last row, including partial groups
    # and the high bit of a full mask. Every eighth row ties for best.
    start = 3
    rng = np.random.default_rng(787)
    x = rng.normal(size=(start + 65, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1)[:, None]
    x[start + 7 :: 8] = 0
    point = np.zeros(dim, np.float32)
    for size in range(1, 66):
        end = start + size
        columns = np.ascontiguousarray(x[:end].T) if dim == 5 else None
        for radius in (np.float32(1), np.float32(np.inf)):
            ds = np.full(width, radius, np.float32)
            ids = np.full(width, -1, np.int32)
            limit = _screen_leaf(
                x[:end], point, start, end, ds, ids, radius, dim, columns
            )
            candidates = [(rdist(point, x[i]), i) for i in range(start, end)]
            expected = sorted(pair for pair in candidates if pair[0] < radius)[:width]
            expected.extend([(radius, -1)] * (width - len(expected)))
            np.testing.assert_array_equal(ids, [i for _, i in expected])
            np.testing.assert_array_equal(ds, [d for d, _ in expected])
            assert limit == ds[-1]


@pytest.mark.parametrize("dim,limit", [(4, 9), (5, 15)])
def test_adaptive_dispatch(dim, limit):
    x = np.zeros((128, dim), np.float32)
    x.flags.writeable = False
    assert hasattr(_build_sesqui_tree(x, limit), "leaves")
    assert not x.flags.writeable
    assert not hasattr(_build_sesqui_tree(x, limit + 1), "leaves")
    assert not hasattr(_build_sesqui_tree(x, 5, np.ones(len(x))), "leaves")
