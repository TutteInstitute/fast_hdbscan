import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.neighbors import KDTree

from fast_hdbscan.numba_kdtree import (
    NumbaKDTree,
    _partition_indices,
    build_kdtree,
    kdtree_to_numba,
)


@pytest.mark.parametrize("n", [129, 130, 131, 193, 257, 1024, 4097])
def test_block_partition_preserves_swap_order(n):
    # Include offsets, ties, unbalanced pivots and partial final blocks.
    rng = np.random.default_rng(17)
    data = rng.integers(0, 7, size=(n + 10, 2)).astype(np.float32)
    data[:, 0] = 0
    start, end = 5, 5 + n
    for axis in (0, 1):
        for pivot in (start, start + n // 2, end - 1):
            order = rng.permutation(len(data))
            expected = order.copy()
            expected[pivot], expected[end - 1] = expected[end - 1], expected[pivot]
            rows = expected[start : end - 1]
            p = expected[end - 1]
            values = data[rows, axis]
            before = (values < data[p, axis]) | ((values == data[p, axis]) & (rows < p))
            cut = np.count_nonzero(before)
            # Pair the misplaced entries nearest each end first.
            left = np.flatnonzero(~before[:cut])
            right = cut + np.flatnonzero(before[cut:])[::-1]
            rows[left], rows[right] = rows[right], rows[left]
            mid = start + cut
            expected[mid], expected[end - 1] = expected[end - 1], expected[mid]
            assert _partition_indices(data, order, axis, start, end, pivot) == mid
            np.testing.assert_array_equal(order, expected)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5, 6])
def test_node_bounds_match_descendant_extrema(dim):
    data = np.random.default_rng(31).normal(size=(1031, dim)).astype(np.float32)
    data[::5] = data[0]
    tree = build_kdtree(data, leaf_size=10)
    for node, (start, end) in enumerate(zip(tree.idx_start, tree.idx_end)):
        points = data[tree.idx_array[start:end]]
        np.testing.assert_array_equal(tree.node_bounds[0, node], points.min(axis=0))
        np.testing.assert_array_equal(tree.node_bounds[1, node], points.max(axis=0))


def test_kdtree_to_numba_basic():
    X, _ = load_iris(return_X_y=True)
    sklearn_tree = KDTree(X)
    numba_tree = kdtree_to_numba(sklearn_tree)
    assert isinstance(numba_tree, NumbaKDTree)
    assert numba_tree.data.shape == X.shape
    assert len(numba_tree.idx_array) == X.shape[0]
    assert numba_tree.idx_start.dtype == np.intp
    assert numba_tree.idx_end.dtype == np.intp
    assert numba_tree.radius.dtype == np.float32
    assert numba_tree.is_leaf.dtype == np.bool_


def test_kdtree_to_numba_small():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    sklearn_tree = KDTree(X)
    numba_tree = kdtree_to_numba(sklearn_tree)
    assert numba_tree.data.shape == (4, 2)
    assert np.all(numba_tree.idx_start >= 0)
    assert np.all(numba_tree.idx_end >= numba_tree.idx_start)


def test_kdtree_to_numba_attribute_style():
    """Test fallback when node_data has attribute-style access (namedtuple-like)."""
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    sklearn_tree = KDTree(X)
    data, idx_array, node_data, node_bounds = sklearn_tree.get_arrays()

    class AttrNodeData:
        def __init__(self, nd):
            self.idx_start = nd["idx_start"]
            self.idx_end = nd["idx_end"]
            self.is_leaf = nd["is_leaf"]
            self.radius = nd["radius"]
            self.dtype = type("dtype", (), {"names": None})()

    attr_node_data = AttrNodeData(node_data)

    class FakeTree:
        def get_arrays(self):
            return data, idx_array, attr_node_data, node_bounds

    numba_tree = kdtree_to_numba(FakeTree())
    assert isinstance(numba_tree, NumbaKDTree)
    assert numba_tree.data.shape == (4, 2)
