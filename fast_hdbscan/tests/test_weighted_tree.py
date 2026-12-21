"""Weighted point rows must stay distinct from cluster edges."""

from contextlib import nullcontext

import numba
import numpy as np
import pytest
from sklearn.datasets import make_blobs

from fast_hdbscan import HDBSCAN
from fast_hdbscan.cluster_trees import (
    CondensedTree,
    cluster_tree_from_condensed_tree,
    cluster_tree_from_condensed_tree_bcubed,
)
from fast_hdbscan.hdbscan import to_numpy_rec_array
from fast_hdbscan.plots import CondensedTree as PlotTree, _get_leaves


@pytest.fixture(params=["unit", "double", "half", "mixed", "zeros", "heavy"])
def weighted_blobs(request):
    x, labels = make_blobs(50, centers=3, random_state=42)
    labels[5:] = -1
    weights = np.ones(len(x), dtype=np.float32)
    if request.param == "double":
        weights[:] = 2
    elif request.param == "half":
        weights[:] = 0.5
    elif request.param == "mixed":
        weights[:] = np.resize([0.25, 0.5, 2, 1], len(x))
    elif request.param == "zeros":
        weights[:] = np.resize([0, 0.5, 1, 2], len(x))
    elif request.param == "heavy":
        weights[0] = 20
    return x, labels, weights


@pytest.mark.parametrize("algorithm", ["bc", "bc_simple"])
def test_semi_supervised_point_weights(weighted_blobs, algorithm):
    x, labels, weights = weighted_blobs
    model = HDBSCAN(semi_supervised=True, ss_algorithm=algorithm).fit(
        x, labels, sample_weight=weights
    )
    tree = model.condensed_tree_.to_numpy()
    points = tree[tree["child"] < len(x)]
    np.testing.assert_array_equal(np.sort(points["child"]), np.arange(len(x)))
    np.testing.assert_array_equal(points["child_size"], weights[points["child"]])
    assert len(model._selected_clusters) > 0
    assert set(model._selected_clusters) <= set(tree["parent"])
    if np.all(weights == 1):
        unweighted = HDBSCAN(semi_supervised=True, ss_algorithm=algorithm).fit(
            x, labels
        )
        np.testing.assert_array_equal(model.labels_, unweighted.labels_)


@pytest.mark.parametrize("algorithm", ["bc", "bc_simple"])
def test_unit_mass_cluster_can_parent_a_point(algorithm):
    x, labels = make_blobs(50, centers=3, random_state=42)
    labels[5:] = -1
    model = HDBSCAN(
        semi_supervised=True, ss_algorithm=algorithm, min_cluster_size=1, min_samples=5
    ).fit(x, labels, sample_weight=np.ones(len(x)))
    tree = model.condensed_tree_.to_numpy()
    singletons = tree["child"][(tree["child"] >= len(x)) & (tree["child_size"] == 1)]
    assert len(singletons) > 0
    assert set(singletons) <= set(tree["parent"])
    assert set(singletons).isdisjoint(model._selected_clusters)


def test_highlight_selected_cluster_with_only_cluster_children():
    x, labels = make_blobs(120, centers=4, cluster_std=0.65, random_state=0)
    labels[16:] = -1
    model = HDBSCAN(semi_supervised=True).fit(x, labels, sample_weight=2.0)
    raw = model._condensed_tree
    # No point row names this selected cluster as its immediate parent.
    point_parents = raw["parent"][raw["child"] < len(x)]
    assert set(model._selected_clusters) - set(point_parents)
    assert model.condensed_tree_._select_clusters() == sorted(model._selected_clusters)


@pytest.fixture
def weighted_tree():
    # Points 0-3 fall out before the root splits. Cluster 9 consists of
    # just one heavy point. Cluster 10 has a zero-weight point at its tip.
    return CondensedTree(
        np.array([8, 8, 8, 8, 8, 8, 9, 10, 10, 10], dtype=np.int64),
        np.array([0, 1, 2, 3, 9, 10, 4, 5, 6, 7], dtype=np.int64),
        np.array([1, 2, 2, 3, 4, 4, 6, 5, 6, 7], dtype=np.float32),
        np.array([3, 0.5, 0, 2, 5, 3, 5, 2.5, 0.5, 0], dtype=np.float32),
    )


def test_only_labeled_points_above_leaves_are_virtual(weighted_tree):
    labels = numba.typed.Dict.empty(numba.types.int64, numba.types.int64)
    for point in (1, 2, 3, 4, 5):
        labels[point] = point % 2
    clusters = cluster_tree_from_condensed_tree(weighted_tree)
    augmented = cluster_tree_from_condensed_tree_bcubed(weighted_tree, clusters, labels)
    np.testing.assert_array_equal(augmented.child, [1, 2, 3, 9, 10])
    np.testing.assert_array_equal(augmented.child_size, [0.5, 0, 2, 5, 3])


@pytest.mark.parametrize("singleton_weight", [1.0, 5.0])
def test_weighted_plot_geometry(weighted_tree, singleton_weight):
    # Cluster 9 and its only point 4 have the same mass, even when it is one.
    weighted_tree.child_size[[4, 6]] = singleton_weight
    total = 8.5 + singleton_weight
    raw = to_numpy_rec_array(weighted_tree)
    tree = PlotTree(raw, np.array([-1, -1, -1, -1, 0, 1, 1, 1]))
    assert _get_leaves(raw) == [9, 10]
    assert tree._select_clusters() == [9, 10]
    data = tree.get_plot_data()
    assert len(data["line_xs"]) == 2
    for cluster, mass in [(8, total), (9, singleton_weight), (10, 3)]:
        left, right, *_ = data["cluster_bounds"][cluster]
        assert right - left == pytest.approx(mass)
    assert max(data["bar_widths"]) == pytest.approx(total)
    with np.errstate(divide="raise", invalid="raise"):
        logged = tree.get_plot_data(log_size=True)
    assert np.all(np.isfinite(logged["bar_widths"]))
    assert np.all(np.asarray(logged["bar_widths"]) >= 0)
    assert max(logged["bar_widths"]) == pytest.approx(np.log1p(total))
    assert np.any(np.isclose(logged["bar_widths"], np.log1p(0.5)))
    np.testing.assert_array_equal(tree.to_numpy(), to_numpy_rec_array(weighted_tree))


def test_selected_root_with_only_noise_is_not_highlighted(weighted_tree):
    raw = to_numpy_rec_array(weighted_tree)
    tree = PlotTree(raw, np.full(8, -1), selected_clusters=[8])
    assert tree._select_clusters() == []


@pytest.mark.parametrize("log_size", [False, True])
def test_weighted_cluster_highlighting(weighted_blobs, log_size, plt):
    x, _, weights = weighted_blobs
    model = HDBSCAN().fit(x, sample_weight=weights)
    tree = model.condensed_tree_
    before = tree.to_numpy()
    assert tree._select_clusters() == sorted(model._selected_clusters)
    data = tree.get_plot_data(log_size=log_size)
    assert len(data["line_xs"]) == np.count_nonzero(before["child"] >= len(x))
    if np.all(weights == 1):
        width = np.log(weights.sum()) if log_size else weights.sum()
        label = "log(Number of points)" if log_size else "Number of points"
    else:
        width = np.log1p(weights.sum()) if log_size else weights.sum()
        label = "log(1 + total weight)" if log_size else "Total weight"
    assert max(data["bar_widths"]) == pytest.approx(width)
    fig, axis = plt.subplots()
    # A heavy point can form its own cluster and leave it at infinite lambda.
    expected = (
        pytest.warns(UserWarning, match="Infinite lambda")
        if np.isinf(before["lambda_val"]).any()
        else nullcontext()
    )
    with expected:
        tree.plot(
            axis=axis, select_clusters=True, label_clusters=True, log_size=log_size
        )
        fig.canvas.draw()
    assert fig.axes[-1].get_ylabel() == label
    for path in axis.collections[0].get_paths():
        assert np.isfinite(path.vertices).all()
    if np.isinf(before["lambda_val"]).any():
        assert np.isinf(data["bar_tops"]).any()
        finite = before["lambda_val"][np.isfinite(before["lambda_val"])]
        assert axis.dataLim.ymax > finite.max()
    assert len(axis.patches) == len(model._selected_clusters)
    assert len(axis.texts) == len(model._selected_clusters)
    np.testing.assert_array_equal(tree.to_numpy(), before)
