"""Tests for the plotting classes ported from hdbscan.plots."""

import ast
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

import fast_hdbscan.branches
import fast_hdbscan.hdbscan
import fast_hdbscan.plots
import fast_hdbscan.sub_clusters
from fast_hdbscan import HDBSCAN
from fast_hdbscan.plots import (
    CondensedTree,
    MinimumSpanningTree,
    SingleLinkageTree,
    _get_leaves,
)

X, _ = make_blobs(n_samples=200, random_state=10)
X = StandardScaler().fit_transform(X)


@pytest.fixture(scope="module")
def model():
    return HDBSCAN(min_cluster_size=10).fit(X)


def test_tree_attributes_use_fast_hdbscan_classes(model):
    assert isinstance(model.condensed_tree_, CondensedTree)
    assert isinstance(model.single_linkage_tree_, SingleLinkageTree)
    assert isinstance(model.minimum_spanning_tree_, MinimumSpanningTree)


@pytest.mark.parametrize(
    "module",
    [
        fast_hdbscan.plots,
        fast_hdbscan.hdbscan,
        fast_hdbscan.sub_clusters,
        fast_hdbscan.branches,
    ],
)
def test_module_does_not_import_hdbscan(module):
    tree = ast.parse(Path(module.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module)
    assert not any(name.split(".")[0] == "hdbscan" for name in imported)


def same_partition(a, b):
    label_pairs = set(zip(a.tolist(), b.tolist()))
    labels_match_one_to_one = (
        len(label_pairs) == len(set(a.tolist())) == len(set(b.tolist()))
    )
    noise_matches = all((x == -1) == (y == -1) for x, y in label_pairs)
    return labels_match_one_to_one and noise_matches


@pytest.mark.parametrize("cut", [0.2, 0.5, 1.0])
@pytest.mark.parametrize("min_cluster_size", [2, 5, 20])
def test_get_clusters_matches_scipy_components(model, cut, min_cluster_size):
    from scipy.cluster.hierarchy import fcluster

    linkage = model._single_linkage_tree
    components = fcluster(linkage, t=cut, criterion="distance")
    sizes = np.bincount(components)
    expected = np.where(sizes[components] >= min_cluster_size, components, -1)

    labels = model.single_linkage_tree_.get_clusters(cut, min_cluster_size)
    assert np.issubdtype(labels.dtype, np.integer)
    assert same_partition(labels, expected)


def test_get_clusters_above_root_is_one_cluster(model):
    labels = model.single_linkage_tree_.get_clusters(np.inf, min_cluster_size=5)
    np.testing.assert_array_equal(labels, np.zeros(X.shape[0]))


def test_numpy_output_formats(model):
    assert model.condensed_tree_.to_numpy().shape[0] > 0
    assert model.single_linkage_tree_.to_numpy().shape == (X.shape[0] - 1, 4)
    assert model.minimum_spanning_tree_.to_numpy().shape == (X.shape[0] - 1, 3)


def test_pandas_output_formats(model):
    pytest.importorskip("pandas")
    assert len(model.condensed_tree_.to_pandas()) > 0
    assert len(model.single_linkage_tree_.to_pandas()) > 0
    assert len(model.minimum_spanning_tree_.to_pandas()) == X.shape[0] - 1


def test_networkx_output_formats(model):
    pytest.importorskip("networkx")
    assert model.condensed_tree_.to_networkx().number_of_nodes() > 0
    assert model.single_linkage_tree_.to_networkx().number_of_nodes() > 0
    assert model.minimum_spanning_tree_.to_networkx().number_of_nodes() == X.shape[0]


def test_mst_uses_original_row_ids(model):
    raw = np.insert(X, [0, 50], np.nan, axis=0)
    rows = np.flatnonzero(np.isfinite(raw[:, 0]))
    fit = HDBSCAN(min_cluster_size=10).fit(raw)
    expected = model.minimum_spanning_tree_.to_numpy()
    expected[:, :2] = rows[expected[:, :2].astype(int)]
    np.testing.assert_array_equal(fit.minimum_spanning_tree_.to_numpy(), expected)
    np.testing.assert_array_equal(fit._min_spanning_tree, model._min_spanning_tree)

    branches = fast_hdbscan.branches.BranchDetector().fit(fit)
    for points, tree in zip(branches.cluster_points_, branches.spanning_trees_):
        assert np.isin(tree.to_numpy()[:, :2], points).all()


def test_mst_export_formats():
    pytest.importorskip("pandas")
    pytest.importorskip("networkx")
    raw = np.insert(X, 5, np.inf, axis=0)
    tree = HDBSCAN().fit(raw).minimum_spanning_tree_
    np.testing.assert_array_equal(tree.to_pandas().to_numpy(), tree.to_numpy())
    graph = tree.to_networkx()
    assert set(graph) == set(range(len(raw))) - {5}
    for i in graph:
        np.testing.assert_array_equal(graph.nodes[i]["data"], raw[i])
    for left, right, distance in tree.to_numpy():
        assert graph[left][right]["weight"] == distance


def test_mst_plot_skips_missing_rows(plt):
    raw = np.insert(X, [0, 50], np.nan, axis=0)
    rows = np.flatnonzero(np.isfinite(raw[:, 0]))
    tree = HDBSCAN().fit(raw).minimum_spanning_tree_
    ids = np.arange(len(raw))
    axis = tree.plot(node_color=ids, node_size=ids + 1, colorbar=False)
    edges, points = axis.collections
    np.testing.assert_array_equal(points.get_array(), rows)
    np.testing.assert_array_equal(points.get_sizes(), rows + 1)
    endpoints = tree.to_numpy()[:, :2].astype(int)
    np.testing.assert_allclose(edges.get_segments(), raw[endpoints])


def test_condensed_tree_get_plot_data_selected_clusters(model):
    data = model.condensed_tree_.get_plot_data()
    assert set(data) == {
        "bar_centers",
        "bar_tops",
        "bar_bottoms",
        "bar_widths",
        "line_xs",
        "line_ys",
        "cluster_bounds",
    }
    selected = model.condensed_tree_._select_clusters()
    assert len(selected) == model.labels_.max() + 1


def test_condensed_tree_plot(model, plt):
    model.condensed_tree_.plot(
        select_clusters=True,
        label_clusters=True,
        selection_palette=("r", "g", "b"),
        cmap="Reds",
    )
    model.condensed_tree_.plot(log_size=True, colorbar=False, cmap="none")


def test_condensed_tree_plot_axis_fits_icicles(model, plt):
    data = model.condensed_tree_.get_plot_data()
    centers = np.asarray(data["bar_centers"])
    widths = np.asarray(data["bar_widths"])
    bottoms = np.asarray(data["bar_bottoms"])
    axis = model.condensed_tree_.plot(colorbar=False)

    (x_min, y_min), (x_max, y_max) = axis.dataLim.get_points()
    np.testing.assert_allclose(
        [x_min, x_max], [(centers - widths / 2).min(), (centers + widths / 2).max()]
    )
    np.testing.assert_allclose(
        [y_min, y_max], [bottoms.min(), (bottoms + data["bar_tops"]).max()]
    )
    assert axis.get_ylim()[1] == 0.0

    icicles = axis.collections[0]
    extents = np.array(
        [[*path.vertices.min(axis=0), *path.vertices.max(axis=0)] for path in icicles.get_paths()]
    )
    expected = np.column_stack(
        [centers - widths / 2, bottoms, centers + widths / 2, bottoms + data["bar_tops"]]
    )
    np.testing.assert_allclose(extents, expected)


def test_condensed_tree_plot_draws_sub_pixel_icicles(plt):
    many_clusters, _ = make_blobs(
        n_samples=300, centers=30, cluster_std=0.2, center_box=(-30, 30), random_state=0
    )
    tree = HDBSCAN(min_cluster_size=5).fit(many_clusters).condensed_tree_
    fig, axis = plt.subplots(figsize=(2, 2), dpi=50)
    tree.plot(axis=axis, colorbar=False, cmap="viridis")
    fig.canvas.draw()

    image = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(int)
    # icicles are coloured, split lines are black or antialiased gray
    coloured = (image.max(axis=2) - image.min(axis=2)) > 20
    bounds = tree.get_plot_data()["cluster_bounds"]
    visible = []
    for leaf in _get_leaves(tree._raw_tree):
        left, right, birth, death = bounds[leaf]
        (x_left, y_birth), (x_right, y_death) = axis.transData.transform(
            [(left, birth), (right, death)]
        )
        # rows strictly between birth and death belong to this leaf only
        rows = slice(image.shape[0] - int(y_birth) + 1, image.shape[0] - int(y_death) - 1)
        if rows.stop - rows.start < 2:
            continue
        columns = slice(int(x_left), int(x_right) + 1)
        visible.append(coloured[rows, columns].any())
    assert len(visible) > 5
    assert all(visible)


def test_single_linkage_tree_plot(model, plt):
    model.single_linkage_tree_.plot(cmap="Reds")
    model.single_linkage_tree_.plot(
        vary_line_width=False, truncate_mode="lastp", p=10, cmap="none", colorbar=False
    )


def one_point_per_merge_linkage(n_points):
    linkage = np.zeros((n_points - 1, 4))
    linkage[0] = (0, 1, 1.0, 2)
    for row in range(1, n_points - 1):
        linkage[row] = (n_points + row - 1, row + 1, row + 1.0, row + 2)
    return linkage


def test_single_linkage_tree_plot_truncated_deep_tree(plt):
    deeper_than_recursion_limit = sys.getrecursionlimit() + 1000
    SingleLinkageTree(one_point_per_merge_linkage(deeper_than_recursion_limit)).plot(
        truncate_mode="lastp", p=10
    )


def test_single_linkage_tree_plot_truncated_to_no_links(plt):
    SingleLinkageTree(one_point_per_merge_linkage(5)).plot(truncate_mode="lastp", p=1)


def test_single_linkage_tree_plot_truncated_line_widths(plt):
    n_points = 20
    axis = SingleLinkageTree(one_point_per_merge_linkage(n_points)).plot(
        truncate_mode="lastp", p=3, colorbar=False
    )
    root_left, root_right, _ = axis.lines[-3:]
    assert root_left.get_linewidth() == pytest.approx(np.log2(1 + n_points - 1))
    assert root_right.get_linewidth() == pytest.approx(np.log2(1 + 1))


def test_minimum_spanning_tree_plot(model, plt):
    model.minimum_spanning_tree_.plot(edge_cmap="Reds")


def test_minimum_spanning_tree_plot_projects_high_dimensional_data(plt):
    H, _ = make_blobs(n_samples=50, random_state=0, n_features=10)
    HDBSCAN(min_cluster_size=5).fit(H).minimum_spanning_tree_.plot(
        edge_cmap="Reds", vary_line_width=False, colorbar=False
    )


def test_project_to_2d_prefers_umap_when_installed(monkeypatch):
    class FakeUMAP:
        def fit_transform(self, data):
            return np.full((data.shape[0], 2), 7.0)

    fake_umap = type(sys)("umap")
    fake_umap.UMAP = FakeUMAP
    monkeypatch.setitem(sys.modules, "umap", fake_umap)

    projection = fast_hdbscan.plots._project_to_2d(np.zeros((5, 10)))
    assert np.all(projection == 7.0)


def test_project_to_2d_falls_back_to_tsne_without_umap(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)  # makes `import umap` raise ImportError
    H, _ = make_blobs(n_samples=50, random_state=0, n_features=40)
    assert fast_hdbscan.plots._project_to_2d(H).shape == (50, 2)


def recursive_leaves(cluster_tree, node):
    children = cluster_tree[cluster_tree["parent"] == node]["child"]
    if len(children) == 0:
        return [node]
    return [leaf for child in children for leaf in recursive_leaves(cluster_tree, child)]


def test_get_leaves_matches_recursive_order(model):
    dtype = model._condensed_tree.dtype
    #        10
    #      /    \
    #    11      12
    #   /  \    /  \
    #  13  14  15  16
    #     /  \
    #    17  18
    edges = [(10, 11), (10, 12), (11, 13), (11, 14), (12, 15), (12, 16), (14, 17), (14, 18)]
    tree = np.array([(p, c, 1.0, 5) for p, c in edges], dtype=dtype)
    assert _get_leaves(tree) == [13, 17, 18, 15, 16]

    cluster_tree = model._condensed_tree[model._condensed_tree["child_size"] > 1]
    root = cluster_tree["parent"].min()
    assert _get_leaves(model._condensed_tree) == recursive_leaves(cluster_tree, root)


# --- Parity with hdbscan on the same tree arrays (skipped without hdbscan)


def test_condensed_tree_plot_data_matches_hdbscan(model):
    hdbscan_plots = pytest.importorskip("hdbscan.plots")
    ours = model.condensed_tree_
    theirs = hdbscan_plots.CondensedTree(model._condensed_tree, model.labels_)

    ours_data = ours.get_plot_data()
    theirs_data = theirs.get_plot_data()
    for key in theirs_data:
        if key == "cluster_bounds":
            assert ours_data[key] == theirs_data[key]
        else:
            np.testing.assert_allclose(ours_data[key], theirs_data[key])
    assert ours._select_clusters() == theirs._select_clusters()


@pytest.mark.parametrize("cut", [0.2, 0.5, 1.0])
@pytest.mark.parametrize("min_cluster_size", [2, 5, 20])
def test_get_clusters_matches_hdbscan(model, cut, min_cluster_size):
    hdbscan_plots = pytest.importorskip("hdbscan.plots")
    theirs = hdbscan_plots.SingleLinkageTree(model._single_linkage_tree)
    np.testing.assert_array_equal(
        model.single_linkage_tree_.get_clusters(cut, min_cluster_size),
        theirs.get_clusters(cut, min_cluster_size),
    )
