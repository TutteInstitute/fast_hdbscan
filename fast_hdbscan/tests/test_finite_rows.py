"""Dense fits use compact point ids internally and original input ids in public results."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.datasets import make_blobs

from fast_hdbscan import (
    BranchDetector,
    HDBSCAN,
    PLSCAN,
    all_points_membership_vectors,
    approximate_predict,
    approximate_predict_scores,
)


def data_with_gaps(n=240, d=2):
    X, y = make_blobs(n, n_features=d, centers=3, cluster_std=0.5, random_state=42)
    raw = np.insert(X, [0, 2, n // 2, n], 0.0, axis=0)
    raw[0, 0] = np.nan
    raw[3, -1] = np.inf
    raw[n // 2 + 2, 0] = -np.inf
    raw[-1] = np.nan
    rows = np.flatnonzero(np.isfinite(raw).all(axis=1))
    return raw, rows, y


def assert_rows(full, clean, rows, noise):
    missing = np.ones(len(full), dtype=bool)
    missing[rows] = False
    np.testing.assert_array_equal(full[rows], clean)
    np.testing.assert_array_equal(full[missing], noise)


def assert_same_fit(full, clean, rows):
    assert len(full.labels_) == len(full._raw_data)
    assert_rows(full.labels_, clean.labels_, rows, -1)
    if isinstance(full, HDBSCAN):
        assert_rows(full.probabilities_, clean.probabilities_, rows, 0)
        np.testing.assert_array_equal(full._min_spanning_tree, clean._min_spanning_tree)
        expected = clean.minimum_spanning_tree_.to_numpy()
        expected[:, :2] = rows[expected[:, :2].astype(int)]
        np.testing.assert_array_equal(full.minimum_spanning_tree_.to_numpy(), expected)
        assert full.relative_validity_ == pytest.approx(
            clean.relative_validity_ * len(rows) / len(full.labels_)
        )
    else:
        assert_rows(full.membership_strengths_, clean.membership_strengths_, rows, 0)
        assert full.cluster_tree_ == clean.cluster_tree_
        for attr in (
            "layer_persistence_scores_",
            "min_cluster_sizes_",
            "total_persistence_",
        ):
            np.testing.assert_array_equal(getattr(full, attr), getattr(clean, attr))
        for attr, fill in (("cluster_layers_", -1), ("membership_strength_layers_", 0)):
            layers, expected = getattr(full, attr), getattr(clean, attr)
            assert len(layers) == len(expected)
            for layer, reference in zip(layers, expected):
                assert_rows(layer, reference, rows, fill)


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
@pytest.mark.parametrize(
    "algorithm", ["boruvka", "auto", "kruskal", "boruvka_sesqui", "wspd"]
)
def test_finite_subset_matches_explicit_fit(estimator, algorithm):
    raw, rows, _ = data_with_gaps(1000)
    full = estimator(algorithm=algorithm).fit(raw)
    clean = clone(full).fit(raw[rows])
    assert_same_fit(full, clean, rows)
    if estimator is PLSCAN:
        assert len(full.cluster_layers_) > 1


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_weighted_rows(estimator):
    raw, rows, _ = data_with_gaps()
    weights = np.resize([0.5, 1.0, 1.5], len(raw))
    full = estimator().fit(raw, sample_weight=weights)
    clean = clone(full).fit(raw[rows], sample_weight=weights[rows])
    assert_same_fit(full, clean, rows)
    weights[rows] = 0
    with pytest.raises(ValueError, match="zero"):
        full.fit(raw, sample_weight=weights)


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_non_euclidean_rows(estimator):
    pytest.importorskip("pynndescent")
    raw, rows, _ = data_with_gaps()
    full = estimator(metric="manhattan", reproducible=True).fit(raw)
    clean = clone(full).fit(raw[rows])
    assert_same_fit(full, clean, rows)


@pytest.mark.parametrize("missing_label", [-1, np.nan])
def test_semi_supervised_rows(missing_label):
    raw, rows, y = data_with_gaps()
    labels = np.full(len(raw), missing_label)
    labels[0] = 123
    labels[rows[::4]] = y[::4]
    labels.setflags(write=False)
    full = HDBSCAN(semi_supervised=True).fit(raw, labels)
    clean = clone(full).fit(raw[rows], np.nan_to_num(labels[rows], nan=-1).astype(int))
    assert_same_fit(full, clean, rows)
    missing_only = np.full(len(raw), -1)
    missing_only[0] = 1
    with pytest.raises(ValueError, match="label"):
        full.fit(raw, missing_only)


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
@pytest.mark.parametrize("mode", ["groups", "pairwise", "trusted_csr"])
def test_constraints_use_original_rows_and_survive_refit(estimator, mode):
    raw, rows, _ = data_with_gaps()
    # Points 0 and 3 in the clean input belong together without constraints.
    # Their raw ids straddle a gap. Row zero is excluded from the first fit.
    i, j = rows[[0, 3]]
    if mode == "groups":
        groups = np.full(len(raw), -1)
        groups[[0, i, j]] = 9
        opts = {"cannot_link_groups": groups.tolist()}
        filtered = {"cannot_link_groups": groups[rows]}
    else:
        matrix = coo_matrix(
            ([True, True], ([0, i], [i, j])), shape=(len(raw), len(raw))
        )
        validate = mode == "pairwise"
        if not validate:
            matrix = (matrix + matrix.T).tocsr()
        opts = {"cannot_link": matrix, "validate_cannot_link": validate}
        filtered = dict(opts, cannot_link=matrix.tocsr()[rows][:, rows])
    other = estimator(algorithm="kruskal").fit(raw[rows])
    assert other.labels_[0] == other.labels_[3] >= 0
    model = estimator(algorithm="kruskal", **opts)
    full = clone(model).fit(raw)
    clean = estimator(algorithm="kruskal", **filtered).fit(raw[rows])
    assert_same_fit(full, clean, rows)
    for layer in getattr(full, "cluster_layers_", [full.labels_]):
        assert layer[i] < 0 or layer[i] != layer[j]
    for key, value in opts.items():
        actual = full.get_params()[key]
        if key == "cannot_link":
            assert actual.shape == value.shape and (actual != value).nnz == 0
        else:
            assert actual == value

    # Reuse the same estimator with different gaps, and then with none.
    changed = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)
    for gaps in ([2, 13], []):
        x = changed.copy()
        x[gaps] = np.nan
        full.fit(x)
        expected = model.fit(x)
        np.testing.assert_array_equal(full.labels_, expected.labels_)
        if not gaps:
            assert full._finite_index is None


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_constraint_validation_precedes_filtering(estimator):
    x = [[0.0], [np.nan], [1.0]]
    for kw, match in [
        (dict(cannot_link_groups=[1, 1]), "length"),
        (dict(cannot_link_groups=[0, -2, 0]), ">= -1"),
        (dict(cannot_link=csr_matrix((2, 2))), "shape"),
        (dict(cannot_link=csr_matrix((4, 4)), validate_cannot_link=False), "shape"),
        (dict(cannot_link=np.ones((3, 3))), "sparse"),
        (
            dict(cannot_link=csr_matrix((3, 3)), cannot_link_groups=[0, 0, 0]),
            "mutually exclusive",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            estimator(algorithm="kruskal", **kw).fit(x)
    with pytest.raises(ValueError, match="kruskal"):
        estimator(cannot_link_groups=[0, -1, 0]).fit(x)
    with pytest.raises(ValueError, match="length"):
        estimator(algorithm="kruskal", cannot_link_groups=[0, 0]).fit([[0.0]])
    with pytest.raises(ValueError, match="shape"):
        estimator(
            algorithm="kruskal",
            cannot_link=csr_matrix((4, 4)),
            validate_cannot_link=False,
        ).fit([[0.0], [1.0]])


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_constraints_with_only_excluded_endpoints(estimator):
    raw, rows, _ = data_with_gaps()
    clean = estimator(algorithm="kruskal").fit(raw[rows])
    groups = np.full(len(raw), -1)
    groups[[0, 3]] = 7
    matrix = csr_matrix(([True], ([0], [3])), shape=(len(raw), len(raw)))
    for opts in (dict(cannot_link=matrix), dict(cannot_link_groups=groups)):
        full = estimator(algorithm="kruskal", **opts).fit(raw)
        assert_same_fit(full, clean, rows)


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_precomputed_constraints_and_validation(estimator):
    raw, rows, _ = data_with_gaps()
    graph = csr_matrix(cdist(raw[rows], raw[rows]))
    groups = np.full(len(rows), -1)
    groups[[0, 3]] = 2
    model = estimator(
        metric="precomputed", algorithm="kruskal", cannot_link_groups=groups
    )
    model.fit(graph)
    assert model._finite_index is None
    expected = (
        clone(model)
        .set_params(
            cannot_link_groups=None,
            cannot_link=csr_matrix(([True], ([0], [3])), shape=graph.shape),
        )
        .fit(graph)
    )
    np.testing.assert_array_equal(model.labels_, expected.labels_)
    assert model.labels_[0] < 0 or model.labels_[0] != model.labels_[3]
    for invalid in (np.nan, np.inf, -np.inf):
        graph.data[0] = invalid
        with pytest.raises(ValueError, match="finite"):
            model.fit(graph)


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_no_finite_features(estimator):
    with pytest.raises(ValueError, match="finite row"):
        estimator().fit([[np.nan], [np.inf], [-np.inf]])


@pytest.mark.parametrize(
    "raw", [[[2.0]], [[np.nan], [2.0], [np.inf]], [[2.0], [np.nan]]]
)
def test_singleton(raw):
    h = HDBSCAN(prediction_data=True).fit(raw)
    p = PLSCAN(base_n_clusters=2).fit(raw)
    for labels in [h.labels_, p.labels_, *p.cluster_layers_]:
        np.testing.assert_array_equal(labels, np.full(len(raw), -1))
    for strengths in [
        h.probabilities_,
        p.membership_strengths_,
        *p.membership_strength_layers_,
    ]:
        np.testing.assert_array_equal(strengths, np.zeros(len(raw)))
    assert p.layer_persistence_scores_ == [0.0]
    assert p.total_persistence_.size == p.min_cluster_sizes_.size == 0
    assert h.minimum_spanning_tree_.to_numpy().shape == (0, 3)
    assert h.single_linkage_tree_.to_numpy().shape == (len(raw) - 1, 4)
    if len(raw) > 1:
        np.testing.assert_array_equal(
            np.sort(h._condensed_tree["child"]), np.arange(len(raw))
        )
        np.testing.assert_array_equal(h._condensed_tree["lambda_val"], 0)
        assert h._single_linkage_tree[0, 1] == np.flatnonzero(np.isfinite(raw))[0]
    with pytest.warns(UserWarning, match="condensed tree"):
        np.testing.assert_array_equal(approximate_predict_scores(h, [[1.0]]), [1.0])


@pytest.mark.parametrize("rows", [[0, 1], [1, 3], [2, 4]])
def test_two_finite_rows_restore_linkage_root(rows):
    raw = np.full((5, 1), np.nan)
    raw[rows, 0] = [0.0, 10.0]
    model = HDBSCAN(min_samples=1).fit(raw)
    linkage = model.single_linkage_tree_.to_numpy()
    assert set(linkage[0, :2]) == set(rows)
    np.testing.assert_array_equal(linkage[1:, 1], [5, 6, 7])
    np.testing.assert_array_equal(linkage[:, 3], [2, 3, 4, 5])
    assert np.isposinf(linkage[1:, 2]).all()
    assert set(linkage[:, :2].ravel()) == set(range(8))
    assert_same_fit(PLSCAN().fit(raw), PLSCAN().fit(raw[rows]), rows)


def test_prediction_and_branches_keep_raw_ids():
    raw, rows, _ = data_with_gaps()
    full = HDBSCAN(prediction_data=True).fit(raw)
    clean = clone(full).fit(raw[rows])
    points = raw[rows[:20]]
    labels, strengths, nearest = approximate_predict(
        full, points, return_connecting_points=True
    )
    lab, prob, idx = approximate_predict(clean, points, return_connecting_points=True)
    np.testing.assert_array_equal(nearest, rows[idx])
    np.testing.assert_array_equal(labels, lab)
    np.testing.assert_allclose(strengths, prob)
    assert_rows(
        all_points_membership_vectors(full),
        all_points_membership_vectors(clean),
        rows,
        0,
    )
    b, reference = BranchDetector().fit(full), BranchDetector().fit(clean)
    assert_rows(b.labels_, reference.labels_, rows, -1)
    assert_rows(b.probabilities_, reference.probabilities_, rows, 0)
    for pts, old, tree in zip(
        b.cluster_points_, reference.cluster_points_, b.spanning_trees_
    ):
        np.testing.assert_array_equal(pts, rows[old])
        assert np.isin(tree.to_numpy()[:, :2], pts).all()


def test_constrained_branches_use_finite_rows():
    raw, rows, _ = data_with_gaps()
    groups = np.full(len(raw), -1)
    groups[rows[[0, 2]]] = 8
    full = HDBSCAN(algorithm="kruskal", cannot_link_groups=groups).fit(raw)
    clean = HDBSCAN(algorithm="kruskal", cannot_link_groups=groups[rows]).fit(raw[rows])
    # A zero-lambda split in the finite tree does not identify a missing row.
    assert (clean._condensed_tree["lambda_val"] == 0).any()
    b, reference = BranchDetector().fit(full), BranchDetector().fit(clean)
    assert_rows(b.labels_, reference.labels_, rows, -1)
    assert_rows(b.probabilities_, reference.probabilities_, rows, 0)


def test_mst_exports():
    pytest.importorskip("pandas")
    pytest.importorskip("networkx")
    raw, rows, _ = data_with_gaps()
    model = HDBSCAN().fit(raw)
    tree = model.minimum_spanning_tree_
    expected = tree.to_numpy()
    np.testing.assert_array_equal(tree.to_pandas().to_numpy(), expected)
    graph = tree.to_networkx()
    assert set(graph) == set(rows)
    for i in rows:
        np.testing.assert_array_equal(graph.nodes[i]["data"], raw[i])
    for start, end, dist in expected:
        assert graph[start][end]["weight"] == dist
    assert set(
        HDBSCAN().fit([[np.nan], [2.0]]).minimum_spanning_tree_.to_networkx()
    ) == {1}
    expected[:] = -1
    assert (tree.to_numpy()[:, :2] >= 0).all()


@pytest.mark.parametrize("n,d", [(1, 1), (12, 3), (50, 2), (50, 5)])
def test_mst_only_plots_finite_rows(monkeypatch, n, d):
    plt = pytest.importorskip("matplotlib.pyplot")
    raw = np.random.default_rng(42).normal(size=(n + 2, d))
    raw[[0, -1], 0] = np.nan
    rows = np.arange(1, n + 1)
    model = HDBSCAN().fit(raw)

    def project(data):
        np.testing.assert_array_equal(data, raw[rows])
        return data[:, :2]

    monkeypatch.setattr("fast_hdbscan.plots._project_to_2d", project)
    _, ax = plt.subplots()
    try:
        ids = np.arange(len(raw))
        model.minimum_spanning_tree_.plot(
            axis=ax, node_color=ids, node_size=ids + 1, colorbar=False
        )
        edges, points = ax.collections
        np.testing.assert_array_equal(points.get_array(), rows)
        np.testing.assert_array_equal(points.get_sizes(), rows + 1)
        if n > 30:
            endpoints = model.minimum_spanning_tree_.to_numpy()[:, :2].astype(int)
            np.testing.assert_allclose(edges.get_segments(), raw[endpoints, :2])
    finally:
        plt.close(ax.figure)
