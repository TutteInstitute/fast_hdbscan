"""Compare each estimator with a fit on just the finite input rows."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.datasets import make_blobs

from fast_hdbscan import HDBSCAN, PLSCAN, approximate_predict_scores


@pytest.fixture(params=[HDBSCAN, PLSCAN])
def estimator(request):
    return request.param


@pytest.fixture
def data():
    x, y = make_blobs(240, centers=3, cluster_std=0.5, random_state=42)
    raw = np.insert(x, [0, 2, 120, 240], 0.0, axis=0)
    raw[[0, 3, 122, -1], 0] = [np.nan, np.inf, -np.inf, np.nan]
    return raw, np.flatnonzero(np.isfinite(raw).all(axis=1)), y


def assert_same_fit(full, clean, rows):
    def check(actual, expected, fill):
        restored = np.full(len(full._raw_data), fill, dtype=expected.dtype)
        restored[rows] = expected
        np.testing.assert_array_equal(actual, restored)

    check(full.labels_, clean.labels_, -1)
    if isinstance(full, HDBSCAN):
        check(full.probabilities_, clean.probabilities_, 0)
        np.testing.assert_array_equal(full._min_spanning_tree, clean._min_spanning_tree)
    else:
        check(full.membership_strengths_, clean.membership_strengths_, 0)
        assert full.best_layer_index_ == clean.best_layer_index_
        assert full.cluster_tree_ == clean.cluster_tree_
        np.testing.assert_array_equal(full.total_persistence_, clean.total_persistence_)
        for attr, fill in (("cluster_layers_", -1), ("membership_strength_layers_", 0)):
            layers, reference = getattr(full, attr), getattr(clean, attr)
            for layer, expected in zip(layers, reference, strict=True):
                check(layer, expected, fill)


@pytest.mark.parametrize(
    "algorithm", ["boruvka", "auto", "kruskal", "boruvka_sesqui", "wspd"]
)
def test_finite_subset(estimator, data, algorithm):
    x, rows, _ = data
    full = estimator(algorithm=algorithm).fit(x)
    if estimator is PLSCAN:
        assert len(full.cluster_layers_) > 1
    assert_same_fit(full, clone(full).fit(x[rows]), rows)


def test_weighted_rows(estimator, data):
    x, rows, _ = data
    w = np.resize([0.5, 1.0, 1.5], len(x))
    full = estimator().fit(x, sample_weight=w)
    assert_same_fit(full, clone(full).fit(x[rows], sample_weight=w[rows]), rows)
    w[rows] = 0
    with pytest.raises(ValueError, match="zero"):
        full.fit(x, sample_weight=w)


@pytest.mark.parametrize("missing", [-1, np.nan])
def test_supervised_rows(data, missing):
    x, rows, y = data
    labels = np.full(len(x), missing)
    labels[0] = 123
    labels[rows[::4]] = y[::4]
    labels.setflags(write=False)
    full = HDBSCAN(semi_supervised=True).fit(x, labels)
    clean = clone(full).fit(x[rows], np.nan_to_num(labels[rows], nan=-1).astype(int))
    assert_same_fit(full, clean, rows)
    with pytest.raises(ValueError, match="label"):
        full.fit(x, np.where(np.arange(len(x)) == 0, 123, -1))


def test_no_finite_rows(estimator):
    with pytest.raises(ValueError, match="finite row"):
        estimator().fit([[np.nan], [np.inf], [-np.inf]])


def test_one_finite_row():
    x = [[np.nan], [2.0], [np.inf]]
    h = HDBSCAN(prediction_data=True).fit(x)
    p = PLSCAN(base_n_clusters=2).fit(x)
    for labels in (h.labels_, p.labels_, *p.cluster_layers_):
        np.testing.assert_array_equal(labels, [-1, -1, -1])
    for strengths in (
        h.probabilities_,
        p.membership_strengths_,
        *p.membership_strength_layers_,
    ):
        np.testing.assert_array_equal(strengths, [0, 0, 0])
    np.testing.assert_array_equal(np.sort(h._condensed_tree["child"]), [0, 1, 2])
    assert h._single_linkage_tree[0, 1] == 1
    with pytest.warns(UserWarning, match="condensed tree"):
        np.testing.assert_array_equal(approximate_predict_scores(h, [[1.0]]), [1.0])


@pytest.mark.parametrize("rows", [[0, 1], [1, 3], [2, 4]])
def test_two_finite_rows_restore_linkage_root(rows):
    raw = np.full((5, 1), np.nan)
    raw[rows, 0] = [0.0, 10.0]
    linkage = HDBSCAN(min_samples=1).fit(raw).single_linkage_tree_.to_numpy()
    assert set(linkage[0, :2]) == set(rows)
    np.testing.assert_array_equal(linkage[1:, 1], [5, 6, 7])
    np.testing.assert_array_equal(linkage[:, 3], [2, 3, 4, 5])
    assert np.isposinf(linkage[1:, 2]).all()


@pytest.mark.parametrize("mode", ["groups", "pairwise", "trusted_csr"])
def test_constraints_use_original_rows_and_survive_refit(estimator, data, mode):
    x, rows, _ = data
    # Points 0 and 3 are normally co-clustered. Their raw ids straddle a gap.
    i, j = rows[[0, 3]]
    if mode == "groups":
        groups = np.full(len(x), -1)
        groups[[0, i, j]] = 9
        opts = dict(cannot_link_groups=groups.tolist())
        filtered = dict(cannot_link_groups=groups[rows])
    else:
        matrix = coo_matrix(([True, True], ([0, i], [i, j])), shape=(len(x), len(x)))
        if mode == "trusted_csr":
            matrix = (matrix + matrix.T).tocsr()
        opts = dict(cannot_link=matrix, validate_cannot_link=mode == "pairwise")
        filtered = dict(opts, cannot_link=matrix.tocsr()[rows][:, rows])
    unrestrained = estimator(algorithm="kruskal").fit_predict(x[rows])
    assert unrestrained[0] == unrestrained[3] >= 0
    model = estimator(algorithm="kruskal", **opts)
    full = clone(model).fit(x)
    clean = estimator(algorithm="kruskal", **filtered).fit(x[rows])
    assert_same_fit(full, clean, rows)
    for layer in getattr(full, "cluster_layers_", [full.labels_]):
        assert layer[i] < 0 or layer[i] != layer[j]
    repaired = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    np.testing.assert_array_equal(
        full.fit_predict(repaired), model.fit_predict(repaired)
    )
    assert full._finite_index is None


def test_validate_before_filtering(estimator):
    for opts, message in [
        (dict(cannot_link_groups=[0, 0]), "length"),
        (dict(cannot_link_groups=[0, -2, 0]), ">= -1"),
        (dict(cannot_link=csr_matrix((2, 2))), "shape"),
        (dict(cannot_link=csr_matrix((4, 4)), validate_cannot_link=False), "shape"),
        (dict(cannot_link=np.ones((3, 3))), "sparse"),
        (
            dict(cannot_link=csr_matrix((3, 3)), cannot_link_groups=[0] * 3),
            "mutually exclusive",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            estimator(algorithm="kruskal", **opts).fit([[0.0], [np.nan], [1.0]])
    with pytest.raises(ValueError, match="kruskal"):
        estimator(cannot_link_groups=[0, -1, 0]).fit([[0.0], [np.nan], [1.0]])
    with pytest.raises(ValueError, match="length"):
        estimator(algorithm="kruskal", cannot_link_groups=[0, 0]).fit([[0.0]])
    with pytest.raises(ValueError, match="shape"):
        estimator(
            algorithm="kruskal",
            cannot_link=csr_matrix((4, 4)),
            validate_cannot_link=False,
        ).fit([[0.0], [1.0]])


def test_precomputed_groups_match_pairwise(estimator, data):
    x, rows, _ = data
    graph = csr_matrix(cdist(x[rows], x[rows]))
    groups = np.full(len(rows), -1)
    groups[[0, 3]] = 2
    model = estimator(metric="precomputed", algorithm="kruskal")
    matrix = csr_matrix(([True], ([0], [3])), shape=graph.shape)
    expected = clone(model).set_params(cannot_link=matrix).fit_predict(graph)
    actual = model.set_params(cannot_link_groups=groups).fit_predict(graph)
    np.testing.assert_array_equal(actual, expected)
