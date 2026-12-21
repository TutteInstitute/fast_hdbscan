"""PLSCAN persistence traces and primary layer selection."""

import numpy as np
import pytest
from scipy.sparse import block_diag, csr_matrix
from sklearn.base import clone
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from fast_hdbscan import PLSCAN
from fast_hdbscan.cluster_trees import CondensedTree, condense_tree
from fast_hdbscan.layer_clusters import (
    _sum_persistence,
    compute_total_persistence,
    find_peaks,
    min_cluster_size_barcode,
    select_diverse_peaks,
)


def test_measure_validation_and_cloning():
    assert PLSCAN().persistence_measure == "size"
    model = clone(PLSCAN(persistence_measure="weighted"))
    assert model.get_params()["persistence_measure"] == "weighted"
    for value in ("density", None, 1):
        with pytest.raises(ValueError, match="persistence_measure"):
            PLSCAN(persistence_measure=value)
        with pytest.raises(ValueError, match="persistence_measure"):
            model.set_params(persistence_measure=value).fit([[1], [2]])


@pytest.mark.parametrize("weighted", [False, True])
def test_barcode_scores_each_active_interval_once(weighted):
    # Two siblings split at size 10. Their parent and its sibling die at 40.
    tree = CondensedTree(
        np.array([100, 100, 101, 101]),
        np.array([101, 102, 103, 104]),
        np.array([0.25, 0.25, 0.5, 0.5], dtype=np.float32),
        np.array([60, 40, 10, 50], dtype=np.float32),
    )
    births, deaths, _, weights = min_cluster_size_barcode(tree, 100, 5, weighted)
    np.testing.assert_array_equal(births, [40, 10, 5, 5, 5])
    np.testing.assert_array_equal(deaths, [100, 40, 40, 10, 10])
    sizes, scores = compute_total_persistence(births, deaths, weights)
    coarse, fine = (np.exp(-4), np.exp(-2)) if weighted else (1, 1)
    np.testing.assert_array_equal(sizes, [5, 10, 40])
    np.testing.assert_allclose(scores, [35 * coarse + 10 * fine, 65 * coarse, 0])


@pytest.mark.parametrize("weighted", [False, True])
def test_persistence_matches_direct_sum(weighted):
    rng = np.random.default_rng(37)
    for n in (1, 2, 15, 1000):
        births = rng.integers(0, 35, n).astype(np.float32) / 2
        deaths = rng.integers(0, 70, n).astype(np.float32) / 2
        weights = rng.random(n, dtype=np.float32) if weighted else None
        sizes, scores = compute_total_persistence(births, deaths, weights)
        np.testing.assert_array_equal(sizes, np.unique(np.r_[births[1:], deaths[1:]]))
        values = deaths.astype(float) - births
        if weighted:
            values *= weights
        expected = [
            sum(values[1:][(births[1:] <= size) & (size < deaths[1:])])
            for size in sizes
        ]
        np.testing.assert_allclose(scores, expected, atol=1e-10)


def test_weighted_persistence_keeps_small_scores_after_large_split():
    i = np.arange(40)
    data = (i + i // 10 + 2 * (i // 20))[:, None]
    model = PLSCAN(
        min_samples=1, base_min_cluster_size=6, persistence_measure="weighted"
    ).fit(data)
    np.testing.assert_allclose(
        model.total_persistence_,
        [16 * np.exp(-np.exp(2)), 20 * np.exp(-np.exp(4)), 0],
        rtol=5e-6,
    )


@pytest.mark.parametrize("weight", [1.0, 0.5])
def test_persistence_on_partial_cut_grid(weight):
    births = np.array([0, 1, 2])
    deaths = np.array([0, 2, 4])
    for cuts in (np.array([1, 2]), np.array([], dtype=int)):
        scores = _sum_persistence(births, deaths, np.full(3, weight), cuts)
        np.testing.assert_array_equal(scores, weight * cuts)


@pytest.mark.parametrize(
    "trace, expected",
    [
        ([], []),
        ([0, 0], []),
        ([2], [0]),
        ([5, 3, 4, 0], [0, 2]),
        ([0, 3, 2, 5], [3, 1]),
        ([0, 4, 4, 4, 0], [1]),
        ([0, 4, 2, 4, 0], [1, 3]),
        ([4, 4, 4], [0]),
    ],
)
def test_global_maximum_precedes_diversity_filter(trace, expected):
    scores = np.asarray(trace, dtype=float)
    sizes = np.arange(len(scores), dtype=np.float32)
    # Identical active sets at every cut. Allow or suppress secondary peaks.
    births = np.array([0, 0], dtype=float)
    deaths = np.array([10, 10], dtype=float)
    for limit, threshold in [(1, 1.0), (10, 0.0), (10, 1.0)]:
        actual = select_diverse_peaks(
            find_peaks(scores), scores, sizes, births, deaths, threshold, limit
        )
        np.testing.assert_array_equal(
            actual, expected[:1] if limit == 1 or threshold == 0 else expected
        )


@pytest.mark.parametrize("measure", ["size", "weighted"])
@pytest.mark.parametrize("target", [None, 3, 10])
def test_best_cut_is_independent_of_layer_budget(measure, target):
    data, _ = make_blobs(500, centers=3, random_state=6)
    kwargs = dict(persistence_measure=measure, base_n_clusters=target)
    single = PLSCAN(max_layers=1, **kwargs).fit(data)
    for limit in (1, 2, 7):
        model = PLSCAN(max_layers=limit, layer_similarity_threshold=0, **kwargs).fit(
            data
        )
        assert 1 <= len(model.cluster_layers_) <= limit
        idx = model.best_layer_index_
        expected = model.total_persistence_.max(initial=0)
        assert model.layer_persistence_scores_[idx] == expected
        assert max(model.layer_persistence_scores_) == expected
        np.testing.assert_array_equal(model.labels_, single.labels_)
        np.testing.assert_array_equal(
            model.membership_strengths_, single.membership_strengths_
        )
        np.testing.assert_array_equal(model.labels_, model.cluster_layers_[idx])
        np.testing.assert_array_equal(
            model.membership_strengths_, model.membership_strength_layers_[idx]
        )


def test_known_hierarchy_selects_different_cuts_for_each_measure():
    # Four runs of ten points with unit spacing, separated by gaps 2, 3, 2.
    # At size 10 each pair of runs merges, and both pairs die at size 20.
    i = np.arange(40)
    data = (i + i // 10 + i // 20)[:, None]
    options = dict(min_samples=1, base_min_cluster_size=6)
    size = PLSCAN(**options).fit(data)
    np.testing.assert_array_equal(size.min_cluster_sizes_, [6, 10, 20])
    np.testing.assert_array_equal(size.total_persistence_, [4 * 4, 2 * 10, 0])
    np.testing.assert_array_equal(size.layer_persistence_scores_, [16, 20])
    assert size.best_layer_index_ == 1
    assert adjusted_rand_score(i // 20, size.labels_) == 1

    weighted = PLSCAN(persistence_measure="weighted", **options).fit(data)
    np.testing.assert_allclose(
        weighted.total_persistence_,
        [16 * np.exp(-np.exp(2)), 20 * np.exp(-np.exp(3)), 0],
        rtol=2e-6,
    )
    assert len(weighted.cluster_layers_) == 1  # The winning cut is the base.
    assert adjusted_rand_score(i // 10, weighted.labels_) == 1


@pytest.mark.parametrize("measure", ["size", "weighted"])
@pytest.mark.parametrize("n,label,strength", [(1, -1, 0), (10, 0, 1)])
def test_no_splits_keeps_base(measure, n, label, strength):
    model = PLSCAN(persistence_measure=measure, base_min_cluster_size=12).fit(
        np.arange(n, dtype=float)[:, None]
    )
    assert model.best_layer_index_ == 0
    assert model.layer_persistence_scores_ == [0]
    assert model.total_persistence_.size == model.min_cluster_sizes_.size == 0
    # A singleton has no edges. For the line, the base root keeps all
    # ten points since they exit together at the same finite distance.
    np.testing.assert_array_equal(model.labels_, np.full(n, label))
    np.testing.assert_array_equal(model.membership_strengths_, np.full(n, strength))


@pytest.mark.parametrize("measure", ["size", "weighted"])
def test_infinite_bridges_cannot_merge_components(measure):
    sizes = [10, 15, 80]
    graph = block_diag(
        [csr_matrix(np.ones((n, n)) - np.eye(n)) for n in sizes], format="csr"
    )
    model = PLSCAN(
        metric="precomputed", min_samples=2, persistence_measure=measure
    ).fit(graph)
    np.testing.assert_array_equal(model.min_cluster_sizes_, [5, 10, 15, 80])
    expected = [90, 85, 75, 0] if measure == "size" else np.zeros(4)
    np.testing.assert_array_equal(model.total_persistence_, expected)
    for labels in model.cluster_layers_:
        assert adjusted_rand_score(np.repeat(np.arange(3), sizes), labels) == 1
        assert np.all(labels >= 0)


def test_finite_split_underflow_is_distinct_from_infinite_bridge():
    tree = np.array([[1, 0, 1, 2], [3, 2, 1, 2], [5, 4, 1e6, 4]], dtype=float)
    finite = condense_tree(tree, 2, lambda_method="plscan")
    assert np.all(finite.lambda_val[:2] > 0)
    tree[-1, 2] = np.inf
    disconnected = condense_tree(tree, 2, lambda_method="plscan")
    assert np.all(disconnected.lambda_val[:2] == 0)


@pytest.mark.parametrize("kind", ["separated", "varied", "moons"])
def test_size_persistence_recovers_separated_groups(kind):
    if kind == "moons":
        data, target = make_moons(5000, noise=0.07, random_state=42)
    else:
        data, target = make_blobs(
            [500, 1000, 2000, 3000] if kind == "varied" else 5000,
            centers=[(-5, -5), (5, 5), (-5, 5), (5, -5)],
            cluster_std=[0.2, 0.4, 0.8, 1.2] if kind == "varied" else 0.4,
            random_state=42,
        )
    model = PLSCAN().fit(data)
    assert adjusted_rand_score(target, model.labels_) > 0.98
    assert model.labels_.max() + 1 == len(np.unique(target))
    assert model.best_layer_index_ != 0
    best = PLSCAN(max_layers=1).fit(data)
    np.testing.assert_array_equal(best.labels_, model.labels_)
