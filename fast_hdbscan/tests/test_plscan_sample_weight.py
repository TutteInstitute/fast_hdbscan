"""Sample mass in PLSCAN layers and persistence intervals."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from fast_hdbscan import PLSCAN
from fast_hdbscan.cluster_trees import CondensedTree
from fast_hdbscan.layer_clusters import (
    _normalize_edge_distances,
    min_cluster_size_barcode,
)


def four_groups():
    # Four runs of five unit-spaced points with gaps of two, three and two.
    i = np.arange(20)
    return (i + i // 5 + i // 10)[:, None]


@pytest.mark.parametrize("mass", [1.5, 2.0])
@pytest.mark.parametrize("measure", ["size", "weighted"])
def test_persistence_intervals_use_mass(mass, measure):
    data = four_groups()
    model = PLSCAN(
        min_samples=1, base_min_cluster_size=6, persistence_measure=measure
    ).fit(data, sample_weight=mass)
    # Each group has fewer than six rows but enough mass to survive.
    fine, coarse = 5 * mass, 10 * mass
    expected = np.array([4 * (fine - 6), 2 * (coarse - fine), 0])
    if measure == "weighted":
        expected *= [np.exp(-np.exp(2)), np.exp(-np.exp(3)), 0]
    np.testing.assert_array_equal(model.min_cluster_sizes_, [6, fine, coarse])
    np.testing.assert_allclose(model.total_persistence_, expected, rtol=2e-6)
    labels = np.arange(20) // (5 if measure == "weighted" else 10)
    assert adjusted_rand_score(model.labels_, labels) == 1


@pytest.mark.parametrize(
    "weights, min_samples", [([2] * 5, 1), ([2, 1, 2, 2, 3], 1), ([2, 1, 2, 2, 3], 2)]
)
@pytest.mark.parametrize("measure", ["size", "weighted"])
def test_integer_weights_match_repeated_rows(measure, weights, min_samples):
    data = four_groups()
    weights = np.tile(weights, 4)
    opts = dict(
        min_samples=min_samples,
        base_min_cluster_size=6,
        persistence_measure=measure,
    )
    model = PLSCAN(**opts).fit(data, sample_weight=weights)
    repeated = PLSCAN(**opts).fit(np.repeat(data, weights, axis=0))
    np.testing.assert_array_equal(model.min_cluster_sizes_, repeated.min_cluster_sizes_)
    np.testing.assert_allclose(model.total_persistence_, repeated.total_persistence_)
    np.testing.assert_allclose(
        model.layer_persistence_scores_, repeated.layer_persistence_scores_
    )
    assert model.best_layer_index_ == repeated.best_layer_index_
    assert len(model.cluster_layers_) == len(repeated.cluster_layers_)
    for labels, other in zip(model.cluster_layers_, repeated.cluster_layers_):
        assert adjusted_rand_score(np.repeat(labels, weights), other) == 1
    for scores, other in zip(
        model.membership_strength_layers_, repeated.membership_strength_layers_
    ):
        np.testing.assert_allclose(np.repeat(scores, weights), other)


def test_real_birth_equal_to_row_count_is_not_a_bridge():
    # The left component contains two groups each of mass 10. This split
    # happens to have the same mass as the number of original rows.
    tree = CondensedTree(
        np.array([10, 10, 11, 11]),
        np.array([11, 12, 13, 14]),
        np.array([0, 0, 0.5, 0.5], dtype=np.float32),
        np.array([20, 15, 10, 10], dtype=np.float32),
    )
    births, deaths, _, _ = min_cluster_size_barcode(
        tree, 10, 5, weighted=False, total_mass=35
    )
    np.testing.assert_array_equal(births, [35, 10, 5, 5, 5])
    np.testing.assert_array_equal(deaths, [35, 20, 15, 10, 10])


def test_zero_mass_rows_do_not_set_the_distance_scale():
    edges = np.array([[0, 1, 1.0], [1, 2, 3.0], [2, 3, 5.0]])
    core = np.array([1.0, 1.0, 3.0, 5.0])
    _normalize_edge_distances(edges, core, np.array([0, 0, 3, 1]), 2)
    np.testing.assert_array_equal(edges[:, 2], [0, 0, 4])


def test_unit_mass_keeps_ordinary_thresholds():
    data = four_groups()
    options = dict(min_samples=1, base_min_cluster_size=3)
    weighted = PLSCAN(**options).fit(data, sample_weight=1)
    plain = PLSCAN(**options).fit(data)
    np.testing.assert_array_equal(weighted.min_cluster_sizes_, plain.min_cluster_sizes_)
    np.testing.assert_array_equal(weighted.total_persistence_, plain.total_persistence_)
    assert adjusted_rand_score(weighted.labels_, plain.labels_) == 1
