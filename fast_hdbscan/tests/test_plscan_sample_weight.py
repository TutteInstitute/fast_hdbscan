"""Sample mass in PLSCAN layers and persistence intervals."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from fast_hdbscan import PLSCAN
from fast_hdbscan.cluster_trees import CondensedTree
from fast_hdbscan.layer_clusters import (
    _mass_search_bounds,
    _normalize_edge_distances,
    binary_search_for_n_clusters,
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
    assert (
        model.layer_persistence_scores_[model.best_layer_index_]
        == model.total_persistence_.max()
    )
    labels = np.arange(20) // (5 if measure == "weighted" else 10)
    assert adjusted_rand_score(model.labels_, labels) == 1


@pytest.mark.parametrize("target", [None, 4])
@pytest.mark.parametrize("measure", ["size", "weighted"])
def test_integer_weights_match_repeated_rows(target, measure):
    data = four_groups()
    opts = dict(
        min_samples=1,
        base_min_cluster_size=6,
        base_n_clusters=target,
        persistence_measure=measure,
    )
    model = PLSCAN(**opts).fit(data, sample_weight=2)
    repeated = PLSCAN(**opts).fit(np.repeat(data, 2, axis=0))
    np.testing.assert_array_equal(model.min_cluster_sizes_, repeated.min_cluster_sizes_)
    np.testing.assert_allclose(model.total_persistence_, repeated.total_persistence_)
    np.testing.assert_allclose(
        model.layer_persistence_scores_, repeated.layer_persistence_scores_
    )
    assert model.best_layer_index_ == repeated.best_layer_index_
    assert len(model.cluster_layers_) == len(repeated.cluster_layers_)
    for labels, other in zip(model.cluster_layers_, repeated.cluster_layers_):
        assert adjusted_rand_score(np.repeat(labels, 2), other) == 1
    for scores, other in zip(
        model.membership_strength_layers_, repeated.membership_strength_layers_
    ):
        np.testing.assert_allclose(np.repeat(scores, 2), other)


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


@pytest.mark.parametrize("target", [3, 7, 1000])
def test_target_search_keeps_the_same_fractional_cut(target):
    data, _ = make_blobs(121, centers=5, n_features=3, random_state=0)
    weights = np.random.default_rng(0).uniform(0.1, 1.75, len(data))
    model = PLSCAN(min_samples=2, base_n_clusters=target).fit(
        data, sample_weight=weights
    )
    if target < len(data):
        assert model.cluster_layers_[0].max() + 1 == target
    assert model.min_cluster_sizes_[0] % 1 != 0
    assert (
        model.layer_persistence_scores_[model.best_layer_index_]
        == model.total_persistence_.max()
    )


@pytest.mark.parametrize("min_samples", [1, 2])
def test_unequal_masses_rescale_distances_like_repeated_rows(min_samples):
    data = four_groups()
    weights = np.tile([2, 1, 2, 2, 3], 4)
    opts = dict(
        min_samples=min_samples, base_min_cluster_size=6, persistence_measure="weighted"
    )
    model = PLSCAN(**opts).fit(data, sample_weight=weights)
    other = PLSCAN(**opts).fit(np.repeat(data, weights, axis=0))
    np.testing.assert_array_equal(model.min_cluster_sizes_, other.min_cluster_sizes_)
    np.testing.assert_allclose(
        model.total_persistence_, other.total_persistence_, rtol=1e-5
    )
    assert adjusted_rand_score(np.repeat(model.labels_, weights), other.labels_) == 1


def test_zero_mass_rows_do_not_set_the_distance_scale():
    edges = np.array([[0, 1, 1.0], [1, 2, 3.0], [2, 3, 5.0]])
    core = np.array([1.0, 1.0, 3.0, 5.0])
    _normalize_edge_distances(edges, core, np.array([0, 0, 3, 1]), 2)
    np.testing.assert_array_equal(edges[:, 2], [0, 0, 4])


def test_target_search_has_no_upper_bound_in_rows_or_mass_histogram():
    # No allocation proportional to the magnitude of the weights.
    mass = np.float32(1e10)
    weights = np.full(4, mass, dtype=np.float32)
    linkage = np.array([[1, 0, 1, 2 * mass], [3, 2, 1, 2 * mass], [5, 4, 2, 4 * mass]])
    assert _mass_search_bounds(linkage, weights, 3) == (mass, 2 * mass, 4, 2)


def test_direct_cluster_search_respects_sample_weights():
    data = four_groups()
    weights = np.full(len(data), 1.5, dtype=np.float32)
    labels, strengths = binary_search_for_n_clusters(
        data, 4, 1, min_samples=1, sample_weights=weights
    )
    assert adjusted_rand_score(labels, np.arange(len(data)) // 5) == 1
    np.testing.assert_array_equal(strengths, np.ones(len(data)))


@pytest.mark.parametrize("target", [None, 3])
def test_unit_mass_keeps_ordinary_thresholds(target):
    data = four_groups()
    options = dict(min_samples=1, base_min_cluster_size=3, base_n_clusters=target)
    weighted = PLSCAN(**options).fit(data, sample_weight=1)
    plain = PLSCAN(**options).fit(data)
    np.testing.assert_array_equal(weighted.min_cluster_sizes_, plain.min_cluster_sizes_)
    np.testing.assert_array_equal(weighted.total_persistence_, plain.total_persistence_)
    assert adjusted_rand_score(weighted.labels_, plain.labels_) == 1
