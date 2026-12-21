"""Interactions between weighted clustering and restored training rows."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from fast_hdbscan import HDBSCAN, PLSCAN


@pytest.mark.parametrize("measure", ["size", "weighted"])
def test_heavy_layer_memberships_with_excluded_rows(measure):
    x = np.array([[np.nan], [0.0], [1.0], [np.inf], [4.0], [5.5]])
    rows = np.array([1, 2, 4, 5])
    weights = np.array([50, 10, 10, 50, 10, 10], dtype=np.float32)
    weights.flags.writeable = False
    params = dict(min_samples=3, base_min_cluster_size=5, persistence_measure=measure)
    model = PLSCAN(**params).fit(x, sample_weight=weights)
    expanded = PLSCAN(**params).fit(np.repeat(x[rows], 10, axis=0))
    assert len(model.cluster_layers_) == len(expanded.cluster_layers_)
    assert len(np.unique(model.cluster_layers_[0][rows])) == 4
    assert model.best_layer_index_ == expanded.best_layer_index_
    np.testing.assert_allclose(model.min_cluster_sizes_, expanded.min_cluster_sizes_)
    np.testing.assert_allclose(model.total_persistence_, expanded.total_persistence_)
    for i, layer in enumerate(model.cluster_layers_):
        strength = model.membership_strength_layers_[i]
        np.testing.assert_array_equal(layer[[0, 3]], -1)
        np.testing.assert_array_equal(strength[[0, 3]], 0)
        assert (
            adjusted_rand_score(np.repeat(layer[rows], 10), expanded.cluster_layers_[i])
            == 1
        )
        np.testing.assert_allclose(
            np.repeat(strength[rows], 10), expanded.membership_strength_layers_[i]
        )


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_constrained_weighted_core_retries_with_gaps(estimator):
    x = np.arange(160, dtype=np.float32)[:, None]
    x[1] = np.nan
    x[110] = -np.inf
    rows = np.flatnonzero(np.isfinite(x[:, 0]))
    weights = np.full(len(x), 0.0625, dtype=np.float32)
    weights[-1] = 1000
    weights.flags.writeable = False
    groups = np.full(len(x), -1)
    groups[[1, 55, 120]] = 4
    params = dict(algorithm="kruskal", knn_k=3, min_samples=5)
    model = estimator(cannot_link_groups=groups, **params).fit(x, sample_weight=weights)
    clean = estimator(cannot_link_groups=groups[rows], **params).fit(
        x[rows], sample_weight=weights[rows]
    )
    np.testing.assert_array_equal(model.labels_[rows], clean.labels_)
    np.testing.assert_array_equal(model.labels_[[1, 110]], -1)
    for layer in getattr(model, "cluster_layers_", [model.labels_]):
        assert layer[55] < 0 or layer[55] != layer[120]
    if estimator is HDBSCAN:
        assert model._core_distances[0] == 96
        assert model._neighbors.shape == (len(rows), 3)
