import pytest
import numpy as np
from sklearn.exceptions import NotFittedError

from fast_hdbscan import HDBSCAN
from fast_hdbscan.branches import compute_centrality
from fast_hdbscan.core_graph import CoreGraph
from fast_hdbscan.sub_clusters import (
    SubClusterDetector,
    find_sub_clusters,
    propagate_labels_per_cluster,
)

from fast_hdbscan.plots import ApproximationGraph, CondensedTree, SingleLinkageTree


def make_branches(points_per_branch=30):
    # Control points for line segments that merge three clusters
    p0 = (0.13, -0.26)
    p1 = (0.24, -0.12)
    p2 = (0.32, 0.1)
    p3 = (0.13, 0.1)

    # Noisy points along lines between three clusters
    return np.concatenate(
        [
            np.column_stack(
                (
                    np.linspace(p_start[0], p_end[0], points_per_branch),
                    np.linspace(p_start[1], p_end[1], points_per_branch),
                )
            )
            + np.random.normal(size=(points_per_branch, 2), scale=0.01)
            for p_start, p_end in [(p0, p1), (p1, p2), (p1, p3)]
        ]
    )


np.random.seed(0)
X = np.concatenate(
    (
        make_branches(),
        make_branches()[:60] + np.array([0.3, 0]),
    )
)
centrality = compute_centrality(X, np.ones(X.shape[0]), np.arange(X.shape[0]))
c = HDBSCAN(min_samples=5, min_cluster_size=10).fit(X)


def check_detected_groups(c, n_clusters=3, n_subs=6, overridden=False):
    """Checks SubClusterDetector output for main invariants."""
    noise_mask = c.labels_ == -1
    assert np.all(np.unique(c.labels_[~noise_mask]) == np.arange(n_subs))
    assert np.all(np.unique(c.cluster_labels_[~noise_mask]) == np.arange(n_clusters))
    assert (c.sub_cluster_labels_[noise_mask] == 0).all()
    assert (c.sub_cluster_probabilities_[noise_mask] == 1.0).all()
    assert (c.probabilities_[noise_mask] == 0.0).all()
    assert (c.cluster_probabilities_[noise_mask] == 0.0).all()
    if not overridden:
        assert len(c.cluster_points_) == n_clusters
        for condensed_tree, linkage_tree in zip(c._condensed_trees, c._linkage_trees):
            assert linkage_tree is not None
            assert condensed_tree is not None


# --- Detecting SubClusters


def test_attributes():
    b = SubClusterDetector(lens_values=centrality).fit(c)
    check_detected_groups(b, n_clusters=2, n_subs=7)
    assert len(b.linkage_trees_) == 2
    assert len(b.condensed_trees_) == 2
    assert isinstance(b.condensed_trees_[0], CondensedTree)
    assert isinstance(b.linkage_trees_[0], SingleLinkageTree)
    assert isinstance(b.approximation_graph_, ApproximationGraph)


def test_selection_method():
    b = SubClusterDetector(lens_values=centrality, cluster_selection_method="eom").fit(
        c
    )
    check_detected_groups(b, n_clusters=2, n_subs=7)

    b = SubClusterDetector(lens_values=centrality, cluster_selection_method="leaf").fit(
        c
    )
    check_detected_groups(b, n_clusters=2, n_subs=7)


def test_label_propagation():
    b = SubClusterDetector(lens_values=centrality).fit(c)
    check_detected_groups(b, n_clusters=2, n_subs=7)
    prev_sub_labels = b.sub_cluster_labels_.copy()
    labels_, sub_cluster_labels_ = b.propagated_labels()
    assert np.all(b.sub_cluster_labels_ == prev_sub_labels)
    assert np.all(sub_cluster_labels_ >= 0)
    b.labels_ = labels_
    b.sub_cluster_labels_ = sub_cluster_labels_
    check_detected_groups(b, n_clusters=2, n_subs=5)

    b = SubClusterDetector(lens_values=centrality, propagate_labels=True).fit(c)
    assert np.all(b.sub_cluster_labels_ >= 0)
    check_detected_groups(b, n_clusters=2, n_subs=5)


@pytest.mark.parametrize("flat_label", [0, 1])
def test_label_propagation_without_sub_clusters(flat_label):
    # With a constant lens the smaller cluster is one block of sub-noise.
    lens_values = np.where(c.labels_ == 1, 1.0, centrality)
    cluster_labels = c.labels_ if flat_label == 1 else np.array([1, 0, -1])[c.labels_]
    b = SubClusterDetector(lens_values=lens_values).fit(c, labels=cluster_labels)
    flat_points = b.cluster_points_[flat_label]
    other_points = b.cluster_points_[1 - flat_label]
    assert (b.sub_cluster_labels_[flat_points] == -1).all()

    labels, sub_labels = b.propagated_labels()
    assert (sub_labels[flat_points] == -1).all()
    assert len(np.unique(labels[flat_points])) == 1
    assert labels[flat_points[0]] not in labels[other_points]
    clustered = labels[np.concatenate(b.cluster_points_)]
    np.testing.assert_array_equal(np.unique(clustered), np.arange(clustered.max() + 1))


def test_label_propagation_with_zero_lens_values():
    b = SubClusterDetector(lens_values=(X[:, 1] > 0).astype(np.float64)).fit(c)
    labels, _ = b.propagated_labels()
    assert (labels[c.labels_ >= 0] >= 0).all()


def test_label_propagation_counts_zero_weight_votes():
    # The last point has one zero-weight edge to sub-cluster 0, two to
    # sub-cluster 1, and an edge of weight one to sub-cluster 2.
    graph = CoreGraph(
        weights=np.array([0, 0, 0, 1], dtype=np.float32),
        distances=np.ones(4, dtype=np.float32),
        indices=np.array([0, 1, 2, 3], dtype=np.int32),
        indptr=np.array([0, 0, 0, 0, 0, 4], dtype=np.int32),
    )
    sub_labels = propagate_labels_per_cluster(graph, np.array([0, 1, 1, 2, -1]))
    np.testing.assert_array_equal(sub_labels, [0, 1, 1, 2, 1])


def test_sample_weight():
    np.random.seed(0)
    sample_weight = np.random.uniform(low=0, high=1, size=X.shape[0]).astype(np.float32)
    b = SubClusterDetector(lens_values=centrality).fit(c, sample_weight=sample_weight)
    check_detected_groups(b, n_clusters=2, n_subs=4)


def test_min_cluster_size():
    b = SubClusterDetector(lens_values=centrality, min_cluster_size=7).fit(c)
    labels, counts = np.unique(
        b.labels_[b.sub_cluster_labels_ >= 0], return_counts=True
    )
    assert (counts[labels >= 0] >= 7).all()
    check_detected_groups(b, n_clusters=2, n_subs=7)


def test_max_cluster_size():
    b = SubClusterDetector(lens_values=centrality, max_cluster_size=5).fit(c)
    check_detected_groups(b, n_clusters=2, n_subs=2)


def test_override_cluster_labels():
    X_missing = X.copy()
    X_missing[60:80] = np.nan
    c = HDBSCAN(min_cluster_size=5).fit(X_missing)
    split_y = c.labels_.copy()
    split_y[split_y == 1] = 0
    split_y[split_y == 2] = 1
    b = SubClusterDetector(lens_values=centrality).fit(c, split_y)
    check_detected_groups(b, n_clusters=2, n_subs=5, overridden=True)
    assert b._condensed_trees[0] is None
    assert b._linkage_trees[0] is None


def test_allow_single_cluster_with_filters():
    # Without persistence, find 6 branches
    b = SubClusterDetector(
        min_cluster_size=5,
        lens_values=centrality,
        cluster_selection_method="leaf",
    ).fit(c)
    unique_labels = np.unique(b.labels_)
    assert len(unique_labels) == 8

    # Adding persistence removes the branches
    b = SubClusterDetector(
        min_cluster_size=5,
        lens_values=centrality,
        cluster_selection_method="leaf",
        cluster_selection_persistence=0.15,
    ).fit(c)
    unique_labels = np.unique(b.labels_)
    assert len(unique_labels) == 2

    # Adding epsilon removes some branches
    b = SubClusterDetector(
        min_cluster_size=5,
        lens_values=centrality,
        cluster_selection_method="leaf",
        cluster_selection_epsilon=1 / 0.002,
        allow_single_cluster=True,
    ).fit(c)
    unique_labels = np.unique(b.labels_)
    assert len(unique_labels) == 2


def test_badargs():
    c_nofit = HDBSCAN(min_cluster_size=5)

    with pytest.raises((TypeError, ValueError)):
        find_sub_clusters("fail")
    with pytest.raises((TypeError, ValueError)):
        find_sub_clusters(None)
    with pytest.raises((NotFittedError, ValueError)):
        find_sub_clusters(c_nofit)
    with pytest.raises(ValueError):
        find_sub_clusters(c, min_cluster_size=-1)
    with pytest.raises(ValueError):
        find_sub_clusters(c, min_cluster_size=0)
    with pytest.raises(ValueError):
        find_sub_clusters(c, min_cluster_size=1)
    with pytest.raises(ValueError):
        find_sub_clusters(c, min_cluster_size=2.0)
    with pytest.raises(ValueError):
        find_sub_clusters(c, min_cluster_size="fail")
    with pytest.raises(ValueError):
        find_sub_clusters(c, cluster_selection_persistence=-0.1)
    with pytest.raises(ValueError):
        find_sub_clusters(c, cluster_selection_epsilon=-0.1)
    with pytest.raises(ValueError):
        find_sub_clusters(
            c,
            cluster_selection_method="something_else",
        )
    with pytest.raises(ValueError):
        find_sub_clusters(c, cluster_labels=np.full_like(c.labels_, -1))
