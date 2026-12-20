"""Regression checks for the shared sorted-MST to clustering path."""
import numba
import numpy as np
import pytest

from fast_hdbscan.cluster_trees import (
    CondensedTree,
    cluster_tree_from_condensed_tree,
    condense_tree,
    extract_eom_clusters,
    extract_leaves,
    get_cluster_label_vector,
    get_point_membership_strength_vector,
    mst_to_linkage_tree,
    mst_to_linkage_tree_w_sample_weights,
)
from fast_hdbscan.layer_clusters import (
    _binary_search_for_n_clusters,
    _leaf_counts,
    build_layer_cluster_tree,
    estimate_cluster_similarity,
)


def small_mst():
    return np.array(
        [[0, 1, 1], [0, 2, 2], [3, 4, 3], [5, 6, 4], [3, 5, 5], [0, 3, 6]],
        dtype=np.float64,
    )


def test_linkage_representatives_and_weighted_sizes():
    edges = small_mst()
    linkage = mst_to_linkage_tree(edges)
    np.testing.assert_array_equal(
        linkage[:, :2], [[1, 0], [7, 2], [4, 3], [6, 5], [10, 9], [11, 8]]
    )
    np.testing.assert_array_equal(linkage[:, 3], [2, 3, 2, 2, 4, 7])
    weights = np.array([10, 1, 0, 0.5, 1, 3, 2], dtype=np.float32)
    weighted = mst_to_linkage_tree_w_sample_weights(edges, weights)
    np.testing.assert_array_equal(weighted[:, :3], linkage[:, :3])
    np.testing.assert_array_equal(weighted[:, 3], [11, 11, 1.5, 5, 6.5, 17.5])
    np.testing.assert_array_equal(weights, [10, 1, 0, 0.5, 1, 3, 2])


@pytest.mark.parametrize("edge", [[1, 1, 1], [0, 2, 1], [-1, 1, 1]])
def test_invalid_linkage_edge(edge):
    with pytest.raises(ValueError):
        mst_to_linkage_tree(np.array([edge], dtype=np.float64))


def test_eom_scores_cover_filtered_singleton_parents():
    edges = np.array([[2, 0, 1], [1, 0, 1]], dtype=np.float64)
    weights = np.ones(3, dtype=np.float32)
    linkage = mst_to_linkage_tree_w_sample_weights(edges, weights)
    tree = condense_tree(linkage, 1, sample_weights=weights)
    clusters = cluster_tree_from_condensed_tree(tree)
    assert tree.parent.max() > clusters.child.max()
    np.testing.assert_array_equal(extract_eom_clusters(tree, clusters), [4])


def test_pruned_branches_preserve_breadth_first_point_order():
    linkage = mst_to_linkage_tree(small_mst())
    tree = condense_tree(linkage, 3)
    np.testing.assert_array_equal(tree.parent, [7, 7, 8, 8, 8, 8, 9, 9, 9])
    np.testing.assert_array_equal(tree.child, [8, 9, 6, 5, 4, 3, 1, 0, 2])
    np.testing.assert_array_equal(tree.child_size, [4, 3, 1, 1, 1, 1, 1, 1, 1])
    tree = condense_tree(linkage, 8)
    np.testing.assert_array_equal(tree.child, [6, 5, 4, 3, 2, 1, 0])


def test_labels_follow_selected_ancestors_and_skip_zero_lambda_points():
    tree = CondensedTree(
        np.array([8, 8, 9, 9, 9, 9, 10, 10, 11, 11, 12, 12]),
        np.array([9, 10, 0, 1, 11, 12, 2, 3, 4, 5, 6, 7]),
        np.array([1, 1, 0, 2, 3, 3, 1, 4, 3, 4, 5, 6], dtype=np.float32),
        np.array([6, 2, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1], dtype=np.float32),
    )
    selected = np.array([10, 9])
    labels = get_cluster_label_vector(tree, selected, 0.0, 8)
    np.testing.assert_array_equal(labels, [-1, 0, 1, 1, 0, 0, 0, 0])
    strengths = get_point_membership_strength_vector(tree, selected, labels)
    # 9 lasts until it splits at 3, so point 1, out at 2, has strength 2 / 3
    np.testing.assert_array_equal(
        strengths, np.float32([0, 2 / 3, 0.25, 1, 1, 1, 1, 1])
    )


@pytest.mark.parametrize("n", [4, 11, 32, 73])
def test_leaf_count_histogram_matches_explicit_condensation(n):
    rng = np.random.default_rng(n)
    for _ in range(5):
        edges = np.column_stack(
            (np.arange(1, n), rng.integers(np.arange(1, n)), np.ones(n - 1))
        )
        rng.shuffle(edges)
        linkage = mst_to_linkage_tree(edges)
        counts = _leaf_counts(linkage)
        for size in range(2, n // 2 + 1):
            assert counts[size] == len(extract_leaves(condense_tree(linkage, size)))


def test_target_search_reuses_default_condensation_signature():
    linkage = mst_to_linkage_tree(small_mst())
    default = condense_tree(linkage, 3, lambda_method="plscan")
    signatures = list(getattr(condense_tree, "signatures", ()))
    leaves, labels, strengths = _binary_search_for_n_clusters(linkage, 2, 7)
    np.testing.assert_array_equal(leaves, extract_leaves(default))
    np.testing.assert_array_equal(labels, [1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(strengths, np.ones(7))
    assert list(getattr(condense_tree, "signatures", ())) == signatures


def test_layer_tree_skips_an_all_noise_layer():
    layers = [
        np.array([0, 0, 1, 1, 2]),
        np.full(5, -1),
        np.array([1, -1, -1, 0, -1]),
    ]
    assert build_layer_cluster_tree(layers) == {
        (2, 0): [(0, 1)],
        (2, 1): [(0, 0)],
        (3, 0): [(2, 0), (2, 1), (0, 2)],
    }


def test_layer_tree_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        build_layer_cluster_tree(
            [np.zeros(3, dtype=np.intp), np.zeros(4, dtype=np.intp)]
        )


def test_similarity_counts_birth_but_excludes_death():
    births = np.array([1, 2, 3, 4])
    deaths = np.array([3, 5, 5, 6])
    assert estimate_cluster_similarity(births, deaths, 2, 3) == pytest.approx(1 / 3)
    assert estimate_cluster_similarity(births, deaths, 6, 7) == 0.0


def test_layer_tree_skips_noise_and_preserves_order_across_thread_counts():
    # Some children skip a layer or attach only at the root. Exercise both
    # repeated parent labels and layers without noise.
    rng = np.random.default_rng(131)
    layers = [rng.integers(-1, k, size=50000) for k in (90, 70, 40, 20, 10, 5)]
    layers[2][layers[2] == -1] = 0
    layers[1][layers[0] == 3] = -1
    original = np.stack(layers)
    old_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        serial = build_layer_cluster_tree(layers)
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        parallel = build_layer_cluster_tree(layers)
    finally:
        numba.set_num_threads(old_threads)
    np.testing.assert_array_equal(np.stack(layers), original)
    assert list(serial.items()) == list(parallel.items())
    assert all(parent >= 0 for _, parent in serial)
    children = [pair for group in serial.values() for pair in group]
    assert len(children) == len(set(children)) == sum(row.max() + 1 for row in layers)
    assert any((0, 3) in group for (layer, _), group in serial.items() if layer == 2)
