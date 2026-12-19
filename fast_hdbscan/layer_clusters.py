import numpy as np
import numba

from .mst_sort import sort_mst_edges
from .cluster_trees import (
    cluster_deaths,
    condense_tree,
    extract_leaves,
    get_cluster_label_vector,
    mst_to_linkage_tree,
    get_point_membership_strength_vector,
    mask_condensed_tree,
)
from .numba_kdtree import build_kdtree
from .boruvka import parallel_boruvka

from typing import NewType, List, Tuple, Dict, Optional

from .variables import NUMBA_CACHE

ClusterTree = NewType("ClusterTree", Dict[Tuple[int, int], List[Tuple[int, int]]])


##############################################################
# Directly derived from scipy's find_peaks function:
# https://github.com/scipy/scipy/blob/bd66693b8aecc6f528ca9b1cfd6bb1f61477ca0f/scipy/signal/_peak_finding_utils.pyx#L20
##############################################################
@numba.njit(
    ["intp[:](float32[::1])", "intp[:](float64[::1])"],
    locals={
        "midpoints": numba.types.intp[::1],
        "m": numba.types.uint32,
        "i": numba.types.uint32,
    },
    nogil=True,
    parallel=False,
    fastmath=True,
    cache=NUMBA_CACHE,
)
def find_peaks(x):
    # Preallocate, there can't be more maxima than half the size of `x`
    midpoints = np.empty(x.shape[0] // 2, dtype=np.intp)
    m = 0  # Pointer to the end of valid area in allocated arrays

    i = 1  # Pointer to current sample, first one can't be maxima
    i_max = x.shape[0] - 1  # Last sample can't be maxima
    while i < i_max:
        # Test if previous sample is smaller
        if x[i - 1] < x[i]:
            i_ahead = i + 1  # Index to look ahead of current sample

            # Find next sample that is unequal to x[i]
            while i_ahead < i_max and x[i_ahead] == x[i]:
                i_ahead += 1

            # Maxima is found if next unequal sample is smaller than x[i]
            if x[i_ahead] < x[i]:
                midpoints[m] = (i + i_ahead - 1) // 2
                m += 1
                # Skip samples that can't be maximum
                i = i_ahead
        i += 1

    return midpoints[:m]


@numba.njit(cache=NUMBA_CACHE)
def _leaf_counts(linkage):
    """Leaf counts for unweighted condensation at sizes 2 through n // 2."""
    n = len(linkage) + 1
    upper = n // 2
    counts = np.zeros(upper + 1, dtype=np.intp)
    # The root contributes one leaf. Each split adds one more precisely
    # when both children survive. Such a split cannot be inside a pruned
    # branch, since every ancestor contains at least those two children.
    counts[upper] = 1
    for i in range(len(linkage)):
        left = int(linkage[i, 0])
        right = int(linkage[i, 1])
        if left >= n and right >= n:
            size = min(linkage[left - n, 3], linkage[right - n, 3])
            # Match the float32 size comparison in condense_tree.
            counts[min(int(np.float32(size)), upper)] += 1
    for size in range(upper - 1, 1, -1):
        counts[size] += counts[size + 1]
    return counts


@numba.njit(cache=NUMBA_CACHE)
def _binary_search_for_n_clusters(uncondensed_tree, approx_n_clusters, n_samples):
    lower = 2
    upper = n_samples // 2
    if upper < lower:
        # Size one has different singleton handling.
        lower_count = len(extract_leaves(condense_tree(uncondensed_tree, lower)))
        upper_count = len(extract_leaves(condense_tree(uncondensed_tree, upper)))
    else:
        counts = _leaf_counts(uncondensed_tree)
        while upper - lower > 1:
            mid = int(round((lower + upper) / 2.0))
            if counts[mid] < approx_n_clusters:
                upper = mid
            else:
                lower = mid
        lower_count = counts[lower]
        upper_count = counts[upper]

    # Keep the original tie break: more non-noise points wins, then the
    # larger size. Only the final one or two candidates need point labels.
    lower_error = abs(lower_count - approx_n_clusters)
    upper_error = abs(upper_count - approx_n_clusters)
    size = lower if lower_error < upper_error else upper
    tree = condense_tree(uncondensed_tree, size)
    leaves = extract_leaves(tree)
    labels = get_cluster_label_vector(tree, leaves, 0.0, n_samples)
    if lower_error == upper_error and lower != upper:
        other = condense_tree(uncondensed_tree, lower)
        other_leaves = extract_leaves(other)
        other_labels = get_cluster_label_vector(other, other_leaves, 0.0, n_samples)
        if np.sum(other_labels >= 0) > np.sum(labels >= 0):
            tree, leaves, labels = other, other_leaves, other_labels
    return leaves, labels, get_point_membership_strength_vector(tree, leaves, labels)


def binary_search_for_n_clusters(
    data,
    approx_n_clusters,
    n_threads,
    *,
    min_samples=5,
    sample_weights=None,
    reproducible=False,
):
    numba_tree = build_kdtree(data.astype(np.float32))
    edges, _, _ = parallel_boruvka(
        numba_tree,
        n_threads,
        min_samples=min_samples,
        sample_weights=(
            sample_weights
            if sample_weights is not None
            else np.zeros(1, dtype=np.float32)
        ),
        reproducible=reproducible,
    )
    sorted_mst = sort_mst_edges(edges)
    uncondensed_tree = mst_to_linkage_tree(sorted_mst)

    n_samples = data.shape[0]

    leaves, clusters, strengths = _binary_search_for_n_clusters(
        uncondensed_tree, approx_n_clusters, n_samples
    )
    return clusters, strengths


@numba.njit(cache=NUMBA_CACHE)
def min_cluster_size_barcode(cluster_tree, n_points, min_size):
    n_nodes = cluster_tree.child[-1] - n_points + 1
    parents = np.empty(n_nodes, dtype=np.int32)
    lambda_deaths = np.empty(n_nodes, dtype=np.float32)
    size_deaths = np.empty(n_nodes, dtype=np.float32)
    size_births = np.full(n_nodes, min_size, dtype=np.float32)
    lambda_deaths[0] = 0
    size_deaths[0] = n_points
    parents[0] = n_points

    # Iterate over row-pairs in reverse order
    n_rows = cluster_tree.child.shape[0]
    for idx in range(n_rows - 1, 0, -2):
        out_idx = cluster_tree.child[idx] - n_points
        parents[out_idx - 1 : out_idx + 1] = cluster_tree.parent[idx]
        lv = cluster_tree.lambda_val[idx]
        if lv > 0.0:
            lambda_deaths[out_idx - 1 : out_idx + 1] = np.exp(-1.0 / lv)
        else:
            # lambda_val == 0 means infinite distance (disconnected components);
            # treat as if the split happened at the very bottom of the hierarchy.
            lambda_deaths[out_idx - 1 : out_idx + 1] = 0.0

        death_size = cluster_tree.child_size[idx - 1 : idx + 1].min()
        size_deaths[out_idx - 1 : out_idx + 1] = death_size
        size_births[cluster_tree.parent[idx] - n_points] = max(
            size_births[out_idx - 1], size_births[out_idx], death_size
        )

    return size_births, size_deaths, parents, lambda_deaths


@numba.njit(cache=NUMBA_CACHE)
def compute_total_persistence(births, deaths, lambda_deaths):
    # Active at sizes in [birth, death). Keep accumulation in cluster order.
    sizes = np.unique(births)
    total_persistence = np.zeros(sizes.shape[0], dtype=np.float32)

    for i in range(1, len(births)):
        birth = births[i]
        death = deaths[i]
        lambda_death = lambda_deaths[i]

        if death <= birth:
            continue

        # Most intervals start at the minimum size. Stop at the end of
        # the interval as we accumulate, avoiding a separate death lookup.
        k = 0 if birth == sizes[0] else np.searchsorted(sizes, birth)
        value = (death - birth) * lambda_death
        while k < len(sizes) and sizes[k] < death:
            total_persistence[k] += value
            k += 1

    return sizes, total_persistence


@numba.njit(cache=NUMBA_CACHE)
def extract_clusters_by_id(condensed_tree, selected_ids, deaths=None):
    labels = get_cluster_label_vector(
        condensed_tree,
        selected_ids,
        cluster_selection_epsilon=0.0,
        n_samples=condensed_tree.parent[0],
    )
    strengths = get_point_membership_strength_vector(
        condensed_tree, selected_ids, labels, deaths
    )
    return labels, strengths


@numba.njit(cache=NUMBA_CACHE)
def estimate_cluster_similarity(births, deaths, birth_a, birth_b):
    # Each index is a distinct cluster. Count its membership in the
    # intersection and union directly instead of materializing two sets.
    intersection = 0
    union = 0
    for i in range(len(births)):
        a = (births[i] <= birth_a) & (birth_a < deaths[i])
        b = (births[i] <= birth_b) & (birth_b < deaths[i])
        intersection += a & b
        union += a | b
    return intersection / union if union else 0.0


@numba.njit(cache=NUMBA_CACHE)
def select_diverse_peaks(
    peaks,
    total_persistence,
    sizes,
    births,
    deaths,
    min_similarity_threshold=0.2,
    max_layers=10,
):
    if len(peaks) == 0:
        return np.empty(0, dtype=np.int64)

    # Sort peaks by persistence (highest first)
    peak_persistence = total_persistence[peaks]
    sorted_indices = np.argsort(peak_persistence)[::-1]
    sorted_peaks = peaks[sorted_indices]

    # Pre-allocate arrays for selected peaks and births
    selected_peaks = np.empty(max_layers, dtype=np.int64)
    selected_births = np.empty(max_layers, dtype=np.float64)
    n_selected = 0

    for i in range(len(sorted_peaks)):
        if n_selected >= max_layers:
            break

        peak = sorted_peaks[i]
        birth_size = sizes[peak]

        # Check similarity with already selected peaks
        is_diverse = True
        for j in range(n_selected):
            selected_birth = selected_births[j]
            similarity = estimate_cluster_similarity(
                births, deaths, birth_size, selected_birth
            )
            if similarity > min_similarity_threshold:
                is_diverse = False
                break

        if is_diverse:
            selected_peaks[n_selected] = peak
            selected_births[n_selected] = birth_size
            n_selected += 1

    return selected_peaks[:n_selected]


def build_cluster_layers(
    data,
    *,
    min_samples=5,
    base_min_cluster_size=10,
    base_n_clusters=None,
    reproducible=False,
    layer_similarity_threshold=0.2,
    max_layers=10,
    sample_weights=None,
    metric="euclidean",
    algorithm="boruvka",
    knn_k=None,
    cannot_link=None,
    validate_cannot_link=True,
    metric_kwds=None,
    verbose=False,
):
    from .hdbscan import compute_minimum_spanning_tree

    n_samples = data.shape[0]
    min_cluster_size = base_min_cluster_size
    cluster_layers = []
    membership_strength_layers = []
    persistence_scores = []

    if verbose:
        print("Computing MST ...")
    edges, neighbors, core_distances = compute_minimum_spanning_tree(
        data,
        min_samples=min_cluster_size if min_samples is None else min_samples,
        sample_weights=sample_weights,
        reproducible=reproducible,
        metric=metric,
        algorithm=algorithm,
        knn_k=knn_k,
        cannot_link=cannot_link,
        validate_cannot_link=validate_cannot_link,
        metric_kwds=metric_kwds,
    )
    finite_core = core_distances[np.isfinite(core_distances)]
    if len(finite_core) > 0:
        mean_core_distance = np.mean(finite_core)
        min_core_distance = np.min(finite_core)
    else:
        mean_core_distance = 0.0
        min_core_distance = 0.0
    if mean_core_distance > min_core_distance and np.isfinite(mean_core_distance):
        edges[:, 2] -= min_core_distance
        edges[:, 2] /= mean_core_distance - min_core_distance
    sorted_mst = sort_mst_edges(edges)
    uncondensed_tree = mst_to_linkage_tree(sorted_mst)
    if verbose:
        print("MST to linkage tree complete.")
        print("Finding optimal resolution layers ...")
    layer_deaths = None
    if base_n_clusters is not None:
        leaves, clusters, strengths = _binary_search_for_n_clusters(
            uncondensed_tree, base_n_clusters, n_samples=n_samples
        )
        cluster_sizes = np.bincount(clusters[clusters >= 0])
        if len(cluster_sizes) > 0:
            min_cluster_size = max(1, np.min(cluster_sizes))
        else:
            min_cluster_size = base_min_cluster_size
        # Still need condensed tree for later processing
        condensed_tree = condense_tree(
            uncondensed_tree, min_cluster_size, lambda_method="plscan"
        )
    else:
        condensed_tree = condense_tree(
            uncondensed_tree, base_min_cluster_size, lambda_method="plscan"
        )
        leaves = extract_leaves(condensed_tree)
        clusters = get_cluster_label_vector(condensed_tree, leaves, 0.0, n_samples)
        layer_deaths = cluster_deaths(condensed_tree)
        strengths = get_point_membership_strength_vector(
            condensed_tree, leaves, clusters, layer_deaths
        )

    mask = condensed_tree.child >= n_samples
    cluster_tree = mask_condensed_tree(condensed_tree, mask)
    # points_tree = mask_condensed_tree(condensed_tree, ~mask)

    # Check if cluster_tree is valid before processing
    if len(cluster_tree.child) > 0 and cluster_tree.child[-1] >= n_samples:
        births, deaths, parents, lambda_deaths = min_cluster_size_barcode(
            cluster_tree, n_samples, min_cluster_size
        )
        sizes, total_persistence = compute_total_persistence(
            births, deaths, lambda_deaths
        )
        peaks = find_peaks(total_persistence)
    else:
        # Handle empty or invalid cluster tree
        births = np.array([])
        deaths = np.array([])
        parents = np.array([])
        lambda_deaths = np.array([])
        sizes = np.array([])
        total_persistence = np.array([])
        peaks = np.array([], dtype=np.int64)

    # Always include the base layer (from initial condensed tree)
    cluster_layers.append(clusters)
    membership_strength_layers.append(strengths)
    persistence_scores.append(0.0)  # Base layer gets 0 persistence score

    # Select diverse peaks using hierarchical selection
    selected_peaks = select_diverse_peaks(
        peaks,
        total_persistence,
        sizes,
        births,
        deaths,
        min_similarity_threshold=layer_similarity_threshold,
        max_layers=max_layers - 1,  # Reserve one slot for base layer
    )

    if len(selected_peaks) and layer_deaths is None:
        layer_deaths = cluster_deaths(condensed_tree)
    for peak in selected_peaks:
        best_birth = sizes[peak]
        persistence = total_persistence[peak]
        selected_clusters = (
            np.where((births <= best_birth) & (deaths > best_birth))[0] + n_samples
        )
        labels, strengths = extract_clusters_by_id(
            condensed_tree, selected_clusters, layer_deaths
        )
        cluster_layers.append(labels)
        membership_strength_layers.append(strengths)
        persistence_scores.append(persistence)

    # Sort cluster layers by number of clusters (most clusters first)
    n_clusters_per_layer = [layer.max() + 1 for layer in cluster_layers]
    sorted_indices = np.argsort(n_clusters_per_layer)[::-1]  # Descending order

    cluster_layers = [cluster_layers[i] for i in sorted_indices]
    membership_strength_layers = [membership_strength_layers[i] for i in sorted_indices]
    persistence_scores = [persistence_scores[i] for i in sorted_indices]

    return (
        cluster_layers,
        membership_strength_layers,
        persistence_scores,
        sizes,
        total_persistence,
    )


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _order_layers(labels, start, orders):
    for i in numba.prange(len(orders)):
        if start + i < len(labels):
            order = np.argsort(labels[start + i])
            for j in range(len(order)):
                orders[i, j] = order[j]


@numba.njit(cache=NUMBA_CACHE)
def _build_cluster_tree(labels, batch_size=0) -> List[Tuple[int, int, int, int]]:
    mapping = [(-1, -1, -1, -1) for _ in range(0)]
    n_layers = len(labels)
    remaining = np.empty(n_layers, dtype=np.intp)
    for layer in range(n_layers):
        remaining[layer] = labels[layer].max() + 1
    found = [np.zeros(count, dtype=np.bool_) for count in remaining]

    orders = np.empty((batch_size, len(labels[0])), dtype=np.intp)
    for upper in range(1, n_layers):
        # A child attaches to the first overlapping parent in the nearest
        # coarser layer. Reuse the exact argsort order for all lower layers
        # so children within each parent retain their original ordering.
        upper_labels = labels[upper]
        if batch_size:
            slot = (upper - 1) % batch_size
            if slot == 0:
                _order_layers(labels, upper, orders)
            order = orders[slot]
        else:
            order = np.argsort(upper_labels)
        start = 0
        while start < len(order) and upper_labels[order[start]] < 0:
            start += 1
        for lower in range(upper - 1, -1, -1):
            if remaining[lower] == 0:
                continue
            lower_labels = labels[lower]
            seen = found[lower]
            for i in range(start, len(order)):
                point = order[i]
                child = lower_labels[point]
                if child >= 0 and not seen[child]:
                    mapping.append((upper, upper_labels[point], lower, child))
                    seen[child] = True
                    remaining[lower] -= 1
                    if remaining[lower] == 0:
                        break

    for lower in range(n_layers - 1, -1, -1):
        for child in range(len(found[lower])):
            if not found[lower][child]:
                mapping.append((n_layers, 0, lower, child))
    return mapping


def build_layer_cluster_tree(
    labels: List[np.ndarray],
) -> ClusterTree:
    """
    Builds a cluster tree from the given labels.

    Parameters
    ----------
    labels : List[np.ndarray]
        A list of numpy arrays where each array represents the labels of clusters at a specific layer.

    Returns
    -------
    ClusterTree
        A dictionary where the keys are tuples representing the parent cluster (layer, cluster index)
        and the values are lists of tuples representing the child clusters (layer, cluster index).
    """
    result: ClusterTree = {}
    # Sort independent layers in small batches. Pass references rather
    # than stacking a second copy of the point labels alongside the orders.
    if len(labels) >= 3 and len(labels[0]) >= 10000 and numba.get_num_threads() > 1:
        batch = min(len(labels) - 1, numba.get_num_threads(), 4)
        raw_mapping = _build_cluster_tree(numba.typed.List(labels), batch)
    else:
        raw_mapping = _build_cluster_tree(np.vstack(labels))
    for parent_layer, parent_cluster, child_layer, child_cluster in raw_mapping:
        parent_name = (parent_layer, parent_cluster)
        if parent_name in result:
            result[parent_name].append((child_layer, child_cluster))
        else:
            result[parent_name] = [(child_layer, child_cluster)]
    return result
