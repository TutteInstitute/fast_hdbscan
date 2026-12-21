import numpy as np
import numba

from .mst_sort import sort_mst_edges
from .cluster_trees import (
    cluster_deaths,
    condense_tree,
    extract_leaves,
    get_cluster_label_vector,
    mst_to_linkage_tree,
    mst_to_linkage_tree_w_sample_weights,
    get_point_membership_strength_vector,
    mask_condensed_tree,
)
from .numba_kdtree import build_kdtree
from .boruvka import parallel_boruvka

from typing import NewType, List, Tuple, Dict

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


def _mass_search_bounds(linkage, sample_weights, target):
    """Bracket a target leaf count using observed masses, never a mass-sized array."""
    # Each split contributes one extra leaf at every cut up to the smaller
    # child's mass. Point ids index the weights, internal ids the linkage.
    masses = np.concatenate((sample_weights, linkage[:, 3].astype(np.float32)))
    splits = np.minimum(
        masses[linkage[:, 0].astype(np.intp)], masses[linkage[:, 1].astype(np.intp)]
    )
    splits = splits[splits >= 2]  # Same minimum as the row-count search.
    if not len(splits):
        return 2, 2, 1, 1
    if target == 1:
        return masses[-1], masses[-1], 1, 1

    # The (target - 1)th largest split gives at least target leaves. Tied
    # masses can skip over the desired count, so consider the next cut too.
    rank = max(0, len(splits) + 1 - target)
    splits.partition(rank)
    lower = splits[rank]
    lower_count = 1 + np.count_nonzero(splits >= lower)
    larger = splits[splits > lower]
    upper = larger.min() if len(larger) else masses[-1]
    return lower, upper, lower_count, len(larger) + 1


def _binary_search_for_n_clusters(
    uncondensed_tree,
    approx_n_clusters,
    n_samples,
    sample_weights=None,
    *,
    return_size=False,
):
    # Only the histogram and array passes need JIT compilation. Dispatch
    # them just as in the default fit so both paths share the same kernels.
    approx_n_clusters = int(approx_n_clusters)
    lower = 2
    upper = n_samples // 2
    if sample_weights is not None:
        lower, upper, lower_count, upper_count = _mass_search_bounds(
            uncondensed_tree, sample_weights, approx_n_clusters
        )
    elif upper < lower:
        # Size one has different singleton handling.
        lower_tree = condense_tree(uncondensed_tree, lower, lambda_method="hdbscan")
        upper_tree = condense_tree(uncondensed_tree, upper, lambda_method="hdbscan")
        lower_count = len(extract_leaves(lower_tree))
        upper_count = len(extract_leaves(upper_tree))
    else:
        counts = _leaf_counts(uncondensed_tree)
        while upper - lower > 1:
            mid = int(round((lower + upper) / 2.0))
            if counts[mid] < approx_n_clusters:
                upper = mid
            else:
                lower = mid
        lower_count = int(counts[lower])
        upper_count = int(counts[upper])

    def assigned_mass(labels):
        if sample_weights is None:
            return np.count_nonzero(labels >= 0)
        return np.sum(sample_weights[labels >= 0], dtype=np.float64)

    # Omit the default argument to reuse the unweighted Numba signature.
    kwargs = {} if sample_weights is None else {"sample_weights": sample_weights}
    # Keep the original tie break: more non-noise mass wins, then the
    # larger size. Only the final one or two candidates need point labels.
    lower_error = abs(lower_count - approx_n_clusters)
    upper_error = abs(upper_count - approx_n_clusters)
    size = lower if lower_error < upper_error else upper
    tree = condense_tree(uncondensed_tree, size, lambda_method="hdbscan", **kwargs)
    leaves = extract_leaves(tree)
    labels = get_cluster_label_vector(tree, leaves, 0.0, n_samples)
    if lower_error == upper_error and lower != upper:
        other = condense_tree(uncondensed_tree, lower, lambda_method="hdbscan", **kwargs)
        other_leaves = extract_leaves(other)
        other_labels = get_cluster_label_vector(other, other_leaves, 0.0, n_samples)
        if assigned_mass(other_labels) > assigned_mass(labels):
            size = lower
            tree, leaves, labels = other, other_leaves, other_labels
    strengths = get_point_membership_strength_vector(
        tree, leaves, labels, cluster_deaths(tree)
    )
    if return_size:
        return leaves, labels, strengths, size
    return leaves, labels, strengths


def binary_search_for_n_clusters(
    data,
    approx_n_clusters,
    n_threads,
    *,
    min_samples=5,
    sample_weights=None,
    reproducible=False,
):
    if sample_weights is not None:
        from .hdbscan import _check_sample_weight

        sample_weights = _check_sample_weight(sample_weights, data, dtype=np.float32)
        if np.all(sample_weights == 1):
            sample_weights = None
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
    uncondensed_tree = _linkage(edges, sample_weights)

    n_samples = data.shape[0]

    leaves, clusters, strengths = _binary_search_for_n_clusters(
        uncondensed_tree, approx_n_clusters, n_samples, sample_weights
    )
    return clusters, strengths


def _linkage(edges, sample_weights):
    sorted_mst = sort_mst_edges(edges)
    if sample_weights is None:
        return mst_to_linkage_tree(sorted_mst)
    return mst_to_linkage_tree_w_sample_weights(sorted_mst, sample_weights)


@numba.njit(cache=NUMBA_CACHE)
def min_cluster_size_barcode(
    cluster_tree, n_points, min_size, weighted=True, total_mass=None
):
    """Return size intervals, parent IDs and optional split weights.

    Keep the original split weights for callers of this helper. PLSCAN
    requests unit weights by default.
    """
    n_nodes = cluster_tree.child[-1] - n_points + 1
    parents = np.empty(n_nodes, dtype=np.int32)
    weights = np.ones(n_nodes, dtype=np.float32)
    size_deaths = np.empty(n_nodes, dtype=np.float32)
    size_births = np.full(n_nodes, min_size, dtype=np.float32)
    weights[0] = 0
    size_deaths[0] = n_points if total_mass is None else total_mass
    parents[0] = n_points

    # Iterate over row-pairs in reverse order
    n_rows = cluster_tree.child.shape[0]
    for idx in range(n_rows - 1, 0, -2):
        out_idx = cluster_tree.child[idx] - n_points
        parent = cluster_tree.parent[idx] - n_points
        parents[out_idx - 1 : out_idx + 1] = cluster_tree.parent[idx]
        lv = cluster_tree.lambda_val[idx]
        if lv == 0:
            # An infinite bridge joins independent components. Each ends
            # at its own size, and their artificial parent is never a leaf.
            # Valid split masses can equal n_points but never the total mass.
            size_births[parent] = size_deaths[0]
            for row in (idx - 1, idx):
                child = cluster_tree.child[row] - n_points
                if size_births[child] == size_deaths[0]:
                    # Another artificial join lower down the bridge chain.
                    size_births[child] = min_size
                    size_deaths[child] = min_size
                else:
                    size_deaths[child] = cluster_tree.child_size[row]
                if weighted:
                    weights[child] = 0
            continue
        if weighted:
            weights[out_idx - 1 : out_idx + 1] = np.exp(-1.0 / lv)

        death_size = cluster_tree.child_size[idx - 1 : idx + 1].min()
        size_deaths[out_idx - 1 : out_idx + 1] = death_size
        size_births[parent] = max(
            size_births[out_idx - 1], size_births[out_idx], death_size
        )

    return size_births, size_deaths, parents, weights


def compute_total_persistence(births, deaths, lambda_deaths=None):
    """Sum active size lifetimes, optionally weighted, at every change point."""
    # The root at index zero is a sentinel and has no size lifetime.
    sizes = np.union1d(births[1:], deaths[1:])
    if lambda_deaths is None:
        lambda_deaths = np.ones_like(births)
    return sizes, _sum_persistence(births, deaths, lambda_deaths, sizes)


@numba.njit(cache=NUMBA_CACHE)
def _sum_persistence(births, deaths, weights, sizes):
    n = len(sizes)
    if not n:
        return np.empty(0, dtype=np.float32)
    # Keep the fast difference sweep for ordinary size persistence.
    if not np.all(weights[1:] == 1):
        return _sum_weighted_persistence(births, deaths, weights, sizes)

    # Record both ends of [birth, death) instead of visiting every cut
    # spanned by a long-lived cluster. Accumulate differences in float64.
    scores = np.zeros(n + 1, dtype=np.float64)  # Last slot is beyond the grid.
    for i in range(1, len(births)):
        birth, death = births[i], deaths[i]
        if death <= birth:
            continue
        value = np.float64(death) - birth
        start = 0 if birth == sizes[0] else np.searchsorted(sizes, birth)
        stop = np.searchsorted(sizes, death)
        scores[start] += value
        scores[stop] -= value

    total = 0.0
    for i in range(n):
        total += scores[i]
        scores[i] = max(0.0, total)
    return scores[:n].astype(np.float32)


@numba.njit(cache=NUMBA_CACHE)
def _sum_weighted_persistence(births, deaths, weights, sizes):
    # Subtracting expired lifetimes can erase a much smaller active weight.
    # Use a segment tree to add each lifetime to [birth, death) in O(log n).
    # Leaves n..2*n-1 correspond to the sorted cuts, with parent i // 2.
    n = len(sizes)
    scores = np.zeros(2 * n, dtype=np.float64)
    for i in range(1, len(births)):
        birth, death = births[i], deaths[i]
        if death <= birth:
            continue
        value = (np.float64(death) - birth) * weights[i]
        left = n if birth == sizes[0] else n + np.searchsorted(sizes, birth)
        right = n + np.searchsorted(sizes, death)
        while left < right:
            # Cover unpaired ends, then move complete pairs up one level.
            if left % 2:
                scores[left] += value
                left += 1
            if right % 2:
                right -= 1
                scores[right] += value
            left //= 2
            right //= 2

    # Pass each subtotal down to the cuts it covers.
    for i in range(2, 2 * n):
        scores[i] += scores[i // 2]
    return scores[n:].astype(np.float32)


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
    """Reserve the first global maximum before filtering other local peaks."""
    if max_layers <= 0 or len(total_persistence) == 0:
        return np.empty(0, dtype=np.int64)

    best = np.argmax(total_persistence)
    if total_persistence[best] <= 0:
        return np.empty(0, dtype=np.int64)

    # find_peaks omits endpoints and returns the midpoint of a plateau.
    # Keep its other peaks, skipping the entire plateau of the winner.
    end = best + 1
    while end < len(sizes) and total_persistence[end] == total_persistence[best]:
        end += 1

    limit = min(max_layers, len(peaks) + 1)
    selected_peaks = np.empty(limit, dtype=np.int64)
    selected_peaks[0] = best
    n_selected = 1
    if limit == 1:
        return selected_peaks

    for i in np.argsort(total_persistence[peaks])[::-1]:
        if n_selected >= limit:
            break
        peak = peaks[i]
        if best <= peak < end:
            continue
        birth_size = sizes[peak]

        # Check similarity with already selected peaks
        is_diverse = True
        for j in range(n_selected):
            selected_birth = sizes[selected_peaks[j]]
            similarity = estimate_cluster_similarity(
                births, deaths, birth_size, selected_birth
            )
            if similarity > min_similarity_threshold:
                is_diverse = False
                break

        if is_diverse:
            selected_peaks[n_selected] = peak
            n_selected += 1

    return selected_peaks[:n_selected]


def _normalize_edge_distances(edges, core_distances, sample_weights, min_samples):
    """Rescale the MST using the core-distance distribution by sample mass."""
    valid = np.isfinite(core_distances)
    weights = None
    if sample_weights is not None:
        # With at least one unit per row, min_samples=1 gives ordinary
        # distances, like an unweighted fit on repeated observations.
        if min_samples == 1 and np.all(sample_weights >= 1):
            return
        valid &= sample_weights > 0
        weights = sample_weights[valid].astype(np.float64)
    finite_core = core_distances[valid]
    if not len(finite_core):
        return
    # Match the precision of the unweighted mean after summing in float64.
    mean = finite_core.dtype.type(np.average(finite_core, weights=weights))
    minimum = np.min(finite_core)
    if mean > minimum and np.isfinite(mean):
        edges[:, 2] -= minimum
        if sample_weights is not None:
            # An edge between two zero-mass rows can lie below that minimum.
            np.maximum(edges[:, 2], 0, out=edges[:, 2])
        edges[:, 2] /= mean - minimum


def build_cluster_layers(
    data,
    *,
    min_samples=5,
    base_min_cluster_size=10,
    base_n_clusters=None,
    reproducible=False,
    layer_similarity_threshold=0.2,
    max_layers=10,
    persistence_measure="size",
    sample_weights=None,
    metric="euclidean",
    algorithm="boruvka",
    knn_k=None,
    cannot_link=None,
    validate_cannot_link=True,
    cannot_link_groups=None,
    metric_kwds=None,
    verbose=False,
    return_best_layer=False,
):
    from .hdbscan import _check_sample_weight, compute_minimum_spanning_tree

    if persistence_measure not in ("size", "weighted"):
        raise ValueError("persistence_measure must be 'size' or 'weighted'.")

    n_samples = data.shape[0]
    min_cluster_size = base_min_cluster_size
    if min_samples is None:
        min_samples = min_cluster_size

    if verbose:
        print("Computing MST ...")
    edges, neighbors, core_distances = compute_minimum_spanning_tree(
        data,
        min_samples=min_samples,
        sample_weights=sample_weights,
        reproducible=reproducible,
        metric=metric,
        algorithm=algorithm,
        knn_k=knn_k,
        cannot_link=cannot_link,
        validate_cannot_link=validate_cannot_link,
        cannot_link_groups=cannot_link_groups,
        metric_kwds=metric_kwds,
    )
    if n_samples == 1:
        # There are no edges, so even the base condensed tree is empty.
        result = (
            [np.array([-1], dtype=np.intp)],
            [np.zeros(1, dtype=np.float32)],
            [0.0],
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
        return (*result, 0) if return_best_layer else result

    if sample_weights is not None:
        sample_weights = _check_sample_weight(sample_weights, data, dtype=np.float32)
    _normalize_edge_distances(edges, core_distances, sample_weights, min_samples)
    if (
        base_n_clusters is not None
        and sample_weights is not None
        and np.all(sample_weights == 1)
    ):
        # Preserve the unweighted search bounds and tie breaks.
        sample_weights = None
    uncondensed_tree = _linkage(edges, sample_weights)
    if verbose:
        print("MST to linkage tree complete.")
        print("Finding optimal resolution layers ...")
    layer_deaths = None
    if base_n_clusters is not None:
        leaves, clusters, strengths, cut = _binary_search_for_n_clusters(
            uncondensed_tree, base_n_clusters, n_samples, sample_weights, return_size=True
        )
        if sample_weights is None:
            cluster_sizes = np.bincount(clusters[clusters >= 0])
            if len(cluster_sizes) > 0:
                min_cluster_size = max(1, np.min(cluster_sizes))
        else:
            # Re-summing fractional weights in label order can change the cut.
            min_cluster_size = cut

    kwargs = {} if sample_weights is None else {"sample_weights": sample_weights}
    condensed_tree = condense_tree(
        uncondensed_tree, min_cluster_size, lambda_method="plscan", **kwargs
    )
    if base_n_clusters is None:
        leaves = extract_leaves(condensed_tree)
        clusters = get_cluster_label_vector(condensed_tree, leaves, 0.0, n_samples)
        layer_deaths = cluster_deaths(condensed_tree)
        strengths = get_point_membership_strength_vector(
            condensed_tree, leaves, clusters, layer_deaths
        )

    cluster_tree = mask_condensed_tree(condensed_tree, condensed_tree.child >= n_samples)
    if len(cluster_tree.child):
        births, deaths, _, weights = min_cluster_size_barcode(
            cluster_tree,
            n_samples,
            min_cluster_size,
            persistence_measure == "weighted",
            total_mass=uncondensed_tree[-1, 3],
        )
        sizes, total_persistence = compute_total_persistence(births, deaths, weights)
        peaks = select_diverse_peaks(
            find_peaks(total_persistence),
            total_persistence,
            sizes,
            births,
            deaths,
            min_similarity_threshold=layer_similarity_threshold,
            max_layers=max_layers,
        )
    else:
        sizes = np.empty(0, dtype=np.float32)
        total_persistence = np.empty(0, dtype=np.float32)
        peaks = ()

    # Keep the winner first until the final sort. A tied base layer can
    # have different labels when some leaves die at the initial threshold.
    if not len(peaks):
        layers = [(clusters, strengths, 0.0)]
    else:
        base_ids = leaves - n_samples
        first = sizes[peaks[0]]
        active = np.flatnonzero((births <= first) & (first < deaths))
        same_base = np.array_equal(active, base_ids)
        if layer_deaths is None and (not same_base or len(peaks) > 1):
            layer_deaths = cluster_deaths(condensed_tree)

        if same_base:
            layers = [(clusters, strengths, total_persistence[peaks[0]])]
        else:
            winner = extract_clusters_by_id(
                condensed_tree, active + n_samples, layer_deaths
            )
            layers = [(*winner, total_persistence[peaks[0]])]
            if max_layers > 1:
                # The original leaves are not necessarily the active set
                # at the first half-open cut. Score their own lifetimes.
                lifetimes = deaths[base_ids].astype(np.float64) - births[base_ids]
                score = np.dot(np.maximum(lifetimes, 0), weights[base_ids])
                layers.append((clusters, strengths, np.float32(score)))

        for peak in peaks[1:]:
            if len(layers) == max_layers:
                break
            size = sizes[peak]
            active = np.flatnonzero((births <= size) & (size < deaths))
            result = extract_clusters_by_id(
                condensed_tree, active + n_samples, layer_deaths
            )
            layers.append((*result, total_persistence[peak]))

    # Expose layers from fine to coarse, independently of selection order.
    order = sorted(range(len(layers)), key=lambda i: -layers[i][0].max())
    result = (
        [layers[i][0] for i in order],
        [layers[i][1] for i in order],
        [layers[i][2] for i in order],
        sizes,
        total_persistence,
    )
    if return_best_layer:
        return (*result, order.index(0))
    return result


@numba.njit(cache=NUMBA_CACHE)
def _layer_order(labels):
    # Keep the Numba argsort tie order in both serial and parallel fits.
    return np.argsort(labels)


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def _order_layers(orders):
    for i in numba.prange(len(orders)):
        order = _layer_order(orders[i])
        for j in range(len(order)):
            orders[i, j] = order[j]


@numba.njit(cache=NUMBA_CACHE)
def _layer_children(upper, lower, order, seen, remaining):
    # The first overlapping parent in the nearest coarser layer wins.
    pairs = []
    for point in order:
        child = lower[point]
        if child >= 0 and not seen[child]:
            pairs.append((upper[point], child))
            seen[child] = True
            if len(pairs) == remaining:
                break
    return pairs


def _layer_orders(labels):
    if len(labels) < 3 or len(labels[0]) < 10000 or numba.get_num_threads() == 1:
        for layer in labels[1:]:
            yield _layer_order(layer)
        return

    # Use the batch copy as the output buffer. Keeping lists on the Python
    # side avoids compiling typed-list constructors in every new process.
    batch = min(numba.get_num_threads(), 4)
    for start in range(1, len(labels), batch):
        orders = np.array(labels[start : start + batch], dtype=np.intp)
        _order_layers(orders)
        yield from orders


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
    if len(labels) == 0 or any(len(layer) != len(labels[0]) for layer in labels):
        raise ValueError("Expected one or more label arrays of equal length")

    result: ClusterTree = {}
    remaining = [int(layer.max()) + 1 for layer in labels]
    found = [np.zeros(count, dtype=np.bool_) for count in remaining]
    for upper, order in enumerate(_layer_orders(labels), start=1):
        # Skip the sorted noise prefix once for all finer layers.
        start = np.searchsorted(labels[upper], 0, sorter=order)
        order = order[start:]
        for lower in range(upper - 1, -1, -1):
            if remaining[lower] == 0:
                continue
            pairs = _layer_children(
                labels[upper], labels[lower], order, found[lower], remaining[lower]
            )
            remaining[lower] -= len(pairs)
            for parent, child in pairs:
                result.setdefault((upper, parent), []).append((lower, child))

    root = (len(labels), 0)
    for lower in range(len(labels) - 1, -1, -1):
        if remaining[lower]:
            result.setdefault(root, []).extend(
                (lower, int(child)) for child in np.flatnonzero(~found[lower])
            )
    return result
