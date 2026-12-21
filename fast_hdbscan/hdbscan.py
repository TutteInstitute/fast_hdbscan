import numpy as np
import numba
import numbers
from scipy.sparse import issparse

from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils import check_array, check_X_y
from sklearn.utils.validation import (
    check_is_fitted,
    validate_data,
)
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import _VALID_METRICS as SKLEARN_METRICS
from sklearn.neighbors import KDTree

from warnings import warn
from typing import Optional

from .numba_kdtree import kdtree_to_numba, build_kdtree
from .boruvka import _build_sesqui_tree, parallel_boruvka, parallel_boruvka_sesqui
from .mst_sort import sort_mst_edges
from .cluster_trees import (
    mst_to_linkage_tree,
    mst_to_linkage_tree_w_sample_weights,
    condense_tree,
    simplify_hierarchy,
    extract_eom_clusters,
    cluster_tree_leaves,
    cluster_epsilon_search,
    get_cluster_labelling_at_cut,
    get_cluster_label_vector,
    get_point_membership_strength_vector,
    cluster_tree_from_condensed_tree,
    extract_clusters_bcubed,
    glosh_outlier_scores,
)
from .layer_clusters import build_cluster_layers, build_layer_cluster_tree

from .plots import CondensedTree, SingleLinkageTree, MinimumSpanningTree
from .prediction import PredictionData

_REPRODUCIBLE_KNN_SEED = 0
_MAX_AUTO_KDTREE_DIM = 30


def _validate_mst_algorithm(algorithm, metric, knn_k):
    if algorithm not in (
        "auto", "boruvka", "boruvka_sesqui", "boruvka_nndescent", "wspd", "kruskal"
    ):
        raise ValueError(
            "algorithm must be 'auto', 'boruvka', 'boruvka_sesqui', 'boruvka_nndescent', "
            "'wspd' or 'kruskal'. "
            f"Got {algorithm!r}."
        )
    if algorithm == "boruvka_nndescent" and metric == "precomputed":
        raise ValueError("algorithm='boruvka_nndescent' requires a feature matrix.")
    if algorithm in ("boruvka_sesqui", "wspd"):
        if metric != "euclidean":
            raise ValueError(f"algorithm={algorithm!r} requires metric='euclidean'.")
        if knn_k is not None:
            raise ValueError(f"algorithm={algorithm!r} does not use knn_k.")


def _auto_boruvka_algorithm(n_samples, n_features, min_samples, knn_k):
    """Choose an exact Euclidean traversal independently of the worker count."""
    # Weighted inputs above the PyNNDescent cutoff keep the point backend.
    # Explicit graph widths also retain the default dispatch.
    if n_features > _MAX_AUTO_KDTREE_DIM or knn_k is not None:
        return "boruvka"
    # Above 5D the leaf traversal shares a search with per-point radii.
    # The larger batches used in low dimensions need more points to pay off.
    if n_features >= 6:
        cutoff = 192
    elif n_features == 5 and min_samples > 1:
        cutoff = 2000
    else:
        cutoff = 1000
    return "boruvka_sesqui" if n_samples >= cutoff else "boruvka"


def _auto_euclidean_algorithm(data, min_samples, knn_k, sample_weights, metric_kwds):
    """Prefer the phase-two choice unless both sample cutoffs favor ANN."""
    n, dim = data.shape
    exact = _auto_boruvka_algorithm(n, dim, min_samples, knn_k)
    if (
        exact != "boruvka_sesqui"
        or sample_weights is not None
        or metric_kwds
        or n < 100_000
        or dim <= 5
        or not 5 <= min_samples <= 16
    ):
        return exact

    # The probe uses a fixed sample even for a randomized ANN index.
    # Keep the optional dependency lazy for KD-tree decisions.
    from ._mst_selection import recommend_mst

    if recommend_mst(data) != "boruvka_nndescent":
        return exact

    from .nndescent import _supports_ann_boruvka

    return "boruvka_nndescent" if _supports_ann_boruvka() else exact


# Simplified version of sklearn's check_sample_weight
@np.errstate(over="ignore")  # Validate finiteness after conversion to float32.
def _check_sample_weight(
    sample_weight,
    X,
    dtype,
    *,
    ensure_non_negative=True,
    copy=False,
    allow_all_zero_weights=False,
):
    n_samples = X.shape[0]

    if isinstance(sample_weight, numbers.Number):
        if not isinstance(sample_weight, numbers.Real):
            raise ValueError("Sample weights must be finite and non-negative.")
        sample_weight = np.full(n_samples, sample_weight, dtype=dtype)
    else:
        sample_weight = check_array(
            sample_weight,
            accept_sparse=False,
            ensure_2d=False,
            ensure_all_finite=False,
            force_writeable=True,
            dtype=dtype,
            order="C",
            copy=copy,
            input_name="sample_weight",
        )
        if sample_weight.ndim != 1:
            raise ValueError(
                f"Sample weights must be 1D array or scalar, got "
                f"{sample_weight.ndim}D array. Expected either a scalar value "
                f"or a 1D array of length {n_samples}."
            )

        if sample_weight.shape != (n_samples,):
            raise ValueError(
                "sample_weight.shape == {}, expected {}!".format(
                    sample_weight.shape, (n_samples,)
                )
            )

    if not np.isfinite(sample_weight).all() or (
        ensure_non_negative and sample_weight.min(initial=0) < 0
    ):
        raise ValueError("Sample weights must be finite and non-negative.")

    if not allow_all_zero_weights:
        if np.all(sample_weight == 0):
            raise ValueError(
                "Sample weights must contain at least one non-zero number."
            )

    return sample_weight


def to_numpy_rec_array(named_tuple_tree):
    # If already a structured numpy array (e.g. from degenerate input), return as-is
    if (
        isinstance(named_tuple_tree, np.ndarray)
        and named_tuple_tree.dtype.names is not None
    ):
        return named_tuple_tree
    size = named_tuple_tree.parent.shape[0]
    result = np.empty(
        size,
        dtype=[
            ("parent", np.intp),
            ("child", np.intp),
            ("lambda_val", float),
            ("child_size", np.float32),
        ],
    )

    result["parent"] = named_tuple_tree.parent
    result["child"] = named_tuple_tree.child
    result["lambda_val"] = named_tuple_tree.lambda_val
    result["child_size"] = named_tuple_tree.child_size

    return result


def _validate_constraint_options(algorithm, cannot_link, cannot_link_groups):
    if cannot_link is not None and cannot_link_groups is not None:
        raise ValueError(
            "cannot_link and cannot_link_groups are mutually exclusive. "
            "Provide one or the other, not both."
        )

    has_constraints = cannot_link is not None or cannot_link_groups is not None
    if has_constraints and algorithm != "kruskal":
        raise ValueError(
            "cannot_link constraints are only supported with "
            "algorithm='kruskal'. Got algorithm=%r." % algorithm
        )


def _fit_constraints(params, n, index):
    """Restrict fit-local constraints to the retained rows, preserving group ids."""
    if params["cannot_link"] is not None:
        from .kruskal import _check_cannot_link_shape

        matrix = params["cannot_link"]
        _check_cannot_link_shape(matrix, n)
        if index is not None:
            params["cannot_link"] = matrix.tocsr()[index][:, index]
    elif params["cannot_link_groups"] is not None and (index is not None or n == 1):
        # Kruskal already checks full-size groups during MST construction.
        # Singletons skip that step, and filtered fits need a raw length check.
        from .kruskal import _validate_cannot_link_groups

        groups, _ = _validate_cannot_link_groups(params["cannot_link_groups"], n)
        if index is not None:
            params["cannot_link_groups"] = groups[index]


def _finite_rows(X, sample_weight, y=None):
    """Filter dense feature rows and return their positions in the raw input."""
    if sample_weight is not None:
        sample_weight = _check_sample_weight(sample_weight, X, dtype=np.float32)

    # Avoid a per-row reduction, indexing arrays and copies on finite inputs.
    finite = np.isfinite(X)
    if finite.all():
        return X, y, sample_weight, None, None

    keep = finite.all(axis=1)
    index = np.flatnonzero(keep)
    if not len(index):
        raise ValueError("X must contain at least one fully finite row.")

    if y is not None:
        y = y[index]
    if sample_weight is not None:
        sample_weight = sample_weight[index]
        if not sample_weight.any():
            raise ValueError("Sample weights on finite rows must not all be zero.")
    return X[index], y, sample_weight, index, np.flatnonzero(~keep)


def _restore_rows(values, index, n_samples, fill):
    result = np.full(n_samples, fill, dtype=values.dtype)
    result[index] = values
    return result


def _remap_node_ids(node_ids, internal_to_raw, outlier_count):
    """Map point ids to raw row ids and shift cluster ids past the outliers."""
    finite_count = len(internal_to_raw)
    # fit() inserts the keys 0..finite_count-1 in order, so values() is the lookup
    raw_index = np.fromiter(
        internal_to_raw.values(), dtype=np.intp, count=finite_count
    )
    # Negative ids (min_samples >= finite points) must raise, not wrap via raw_index[-1]
    if node_ids.size and node_ids.min() < 0:
        raise KeyError(node_ids.min())
    is_point = node_ids < finite_count
    point_ids = np.where(is_point, node_ids, 0).astype(np.intp)
    return np.where(is_point, raw_index[point_ids], node_ids + outlier_count)


def remap_condensed_tree(tree, internal_to_raw, outliers):
    """
    Takes an internal condensed_tree structure and adds back in a set of points
    that were initially detected as non-finite and returns that new tree.
    These points will all be split off from the maximal node at lambda zero and
    considered noise points.
    Parameters
    ----------
    tree: condensed_tree
    internal_to_raw: dict
        a mapping from internal integer index to the raw integer index
    outliers: iterable
        Original indices of the excluded rows
    """
    outlier_count = len(outliers)
    tree["child"] = _remap_node_ids(tree["child"], internal_to_raw, outlier_count)
    tree["parent"] += outlier_count

    root = len(internal_to_raw) + outlier_count
    if len(internal_to_raw) == 1:
        # No merges were possible. The one retained point exits at the root.
        outliers = [*outliers, internal_to_raw[0]]
    outlier_list = [(root, outlier, 0, 1) for outlier in outliers]
    outlier_tree = np.array(outlier_list, dtype=tree.dtype)
    tree = np.append(outlier_tree, tree)
    return tree


def remap_single_linkage_tree(tree, internal_to_raw, outliers):
    """
    Takes an internal single_linkage_tree structure and adds back in a set of points
    that were initially detected as non-finite and returns that new tree.
    These points will all be merged into the final node at np.inf distance and
    considered noise points.
    Parameters
    ----------
    tree: single_linkage_tree
    internal_to_raw: dict
        a mapping from internal integer index to the raw integer index
    outliers: iterable
        Original indices of the excluded rows
    """
    outlier_count = len(outliers)
    for column in (0, 1):
        tree[:, column] = _remap_node_ids(
            tree[:, column], internal_to_raw, outlier_count
        )

    outlier_tree = np.zeros((len(outliers), 4))
    # Merge i creates node n + i. A singleton starts at its raw point id.
    n = len(internal_to_raw) + outlier_count
    root = n + len(tree) - 1 if len(tree) else internal_to_raw[0]
    size = tree[-1, 3] if len(tree) else 1
    for i, outlier in enumerate(outliers):
        outlier_tree[i] = (outlier, root, np.inf, size + i + 1)
        root = n + len(tree) + i
    tree = np.vstack([tree, outlier_tree])
    return tree


def relative_validity(minimum_spanning_tree, labels, n_samples=None):
    """Approximate DBCV score of a clustering from its mutual reachability MST.

    Same score as ``hdbscan``'s ``relative_validity_``: density sparseness
    and separation are read from the MST edges instead of the all-points
    MST of the reference DBCV, so it is only meaningful for comparing
    hyper-parameter choices on the same data.

    Parameters
    ----------
    minimum_spanning_tree: ndarray of shape (n_edges, 3)
        Rows of ``(from, to, mutual reachability distance)``.
    labels: ndarray of shape (n_samples,)
        Cluster labels aligned with the MST's point indices; ``-1`` is noise.
    n_samples: int, optional
        Number of points to divide by; defaults to ``len(labels)``. Points
        left out of the MST count as noise.

    Returns
    -------
    score: float
    """
    labels = np.asarray(labels, dtype=np.intp)
    cluster_sizes = np.bincount(labels[labels >= 0])
    num_clusters = len(cluster_sizes)
    if n_samples is None:
        n_samples = labels.shape[0]

    edge_from = minimum_spanning_tree[:, 0].astype(np.intp)
    edge_to = minimum_spanning_tree[:, 1].astype(np.intp)
    edge_dist = minimum_spanning_tree[:, 2]
    from_label = labels[edge_from]
    to_label = labels[edge_to]

    # Disconnected components are joined by infinite edges, which connect nothing.
    connected = np.isfinite(edge_dist)
    max_distance = edge_dist[connected].max() if connected.any() else 0.0

    neither_noise = (from_label != -1) & (to_label != -1)
    one_noise = connected & ((from_label == -1) ^ (to_label == -1))
    same_cluster = connected & neither_noise & (from_label == to_label)
    diff_cluster = connected & neither_noise & (from_label != to_label)
    split_cluster = ~connected & neither_noise & (from_label == to_label)

    density_sparseness = np.zeros(num_clusters)
    np.maximum.at(density_sparseness, from_label[same_cluster], edge_dist[same_cluster])

    density_separation = np.full(num_clusters, np.inf)
    np.minimum.at(density_separation, from_label[diff_cluster], edge_dist[diff_cluster])
    np.minimum.at(density_separation, to_label[diff_cluster], edge_dist[diff_cluster])

    # A cluster with no MST edge to another cluster gets a separation large
    # enough to count as well separated, as in hdbscan.
    if num_clusters == 1 and one_noise.any():
        isolated_separation = 2 * edge_dist[one_noise].min()
    else:
        isolated_separation = 2 * max_distance
    density_separation[np.isinf(density_separation)] = isolated_separation

    validity = (density_separation - density_sparseness) / np.maximum(
        density_separation, density_sparseness
    )
    validity[from_label[split_cluster]] = -1.0
    return float(np.sum(cluster_sizes * validity) / n_samples)


def cluster_exemplar_indices(condensed_tree, selected_clusters, num_points):
    """Indices of each selected cluster's exemplars, as in hdbscan's ``exemplars_``.

    The exemplars of a selected cluster are the points that stay in each leaf
    cluster below it until the leaf's largest lambda.
    """
    is_point = condensed_tree["child"] < num_points
    cluster_rows = condensed_tree[~is_point]
    child_clusters = {}
    for parent, child in zip(cluster_rows["parent"], cluster_rows["child"]):
        child_clusters.setdefault(parent, []).append(child)

    point_rows = condensed_tree[is_point]
    point_rows = point_rows[np.argsort(point_rows["parent"], kind="stable")]
    leaf_ids, leaf_starts = np.unique(point_rows["parent"], return_index=True)
    leaf_ends = np.append(leaf_starts[1:], len(point_rows))

    exemplars = []
    for cluster in np.sort(selected_clusters):
        leaves, stack = [], [cluster]
        while stack:
            node = stack.pop()
            if node in child_clusters:
                stack.extend(child_clusters[node])
            else:
                leaves.append(node)
        parts = []
        for leaf in sorted(leaves):
            leaf_position = np.searchsorted(leaf_ids, leaf)
            rows = point_rows[leaf_starts[leaf_position] : leaf_ends[leaf_position]]
            parts.append(rows["child"][rows["lambda_val"] == rows["lambda_val"].max()])
        exemplars.append(np.concatenate(parts))
    return exemplars


def fast_hdbscan(
    data,
    data_labels=None,
    semi_supervised=False,
    ss_algorithm="bc",
    min_samples=10,
    min_cluster_size=10,
    cluster_selection_method="eom",
    max_cluster_size=np.inf,
    allow_single_cluster=False,
    cluster_selection_epsilon=0.0,
    cluster_selection_persistence=0.0,
    sample_weights=None,
    reproducible=False,
    return_trees=False,
    metric="euclidean",
    algorithm="boruvka",
    knn_k=None,
    cannot_link=None,
    validate_cannot_link=True,
    cannot_link_groups=None,
    metric_kwds=None,
    *,
    cluster_selection_epsilon_max=np.inf,
    return_selected_clusters=False,
):
    """
    Run the full HDBSCAN pipeline: MST construction, condensed tree
    extraction, and cluster selection.
    """
    _validate_mst_algorithm(algorithm, metric, knn_k)
    if metric == "precomputed":
        if sample_weights is not None:
            raise NotImplementedError(
                "sample_weights is not supported with metric='precomputed'."
            )
        # Validation is deferred to compute_minimum_spanning_tree -> precomputed module
    elif metric == "euclidean":
        data = check_array(data)
        if sample_weights is not None:
            sample_weights = _check_sample_weight(
                sample_weights, data, dtype=np.float32
            )
    else:
        # Arbitrary metric — requires pynndescent
        from .nndescent import _check_pynndescent_available

        _check_pynndescent_available()
        data = check_array(data)

    # Detect parameter inconsistencies early.
    if semi_supervised:
        if data_labels is None:
            raise ValueError(
                "data_labels must not be None when semi_supervised is set to True!"
            )
        if ss_algorithm not in ["bc", "bc_simple"]:
            raise ValueError(f"Invalid ss_algorithm {ss_algorithm}")

    if (
        (not (np.issubdtype(type(min_samples), np.integer) or min_samples is None))
        or not np.issubdtype(type(min_cluster_size), np.integer)
        or (min_samples is not None and min_samples <= 0)
        or min_cluster_size <= 0
    ):
        raise ValueError("Min samples and min cluster size must be positive integers!")

    if (
        not np.issubdtype(type(cluster_selection_epsilon), np.floating)
        or cluster_selection_epsilon < 0.0
    ):
        raise ValueError(
            "Cluster selection epsilon must be a positive floating point number!"
        )
    if (
        not isinstance(cluster_selection_epsilon_max, numbers.Real)
        or isinstance(cluster_selection_epsilon_max, bool)
        or not cluster_selection_epsilon_max >= cluster_selection_epsilon
    ):
        raise ValueError(
            "Cluster selection epsilon max must be a number no smaller than "
            "cluster selection epsilon!"
        )
    if (
        not np.issubdtype(type(cluster_selection_persistence), np.floating)
        or cluster_selection_persistence < 0.0
    ):
        raise ValueError(
            "Cluster selection persistence must be a positive floating point number!"
        )

    # Handle degenerate case: single point cannot form any cluster
    if data.shape[0] < 2:
        n = data.shape[0]
        labels = np.full(n, -1, dtype=np.intp)
        probabilities = np.zeros(n, dtype=np.float64)
        single_linkage_tree = np.zeros((0, 4), dtype=np.float64)
        condensed_tree = np.zeros(
            0,
            dtype=[
                ("parent", np.intp),
                ("child", np.intp),
                ("lambda_val", np.float64),
                ("child_size", np.intp),
            ],
        )
        mst = np.zeros((0, 3), dtype=np.float64)
        neighbors = np.zeros((n, 0), dtype=np.intp)
        core_distances = np.full(n, np.inf, dtype=np.float64)
        result = (
            labels,
            probabilities,
            single_linkage_tree,
            condensed_tree,
            mst,
            neighbors,
            core_distances,
        )
        result = result[: (None if return_trees else 2)]
        if return_selected_clusters:
            return (*result, np.empty(0, dtype=np.intp))
        return result

    minimum_spanning_tree, neighbors, core_distances = compute_minimum_spanning_tree(
        data,
        min_samples=min_cluster_size if min_samples is None else min_samples,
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

    *clustering, selected_clusters = clusters_from_spanning_tree(
        minimum_spanning_tree,
        data_labels=data_labels,
        semi_supervised=semi_supervised,
        ss_algorithm=ss_algorithm,
        min_cluster_size=min_cluster_size,
        cluster_selection_method=cluster_selection_method,
        max_cluster_size=max_cluster_size,
        allow_single_cluster=allow_single_cluster,
        cluster_selection_epsilon=cluster_selection_epsilon,
        cluster_selection_persistence=cluster_selection_persistence,
        sample_weights=sample_weights,
        cluster_selection_epsilon_max=cluster_selection_epsilon_max,
        return_selected_clusters=True,
    )
    result = (*clustering, neighbors, core_distances)[: (None if return_trees else 2)]
    if return_selected_clusters:
        return (*result, np.asarray(selected_clusters, dtype=np.intp))
    return result


def compute_minimum_spanning_tree(
    data,
    min_samples=10,
    sample_weights=None,
    reproducible=False,
    metric="euclidean",
    algorithm="boruvka",
    knn_k=None,
    cannot_link=None,
    validate_cannot_link=True,
    cannot_link_groups=None,
    metric_kwds=None,
):
    """
    Compute the minimum spanning tree for HDBSCAN.

    Parameters
    ----------
    data : array-like or scipy sparse matrix
        Feature matrix (metric='euclidean') or pairwise weight graph
        (metric='precomputed'). For arbitrary metrics, a dense feature matrix.
    min_samples : int
    sample_weights : scalar, array-like or None
        Finite, non-negative weights with at least one positive value.
        Not supported when metric='precomputed'.
    reproducible : bool
    metric : str
        'euclidean' (default), 'precomputed', or any metric supported by
        pynndescent (e.g. 'cosine', 'manhattan', 'minkowski', etc.).
    algorithm : str
        MST algorithm to use.
        - 'auto' : choose point or leaf Borůvka through 30 dimensions.
          For dense unweighted Euclidean data with at least 100,000 rows,
          6–30 features, 5 <= min_samples <= 16 and no custom graph width
          or metric arguments, a sample can select approximate
          'boruvka_nndescent' if installed. Other metrics and higher
          dimensions retain the default dispatch.
        - 'boruvka' (default) : point queries for Euclidean KD-trees,
          Borůvka on CoreGraph for precomputed graphs, and Kruskal for
          PyNNDescent-backed metrics.
        - 'boruvka_nndescent' : approximate Borůvka on a PyNNDescent
          index. Requires dense, unweighted feature data and
          min_samples < n_samples. Searches beyond the stored neighbors.
        - 'boruvka_sesqui' : experimental exact leaf-query Borůvka for dense
          Euclidean data. Uses the KD-tree even above 30 dimensions.
        - 'wspd' : experimental exact MemoGFK on well-separated pairs for
          dense, unweighted Euclidean data. Requires min_samples < n_samples.
        - 'kruskal' : Kruskal DSU on KNN graph for euclidean; Kruskal DSU on
          full CSR edge list (float64) for precomputed / pynndescent.
    knn_k : int or None
        Number of neighbors for KNN graph. Used when algorithm='kruskal' and
        metric='euclidean', or for any pynndescent-backed metric.
        - None : for euclidean/kruskal, exact MST via full pairwise distances;
          for boruvka_nndescent, tune the degree and candidate pool for
          supported dense inputs. Other PyNNDescent paths default to
          max(3 * min_samples, 15).
        - int  : approximate MST via KNN subgraph with this many neighbors.
    cannot_link : scipy sparse matrix or None
        Symmetric sparse matrix of cannot-link constraints.  Entry (i, j) != 0
        means samples i and j must not co-cluster.  Only supported with
        ``algorithm='kruskal'``.  Mutually exclusive with
        ``cannot_link_groups``.
    validate_cannot_link : bool
        If True (default), validate and symmetrize the cannot-link matrix
        (handles upper-triangle-only and lower-triangle-only inputs).
        Set to False to skip validation when you know the input is already
        a symmetric CSR matrix — avoids an O(nnz) symmetrization step.
    cannot_link_groups : array-like of int or None
        Group-label cannot-link constraints.  An ``int32[n_samples]`` array
        where samples sharing the same non-negative label cannot co-cluster.
        ``-1`` means unconstrained.  This is an O(n) alternative to the
        O(n * k^2) sparse ``cannot_link`` matrix for block-diagonal
        constraint structures (e.g., same-session, same-batch).  Only
        supported with ``algorithm='kruskal'``.  Mutually exclusive with
        ``cannot_link``.
    metric_kwds : dict or None
        Additional keyword arguments for the distance metric (pynndescent only).

    Returns
    -------
    mst_edges : float64[:, :], shape (n_samples - 1, 3)
        Minimum spanning tree edges, columns [src, dst, mrd_weight].
    neighbors : int32[:, :], shape (n_samples, k)
        Nearest-neighbor indices for each sample. For weighted KD-tree
        Borůvka, k is the initial search width excluding self. Exact core
        distances can depend on points beyond these stored neighbors.
    core_distances : float64[:], shape (n_samples,)
        Core distance for each sample.
    """
    _validate_mst_algorithm(algorithm, metric, knn_k)

    _validate_constraint_options(algorithm, cannot_link, cannot_link_groups)

    if metric == "precomputed":
        if sample_weights is not None:
            raise NotImplementedError(
                "sample_weights is not supported with metric='precomputed'."
            )
        if algorithm == "kruskal":
            from .precomputed import compute_mst_from_precomputed_sparse_kruskal

            return compute_mst_from_precomputed_sparse_kruskal(
                data,
                min_samples,
                cannot_link=cannot_link,
                validate_cannot_link=validate_cannot_link,
                cannot_link_groups=cannot_link_groups,
            )
        else:
            from .precomputed import compute_mst_from_precomputed_sparse

            return compute_mst_from_precomputed_sparse(data, min_samples)

    if algorithm == "boruvka_nndescent":
        if sample_weights is not None:
            raise NotImplementedError(
                "algorithm='boruvka_nndescent' does not support sample_weights."
            )
        if issparse(data):
            raise ValueError("algorithm='boruvka_nndescent' requires dense feature data.")
        data = check_array(data)
    elif metric == "euclidean" and algorithm in ("auto", "boruvka_sesqui", "wspd"):
        if issparse(data):
            raise ValueError(f"algorithm={algorithm!r} requires dense Euclidean data.")
        if algorithm == "auto":
            # Preserve input precision until a backend has been selected.
            data = check_array(data)
        else:
            data = check_array(data, dtype=np.float32, order="C")
        if not isinstance(min_samples, numbers.Integral) or min_samples < 1:
            raise ValueError("min_samples must be a positive integer.")
        if algorithm == "wspd":
            if sample_weights is not None:
                raise NotImplementedError(
                    "algorithm='wspd' does not support sample_weights."
                )
            from .wspd import wspd_mst

            return wspd_mst(data, int(min_samples))
        if algorithm == "auto":
            algorithm = _auto_euclidean_algorithm(
                data, min_samples, knn_k, sample_weights, metric_kwds
            )

    if algorithm == "boruvka_nndescent":
        from .nndescent import _check_pynndescent_available

        _check_pynndescent_available()
        from .boruvka_nndescent import nndescent_mst

        return nndescent_mst(
            data,
            min_samples,
            metric,
            metric_kwds,
            knn_k,
            _REPRODUCIBLE_KNN_SEED if reproducible else None,
        )

    # An explicit leaf query overrides the high-dimensional graph path.
    if algorithm != "boruvka_sesqui" and (
        metric != "euclidean"
        or (data.shape[1] > _MAX_AUTO_KDTREE_DIM and sample_weights is None)
    ):
        if sample_weights is not None:
            raise NotImplementedError(
                "sample_weights is not supported for non-euclidean metrics at this time."
            )
        # Arbitrary metric — delegate to pynndescent KNN graph path
        from .nndescent import compute_mst_from_knn_graph

        return compute_mst_from_knn_graph(
            data,
            min_samples=min_samples,
            metric=metric,
            metric_kwds=metric_kwds,
            knn_k=knn_k,
            cannot_link=cannot_link,
            validate_cannot_link=validate_cannot_link,
            cannot_link_groups=cannot_link_groups,
            random_state=_REPRODUCIBLE_KNN_SEED if reproducible else None,
        )

    if sample_weights is not None:
        sample_weights = _check_sample_weight(sample_weights, data, dtype=np.float32)

    if algorithm == "boruvka_sesqui":
        numba_tree = _build_sesqui_tree(data, min_samples, sample_weights)
    else:
        leaf_size = 40
        if algorithm != "kruskal" and data.shape[1] <= 5:
            leaf_size = 10 if data.shape[1] <= 3 else 20
        numba_tree = build_kdtree(data, leaf_size=leaf_size)

    if algorithm == "kruskal":
        from .kruskal import kruskal_mst_from_feature_matrix

        return kruskal_mst_from_feature_matrix(
            numba_tree,
            min_samples,
            knn_k=knn_k,
            sample_weights=sample_weights,
            reproducible=reproducible,
            cannot_link=cannot_link,
            validate_cannot_link=validate_cannot_link,
            cannot_link_groups=cannot_link_groups,
        )
    else:
        n_threads = numba.get_num_threads()
        search = (
            parallel_boruvka_sesqui
            if algorithm == "boruvka_sesqui"
            else parallel_boruvka
        )
        edges, neighbors, core_distances = search(
            numba_tree,
            n_threads,
            min_samples=min_samples,
            sample_weights=(
                sample_weights
                if sample_weights is not None
                else np.empty(1, dtype=np.float32)
            ),
            reproducible=reproducible,
        )
        return edges, neighbors, core_distances


def clusters_from_spanning_tree(
    minimum_spanning_tree,
    data_labels=None,
    semi_supervised=False,
    ss_algorithm="bc",
    min_cluster_size=10,
    cluster_selection_method="eom",
    max_cluster_size=np.inf,
    allow_single_cluster=False,
    cluster_selection_epsilon=0.0,
    cluster_selection_persistence=0.0,
    sample_weights=None,
    *,
    cluster_selection_epsilon_max=np.inf,
    return_selected_clusters=False,
):
    n_points = minimum_spanning_tree.shape[0] + 1
    sorted_mst = sort_mst_edges(minimum_spanning_tree)

    if sample_weights is None:
        linkage_tree = mst_to_linkage_tree(sorted_mst)
    else:
        linkage_tree = mst_to_linkage_tree_w_sample_weights(sorted_mst, sample_weights)

    condensed_tree = condense_tree(
        linkage_tree, min_cluster_size=min_cluster_size, sample_weights=sample_weights
    )
    if cluster_selection_persistence > 0.0 and len(condensed_tree.parent) > 0:
        condensed_tree = simplify_hierarchy(
            condensed_tree, cluster_selection_persistence
        )

    cluster_tree = cluster_tree_from_condensed_tree(condensed_tree)
    if cluster_selection_method == "eom":
        if semi_supervised:
            # Assumes ss_algorithm is either 'bc' or 'bc_simple'
            selected_clusters = extract_clusters_bcubed(
                condensed_tree,
                cluster_tree,
                data_labels,
                allow_virtual_nodes=True if ss_algorithm == "bc" else False,
                allow_single_cluster=allow_single_cluster,
            )
        else:
            selected_clusters = extract_eom_clusters(
                condensed_tree,
                cluster_tree,
                max_cluster_size=max_cluster_size,
                allow_single_cluster=allow_single_cluster,
                cluster_selection_epsilon_max=cluster_selection_epsilon_max,
            )
    elif cluster_selection_method == "leaf":
        if cluster_tree.parent.shape[0] == 0:
            selected_clusters = np.empty(0, dtype=np.int64)
        else:
            selected_clusters = cluster_tree_leaves(cluster_tree, n_points)
    else:
        raise ValueError(f"Invalid cluster_selection_method {cluster_selection_method}")

    if len(selected_clusters) > 1 and cluster_selection_epsilon > 0.0:
        selected_clusters = cluster_epsilon_search(
            selected_clusters,
            cluster_tree,
            min_epsilon=cluster_selection_epsilon,
            allow_single_cluster=allow_single_cluster,
        )

    clusters = get_cluster_label_vector(
        condensed_tree, selected_clusters, cluster_selection_epsilon, n_samples=n_points
    )
    membership_strengths = get_point_membership_strength_vector(
        condensed_tree, selected_clusters, clusters
    )

    result = (clusters, membership_strengths, linkage_tree, condensed_tree, sorted_mst)
    if return_selected_clusters:
        return (*result, selected_clusters)
    return result


class HDBSCAN(ClusterMixin, BaseEstimator):
    """
    Hierarchical Density-Based Spatial Clustering (HDBSCAN).

    Scikit-learn compatible estimator wrapping :func:`fast_hdbscan`.

    Dense rows containing NaN or infinity are excluded from the fit. They
    receive label -1 and zero probability. Supply constraints, labels and
    weights in the original row order.

    Cannot-link constraints
    -----------------------
    Two mutually exclusive modes are supported (both require
    ``algorithm='kruskal'``):

    * **Pairwise** (``cannot_link``): an ``(n, n)`` sparse boolean matrix
      where entry ``(i, j) != 0`` forbids samples *i* and *j* from
      co-clustering.  Supports arbitrary constraint structures.
    * **Group-label** (``cannot_link_groups``): an ``int32[n]`` array where
      samples sharing the same non-negative label cannot co-cluster
      (``-1`` = unconstrained).  O(n) memory and O(1) per-merge conflict
      check via bitmask, ideal for block-diagonal constraints
      (same-session / same-batch / same-replicate).

    Parameters
    ----------
    min_cluster_size : int
        Minimum number of samples in a cluster.
    min_samples : int or None
        Number of neighbors, not counting the point itself, used for the
        core distance (as in the ``hdbscan`` library; ``min_samples=k`` here
        matches ``sklearn.cluster.HDBSCAN(min_samples=k + 1)``).  Defaults to
        ``min_cluster_size`` if None.
    cluster_selection_method : str
        ``'eom'`` (excess of mass) or ``'leaf'``.
    allow_single_cluster : bool
        If True, allow returning a single cluster.
    max_cluster_size : float
        Upper bound on cluster size (EOM only).
    cluster_selection_epsilon : float
        DBSCAN-style epsilon threshold for cluster selection.
    cluster_selection_epsilon_max : float
        Clusters born at a distance above this are split, as in ``hdbscan``
        (EOM only; no effect with ``'leaf'`` or ``semi_supervised``). Must
        be at least ``cluster_selection_epsilon``. ``cluster_selection_epsilon``
        merges clusters afterwards, so it can still select a cluster born
        above this limit.
    cluster_selection_persistence : float
        Minimum persistence for a cluster to be selected.
    semi_supervised : bool
        Enable semi-supervised clustering.
    ss_algorithm : str
        Semi-supervised algorithm: ``'bc'`` or ``'bc_simple'``.
    reproducible : bool
        If True, use a fixed seed when building an approximate KNN graph
        with pynndescent. Exact Euclidean MSTs are deterministic in both modes.
    metric : str
        ``'euclidean'``, ``'precomputed'``, or any pynndescent metric.
    algorithm : str
        ``'boruvka'`` (default), ``'auto'``, ``'kruskal'``, ``'boruvka_sesqui'``,
        ``'wspd'`` or ``'boruvka_nndescent'``. The last option uses approximate
        PyNNDescent graph search on dense, unweighted features.
        ``'auto'`` chooses point or leaf Borůvka through 30 dimensions.
        On dense unweighted Euclidean inputs with at least 100,000 rows,
        6–30 features, ``5 <= min_samples <= 16`` and no custom metric
        arguments, it may select approximate ``'boruvka_nndescent'``
        when installed. Higher dimensions, other metrics and explicit
        ``knn_k`` values follow the default dispatch.
        The experimental leaf-query and WSPD backends require dense Euclidean
        data and ``knn_k=None``. WSPD requires unweighted input.
    knn_k : int or None
        Number of nearest neighbors for Kruskal or PyNNDescent.
        Leave unset for automatic tuning with boruvka_nndescent.
    cannot_link : scipy sparse matrix or None
        Pairwise cannot-link constraint matrix.  Mutually exclusive with
        ``cannot_link_groups``.
    validate_cannot_link : bool
        If True, validate and symmetrize the CL matrix.
    cannot_link_groups : array-like of int or None
        Group-label cannot-link constraints (``int32[n]``, ``-1`` =
        unconstrained).  Mutually exclusive with ``cannot_link``.
    metric_kwds : dict or None
        Keyword arguments for the distance metric (pynndescent only).
    prediction_data : bool
        If True, keep what ``fast_hdbscan.prediction.approximate_predict`` and
        ``approximate_predict_scores`` need to place new points in the fitted
        clustering. Same as calling ``generate_prediction_data()`` after
        ``fit``. Only supports ``metric="euclidean"`` without
        ``sample_weight``.

    Attributes
    ----------
    labels_ : int32[:], shape (n_samples,)
        Cluster labels.  ``-1`` indicates noise.
    probabilities_ : float64[:], shape (n_samples,)
        Cluster membership strengths in [0, 1].
    outlier_scores_ : float64[:], shape (n_samples,)
        GLOSH outlier scores, as in ``hdbscan``: the larger the score, the
        more outlying the point. Scores lie in [0, 1], except that exact
        duplicate points can make them NaN, as they do in ``hdbscan``.
    relative_validity_ : float
        A fast approximation of the Density Based Cluster Validity (DBCV)
        score, computed from the mutual reachability minimum spanning tree
        instead of the all-points one. Like ``hdbscan``'s attribute of the
        same name, it is only a relative score for comparing
        hyper-parameter choices on the same data.
    exemplars_ : list of ndarray
        For each cluster, the points at the heart of it, as in ``hdbscan``:
        those that stay in a leaf cluster below it until the leaf's largest
        lambda. ``exemplars_[k]`` holds only points with label ``k``. Needs
        vector data.
    prediction_data_ : PredictionData or None
        Set by ``prediction_data=True`` or ``generate_prediction_data()``.
    """

    def __init__(
        self,
        *,
        min_cluster_size=5,
        min_samples=None,
        cluster_selection_method="eom",
        allow_single_cluster=False,
        max_cluster_size=np.inf,
        cluster_selection_epsilon=0.0,
        cluster_selection_epsilon_max=np.inf,
        cluster_selection_persistence=0.0,
        semi_supervised=False,
        ss_algorithm="bc",
        reproducible=False,
        metric="euclidean",
        algorithm="boruvka",
        knn_k=None,
        cannot_link=None,
        validate_cannot_link=True,
        cannot_link_groups=None,
        metric_kwds=None,
        prediction_data=False,
        # Removed **kwargs to comply with scikit-learn's API requirements
    ):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster = allow_single_cluster
        self.max_cluster_size = max_cluster_size
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_epsilon_max = cluster_selection_epsilon_max
        self.cluster_selection_persistence = cluster_selection_persistence
        self.semi_supervised = semi_supervised
        self.ss_algorithm = ss_algorithm
        self.reproducible = reproducible
        self.metric = metric
        self.algorithm = algorithm
        self.knn_k = knn_k
        self.cannot_link = cannot_link
        self.validate_cannot_link = validate_cannot_link
        self.cannot_link_groups = cannot_link_groups
        self.metric_kwds = metric_kwds
        self.prediction_data = prediction_data

    def fit(self, X, y=None, sample_weight=None, **fit_params):
        _validate_mst_algorithm(self.algorithm, self.metric, self.knn_k)
        if self.algorithm == "boruvka_nndescent" and issparse(X):
            raise ValueError("algorithm='boruvka_nndescent' requires dense feature data.")
        if (
            self.algorithm in ("auto", "boruvka_sesqui", "wspd")
            and self.metric == "euclidean"
            and issparse(X)
        ):
            raise ValueError(
                f"algorithm={self.algorithm!r} requires dense Euclidean data."
            )
        _validate_constraint_options(
            self.algorithm, self.cannot_link, self.cannot_link_groups
        )
        finite_index = None
        if self.metric == "precomputed":
            # Precomputed sparse graph path: skip dense feature-matrix validations.
            from .precomputed import validate_precomputed_sparse_graph

            validate_precomputed_sparse_graph(X)
            if sample_weight is not None:
                raise NotImplementedError(
                    "sample_weights is not supported with metric='precomputed'."
                )
            self._raw_data = None
            clean_data = X

            if self.semi_supervised:
                # In precomputed mode, labels still correspond 1:1 with graph rows.
                # Mirror the euclidean semi-supervised behavior by validating labels
                # with scikit-learn utilities and requiring at least one supervised
                # point.
                if y is None:
                    raise ValueError(
                        "y must not be None when semi_supervised is set to True!"
                    )

                clean_data_labels = check_array(
                    y,
                    ensure_2d=False,
                ).copy()

                if clean_data_labels.ndim != 1:
                    clean_data_labels = np.ravel(clean_data_labels)
                if clean_data_labels.shape[0] != X.shape[0]:
                    raise ValueError(
                        "y must contain exactly one label per node when "
                        "metric='precomputed'. "
                        f"Got {clean_data_labels.shape[0]} labels for {X.shape[0]} nodes."
                    )

                self._raw_labels = clean_data_labels.copy()
                if ~np.any(clean_data_labels != -1):
                    raise ValueError(
                        "y must contain at least one label > -1. Currently it only "
                        "contains -1 labels!"
                    )
            else:
                clean_data_labels = None
        else:
            if self.semi_supervised:
                # Missing supervision means unlabelled. Leave caller arrays intact.
                if y is not None and np.issubdtype(np.asarray(y).dtype, np.floating):
                    y = np.where(np.isfinite(y), y, -1)
                X, y = check_X_y(
                    X, y, accept_sparse="csr", ensure_all_finite=False
                )
                self._raw_labels = y
            else:
                X = validate_data(
                    self, X, accept_sparse="csr", ensure_all_finite=False
                )
                y = None
            self._raw_data = X
            clean_data, clean_data_labels, sample_weight, finite_index, outliers = (
                _finite_rows(X, sample_weight, y)
            )
            if self.semi_supervised:
                labelled = clean_data_labels > -1
                if not labelled.any():
                    raise ValueError(
                        "y must contain at least one label > -1 on a finite row."
                    )
                if np.issubdtype(clean_data_labels.dtype, np.floating):
                    # NaN placeholders promote integer class ids to floats. B³
                    # needs integer keys and only uses equality between classes.
                    encoded = np.full(len(clean_data_labels), -1, dtype=np.intp)
                    encoded[labelled] = np.unique(
                        clean_data_labels[labelled], return_inverse=True
                    )[1]
                    clean_data_labels = encoded

        kwargs = self.get_params()
        kwargs.pop("prediction_data")
        _fit_constraints(kwargs, X.shape[0], finite_index)

        (
            self.labels_,
            self.probabilities_,
            self._single_linkage_tree,
            self._condensed_tree,
            self._min_spanning_tree,
            self._neighbors,
            self._core_distances,
            self._selected_clusters,
        ) = fast_hdbscan(
            clean_data,
            clean_data_labels,
            return_trees=True,
            return_selected_clusters=True,
            sample_weights=sample_weight,
            **kwargs,
        )

        self._condensed_tree = to_numpy_rec_array(self._condensed_tree)
        self._mst_labels = self.labels_

        self._all_finite = finite_index is None
        if not self._all_finite:
            internal_to_raw = dict(enumerate(finite_index))
            self._condensed_tree = remap_condensed_tree(
                self._condensed_tree, internal_to_raw, outliers
            )
            self._single_linkage_tree = remap_single_linkage_tree(
                self._single_linkage_tree, internal_to_raw, outliers
            )
            self._selected_clusters = self._selected_clusters + len(outliers)
            self.labels_ = _restore_rows(self.labels_, finite_index, len(X), -1)
            self.probabilities_ = _restore_rows(
                self.probabilities_, finite_index, len(X), 0
            )

        self._finite_index = finite_index
        self._fit_with_sample_weight = sample_weight is not None
        self.prediction_data_ = None
        if self.prediction_data:
            self.generate_prediction_data()

        return self

    def generate_prediction_data(self):
        """Build the data ``approximate_predict`` and
        ``approximate_predict_scores`` need, for a model fit without
        ``prediction_data=True``.
        """
        check_is_fitted(
            self,
            "_condensed_tree",
            msg="You first need to fit the HDBSCAN model before generating prediction data",
        )
        if self.metric != "euclidean":
            raise NotImplementedError(
                "Prediction data is only supported for metric='euclidean'. Got: %r"
                % self.metric
            )
        if self._fit_with_sample_weight:
            raise NotImplementedError(
                "Prediction data is not supported for models fit with sample_weight."
            )
        if self._finite_index is None:
            data, raw_index = self._raw_data, np.arange(self._raw_data.shape[0])
        else:
            data, raw_index = self._raw_data[self._finite_index], self._finite_index
        self.prediction_data_ = PredictionData(
            data,
            raw_index,
            # A singleton has no placement tree, even after restoring noise rows.
            self._condensed_tree if len(data) > 1 else self._condensed_tree[:0],
            self._selected_clusters,
            self._core_distances,
            self.min_cluster_size if self.min_samples is None else self.min_samples,
            self.cluster_selection_epsilon,
            [
                self._raw_data[indices]
                for indices in cluster_exemplar_indices(
                    self._condensed_tree, self._selected_clusters, len(self.labels_)
                )
            ],
        )

    def dbscan_clustering(self, epsilon):
        check_is_fitted(
            self,
            "_single_linkage_tree",
            msg="You first need to fit the HDBSCAN model before picking a DBSCAN clustering",
        )
        return get_cluster_labelling_at_cut(
            self._single_linkage_tree,
            epsilon,
            self.min_samples if self.min_samples is not None else self.min_cluster_size,
        )

    @property
    def condensed_tree_(self):
        check_is_fitted(
            self,
            "_condensed_tree",
            msg="You first need to fit the HDBSCAN model before accessing the condensed tree",
        )
        if self._condensed_tree is not None:
            return CondensedTree(
                self._condensed_tree,
                self.labels_,
                selected_clusters=getattr(self, "_selected_clusters", None),
            )
        else:
            raise AttributeError(
                "No condensed tree was generated; try running fit first."
            )

    @property
    def single_linkage_tree_(self):
        check_is_fitted(
            self,
            "_single_linkage_tree",
            msg="You first need to fit the HDBSCAN model before accessing the single linkage tree",
        )
        if self._single_linkage_tree is not None:
            return SingleLinkageTree(self._single_linkage_tree)
        else:
            raise AttributeError(
                "No single linkage tree was generated; try running fit first."
            )

    @property
    def minimum_spanning_tree_(self):
        check_is_fitted(
            self,
            "_min_spanning_tree",
            msg="You first need to fit the HDBSCAN model before accessing the minimum spanning tree",
        )
        if self._min_spanning_tree is not None:
            if self._raw_data is not None:
                return MinimumSpanningTree(
                    self._min_spanning_tree, self._raw_data, self._finite_index
                )
            else:
                warn(
                    "No raw data is available; this may be due to using"
                    " a precomputed metric matrix. No minimum spanning"
                    " tree will be provided without raw data."
                )
                return None
        else:
            raise AttributeError(
                "No minimum spanning tree was generated; try running fit first."
            )

    @property
    def outlier_scores_(self):
        check_is_fitted(
            self,
            "_condensed_tree",
            msg="You first need to fit the HDBSCAN model before accessing the outlier scores",
        )
        tree = self._condensed_tree
        return glosh_outlier_scores(
            np.ascontiguousarray(tree["parent"]),
            np.ascontiguousarray(tree["child"]),
            np.ascontiguousarray(tree["lambda_val"]),
            len(self.labels_),
        )
      
    @property
    def relative_validity_(self):
        check_is_fitted(
            self,
            "_min_spanning_tree",
            msg="You first need to fit the HDBSCAN model before accessing the relative validity",
        )
        return relative_validity(
            self._min_spanning_tree, self._mst_labels, n_samples=len(self.labels_)
        )

    @property
    def exemplars_(self):
        check_is_fitted(
            self,
            "_condensed_tree",
            msg="You first need to fit the HDBSCAN model before accessing the exemplars",
        )
        if self._raw_data is None:
            raise AttributeError("Exemplars need vector data, not metric='precomputed'.")
        exemplar_indices = cluster_exemplar_indices(
            self._condensed_tree, self._selected_clusters, len(self.labels_)
        )
        # cluster_selection_epsilon can leave part of a selected cluster, or all
        # of it, as noise.
        labeled_cluster_count = self.labels_.max() + 1
        return [
            self._raw_data[indices[self.labels_[indices] == label]]
            for label, indices in enumerate(exemplar_indices[:labeled_cluster_count])
        ]

    def _cluster_members(self, cluster_id):
        check_is_fitted(
            self,
            "labels_",
            msg="You first need to fit the HDBSCAN model before asking for a cluster's representative",
        )
        if self._raw_data is None:
            raise AttributeError(
                "Cluster representatives need vector data, not metric='precomputed'."
            )
        if cluster_id == -1:
            raise ValueError("Cluster -1 is noise and has no representative point.")
        if not 0 <= cluster_id <= self.labels_.max():
            raise ValueError(
                f"There is no cluster {cluster_id}; labels go from 0 to {self.labels_.max()}."
            )
        mask = self.labels_ == cluster_id
        return self._raw_data[mask], self.probabilities_[mask]

    def weighted_cluster_centroid(self, cluster_id):
        """Average of a cluster's points weighted by membership strength.

        Assumes a euclidean metric, as in ``hdbscan``; use
        ``weighted_cluster_medoid`` for other metrics.
        """
        cluster_data, strengths = self._cluster_members(cluster_id)
        return np.average(cluster_data, weights=strengths, axis=0)

    def weighted_cluster_medoid(self, cluster_id):
        """Cluster point with the smallest strength-weighted distance to the rest.

        Builds the cluster's full distance matrix with scikit-learn, as in
        ``hdbscan``, so it needs memory quadratic in the cluster size and a
        metric scikit-learn supports.
        """
        if not (callable(self.metric) or self.metric in SKLEARN_METRICS):
            raise NotImplementedError(
                f"weighted_cluster_medoid needs a metric scikit-learn knows; "
                f"{self.metric!r} is not one. Use weighted_cluster_centroid instead."
            )
        cluster_data, strengths = self._cluster_members(cluster_id)
        distances = pairwise_distances(
            cluster_data, metric=self.metric, **(self.metric_kwds or {})
        )
        return cluster_data[np.argmin((distances * strengths).sum(axis=1))]


class PLSCAN(ClusterMixin, BaseEstimator):
    """Perform PLSCAN clustering for automated multi-resolution cluster analysis.

    PLSCAN automatically discovers meaningful clustering resolutions from data
    by analysing the persistence landscape of the HDBSCAN cluster hierarchy.
    It produces multiple *cluster layers*, each representing the data at a
    different resolution, and selects the most persistent layer as the primary
    labelling.

    Dense rows containing NaN or infinity are excluded from clustering.
    Every layer restores those rows with label -1 and zero strength. Supply
    weights and constraints in the original row order.

    See `Persistent Multiscale Density-based Clustering <https://arxiv.org/abs/2512.16558>`_ for algorithmic details.

    Parameters
    ----------
    min_samples : int, default=5
        The number of samples in a neighbourhood for a point to be considered
        a core point.  This controls the level of smoothing applied to the
        density estimate.

    max_layers : int, default=10
        Maximum number of layers to return. A single slot returns the most
        persistent cut. With more slots the base layer is also retained.

    persistence_measure : {"size", "weighted"}, default="size"
        How to score a cut through the hierarchy. ``"size"`` sums the lifetimes
        of its active clusters in minimum-cluster-size units. ``"weighted"``
        multiplies each lifetime by its split weight before summing, as in
        the earlier density-weighted scoring rule. This choice is independent
        of the ``sample_weight`` argument to fit.

    base_min_cluster_size : int, default=5
        The minimum cluster size used when constructing the initial condensed
        tree. With sample weights, size is the sum of weights in a cluster.

    base_n_clusters : int or None, default=None
        If set, PLSCAN searches for a minimum size that yields approximately
        this many clusters. Weighted searches consider fractional split masses.
        When ``None``, ``base_min_cluster_size`` is used directly.

    layer_similarity_threshold : float, default=0.2
        Minimum dissimilarity between selected resolution layers.  Lower
        values produce more diverse layers; higher values allow more similar
        layers to coexist.

    reproducible : bool, default=False
        If ``True``, use a fixed seed when building an approximate KNN graph
        with pynndescent. Exact Euclidean MSTs are deterministic in both modes.

    metric : str, default='euclidean'
        The distance metric to use. ``'euclidean'`` supports both exact
        and approximate MSTs. ``'precomputed'`` expects a sparse distance graph
        as input.  Any other metric supported by ``pynndescent`` may be
        used, but requires ``pynndescent`` to be installed.

    algorithm : str, default='boruvka'
        ``'boruvka'``, ``'auto'``, ``'kruskal'``, ``'boruvka_sesqui'``, ``'wspd'``
        or ``'boruvka_nndescent'``. The last option uses approximate
        PyNNDescent graph search on dense, unweighted features.
        ``'auto'`` chooses point or leaf Borůvka through 30 dimensions.
        On dense unweighted Euclidean inputs with at least 100,000 rows,
        6–30 features, ``5 <= min_samples <= 16`` and no custom metric
        arguments, it may select approximate ``'boruvka_nndescent'``
        when installed. Higher dimensions, other metrics and explicit
        ``knn_k`` values follow the default dispatch.
        The experimental leaf-query and WSPD backends require dense Euclidean
        data and ``knn_k=None``. WSPD requires unweighted input.
        ``'kruskal'`` is required for both forms of cannot-link constraints.

    knn_k : int or None, default=None
        Number of nearest neighbours to compute when building the MST.
        When ``None``, a suitable default is chosen automatically.

    cannot_link : scipy sparse matrix or None, default=None
        Nonzero entries of this square matrix forbid the corresponding
        input rows from sharing a cluster. Supply constraints in original
        row order, including rows with non-finite features.

    validate_cannot_link : bool, default=True
        Whether to symmetrize ``cannot_link`` before clustering. If false,
        supply a symmetric CSR matrix.

    cannot_link_groups : array-like of int or None, default=None
        Rows with the same non-negative group id cannot share a cluster.
        Use -1 for unconstrained rows. Mutually exclusive with ``cannot_link``.

    metric_kwds : dict or None, default=None
        Additional keyword arguments to pass to the distance metric.

    verbose : bool, default=False
        If ``True``, print progress messages during fitting.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster labels for each point in the dataset.  Noisy samples are
        given the label -1.  Corresponds to the layer with the highest
        persistence score.

    membership_strengths_ : ndarray of shape (n_samples,)
        Cluster membership strength for each sample in ``labels_``.

    cluster_layers_ : list of ndarray
        List of label arrays, one per discovered resolution layer, sorted
        by number of clusters in descending order.

    membership_strength_layers_ : list of ndarray
        Membership strengths corresponding to each entry in
        ``cluster_layers_``.

    layer_persistence_scores_ : list of float
        Persistence score for each layer.  The layer with the highest score
        is used as the primary labelling.

    best_layer_index_ : int
        Index of the selected layer in ``cluster_layers_``. Ties in the
        persistence trace favor the smallest threshold.

    min_cluster_sizes_ : ndarray
        Sorted birth and death thresholds of the non-root clusters.

    total_persistence_ : ndarray
        Total persistence values across the ``min_cluster_size`` range.

    cluster_tree_ : dict
        Hierarchical tree relating clusters across layers.  Keys are
        ``(layer, cluster_id)`` tuples representing parent clusters; values
        are lists of ``(layer, cluster_id)`` child tuples.

    Examples
    --------
    >>> import fast_hdbscan
    >>> from sklearn.datasets import make_blobs
    >>> data, _ = make_blobs(1000, random_state=42)
    >>> clusterer = fast_hdbscan.PLSCAN()
    >>> labels = clusterer.fit_predict(data)
    >>> labels is clusterer.cluster_layers_[clusterer.best_layer_index_]
    True

    References
    ----------
    .. [1] Daniël Bot, Leland McInnes, Jan Aerts (2025). "Persistent Multiscale Density-based Clustering."
       arXiv:2512.16558.
    """

    def __init__(
        self,
        *,
        min_samples: int = 5,
        max_layers: int = 10,
        persistence_measure: str = "size",
        base_min_cluster_size: int = 5,
        base_n_clusters: Optional[int] = None,
        layer_similarity_threshold: float = 0.2,
        reproducible: bool = False,
        metric: str = "euclidean",
        algorithm: str = "boruvka",
        knn_k: Optional[int] = None,
        cannot_link=None,
        validate_cannot_link: bool = True,
        cannot_link_groups=None,
        metric_kwds: Optional[dict] = None,
        verbose=False,
    ):
        self.min_samples = min_samples
        self.max_layers = max_layers
        self.persistence_measure = persistence_measure
        self.base_min_cluster_size = base_min_cluster_size
        self.base_n_clusters = base_n_clusters
        self.layer_similarity_threshold = layer_similarity_threshold
        self.reproducible = reproducible
        self.metric = metric
        self.algorithm = algorithm
        self.knn_k = knn_k
        self.cannot_link = cannot_link
        self.validate_cannot_link = validate_cannot_link
        self.cannot_link_groups = cannot_link_groups
        self.metric_kwds = metric_kwds
        self.verbose = verbose

        self._validate_params()

    def _validate_params(self):
        if (
            not np.issubdtype(type(self.min_samples), np.integer)
        ) or self.min_samples <= 0:
            raise ValueError("Min samples must be a positive integer!")

        if (
            not np.issubdtype(type(self.max_layers), np.integer)
        ) or self.max_layers <= 0:
            raise ValueError("Max layers must be a positive integer!")

        if self.persistence_measure not in ("size", "weighted"):
            raise ValueError("persistence_measure must be 'size' or 'weighted'.")

        if (
            not np.issubdtype(type(self.base_min_cluster_size), np.integer)
        ) or self.base_min_cluster_size <= 0:
            raise ValueError("Base min cluster size must be a positive integer!")

        if self.base_n_clusters is not None:
            if (
                not np.issubdtype(type(self.base_n_clusters), np.integer)
            ) or self.base_n_clusters <= 0:
                raise ValueError("Base n clusters must be a positive integer!")

        _validate_mst_algorithm(self.algorithm, self.metric, self.knn_k)

        _validate_constraint_options(
            self.algorithm, self.cannot_link, self.cannot_link_groups
        )

    def fit_predict(self, X, y=None, sample_weight=None, **fit_params):
        """Fit the model and return cluster labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), or sparse graph
            Training data.  When ``metric='precomputed'``, ``X`` should be
            a sparse distance graph.

        y : ignored
            Not used, present for API consistency.

        sample_weight : array-like of shape (n_samples,) or None, default=None
            Weights for each sample.  Not supported with
            ``metric='precomputed'``.

        **fit_params : dict
            Additional fitting parameters (unused).

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Cluster labels for the layer with the highest persistence
            score.  Noisy samples are labelled -1.
        """
        # Parameters may have been changed with set_params since __init__
        self._validate_params()
        self._finite_index = None
        if self.metric == "precomputed":
            from .precomputed import validate_precomputed_sparse_graph

            validate_precomputed_sparse_graph(X)
            if sample_weight is not None:
                raise NotImplementedError(
                    "sample_weights is not supported with metric='precomputed'."
                )
            self._raw_data = None
            clean_data = X
        else:
            if self.metric != "euclidean":
                from .nndescent import _check_pynndescent_available

                _check_pynndescent_available()
            if issparse(X):
                raise ValueError(
                    "PLSCAN requires a dense feature matrix for metric=%r. "
                    "Sparse matrices are only supported with "
                    "metric='precomputed'." % self.metric
                )
            X = validate_data(self, X, accept_sparse=False, ensure_all_finite=False)
            self._raw_data = X
            clean_data, _, sample_weight, self._finite_index, _ = _finite_rows(
                X, sample_weight
            )

        kwargs = self.get_params()
        _fit_constraints(kwargs, X.shape[0], self._finite_index)

        (
            self.cluster_layers_,
            self.membership_strength_layers_,
            self.layer_persistence_scores_,
            self.min_cluster_sizes_,
            self.total_persistence_,
            self.best_layer_index_,
        ) = build_cluster_layers(
            clean_data,
            return_best_layer=True,
            sample_weights=sample_weight,
            **kwargs,
        )
        self.cluster_tree_ = build_layer_cluster_tree(self.cluster_layers_)
        if self._finite_index is not None:
            self.cluster_layers_ = [
                _restore_rows(layer, self._finite_index, len(X), -1)
                for layer in self.cluster_layers_
            ]
            self.membership_strength_layers_ = [
                _restore_rows(layer, self._finite_index, len(X), 0)
                for layer in self.membership_strength_layers_
            ]

        self.labels_ = self.cluster_layers_[self.best_layer_index_]
        self.membership_strengths_ = self.membership_strength_layers_[
            self.best_layer_index_
        ]

        return self.labels_

    def fit(self, X, y=None, sample_weight=None, **fit_params):
        """Fit the PLSCAN model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), or sparse graph
            Training data.  When ``metric='precomputed'``, ``X`` should be
            a sparse distance graph.

        y : ignored
            Not used, present for API consistency.

        sample_weight : array-like of shape (n_samples,) or None, default=None
            Weights for each sample.  Not supported with
            ``metric='precomputed'``.

        **fit_params : dict
            Additional fitting parameters (unused).

        Returns
        -------
        self : PLSCAN
            The fitted estimator.
        """
        _ = self.fit_predict(X, y=y, sample_weight=sample_weight, **fit_params)
        return self
