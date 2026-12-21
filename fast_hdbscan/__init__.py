from .hdbscan import HDBSCAN, fast_hdbscan, PLSCAN
from .branches import BranchDetector, find_branch_sub_clusters
from .prediction import (
    approximate_predict,
    approximate_predict_scores,
    all_points_membership_vectors,
)

__all__ = [
    "HDBSCAN",
    "fast_hdbscan",
    "PLSCAN",
    "BranchDetector",
    "find_branch_sub_clusters",
    "approximate_predict",
    "approximate_predict_scores",
    "all_points_membership_vectors",
]


def _compile_default_kernels():
    """Prepare only the common dense, low-dimensional HDBSCAN and PLSCAN path."""
    import numba as nb

    if nb.config.DISABLE_JIT:
        return

    import numpy as np
    from . import boruvka, boruvka_sesqui, cluster_trees, layer_clusters, mst_sort
    from .numba_kdtree import NumbaKDTreeType, _allocate_kdtree, _build_serial

    tree = NumbaKDTreeType
    distances = nb.float32[:, ::1]
    neighbors = nb.int32[:, ::1]
    _allocate_kdtree.compile((distances, nb.int64))
    _build_serial.compile((tree,))
    boruvka_sesqui._max_leaf_size.compile((tree,))
    boruvka_sesqui._short_leaf_query.compile((tree, nb.int64, nb.int64))
    boruvka._reserve_self.compile((distances, neighbors))
    boruvka._point_mst.compile(
        (tree, distances, neighbors, nb.float32[::1], nb.boolean, nb.int64)
    )

    # Keep first-fit costs down for both estimators, including tree extraction.
    mst_sort._serial_sort.compile((nb.float64[:, ::1],))
    ids = np.empty(0, np.int64)
    values = np.empty(0, np.float32)
    condensed = cluster_trees.CondensedTree(ids, ids, values, values)
    cluster_trees.cluster_tree_from_condensed_tree.compile((nb.typeof(condensed),))
    layer_clusters.select_diverse_peaks.compile(
        (nb.int64[::1],) + (nb.float32[::1],) * 4 + (nb.float64, nb.int64)
    )


_compile_default_kernels()
