"""Regression checks for the JIT boundary, independent of machine speed."""

import os
from pathlib import Path
import subprocess
import sys

import numba
import pytest


def _check_compilation():
    import numpy as np
    from fast_hdbscan import HDBSCAN, PLSCAN
    from fast_hdbscan import boruvka as mst
    from fast_hdbscan import boruvka_sesqui as leaf
    from fast_hdbscan import cluster_trees, layer_clusters, mst_sort, numba_kdtree

    common = (
        numba_kdtree._allocate_kdtree,
        numba_kdtree._build_serial,
        leaf._short_leaf_query,
        mst._point_mst,
        mst_sort._serial_sort,
        cluster_trees.cluster_tree_from_condensed_tree,
        layer_clusters.select_diverse_peaks,
    )
    deferred = (
        leaf._general_leaf_query,
        mst._projected_mst,
        mst._batched_mst,
        mst._leaf_mst,
        mst._component_projections,
        mst._search_batches,
        mst._search_leaves,
        mst.sample_weight_core_distance,
        mst._retry_weighted_cores,
        numba_kdtree.parallel_tree_query,
        numba_kdtree._packed_self_query,
        numba_kdtree._blocked_self_query,
    )
    prepared = [tuple(fn.signatures) for fn in common]
    for fn, signatures in zip(common, prepared):
        assert signatures, fn
    for fn in deferred:
        assert not fn.signatures, fn

    rng = np.random.default_rng(42)
    for dim, estimator in [
        (2, HDBSCAN()),
        (2, PLSCAN()),
        (3, HDBSCAN(min_samples=np.int32(15))),
    ]:
        estimator.fit(rng.normal(size=(1000, dim)).astype(np.float32))
        for fn, signatures in zip(common, prepared):
            assert tuple(fn.signatures) == signatures, fn
        for fn in deferred:
            assert not fn.signatures, fn

    if numba.version_info[:2] <= (0, 56):
        # Loading cached kernels can hide a disagreement between the
        # distance reductions in different searches on the first import.
        rng = np.random.default_rng(9)
        x = np.repeat(rng.normal(size=(8, 10)) * 10, 64, axis=0)
        x = (x + rng.normal(size=x.shape)).astype(np.float32)
        tree = numba_kdtree.build_kdtree(x, leaf_size=40)
        blocked, _ = numba_kdtree._blocked_self_query(tree, 6, False)
        direct, _ = numba_kdtree.parallel_tree_query(tree, tree.data, 6, True)
        np.testing.assert_array_equal(blocked, direct)
        for algorithm in ("boruvka", "boruvka_sesqui"):
            model = HDBSCAN(min_samples=5, algorithm=algorithm).fit(x)
            assert len(model._min_spanning_tree) == len(x) - 1
            assert np.isfinite(model._min_spanning_tree).all()


@pytest.mark.skipif(numba.config.DISABLE_JIT, reason="requires Numba dispatchers")
def test_cold_import_and_first_fit(tmp_path):
    # Other tests compile alternate strategies at collection time. Use an
    # empty cache as loading a cached parent can hide its dependencies.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from fast_hdbscan.tests.test_cold_start import _check_compilation\n"
            "_check_compilation()",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path)),
        check=True,
    )
