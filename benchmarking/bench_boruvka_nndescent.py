"""Compare MST stages on one PyNNDescent index of separated Euclidean blobs.

    python -m benchmarking.bench_boruvka_nndescent --connect --exact

--connect runs PyNNDescent's all-component-pairs routine (quadratic in
component count). --exact runs dense Prim streamed one row at a time
(quadratic in sample count). Both use the same ANN cores as Boruvka.
"""

import argparse
import time
from unittest.mock import patch

import numba
import numpy as np
from pynndescent import graph_utils
from pynndescent.distances import euclidean
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs

from fast_hdbscan.boruvka_nndescent import _boruvka, _repair_rows
from fast_hdbscan.kruskal import _resolve_cl_params, kruskal_mst_from_csr
from fast_hdbscan.nndescent import (
    _knn_graph_to_sparse,
    _kruskal_mst_from_knn,
    build_knn_graph,
)


def _median(run, repeats):
    run()  # compile and warm caches
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = run()
        times.append(time.perf_counter() - start)
    return result, 1000 * np.median(times)


def _prim(x, core):
    x = x.astype(np.float64)
    edges = np.empty((len(x) - 1, 3))
    costs = np.full(len(x), np.inf)
    parent = np.zeros(len(x), dtype=np.intp)
    i = 0
    for row in edges:
        costs[i] = -np.inf
        distances = cdist(x[i : i + 1], x)[0]
        weights = np.maximum(distances, np.maximum(core[i], core))
        parent[weights < costs] = i
        np.minimum(costs, weights, out=costs)
        i = np.argmin(np.where(costs >= 0, costs, np.inf))
        row[:] = parent[i], i, costs[i]
    return edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--features", type=int, default=48)
    parser.add_argument("--centers", type=int, default=50)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--connect", action="store_true")
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    n = args.samples
    if not 1 <= args.min_samples <= args.k < n or args.repeats < 1:
        parser.error("require 1 <= min-samples <= k < samples and repeats >= 1")
    x, _ = make_blobs(n, n_features=args.features, centers=args.centers, random_state=3)
    x = x.astype(np.float32)
    (index, ids, d), ms = _median(
        lambda: build_knn_graph(x, args.k, random_state=0), args.repeats
    )
    print(f"{numba.get_num_threads()} Numba threads, index build {ms:.2f} ms")
    _repair_rows(index._raw_data, euclidean, ids, d)
    core = np.zeros(n) if args.min_samples == 1 else d[:, args.min_samples - 1].copy()
    cl = _resolve_cl_params(n)
    (forest, count, labels), ms = _median(
        lambda: _kruskal_mst_from_knn(ids, d, core, n, cl), args.repeats
    )
    print(f"kNN Kruskal {ms:.2f} ms, {count} components, {len(forest)} finite edges")

    def report(method, edges, ms):
        assert len(edges) == n - 1 and np.isfinite(edges).all()
        u, v = edges[:, :2].astype(np.intp).T
        cross = edges[labels[u] != labels[v], 2]
        print(
            f"{method} {ms:.2f} ms, weight {edges[:, 2].sum():.5f}, "
            f"{len(cross)} cross-component edges weighing {cross.sum():.5f}"
        )

    edges, ms = _median(lambda: _boruvka(index, ids, d, core, euclidean), args.repeats)
    report("ANN Boruvka", edges, ms)
    if args.exact:
        start = time.perf_counter()
        exact = _prim(x, core)
        report("Dense Prim", exact, 1000 * (time.perf_counter() - start))
    if args.connect and count > 1:
        # prepare() permutes index rows. Run this baseline last. Give it
        # the CSR and prepared index for free, and reuse its compiled
        # closure across trials. One job uses the index's shared scratch.
        graph = _knn_graph_to_sparse(ids, d, n)
        index.prepare()
        search = graph_utils.create_component_search(index)
        sample = min(10, int(np.unique(labels, return_counts=True)[1].min()))

        initial_state = index.rng_state.copy()

        def connect():
            index.rng_state[:] = initial_state
            joined = graph_utils.connect_graph(
                graph, index, search_size=sample, n_jobs=1
            )
            return kruskal_mst_from_csr(
                joined.data, joined.indices, joined.indptr, core
            )[2]

        with patch.object(graph_utils, "create_component_search", return_value=search):
            connected, ms = _median(connect, args.repeats)
        report("graph_utils + CSR Kruskal", connected, ms)


if __name__ == "__main__":
    main()
