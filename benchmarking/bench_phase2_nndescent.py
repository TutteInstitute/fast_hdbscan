"""Compare feature-to-MST time and accuracy for leaf and ANN Boruvka.

Run from the checkout with the nndescent extra installed. For a historical
reference, export that package as "phase2" on PYTHONPATH, for example:

    mkdir -p /tmp/reference/phase2
    git archive e88f468 fast_hdbscan | tar -xf - -C /tmp/reference/phase2 --strip-components 1
    PYTHONPATH=/tmp/reference python -m benchmarking.bench_phase2_nndescent \\
        --historical --output paired.csv

Without --historical the leaf backend comes from the current checkout.
Only the two compute_minimum_spanning_tree calls are timed. Both build a
fresh index, compute neighbors and core distances, and return the MST.
"""

import argparse
import csv
import platform
from time import perf_counter_ns

import numba
import numpy as np
import pynndescent
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

from benchmarking.bench_boruvka import dataset
from fast_hdbscan.hdbscan import (
    clusters_from_spanning_tree,
    compute_minimum_spanning_tree,
)


def check_tree(edges, n):
    assert edges.shape == (n - 1, 3) and np.isfinite(edges).all()
    u, v = edges[:, :2].astype(np.intp).T
    graph = csr_matrix((np.ones(n - 1, np.uint8), (u, v)), shape=(n, n))
    assert connected_components(graph, directed=False)[0] == 1


def reweighted_error(x, reference, edges):
    """Evaluate the ANN topology using exact cores and Euclidean distances."""
    total = 0.0
    exact, _, core = reference
    for start in range(0, len(edges), 65536):
        u, v = edges[start : start + 65536, :2].astype(np.intp).T
        raw = np.linalg.norm(x[u].astype(np.float64) - x[v], axis=1)
        total += np.maximum(raw, np.maximum(core[u], core[v])).sum()
    return 100 * (total / exact[:, 2].sum() - 1)


def neighbor_recall(ids, near):
    # Bound the temporary comparison array even at millions of points.
    size = max(1, 8_000_000 // (ids.shape[1] * near.shape[1]))
    hits = 0
    for i in range(0, len(ids), size):
        matched = ids[i : i + size, :, None] == near[i : i + size, None, :]
        hits += np.count_nonzero(matched.any(axis=2))
    return 100 * hits / ids.size


def quality(reference, candidate):
    e, ids, core = reference
    a, near, approx = candidate
    check_tree(e, len(core))
    check_tree(a, len(core))
    labels, other = [
        clusters_from_spanning_tree(tree, min_cluster_size=15)[0] for tree in (e, a)
    ]
    return dict(
        weight_error_pct=100 * (a[:, 2].sum() / e[:, 2].sum() - 1),
        largest_edge_error_pct=100 * (a[:, 2].max() / e[:, 2].max() - 1),
        core_match_pct=100 * np.isclose(core, approx, rtol=1e-5).mean(),
        neighbor_recall_pct=neighbor_recall(ids, near),
        ari=adjusted_rand_score(labels, other),
        noise_change_pct=100 * np.mean((labels == -1) != (other == -1)),
        exact_clusters=int(labels.max()) + 1,
        ann_clusters=int(other.max()) + 1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-samples", type=int, default=9)
    parser.add_argument("--knn-k", type=int)
    parser.add_argument("--dimensions", type=int, nargs="+", default=list(range(3, 21)))
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["normal", "blobs", "noisy"],
        default=["normal", "blobs", "noisy"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    if args.historical:
        from phase2.hdbscan import compute_minimum_spanning_tree as leaf
    else:
        leaf = compute_minimum_spanning_tree

    def kd(x):
        return leaf(
            x,
            min_samples=args.min_samples,
            algorithm="boruvka_sesqui",
            reproducible=True,
        )

    def ann(x):
        return compute_minimum_spanning_tree(
            x,
            min_samples=args.min_samples,
            algorithm="boruvka_nndescent",
            reproducible=True,
            knn_k=args.knn_k,
        )

    print(
        platform.platform(),
        "Python",
        platform.python_version(),
        "NumPy",
        np.__version__,
        "Numba",
        numba.__version__,
        numba.threading_layer(),
        "PyNNDescent",
        pynndescent.__version__,
        leaf.__module__,
        vars(args),
        flush=True,
    )
    calls = {"kd_ms": kd, "ann_ms": ann}
    rng = np.random.default_rng(717)
    # Warm at full size for each of the distinct tree types and query modes.
    for dim in sorted(
        set([min(args.dimensions), max(args.dimensions)])
        | (set(args.dimensions) & {4, 5, 6})
    ):
        x = dataset("normal", args.n, dim, 41)
        kd(x)
        ann(x)
    # Normal data may need no cross-component search at all. Force
    # compilation of the other path before timing the first blob case.
    ann(dataset("blobs", args.n, max(args.dimensions), 41))

    with open(args.output, "w", newline="") as out:
        writer = None
        for dim in args.dimensions:
            for kind in args.datasets:
                ratios = []
                for seed in args.seeds:
                    x = dataset(kind, args.n, dim, seed)
                    first, second = rng.permutation(list(calls))
                    runs = []
                    results = {}
                    for repeat in range(args.repeats):
                        row = dict(
                            n=args.n,
                            dim=dim,
                            kind=kind,
                            min_samples=args.min_samples,
                            knn_k=args.knn_k or "auto",
                            threads=args.threads,
                            seed=seed,
                            repeat=repeat,
                        )
                        for name in (first, second):
                            start = perf_counter_ns()
                            result = calls[name](x)
                            row[name] = (perf_counter_ns() - start) / 1e6
                            results[name] = result
                        ratios.append(row["kd_ms"] / row["ann_ms"])
                        runs.append(row)
                        first, second = second, first
                    metrics = quality(results["kd_ms"], results["ann_ms"])
                    metrics["reweighted_error_pct"] = reweighted_error(
                        x, results["kd_ms"], results["ann_ms"][0]
                    )
                    for row in runs:
                        row.update(metrics)
                        if writer is None:
                            writer = csv.DictWriter(out, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    out.flush()
                print(
                    f"{dim:2}D {kind:6} median paired KD/ANN {np.median(ratios):.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
