"""Time exact Euclidean MSTs and full fits on paired inputs.

Run this file twice, with separate NUMBA_CACHE_DIRs. For example, from the
project root with a copy of the main checkout in ../main:

    python benchmarking/bench_boruvka.py --source ../main --save refs --output main.json
    python benchmarking/bench_boruvka.py --check refs --output phase1.json

To compare point and leaf searches in this checkout, run with --save refs
and then --algorithm boruvka_sesqui --check refs, using different output paths.
Use --algorithm wspd for MemoGFK. Start with --dimensions 2 3 --n 10000
--min-samples 5 as the number of pairs can grow quickly with dimension.
Use --native to include quitefastmst >= 0.9.1 on one thread.
The optional native comparison uses M=k, so it also produces neighbor data.
Use --knn to time the initial neighbor pass separately on a prebuilt tree.
Both checkouts use the same tree geometry for that comparison. It includes
any extra neighbors retained to accelerate later Boruvka rounds.
To override the default cases, e.g. for higher dimensions, use
--n 50000 --dimensions 10 15 20 --min-samples 5 30 64 --knn
--datasets normal blobs noisy.
"""

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numba
import numpy as np
import sklearn
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score


CASES = (
    ("normal", 2, 1),
    ("normal", 2, 9),
    ("blobs", 2, 9),
    ("normal", 3, 5),
    ("normal", 5, 9),
    ("blobs", 5, 9),
    ("normal", 5, 30),
    ("normal", 10, 9),
)


def dataset(kind, n, dim, seed):
    if kind in ("blobs", "noisy"):
        x, _ = make_blobs(
            n_samples=n, n_features=dim, centers=12, cluster_std=0.5, random_state=seed
        )
        if kind == "noisy":
            x[: n // 20] = np.random.default_rng(seed + 70).uniform(
                -10, 10, size=(n // 20, dim)
            )
    else:
        x = np.random.default_rng(seed).standard_normal((n, dim))
    return x.astype(np.float32)


def measure(calls, repeats, seed):
    # Warm each path, then interleave the timed runs. Do validation separately.
    for call in calls.values():
        call()
    times = {name: [] for name in calls}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        for name in rng.permutation(list(calls)).tolist():
            start = perf_counter_ns()
            result = calls[name]()
            times[name].append((perf_counter_ns() - start) / 1e6)
            del result
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--algorithm", choices=["boruvka", "boruvka_sesqui", "wspd"], default="boruvka"
    )
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--knn", action="store_true")
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 3, 5])
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["normal", "blobs", "noisy"],
        help="Datasets for --min-samples. Noisy replaces 5%% of blob rows with uniform noise.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        nargs="+",
        help="Run these k values on Gaussian and blob inputs in each dimension",
    )
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--save", type=Path)
    refs.add_argument("--check", type=Path)
    args = parser.parse_args()

    if not (args.source / "fast_hdbscan" / "hdbscan.py").is_file():
        parser.error("--source must point to a fast_hdbscan source tree")
    cases = [case for case in CASES if case[1] in args.dimensions]
    if args.min_samples:
        if any(dim < 1 or dim > 30 for dim in args.dimensions):
            parser.error("exact Euclidean benchmarks require dimensions from 1 to 30")
        cases = [
            (kind, dim, k)
            for dim in args.dimensions
            for kind in args.datasets or ("normal", "blobs")
            for k in args.min_samples
        ]
    elif args.datasets:
        parser.error("--datasets requires --min-samples")
    if not cases:
        parser.error("no benchmark cases match --dimensions")
    if any(k < 1 or k >= args.n for _, _, k in cases):
        parser.error("min_samples must be positive and smaller than --n")
    if args.native and any(dim < 2 or dim > 20 for _, dim, _ in cases):
        parser.error("the native KD-tree benchmark supports 2 to 20 dimensions")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(args.source.resolve()))
    from fast_hdbscan import HDBSCAN
    from fast_hdbscan import boruvka
    from fast_hdbscan.hdbscan import compute_minimum_spanning_tree
    from fast_hdbscan.numba_kdtree import build_kdtree, parallel_tree_query

    metadata = dict(
        source=str(args.source.resolve()),
        algorithm=args.algorithm,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        numba=numba.__version__,
        unit="ms",
        min_cluster_size=15,
    )
    if args.native:
        import quitefastmst

        quitefastmst.omp_set_num_threads(1)
        metadata["quitefastmst"] = quitefastmst.__version__
        metadata["native_algorithm"] = (
            "single_kd_tree" if args.algorithm == "boruvka" else "sesqui_kd_tree"
        )
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.seeds:
        for kind, dim, k in cases:
            x = dataset(kind, args.n, dim, seed)
            for threads in args.threads:
                numba.set_num_threads(threads)
                metadata["threading_layer"] = numba.threading_layer()
                name = f"{kind}-{args.n}-{dim}d-k{k}-t{threads}-s{seed}"
                calls = {
                    "mst": lambda: compute_minimum_spanning_tree(
                        x, min_samples=k, algorithm=args.algorithm
                    ),
                    "fit": lambda: HDBSCAN(
                        min_samples=k, min_cluster_size=15, algorithm=args.algorithm
                    ).fit(x),
                }
                if args.knn:
                    leaf_query = args.algorithm in ("boruvka_sesqui", "wspd") and hasattr(
                        boruvka, "_leaf_self_query"
                    )
                    if leaf_query and hasattr(boruvka, "_build_sesqui_tree"):
                        tree = boruvka._build_sesqui_tree(x, k)
                    else:
                        leaf_size = 10 if dim <= 3 else 20 if dim <= 5 else 40
                        tree = build_kdtree(x, leaf_size=leaf_size)
                    if hasattr(boruvka, "_query_neighbors"):
                        width = (
                            k + 1
                            if args.algorithm == "wspd"
                            else min(args.n, boruvka._query_width(k, dim))
                        )
                        if leaf_query:
                            calls["knn"] = lambda: boruvka._query_neighbors(
                                tree, width, True
                            )
                        else:
                            calls["knn"] = lambda: boruvka._query_neighbors(tree, width)
                    else:
                        width = k + 1
                        calls["knn"] = lambda: parallel_tree_query(
                            tree, tree.data, k=width, output_rdist=True
                        )
                if args.native and threads == 1:
                    calls["native"] = lambda: quitefastmst.mst_euclid(
                        x, M=k, algorithm=metadata["native_algorithm"]
                    )
                times = measure(calls, args.repeats, seed)
                row = dict(
                    name=name,
                    kind=kind,
                    n=args.n,
                    dim=dim,
                    k=k,
                    threads=threads,
                    seed=seed,
                    times=times,
                )
                if args.knn:
                    row["retained_neighbors"] = width - 1
                    if leaf_query and dim <= 5 and width <= boruvka._SELF_QUERY_WIDTH:
                        row["knn_algorithm"] = (
                            "adaptive_leaf_kd_tree"
                            if hasattr(tree, "leaves")
                            else "leaf_kd_tree"
                        )
                    elif hasattr(boruvka, "_self_query_mode"):
                        mode = boruvka._self_query_mode(tree, width)
                        row["knn_algorithm"] = {
                            boruvka._PACKED_QUERY: "kd_tree",
                            boruvka._PRUNED_QUERY: "pruned_blocks",
                        }.get(mode, "symmetric_blocks")
                    else:
                        blocked = getattr(boruvka, "_prefer_blocked_query", None)
                        row["knn_algorithm"] = (
                            "blocked" if blocked and blocked(tree, width) else "kd_tree"
                        )
                model = calls["fit"]()
                weights = np.sort(model._min_spanning_tree[:, 2])
                cores = model._core_distances
                labels = model.labels_
                assert weights.shape == (args.n - 1,) and np.isfinite(weights).all()
                if args.save:
                    np.savez(
                        args.save / name,
                        weights=weights,
                        cores=cores,
                        labels=labels,
                        neighbors=model._neighbors,
                    )
                if args.check:
                    with np.load(args.check / (name + ".npz")) as ref:
                        np.testing.assert_allclose(weights, ref["weights"], rtol=1e-5)
                        np.testing.assert_allclose(cores, ref["cores"], rtol=1e-5)
                        row["weights_identical"] = np.array_equal(
                            weights, ref["weights"]
                        )
                        row["cores_identical"] = np.array_equal(cores, ref["cores"])
                        if "neighbors" in ref:
                            row["neighbors_identical"] = np.array_equal(
                                model._neighbors, ref["neighbors"]
                            )
                        row["ari"] = adjusted_rand_score(ref["labels"], labels)
                        row["noise_changes"] = int(
                            np.count_nonzero((labels == -1) != (ref["labels"] == -1))
                        )
                if "native" in calls:
                    w, _, distances, _ = calls["native"]()
                    np.testing.assert_allclose(weights, np.sort(w), rtol=1e-5)
                    if k > 1:
                        np.testing.assert_allclose(cores, distances[:, -1], rtol=1e-5)
                results.append(row)
                print(
                    name,
                    {key: round(float(np.median(v)), 2) for key, v in times.items()},
                    flush=True,
                )
                args.output.write_text(
                    json.dumps(dict(metadata=metadata, results=results), indent=2)
                    + "\n"
                )


if __name__ == "__main__":
    main()
