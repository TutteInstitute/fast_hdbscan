"""Measure a single warmed ANN backend in a fresh process, including its index.

Run this file from each checkout with that checkout first on PYTHONPATH.
Use one process per case for comparable peak RSS. For example:

    PYTHONPATH=. python benchmarking/bench_nndescent_scale.py --n 1000000 --dim 10

Use --reference leaf for a full comparison or --reference phase2 with the
historical checkout on PYTHONPATH as described in bench_phase2_nndescent.
The optional output stores tree and neighbor arrays for offline comparisons.
The sampled neighbor reference scans all points without making an n by n matrix.
"""
import argparse
import json
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numba
import numpy as np
import pynndescent

from benchmarking.bench_boruvka import dataset
from benchmarking.bench_phase2_nndescent import check_tree, quality, reweighted_error
from fast_hdbscan import boruvka_nndescent as backend
from fast_hdbscan.hdbscan import compute_minimum_spanning_tree


@numba.njit(parallel=True, cache=True)
def exact_rows(x, sample, m):
    """Brute force reference for Euclidean data with continuous coordinates."""
    ids = np.full((len(sample), m), -1, np.int32)
    ds = np.full((len(sample), m), np.inf)
    for r in numba.prange(len(sample)):
        i = sample[r]
        for j in range(len(x)):
            if i == j:
                continue
            d = 0.0
            for q in range(x.shape[1]):
                diff = np.float64(x[i, q]) - np.float64(x[j, q])
                d += diff * diff
            if d < ds[r, m - 1]:
                p = m - 1
                while p and ds[r, p - 1] > d:
                    ds[r, p] = ds[r, p - 1]
                    ids[r, p] = ids[r, p - 1]
                    p -= 1
                ids[r, p] = j
                ds[r, p] = d
    return ids, np.sqrt(ds[:, -1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument(
        "--kind", choices=["normal", "blobs", "noisy"], default="normal"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-samples", type=int, default=9)
    parser.add_argument("--sample", type=int, default=1024)
    parser.add_argument("--reference", choices=["leaf", "phase2"])
    parser.add_argument("--save")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.min_samples < args.n or args.repeats < 1 or args.sample < 0:
        parser.error("require 1 <= min-samples < n, repeats >= 1 and sample >= 0")
    numba.set_num_threads(args.threads)

    def mst(x):
        return compute_minimum_spanning_tree(
            x,
            min_samples=args.min_samples,
            algorithm="boruvka_nndescent",
            reproducible=True,
        )

    # Warm the local and disconnected paths without allocating a full
    # benchmark graph. Measure the high-water mark before validation.
    mst(dataset("blobs", max(4096, args.min_samples + 1), args.dim, 41))
    x = dataset(args.kind, args.n, args.dim, args.seed)
    original = backend._boruvka
    row = dict(vars(args), pynndescent=pynndescent.__version__)

    def timed_tree(index, ids, distances, core, dist):
        row["width"] = ids.shape[1]
        t = perf_counter()
        result = original(index, ids, distances, core, dist)
        row["tree_s"] = perf_counter() - t
        return result

    reference = None
    for r in range(args.repeats):
        with patch.object(backend, "_boruvka", timed_tree):
            start = perf_counter()
            e, ids, core = mst(x)
            row["total_s"] = perf_counter() - start
        row["other_s"] = row["total_s"] - row["tree_s"]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row["peak_mib"] = rss / (2**20 if sys.platform == "darwin" else 1024)
        row.update(repeat=r, weight=e[:, 2].sum(), largest=e[:, 2].max())
        check_tree(e, args.n)
        if args.reference:
            if reference is None:
                if args.reference == "phase2":
                    from phase2.hdbscan import compute_minimum_spanning_tree as leaf
                else:
                    leaf = compute_minimum_spanning_tree
                reference = leaf(
                    x,
                    min_samples=args.min_samples,
                    algorithm="boruvka_sesqui",
                    reproducible=True,
                )
            row.update(quality(reference, (e, ids, core)))
            row["reweighted_error_pct"] = reweighted_error(x, reference, e)
        elif args.sample:
            sample = np.random.default_rng(937).choice(
                args.n, min(args.sample, args.n), replace=False
            )
            near, ref = exact_rows(x, sample, args.min_samples)
            row["recall_pct"] = (
                100 * (near[:, :, None] == ids[sample, None, :]).any(2).mean()
            )
            if args.min_samples > 1:
                row["core_error_pct"] = 100 * (core[sample].sum() / ref.sum() - 1)
        print(json.dumps(row), flush=True)
        if args.save:
            np.savez(args.save, e=e, ids=ids, core=core)
        del e, ids, core


if __name__ == "__main__":
    main()
