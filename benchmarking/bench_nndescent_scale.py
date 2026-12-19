"""Measure a single warmed ANN backend in a fresh process, including its index.

Run this file from each checkout with that checkout first on PYTHONPATH.
Use one process per case for comparable peak RSS. For example:

    PYTHONPATH=. python benchmarking/bench_nndescent_scale.py --n 1000000 --dim 10

Use --reference leaf for a full comparison or --reference phase2 with the
historical checkout on PYTHONPATH as described in bench_phase2_nndescent.
The optional output stores tree and neighbor arrays for offline comparisons.
The sampled neighbor reference scans all points without making an n by n matrix.
For a folded 12D manifold in 48D, use --kind manifold --intrinsic 12 --dim 48
--noise 0.01 --seed 73. Add --no-refine to isolate the cost of refinement.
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


def manifold(n, dimension, intrinsic, seed, noise=0.0):
    """Fold a latent Gaussian sheet, then rotate it into all coordinates."""
    if not 2 <= intrinsic < dimension:
        raise ValueError("Require 2 <= intrinsic < dimension.")
    rng = np.random.default_rng(seed)
    if intrinsic == 2:
        t = (1.5 + 3 * rng.random(n)) * np.pi
        height = 21 * rng.random(n) - 10.5
        lifted = np.column_stack([t * np.cos(t), height, t * np.sin(t)])
    else:
        z = rng.standard_normal((n, intrinsic))
        width = dimension - intrinsic
        directions = rng.standard_normal((intrinsic, width)) * (2 / np.sqrt(intrinsic))
        phase = rng.uniform(-np.pi, np.pi, width)
        lifted = np.empty((n, dimension), np.float64)
        lifted[:, :intrinsic] = z
        lifted[:, intrinsic:] = np.sqrt(intrinsic / width) * np.sin(
            z @ directions + phase
        )
    rotation, _ = np.linalg.qr(rng.standard_normal((dimension, lifted.shape[1])))
    x = lifted @ rotation.T
    if noise:
        x += noise * rng.standard_normal(x.shape)
    return x.astype(np.float32)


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
        "--kind", choices=["normal", "blobs", "noisy", "manifold"], default="normal"
    )
    parser.add_argument(
        "--intrinsic",
        type=int,
        default=2,
        help="Latent dimensions for manifold (2 gives a Swiss roll)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Ambient noise standard deviation for manifold",
    )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--refine-fraction",
        type=float,
        default=backend._DEFAULT_REFINE_FRACTION,
        help="Maximum fraction of rows to revisit, from 0 to 0.1 (default %(default)s)",
    )
    budget.add_argument(
        "--no-refine",
        dest="refine_fraction",
        action="store_const",
        const=0.0,
        help="Disable selective core refinement only",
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
    if not 0 <= args.refine_fraction <= 0.1:
        parser.error("require 0 <= refine-fraction <= 0.1")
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
    if args.kind == "manifold":
        x = manifold(args.n, args.dim, args.intrinsic, args.seed, args.noise)
    else:
        x = dataset(args.kind, args.n, args.dim, args.seed)
    if (
        args.refine_fraction > 0
        and args.n >= 100_000
        and 20 <= args.dim <= 64
        and 5 <= args.min_samples <= 16
    ):
        # Compile both the scorer and the walk before timing even when
        # the input is too easy to trigger any walks.
        warm = dataset("normal", 4096, args.dim, 41).astype(np.float32)
        from fast_hdbscan._nndescent_index import build_mst_index

        _, ids, ds = build_mst_index(warm, args.min_samples, "euclidean", 0)
        backend._refine_cores(warm, ids, ds, args.min_samples)
    refine = backend._refine_cores
    original = backend._boruvka
    row = dict(vars(args), pynndescent=pynndescent.__version__)

    def timed_refine(x, ids, distances, m, fraction):
        if args.refine_fraction == 0:
            return 0
        start = perf_counter()
        row["refined_rows"] = refine(x, ids, distances, m, args.refine_fraction)
        row["refine_s"] = perf_counter() - start
        return row["refined_rows"]

    def timed_tree(index, ids, distances, core, dist):
        row["width"] = ids.shape[1]
        t = perf_counter()
        result = original(index, ids, distances, core, dist)
        row["tree_s"] = perf_counter() - t
        return result

    reference = None
    for r in range(args.repeats):
        row.update(refined_rows=0, refine_s=0.0)
        with patch.object(backend, "_boruvka", timed_tree), patch.object(
            backend, "_refine_cores", timed_refine
        ):
            start = perf_counter()
            e, ids, core = mst(x)
            row["total_s"] = perf_counter() - start
        row["other_s"] = row["total_s"] - row["tree_s"] - row["refine_s"]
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
