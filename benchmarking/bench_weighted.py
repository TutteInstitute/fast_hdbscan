"""Compare warm HDBSCAN fits and stored neighbor widths on identical data.

    python benchmarking/bench_weighted.py --source ../main --save /tmp/weighted-refs
    python benchmarking/bench_weighted.py --check /tmp/weighted-refs

Use the same options on both runs. The check compares core distances and
sorted MST edge weights. It reports label agreement using the adjusted
Rand index because different edge choices on ties can change membership.
The tiny-weight case uses at most 2,000 rows by default because older
versions can allocate two square arrays. Use --tiny-n to change that limit.
"""

import argparse
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

import numba
import numpy as np
from sklearn.metrics import adjusted_rand_score


def cases(x, seed, tiny_n):
    rng = np.random.default_rng(seed)
    unit = np.ones(len(x), dtype=np.float32)
    yield "unweighted", x, None
    yield "unit", x, unit
    yield "double", x, unit * 2
    yield "half", x, unit * 0.5
    yield "integer", x, rng.integers(1, 5, len(x)).astype(np.float32)
    yield "mixed", x, rng.uniform(0.5, 2.0, len(x)).astype(np.float32)
    yield "fractional", x, rng.uniform(0.1, 1.0, len(x)).astype(np.float32)
    yield "zeros", x, rng.choice([0, 0.5, 1, 2], len(x)).astype(np.float32)
    # Spatially correlated low weights force repeated queries near one tail.
    light = unit.copy()
    light[x[:, 0] < -1.5] = 0.125
    yield "light-tail", x, light
    tiny = unit[:tiny_n].copy()
    tiny[0] = 0.001
    yield "one-tiny", x[:tiny_n], tiny


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--algorithm", choices=("boruvka", "boruvka_sesqui"), default="boruvka"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--tiny-n", type=int, default=2_000)
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Measure peak traced bytes during a separate warm fit",
    )
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--save", type=Path)
    refs.add_argument("--check", type=Path)
    args = parser.parse_args()
    if not (args.source / "fast_hdbscan" / "boruvka.py").is_file():
        parser.error("--source must point to a fast_hdbscan checkout")
    if args.n < 2 or args.tiny_n < 2:
        parser.error("--n and --tiny-n must be at least 2")
    if min(args.dim, args.min_samples, args.repeats, args.threads) < 1:
        parser.error("dimensions, min-samples, repeats and threads must be positive")
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(args.source.resolve()))
    from fast_hdbscan import HDBSCAN

    numba.set_num_threads(args.threads)
    x = (
        np.random.default_rng(args.seed)
        .normal(size=(args.n, args.dim))
        .astype(np.float32)
    )
    header = "case,n,neighbors,median_fit_ms"
    if args.memory:
        header += ",peak_bytes"
    if args.check:
        header += ",ari"
    print(header)
    for name, data, weights in cases(x, args.seed, args.tiny_n):
        model = HDBSCAN(min_samples=args.min_samples, algorithm=args.algorithm)
        # Warm the JIT and validate results outside the timed loop.
        model.fit(data, sample_weight=weights)
        path = (
            f"{args.algorithm}-{name}-{len(data)}-{args.dim}d"
            f"-k{args.min_samples}-{args.seed}.npz"
        )
        edges = np.sort(model._min_spanning_tree[:, 2])
        if args.save:
            np.savez(
                args.save / path,
                edges=edges,
                cores=model._core_distances,
                labels=model.labels_,
            )
        if args.check:
            with np.load(args.check / path) as ref:
                np.testing.assert_allclose(
                    model._core_distances, ref["cores"], rtol=1e-5
                )
                np.testing.assert_allclose(edges, ref["edges"], rtol=1e-5)
                ari = adjusted_rand_score(ref["labels"], model.labels_)

        times = []
        for _ in range(args.repeats):
            start = perf_counter()
            model.fit(data, sample_weight=weights)
            times.append((perf_counter() - start) * 1000)
        row = f"{name},{len(data)},{model._neighbors.shape[1]},{np.median(times):.3f}"
        if args.memory:
            tracemalloc.start()
            try:
                HDBSCAN(min_samples=args.min_samples, algorithm=args.algorithm).fit(
                    data, sample_weight=weights
                )
                row += f",{tracemalloc.get_traced_memory()[1]}"
            finally:
                tracemalloc.stop()
        if args.check:
            row += f",{ari:.6f}"
        print(row, flush=True)


if __name__ == "__main__":
    main()
