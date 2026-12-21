"""Compare PLSCAN selection and warm timings.

    python benchmarking/bench_plscan_persistence.py --source ../main
    python benchmarking/bench_plscan_persistence.py
    python benchmarking/bench_plscan_persistence.py --seeds 10 --repeat 0
    python benchmarking/bench_plscan_persistence.py --compare ../main --repeat 30

The default seed is 42. With --seeds N, print medians over seeds 0 to N-1.
The trace benchmark reuses the actual barcode captured outside the fit timer.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numba
import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score


def datasets(seed):
    centers = [(-5, -5), (5, 5), (-5, 5), (5, -5)]
    yield "blobs-12", make_blobs(50000, centers=12, random_state=seed)
    yield "separated", make_blobs(
        5000, centers=centers, cluster_std=0.4, random_state=seed
    )
    yield "varied", make_blobs(
        [500, 1000, 2000, 3000],
        centers=centers,
        cluster_std=[0.2, 0.4, 0.8, 1.2],
        random_state=seed,
    )
    yield "moons", make_moons(5000, noise=0.07, random_state=seed)
    # Eight subclusters within three larger groups from doc/plscan.ipynb.
    # Use the finer partition for ARI. Both resolutions are meaningful.
    nested = np.random.RandomState(seed)
    locations = [
        (-1.5, -1),
        (1.5, -1),
        (0, 1.5),
        (10.5, 0),
        (13.5, 0),
        (5, 9),
        (7, 9),
        (6, 11.5),
    ]
    counts = [150, 150, 100, 200, 200, 150, 150, 100]
    data = np.vstack(
        [nested.normal(c, 0.5, size=(n, 2)) for c, n in zip(locations, counts)]
    )
    yield "nested", (data, np.repeat(np.arange(8), counts))
    rng = np.random.default_rng(seed)
    yield "gaussian", (rng.normal(size=(50000, 2)), None)
    yield "uniform", (rng.random((5000, 2)), None)


def timed(call, repeat):
    if not repeat:
        return np.nan
    call()
    times = []
    for _ in range(repeat):
        start = perf_counter_ns()
        call()
        times.append(perf_counter_ns() - start)
    return median(times)


def load_source(source):
    sys.path.insert(0, str(source.resolve()))
    import fast_hdbscan as fh

    assert Path(fh.__file__).resolve().parent == source.resolve() / "fast_hdbscan"
    return fh


def fit_once(x, mode, limit):
    from fast_hdbscan import PLSCAN

    options = {} if mode == "main" else {"persistence_measure": mode}
    start = perf_counter_ns()
    model = PLSCAN(max_layers=limit, **options).fit(x)
    elapsed = (perf_counter_ns() - start) / 1e6
    return elapsed, len(model.cluster_layers_)


def compare_fits(args):
    # Keep imports isolated and alternate the order to reduce timing drift.
    # Only one worker runs a fit at a time, with IPC outside the timer.
    def worker(path):
        return ProcessPoolExecutor(
            1,
            mp_context=get_context("spawn"),
            initializer=load_source,
            initargs=(path,),
        )

    with worker(args.compare) as base, worker(args.source) as branch:
        modes = ["main", "size", "weighted"]
        print("dataset measure layers median_fit_ms")
        for name, (x, _) in datasets(42):
            data = x.astype(np.float32)
            times = {mode: [] for mode in modes}
            counts = {}
            for i in range(args.repeat + 1):
                for mode in reversed(modes) if i % 2 else modes:
                    pool = base if mode == "main" else branch
                    job = pool.submit(fit_once, data, mode, args.max_layers)
                    elapsed, counts[mode] = job.result()
                    if i:  # Discard the first fit for each mode.
                        times[mode].append(elapsed)
            for mode in modes:
                print(name, mode, counts[mode], round(median(times[mode]), 4))


def benchmark(fh, layers, options, data, target, repeat):
    def fit():
        return fh.PLSCAN(**options).fit(data)

    trace = layers.compute_total_persistence
    with patch.object(layers, "compute_total_persistence", wraps=trace) as recorded:
        model = fit()
    args, kwargs = recorded.call_args
    fit_ms = timed(fit, repeat) / 1e6
    trace_us = timed(lambda: trace(*args, **kwargs), 5 * repeat) / 1e3
    if "persistence_measure" in options:
        idx = model.best_layer_index_
        assert model.layer_persistence_scores_[idx] == max(model.total_persistence_)
        np.testing.assert_array_equal(model.labels_, model.cluster_layers_[idx])
    labels = model.labels_
    return [
        labels.max() + 1,
        np.count_nonzero(labels < 0),
        adjusted_rand_score(target, labels) if target is not None else np.nan,
        len(model.cluster_layers_),
        len(model.min_cluster_sizes_),
        trace_us,
        fit_ms,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--seeds", type=int)
    parser.add_argument("--max-layers", type=int, default=10)
    parser.add_argument(
        "--compare", type=Path, help="Interleave fits with a main checkout"
    )
    args = parser.parse_args()
    if args.compare:
        if args.seeds or args.repeat < 1:
            parser.error("--compare uses seed 42 and needs at least one repeat")
        return compare_fits(args)
    fh = load_source(args.source)
    from fast_hdbscan import layer_clusters as layers

    print(
        f"{fh.__file__}  Numba {numba.__version__}  threads {numba.get_num_threads()}"
        f"  max_layers {args.max_layers}"
    )
    modes = (
        ["size", "weighted"]
        if hasattr(fh.PLSCAN(), "persistence_measure")
        else ["main"]
    )
    records = {}
    for seed in range(args.seeds) if args.seeds else [42]:
        for name, (x, y) in datasets(seed):
            for mode in modes:
                options = {"max_layers": args.max_layers}
                if mode != "main":
                    options["persistence_measure"] = mode
                row = benchmark(
                    fh, layers, options, x.astype(np.float32), y, args.repeat
                )
                records.setdefault((name, mode), []).append(row)

    print("dataset measure clusters noise ARI layers cuts trace_us fit_ms")
    for (name, mode), rows in records.items():
        print(name, mode, *np.median(rows, axis=0).round(4))

    if args.repeat:
        # Each interval covers half the grid. This stresses accumulation
        # independently of how many local peaks are selected.
        n = 10000
        births = np.arange(n + 1, dtype=np.float32)
        deaths = births + n
        weights = np.ones_like(births)

        def sweep():
            return layers.compute_total_persistence(births, deaths, weights)

        print("long intervals (ms)", round(timed(sweep, args.repeat) / 1e6, 3))


if __name__ == "__main__":
    main()
