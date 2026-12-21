"""Compare empty-cache startup and interleaved warm fits in isolated processes.

    NUMBA_NUM_THREADS=4 python benchmarking/bench_cold_start.py --baseline ../main

Each checkout gets a fresh Numba cache. Run again with --first PLSCAN to
reverse the startup order. Add --extended to exercise deferred kernels.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


# Estimator, rows, dimensions, distribution, min_samples, algorithm
CASES = [
    (estimator, n, 2, kind, 5, "boruvka")
    for n, kind in [(1000, "normal"), (50000, "normal"), (50000, "blobs")]
    for estimator in ("HDBSCAN", "PLSCAN")
] + [
    ("HDBSCAN", 50000, 3, "normal", 9, "boruvka"),
    ("HDBSCAN", 50000, 2, "ties", 5, "boruvka"),
    ("HDBSCAN", 50000, 3, "blobs", 15, "boruvka"),
    ("HDBSCAN", 50000, 2, "normal", 1, "boruvka"),
]
EXTENDED = [
    ("HDBSCAN", 12000, 2, "weighted", 5, "boruvka"),
    ("HDBSCAN", 15000, 2, "normal", 16, "boruvka"),
    ("HDBSCAN", 15000, 2, "normal", 65, "boruvka"),
    ("HDBSCAN", 10000, 5, "blobs", 15, "boruvka"),
    ("HDBSCAN", 4000, 10, "normal", 5, "boruvka"),
    ("HDBSCAN", 50000, 2, "normal", 5, "boruvka_sesqui"),
]


def worker(source, first):
    sys.path.insert(0, str(source))
    t0 = perf_counter()
    import numba
    import numpy as np
    from sklearn.datasets import make_blobs

    t1 = perf_counter()
    import fast_hdbscan as fh

    t2 = perf_counter()
    assert Path(fh.__file__).resolve().parent == source / "fast_hdbscan"
    times = {"dependencies": t1 - t0, "import": t2 - t1}
    x = np.random.default_rng(42).normal(size=(1000, 2)).astype(np.float32)
    for name in (first, "PLSCAN" if first == "HDBSCAN" else "HDBSCAN"):
        start = perf_counter()
        getattr(fh, name)().fit(x)
        times[name] = perf_counter() - start
    print(
        json.dumps(
            dict(
                numba=numba.__version__, threads=numba.get_num_threads(), seconds=times
            )
        ),
        flush=True,
    )

    for line in sys.stdin:
        if line.strip() == "fit":
            start = perf_counter()
            fit()
            print(1000 * (perf_counter() - start), flush=True)
            continue

        name, n, dim, kind, k, algorithm = json.loads(line)
        rng = np.random.default_rng(42)
        if kind == "blobs":
            x = make_blobs(n, centers=12, random_state=42, n_features=dim)[0]
        else:
            x = rng.normal(size=(n, dim))
        x = (x.round(1) if kind == "ties" else x).astype(np.float32)
        weights = (
            rng.uniform(0.5, 2, n).astype(np.float32) if kind == "weighted" else None
        )
        cls = getattr(fh, name)

        def fit():
            model = cls(min_samples=k, algorithm=algorithm)
            return (
                model.fit(x, sample_weight=weights)
                if weights is not None
                else model.fit(x)
            )

        start = perf_counter()
        result = fit()
        elapsed = perf_counter() - start
        attrs = (
            (
                "labels_",
                "probabilities_",
                "_core_distances",
                "_neighbors",
                "_min_spanning_tree",
            )
            if name == "HDBSCAN"
            else ("labels_", "membership_strengths_", "cluster_layers_")
        )
        fingerprints = {}
        for attr in attrs:
            values = np.ascontiguousarray(getattr(result, attr))
            fingerprints[attr] = (
                values.shape,
                values.dtype.str,
                hashlib.sha256(values).hexdigest(),
            )
        print(json.dumps([elapsed, fingerprints]), flush=True)


def request(process, command):
    print(command, file=process.stdin, flush=True)
    return json.loads(process.stdout.readline())


def compare(args):
    sources = [args.source] if not args.baseline else [args.baseline, args.source]
    with ExitStack() as stack:
        workers = []
        for source in sources:
            cache = stack.enter_context(TemporaryDirectory())
            process = stack.enter_context(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        "--worker",
                        str(source.resolve()),
                        "--first",
                        args.first,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=dict(os.environ, NUMBA_CACHE_DIR=cache),
                )
            )
            startup = json.loads(process.stdout.readline())
            print(source, startup, flush=True)
            workers.append(process)

        if args.repeat:
            print("case | first use (s) | warm median (ms) | change", flush=True)
            for case in CASES + (EXTENDED if args.extended else []):
                first, outputs = zip(*(request(p, json.dumps(case)) for p in workers))
                for attr in outputs[0]:
                    if outputs[0][attr] != outputs[-1][attr]:
                        raise AssertionError(f"{case} differs for {attr}")
                samples = [[] for p in workers]
                for i in range(args.repeat):
                    order = range(len(workers))
                    for j in order if i % 2 == 0 else reversed(order):
                        samples[j].append(request(workers[j], "fit"))
                ms = list(map(median, samples))
                change = f"{ms[1] / ms[0] - 1:+.1%}" if len(ms) == 2 else ""
                print(
                    *case,
                    "|",
                    *map("{:.3f}".format, first),
                    "|",
                    *map("{:.3f}".format, ms),
                    "|",
                    change,
                    flush=True,
                )
        for p in workers:
            p.stdin.close()
            if p.wait():
                raise RuntimeError(f"benchmark failed for {p.args}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--first", choices=("HDBSCAN", "PLSCAN"), default="HDBSCAN")
    parser.add_argument(
        "--repeat", type=int, default=24, help="warm fits, 0 for startup only"
    )
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.first)
    else:
        compare(args)
