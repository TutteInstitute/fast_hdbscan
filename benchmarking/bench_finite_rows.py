"""Compare warm estimator fits on finite feature matrices.

    NUMBA_NUM_THREADS=4 python benchmarking/bench_finite_rows.py --baseline ../main

One process per checkout, with only one fit running at a time. The first fit
for each case checks output parity and warms the JIT outside the timed runs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numba
import numpy as np
from sklearn.datasets import make_blobs


def load_source(root):
    sys.path.insert(0, str(root))
    import fast_hdbscan

    assert Path(fast_hdbscan.__file__).resolve().parent == root / "fast_hdbscan"


@lru_cache(maxsize=1)
def dataset(case):
    n = 50000 if case in ("normal", "blobs") else 5000
    if case == "normal":
        data = np.random.default_rng(42).normal(size=(n, 2))
    else:
        data, _ = make_blobs(n_samples=n, centers=12, random_state=42)
    return data.astype(np.float32)


def fit(estimator, case, warmup=False):
    import fast_hdbscan

    data = dataset(case)
    cls = getattr(fast_hdbscan, estimator)
    kwargs = {}
    if case == "constrained":
        from scipy.sparse import csr_matrix

        i = np.arange(0, len(data), 50)
        constraints = csr_matrix(
            (np.ones(len(i), dtype=bool), (i, i + 1)), shape=(len(data), len(data))
        )
        kwargs.update(algorithm="kruskal", knn_k=16, cannot_link=constraints)
    start = perf_counter_ns()
    model = cls(**kwargs).fit(data)
    elapsed = (perf_counter_ns() - start) / 1e6
    if warmup:
        if estimator == "HDBSCAN":
            return [
                model.labels_,
                model.probabilities_,
                model.minimum_spanning_tree_.to_numpy(),
            ]
        return [
            model.labels_,
            model.layer_persistence_scores_,
            model.min_cluster_sizes_,
            model.total_persistence_,
            *model.cluster_layers_,
            *model.membership_strength_layers_,
        ]
    return elapsed


def worker(root):
    return ProcessPoolExecutor(
        1, mp_context=get_context("spawn"), initializer=load_source, initargs=(root,)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    if numba.config.DISABLE_JIT or args.repeat < 1:
        parser.error("Enable JIT and supply a positive repeat count")

    print(
        f"Numba {numba.__version__} threads {numba.get_num_threads()} bounds {numba.config.BOUNDSCHECK}"
    )
    print("estimator input rows baseline_ms current_ms change_percent")
    with worker(args.baseline.resolve()) as before, worker(
        Path(__file__).resolve().parents[1]
    ) as after:
        for case in ("small", "normal", "blobs", "constrained"):
            for estimator in ("HDBSCAN", "PLSCAN"):
                baseline = before.submit(fit, estimator, case, True).result()
                current = after.submit(fit, estimator, case, True).result()
                assert len(baseline) == len(current)
                for old, new in zip(baseline, current):
                    np.testing.assert_array_equal(old, new)
                times = {before: [], after: []}
                for i in range(args.repeat):
                    order = (before, after) if i % 2 else (after, before)
                    for pool in order:
                        times[pool].append(pool.submit(fit, estimator, case).result())
                old, new = median(times[before]), median(times[after])
                print(
                    estimator,
                    case,
                    len(current[0]),
                    round(old, 4),
                    round(new, 4),
                    round(100 * (new / old - 1), 2),
                )


if __name__ == "__main__":
    main()
