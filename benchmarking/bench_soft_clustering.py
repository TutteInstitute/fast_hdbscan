"""Time warm all_points_membership_vectors calls on fitted HDBSCAN models.

    NUMBA_NUM_THREADS=4 python benchmarking/bench_soft_clustering.py --baseline ../main

Each checkout runs in its own process. Alternate measurements so only one
worker runs at a time. Fitting, JIT warmup, IPC and checks are outside the timer.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numba
import numpy as np


def load_source(root):
    sys.path.insert(0, str(root))
    import fast_hdbscan

    assert Path(fast_hdbscan.__file__).resolve().parent == root / "fast_hdbscan"


@lru_cache(maxsize=1)
def fit(side, duplicate_groups):
    from fast_hdbscan import HDBSCAN

    # Replace entire groups by exact copies of their center, keeping the
    # row count and the positions of the remaining points fixed.
    centers = np.indices((side, side)).reshape(2, -1).T * 10.0
    per_group = 4096 // len(centers)
    points = np.repeat(centers, per_group, axis=0)
    noise = np.random.default_rng(42).normal(0, 0.3, size=points.shape)
    noise[: duplicate_groups * per_group] = 0
    return HDBSCAN(min_samples=5, min_cluster_size=40, prediction_data=True).fit(
        (points + noise).astype(np.float32)
    )


def measure(case, baseline, warmup=False):
    from fast_hdbscan import all_points_membership_vectors
    from fast_hdbscan.prediction import merge_heights, min_exemplar_distances

    model = fit(*case)
    # The baseline can emit invalid divisions. Count affected rows at warmup.
    with np.errstate(invalid="ignore" if baseline else "raise"):
        start = perf_counter_ns()
        vectors = all_points_membership_vectors(model)
        elapsed = (perf_counter_ns() - start) / 1e6
    if warmup:
        assert merge_heights.nopython_signatures
        assert min_exemplar_distances.nopython_signatures
        return vectors
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Path to a main checkout")
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    if numba.config.DISABLE_JIT or args.repeat < 1:
        parser.error("Enable Numba JIT and use at least one repeat")

    roots = {"current": Path(__file__).resolve().parents[1]}
    if args.baseline:
        roots["baseline"] = args.baseline.resolve()
    print(f"Numba {numba.__version__}, {numba.get_num_threads()} threads")
    print("input checkout rows clusters invalid_rows median_ms")
    cases = {
        "ordinary": (4, 0),
        "ordinary-64": (8, 0),
        "mixed": (4, 12),
        "duplicates": (4, 16),
    }
    with ExitStack() as stack:
        workers = {
            key: stack.enter_context(
                ProcessPoolExecutor(
                    1,
                    mp_context=get_context("spawn"),
                    initializer=load_source,
                    initargs=(root,),
                )
            )
            for key, root in roots.items()
        }
        for name, case in cases.items():
            results = {
                key: pool.submit(measure, case, key == "baseline", True).result()
                for key, pool in workers.items()
            }
            current = results["current"]
            assert current.shape == (4096, case[0] ** 2)
            assert np.isfinite(current).all() and (current >= 0).all()
            assert (current.sum(axis=1) <= 1 + 1e-12).all()
            duplicates = case[1] * (len(current) // current.shape[1])
            if duplicates:
                np.testing.assert_allclose(current[:duplicates].max(axis=1), 1.0)
            if args.baseline:
                before = results["baseline"]
                valid = np.isfinite(before).all(axis=1)
                np.testing.assert_allclose(
                    current[valid], before[valid], rtol=1e-12, atol=1e-15
                )

            times = {key: [] for key in workers}
            for i in range(args.repeat):
                order = reversed(workers) if i % 2 else workers
                for key in order:
                    job = workers[key].submit(measure, case, key == "baseline")
                    times[key].append(job.result())
            for key, vectors in results.items():
                invalid = np.count_nonzero(~np.isfinite(vectors).all(axis=1))
                print(name, key, *vectors.shape, invalid, round(median(times[key]), 4))


if __name__ == "__main__":
    main()
