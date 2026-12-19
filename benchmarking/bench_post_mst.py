"""Replay fixed inputs, excluding MST construction and edge sorting from fit.

Run twice from the same directory with separate source trees and Numba caches:
    python benchmarking/bench_post_mst.py --source ../baseline --save refs --output base.json
    python benchmarking/bench_post_mst.py --check refs --output new.json

Use --fit for independent end-to-end timings. The first call includes any JIT
compilation/cache loading. Use --trace-jit to list newly compiled functions
on that call. Peak traced allocations are measured separately.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import tracemalloc
from unittest.mock import patch

import numba
import numpy as np

from bench_boruvka import dataset


def outputs(model):
    result = dict(labels=model.labels_)
    if hasattr(model, "cluster_layers_"):
        # Preserve both the order of parents and the order of their children.
        result.update(
            layers=np.stack(model.cluster_layers_),
            strengths=np.stack(model.membership_strength_layers_),
            best_strengths=model.membership_strengths_,
            scores=model.layer_persistence_scores_,
            sizes=model.min_cluster_sizes_,
            persistence=model.total_persistence_,
            tree=np.asarray(
                [
                    (*parent, *child)
                    for parent, children in model.cluster_tree_.items()
                    for child in children
                ]
            ),
        )
    else:
        result.update(
            strengths=model.probabilities_,
            linkage=model._single_linkage_tree,
            condensed=model._condensed_tree,
            selected=model._selected_clusters,
        )
    return result


def benchmark(h, layers, estimator, x, edges, core, args):
    module = layers if isinstance(estimator, h.PLSCAN) else h
    names = (
        "mst_to_linkage_tree condense_tree extract_eom_clusters "
        "cluster_tree_from_condensed_tree get_cluster_label_vector "
        "get_point_membership_strength_vector to_numpy_rec_array "
        "extract_leaves _binary_search_for_n_clusters compute_total_persistence "
        "cluster_deaths select_diverse_peaks extract_clusters_by_id build_layer_cluster_tree"
    )
    elapsed = defaultdict(float)
    times = []
    timing = False

    def timed(function):
        def call(*a, **kw):
            nonlocal timing
            # A search or layer extraction may invoke other timed kernels.
            # Charge these calls to the enclosing stage only.
            if timing:
                return function(*a, **kw)
            timing = True
            start = perf_counter_ns()
            try:
                return function(*a, **kw)
            finally:
                elapsed[function.__name__] += (perf_counter_ns() - start) / 1e6
                timing = False

        return call

    def run():
        # PLSCAN normalizes weights in place. Reset before starting the clock.
        np.copyto(work, edges)
        start = perf_counter_ns()
        estimator.fit(x)
        return (perf_counter_ns() - start) / 1e6

    work = np.empty_like(edges)
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                h, "compute_minimum_spanning_tree", lambda *a, **kw: (work, None, core)
            )
        )
        # Warm with the actual sort, including PLSCAN's normalization.
        if args.trace_jit:
            from numba.core.event import install_recorder

            with install_recorder("numba:compile") as events:
                first_ms = run()
            compiled = [
                event.data["dispatcher"].py_func.__qualname__
                for _, event in events.buffer
                if event.is_start
            ]
        else:
            first_ms = run()
        ordered = module.sort_mst_edges(work)
        stack.enter_context(patch.object(module, "sort_mst_edges", lambda e: ordered))
        run()
        tracemalloc.start()
        run()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        for _ in range(args.repeats):
            times.append(dict(post_ms=run()))

        # Instrument only after compilation, outside the main timings.
        for mod in (module, h) if module is layers else (h,):
            for name in names.split():
                if hasattr(mod, name):
                    fn = getattr(mod, name)
                    stack.enter_context(patch.object(mod, name, timed(fn)))
        for row in times:
            elapsed.clear()
            run()
            row.update(elapsed)

    result = outputs(estimator)
    if args.fit:
        estimator.fit(x)
        for row in times:
            start = perf_counter_ns()
            estimator.fit(x)
            row["fit_ms"] = (perf_counter_ns() - start) / 1e6
        for key, value in outputs(estimator).items():
            np.testing.assert_array_equal(value, result[key], err_msg=key)
    row = dict(first_with_sort_ms=first_ms, peak_bytes=peak, times=times)
    if args.trace_jit:
        row["compiled_functions"] = compiled
    return result, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path, required=True)
    refs = p.add_mutually_exclusive_group(required=True)
    refs.add_argument("--save", type=Path)
    refs.add_argument("--check", type=Path)
    p.add_argument("--n", type=int, nargs="+", default=[50000])
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=["normal", "blobs", "noisy"],
        default=["normal", "blobs"],
    )
    p.add_argument(
        "--cases",
        nargs="+",
        choices=["eom", "leaf", "plscan", "target"],
        default=["eom", "leaf", "plscan", "target"],
    )
    p.add_argument(
        "--algorithm", default="boruvka", help="MST backend for generation and --fit"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--min-samples", type=int, default=5)
    p.add_argument("--min-size", type=int, default=5)
    p.add_argument("--max-layers", type=int, default=10)
    p.add_argument("--target", type=int, default=100)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--fit", action="store_true")
    p.add_argument(
        "--trace-jit",
        action="store_true",
        help="Record compilation events on the first fit",
    )
    args = p.parse_args()
    if not (args.source / "fast_hdbscan" / "hdbscan.py").is_file():
        p.error("--source must be a fast_hdbscan source tree")
    if args.repeats < 1:
        p.error("--repeats must be positive")
    sys.path.insert(0, str(args.source.resolve()))
    import fast_hdbscan.hdbscan as h
    import fast_hdbscan.layer_clusters as layers

    numba.set_num_threads(args.threads)
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    results = {}
    for n in args.n:
        for kind in args.datasets:
            name = f"{kind}-{n}-d{args.dim}-k{args.min_samples}-s{args.seed}"
            if args.algorithm != "boruvka":
                name += f"-{args.algorithm}"
            path = (args.save or args.check) / (name + ".npz")
            if args.save:
                x = dataset(kind, n, args.dim, args.seed)
                edges, _, core = h.compute_minimum_spanning_tree(
                    x, min_samples=args.min_samples, algorithm=args.algorithm
                )
                np.savez(path, x=x, edges=edges, core=core)
            else:
                with np.load(path) as ref:
                    x, edges, core = ref["x"], ref["edges"], ref["core"]
            for case in args.cases:
                label = f"{name}-{case}-m{args.min_size}"
                if case in ("eom", "leaf"):
                    model = h.HDBSCAN(
                        algorithm=args.algorithm,
                        min_samples=args.min_samples,
                        min_cluster_size=args.min_size,
                        cluster_selection_method=case,
                    )
                else:
                    target = args.target if case == "target" else None
                    label += f"-l{args.max_layers}-b{target}"
                    model = h.PLSCAN(
                        algorithm=args.algorithm,
                        min_samples=args.min_samples,
                        base_min_cluster_size=args.min_size,
                        max_layers=args.max_layers,
                        base_n_clusters=target,
                    )
                out, row = benchmark(h, layers, model, x, edges, core, args)
                path = (args.save or args.check) / (label + ".npz")
                if args.save:
                    np.savez(path, **out)
                else:
                    with np.load(path) as ref:
                        for key, value in out.items():
                            np.testing.assert_array_equal(
                                value, ref[key], err_msg=f"{label} {key}"
                            )
                row["layers"] = len(getattr(model, "cluster_layers_", []))
                results[label] = row
                if args.trace_jit:
                    print(
                        label,
                        "first fit (ms)",
                        round(row["first_with_sort_ms"], 2),
                        "compile events",
                        len(row["compiled_functions"]),
                    )
                print(
                    label,
                    {
                        k: round(float(np.median([r[k] for r in row["times"]])), 3)
                        for k in row["times"][0]
                    },
                    flush=True,
                )
                args.output.write_text(
                    json.dumps(
                        dict(
                            source=h.__file__,
                            algorithm=args.algorithm,
                            threads=args.threads,
                            numpy=np.__version__,
                            numba=numba.__version__,
                            results=results,
                        ),
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
