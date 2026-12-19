"""Compare complete HDBSCAN and PLSCAN fits across checkouts and MST backends.

Run once with --source ../main --save main-refs, then use --baseline main-refs
for partition comparisons with main's Boruvka. For exact per-backend checks
run the MST-only checkout with --save mst-refs and use --check mst-refs on
the combined checkout. See end_to_end.md for command lines.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numba
import numpy as np
import sklearn
from sklearn.metrics import adjusted_rand_score

from bench_boruvka import dataset
from bench_post_mst import outputs


def make_model(package, algorithm, case, args):
    common = dict(algorithm=algorithm, min_samples=args.min_samples)
    if case in ("eom", "leaf"):
        return package.HDBSCAN(
            **common, min_cluster_size=args.min_size, cluster_selection_method=case
        )
    return package.PLSCAN(
        **common,
        base_min_cluster_size=args.min_size,
        base_n_clusters=args.target if case == "target" else None,
    )


def validate(model, name, algorithm, args):
    """Check the untimed warm-up, including all PLSCAN layers and their order."""
    n = len(model.labels_)
    info = dict(
        clusters=int(model.labels_.max()) + 1,
        noise=int(np.count_nonzero(model.labels_ < 0)),
        layers=len(getattr(model, "cluster_layers_", ())),
    )
    values = outputs(model)
    if hasattr(model, "_min_spanning_tree"):
        edges = model._min_spanning_tree
        assert edges.shape == (n - 1, 3) and np.isfinite(edges).all()
        values.update(mst=edges, cores=model._core_distances)
    path = f"{algorithm}-{name}.npz"
    if args.save:
        np.savez(args.save / path, **values)
    if args.check:
        with np.load(args.check / path) as ref:
            assert set(values) == set(ref.files)
            for key, value in values.items():
                np.testing.assert_array_equal(value, ref[key], err_msg=f"{path} {key}")
        info["exact_match"] = True
    if args.baseline:
        # Main can break ties differently. Compare partitions independently
        # of cluster numbering and still require equivalent MST weights.
        with np.load(args.baseline / f"boruvka-{name}.npz") as ref:
            labels = ref["labels"]
            info["ari"] = float(adjusted_rand_score(labels, model.labels_))
            info["noise_changes"] = int(
                np.count_nonzero((labels < 0) != (model.labels_ < 0))
            )
            if "mst" in values:
                weights = np.sort(values["mst"][:, 2])
                base = np.sort(ref["mst"][:, 2])
                np.testing.assert_allclose(weights, base, rtol=1e-5)
                np.testing.assert_allclose(values["cores"], ref["cores"], rtol=1e-5)
                info["weights_identical"] = np.array_equal(weights, base)
                info["cores_identical"] = np.array_equal(values["cores"], ref["cores"])
    return info


def run(package, x, seed, kind, threads, args):
    numba.set_num_threads(threads)
    n, dim = x.shape
    label = f"{kind}-{n}-{dim}d-k{args.min_samples}-m{args.min_size}-t{threads}-s{seed}"
    rows = []
    for algorithm, case in product(args.algorithms, args.cases):
        name = f"{label}-{case}"
        if case == "target":
            name += str(args.target)
        model = make_model(package, algorithm, case, args).fit(x)
        checks = validate(model, name, algorithm, args)
        del model
        rows.append(
            dict(
                name=name,
                algorithm=algorithm,
                case=case,
                kind=kind,
                n=n,
                dim=dim,
                threads=threads,
                seed=seed,
                **checks,
                ms=[],
            )
        )

    # Keep compilation and validation outside the timer. Each repetition uses
    # a fresh estimator, including a fresh MST, sort and all output conversion.
    rng = np.random.default_rng(seed)
    for _ in range(args.repeats):
        for i in rng.permutation(len(rows)):
            row = rows[i]
            algorithm, case = row["algorithm"], row["case"]
            start = perf_counter_ns()
            model = make_model(package, algorithm, case, args).fit(x)
            row["ms"].append((perf_counter_ns() - start) / 1e6)
            del model
    for row in rows:
        row["median_ms"] = float(np.median(row["ms"]))
        print(row["algorithm"], row["name"], round(row["median_ms"], 3), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path, required=True)
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--save", type=Path)
    refs.add_argument("--check", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--dimensions", nargs="+", type=int, default=[2])
    parser.add_argument("--threads", nargs="+", type=int, default=[4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--min-size", type=int, default=5)
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["normal", "blobs", "noisy"],
        default=["normal", "blobs"],
    )
    cases = ["eom", "leaf", "plscan", "target"]
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["boruvka"],
        choices=["boruvka", "boruvka_sesqui", "wspd"],
    )
    args = parser.parse_args()
    source = args.source.resolve()
    if not (source / "fast_hdbscan" / "hdbscan.py").is_file():
        parser.error("--source must point to a fast_hdbscan checkout")
    if args.repeats < 1 or not 1 <= args.min_samples < args.n:
        parser.error("need positive repeats and 1 <= min_samples < n")
    sys.path.insert(0, str(source))
    import fast_hdbscan as package

    if Path(package.__file__).resolve().parents[1] != source:
        raise RuntimeError(f"Unexpected import from {package.__file__}")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    results = []
    report = dict(
        source=str(source),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        numba=numba.__version__,
        sklearn=sklearn.__version__,
        min_samples=args.min_samples,
        min_size=args.min_size,
        target=args.target,
        results=results,
    )
    for seed, kind, dim in product(args.seeds, args.datasets, args.dimensions):
        x = dataset(kind, args.n, dim, seed)
        for threads in args.threads:
            results.extend(run(package, x, seed, kind, threads, args))
            report["threading_layer"] = numba.threading_layer()
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
