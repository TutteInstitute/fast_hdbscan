# Adaptive weighted core distances

These measurements compare `4c15438` with the adaptive search on macOS arm64
using Python 3.14.3, NumPy 2.5.5, Numba 0.68.1 and scikit-learn 1.10.0.
HDBSCAN used four Numba threads, `min_samples=5` and `min_cluster_size=5`.
The inputs were 50,000 standard normal 2D float32 points with seed 713.
The single small weight case uses only the first 2,000 points to limit
the allocation on the old implementation.

Each time is the median of three runs, each measuring nine warm fits in
a fresh process. The second run reverses the checkout order. Memory is
the peak traced allocation during a separate warm fit, excluding imports,
JIT compilation and input generation. It does not measure process RSS.

## Warm fits

Each pair shows the baseline → adaptive result. The stored neighbor count
excludes self and is the same for both backends. The memory column is for
`boruvka`.

| Weights | Neighbors | `boruvka` (ms) | `boruvka_sesqui` (ms) | Peak (MB) |
| --- | ---: | ---: | ---: | ---: |
| Unweighted | 5 → 5 | 17.93 → 18.09 | 18.12 → 18.30 | 8.55 → 8.55 |
| All 1 | 6 → 6 | 20.55 → 20.64 | 19.72 → 19.70 | 10.15 → 10.15 |
| All 2 | 3 → 3 | 24.04 → 24.52 | 22.27 → 22.44 | 9.86 → 9.86 |
| All 0.5 | 12 → 12 | 20.08 → 20.24 | 19.31 → 19.49 | 11.24 → 11.24 |
| Integers 1–4 | 6 → 6 | 20.04 → 20.39 | 20.29 → 20.27 | 10.69 → 10.69 |
| Uniform 0.5–2 | 12 → 7 | 19.44 → 19.40 | 19.88 → 19.29 | 11.39 → 10.39 |
| Uniform 0.1–1 | 60 → 11 | 57.83 → 28.09 | 58.13 → 27.32 | 28.38 → 11.06 |
| Random choice of 0, 0.5, 1, 2 | 12 → 10 | 24.32 → 24.65 | 24.52 → 25.03 | 11.33 → 10.93 |
| 0.125 where x < −1.5, otherwise 1 | 48 → 6 | 46.40 → 27.75 | 46.55 → 27.02 | 23.58 → 10.14 |
| One 0.001, otherwise 1 (2,000 rows) | 1,999 → 6 | 123.12 → 1.56 | 123.65 → 1.42 | 32.16 → 0.41 |

For constant and integer weights, times changed by at most 2.1% across
both backends. The largest slowdown across all cases was 2.1% with zeros
on `boruvka_sesqui`. The uniform 0.1–1 case took about half as long.

With one weight of 0.001 and 4,000 rows, peak traced allocations fell from
128.32 MB to 0.81 MB. At 100,000 rows the adaptive fit used 20.30 MB and
still stored six neighbors per point. A point needing a very large
neighborhood can still require a full search. The temporary arrays for
these retries are private to each worker.

## Exactness and ties

A separate comparison found identical core distances and sorted MST edge
weights in all 20 cases. The benchmark checks both with a relative tolerance
of 1e-5. It also reports the adjusted Rand index (ARI) to compare partitions
independently of cluster numbering.

A shorter neighbor list can select a different edge among ties. Labels
and membership probabilities matched exactly for the unweighted, constant,
integer and single-small-weight cases. The remaining four distributions had
some changes to memberships and probabilities. Their ARI ranged from
0.9977 to 0.9996. Tests in `fast_hdbscan/tests/test_boruvka.py` compare
core distances and connectivity at all thresholds to a dense reference.

## Reproducing the comparison

From the project root, use a separate directory for the baseline and run
each checkout in a fresh process. This measures one pair of runs.

```sh
out=$(mktemp -d)
git archive 4c15438 fast_hdbscan | tar -x -C "$out"
export NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for algorithm in boruvka boruvka_sesqui; do
  python benchmarking/bench_weighted.py --algorithm "$algorithm" --memory \
    --repeats 9 --source "$out" --save "$out/refs"
  python benchmarking/bench_weighted.py --algorithm "$algorithm" --memory \
    --repeats 9 --check "$out/refs"
done
```

To repeat the 4,000-point memory check, add `--n 4000 --tiny-n 4000`
to both commands. Run `--n 100000 --tiny-n 100000` only on the adaptive
checkout without `--check` to avoid the large baseline allocation.
