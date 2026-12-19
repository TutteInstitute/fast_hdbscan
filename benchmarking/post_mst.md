# HDBSCAN and PLSCAN after MST sorting

The benchmark compares `e88f468` with `011c4c9` on an Apple M2 Max running
Python 3.14.3, NumPy 2.5.5, Numba 0.68.1 and scikit-learn 1.9.1. Both versions
use the same Borůvka implementation and edge sort.

## 50,000 points on four Numba threads

Times are medians in milliseconds over seven warm runs. Inputs are two-dimensional
float32 samples generated with seed 42, either standard normal or 12 Gaussian
blobs. Both minimum samples and minimum cluster size are 5. The default
PLSCAN fits produced four layers on normal data and five on blobs.

| Data | Estimator | Downstream before | Downstream after | Speedup | Full fit before | Full fit after | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | HDBSCAN EOM | 15.35 | 2.27 | 6.77× | 36.21 | 22.81 | 1.59× |
| Normal | HDBSCAN leaf | 11.38 | 1.90 | 5.99× | 32.32 | 22.53 | 1.43× |
| Normal | PLSCAN | 30.85 | 6.26 | 4.93× | 51.72 | 27.10 | 1.91× |
| Normal | PLSCAN, `base_n_clusters=100` | 110.42 | 4.55 | 24.26× | 132.94 | 25.15 | 5.29× |
| Blobs | HDBSCAN EOM | 14.65 | 1.76 | 8.31× | 42.02 | 29.58 | 1.42× |
| Blobs | HDBSCAN leaf | 9.84 | 1.86 | 5.30× | 37.80 | 30.09 | 1.26× |
| Blobs | PLSCAN | 38.48 | 7.51 | 5.12× | 66.04 | 35.24 | 1.87× |
| Blobs | PLSCAN, `base_n_clusters=100` | 95.27 | 4.61 | 20.68× | 126.15 | 32.05 | 3.94× |

On normal data, condensation dropped from 6.37 to 0.39 ms and EOM selection
from 3.49 to 0.19 ms. The PLSCAN layer tree dropped from 12.88 to 2.75 ms.
Counting surviving splits directly reduced the search for 100 clusters from
97.26 to 1.13 ms. The search still labels both candidates when their counts
are equally close to the requested count.

### First calls

A separate four-thread run on the normal data started with empty caches for
the downstream kernels and cached MST code. The first EOM fit with a
precomputed MST took 6.67 s before and 2.82 s after. Default PLSCAN took
4.85 s and 4.64 s. Invoking requested-count PLSCAN immediately after default
PLSCAN increased from 1.31 s to 1.78 s on that first call. These are single
observations that include compilation and edge sorting. They depend on the
order in which the functions are first invoked.

## One million normal points on one thread

These figures use three warm runs with the same generator and parameters.
Peak allocations are measured separately with `tracemalloc` and exclude the
prepared input arrays. The figures describe traced allocations during the
downstream call. Process memory also includes the compiler and runtime.

| Estimator | Before (ms) | After (ms) | Speedup | Peak before (MB) | Peak after (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| HDBSCAN EOM | 385.59 | 62.59 | 6.16× | 146.92 | 122.92 |
| HDBSCAN leaf | 308.16 | 66.55 | 4.63× | 146.97 | 122.97 |
| PLSCAN | 1797.40 | 411.77 | 4.37× | 213.93 | 185.94 |
| PLSCAN, `base_n_clusters=100` | 3549.02 | 132.04 | 26.88× | 158.80 | 121.03 |

Building the eight-layer PLSCAN tree still took 292 ms on one thread. Each
upper layer retains its original argsort order so parent assignment and child
order match the baseline. For at least three layers and 10,000 samples,
multiple workers can order independent layers in batches of up to four.

## Reproducing the comparison

Run the current benchmark script from the optimized checkout. Set `BASE` to
a source directory containing the baseline revision. The Python environment
must contain the project dependencies. Use separate Numba cache directories.

```sh
out=$(mktemp -d)
NUMBA_CACHE_DIR="$out/jit-base" python benchmarking/bench_post_mst.py \
  --source "$BASE" --save "$out/refs" --output "$out/base.json" \
  --n 50000 --threads 4 --repeats 7 --fit
NUMBA_CACHE_DIR="$out/jit-new" python benchmarking/bench_post_mst.py \
  --check "$out/refs" --output "$out/new.json" \
  --n 50000 --threads 4 --repeats 7 --fit
```

For the large run, use `--n 1000000 --threads 1 --datasets normal --repeats 3`
in both commands and omit `--fit`. The JSON records individual timings, peak
allocations and the first call including edge sorting and any compilation.

The script replays the same raw edges and core distances for both versions.
It warms each estimator with its own sort, then reuses the sorted array for
timings. PLSCAN still normalizes a fresh copy of the weights every run. Input
validation, normalization and estimator output conversion count toward
downstream time. Stage timings are collected separately. With `--fit` the
script also runs the complete estimator, including MST construction and sorting.

Exact comparisons cover labels, strengths, linkage and condensed rows,
selected cluster IDs, PLSCAN layers, persistence curves, best-layer results
and ordered tree relationships. These measurements reflect one machine and
seed. Thread scheduling, hierarchy shape and the number of layers affect
absolute timings.
