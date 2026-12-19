# End-to-end HDBSCAN and PLSCAN fits

For the dense, low-dimensional Euclidean inputs tested here, the fastest
choice was the opt-in leaf-query backend, `algorithm="boruvka_sesqui"`.
On 50,000 standard normal points in 2D it reduced the median complete fit
from 133 to 19 ms for HDBSCAN EOM and from 142 to 23 ms for PLSCAN.
The default backend also improved substantially. Equal-weight edge choices
can affect clustering, especially the layer PLSCAN selects.

## What changed

| Revision | Contents |
| --- | --- |
| `d1ca6df` | Local `main` before either optimization effort |
| `5863a3d` | MST branch with point-query and leaf-query Borůvka, WSPD/MemoGFK, and shared edge sorting |
| `dab8096` | Downstream optimization branch based on `e88f468`, already including both Borůvka backends and shared sorting |
| `88b54c9` | Combined code with the latest MemoGFK connectivity bounds and optimized downstream work |

The merge keeps `algorithm="boruvka"` as the default. Leaf query describes
the MST algorithm. HDBSCAN leaf describes the cluster selection method.
Either selection method works with all three backends.

## 50,000 points in 2D, four threads

Times are milliseconds per fit. Speedups divide the time on `main` by the
combined time in the preceding column. Each entry is the median of the three
per-seed medians, using five timed fits per seed.

| Data | Mode | Main | Default | Speedup | Leaf query | Speedup | WSPD | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | HDBSCAN EOM | 133.04 | 23.58 | 5.64× | 18.80 | 7.08× | 31.42 | 4.23× |
| Normal | HDBSCAN leaf | 130.84 | 23.38 | 5.60× | 18.68 | 7.00× | 31.08 | 4.21× |
| Normal | PLSCAN | 141.84 | 27.49 | 5.16× | 23.15 | 6.13× | 35.40 | 4.01× |
| Normal | PLSCAN, 100 requested | 229.97 | 26.12 | 8.80× | 21.34 | 10.78× | 33.91 | 6.78× |
| Blobs | HDBSCAN EOM | 154.62 | 30.43 | 5.08× | 19.48 | 7.94× | 32.06 | 4.82× |
| Blobs | HDBSCAN leaf | 150.51 | 31.26 | 4.81× | 19.52 | 7.71× | 31.99 | 4.71× |
| Blobs | PLSCAN | 173.73 | 38.40 | 4.52× | 24.97 | 6.96× | 37.74 | 4.60× |
| Blobs | PLSCAN, 100 requested | 234.52 | 34.83 | 6.73× | 22.60 | 10.38× | 34.98 | 6.71× |

## Downstream gains on the same MST backend

These are **complete fits** on the 50,000 normal 2D points, in milliseconds.
The MST branch uses the original downstream code. Each gain divides its
time by the combined fit time with the same backend. The post branch already
uses optimized Borůvka and the shared radix sort. Its leaf-query times were
within a few percent of the combined version on these inputs.

| Mode | Default on MST branch | Combined | Gain | Leaf query on MST branch | Post branch | Combined | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HDBSCAN EOM | 36.53 | 23.58 | 1.55× | 31.38 | 19.11 | 18.80 | 1.67× |
| HDBSCAN leaf | 32.56 | 23.38 | 1.39× | 27.78 | 19.28 | 18.68 | 1.49× |
| PLSCAN | 52.54 | 27.49 | 1.91× | 47.33 | 23.34 | 23.15 | 2.04× |
| PLSCAN, 100 requested | 135.86 | 26.12 | 5.20× | 133.75 | 22.03 | 21.34 | 6.27× |

## One million points in 2D, four threads

Times are medians in milliseconds over three complete fits on normal data
with seed 42. This size crosses the parallel radix-sort threshold for
unsorted inputs. The separate ordering check compared 999,999 raw edges and
the PLSCAN-normalized copies for both Borůvka implementations. All four
sorts were byte-identical to NumPy's ordering by weight and both endpoints,
including 173,432 adjacent equal weights in each run.

| Mode | Main | Default | Speedup | Leaf query | Speedup | WSPD | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HDBSCAN EOM | 4595.51 | 591.67 | 7.77× | 428.76 | 10.72× | 746.75 | 6.15× |
| HDBSCAN leaf | 4356.68 | 585.58 | 7.44× | 422.33 | 10.32× | 745.96 | 5.84× |
| PLSCAN | 5650.35 | 785.62 | 7.19× | 632.02 | 8.94× | 970.77 | 5.82× |
| PLSCAN, 100 requested | 7058.67 | 650.89 | 10.84× | 473.53 | 14.91× | 773.54 | 9.13× |

## Dimensions and threads

These medians use 50,000 normal points, seed 42 and five timed fits. Times
are milliseconds. The four-thread row here uses one seed for comparison
with the one- and eight-thread runs. WSPD was measured on four threads.

| Dimensions | Threads | Mode | Main | Default | Leaf query | WSPD | Leaf query vs main |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | HDBSCAN EOM | 349.84 | 54.60 | 40.38 | — | 8.66× |
| 2 | 1 | PLSCAN | 357.46 | 60.61 | 46.22 | — | 7.73× |
| 2 | 4 | HDBSCAN EOM | 133.04 | 23.70 | 18.71 | 31.42 | 7.11× |
| 2 | 4 | PLSCAN | 141.84 | 27.17 | 22.72 | 35.23 | 6.24× |
| 2 | 8 | HDBSCAN EOM | 111.55 | 20.70 | 16.88 | — | 6.61× |
| 2 | 8 | PLSCAN | 118.91 | 24.50 | 20.59 | — | 5.77× |
| 3 | 4 | HDBSCAN EOM | 142.23 | 28.83 | 22.22 | 61.96 | 6.40× |
| 3 | 4 | PLSCAN | 139.15 | 31.30 | 25.14 | 63.85 | 5.53× |
| 5 | 4 | HDBSCAN EOM | 166.60 | 58.44 | 45.33 | 649.94 | 3.68× |
| 5 | 4 | PLSCAN | 151.01 | 60.01 | 45.46 | 651.58 | 3.32× |

On the leaf-query backend, moving from one to four threads more than
halved the EOM time.
For EOM in 2D, doubling again to eight threads saved another 1.8 ms. WSPD
became more expensive at higher dimensions. In 5D it took about 650 ms for
EOM, compared with 45 ms for leaf query and 167 ms on `main`. The WSPD
results do not justify choosing it by default for these workloads.

## Output agreement

The combined test suite passed 722 tests with three existing skips.
The experiment covered 1,644 timed fits across four revisions, with a
separate untimed comparison fit for each case. **All 124 combined cases
matched the MST branch exactly for the same backend.** Another 48 cases on
the post branch matched the corresponding MST branch outputs. HDBSCAN checks
cover labels, probabilities, selected clusters, linkage, condensed records,
sorted MST and core distances. PLSCAN checks cover labels and strengths
across all layers, the selected layer, persistence curves and scores, and
ordered layer-tree relationships.

Comparisons with `main` need a different interpretation. All tested core
distances matched exactly. Both Borůvka variants matched the sorted MST
weights on `main` exactly. The largest relative difference in WSPD edge
weights was 1.07 × 10⁻⁷. Different endpoints can yield equally weighted
trees. Additionally, `main` sorted PLSCAN edges by weight alone. The shared
sort now breaks ties by source and destination. Both decisions can change
clusters.

The adjusted Rand index (ARI) compares final partitions independently of
cluster numbering, with noise included as one label. An ARI of 1 means
identical partitions. On the million-point input, both Borůvka variants
scored 0.994 for EOM, 0.992 for leaf, 0.973 for PLSCAN and 0.999 for
PLSCAN with 100 requested. A requested count does not guarantee an exact
count. The requested-count fit selected a layer with 66 clusters in all
million-point comparisons.

A separate PLSCAN replay held the raw `main` MST fixed. With the previous
weight-only ordering, the combined downstream implementation reproduced
the original outputs on all 18 replays. Changing just the sort keys on
50,000 normal points in 2D (seed 42) changed the noise status of 3,688
points. The ARI was 0.813. Changing the MST next while retaining the new
ordering changed noise status for 27 points. The two independent
end-to-end fits differed on 3,689 noise assignments, with 750 clusters on
`main` and 525 on the combined branch. Individual changes can overlap.
On the 5D input, changing just the sort keys gave an ARI of 0.673 and the
end-to-end ARI was 0.676 for default Borůvka. Check label stability on
representative inputs before relying on the new ordering for existing
PLSCAN analyses.

## Measurement method

The machine was an Apple M2 Max running macOS on arm64, Python 3.14.3,
NumPy 2.5.5, Numba 0.68.1 and scikit-learn 1.9.1. The benchmark ran one checkout
at a time. All revisions used the same native Python environment.
Runs used the same seeded float32 arrays, either standard normal data or 12
Gaussian blobs with standard deviation 0.5. Both minimum samples and minimum
cluster size were 5. PLSCAN allowed up to 10 layers. The requested-count
mode set `base_n_clusters=100`, an approximate target for the base layer.

Each measured call constructs a fresh estimator and runs its complete
`.fit(X)`. This includes validation, neighbor search, MST construction,
edge sorting, linkage, cluster selection, and creation of the fitted
attributes. PLSCAN also builds the full layer tree. Input generation, imports,
JIT warm-up, reference checks and disk I/O are outside the timer. Each
combination runs once before timing. The benchmark shuffles the order of
the modes and backends within each repetition. Separate checkouts run
sequentially, so small differences may reflect machine load or scheduling.

The [downstream benchmark](post_mst.md) isolates the computation after
sorting and includes a separate study of first-call compilation and cache reuse.

## Reproduce

Run from the combined checkout using a Python environment with the project
dependencies. The script imports each version from a separate source tree and
checks its import path. A new process handles each checkout. These commands
save full outputs in temporary directories. The million-point run needs
several GB of temporary disk space.

```bash
set -e
out=$(mktemp -d)
export NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_CACHE_DIR="$out/cache"
for rev in d1ca6df 5863a3d dab8096; do
    mkdir "$out/$rev"
    git archive "$rev" fast_hdbscan | tar -x -C "$out/$rev"
done

bench=(python benchmarking/bench_end_to_end.py)
function run_comparison() {
    local group="$1"
    shift
    "${bench[@]}" --source "$out/d1ca6df" --output "$out/$group-main.json" \
        --save "$out/main-refs" "$@"
    "${bench[@]}" --source "$out/5863a3d" --output "$out/$group-mst.json" \
        --baseline "$out/main-refs" --save "$out/mst-refs" \
        --algorithms "${backends[@]}" "$@"
    "${bench[@]}" --output "$out/$group-combined.json" \
        --baseline "$out/main-refs" --check "$out/mst-refs" \
        --algorithms "${backends[@]}" "$@"
}

backends=(boruvka boruvka_sesqui wspd)
run_comparison primary --seeds 42 43 44
"${bench[@]}" --source "$out/dab8096" --output "$out/primary-post.json" \
    --baseline "$out/main-refs" --check "$out/mst-refs" \
    --algorithms boruvka boruvka_sesqui --seeds 42 43 44
run_comparison large --n 1000000 --datasets normal --repeats 3
backends=(boruvka boruvka_sesqui)
run_comparison scale --datasets normal --threads 1 8
run_comparison dims --datasets normal --dimensions 3 5
for version in mst combined; do
    if [[ "$version" == mst ]]; then
        flags=(--source "$out/5863a3d" --save "$out/mst-refs")
    else
        flags=(--check "$out/mst-refs")
    fi
    "${bench[@]}" "${flags[@]}" --baseline "$out/main-refs" \
        --output "$out/wspd-$version.json" --algorithms wspd \
        --datasets normal --dimensions 3 5
done
```

The JSON includes each repetition, the median in milliseconds, cluster and
layer counts, and the comparisons with the selected reference runs.
