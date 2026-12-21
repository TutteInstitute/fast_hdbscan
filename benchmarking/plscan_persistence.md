# PLSCAN persistence and layer selection

The baseline is `main` at `4c15438`. It already multiplies the whole lifetime
by the split weight. The new default sums size lifetimes. The optional
`persistence_measure="weighted"` keeps the corrected weighting. Both modes
score all birth and death thresholds and select the global maximum before
choosing additional layers.

## Primary clustering

For 50,000 points from `make_blobs(centers=12, random_state=42)`, the new
default selects seven clusters. Some generating groups overlap, and this
cut combines several of them. ARI is the adjusted Rand index against the
generating labels, including points labelled as noise.

| Measure | Clusters | Noise points | ARI | Layers | Thresholds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main | 611 | 30,083 | 0.0017 | 5 | 87 |
| Size | 7 | 3,281 | 0.5840 | 7 | 128 |
| Weighted | 611 | 30,083 | 0.0017 | 5 | 128 |

The following entries give median cluster count and median ARI over seeds
0 through 9. Counts exclude noise. The nested dataset follows the PLSCAN
tutorial, with eight subgroups in three larger groups. Its ARI uses the
eight subgroup labels. A coarser partition can also be meaningful.

| Data | Points | Main count / ARI | Size count / ARI | Weighted count / ARI |
| --- | ---: | ---: | ---: | ---: |
| 12 blobs | 50,000 | 852 / 0.0014 | 6.5 / 0.4734 | 852 / 0.0014 |
| Four separated blobs | 5,000 | 80 / 0.0067 | 4 / 1.0000 | 80 / 0.0067 |
| Four blobs of varying size and density | 6,500 | 107.5 / −0.0127 | 4 / 1.0000 | 107.5 / −0.0127 |
| Noisy moons | 5,000 | 31.5 / 0.0189 | 2 / 0.9996 | 31.5 / 0.0189 |
| Nested groups | 1,200 | 22.5 / 0.1026 | 8 / 0.9031 | 24 / 0.0763 |

The nested example shows why the weighted option can differ from main.
The highest score can occur at the first threshold, which a search for
interior peaks can miss.

Maximizing persistence alone cannot establish that meaningful clusters
exist. For a single Gaussian cloud of 50,000 points the median counts
were 660.5 on main, 729 with size and 660.5 with weighted persistence.
For 5,000 uniform points the corresponding counts were 101, 24.5 and 101.

## Warm performance

Each entry is the median of 30 fits in milliseconds at seed 42. The
benchmark alternates the order of the three modes, runs one fit at a time
and excludes compilation, data transfer and validation. The default limit
is ten layers. At a limit of three, all three modes returned three layers
on every input.

| Data | Main | Size | Weighted | Main, limit 3 | Size, limit 3 | Weighted, limit 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 blobs | 31.50 | 35.06 | 29.98 | 25.14 | 25.13 | 25.23 |
| Separated blobs | 3.26 | 3.59 | 3.10 | 2.81 | 2.81 | 2.76 |
| Varying blobs | 4.59 | 5.00 | 5.25 | 4.17 | 4.10 | 4.14 |
| Noisy moons | 3.92 | 4.32 | 3.86 | 3.08 | 2.99 | 3.06 |
| Nested groups | 1.68 | 1.69 | 1.56 | 1.37 | 1.34 | 1.36 |
| Gaussian | 26.93 | 29.05 | 27.14 | 21.46 | 21.56 | 21.28 |
| Uniform | 3.86 | 4.19 | 4.02 | 2.99 | 3.03 | 2.98 |

Size persistence returned one or two more layers than main on every
dataset at the default limit. On 12 blobs the extra work cost 3.56 ms
(11%). With the same three-layer limit, size fit times were within 3%
of main on all seven inputs.

Scoring the 12-blob barcode alone took 83 µs on main and 98 µs in both
new modes. The new trace includes 41 additional thresholds. On 10,000
synthetic intervals each spanning half the grid, time fell from 44.74 ms
to 0.73 ms. This stresses long intervals. The new implementation records
two changes per interval and takes a cumulative sum. These trace timings
are medians of three runs with 75 real or 15 synthetic repetitions per run.

## Reproduction

Measurements used macOS 26.5 arm64, Python 3.14.3, Numba 0.68.1,
NumPy 2.5.5 and scikit-learn 1.10.0. Inputs are two-dimensional float32
arrays. Use the same environment for both checkouts. Replace `../main`
with the path to the baseline source tree.

```sh
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
bench=benchmarking/bench_plscan_persistence.py
python "$bench" --source ../main
python "$bench"
python "$bench" --source ../main --seeds 10 --repeat 0
python "$bench" --seeds 10 --repeat 0
python "$bench" --compare ../main --repeat 30
python "$bench" --compare ../main --repeat 30 --max-layers 3
```
