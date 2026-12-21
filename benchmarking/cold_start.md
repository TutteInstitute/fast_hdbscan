# Cold start and warm fits

## Startup

Each row uses a fresh process and an empty Numba cache for each checkout.
Times are in seconds, excluding dependency imports. The last column
compares the time from the start of the package import through the end
of the first fit.

| First estimator | Main import | Branch import | Main fit | Branch fit | Main total | Branch total | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HDBSCAN | 45.61 | 15.73 | 3.57 | 2.44 | 49.19 | 18.17 | -63.1% |
| PLSCAN | 45.35 | 15.59 | 4.88 | 3.69 | 50.23 | 19.28 | -61.6% |

On Python 3.10.13 with Numba 0.56.0, NumPy 1.22.4 and scikit-learn
1.6.1, the branch imported in 26.34 s. The first HDBSCAN fit took
3.17 s and the subsequent PLSCAN fit took 2.16 s.
The 0.56.0 timings are for the branch alone.

## Warm fit times

All 16 comparisons passed the exact output checks. The tables show median
fit times in milliseconds. Here, k is the estimator's `min_samples`.

| Estimator | Points | Dimensions | Distribution | k | Main ms | Branch ms | Change |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| HDBSCAN | 1,000 | 2 | normal | 5 | 0.730 | 0.724 | -0.8% |
| PLSCAN | 1,000 | 2 | normal | 5 | 0.795 | 0.789 | -0.7% |
| HDBSCAN | 50,000 | 2 | normal | 5 | 18.799 | 18.260 | -2.9% |
| PLSCAN | 50,000 | 2 | normal | 5 | 22.523 | 22.269 | -1.1% |
| HDBSCAN | 50,000 | 2 | blobs | 5 | 23.328 | 22.109 | -5.2% |
| PLSCAN | 50,000 | 2 | blobs | 5 | 27.778 | 27.239 | -1.9% |
| HDBSCAN | 50,000 | 3 | normal | 9 | 24.478 | 23.777 | -2.9% |
| HDBSCAN | 50,000 | 2 | ties | 5 | 37.564 | 33.294 | -11.4% |
| HDBSCAN | 50,000 | 3 | blobs | 15 | 42.990 | 38.815 | -9.7% |
| HDBSCAN | 50,000 | 2 | normal | 1 | 19.706 | 19.161 | -2.8% |

A second pass reused populated disk caches and launched the branch
process first. All 16 outputs matched again. On the 50,000-point cases,
the branch ranged from 2.0% faster to 0.8% slower. The largest slowdown
across all cases in that pass was 0.013 ms on the 1,000-point HDBSCAN
fit (0.732 vs 0.719 ms). The larger speedups in the table did not
repeat consistently.

## First use of other strategies

These HDBSCAN cases run in sequence after the warm benchmarks above.
First use includes any additional compilation needed at that point.
Shared kernels can already be available from an earlier case. The new
dispatch moves the cost of the specialized searches to the workloads
that use them. The two rightmost timing columns exclude that cost.

| Case | Points | Dimensions | k | Main first s | Branch first s | Main warm ms | Branch warm ms | Warm change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted | 12,000 | 2 | 5 | 0.903 | 4.779 | 6.001 | 5.911 | -1.5% |
| Wider list | 15,000 | 2 | 16 | 0.009 | 3.710 | 8.589 | 8.462 | -1.5% |
| Heap | 15,000 | 2 | 65 | 0.027 | 1.377 | 27.142 | 26.907 | -0.9% |
| 5D blobs | 10,000 | 5 | 15 | 0.009 | 4.130 | 8.694 | 8.663 | -0.4% |
| 10D normal | 4,000 | 10 | 5 | 0.007 | 4.140 | 6.445 | 6.347 | -1.5% |
| Leaf traversal | 50,000 | 2 | 5 | 4.784 | 4.309 | 19.018 | 18.532 | -2.6% |

## Method

These results compare `main` at `4c15438` with the cold-start branch on
macOS 26.5 arm64. Both use Python 3.14.3, Numba 0.68.1, NumPy 2.5.5,
scikit-learn 1.10.0 and four Numba threads.

The timer separates dependency imports from importing `fast_hdbscan`.
Each estimator fits the same 1,000 standard normal 2D float32 points
with its default parameters. Two runs
reverse the estimator order so each first fit is measured before the
other estimator can compile shared functions.

For each warm case, the driver first fits once per checkout and checks the
shapes, dtypes and bytes of labels, plus HDBSCAN probabilities, core
distances, neighbors and MST edges, or PLSCAN membership strengths and
layers. It then alternates which process goes first across 24 pairs of fits.
Each fit creates a new estimator. Input generation, output checks and
interprocess communication are outside the timer. The reported change
compares the two medians. Small differences can vary between runs.

Run from the candidate checkout with the baseline in `../main`.

```sh
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmarking/bench_cold_start.py --baseline ../main --extended
python benchmarking/bench_cold_start.py --baseline ../main --first PLSCAN --repeat 0
```
