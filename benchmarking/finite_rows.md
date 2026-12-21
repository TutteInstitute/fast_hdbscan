# Fully finite fits

Compared with `main` at `4c15438`, both estimators produced identical results
on all eight inputs. With bounds checking off, the largest increase was
0.039 ms (1.11%) for PLSCAN on 5,000 samples from 12 blobs. All 50,000-row cases
were within 0.4% of the baseline.

## Warm fit time

Each time is the median of three runs in milliseconds. Each run took the
median of 30 fits per checkout. Positive changes mean longer fits.

| Estimator | Input | Rows | Main (ms) | Branch (ms) | Change |
|---|---|---:|---:|---:|---:|
| HDBSCAN | Blobs | 5,000 | 2.8833 | 2.8869 | +0.12% |
| PLSCAN | Blobs | 5,000 | 3.5365 | 3.5757 | +1.11% |
| HDBSCAN | Normal | 50,000 | 18.2945 | 18.2459 | −0.27% |
| PLSCAN | Normal | 50,000 | 21.9738 | 22.0135 | +0.18% |
| HDBSCAN | Blobs | 50,000 | 21.6647 | 21.5826 | −0.38% |
| PLSCAN | Blobs | 50,000 | 25.9690 | 25.8829 | −0.33% |
| HDBSCAN | Constrained | 5,000 | 10.2964 | 10.2908 | −0.05% |
| PLSCAN | Constrained | 5,000 | 10.6984 | 10.6967 | −0.02% |

## With Numba bounds checking enabled

Medians from one additional run of 20 fits per checkout.

| Estimator | Input | Rows | Main (ms) | Branch (ms) | Change |
|---|---|---:|---:|---:|---:|
| HDBSCAN | Blobs | 5,000 | 4.1627 | 4.2237 | +1.46% |
| PLSCAN | Blobs | 5,000 | 4.9800 | 4.9874 | +0.15% |
| HDBSCAN | Normal | 50,000 | 24.7242 | 24.7814 | +0.23% |
| PLSCAN | Normal | 50,000 | 28.5181 | 28.5549 | +0.13% |
| HDBSCAN | Blobs | 50,000 | 32.1373 | 32.1815 | +0.14% |
| PLSCAN | Blobs | 50,000 | 36.4149 | 36.2941 | −0.33% |
| HDBSCAN | Constrained | 5,000 | 11.2330 | 11.2064 | −0.24% |
| PLSCAN | Constrained | 5,000 | 11.6972 | 11.6816 | −0.13% |

## Method

The benchmark uses two-dimensional finite `float32` inputs with seed 42.
Blobs have 12 centers. Normal samples come from a standard Gaussian.
Constrained fits use the smaller blobs dataset with Kruskal, `knn_k=16`
and 100 sparse pairwise constraints. Other cases use estimator defaults.

Each checkout runs in its own process. The script alternates which checkout
fits first, with one fit at a time. It times construction and fitting,
excluding data generation, constraint construction, JIT warmup and exports.
Before timing, it checks exact equality of labels, HDBSCAN probabilities
and exported MSTs, and all PLSCAN label layers, strengths and persistence
outputs. Small timing differences can vary across runs and machines.

Tested on macOS 26.5 arm64 with Python 3.14.3, Numba 0.68.1, NumPy 2.5.5,
SciPy 1.18.1 and scikit-learn 1.10.0. To reproduce, use a clean checkout of
the baseline at `../main` and run from the branch root.

```sh
export NUMBA_NUM_THREADS=4 NUMBA_DISABLE_JIT=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cache=$(mktemp -d)
for run in 1 2 3; do
    NUMBA_CACHE_DIR="$cache/normal" NUMBA_BOUNDSCHECK=0 \
        python benchmarking/bench_finite_rows.py --baseline ../main --repeat 30
done
NUMBA_CACHE_DIR="$cache/bounds" NUMBA_BOUNDSCHECK=1 \
    python benchmarking/bench_finite_rows.py --baseline ../main --repeat 20
```
