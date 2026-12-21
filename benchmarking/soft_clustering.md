# Soft membership with duplicate points

`all_points_membership_vectors` on `main` at `4c15438` produced NaNs when
zero distances gave both sides of a density ratio infinite lambda. The
fix treats those equal densities as a ratio of one. For positive finite
numerators, the calculation still uses ordinary division.

## Warm membership calculation

Each dataset has 4,096 two-dimensional float32 points. The ordinary cases
use Gaussian groups on a grid, with standard deviation 0.3, spacing 10 and
seed 42. The mixed case replaces all points in 12 of 16 groups with their
respective centers. The last case replaces all 16 groups. Each fit uses
`min_samples=5`, `min_cluster_size=40` and `prediction_data=True`.

| Input | Main (ms) | Fixed (ms) | Change | Invalid rows on main | Invalid rows after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary, 16 groups | 3.0768 | 3.0854 | +0.28% | 0 | 0 |
| Ordinary, 64 groups | 10.2262 | 10.2368 | +0.10% | 0 | 0 |
| Mixed | 6.6502 | 6.7723 | +1.84% | 3,072 | 0 |
| All groups duplicated | 7.6986 | 7.8641 | +2.15% | 4,096 | 0 |

An invalid row has at least one non-finite entry. The benchmark checks
that every fixed row is finite and nonnegative, with total membership at
most one within rounding tolerance. It checks that the duplicated groups
receive full membership and compares all previously finite rows with main
at relative tolerance `1e-12` and absolute tolerance `1e-15`.

The table reports the median of three runs, each taking the median of 60
warm calls. The two checkouts run in isolated processes and alternate
which one goes first. Only one call runs at a time. Timings exclude model
fitting, compilation, process communication and correctness checks.
Ordinary timings differed by less than 0.5% in each run. The extra
handling of infinite lambdas cost about 0.12–0.17 ms on the duplicate cases.

## Reproduction

Measurements used macOS 26.5 arm64, Python 3.14.3, NumPy 2.5.5, Numba
0.68.1 and scikit-learn 1.10.0. Run from this branch with the baseline
checkout at `../main`. The benchmark verifies that both Numba kernels
compiled in nopython mode.

```sh
export NUMBA_DISABLE_JIT=0 NUMBA_NUM_THREADS=4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for run in 1 2 3
do
    python benchmarking/bench_soft_clustering.py --baseline ../main --repeat 60
done
```
