"""Estimate KD-tree pruning on a small, repeatable sample.

The two cutoffs were calibrated with dense Euclidean data, four threads
and min_samples=9. Neither is a guarantee on other inputs or hardware.
"""
from typing import NamedTuple

import numpy as np
from sklearn.neighbors import KDTree

_REFERENCE = 8192
_INITIAL = 256
_MAX_QUERIES = 1024
# Between the nearest synthetic calibration cases, 186 and 236 calls/query.
CUTOFF = 210.0
# Second calibration using the original and eight additional real inputs.
_REAL_CUTOFF = 120.0


class ProbeResult(NamedTuple):
    algorithm: str
    distances_per_query: float
    queries: int


def recommend_mst(x, *, seed=0):
    """Return an algorithm if two calibrations agree, otherwise None.

    Both checks share one sample and tree. Disagreement marks cases
    where the calibration data leave the faster choice uncertain.
    To force a decision, call probe_mst with one cutoff.
    """
    low, high = _probe(x, seed, (_REAL_CUTOFF, CUTOFF), True)
    return low.algorithm if low.algorithm == high.algorithm else None


def probe_mst(x, *, seed=0, early_exit=True, cutoff=CUTOFF):
    """Recommend a backend using disjoint reference and query rows.

    Pass a dense numeric NumPy array with observations in rows. Only the
    sampled rows are read. The score counts point distances per evaluated
    query. Lower scores indicate more effective KD-tree pruning. Close
    calls are less decisive. The score is not an elapsed-time prediction.

    Early exit only skips queries once the decision is fixed. Disable it
    to compare scores on the full probe across datasets. Vary seed to
    check sensitivity to the choice of rows. The synthetic calibration
    gave 210. Calibration on real data suggested 120. Both
    thresholds depend on the hardware and workload.
    """
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    return _probe(x, seed, (cutoff,), early_exit)[0]


def _probe(x, seed, cutoffs, early_exit):
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.dtype.kind not in "fiub":
        raise ValueError("Expected a dense two-dimensional real numeric array")
    count = _REFERENCE + _MAX_QUERIES
    if len(x) < count or x.shape[1] == 0:
        raise ValueError(f"Need at least {count} rows and one feature")

    # Self matches make a 1-NN search trivial. Small leaves and k=1 let
    # this small tree probe finer neighborhoods than a 9-NN search.
    rows = np.random.default_rng(seed).choice(len(x), count, replace=False)
    tree = KDTree(x[rows[:_REFERENCE]], leaf_size=4)
    queries = rows[_REFERENCE:]
    tree.reset_n_calls()
    upper = 1.2 * max(cutoffs)
    start = 0
    stops = (16, 32, 64, 128, _INITIAL) if early_exit else (_INITIAL,)
    for end in stops:
        tree.query(x[queries[start:end]], k=1, return_distance=False)
        # Even zero work on the remaining queries cannot bring the
        # cumulative count back into the second-pass interval.
        if tree.get_n_calls() > upper * _INITIAL:
            result = ProbeResult("boruvka_nndescent", tree.get_n_calls() / end, end)
            return (result,) * len(cutoffs)
        start = end

    # Keep the initial score for cutoffs that already have a decision.
    initial = tree.get_n_calls() / _INITIAL
    refine = [0.8 * c <= initial <= 1.2 * c for c in cutoffs]
    if any(refine):
        tree.query(x[queries[_INITIAL:]], k=1, return_distance=False)

    results = []
    for cutoff, more in zip(cutoffs, refine):
        size = _MAX_QUERIES if more else _INITIAL
        score = tree.get_n_calls() / size if more else initial
        algorithm = "boruvka_sesqui" if score <= cutoff else "boruvka_nndescent"
        results.append(ProbeResult(algorithm, score, size))
    return tuple(results)
