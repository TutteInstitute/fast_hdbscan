"""Tests of the recommendation logic, independent of MST timings."""

import numpy as np
import pytest
from sklearn.neighbors import KDTree

from benchmarking.mst_probe import probe_mst, recommend_mst


@pytest.mark.parametrize("dimension", [2, 7, 20])
@pytest.mark.parametrize("cutoff", [120, 210])
def test_against_one_batch(dimension, cutoff):
    # Reconstruct the disjoint subsamples and count calls independently.
    seed = 7
    x = np.random.default_rng(42).standard_normal((12345, dimension)).astype(np.float32)
    x.setflags(write=False)
    rows = np.random.default_rng(seed).choice(len(x), 9216, replace=False)
    tree = KDTree(x[rows[:8192]], leaf_size=4)
    tree.reset_n_calls()
    tree.query(x[rows[8192:8448]], k=1)
    size = 1024 if 0.8 * cutoff <= tree.get_n_calls() / 256 <= 1.2 * cutoff else 256
    tree.reset_n_calls()
    tree.query(x[rows[8192 : 8192 + size]], k=1)
    score = tree.get_n_calls() / size
    algorithm = "boruvka_sesqui" if score <= cutoff else "boruvka_nndescent"
    full = probe_mst(x, cutoff=cutoff, seed=seed, early_exit=False)
    assert full == (algorithm, score, size)
    fast = probe_mst(x, cutoff=cutoff, seed=seed)
    assert fast == probe_mst(x, cutoff=cutoff, seed=seed)
    assert fast.algorithm == full.algorithm
    if fast.queries < full.queries:
        assert fast.distances_per_query * fast.queries > 1.2 * cutoff * 256
    else:
        assert fast == full


def test_obvious_cases():
    x = np.random.default_rng(42).normal(size=(15000, 20))
    assert probe_mst(x[:, :2]).algorithm == "boruvka_sesqui"
    high = probe_mst(x)
    assert high.algorithm == "boruvka_nndescent"
    assert high.queries < 256


def test_boolean_features():
    x = np.random.default_rng(42).integers(2, size=(10000, 8), dtype=bool)
    assert probe_mst(x) == probe_mst(x.astype(np.float32))


@pytest.mark.parametrize(
    "x",
    [np.zeros(10000), np.ones((20, 4)), np.zeros((10000, 0)), np.full((10000, 1), "a")],
)
def test_invalid_input(x):
    with pytest.raises(ValueError):
        probe_mst(x)


@pytest.mark.parametrize("cutoff", [-1, 0, np.inf, np.nan])
def test_invalid_cutoff(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        probe_mst(np.zeros((10000, 2)), cutoff=cutoff)


@pytest.mark.parametrize("dimension", [2, 6, 7, 20])
def test_shared_probe_matches_separate_decisions(dimension):
    x = np.random.default_rng(12).normal(size=(12000, dimension))
    for seed in (0, 1):
        low = probe_mst(x, seed=seed, cutoff=120).algorithm
        high = probe_mst(x, seed=seed, cutoff=210).algorithm
        assert recommend_mst(x, seed=seed) == (low if low == high else None)
