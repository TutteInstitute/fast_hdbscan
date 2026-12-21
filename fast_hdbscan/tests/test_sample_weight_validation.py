"""Check the input contract before sample weights reach compiled kernels."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from fast_hdbscan import HDBSCAN, PLSCAN, fast_hdbscan
from fast_hdbscan.hdbscan import _check_sample_weight, compute_minimum_spanning_tree


X, _ = make_blobs(80, centers=3, random_state=23)
BACKENDS = ["boruvka", "boruvka_sesqui", "auto", "kruskal"]


def options(algorithm):
    return dict(algorithm=algorithm, knn_k=12 if algorithm == "kruskal" else None)


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
@pytest.mark.parametrize("algorithm", BACKENDS)
def test_readonly_weight_input(estimator, algorithm):
    weights = np.resize(np.array([0, 1, 2, 1], dtype=np.float32), len(X))
    original = weights.copy()
    weights.flags.writeable = False
    fit = estimator(**options(algorithm)).fit(X, sample_weight=weights)
    expected = estimator(**options(algorithm)).fit(X, sample_weight=original.copy())
    np.testing.assert_array_equal(fit.labels_, expected.labels_)
    np.testing.assert_array_equal(weights, original)
    assert not weights.flags.writeable


@pytest.mark.parametrize("algorithm", BACKENDS)
def test_mst_accepts_readonly_float32(algorithm):
    weights = np.ones(len(X), dtype=np.float32)
    weights.flags.writeable = False
    _, _, core = compute_minimum_spanning_tree(
        X, min_samples=4, sample_weights=weights, **options(algorithm)
    )
    assert np.isfinite(core).all()
    assert not weights.flags.writeable


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, -np.inf, 1e100])
@pytest.mark.parametrize("scalar", [True, False])
def test_invalid_weights(value, scalar):
    weights = value if scalar else np.r_[value, np.ones(len(X) - 1)]
    for estimator in (HDBSCAN, PLSCAN):
        with pytest.raises(ValueError, match="finite and non-negative"):
            estimator().fit(X, sample_weight=weights)
    with pytest.raises(ValueError, match="finite and non-negative"):
        fast_hdbscan(X, sample_weights=weights)
    for algorithm in BACKENDS:
        with pytest.raises(ValueError, match="finite and non-negative"):
            compute_minimum_spanning_tree(
                X, min_samples=3, sample_weights=weights, **options(algorithm)
            )


def test_valid_input_reused_and_zero_mass_rejected():
    weights = np.ones(len(X), dtype=np.float32)
    assert _check_sample_weight(weights, X, np.float32) is weights
    np.testing.assert_array_equal(_check_sample_weight(1, X, np.float32), weights)
    for value in (0, np.zeros(len(X))):
        with pytest.raises(ValueError, match="non-zero"):
            _check_sample_weight(value, X, np.float32)
    with pytest.raises(ValueError, match="shape"):
        _check_sample_weight(weights[:-1], X, np.float32)
