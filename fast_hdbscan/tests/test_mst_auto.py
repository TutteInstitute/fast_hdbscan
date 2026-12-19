"""Automatic MST selection across both public estimators."""

import numba
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs

from fast_hdbscan import HDBSCAN, PLSCAN
from fast_hdbscan import hdbscan as mst


@pytest.mark.parametrize(
    "n,d,k,expected",
    [
        (999, 2, 5, "boruvka"),
        (1000, 4, 5, "boruvka_sesqui"),
        (999, 5, 1, "boruvka"),
        (1000, 5, 1, "boruvka_sesqui"),
        (1999, 5, 2, "boruvka"),
        (2000, 5, 2, "boruvka_sesqui"),
        (191, 6, 5, "boruvka"),
        (192, 6, 5, "boruvka_sesqui"),
        (192, 30, 5, "boruvka_sesqui"),
    ],
)
def test_auto_cutoffs(n, d, k, expected):
    assert mst._auto_boruvka_algorithm(n, d, k, None) == expected


@pytest.fixture
def exact_calls(monkeypatch):
    # Tied weights and even identical trees need not reveal which search ran.
    calls = []

    def record(name, search):
        def wrapper(*args, **kwargs):
            calls.append(name)
            return search(*args, **kwargs)

        return wrapper

    for name in ("boruvka", "boruvka_sesqui"):
        attr = "parallel_" + name
        monkeypatch.setattr(mst, attr, record(name, getattr(mst, attr)))
    return calls


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_auto_refit(estimator, exact_calls):
    x, _ = make_blobs(n_samples=1000, n_features=5, random_state=3)
    model = estimator(min_samples=1, algorithm="auto")
    model.fit(x)
    model.set_params(min_samples=None if estimator is HDBSCAN else 5).fit(x)
    assert model.get_params()["algorithm"] == "auto"
    assert exact_calls == ["boruvka_sesqui", "boruvka"]


@pytest.mark.parametrize(
    "n,d,expected",
    [
        (803, 3, "boruvka"),
        (4097, 4, "boruvka_sesqui"),
        (4097, 5, "boruvka_sesqui"),
        (2053, 8, "boruvka_sesqui"),
    ],
)
@pytest.mark.parametrize("weighted", [False, True])
def test_auto_exact_parallel_determinism(n, d, expected, weighted):
    x, _ = make_blobs(n_samples=n, n_features=d, random_state=4)
    x[::13] = x[1]
    weights = None
    if weighted:
        weights = (
            np.random.default_rng(42).choice([0, 0.5, 1, 2], size=n).astype(np.float32)
        )

    def fit(cls, algorithm):
        return cls(min_samples=5, algorithm=algorithm).fit(x, sample_weight=weights)

    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        raw = mst.compute_minimum_spanning_tree(
            x, min_samples=5, algorithm=expected, sample_weights=weights
        )
        reference = fit(HDBSCAN, expected)
        layers = fit(PLSCAN, expected)
        for workers in (1, 2, 4):
            numba.set_num_threads(min(workers, numba.config.NUMBA_NUM_THREADS))
            result = mst.compute_minimum_spanning_tree(
                x, min_samples=5, algorithm="auto", sample_weights=weights
            )
            for actual, baseline in zip(result, raw):
                np.testing.assert_array_equal(actual, baseline)
            auto = fit(HDBSCAN, "auto")
            for attr in (
                "labels_",
                "probabilities_",
                "_min_spanning_tree",
                "_core_distances",
                "_neighbors",
            ):
                np.testing.assert_array_equal(
                    getattr(auto, attr), getattr(reference, attr)
                )
            auto = fit(PLSCAN, "auto")
            for attr in (
                "labels_",
                "membership_strengths_",
                "cluster_layers_",
                "membership_strength_layers_",
                "layer_persistence_scores_",
                "min_cluster_sizes_",
            ):
                np.testing.assert_array_equal(
                    getattr(auto, attr), getattr(layers, attr)
                )
    finally:
        numba.set_num_threads(threads)


def test_auto_preserves_exact_dispatch_exceptions(exact_calls):
    x = np.random.default_rng(1).normal(size=(200, 31))
    weights = np.ones(len(x), dtype=np.float32)
    mst.compute_minimum_spanning_tree(x[:, :30], algorithm="auto")
    mst.compute_minimum_spanning_tree(x, sample_weights=weights, algorithm="auto")
    mst.compute_minimum_spanning_tree(x[:, :30], knn_k=25, algorithm="auto")
    mst.compute_minimum_spanning_tree(x, algorithm="boruvka_sesqui")
    assert exact_calls == ["boruvka_sesqui", "boruvka", "boruvka", "boruvka_sesqui"]


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_auto_weighted_above_30d(estimator, exact_calls):
    x, _ = make_blobs(n_samples=256, n_features=31, random_state=12)
    weights = np.resize([0, 0.5, 1, 2], len(x))
    auto = estimator(algorithm="auto").fit(x, sample_weight=weights)
    default = estimator().fit(x, sample_weight=weights)
    assert exact_calls == ["boruvka", "boruvka"]
    np.testing.assert_array_equal(auto.labels_, default.labels_)


@pytest.mark.parametrize("estimator", [HDBSCAN, PLSCAN])
def test_auto_precomputed_and_constraints(estimator, exact_calls):
    x, _ = make_blobs(n_samples=80, random_state=0)
    graph = csr_matrix(cdist(x, x))
    default = estimator(metric="precomputed").fit(graph)
    auto = estimator(metric="precomputed", algorithm="auto").fit(graph)
    np.testing.assert_array_equal(auto.labels_, default.labels_)
    assert not exact_calls
    with pytest.raises(ValueError, match="kruskal"):
        estimator(algorithm="auto", cannot_link=graph).fit(x)
