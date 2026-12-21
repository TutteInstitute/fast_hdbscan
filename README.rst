.. -*- mode: rst -*-

.. image:: doc/hdbscan_logo.png
  :width: 600
  :alt: HDBSCAN logo
  :align: center

======================
Fast Multicore HDBSCAN
======================

The ``fast_hdbscan`` library provides an implementation of the HDBSCAN clustering algorithm designed specifically
for high performance on multicore machine. The algorithm runs in parallel and can make
effective use of as many cores as you wish to throw at a problem. It is thus ideal for large SMP systems, and even
modern multicore laptops.

This library provides a
re-implementation of a subset of the HDBSCAN algorithm that is compatible with the
`hdbscan <https://github.com/scikit-learn-contrib/hdbscan>`_ library. There are specific optimizations for data that is Euclidean and
low dimensional, other distance metrics and high dimensional data fallback to alternative parallel approaches that are faster than the
hdbscan library, but not necessarily as performant as the highly optimized low-dimensional Euclidean case. 
The primary advantages of this library over the standard ``hdbscan`` library are:


 * this library can easily use all available cores to speed up computation;
 * this library has much faster implementations of tree condensing and cluster extraction;
 * this library is much simpler and more approachable for extending or using components from;
 * this library is built on numba and has less issues with binaries and compilation.
 * this library provides features such as semi-supervision, linking constraints, sample weights, and branch detection from FLASC, and an implemntation of PLSCAN.

This library does not support *all* the features and input formats available in the hdbscan library, but covers the most common use cases. 

This library does support a number of research extensions to HDBSCAN including branch detection
from `FLASC <https://peerj.com/articles/cs-2792/>`_ and the semi-supervised clustering methods, 
as well as support for sample weights.

As a bonus this library also provides an easy to use implementation of the
`PLSCAN <https://arxiv.org/abs/2512.16558>`_ algorithm for automated cluster 
resolution selection and layered clustering.

-----------
Basic Usage
-----------

The ``fast_hdbscan`` library follows the ``hdbscan`` library in using the sklearn API. You can use the ``fast_hdbscan``
class ``HDBSCAN`` exactly as you would that of the ``hdbscan`` library with the caveat that ``fast_hdbscan`` only
supports a subset of the parameters and options of ``hdbscan``. Nonetheless, if you have low-dimensional
Euclidean data (e.g. the output of UMAP), you can use this library as a straightforward drop in replacement for
``hdbscan``:

.. code:: python

    import fast_hdbscan
    from sklearn.datasets import make_blobs

    data, _ = make_blobs(1000)

    clusterer = fast_hdbscan.HDBSCAN(min_cluster_size=10)
    cluster_labels = clusterer.fit_predict(data)

Missing rows and cannot-link constraints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HDBSCAN`` and ``PLSCAN`` exclude dense rows containing NaN or infinity before
clustering. They restore those rows with label ``-1`` and zero membership
strength in every layer. One finite row gives all noise. With no finite
rows the estimators raise ``ValueError``. Precomputed graphs still require
finite, non-negative stored edge weights.

Pass sample weights, constraints and any HDBSCAN supervision labels in the
original row order. For dense fits, HDBSCAN treats non-finite labels as
unlabelled. The endpoints exported by ``HDBSCAN.minimum_spanning_tree_`` use
the original indices. Excluded rows have no edges.

With ``algorithm="kruskal"``, both ``HDBSCAN`` and ``PLSCAN`` accept either
a square sparse ``cannot_link`` matrix or one ``cannot_link_groups`` value per
input row. A nonzero matrix entry forbids a pair of rows from sharing a
cluster. Rows sharing a non-negative group ID must also remain separate.
Use ``-1`` for unconstrained rows. Constraints involving excluded rows have
no effect on the remaining points.

Automatic MST selection
~~~~~~~~~~~~~~~~~~~~~~~

Use ``HDBSCAN(algorithm="auto")`` or ``PLSCAN(algorithm="auto")`` to choose
an MST builder on each fit. The default remains ``algorithm="boruvka"``.
**Automatic selection can use approximate neighbors.** To require an
exact KD-tree search for dense Euclidean data, choose
``algorithm="boruvka_sesqui"`` and leave ``knn_k=None``.

.. code:: python

    clusterer = fast_hdbscan.HDBSCAN(
        algorithm="auto", min_samples=9, reproducible=True
    )
    labels = clusterer.fit_predict(data)

Through 30 dimensions, automatic selection first chooses the exact
point or leaf traversal. It switches from point to leaf queries at
1,000 rows in 1D–4D, at 2,000 rows in 5D (1,000 for ``min_samples=1``),
and at 192 rows in 6D–30D.

On Python 3.11 or newer, install ``fast_hdbscan[nndescent]`` to let
``"auto"`` select ``"boruvka_nndescent"`` in place of the leaf traversal.
This applies to dense, unweighted Euclidean data with at least 100,000
rows, 6–30 columns, ``5 <= min_samples <= 16``, no custom metric
arguments and ``knn_k=None``.

The selector samples 9,216 rows uniformly without replacement. It builds
a KD-tree on 8,192 of them with ``leaf_size=4`` and uses the remaining
1,024 as queries. Holding these rows out prevents trivial self-matches.
The probe counts how many point distances the tree evaluates to find
each query's nearest neighbor.

The probe starts with up to 256 queries and stops early if the remaining
queries cannot change the decision. It compares the average number of
distance evaluations per query with two cutoffs, 120 and 210. If the
initial score is within 20% of a cutoff, the probe uses all 1,024 queries
for that check. It selects approximate Borůvka only when both averages
exceed their respective cutoffs and PyNNDescent 0.8 or newer is available.
Otherwise it keeps the exact leaf traversal.

The probe uses a fixed seed. Set ``reproducible=True`` to fix the seed of
the approximate index as well. The cutoffs estimate runtime and cannot
guarantee a speedup or exact clustering. To inspect the probe alone, run
``python -m benchmarking.mst_probe features.npy`` from a checkout.

Above 30 dimensions, ``"auto"`` and ``"boruvka"`` keep the existing
PyNNDescent graph path for unweighted data and exact point queries
for weighted data. Precomputed distances, other metrics and explicit
``knn_k`` values retain the default dispatch. Cannot-link constraints
require ``"kruskal"``.

MST backends
~~~~~~~~~~~~

Both KD-tree Borůvka backends share the initial neighbor search. In up to five
dimensions, queries for up to 65 neighbors including self usually start in
each point's own KD-tree leaf. Points in that leaf share pairwise distances.
When ties could change the neighbor order, the search starts at the root.
In 2D and 3D, each worker uses SIMD to update short sorted neighbor lists
in a private buffer of 16 entries, including the query point. Equal
distances retain their visit order. In 4D and 5D the neighbor
search screens eight candidates at a time, then checks surviving
distances exactly in leaf order. The 5D screen uses a temporary copy
grouped by coordinate (20 extra bytes per point, shared across workers).

With finite, non-negative sample weights, both backends count each point's
own weight toward the core distance threshold of ``min_samples + 1``.
The initial search stores at most ``max(64, min_samples + 1)`` neighbors per
point, excluding self. If a point needs more weight, its search doubles
in width until it reaches the threshold or exhausts the positive weights.
These searches share a tree of positive-weight points and leave the stored
neighbor lists unchanged. If the total weight falls short, the core distance
is the distance to the farthest original point, including zero-weight points.
Changing the stored width can change which tied MST edges are selected,
so memberships and probabilities can differ even with identical core distances.

Both backends reuse component representatives across MST rounds.
Late in the search, a component can skip a whole subtree when every point
outside the component has a lower bound at least as large as its best
known outgoing edge weight. Changing the number of workers preserves
neighbor and edge order.

For unweighted data in 4D (``min_samples`` up to 9) and 5D (up to 15),
``boruvka_sesqui`` uses a variable-depth tree for both searches.
It splits wide boxes at their midpoint and uses the local mean near the
leaves. Equal-distance ties can resolve differently from the balanced
tree, which can affect membership probabilities. In up to five dimensions
this backend batches points in leaves
that belong to a single component and finds one outgoing edge per batch.
Late in the search, mixed leaves can supply distance bounds for both ends
of an edge before workers search the remaining leaves.
In higher dimensions points share a traversal and keep individual search radii.
This option uses an exact search even above 30 dimensions. Leave ``knn_k`` unset.

For low-dimensional data, ``algorithm="wspd"`` selects an experimental
implementation of `MemoGFK (Wang et al., SIGMOD 2021)
<https://www.cs.ucr.edu/~ygu/papers/SIGMOD21/hdbscan.pdf>`_.
It reuses the exact neighbor search, refines the KD-tree to singleton
leaves and finds the minimum mutual-reachability edge between each
well-separated pair of subtrees. This variant of MemoGFK batches edges
by weight, using core distances to choose the first range. Each task
caches unresolved subtree pairs in a bounded queue. If the queue fills,
that task starts from its original subtrees for the next range. Kruskal
commits a range only after all tasks finish it, so changing the worker
count preserves the result. The queues and candidate buffers use linear
space in the number of points, but the work can be quadratic and grows
quickly with dimension. Equal weights can lead to different trees and
cluster assignments across backends.
Use dense, unweighted Euclidean data, leave ``knn_k`` unset and choose
``1 <= min_samples < n_samples``. With ``min_samples=1`` the tree uses
Euclidean distances directly.

For dense Euclidean data with sample weights, ``algorithm="kruskal"``
requires a positive integer ``knn_k``. Each point contributes up to
``knn_k`` neighbors to the graph, excluding itself. The MST on this
graph is approximate. Core distances are exact and use the same weight
threshold and fallback as the KD-tree Borůvka backends. Looking farther
for a core distance leaves the graph unchanged.

For high-dimensional vectors and other distance metrics, use
``algorithm="boruvka_nndescent"`` with HDBSCAN or PLSCAN to select
approximate Borůvka directly. This requires Python 3.11 or newer and
``fast_hdbscan[nndescent]``. Supply dense, unweighted features with a
finite, symmetric distance and ``1 <= min_samples < n_samples``.

.. code:: python

    clusterer = fast_hdbscan.HDBSCAN(
        algorithm="boruvka_nndescent", metric="cosine",
        min_samples=10, reproducible=True,
    )
    labels = clusterer.fit_predict(embeddings)

This option builds one PyNNDescent graph, even for low-dimensional
Euclidean data. Leave ``knn_k=None`` for automatic tuning. For data with
at least 1,024 rows and fewer than 512 features the tuned path uses
PyNNDescent's projection forest and batched distance
kernels. It supports Euclidean distance up to ``min_samples=32`` and
cosine distance up to ``min_samples=20``. Each descent round
samples forward and reverse neighbors separately for new and old edges.
For Euclidean distance, a wider candidate pool lets the builder store
shorter rows while still finding close neighbors for core distances.
For example, at ``min_samples=9`` in 10 dimensions it stores 24 neighbors
and considers up to 40 candidates per list. Cosine keeps 28 neighbors
and considers up to 36 candidates per list for the same input size.

On Euclidean inputs with at least 100,000 rows, 20–64 features and
``5 <= min_samples <= 16``, automatic tuning revisits up to 2% of rows
before computing the tree. The score favors unusually large core distances
compared with nearby points, a gap just inside the core radius and little
distance left to the end of the row. The search follows short paths
through the graph, including reverse edges. Only closer neighbors can
enter the first ``min_samples`` positions. The search is skipped if fewer
than 0.1% of rows qualify. These heuristics target data with lower intrinsic
dimension, including curved manifolds.

Setting ``knn_k`` explicitly selects the general PyNNDescent builder.
Other metrics, custom metric arguments and inputs outside the tuned
range also use this builder, with a default of
``max(3 * min_samples, 15)``. All widths are at least ``min_samples``
and at most the number of other points. The tree can include edges
outside the stored neighbor lists.

Each component starts with the lightest outgoing mutual-reachability
edge it finds in its rows. Take the distance to the kth neighbor for
each point in a component. With exact neighbors, the minimum of those
distances is a lower bound on the weight of any unseen outgoing edge.
A component can merge immediately if its best edge is at or below
that bound.
When too few components can merge, the search uses the order of points
in PyNNDescent's random projection trees. Every nontrivial cut has a pair
of consecutive points on opposite sides, even if the neighbor graph is
disconnected. Starting from these pairs and additional probes, workers
alternate between endpoints, searching the neighbor graph in both
directions while keeping the endpoints on opposite sides of the cut.
Once few components remain, the search can reuse the best fixed probe
between each pair across merges. It still checks new run boundaries.

For finite distances, this yields a connected tree with ``n_samples - 1``
real edges. Both the approximate neighbor lists and the bounded search
can miss the lightest edge. This can change the hierarchy even when the
initial graph is connected. The search uses extra memory for reverse
neighbor lists and projection tree orders. It supports neither sample
weights nor cannot-link constraints.

Run ``python -m benchmarking.bench_boruvka_nndescent --connect --exact``
from the checkout to compare the MST stage with PyNNDescent's
``graph_utils.connect_graph`` followed by Kruskal and with dense Prim.
The benchmark times index construction separately and uses the same
core distances for every method. To measure the complete tuned path,
run ``python -m benchmarking.bench_nndescent_scale --n 1000000 --dim 10``.
It checks connectivity and compares a random sample of neighborhoods
against a full scan. To test a noisy 12-dimensional sheet folded into
48 dimensions, use ``--dim 48 --kind manifold --intrinsic 12 --noise 0.01
--seed 73``. Use ``--no-refine`` to time the same index without the extra
search or ``--refine-fraction 0.10`` to compare a larger budget with the
2% default. The low-level ``boruvka_nndescent.nndescent_mst`` function
accepts the same limit as ``refine_fraction``, from 0 to 0.10.
Add ``--reference leaf`` to compare the full tree
and reweight the selected edges with exact core distances. Use a fresh
process per case for peak memory. Timing excludes JIT warmup, data
generation and verification. For data of high intrinsic dimension, check
recall before relying on the hierarchy. A connected tree alone gives no
accuracy guarantee.

Before building the linkage tree, HDBSCAN and PLSCAN sort the edges
from every MST backend by weight, then by the first and second endpoints
as stored. This preserves HDBSCAN's existing tie order. Earlier versions
of PLSCAN sorted by weight alone, so equal-weight edges can now lead to
different cluster memberships, strengths, or numbers of layers.

On first import, Numba compiles the main kernels for dense 2D and 3D
data with small neighbor lists. The first fit can compile additional
functions, especially for sample weights, larger neighbor lists, higher
dimensions or alternative MST algorithms. Numba caches compiled functions
by default. Set ``FAST_HDBSCAN_NUMBA_CACHE=false`` before importing the
package to disable its disk cache.

Use ``PLSCAN`` to find clusters at multiple resolutions and select a primary
labelling automatically.

.. code:: python

    import fast_hdbscan
    from sklearn.datasets import make_blobs

    data, _ = make_blobs(1000, random_state=42)

    clusterer = fast_hdbscan.PLSCAN()
    cluster_labels = clusterer.fit_predict(data)
    print(len(clusterer.cluster_layers_))
    print(clusterer.best_layer_index_)

PLSCAN now defaults to ``persistence_measure="size"``. Each non-root
cluster contributes its lifetime ``death - birth`` at every minimum cluster
size where it is active (``birth <= size < death``). For density weighting,
use ``PLSCAN(persistence_measure="weighted")``. This multiplies the entire
lifetime by the split weight ``exp(-1 / lambda_val)``. Version 0.3.4 applied
that weight only to the birth term, so results can change in either mode.
Both measures support ``sample_weight`` on weighted Euclidean backends.
PLSCAN uses the weights for core distances and their normalization, and
measures cluster sizes and lifetimes in units of total sample weight.
The search for ``base_n_clusters`` considers fractional split masses.
Integer weights act like multiplicities, though explicitly repeating
observations can change the order of tied MST edges and the resulting layers.

``min_cluster_sizes_`` and ``total_persistence_`` give the score at each
birth or death threshold. PLSCAN selects the global maximum before filtering
other peaks for diversity. Ties favor the smallest threshold. With
``max_layers=1``, the selected layer gets the only slot. With more slots,
the original base layer is also kept. If there is no positive score, PLSCAN
returns the base layer alone. Layers are ordered by decreasing cluster count.
``best_layer_index_`` identifies the entry used for both ``labels_`` and
``membership_strengths_``.

------------
Installation
------------
fast_hdbscan requires:

 * numba
 * numpy
 * scikit-learn

if you need more than just Euclidean distance, or support for high dimensional data, you will also need:

 * pynndescent >= 0.8

fast_hdbscan can be installed via pip:

.. code:: bash

    pip install fast_hdbscan

To manually install this package:

.. code:: bash

    wget https://github.com/TutteInstitute/fast_hdbscan/archive/main.zip
    unzip main.zip
    rm main.zip
    cd fast_hdbscan-main
    python setup.py install

----------
References
----------

The algorithm used here is an adaptation of the algorithms described in the papers:

    McInnes L, Healy J. *Accelerated Hierarchical Density Based Clustering*
    In: 2017 IEEE International Conference on Data Mining Workshops (ICDMW), IEEE, pp 33-42.
    2017 `[pdf] <http://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8215642>`_

    R. Campello, D. Moulavi, and J. Sander, *Density-Based Clustering Based on
    Hierarchical Density Estimates*
    In: Advances in Knowledge Discovery and Data Mining, Springer, pp 160-172.
    2013

The branch-detection functionality is adapted from:

    D.M. Bot, J. Peeters, J. Liesenborgs, J. Aerts. 
    *FLASC: a flare-sensitive clustering algorithm.*
    In: PeerJ Computer Science, Volume 11, e2792, 2025.
    https://doi.org/10.7717/peerj-cs.2792.

The PLSCAN functionality is adapted from:

    D.M. Bot, L. McInnes, J. Aerts.
    *Persistent Multiscale Density-based Clustering.*
    In: arXiv preprint arXiv:2512.16558, 2025.
    https://arxiv.org/abs/2512.16558.



-------
License
-------

fast_hdbscan is BSD (2-clause) licensed. See the LICENSE file for details.

------------
Contributing
------------

Contributions are more than welcome! If you have ideas for features of projects please get in touch. Everything from
code to notebooks to examples and documentation are all *equally valuable* so please don't feel you can't contribute.
To contribute please `fork the project <https://github.com/TutteInstitute/fast_hdbscan/issues#fork-destination-box>`_ make your
changes and submit a pull request. We will do our best to work through any issues with you and get your code merged in.
