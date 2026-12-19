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

Use ``HDBSCAN(algorithm="auto")`` or ``PLSCAN(algorithm="auto")`` to choose
between the two exact Borůvka searches for dense Euclidean data through
30 dimensions. The default remains ``algorithm="boruvka"``, which uses a
balanced KD-tree and searches for outgoing edges one point at a time.
Automatic selection switches to the experimental leaf-query backend
(``"boruvka_sesqui"``) at the following sample counts.

* In 1D–4D, use leaf queries from 1,000 samples.
* In 5D, use leaf queries from 2,000 samples, or 1,000 if ``min_samples=1``.
* In 6D–30D, use leaf queries from 192 samples.

These cutoffs are the same for weighted and unweighted data and do not
depend on the worker count. Above 30 dimensions, ``"auto"`` and ``"boruvka"``
use PyNNDescent for unweighted data and exact point queries for weighted
data. Precomputed distances, other metrics and explicit ``knn_k`` values
retain the default dispatch. Cannot-link constraints require ``"kruskal"``.

Both Borůvka backends share the initial neighbor search. In up to five
dimensions, queries for up to 65 neighbors including self usually start in
each point's own KD-tree leaf. Points in that leaf share pairwise distances.
When ties could change the neighbor order, the search starts at the root.
In 2D and 3D, each worker uses SIMD to update short sorted neighbor lists
in a private buffer of 16 entries, including the query point. Equal
distances retain their visit order. In 4D and 5D the neighbor
search screens eight candidates at a time, then checks surviving
distances exactly in leaf order. The 5D screen uses a temporary copy
grouped by coordinate (20 extra bytes per point, shared across workers).
When zero-weight points fill a neighbor list before the required weight
is reached, a separate search computes the core distance for that point.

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

Before building the linkage tree, HDBSCAN and PLSCAN sort the edges
from every MST backend by weight, then by the first and second endpoints
as stored. This preserves HDBSCAN's existing tie order. Earlier versions
of PLSCAN sorted by weight alone, so equal-weight edges can now lead to
different cluster memberships, strengths, or numbers of layers.

The first import of the package will take a while, as numba functions will be compiled for the first time. 
These functions are cached by default; you can tell numba to ignore the cache by setting the environment variable ``FAST_HDBSCAN_NUMBA_CACHE`` to 'false'.

Aternatively, you can use the ``PLSCAN`` class to perform automated multiscale clustering:

.. code:: python

    import fast_hdbscan
    from sklearn.datasets import make_blobs

    data, _ = make_blobs(1000)

    clusterer = fast_hdbscan.PLSCAN()
    cluster_labels = clusterer.fit_predict(data)
    print(len(clusterer.cluster_layers_)) # number of layers found -- each layer is a layering at a different resolution

------------
Installation
------------
fast_hdbscan requires:

 * numba
 * numpy
 * scikit-learn

if you need more than just Euclidean distance, or support for high dimensional data, you will also need:

 * pynndescent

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
