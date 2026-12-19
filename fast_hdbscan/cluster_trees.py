import numba
import numpy as np

from collections import namedtuple

from .variables import NUMBA_CACHE
from .disjoint_set import ds_rank_create, ds_find, ds_union_by_rank

from numba.typed import Dict, List
from numba.types import int64, ListType

int64_list_type = ListType(int64)

LinkageMergeData = namedtuple("LinkageMergeData", ["parent", "size", "next"])


@numba.njit(cache=NUMBA_CACHE)
def create_linkage_merge_data(base_size):
    parent = np.full(2 * base_size - 1, -1, dtype=np.intp)
    size = np.concatenate(
        (np.ones(base_size, dtype=np.intp), np.zeros(base_size - 1, dtype=np.intp))
    )
    next_parent = np.array([base_size], dtype=np.intp)

    return LinkageMergeData(parent, size, next_parent)


@numba.njit(cache=NUMBA_CACHE)
def create_linkage_merge_data_w_sample_weights(sample_weights):
    base_size = sample_weights.shape[0]
    parent = np.full(2 * base_size - 1, -1, dtype=np.intp)
    size = np.concatenate((sample_weights, np.zeros(base_size - 1, dtype=np.float32)))
    next_parent = np.array([base_size], dtype=np.intp)

    return LinkageMergeData(parent, size, next_parent)


@numba.njit(cache=NUMBA_CACHE)
def linkage_merge_find(linkage_merge, node):
    relabel = node
    while linkage_merge.parent[node] != -1 and linkage_merge.parent[node] != node:
        node = linkage_merge.parent[node]

    linkage_merge.parent[node] = node

    # label up to the root
    while linkage_merge.parent[relabel] != node:
        next_relabel = linkage_merge.parent[relabel]
        linkage_merge.parent[relabel] = node
        relabel = next_relabel

    return node


@numba.njit(cache=NUMBA_CACHE)
def linkage_merge_join(linkage_merge, left, right):
    linkage_merge.size[linkage_merge.next[0]] = (
        linkage_merge.size[left] + linkage_merge.size[right]
    )
    linkage_merge.parent[left] = linkage_merge.next[0]
    linkage_merge.parent[right] = linkage_merge.next[0]
    linkage_merge.next[0] += 1


@numba.njit(cache=NUMBA_CACHE)
def mst_to_linkage_tree(sorted_mst):
    result = np.empty((sorted_mst.shape[0], sorted_mst.shape[1] + 1))

    n_samples = sorted_mst.shape[0] + 1
    linkage_merge = create_linkage_merge_data(n_samples)

    for index in range(sorted_mst.shape[0]):

        left = np.intp(sorted_mst[index, 0])
        right = np.intp(sorted_mst[index, 1])
        delta = sorted_mst[index, 2]

        left_component = linkage_merge_find(linkage_merge, left)
        right_component = linkage_merge_find(linkage_merge, right)

        if left_component > right_component:
            result[index][0] = left_component
            result[index][1] = right_component
        else:
            result[index][1] = left_component
            result[index][0] = right_component

        result[index][2] = delta
        result[index][3] = (
            linkage_merge.size[left_component] + linkage_merge.size[right_component]
        )

        linkage_merge_join(linkage_merge, left_component, right_component)

    return result


@numba.njit(cache=NUMBA_CACHE)
def mst_to_linkage_tree_w_sample_weights(sorted_mst, sample_weights):
    result = np.empty((sorted_mst.shape[0], sorted_mst.shape[1] + 1))

    linkage_merge = create_linkage_merge_data_w_sample_weights(sample_weights)

    for index in range(sorted_mst.shape[0]):

        left = np.intp(sorted_mst[index, 0])
        right = np.intp(sorted_mst[index, 1])
        delta = sorted_mst[index, 2]

        left_component = linkage_merge_find(linkage_merge, left)
        right_component = linkage_merge_find(linkage_merge, right)

        if left_component > right_component:
            result[index][0] = left_component
            result[index][1] = right_component
        else:
            result[index][1] = left_component
            result[index][0] = right_component

        result[index][2] = delta
        result[index][3] = (
            linkage_merge.size[left_component] + linkage_merge.size[right_component]
        )

        linkage_merge_join(linkage_merge, left_component, right_component)

    return result


CondensedTree = namedtuple(
    "CondensedTree", ["parent", "child", "lambda_val", "child_size"]
)


@numba.njit(cache=NUMBA_CACHE)
def empty_condensed_tree():
    parents = np.empty(shape=0, dtype=np.intp)
    others = np.empty(shape=0, dtype=np.float32)
    return CondensedTree(parents, parents, others, others)


@numba.njit(inline="always", fastmath=True)
def hdbscan_lambda_value(distance):
    if distance > 0.0:
        return 1.0 / distance
    else:
        return np.inf


@numba.njit(inline="always", fastmath=True)
def plscan_lambda_value(distance):
    return np.exp(-distance)


@numba.njit(inline="always")
def _emit_point(tree, idx, parent, point, value, weights):
    tree.parent[idx] = parent
    tree.child[idx] = point
    tree.lambda_val[idx] = value
    tree.child_size[idx] = 1.0 if weights is None else weights[point]
    return idx + 1


@numba.njit(cache=NUMBA_CACHE)
def _emit_branch(tree, idx, parent, branch, value, weights, hierarchy, queue, start):
    """Emit points in breadth-first order, borrowing the unused queue tail."""
    n = len(hierarchy) + 1
    if branch < n:
        return _emit_point(tree, idx, parent, branch, value, weights)

    queue[start] = branch
    end = start + 1
    while start < end:
        row = queue[start] - n
        start += 1
        for j in range(2):
            child = int(hierarchy[row, j])
            if child < n:
                idx = _emit_point(tree, idx, parent, child, value, weights)
            else:
                queue[end] = child
                end += 1
    return idx


@numba.njit(fastmath=True, cache=NUMBA_CACHE)
def condense_tree(
    hierarchy,
    min_cluster_size=10,
    max_cluster_size=np.inf,
    sample_weights=None,
    lambda_method="hdbscan",
):
    n = len(hierarchy) + 1
    if n == 1:
        return empty_condensed_tree()

    # Each live internal node is queued once. Pruned branches are disjoint
    # from these nodes, so even the temporary queue fits in n - 1 slots.
    queue = np.empty(n - 1, dtype=np.intp)
    labels = np.empty(n - 1, dtype=np.intp)
    queue[0] = 2 * n - 2
    labels[0] = n
    start = 0
    end = 1
    next_label = n + 1

    # At most two new clusters per internal node, plus one row per point.
    capacity = 3 * n - 2
    tree = CondensedTree(
        np.empty(capacity, dtype=np.int64),
        np.empty(capacity, dtype=np.int64),
        np.empty(capacity, dtype=np.float32),
        np.empty(capacity, dtype=np.float32),
    )
    idx = 0
    reciprocal = lambda_method == "hdbscan"
    while start < end:
        row = queue[start] - n
        parent = labels[start]
        start += 1
        left = int(hierarchy[row, 0])
        right = int(hierarchy[row, 1])
        d = hierarchy[row, 2]
        value = hdbscan_lambda_value(d) if reciprocal else plscan_lambda_value(d)
        left_size = (
            np.float32(hierarchy[left - n, 3])
            if left >= n
            else (np.float32(1.0) if sample_weights is None else sample_weights[left])
        )
        right_size = (
            np.float32(hierarchy[right - n, 3])
            if right >= n
            else (np.float32(1.0) if sample_weights is None else sample_weights[right])
        )

        # A singleton on the left falls out when its sibling survives,
        # including a pair of heavy points on the weighted path.
        keep_left = left_size >= min_cluster_size
        keep_right = right_size >= min_cluster_size
        if left < n and keep_right:
            keep_left = False

        if keep_left and keep_right:
            split = not (left_size > max_cluster_size and right_size > max_cluster_size)
            for child, size in ((left, left_size), (right, right_size)):
                label = parent
                if split:
                    label = next_label
                    next_label += 1
                    tree.parent[idx] = parent
                    tree.child[idx] = label
                    tree.lambda_val[idx] = value
                    tree.child_size[idx] = size
                    idx += 1
                if child >= n:
                    queue[end] = child
                    labels[end] = label
                    end += 1
                elif sample_weights is not None:
                    idx = _emit_point(tree, idx, label, child, np.inf, sample_weights)
        elif keep_left or keep_right:
            survivor = left if keep_left else right
            dropped = right if keep_left else left
            if survivor >= n:
                queue[end] = survivor
                labels[end] = parent
                end += 1
            elif sample_weights is not None:
                idx = _emit_point(tree, idx, parent, survivor, np.inf, sample_weights)
            if dropped < n:
                idx = _emit_point(tree, idx, parent, dropped, value, sample_weights)
            else:
                idx = _emit_branch(
                    tree,
                    idx,
                    parent,
                    dropped,
                    value,
                    sample_weights,
                    hierarchy,
                    queue,
                    end,
                )
        else:
            for child in (left, right):
                idx = _emit_branch(
                    tree,
                    idx,
                    parent,
                    child,
                    value,
                    sample_weights,
                    hierarchy,
                    queue,
                    end,
                )

    return CondensedTree(
        tree.parent[:idx],
        tree.child[:idx],
        tree.lambda_val[:idx],
        tree.child_size[:idx],
    )


@numba.njit(cache=NUMBA_CACHE)
def extract_leaves(condensed_tree, allow_single_cluster=True):
    n_nodes = condensed_tree.parent.max() + 1
    n_points = condensed_tree.parent.min()
    leaf_indicator = np.ones(n_nodes, dtype=np.bool_)
    leaf_indicator[:n_points] = False

    for parent, child, child_size in zip(
        condensed_tree.parent, condensed_tree.child, condensed_tree.child_size
    ):
        if child >= n_points and child_size > 1:
            leaf_indicator[parent] = False

    return np.nonzero(leaf_indicator)[0]


@numba.njit(cache=NUMBA_CACHE)
def cluster_tree_leaves(cluster_tree, n_points):
    n_nodes = cluster_tree.child.max() + 1
    leaf_indicator = np.ones(n_nodes - n_points, dtype=np.bool_)
    leaf_indicator[cluster_tree.parent - n_points] = False
    return np.nonzero(leaf_indicator)[0] + n_points


# The *_bcubed functions below implement the (semi-supervised) HDBSCAN*(BC) algorithm presented
# in Castro Gertrudes, J., Zimek, A., Sander, J. et al. A unified view of density-based methods
# for semi-supervised clustering and classification. Data Min Knowl Disc 33, 1894–1952 (2019).


@numba.njit(cache=NUMBA_CACHE)
def cluster_tree_from_condensed_tree_bcubed(
    condensed_tree, cluster_tree, label_indices
):
    # This functions returns a cluster_tree with virtual nodes (if applicable).

    label_indices_list = list(label_indices.keys())
    cluster_tree_parents = list(cluster_tree.parent)

    # A labeled node that has no children and who's parent is not a leaf cluster, then it must be
    # a noisy node (virtual node).

    mask1 = condensed_tree.child_size > 1
    mask2 = condensed_tree.child_size == 1
    mask3 = np.array([child in label_indices_list for child in condensed_tree.child])
    mask4 = np.array(
        [parent in cluster_tree_parents for parent in condensed_tree.parent]
    )  # check that it's not a leaf cluster

    mask = mask1 | (mask2 & mask3 & mask4)

    return CondensedTree(
        condensed_tree.parent[mask],
        condensed_tree.child[mask],
        condensed_tree.lambda_val[mask],
        condensed_tree.child_size[mask],
    )


@numba.njit(cache=NUMBA_CACHE)
def get_condensed_tree_clusters_bcubed(
    condensed_tree,
    label_indices,
    cluster_tree=None,
    cluster_tree_bcubed=None,
    allow_virtual_nodes=False,
):

    cluster_elements = Dict.empty(
        key_type=int64,
        value_type=int64_list_type,
    )

    virtual_nodes = [0 for x in range(0)]
    labeled_points = set(label_indices.keys())

    parents_set = set(list(condensed_tree.parent))
    for i in range(len(condensed_tree.child) - 1, -1, -1):  # Traverse tree bottom up
        parent = condensed_tree.parent[i]
        child = condensed_tree.child[i]
        if child in parents_set:
            if parent in cluster_elements:
                cluster_elements[parent].extend(cluster_elements[child])
            else:
                cluster_labeled_points = list(
                    set(cluster_elements[child]) & labeled_points
                )
                cluster_elements[parent] = List(cluster_labeled_points)
        elif parent in cluster_elements:
            if child in labeled_points:
                cluster_elements[parent].append(child)
        else:
            cluster_elements[parent] = List.empty_list(int64)
            if child in labeled_points:
                cluster_elements[parent].append(child)

    if (
        allow_virtual_nodes
        and (cluster_tree is not None)
        and (cluster_tree_bcubed is not None)
    ):
        for node in list(
            set(cluster_tree_bcubed.child).difference(set(cluster_tree.child))
        ):
            virtual_nodes.append(node)
            cluster_elements[node] = List.empty_list(int64)
            cluster_elements[node].append(node)

    virtual_nodes_array = np.empty(len(virtual_nodes), dtype=np.int64)
    for i, node in enumerate(virtual_nodes):
        virtual_nodes_array[i] = node

    return cluster_elements, virtual_nodes_array


@numba.njit(cache=NUMBA_CACHE)
def eom_recursion_bcubed(
    node,
    cluster_tree,
    stability_node_scores,
    bcubed_node_scores,
    selected_clusters,
    unselected_nodes,
):

    current_score_stability_bcubed = np.array(
        [stability_node_scores[node], bcubed_node_scores[node]], dtype=np.float32
    )

    children = cluster_tree.child[cluster_tree.parent == node]
    child_score_total_stability_bcubed = np.array([0.0, 0.0], dtype=np.float32)

    for child_node in children:
        child_score_total_stability_bcubed += eom_recursion_bcubed(
            child_node,
            cluster_tree,
            stability_node_scores,
            bcubed_node_scores,
            selected_clusters,
            unselected_nodes,
        )

    if child_score_total_stability_bcubed[1] > current_score_stability_bcubed[1]:
        return child_score_total_stability_bcubed

    elif child_score_total_stability_bcubed[1] < current_score_stability_bcubed[1]:
        selected_clusters[node] = True
        unselect_below_node_bcubed(
            node, cluster_tree, selected_clusters, unselected_nodes
        )
        return current_score_stability_bcubed

    # Stability scores used to resolve ties.
    elif child_score_total_stability_bcubed[1] == current_score_stability_bcubed[1]:

        if child_score_total_stability_bcubed[0] > current_score_stability_bcubed[0]:
            return child_score_total_stability_bcubed
        else:
            selected_clusters[node] = True
            unselect_below_node_bcubed(
                node, cluster_tree, selected_clusters, unselected_nodes
            )
            return current_score_stability_bcubed


@numba.njit(cache=NUMBA_CACHE)
def score_condensed_tree_nodes_bcubed(cluster_elements, label_indices):

    label_values = label_indices.values()
    label_counts = {0: 0 for i in range(0)}

    for label in label_values:
        if label in label_counts:
            label_counts[label] += 1
        else:
            label_counts[label] = 1

    label_counts_values = list(label_counts.values())
    total_num_of_labeled_points = sum(label_counts_values)
    bcubed = {0: 0.0 for i in range(0)}

    for cluster, cluster_labeled_points in cluster_elements.items():

        cluster_labeled_points_dict = {0: 0 for i in range(0)}
        bcubed[cluster] = 0.0

        if len(cluster_labeled_points) > 0:

            for p in cluster_labeled_points:
                p_label = label_indices[p]
                if p_label in cluster_labeled_points_dict:
                    cluster_labeled_points_dict[p_label] += 1
                else:
                    cluster_labeled_points_dict[p_label] = 1

            for label, num_points in cluster_labeled_points_dict.items():

                total_num_of_class_label = label_counts[label]
                num_labeled_in_node = len(cluster_labeled_points)

                precision_point = (
                    num_points / num_labeled_in_node
                ) / total_num_of_labeled_points
                recall_point = (
                    num_points / total_num_of_class_label
                ) / total_num_of_labeled_points

                # Bcubed F-measure
                bcubed[cluster] += num_points * (
                    2.0 / (1.0 / precision_point + 1.0 / recall_point)
                )
    return bcubed


@numba.njit(cache=NUMBA_CACHE)
def unselect_below_node_bcubed(node, cluster_tree, selected_clusters, unselected_nodes):

    for child in cluster_tree.child[cluster_tree.parent == node]:
        if not unselected_nodes[child]:
            unselect_below_node_bcubed(
                child, cluster_tree, selected_clusters, unselected_nodes
            )
            selected_clusters[child] = False
            unselected_nodes[child] = True


@numba.njit(cache=NUMBA_CACHE)
def extract_clusters_bcubed(
    condensed_tree,
    cluster_tree,
    data_labels,
    allow_virtual_nodes=False,
    allow_single_cluster=False,
):
    label_indices = Dict()
    for index in np.flatnonzero(data_labels > -1):
        label_indices[index] = data_labels[index]

    if allow_virtual_nodes:

        cluster_tree_bcubed = cluster_tree_from_condensed_tree_bcubed(
            condensed_tree, cluster_tree, label_indices
        )
        cluster_elements, virtual_nodes = get_condensed_tree_clusters_bcubed(
            condensed_tree,
            label_indices,
            cluster_tree,
            cluster_tree_bcubed,
            allow_virtual_nodes,
        )
        stability_node_scores = score_condensed_tree_nodes(condensed_tree)
        for node in virtual_nodes:
            stability_node_scores[node] = np.float32(0.0)
        bcubed_node_scores = score_condensed_tree_nodes_bcubed(
            cluster_elements, label_indices
        )

    else:

        cluster_tree_bcubed = cluster_tree
        cluster_elements, virtual_nodes = get_condensed_tree_clusters_bcubed(
            condensed_tree, label_indices
        )
        stability_node_scores = score_condensed_tree_nodes(condensed_tree)
        bcubed_node_scores = score_condensed_tree_nodes_bcubed(
            cluster_elements, label_indices
        )

    selected_clusters = {node: False for node in bcubed_node_scores}

    if len(cluster_tree_bcubed.parent) == 0:
        return np.zeros(0, dtype=np.int64)

    cluster_tree_root = cluster_tree_bcubed.parent.min()
    unselected_nodes = {node: False for node in bcubed_node_scores}

    if allow_single_cluster:
        eom_recursion_bcubed(
            cluster_tree_root,
            cluster_tree_bcubed,
            stability_node_scores,
            bcubed_node_scores,
            selected_clusters,
            unselected_nodes,
        )
    elif len(bcubed_node_scores) > 1:
        root_children = cluster_tree_bcubed.child[
            cluster_tree_bcubed.parent == cluster_tree_root
        ]
        for child_node in root_children:
            eom_recursion_bcubed(
                child_node,
                cluster_tree_bcubed,
                stability_node_scores,
                bcubed_node_scores,
                selected_clusters,
                unselected_nodes,
            )

    return np.asarray(
        [
            node
            for node, selected in selected_clusters.items()
            if (selected and (node not in virtual_nodes))
        ]
    )


@numba.njit(cache=NUMBA_CACHE)
def score_condensed_tree_nodes(condensed_tree):
    root = condensed_tree.parent[0]
    result = {root: np.float32(0.0)}

    for i in range(condensed_tree.parent.shape[0]):
        if condensed_tree.child[i] >= root and condensed_tree.child_size[i] > 1:
            child = condensed_tree.child[i]
            result[child] = -condensed_tree.lambda_val[i] * condensed_tree.child_size[i]

        parent = condensed_tree.parent[i]
        result[parent] += condensed_tree.lambda_val[i] * condensed_tree.child_size[i]

    return result


@numba.njit(cache=NUMBA_CACHE)
def cluster_tree_from_condensed_tree(condensed_tree):
    return mask_condensed_tree(
        condensed_tree,
        (condensed_tree.child >= condensed_tree.parent.min())
        & (condensed_tree.child_size > 1),
    )


@numba.njit(cache=NUMBA_CACHE)
def mask_condensed_tree(condensed_tree, mask):
    return CondensedTree(
        condensed_tree.parent[mask],
        condensed_tree.child[mask],
        condensed_tree.lambda_val[mask],
        condensed_tree.child_size[mask],
    )


@numba.njit(cache=NUMBA_CACHE)
def cluster_tree_children(node, cluster_tree, child_order, sorted_parents):
    start = np.searchsorted(sorted_parents, node, side="left")
    end = np.searchsorted(sorted_parents, node, side="right")
    return cluster_tree.child[child_order[start:end]]


@numba.njit(cache=NUMBA_CACHE)
def unselect_below_node(
    node, cluster_tree, selected_clusters, child_order, sorted_parents
):
    stack = [node]
    while stack:
        for child in cluster_tree_children(
            stack.pop(), cluster_tree, child_order, sorted_parents
        ):
            selected_clusters[child] = False
            stack.append(child)


@numba.njit(fastmath=True, cache=NUMBA_CACHE)
def eom_recursion(
    node,
    cluster_tree,
    node_scores,
    node_sizes,
    selected_clusters,
    max_cluster_size,
    node_birth_distances,
    max_birth_distance,
    child_order,
    sorted_parents,
):
    subtree_scores = {node: 0.0}
    stack = [(node, False)]
    while stack:
        current, children_done = stack.pop()
        children = cluster_tree_children(
            current, cluster_tree, child_order, sorted_parents
        )
        if not children_done:
            stack.append((current, True))
            for child_node in children[::-1]:
                stack.append((child_node, False))
            continue

        current_score = max(
            node_scores[current], 0.0
        )  # floating point errors can make score negative!
        child_score_total = 0.0
        for child_node in children:
            child_score_total += subtree_scores[child_node]

        if (
            child_score_total > current_score
            or node_sizes[current] > max_cluster_size
            or node_birth_distances[current] > max_birth_distance
        ):
            subtree_scores[current] = child_score_total
        else:
            selected_clusters[current] = True
            unselect_below_node(
                current, cluster_tree, selected_clusters, child_order, sorted_parents
            )
            subtree_scores[current] = current_score

    return subtree_scores[node]


@numba.njit(cache=NUMBA_CACHE)
def extract_eom_clusters(
    condensed_tree,
    cluster_tree,
    max_cluster_size=np.inf,
    allow_single_cluster=False,
    cluster_selection_epsilon_max=np.inf,
):
    node_scores = score_condensed_tree_nodes(condensed_tree)
    if len(cluster_tree.parent) > 0:
        node_sizes = {
            node: size
            for node, size in zip(
                cluster_tree.child, cluster_tree.child_size.astype(np.float32)
            )
        }
        node_sizes[cluster_tree.parent.min()] = np.float32(
            cluster_tree.parent.min() - 1
        )
    else:
        node_sizes = {-1: np.float32(0.0)}
    selected_clusters = {node: False for node in node_scores}

    if len(cluster_tree.parent) == 0:
        return np.zeros(0, dtype=np.int64)

    cluster_tree_root = cluster_tree.parent.min()
    # A cluster is born at distance 1 / lambda; the root, as in hdbscan, at the
    # largest distance in the tree. lambda=0 comes from the infinite edges that
    # join disconnected components, so it means an infinite distance.
    node_birth_distances = {
        node: (1.0 / lambda_val) if lambda_val > 0.0 else np.inf
        for node, lambda_val in zip(cluster_tree.child, cluster_tree.lambda_val)
    }
    smallest_lambda = condensed_tree.lambda_val.min()
    node_birth_distances[cluster_tree_root] = (
        (1.0 / smallest_lambda) if smallest_lambda > 0.0 else np.inf
    )

    # A stable sort keeps children in row order, so the sum order is fixed.
    child_order = np.argsort(cluster_tree.parent, kind="mergesort")
    sorted_parents = cluster_tree.parent[child_order]

    if allow_single_cluster:
        eom_recursion(
            cluster_tree_root,
            cluster_tree,
            node_scores,
            node_sizes,
            selected_clusters,
            max_cluster_size,
            node_birth_distances,
            cluster_selection_epsilon_max,
            child_order,
            sorted_parents,
        )
    elif len(node_scores) > 1:
        root_children = cluster_tree_children(
            cluster_tree_root, cluster_tree, child_order, sorted_parents
        )
        for child_node in root_children:
            eom_recursion(
                child_node,
                cluster_tree,
                node_scores,
                node_sizes,
                selected_clusters,
                max_cluster_size,
                node_birth_distances,
                cluster_selection_epsilon_max,
                child_order,
                sorted_parents,
            )

    return np.asarray(
        [node for node, selected in selected_clusters.items() if selected]
    )


@numba.njit(cache=NUMBA_CACHE)
def simplify_hierarchy(condensed_tree, persistence_threshold):
    cluster_tree = cluster_tree_from_condensed_tree(condensed_tree)
    # no cluster splits means there is no leaf to prune
    if cluster_tree.parent.shape[0] == 0:
        return condensed_tree

    n_points = condensed_tree.parent[0]
    n_nodes = cluster_tree.child[-1] + 1

    # track state and changes
    leaf_indicator = np.ones(n_nodes - n_points, dtype=np.bool_)
    leaf_indicator[cluster_tree.parent - n_points] = False
    max_births = np.empty(n_nodes - n_points, dtype=np.float32)
    max_births[condensed_tree.parent - n_points] = condensed_tree.lambda_val
    parent_map = np.arange(n_points, n_nodes, dtype=np.int64)
    lambda_map = {np.int64(0): np.float32(0) for _ in range(0)}

    # reverse order guarantees children are processed before parents
    for idx in range(cluster_tree.parent.shape[0] - 1, 0, -2):
        parent = cluster_tree.parent[idx]
        children = cluster_tree.child[idx - 1 : idx + 1]
        death = cluster_tree.lambda_val[idx]
        node_indices = children - n_points
        births = max_births[node_indices]

        # propagate max density so only leaves can fail the persistence threshold
        max_births[parent - n_points] = max(max_births[parent - n_points], births.max())
        if (births.min() - death) >= persistence_threshold:
            continue

        # sibling is the most persistent child
        sibling_idx = np.int64(births[0] <= births[1])
        if leaf_indicator[node_indices[sibling_idx]]:
            leaf_indicator[parent - n_points] = True
        else:
            lambda_map[children[1 - sibling_idx]] = death
        parent_map[node_indices] = parent

    # propagate and relabel for consecutive numbering
    n_skipped = np.zeros(parent_map.shape[0], dtype=np.bool_)
    for i, parent in enumerate(parent_map):
        parent_map[i] = parent_map[parent - n_points]
    for i, parent in enumerate(parent_map):
        n_skipped[i] = parent != (i + n_points)
        parent_map[i] = parent - n_skipped[: parent - n_points].sum()

    # apply changes
    keep_mask = np.ones(condensed_tree.parent.shape[0], dtype=np.bool_)
    for idx, (parent, child, lambda_val) in enumerate(
        zip(condensed_tree.parent, condensed_tree.child, condensed_tree.lambda_val)
    ):
        keep_mask[idx] = not n_skipped[max(child - n_points, 0)]
        if not keep_mask[idx]:
            continue

        condensed_tree.lambda_val[idx] = lambda_map.get(parent, lambda_val)
        condensed_tree.parent[idx] = parent_map[parent - n_points]
        if child >= n_points:
            condensed_tree.child[idx] = parent_map[child - n_points]

    return mask_condensed_tree(condensed_tree, keep_mask)


@numba.njit(cache=NUMBA_CACHE)
def cluster_epsilon_search(
    clusters, cluster_tree, min_epsilon=0.0, allow_single_cluster=False
):
    selected = list()
    # only way to create a typed empty set
    processed = {np.int64(0)}
    processed.clear()

    # cluster_tree is sorted with increasing children
    # prepare to use binary search on parent in segment_in_branches
    parent_order = np.argsort(cluster_tree.parent)
    parents = cluster_tree.parent[parent_order]
    children = cluster_tree.child[parent_order]

    root = cluster_tree.parent.min()
    for cluster in clusters:
        idx = np.searchsorted(cluster_tree.child, cluster)
        # lambda=0 arises from distance=inf bridge edges joining disconnected
        # MSF components (1/inf=0). Inverting back would divide by zero, so
        # treat as death_eps=inf: born at infinite distance, no finite epsilon
        # should merge this cluster upward.
        lam = cluster_tree.lambda_val[idx]
        death_eps = (1.0 / lam) if lam > 0.0 else np.inf
        if death_eps < min_epsilon:
            if cluster not in processed:
                parent = traverse_upwards(
                    cluster_tree, min_epsilon, root, cluster, allow_single_cluster
                )
                selected.append(parent)
                processed |= segments_in_branch(parents, children, parent)
        else:
            selected.append(cluster)
    return np.asarray(selected)


@numba.njit(cache=NUMBA_CACHE)
def traverse_upwards(cluster_tree, min_epsilon, root, segment, allow_single_cluster):
    parent = cluster_tree.parent[cluster_tree.child == segment][0]
    if parent == root:
        return root if allow_single_cluster else segment
    # Same lambda=0 guard as cluster_epsilon_search: bridge edges have
    # lambda=0 (distance=inf), so 1/lambda would divide by zero.
    parent_lam = cluster_tree.lambda_val[cluster_tree.child == parent][0]
    parent_death_eps = (1.0 / parent_lam) if parent_lam > 0.0 else np.inf
    if parent_death_eps >= min_epsilon:
        return parent
    else:
        return traverse_upwards(
            cluster_tree, min_epsilon, root, parent, allow_single_cluster
        )


@numba.njit(cache=NUMBA_CACHE)
def segments_in_branch(parents, children, segment):
    # only way to create a typed empty set
    child_set = {np.int64(0)}
    result = {np.int64(0)}
    result.clear()
    to_process = {segment}

    while len(to_process) > 0:
        result |= to_process

        child_set.clear()
        for segment in to_process:
            idx = np.searchsorted(parents, segment)
            if idx >= len(parents) or parents[idx] != segment:
                continue
            child_set.add(children[idx])
            child_set.add(children[idx + 1])

        to_process.clear()
        to_process |= child_set

    return result


@numba.njit(parallel=True, cache=NUMBA_CACHE)
def get_cluster_labelling_at_cut(linkage_tree, cut, min_cluster_size):

    root = 2 * linkage_tree.shape[0]
    num_points = linkage_tree.shape[0] + 1
    result = np.empty(num_points, dtype=np.intp)
    disjoint_set = ds_rank_create(root + 1)

    cluster = num_points
    for i in range(linkage_tree.shape[0]):
        if linkage_tree[i, 2] < cut:
            ds_union_by_rank(disjoint_set, np.intp(linkage_tree[i, 0]), cluster)
            ds_union_by_rank(disjoint_set, np.intp(linkage_tree[i, 1]), cluster)
        cluster += 1

    cluster_size = np.zeros(cluster, dtype=np.intp)
    for n in range(num_points):
        cluster = ds_find(disjoint_set, n)
        cluster_size[cluster] += 1
        result[n] = cluster

    cluster_label_map = {-1: -1}
    cluster_label = 0
    unique_labels = np.unique(result)

    for cluster in unique_labels:
        if cluster_size[cluster] < min_cluster_size:
            cluster_label_map[cluster] = -1
        else:
            cluster_label_map[cluster] = cluster_label
            cluster_label += 1

    for n in numba.prange(num_points):
        result[n] = cluster_label_map[result[n]]

    return result


@numba.njit(cache=NUMBA_CACHE)
def _ordered_clusters(clusters):
    for i in range(1, len(clusters)):
        if clusters[i] < clusters[i - 1]:
            return np.sort(clusters)
    return clusters


@numba.njit(cache=NUMBA_CACHE)
def get_cluster_label_vector(tree, clusters, cluster_selection_epsilon, n_samples):
    result = np.full(n_samples, -1, dtype=np.intp)
    if len(tree.parent) == 0 or len(clusters) == 0:
        return result

    root = tree.parent.min()
    count = max(tree.parent.max(), tree.child.max()) - root + 1
    labels = np.full(count, -1, dtype=np.intp)
    for label, cluster in enumerate(_ordered_clusters(clusters)):
        labels[cluster - root] = label

    # The root component has its own noise cutoff when selecting one cluster.
    # Leave it marked -1 while propagating labels, even if it was selected.
    labels[0] = -1
    cutoff = 0.0
    if len(clusters) == 1:
        if cluster_selection_epsilon > 0.0:
            cutoff = 1.0 / cluster_selection_epsilon
        else:
            for i in range(len(tree.parent)):
                if tree.parent[i] == root:
                    cutoff = max(cutoff, tree.lambda_val[i])

    # Condensation emits a cluster before its descendants. A selected child
    # starts a new component, otherwise it inherits the parent's label.
    for i in range(len(tree.parent)):
        child = tree.child[i]
        label = labels[tree.parent[i] - root]
        if child >= root:
            if labels[child - root] < 0:
                labels[child - root] = label
        elif tree.lambda_val[i] != 0.0:
            # Zero-lambda points are bridges between disconnected components.
            if label >= 0:
                result[child] = label
            elif len(clusters) == 1 and tree.lambda_val[i] >= cutoff:
                if clusters[0] != root:
                    # Preserve the previous root lookup for an invalid selection.
                    raise KeyError(root)
                result[child] = 0
    return result


@numba.njit(cache=NUMBA_CACHE)
def max_lambdas(tree, clusters):
    result = {c: 0.0 for c in clusters}

    for n in range(tree.parent.shape[0]):
        cluster = tree.parent[n]
        if cluster in clusters and tree.child_size[n] == 1:
            result[cluster] = max(result[cluster], tree.lambda_val[n])

    return result


@numba.njit(cache=NUMBA_CACHE)
def cluster_deaths(tree):
    """Largest direct unit-weight fall-out lambda for each cluster."""
    root = tree.parent.min()
    count = max(tree.parent.max(), tree.child.max()) - root + 1
    deaths = np.zeros(count, dtype=np.float64)
    for i in range(len(tree.parent)):
        if tree.child_size[i] == 1:
            parent = tree.parent[i] - root
            deaths[parent] = max(deaths[parent], tree.lambda_val[i])
    return deaths


@numba.njit(cache=NUMBA_CACHE)
def get_point_membership_strength_vector(tree, clusters, labels, deaths=None):
    result = np.zeros(labels.shape[0], dtype=np.float32)
    if len(clusters) == 0 or len(tree.parent) == 0:
        return result
    if deaths is None:
        deaths = cluster_deaths(tree)
    root = tree.parent.min()
    by_label = deaths[_ordered_clusters(clusters) - root]
    for i in range(len(tree.child)):
        point = tree.child[i]
        if point >= root or labels[point] < 0:
            continue
        death = by_label[labels[point]]
        value = tree.lambda_val[i]
        if death == 0.0 or not np.isfinite(value):
            result[point] = 1.0
        else:
            result[point] = min(value, death) / death
    return result


@numba.njit(cache=NUMBA_CACHE)
def subtree_max_lambdas(parents, children, lambdas, num_points):
    """Largest lambda reached anywhere in the subtree of each node of a
    non-empty condensed tree, indexed by node id. Cluster ids start at
    ``num_points``.
    """
    num_nodes = max(parents.max(), children.max()) + 1
    deaths = np.zeros(num_nodes)
    cluster_parent = np.full(num_nodes, -1, dtype=np.intp)
    for i in range(parents.shape[0]):
        if lambdas[i] > deaths[parents[i]]:
            deaths[parents[i]] = lambdas[i]
        if children[i] >= num_points:
            cluster_parent[children[i]] = parents[i]

    # A child cluster always gets a larger id than its parent, so walking ids
    # downwards folds each subtree's largest lambda into its ancestors.
    for cluster in range(num_nodes - 1, num_points, -1):
        parent = cluster_parent[cluster]
        if parent >= 0 and deaths[cluster] > deaths[parent]:
            deaths[parent] = deaths[cluster]

    return deaths


@numba.njit(cache=NUMBA_CACHE)
def glosh_outlier_scores(parents, children, lambdas, num_points):
    """GLOSH outlier score of each point from a condensed tree, as in hdbscan.

    A point's score is ``(lambda_max - lambda_point) / lambda_max``, where
    ``lambda_max`` is the largest lambda reached anywhere in the subtree of
    the cluster the point falls out of. Cluster ids start at ``num_points``.
    """
    if parents.shape[0] == 0:
        return np.zeros(num_points)
    deaths = subtree_max_lambdas(parents, children, lambdas, num_points)

    scores = np.zeros(num_points)
    for i in range(parents.shape[0]):
        point = children[i]
        if point >= num_points:
            continue
        lambda_max = deaths[parents[i]]
        if lambda_max == 0.0 or not np.isfinite(lambdas[i]):
            scores[point] = 0.0
        else:
            scores[point] = (lambda_max - lambdas[i]) / lambda_max

    return scores
