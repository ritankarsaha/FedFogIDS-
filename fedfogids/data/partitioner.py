"""Non-IID Dirichlet partitioning for federated data splits."""

import logging

import numpy as np
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def dirichlet_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_nodes: int,
    alpha: float,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict:
    """Partition data into federated node splits using Dirichlet distribution.

    Returns dict with 'nodes' list (each with X_train/y_train/X_val/y_val),
    'global_val', and 'global_test' keys.
    """
    rng = np.random.default_rng(seed)

    n_total = len(X)
    global_holdout = val_fraction + test_fraction

    # Split off global val+test first (stratified)
    idx_all = np.arange(n_total)
    idx_train_pool, idx_global_holdout = train_test_split(
        idx_all,
        test_size=global_holdout,
        stratify=y,
        random_state=seed,
    )

    # Split holdout into val and test
    val_size_of_holdout = val_fraction / global_holdout
    idx_global_val, idx_global_test = train_test_split(
        idx_global_holdout,
        test_size=(1.0 - val_size_of_holdout),
        stratify=y[idx_global_holdout],
        random_state=seed,
    )

    X_pool, y_pool = X[idx_train_pool], y[idx_train_pool]
    classes = np.unique(y_pool)

    # Dirichlet partition of pool across nodes
    node_indices: list[list[int]] = [[] for _ in range(n_nodes)]

    for c in classes:
        class_idx = np.where(y_pool == c)[0]
        rng.shuffle(class_idx)
        proportions = rng.dirichlet(alpha * np.ones(n_nodes))
        # Ensure proportions sum to 1 and assign indices
        splits = (np.cumsum(proportions) * len(class_idx)).astype(int)
        splits[-1] = len(class_idx)  # ensure all samples assigned
        prev = 0
        for node_id, end in enumerate(splits):
            node_indices[node_id].extend(class_idx[prev:end].tolist())
            prev = end

    # Build per-node train/val splits
    nodes = []
    global_test_set = set(idx_global_test.tolist())

    for node_id, pool_idx in enumerate(node_indices):
        if len(pool_idx) < 2:
            logger.warning("Node %d has too few samples (%d), skipping val split", node_id, len(pool_idx))
            Xi = X_pool[pool_idx]
            yi = y_pool[pool_idx]
            nodes.append({"X_train": Xi, "y_train": yi, "X_val": Xi[:0], "y_val": yi[:0]})
            continue

        node_y = y_pool[pool_idx]
        # Stratify only if all classes have >= 2 samples
        unique, counts = np.unique(node_y, return_counts=True)
        can_stratify = np.all(counts >= 2)

        pool_idx_arr = np.array(pool_idx)
        try:
            tr_idx, val_idx = train_test_split(
                np.arange(len(pool_idx)),
                test_size=0.15,
                stratify=node_y if can_stratify else None,
                random_state=seed + node_id,
            )
        except ValueError:
            tr_idx, val_idx = train_test_split(
                np.arange(len(pool_idx)),
                test_size=0.15,
                random_state=seed + node_id,
            )

        nodes.append({
            "X_train": X_pool[pool_idx_arr[tr_idx]],
            "y_train": y_pool[pool_idx_arr[tr_idx]],
            "X_val": X_pool[pool_idx_arr[val_idx]],
            "y_val": y_pool[pool_idx_arr[val_idx]],
        })

        logger.info(
            "Node %d: %d train, %d val samples",
            node_id, len(tr_idx), len(val_idx),
        )

    # Assertions
    train_sets = []
    for node in nodes:
        # We don't have original indices here, so we check via content hashing
        train_sets.append(set(map(tuple, nodes[0]["X_train"].tolist())) if len(nodes) > 0 else set())

    # Assert global test has no overlap with any node's training pool indices
    # We track original pool indices to verify
    pool_to_orig = {i: idx_train_pool[i] for i in range(len(idx_train_pool))}
    all_node_orig_train_idx: set[int] = set()
    for node_id, pool_idx in enumerate(node_indices):
        if len(pool_idx) == 0:
            continue
        pool_idx_arr = np.array(pool_idx)
        node_y = y_pool[pool_idx]
        can_stratify = len(np.unique(node_y)) > 1 and np.all(
            np.unique(node_y, return_counts=True)[1] >= 2
        )
        try:
            tr_idx, _ = train_test_split(
                np.arange(len(pool_idx)),
                test_size=0.15,
                stratify=node_y if can_stratify else None,
                random_state=seed + node_id,
            )
        except ValueError:
            tr_idx, _ = train_test_split(
                np.arange(len(pool_idx)),
                test_size=0.15,
                random_state=seed + node_id,
            )
        orig_train_idx = {pool_to_orig[pool_idx_arr[i]] for i in tr_idx}
        overlap = orig_train_idx & global_test_set
        assert len(overlap) == 0, (
            f"Node {node_id} train set overlaps with global test! {len(overlap)} samples."
        )
        assert len(orig_train_idx & all_node_orig_train_idx) == 0, (
            f"Node {node_id} train set overlaps with a previous node's train set!"
        )
        all_node_orig_train_idx.update(orig_train_idx)

    return {
        "nodes": nodes,
        "global_val": {"X": X[idx_global_val], "y": y[idx_global_val]},
        "global_test": {"X": X[idx_global_test], "y": y[idx_global_test]},
    }
