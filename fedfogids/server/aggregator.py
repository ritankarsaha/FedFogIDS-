"""FedAvg and FedProx aggregation functions for leaf weight vectors.

Note on shape mismatch: different local datasets produce different numbers of
leaves. Vectors are aligned by truncating to the minimum length before weighted
averaging. The truncated portion is treated as zero contribution.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def fedavg(updates: list[np.ndarray], sample_counts: list[int]) -> np.ndarray:
    """Weighted average of gradient updates, handling variable-length vectors.

    w = sum(n_k * u_k) / sum(n_k), aligned to min(len(u_k)) before averaging.
    """
    if not updates:
        raise ValueError("updates list is empty")

    min_len = min(len(u) for u in updates)
    total_samples = sum(sample_counts)
    if total_samples == 0:
        return np.zeros(min_len, dtype=np.float32)

    result = np.zeros(min_len, dtype=np.float64)
    for u, n in zip(updates, sample_counts):
        result += float(n) * u[:min_len].astype(np.float64)

    return (result / total_samples).astype(np.float32)


def fedprox(
    updates: list[np.ndarray],
    sample_counts: list[int],
    global_weights: np.ndarray,
    mu: float = 0.01,
) -> np.ndarray:
    """FedProx aggregation: FedAvg with proximal regularisation toward global_weights.

    Used in ablation study only. Adds mu * (u_k - w_global) penalty signal.
    """
    if not updates:
        raise ValueError("updates list is empty")

    min_len = min(len(u) for u in updates)
    total_samples = sum(sample_counts)
    if total_samples == 0:
        return np.zeros(min_len, dtype=np.float32)

    gw = global_weights[:min_len].astype(np.float64)
    result = np.zeros(min_len, dtype=np.float64)
    for u, n in zip(updates, sample_counts):
        u_aligned = u[:min_len].astype(np.float64)
        proximal_update = u_aligned - mu * (u_aligned - gw)
        result += float(n) * proximal_update

    return (result / total_samples).astype(np.float32)
