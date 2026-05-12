"""Shared pytest fixtures for FedFogIDS tests."""

import numpy as np
import pytest


@pytest.fixture
def small_data() -> tuple[np.ndarray, np.ndarray]:
    """200 samples, 10 features, 3 classes. Reproducible."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 10)).astype(np.float32)
    y = rng.integers(0, 3, size=200).astype(np.int32)
    return X, y


@pytest.fixture
def tiny_partition(small_data: tuple) -> dict:
    """Pre-partitioned into 3 nodes using Dirichlet split."""
    from fedfogids.data.partitioner import dirichlet_partition
    X, y = small_data
    return dirichlet_partition(
        X, y,
        n_nodes=3,
        alpha=0.5,
        val_fraction=0.15,
        test_fraction=0.15,
        seed=42,
    )
