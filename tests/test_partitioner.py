"""Tests for the Dirichlet data partitioner."""

import numpy as np
import pytest

from fedfogids.data.partitioner import dirichlet_partition


def test_no_overlap(tiny_partition: dict) -> None:
    """No sample (by content hash) appears in more than one node's train set."""
    seen: set[bytes] = set()
    for node in tiny_partition["nodes"]:
        for row in node["X_train"]:
            h = row.tobytes()
            assert h not in seen, "Duplicate training sample found across nodes"
            seen.add(h)


def test_sizes_sum(tiny_partition: dict, small_data: tuple) -> None:
    """Sum of all splits approximately equals total sample count."""
    X, y = small_data
    total = len(X)
    parts = tiny_partition
    counted = (
        sum(len(n["X_train"]) + len(n["X_val"]) for n in parts["nodes"])
        + len(parts["global_val"]["X"])
        + len(parts["global_test"]["X"])
    )
    # Allow small rounding difference (<=5 samples)
    assert abs(counted - total) <= 5, f"Size mismatch: {counted} vs {total}"


def test_global_test_clean(tiny_partition: dict) -> None:
    """Global test set shares no rows with any node's training set."""
    test_rows = {row.tobytes() for row in tiny_partition["global_test"]["X"]}
    for node in tiny_partition["nodes"]:
        for row in node["X_train"]:
            assert row.tobytes() not in test_rows, "Test/train leakage detected"
