"""Tests for the FedAvg aggregator."""

import numpy as np
import pytest

from fedfogids.server.aggregator import fedavg


def test_equal_weights() -> None:
    """With equal sample counts, fedavg equals simple mean."""
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([3.0, 4.0, 5.0], dtype=np.float32)
    result = fedavg([a, b], [10, 10])
    expected = np.array([2.0, 3.0, 4.0], dtype=np.float32)
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_unequal_weights() -> None:
    """Larger sample count pulls average toward its update."""
    a = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    result = fedavg([a, b], [1, 9])
    # Expected: (1*0 + 9*1) / 10 = 0.9
    np.testing.assert_allclose(result, np.full(3, 0.9, dtype=np.float32), rtol=1e-5)
    assert float(result[0]) > 0.5, "Larger node should dominate the average"


def test_shape_consistency() -> None:
    """Output shape matches the minimum-length input update shape."""
    a = np.ones(10, dtype=np.float32)
    b = np.ones(15, dtype=np.float32)
    result = fedavg([a, b], [5, 5])
    assert result.shape == (10,), f"Expected shape (10,), got {result.shape}"
