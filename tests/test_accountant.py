"""Tests for the MomentsAccountant class."""

import pytest

from fedfogids.privacy.moments_accountant import MomentsAccountant


def test_monotone_epsilon() -> None:
    """After each step, get_epsilon() is non-decreasing."""
    acct = MomentsAccountant()
    prev = 0.0
    for _ in range(5):
        acct.step(sigma=1.0, q=0.1, delta=1e-5)
        current = acct.get_epsilon(1e-5)
        assert current >= prev - 1e-9, f"Epsilon decreased: {current} < {prev}"
        prev = current


def test_zero_sigma_no_privacy() -> None:
    """sigma=0 → epsilon should be effectively infinite (> 1000)."""
    acct = MomentsAccountant()
    acct.step(sigma=0.0, q=0.1, delta=1e-5)
    eps = acct.get_epsilon(1e-5)
    assert eps > 1000, f"Expected eps > 1000 for sigma=0, got {eps}"


def test_large_sigma_tight_privacy() -> None:
    """sigma=100, one step → epsilon should be very small (< 0.01)."""
    acct = MomentsAccountant()
    acct.step(sigma=100.0, q=0.01, delta=1e-5)
    eps = acct.get_epsilon(1e-5)
    assert eps < 0.01, f"Expected eps < 0.01 for sigma=100, got {eps}"
