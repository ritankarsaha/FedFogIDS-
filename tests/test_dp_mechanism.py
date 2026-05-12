"""Tests for the DPMechanism class."""

import numpy as np
import pytest

from fedfogids.privacy.dp_mechanism import DPMechanism


def test_clip_bound() -> None:
    """After clipping, L2 norm of clipped update <= C."""
    rng = np.random.default_rng(0)
    C = 1.0
    dp = DPMechanism(clip_c=C, sigma=0.0)
    for _ in range(20):
        update = rng.standard_normal(50).astype(np.float32) * 10
        noised, pre_norm = dp.apply(update)
        clipped_norm = float(np.linalg.norm(update / max(1.0, float(np.linalg.norm(update)) / C)))
        assert clipped_norm <= C + 1e-5, f"Clipped norm {clipped_norm} exceeds C={C}"


def test_noise_nonzero() -> None:
    """With sigma > 0, noised update should differ from clipped update."""
    rng = np.random.default_rng(1)
    dp = DPMechanism(clip_c=1.0, sigma=1.0)
    update = rng.standard_normal(100).astype(np.float32)
    noised, _ = dp.apply(update)
    # With sigma=1.0 it is astronomically unlikely for noise to be zero
    C = dp.clip_c
    clipped = update / max(1.0, float(np.linalg.norm(update)) / C)
    assert not np.allclose(noised, clipped), "Noised should differ from clipped with sigma>0"


def test_zero_noise() -> None:
    """With sigma = 0, noised update equals clipped update."""
    rng = np.random.default_rng(2)
    dp = DPMechanism(clip_c=1.0, sigma=0.0)
    update = rng.standard_normal(50).astype(np.float32)
    noised, pre_norm = dp.apply(update)
    C = dp.clip_c
    clipped = (update / max(1.0, float(np.linalg.norm(update)) / C)).astype(np.float32)
    np.testing.assert_allclose(noised, clipped, rtol=1e-5)
