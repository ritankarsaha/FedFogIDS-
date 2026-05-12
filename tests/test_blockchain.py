"""Tests for the blockchain ProvenanceLedger."""

import numpy as np
import pytest

from fedfogids.blockchain.block import RoundBlock
from fedfogids.blockchain.crypto import entropy_bits, sha256_weights
from fedfogids.blockchain.ledger import ProvenanceLedger


def _make_block(idx: int, prev_hash: str) -> RoundBlock:
    """Helper to create a minimal RoundBlock."""
    return RoundBlock(
        round_idx=idx,
        timestamp=float(idx),
        node_ids=[0, 1],
        grad_norms=[1.0, 1.5],
        weight_hash=sha256_weights(np.ones(10, dtype=np.float32)),
        delta_eps=0.01,
        cumulative_eps=0.01 * (idx + 1),
        prev_hash=prev_hash,
    )


def test_clean_chain_verifies() -> None:
    """Committing 5 blocks produces a chain that passes verification."""
    ledger = ProvenanceLedger()
    prev = "0" * 64
    for i in range(5):
        block = _make_block(i, prev)
        block_hash, _ = ledger.commit_round(block)
        prev = block_hash
    assert ledger.verify_chain() is True


def test_tampered_chain_fails() -> None:
    """Mutating a block field causes verify_chain() to return False."""
    ledger = ProvenanceLedger()
    prev = "0" * 64
    for i in range(3):
        block = _make_block(i, prev)
        h, _ = ledger.commit_round(block)
        prev = h

    # Directly mutate block data
    from dataclasses import replace
    original_block, original_hash = ledger._chain[1]
    tampered = replace(original_block, cumulative_eps=original_block.cumulative_eps + 0.999)
    ledger._chain[1] = (tampered, original_hash)

    assert ledger.verify_chain() is False


def test_genesis_block_prev_hash() -> None:
    """First block must have prev_hash equal to 64 zeros."""
    ledger = ProvenanceLedger()
    block = _make_block(0, "0" * 64)
    ledger.commit_round(block)
    assert ledger._chain[0][0].prev_hash == "0" * 64


def test_entropy_range() -> None:
    """SHA-256 hash entropy is between 3.5 and 5.0 bits."""
    weights = np.random.default_rng(99).standard_normal(64).astype(np.float32)
    h = sha256_weights(weights)
    entropy = entropy_bits(h)
    assert 3.5 <= entropy <= 5.0, f"Unexpected entropy={entropy:.3f} for hash={h[:8]}..."
