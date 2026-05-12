"""ProvenanceLedger: append-only blockchain for federated round records."""

import logging
import time
from dataclasses import asdict

from fedfogids.blockchain.block import RoundBlock
from fedfogids.blockchain.crypto import sha256_block

logger = logging.getLogger(__name__)


class ProvenanceLedger:
    """Tamper-evident chain of RoundBlock records with hash-linking."""

    def __init__(self) -> None:
        """Initialise empty chain."""
        self._chain: list[tuple[RoundBlock, str]] = []

    def commit_round(self, block: RoundBlock) -> tuple[str, float]:
        """Append block to chain; return (block_hash, latency_ms).

        Latency covers serialisation + SHA-256 + list append.
        """
        t0 = time.perf_counter()
        block_json = block.to_json()
        block_hash = sha256_block(block_json)
        self._chain.append((block, block_hash))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug("Block %d committed: hash=%s latency=%.3f ms", block.round_idx, block_hash[:8], latency_ms)
        return block_hash, float(latency_ms)

    def verify_chain(self) -> bool:
        """Re-hash each block and verify hash-linking integrity.

        Returns True only if every block's stored hash and prev_hash are correct.
        """
        if not self._chain:
            return True

        prev_hash = "0" * 64
        for block, stored_hash in self._chain:
            # Check prev_hash linkage
            if block.prev_hash != prev_hash:
                logger.warning("Chain broken at round %d: prev_hash mismatch", block.round_idx)
                return False
            # Re-hash block
            recomputed = sha256_block(block.to_json())
            if recomputed != stored_hash:
                logger.warning("Chain broken at round %d: hash mismatch", block.round_idx)
                return False
            prev_hash = stored_hash

        return True

    def get_block(self, round_idx: int) -> RoundBlock:
        """Return block at the given round index."""
        for block, _ in self._chain:
            if block.round_idx == round_idx:
                return block
        raise KeyError(f"No block with round_idx={round_idx}")

    def __len__(self) -> int:
        """Number of blocks in chain."""
        return len(self._chain)

    def to_dict(self) -> list[dict]:
        """Serialise full chain as a list of dicts for report embedding."""
        return [
            {"block": asdict(block), "hash": h}
            for block, h in self._chain
        ]
