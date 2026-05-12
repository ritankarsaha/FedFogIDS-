"""Tampering simulation to demonstrate blockchain detection capability."""

import logging

from fedfogids.blockchain.ledger import ProvenanceLedger

logger = logging.getLogger(__name__)


def simulate_tampering(ledger: ProvenanceLedger, target_round: int) -> dict:
    """Mutate a block field, verify detection, then restore the original.

    Mutates cumulative_eps by +0.001 in the target round's block,
    runs verify_chain(), asserts it returns False, then restores.
    Returns {"tampered_round": int, "detected": bool, "field_mutated": str}.
    """
    block = ledger.get_block(target_round)
    chain_idx = next(
        i for i, (b, _) in enumerate(ledger._chain) if b.round_idx == target_round
    )

    original_eps = block.cumulative_eps
    # Mutate in place
    object.__setattr__(block, "cumulative_eps", original_eps + 0.001) if hasattr(block, "__dataclass_fields__") else None
    # dataclass is not frozen, so direct assignment works
    ledger._chain[chain_idx][0].cumulative_eps  # confirm access

    # Perform mutation by rebuilding chain entry
    from dataclasses import replace
    tampered_block = replace(block, cumulative_eps=original_eps + 0.001)
    original_entry = ledger._chain[chain_idx]
    ledger._chain[chain_idx] = (tampered_block, original_entry[1])

    detected = not ledger.verify_chain()

    # Restore original
    ledger._chain[chain_idx] = original_entry

    # Sanity check: chain should verify again after restore
    assert ledger.verify_chain(), "Chain should verify after restoration"

    logger.info(
        "Tampering sim: round=%d detected=%s field='cumulative_eps'",
        target_round, detected,
    )
    return {
        "tampered_round": target_round,
        "detected": detected,
        "field_mutated": "cumulative_eps",
    }
