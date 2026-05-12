"""Cryptographic utilities for blockchain block hashing."""

import hashlib
import math

import numpy as np


def sha256_weights(weights: np.ndarray) -> str:
    """SHA-256 of the raw bytes of a float32 array. Always converts to float32 first."""
    return hashlib.sha256(weights.astype(np.float32).tobytes()).hexdigest()


def sha256_block(block_json: str) -> str:
    """SHA-256 of a block's canonical JSON string."""
    return hashlib.sha256(block_json.encode("utf-8")).hexdigest()


def entropy_bits(hash_hex: str) -> float:
    """Shannon entropy of the hex character distribution of a hash string.

    H = -sum(p(c) * log2(p(c))) over unique hex characters in the string.
    """
    if not hash_hex:
        return 0.0
    counts: dict[str, int] = {}
    for ch in hash_hex:
        counts[ch] = counts.get(ch, 0) + 1
    total = len(hash_hex)
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / total
        if p > 0:
            entropy -= p * math.log2(p)
    return float(entropy)
