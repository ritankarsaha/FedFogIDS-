"""RoundBlock dataclass representing one federated round's provenance record."""

import json
import time
from dataclasses import asdict, dataclass


@dataclass
class RoundBlock:
    """Immutable record of one federated training round for provenance."""

    round_idx: int
    timestamp: float          # time.monotonic_ns() / 1e9
    node_ids: list[int]
    grad_norms: list[float]   # pre-clip L2 norm per node
    weight_hash: str          # SHA-256 hex of aggregated weight vector
    delta_eps: float          # privacy cost this round
    cumulative_eps: float     # total privacy spent so far
    prev_hash: str            # hash of previous block ("0"*64 for genesis)

    def to_json(self) -> str:
        """Serialise block to canonical JSON string (sorted keys)."""
        return json.dumps(asdict(self), sort_keys=True)
