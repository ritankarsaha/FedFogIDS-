"""Moments Accountant for (epsilon, delta)-DP composition tracking."""

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)

try:
    from autodp import rdp_acct, rdp_bank
    _HAS_AUTODP = True
except ImportError:
    _HAS_AUTODP = False
    logger.warning("autodp not available, falling back to analytic Gaussian accountant.")


def _analytic_delta_eps(sigma: float, q: float, delta: float) -> float:
    """Per-step epsilon approximation: q * sqrt(2 * ln(1.25/delta)) / sigma."""
    if sigma <= 0:
        return float("inf")
    if delta <= 0:
        return float("inf")
    return float(q * math.sqrt(2.0 * math.log(1.25 / delta)) / sigma)


class MomentsAccountant:
    """Tracks cumulative (epsilon, delta)-DP cost over multiple mechanism steps."""

    def __init__(self) -> None:
        """Initialise with empty privacy budget log."""
        self._spent: list[tuple[float, float, float]] = []

    def step(self, sigma: float, q: float, delta: float) -> float:
        """Record one mechanism step and return its per-step epsilon cost."""
        self._spent.append((sigma, q, delta))
        delta_eps = _analytic_delta_eps(sigma, q, delta)
        logger.debug("Accountant step: sigma=%.3f q=%.4f delta=%.2e → Δε=%.4f", sigma, q, delta, delta_eps)
        return delta_eps

    def get_epsilon(self, delta: float) -> float:
        """Return total accumulated epsilon for the given delta.

        Uses autodp RDP composition if available, else sum of per-step epsilons.
        """
        if not self._spent:
            return 0.0

        if _HAS_AUTODP:
            try:
                return self._get_epsilon_autodp(delta)
            except Exception as exc:
                logger.warning("autodp composition failed (%s), falling back to sum.", exc)

        # Conservative fallback: sum of analytic per-step epsilons
        total = sum(_analytic_delta_eps(s, q, delta) for s, q, _ in self._spent)
        return float(total)

    def _get_epsilon_autodp(self, delta: float) -> float:
        """Compute epsilon using autodp's RDP accountant."""
        acct = rdp_acct.anaRDPacct()
        for sigma, q, _ in self._spent:
            if sigma <= 0:
                return float("inf")
            acct.compose_mechanism(lambda s=sigma, qq=q: rdp_bank.RDP_gaussian({"sigma": s}, qq))
        eps = acct.get_eps(delta)
        return float(eps)

    def reset(self) -> None:
        """Clear all recorded privacy steps."""
        self._spent = []

    @property
    def total_steps(self) -> int:
        """Number of mechanism steps recorded."""
        return len(self._spent)
