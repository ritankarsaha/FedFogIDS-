"""Binary search for the minimal sigma satisfying a target (epsilon, delta)-DP budget."""

import logging

from fedfogids.privacy.moments_accountant import MomentsAccountant

logger = logging.getLogger(__name__)


def compute_sigma(
    target_epsilon: float,
    delta: float,
    clip_c: float,
    n_rounds: int,
    sampling_rate: float,
) -> float:
    """Find the smallest sigma giving total (target_epsilon, delta)-DP over n_rounds.

    Uses binary search over sigma in [0.01, 100].
    Returns 0.0 if target_epsilon is infinite (no noise needed).
    """
    if target_epsilon == float("inf"):
        return 0.0

    if n_rounds <= 0:
        return 0.0

    lo, hi = 0.01, 100.0
    tol = 1e-4
    max_iter = 60

    def _simulate(sigma: float) -> float:
        acct = MomentsAccountant()
        for _ in range(n_rounds):
            acct.step(sigma, sampling_rate, delta)
        return acct.get_epsilon(delta)

    # Check if even sigma=hi is insufficient
    if _simulate(hi) > target_epsilon:
        logger.warning(
            "Cannot satisfy ε=%.4f with sigma up to %.1f; returning sigma=%.1f",
            target_epsilon, hi, hi,
        )
        return hi

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        eps = _simulate(mid)
        if eps <= target_epsilon:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break

    sigma = float(hi)
    achieved_eps = _simulate(sigma)
    logger.info(
        "sigma=%.6f achieves ε=%.6f (target=%.4f) over %d rounds at q=%.4f",
        sigma, achieved_eps, target_epsilon, n_rounds, sampling_rate,
    )
    return sigma
