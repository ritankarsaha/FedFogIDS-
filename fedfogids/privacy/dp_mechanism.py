"""Gaussian differential privacy mechanism with L2 clipping."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


class DPMechanism:
    """Gaussian DP mechanism: clip gradient then add calibrated noise."""

    def __init__(self, clip_c: float, sigma: float) -> None:
        """Initialise with clipping threshold C and noise multiplier sigma."""
        self._clip_c = float(clip_c)
        self._sigma = float(sigma)

    def apply(self, update: np.ndarray) -> tuple[np.ndarray, float]:
        """Clip update to L2 ball, add Gaussian noise, return (noised, pre_clip_norm).

        Clipping: u_c = u / max(1, ||u||_2 / C)
        Noise:    u_n = u_c + N(0, sigma^2 * C^2 * I)
        """
        pre_clip_norm = float(np.linalg.norm(update))
        scale = max(1.0, pre_clip_norm / self._clip_c)
        update_clipped = update / scale

        if self._sigma > 0.0:
            noise_std = self._sigma * self._clip_c
            noise = np.random.default_rng().normal(0.0, noise_std, size=update_clipped.shape)
            update_noised = (update_clipped + noise).astype(np.float32)
        else:
            update_noised = update_clipped.astype(np.float32)

        return update_noised, pre_clip_norm

    @property
    def sigma(self) -> float:
        """Noise multiplier."""
        return self._sigma

    @property
    def clip_c(self) -> float:
        """L2 clipping threshold."""
        return self._clip_c
