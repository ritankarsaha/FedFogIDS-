"""Early stopping based on validation F1 plateau or epsilon budget cap."""

import logging

logger = logging.getLogger(__name__)


class EarlyStopper:
    """Stop training when F1 plateaus or privacy budget is exhausted."""

    def __init__(self, patience: int, epsilon_cap: float | None) -> None:
        """Initialise with plateau patience and optional epsilon cap."""
        self._patience = patience
        self._epsilon_cap = epsilon_cap
        self._best_f1 = -1.0
        self._no_improve = 0

    def step(self, val_f1: float, current_epsilon: float) -> bool:
        """Return True if training should stop.

        Stops if F1 has not improved by > 0.001 for patience rounds,
        or if current_epsilon >= epsilon_cap.
        """
        if self._epsilon_cap is not None and current_epsilon >= self._epsilon_cap:
            logger.info(
                "Early stop: epsilon cap reached (ε=%.4f >= cap=%.4f)",
                current_epsilon, self._epsilon_cap,
            )
            return True

        if val_f1 > self._best_f1 + 0.001:
            self._best_f1 = val_f1
            self._no_improve = 0
        else:
            self._no_improve += 1
            if self._no_improve >= self._patience:
                logger.info(
                    "Early stop: F1 did not improve for %d rounds (best=%.4f)",
                    self._patience, self._best_f1,
                )
                return True

        return False
