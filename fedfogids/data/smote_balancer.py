"""SMOTE-based class balancing for imbalanced training sets."""

import logging

import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTE

logger = logging.getLogger(__name__)


def balance(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Balance a training set using SMOTE or RandomOverSampler.

    Uses SMOTE if minority class count >= 6, else RandomOverSampler.
    Returns balanced (X, y) arrays.
    """
    classes, counts = np.unique(y_train, return_counts=True)
    min_count = counts.min()

    if min_count >= 6:
        sampler = SMOTE(random_state=seed, k_neighbors=5)
        method = "SMOTE"
    else:
        sampler = RandomOverSampler(random_state=seed)
        method = "RandomOverSampler"

    logger.info(
        "Balancing with %s: %d classes, min_count=%d, total=%d",
        method, len(classes), min_count, len(y_train),
    )

    X_bal, y_bal = sampler.fit_resample(X_train, y_train)
    logger.info("Balanced size: %d", len(y_bal))
    return X_bal.astype(np.float32), y_bal.astype(np.int32)
