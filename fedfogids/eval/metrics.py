"""Unified metrics computation using scikit-learn."""

import logging

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """Compute a standard suite of classification metrics.

    Returns accuracy, F1-macro, per-class F1, AUC-OVR, MCC,
    balanced accuracy, precision-macro, and recall-macro.
    """
    result: dict = {}

    result["accuracy"] = float(accuracy_score(y_true, y_pred))
    result["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    result["f1_per_class"] = [
        float(v) for v in f1_score(y_true, y_pred, average=None, zero_division=0)
    ]
    result["balanced_acc"] = float(balanced_accuracy_score(y_true, y_pred))
    result["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    result["precision_macro"] = float(
        precision_score(y_true, y_pred, average="macro", zero_division=0)
    )
    result["recall_macro"] = float(
        recall_score(y_true, y_pred, average="macro", zero_division=0)
    )

    try:
        n_classes = y_prob.shape[1] if y_prob.ndim > 1 else 2
        if n_classes > 2:
            result["auc_ovr"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        else:
            prob_col = y_prob[:, 1] if y_prob.ndim > 1 else y_prob
            result["auc_ovr"] = float(roc_auc_score(y_true, prob_col))
    except (ValueError, IndexError) as exc:
        logger.warning("AUC computation failed: %s", exc)
        result["auc_ovr"] = 0.0

    return result
