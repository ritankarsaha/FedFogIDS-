"""XGBoost wrapper with leaf-weight extraction for federated learning."""

import logging
import re

import numpy as np
import xgboost as xgb

logger = logging.getLogger(__name__)

_LEAF_PATTERN = re.compile(r"leaf=([-\d.eE+]+)")


class XGBoostAdapter:
    """XGBoost classifier with FL-compatible leaf weight interface.

    Treats concatenated leaf scores as the gradient update vector for FedAvg.
    """

    def __init__(self, params: dict) -> None:
        """Initialise with XGBoost hyperparameter dict."""
        self._params = dict(params)
        self._model: xgb.XGBClassifier | None = None
        self._weight_vector: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train a fresh XGBoost classifier on (X, y)."""
        n_classes = len(np.unique(y))
        objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
        p = {
            "objective": objective,
            "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
            "use_label_encoder": False,
            "verbosity": 0,
            "random_state": self._params.get("random_state", 42),
            "n_estimators": int(self._params.get("n_estimators", 100)),
            "learning_rate": float(self._params.get("learning_rate", 0.1)),
            "max_depth": int(self._params.get("max_depth", 6)),
            "subsample": float(self._params.get("subsample", 0.8)),
            "reg_alpha": float(self._params.get("reg_alpha", 0.0)),
            "reg_lambda": float(self._params.get("reg_lambda", 1.0)),
        }
        if n_classes > 2:
            p["num_class"] = n_classes
        if "base_score" in self._params:
            p["base_score"] = float(self._params["base_score"])

        self._model = xgb.XGBClassifier(**{k: v for k, v in p.items() if k != "use_label_encoder"})
        self._model.fit(X, y)
        self._weight_vector = self.get_leaf_weights()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return class predictions."""
        if self._model is None:
            raise RuntimeError("Model not trained yet.")
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability matrix."""
        if self._model is None:
            raise RuntimeError("Model not trained yet.")
        proba = self._model.predict_proba(X)
        return proba.astype(np.float32)

    def get_leaf_weights(self) -> np.ndarray:
        """Extract all leaf scores from all trees as a flat float32 vector."""
        if self._model is None:
            raise RuntimeError("Model not trained yet.")
        dump = self._model.get_booster().get_dump(with_stats=False)
        weights = []
        for tree_str in dump:
            for match in _LEAF_PATTERN.finditer(tree_str):
                weights.append(float(match.group(1)))
        if not weights:
            return np.zeros(1, dtype=np.float32)
        return np.array(weights, dtype=np.float32)

    def set_leaf_weights(self, weights: np.ndarray) -> None:
        """Store an external weight vector (used as reference for delta computation)."""
        self._weight_vector = weights.astype(np.float32)

    def get_params(self) -> dict:
        """Return current hyperparameter dict."""
        return dict(self._params)
