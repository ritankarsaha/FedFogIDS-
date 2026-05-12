"""Fog node: local training, DP update, and AFSO hyperparameter search."""

import logging
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from fedfogids.data.smote_balancer import balance
from fedfogids.fog.afso_optimizer import SmartAFSO
from fedfogids.fog.xgboost_adapter import XGBoostAdapter

logger = logging.getLogger(__name__)


class FogNode:
    """Simulated fog node that trains a local XGBoost model each round."""

    def __init__(
        self,
        node_id: int,
        local_data: dict,
        dp_mechanism,
        afso_params: dict,
        seed: int,
    ) -> None:
        """Initialise fog node with local data and configuration."""
        self.node_id = node_id
        self._data = local_data
        self._dp = dp_mechanism
        self._afso_params = afso_params
        self._seed = seed
        self.best_params: dict = {}
        self._adapter: XGBoostAdapter | None = None

    def initialize(self) -> None:
        """Run AFSO on local data to find best hyperparameters."""
        X_tr = self._data["X_train"]
        y_tr = self._data["y_train"]
        X_val = self._data["X_val"]
        y_val = self._data["y_val"]

        if len(X_val) == 0 or len(np.unique(y_tr)) < 2:
            self.best_params = {
                "learning_rate": 0.1,
                "max_depth": 6,
                "n_estimators": 100,
                "subsample": 0.8,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
            }
            logger.info("Node %d: skipped AFSO (insufficient data), using defaults", self.node_id)
            return

        afso = SmartAFSO(
            population=self._afso_params.get("afso_population", 10),
            iterations=self._afso_params.get("afso_iterations", 10),
            lr_range=self._afso_params.get("xgb_lr_range", [0.01, 0.3]),
            depth_range=self._afso_params.get("xgb_depth_range", [3, 10]),
            n_est_range=self._afso_params.get("xgb_n_estimators_range", [50, 200]),
            seed=self._seed,
        )
        self.best_params = afso.optimize(X_tr, y_tr, X_val, y_val)
        logger.info("Node %d AFSO complete: %s", self.node_id, self.best_params)

    def local_train(
        self,
        global_params: dict,
        global_weight_vector: np.ndarray,
    ) -> dict:
        """Train local model, apply DP, and return update dict."""
        t_start = time.perf_counter()

        X_tr = self._data["X_train"]
        y_tr = self._data["y_train"]
        X_val = self._data["X_val"]
        y_val = self._data["y_val"]

        # Step 1: balance local training data
        if len(X_tr) > 0 and len(np.unique(y_tr)) > 1:
            X_bal, y_bal = balance(X_tr, y_tr, seed=self._seed)
        else:
            X_bal, y_bal = X_tr, y_tr

        # Step 2: train local XGBoost using global_params merged with local best
        train_params = dict(global_params)
        train_params["random_state"] = self._seed

        self._adapter = XGBoostAdapter(train_params)
        self._adapter.fit(X_bal, y_bal)

        # Step 3: extract leaf weight vector
        leaf_weights = self._adapter.get_leaf_weights()

        # Step 4: compute delta aligned to global_weight_vector shape.
        if len(global_weight_vector) <= 1:
            delta = leaf_weights.copy()
        else:
            min_len = min(len(leaf_weights), len(global_weight_vector))
            local_part = leaf_weights[:min_len]
            global_part = global_weight_vector[:min_len]
            diff = local_part - global_part
            # Pad or truncate to exactly global_weight_vector length
            if min_len < len(global_weight_vector):
                delta = np.concatenate([diff, np.zeros(len(global_weight_vector) - min_len, dtype=np.float32)])
            else:
                delta = diff

        pre_clip_norm = float(np.linalg.norm(delta))

        # Step 5: apply DP mechanism
        noised_delta, _ = self._dp.apply(delta)

        # Step 6: compute local validation metrics
        local_metrics = {}
        if len(X_val) > 0 and self._adapter is not None:
            y_pred = self._adapter.predict(X_val)
            y_prob = self._adapter.predict_proba(X_val)
            n_classes = y_prob.shape[1]
            local_metrics["accuracy"] = float(accuracy_score(y_val, y_pred))
            local_metrics["f1_macro"] = float(
                f1_score(y_val, y_pred, average="macro", zero_division=0)
            )
            try:
                if n_classes > 2:
                    local_metrics["auc"] = float(
                        roc_auc_score(y_val, y_prob, multi_class="ovr", average="macro")
                    )
                else:
                    local_metrics["auc"] = float(roc_auc_score(y_val, y_prob[:, 1]))
            except ValueError:
                local_metrics["auc"] = 0.0
        else:
            local_metrics = {"accuracy": 0.0, "f1_macro": 0.0, "auc": 0.0}

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "node_id": self.node_id,
            "noised_update": noised_delta,
            "pre_clip_norm": pre_clip_norm,
            "n_samples": int(len(X_bal)),
            "local_metrics": local_metrics,
            "latency_ms": float(latency_ms),
        }

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (y_pred, y_prob) using the current local model."""
        if self._adapter is None:
            raise RuntimeError(f"Node {self.node_id} has not been trained yet.")
        return self._adapter.predict(X), self._adapter.predict_proba(X)
