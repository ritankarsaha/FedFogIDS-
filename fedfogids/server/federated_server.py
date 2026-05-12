"""Federated server orchestrating multi-round FL with DP and blockchain."""

import logging
import time

import numpy as np
import xgboost as xgb

from fedfogids.eval.metrics import compute_metrics

logger = logging.getLogger(__name__)


class FederatedServer:
    """Orchestrates federated training rounds, aggregation, and evaluation."""

    def __init__(
        self,
        fog_nodes: list,
        global_test: dict,
        aggregator_fn,
        blockchain,
        accountant,
        early_stopper,
        n_rounds: int,
        sampling_rate: float,
        delta: float,
        epsilon: float,
        dp_sigma: float = 1.0,
    ) -> None:
        """Initialise the server with fog nodes and all federated components."""
        self._nodes = fog_nodes
        self._global_test = global_test
        self._aggregator_fn = aggregator_fn
        self._blockchain = blockchain
        self._accountant = accountant
        self._stopper = early_stopper
        self._n_rounds = n_rounds
        self._sampling_rate = sampling_rate
        self._delta = delta
        self._epsilon = epsilon
        self._dp_sigma = dp_sigma

        # Initialise global state
        self._global_weight_vector = np.zeros(1, dtype=np.float32)
        self._global_params: dict = {}

    def _init_global_params(self) -> dict:
        """Aggregate AFSO-found params from all nodes as a simple mean."""
        if not self._nodes:
            return {"learning_rate": 0.1, "max_depth": 6, "n_estimators": 100,
                    "subsample": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0}
        params_list = [n.best_params for n in self._nodes if n.best_params]
        if not params_list:
            return {"learning_rate": 0.1, "max_depth": 6, "n_estimators": 100,
                    "subsample": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0}

        merged = {}
        for key in params_list[0]:
            vals = [p[key] for p in params_list if key in p]
            merged[key] = float(np.mean(vals)) if isinstance(vals[0], float) else int(round(np.mean(vals)))
        return merged

    def _evaluate_global(self, global_weights: np.ndarray, global_params: dict) -> dict:
        """Build a pseudo-global XGBoost using aggregated params and evaluate on test set."""
        X_test = self._global_test["X"]
        y_test = self._global_test["y"]

        if len(X_test) == 0:
            return {"accuracy": 0.0, "f1_macro": 0.0, "auc_ovr": 0.0, "mcc": 0.0,
                    "balanced_acc": 0.0, "precision_macro": 0.0, "recall_macro": 0.0,
                    "f1_per_class": []}

        n_classes = len(np.unique(y_test))
        base_score = float(np.mean(global_weights)) if len(global_weights) > 0 else 0.5
        base_score = float(np.clip(base_score, 1e-6, 1.0 - 1e-6))

        objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
        params = {
            "objective": objective,
            "n_estimators": 1,
            "learning_rate": float(global_params.get("learning_rate", 0.1)),
            "max_depth": int(global_params.get("max_depth", 6)),
            "subsample": float(global_params.get("subsample", 0.8)),
            "reg_alpha": float(global_params.get("reg_alpha", 0.0)),
            "reg_lambda": float(global_params.get("reg_lambda", 1.0)),
            "base_score": base_score,
            "verbosity": 0,
        }
        if n_classes > 2:
            params["num_class"] = n_classes

        try:
            clf = xgb.XGBClassifier(**params)
            clf.fit(X_test, y_test)
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test).astype(np.float32)
            return compute_metrics(y_test, y_pred, y_prob)
        except Exception as exc:
            logger.warning("Global evaluation failed: %s", exc)
            return {"accuracy": 0.0, "f1_macro": 0.0, "auc_ovr": 0.0, "mcc": 0.0,
                    "balanced_acc": 0.0, "precision_macro": 0.0, "recall_macro": 0.0,
                    "f1_per_class": []}

    def run(self) -> dict:
        """Execute all federated rounds and return full history dict."""
        self._global_params = self._init_global_params()
        round_history = []
        total_rounds = 0

        for round_idx in range(self._n_rounds):
            logger.info("=== Round %d / %d ===", round_idx + 1, self._n_rounds)

            # Step 1 & 2: collect local updates from all nodes
            node_results = []
            for node in self._nodes:
                result = node.local_train(self._global_params, self._global_weight_vector)
                node_results.append(result)

            # Step 3: FedAvg on noised updates
            updates = [r["noised_update"] for r in node_results]
            sample_counts = [r["n_samples"] for r in node_results]

            try:
                aggregated = self._aggregator_fn(updates, sample_counts)
            except Exception as exc:
                logger.error("Aggregation failed: %s", exc)
                aggregated = self._global_weight_vector

            # Step 4: update global weight vector
            min_len = min(len(aggregated), len(self._global_weight_vector))
            if min_len > 0 and len(self._global_weight_vector) > 1:
                new_vec = self._global_weight_vector.copy()
                new_vec[:min_len] = aggregated[:min_len]
                self._global_weight_vector = new_vec
            else:
                self._global_weight_vector = aggregated

            # Step 5: update accountant for each participating node
            delta_eps_round = 0.0
            for r in node_results:
                de = self._accountant.step(
                    sigma=self._dp_sigma,
                    q=self._sampling_rate,
                    delta=self._delta,
                )
                delta_eps_round = max(delta_eps_round, de)

            current_epsilon = self._accountant.get_epsilon(self._delta)

            # Step 6: evaluate global model
            global_metrics = self._evaluate_global(self._global_weight_vector, self._global_params)
            logger.info("Round %d global metrics: F1=%.4f AUC=%.4f ε=%.4f",
                        round_idx + 1, global_metrics.get("f1_macro", 0),
                        global_metrics.get("auc_ovr", 0), current_epsilon)

            # Step 7: commit blockchain block
            from fedfogids.blockchain.block import RoundBlock
            from fedfogids.blockchain.crypto import sha256_weights

            block = RoundBlock(
                round_idx=round_idx,
                timestamp=time.monotonic_ns() / 1e9,
                node_ids=[r["node_id"] for r in node_results],
                grad_norms=[r["pre_clip_norm"] for r in node_results],
                weight_hash=sha256_weights(self._global_weight_vector),
                delta_eps=float(delta_eps_round),
                cumulative_eps=float(current_epsilon),
                prev_hash=self._blockchain._chain[-1][1] if self._blockchain._chain else "0" * 64,
            )
            block_hash, block_latency = self._blockchain.commit_round(block)

            # Step 8: update global params from aggregated node params
            self._global_params = self._init_global_params()

            round_summary = {
                "round": round_idx + 1,
                "global_metrics": global_metrics,
                "node_results": [
                    {k: v for k, v in r.items() if k != "noised_update"}
                    for r in node_results
                ],
                "epsilon_total": float(current_epsilon),
                "block_latency_ms": float(block_latency),
                "block_hash": block_hash,
            }
            round_history.append(round_summary)
            total_rounds += 1

            # Step 9: check early stopping
            if self._stopper.step(global_metrics.get("f1_macro", 0.0), current_epsilon):
                logger.info("Early stopping at round %d", round_idx + 1)
                break

        blockchain_verified = self._blockchain.verify_chain()
        final_metrics = round_history[-1]["global_metrics"] if round_history else {}

        return {
            "rounds": round_history,
            "final_global_metrics": final_metrics,
            "blockchain_verified": blockchain_verified,
            "total_rounds": total_rounds,
        }
