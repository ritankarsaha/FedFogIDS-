"""Artificial Fish Swarm Optimizer for XGBoost hyperparameter search."""

import logging

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import xgboost as xgb

logger = logging.getLogger(__name__)


def _eval_fitness(
    params: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
) -> float:
    """Compute F_Smart fitness for a hyperparameter vector."""
    lr = float(np.clip(params[0], 0.001, 1.0))
    depth = int(np.clip(round(params[1]), 1, 15))
    n_est = int(np.clip(round(params[2]), 10, 300))
    subsample = float(np.clip(params[3], 0.3, 1.0))
    reg_alpha = float(np.clip(params[4], 0.0, 10.0))
    reg_lambda = float(np.clip(params[5], 0.0, 10.0))

    objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
    model_params = {
        "objective": objective,
        "n_estimators": 30,  # small model for fast fitness evaluation
        "learning_rate": lr,
        "max_depth": depth,
        "subsample": subsample,
        "reg_alpha": reg_alpha,
        "reg_lambda": reg_lambda,
        "verbosity": 0,
        "use_label_encoder": False,
    }
    if n_classes > 2:
        model_params["num_class"] = n_classes

    try:
        clf = xgb.XGBClassifier(**{k: v for k, v in model_params.items() if k != "use_label_encoder"})
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_val)
        y_prob = clf.predict_proba(X_val)

        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
        if n_classes > 2:
            auc = roc_auc_score(y_val, y_prob, multi_class="ovr", average="macro")
        else:
            auc = roc_auc_score(y_val, y_prob[:, 1])

        D = X_train.shape[1]
        N = len(X_train)
        fitness = 0.6 * f1 + 0.4 * auc - 0.3 * (D * N / 1000)
    except Exception as exc:
        logger.debug("AFSO fitness eval failed: %s", exc)
        fitness = -1e9

    return float(fitness)


class SmartAFSO:
    """Artificial Fish Swarm Optimizer for XGBoost hyperparameter tuning.

    Fitness: F_Smart(θ) = 0.6*F1_macro + 0.4*AUC - 0.3*(D*N/1000)
    """

    def __init__(
        self,
        population: int,
        iterations: int,
        lr_range: tuple,
        depth_range: tuple,
        n_est_range: tuple,
        seed: int,
    ) -> None:
        """Initialise AFSO with search ranges and RNG seed."""
        self._pop = population
        self._iters = iterations
        self._lr_range = lr_range
        self._depth_range = depth_range
        self._n_est_range = n_est_range
        self._seed = seed

    def _init_population(self, rng: np.random.Generator) -> np.ndarray:
        """Randomly initialise fish positions in hyperparameter space."""
        pop = np.zeros((self._pop, 6), dtype=np.float64)
        pop[:, 0] = rng.uniform(self._lr_range[0], self._lr_range[1], self._pop)
        pop[:, 1] = rng.uniform(self._depth_range[0], self._depth_range[1], self._pop)
        pop[:, 2] = rng.uniform(self._n_est_range[0], self._n_est_range[1], self._pop)
        pop[:, 3] = rng.uniform(0.5, 1.0, self._pop)      # subsample
        pop[:, 4] = rng.uniform(0.0, 2.0, self._pop)      # reg_alpha
        pop[:, 5] = rng.uniform(0.5, 3.0, self._pop)      # reg_lambda
        return pop

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict:
        """Run AFSO and return the best hyperparameter dict found."""
        rng = np.random.default_rng(self._seed)
        n_classes = len(np.unique(y_train))

        pop = self._init_population(rng)
        fitness = np.array([
            _eval_fitness(pop[i], X_train, y_train, X_val, y_val, n_classes)
            for i in range(self._pop)
        ])

        best_idx = int(np.argmax(fitness))
        best_params = pop[best_idx].copy()
        best_fit = fitness[best_idx]

        visual = 0.3  # visual range fraction of param space
        step = 0.1    # step size fraction

        for _ in range(self._iters):
            for i in range(self._pop):
                # Visual step: move toward a better neighbour
                distances = np.linalg.norm(pop - pop[i], axis=1)
                neighbours = np.where((distances < visual) & (distances > 0))[0]

                moved = False
                if len(neighbours) > 0:
                    nb_fit = fitness[neighbours]
                    best_nb = neighbours[int(np.argmax(nb_fit))]
                    if fitness[best_nb] > fitness[i]:
                        direction = pop[best_nb] - pop[i]
                        pop[i] += step * direction + rng.normal(0, 0.01, 6)
                        moved = True

                # Leap step: random leap if best in neighbourhood
                if not moved:
                    if len(neighbours) == 0 or fitness[i] >= np.max(fitness[neighbours]):
                        pop[i] += rng.uniform(-0.2, 0.2, 6)

                # Swarm step: move toward global best
                if rng.random() < 0.3:
                    pop[i] += step * (best_params - pop[i]) + rng.normal(0, 0.005, 6)

                # Clip to valid ranges
                pop[i, 0] = np.clip(pop[i, 0], self._lr_range[0], self._lr_range[1])
                pop[i, 1] = np.clip(pop[i, 1], self._depth_range[0], self._depth_range[1])
                pop[i, 2] = np.clip(pop[i, 2], self._n_est_range[0], self._n_est_range[1])
                pop[i, 3] = np.clip(pop[i, 3], 0.3, 1.0)
                pop[i, 4] = np.clip(pop[i, 4], 0.0, 10.0)
                pop[i, 5] = np.clip(pop[i, 5], 0.0, 10.0)

                fitness[i] = _eval_fitness(pop[i], X_train, y_train, X_val, y_val, n_classes)

            new_best_idx = int(np.argmax(fitness))
            if fitness[new_best_idx] > best_fit:
                best_fit = fitness[new_best_idx]
                best_params = pop[new_best_idx].copy()

        result = {
            "learning_rate": float(np.clip(best_params[0], self._lr_range[0], self._lr_range[1])),
            "max_depth": int(np.clip(round(best_params[1]), self._depth_range[0], self._depth_range[1])),
            "n_estimators": int(np.clip(round(best_params[2]), self._n_est_range[0], self._n_est_range[1])),
            "subsample": float(np.clip(best_params[3], 0.3, 1.0)),
            "reg_alpha": float(np.clip(best_params[4], 0.0, 10.0)),
            "reg_lambda": float(np.clip(best_params[5], 0.0, 10.0)),
        }
        logger.info("AFSO best params: %s (fitness=%.4f)", result, best_fit)
        return result
