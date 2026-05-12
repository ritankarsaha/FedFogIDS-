"""Tests for FogNode local training behaviour."""

import numpy as np
import pytest

from fedfogids.fog.fog_node import FogNode
from fedfogids.privacy.dp_mechanism import DPMechanism


def _make_node(seed: int = 0) -> FogNode:
    """Create a minimal FogNode with synthetic data."""
    rng = np.random.default_rng(seed)
    X_tr = rng.standard_normal((60, 8)).astype(np.float32)
    y_tr = rng.integers(0, 3, 60).astype(np.int32)
    X_val = rng.standard_normal((20, 8)).astype(np.float32)
    y_val = rng.integers(0, 3, 20).astype(np.int32)

    dp = DPMechanism(clip_c=1.0, sigma=0.1)
    afso_params = {
        "afso_population": 3,
        "afso_iterations": 2,
        "xgb_lr_range": [0.05, 0.2],
        "xgb_depth_range": [3, 5],
        "xgb_n_estimators_range": [20, 50],
    }
    return FogNode(
        node_id=0,
        local_data={"X_train": X_tr, "y_train": y_tr, "X_val": X_val, "y_val": y_val},
        dp_mechanism=dp,
        afso_params=afso_params,
        seed=seed,
    )


def test_local_train_returns_correct_keys() -> None:
    """local_train() result contains all required keys."""
    node = _make_node()
    node.best_params = {
        "learning_rate": 0.1, "max_depth": 3, "n_estimators": 30,
        "subsample": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0,
    }
    global_vec = np.zeros(50, dtype=np.float32)
    result = node.local_train(node.best_params, global_vec)

    required = {"node_id", "noised_update", "pre_clip_norm", "n_samples", "local_metrics", "latency_ms"}
    assert required.issubset(set(result.keys())), f"Missing keys: {required - set(result.keys())}"


def test_update_shape_matches() -> None:
    """noised_update shape matches the global_weight_vector length."""
    node = _make_node(1)
    node.best_params = {
        "learning_rate": 0.1, "max_depth": 3, "n_estimators": 20,
        "subsample": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0,
    }
    global_vec = np.zeros(100, dtype=np.float32)
    result = node.local_train(node.best_params, global_vec)
    assert result["noised_update"].shape == global_vec.shape, (
        f"Shape mismatch: {result['noised_update'].shape} vs {global_vec.shape}"
    )


def test_local_metrics_populated() -> None:
    """local_metrics dict has f1_macro key with value in [0, 1]."""
    node = _make_node(2)
    node.best_params = {
        "learning_rate": 0.1, "max_depth": 3, "n_estimators": 20,
        "subsample": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0,
    }
    global_vec = np.zeros(50, dtype=np.float32)
    result = node.local_train(node.best_params, global_vec)
    metrics = result["local_metrics"]
    assert "f1_macro" in metrics, "f1_macro missing from local_metrics"
    assert 0.0 <= metrics["f1_macro"] <= 1.0, f"f1_macro out of range: {metrics['f1_macro']}"
