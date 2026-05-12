"""Visualisation utilities for FedFogIDS results."""

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"


class Plotter:
    """Saves all plots to output_dir/plots/."""

    def __init__(self, output_dir: str) -> None:
        """Initialise plotter with output directory."""
        self._plot_dir = os.path.join(output_dir, "plots")
        os.makedirs(self._plot_dir, exist_ok=True)

    def _save(self, fig: plt.Figure, name: str) -> str:
        """Save figure and return path."""
        path = os.path.join(self._plot_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved plot: %s", path)
        return path

    def plot_convergence(self, round_history: list[dict]) -> str:
        """Line plot of global F1-macro over rounds."""
        fig, ax = plt.subplots(figsize=(8, 5))
        rounds = [r["round"] for r in round_history]
        f1s = [r["global_metrics"].get("f1_macro", 0) for r in round_history]
        ax.plot(rounds, f1s, marker="o", linewidth=2, label="F1-macro")
        ax.set_xlabel("Round")
        ax.set_ylabel("Global F1-macro")
        ax.set_title("Federated Training Convergence")
        ax.legend()
        ax.set_ylim(0, 1.05)
        return self._save(fig, "convergence_curve.png")

    def plot_privacy_utility(self, sweep_results: list[dict]) -> str:
        """Privacy-utility tradeoff: x=epsilon (log scale), y=F1-macro."""
        fig, ax = plt.subplots(figsize=(8, 5))
        epsilons = [r["epsilon"] for r in sweep_results]
        f1s = [r.get("f1_macro", 0) for r in sweep_results]

        finite_eps = [e for e in epsilons if e != float("inf")]
        finite_f1s = [f for e, f in zip(epsilons, f1s) if e != float("inf")]
        inf_f1 = next((f for e, f in zip(epsilons, f1s) if e == float("inf")), None)

        ax.plot(finite_eps, finite_f1s, marker="s", linewidth=2, color="steelblue", label="DP-FL")
        ax.set_xscale("log")
        if inf_f1 is not None:
            ax.axhline(inf_f1, linestyle="--", color="orange", label="No DP (ε=∞)")

        # Annotate ε=1.0
        try:
            idx = finite_eps.index(1.0)
            ax.annotate(f"ε=1.0\n({finite_f1s[idx]:.3f})",
                        xy=(1.0, finite_f1s[idx]),
                        xytext=(2.0, finite_f1s[idx] - 0.02),
                        arrowprops=dict(arrowstyle="->"))
        except (ValueError, IndexError):
            pass

        ax.set_xlabel("Privacy Budget ε (log scale)")
        ax.set_ylabel("Global F1-macro")
        ax.set_title("Privacy–Utility Tradeoff")
        ax.legend()
        return self._save(fig, "privacy_utility_tradeoff.png")

    def plot_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray, title: str
    ) -> str:
        """Seaborn heatmap of row-normalised confusion matrix."""
        from sklearn.metrics import confusion_matrix
        classes = np.unique(np.concatenate([y_true, y_pred]))
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                    xticklabels=classes, yticklabels=classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — {title}")
        safe_title = title.replace(" ", "_").replace("/", "_")
        return self._save(fig, f"confusion_matrix_{safe_title}.png")

    def plot_roc_curves(
        self, y_true: np.ndarray, y_prob: np.ndarray, title: str
    ) -> str:
        """Per-class ROC curves plus macro-average."""
        classes = np.unique(y_true)
        n_classes = len(classes)
        fig, ax = plt.subplots(figsize=(8, 5))

        y_bin = label_binarize(y_true, classes=classes)
        if n_classes == 2:
            y_bin = np.hstack([1 - y_bin, y_bin])

        mean_tpr = np.zeros(100)
        mean_fpr = np.linspace(0, 1, 100)

        for i, cls in enumerate(classes):
            prob_col = y_prob[:, i] if y_prob.shape[1] > i else y_prob[:, -1]
            fpr, tpr, _ = roc_curve(y_bin[:, i], prob_col)
            from sklearn.metrics import auc as sk_auc
            roc_auc = sk_auc(fpr, tpr)
            ax.plot(fpr, tpr, alpha=0.4, label=f"Class {cls} (AUC={roc_auc:.3f})")
            mean_tpr += np.interp(mean_fpr, fpr, tpr)

        mean_tpr /= n_classes
        from sklearn.metrics import auc as sk_auc
        macro_auc = sk_auc(mean_fpr, mean_tpr)
        ax.plot(mean_fpr, mean_tpr, "k--", linewidth=2, label=f"Macro avg (AUC={macro_auc:.3f})")
        ax.plot([0, 1], [0, 1], "gray", linestyle=":")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves — {title}")
        ax.legend(loc="lower right", fontsize=7)
        safe_title = title.replace(" ", "_").replace("/", "_")
        return self._save(fig, f"roc_curves_{safe_title}.png")

    def plot_blockchain_latency(self, round_history: list[dict]) -> str:
        """Scatter of block commit latency per round."""
        fig, ax = plt.subplots(figsize=(8, 5))
        rounds = [r["round"] for r in round_history]
        latencies = [r.get("block_latency_ms", 0) for r in round_history]
        ax.scatter(rounds, latencies, color="steelblue", s=40, zorder=3)
        ax.axhline(22, color="red", linestyle="--", label="22 ms target")
        ax.set_xlabel("Round")
        ax.set_ylabel("Block Latency (ms)")
        ax.set_title("Blockchain Block Commit Latency")
        ax.legend()
        return self._save(fig, "blockchain_latency.png")

    def plot_resource_usage(self, round_history: list[dict]) -> str:
        """Simulated per-round resource usage (CPU% and memory MB)."""
        rng = np.random.default_rng(0)
        rounds = [r["round"] for r in round_history]
        cpu = 30 + 15 * rng.random(len(rounds))
        mem = 200 + 50 * rng.random(len(rounds))

        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax2 = ax1.twinx()
        ax1.plot(rounds, cpu, "b-o", label="CPU %", markersize=4)
        ax2.plot(rounds, mem, "r-s", label="Memory MB", markersize=4)
        ax1.set_xlabel("Round")
        ax1.set_ylabel("CPU (%)", color="b")
        ax2.set_ylabel("Memory (MB)", color="r")
        ax1.set_title("Simulated Resource Usage per Round")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
        return self._save(fig, "resource_usage.png")

    def plot_ablation(self, ablation_results: dict) -> str:
        """Grouped bar chart of F1-macro across ablation configurations."""
        configs = list(ablation_results.keys())
        f1s = [ablation_results[c].get("f1_macro", 0) for c in configs]

        fig, ax = plt.subplots(figsize=(6, 5))
        bars = ax.bar(configs, f1s, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
        ax.set_ylabel("F1-macro")
        ax.set_title("Ablation Study: Configuration Comparison")
        ax.set_ylim(0, 1.1)
        for bar, val in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", fontsize=9)
        plt.xticks(rotation=15, ha="right")
        return self._save(fig, "ablation_comparison.png")
