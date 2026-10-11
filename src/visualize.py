"""
visualize.py
------------
Generates all training and evaluation plots.
Uses non-interactive Agg backend — safe for headless/server environments.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from src.config import FIGURES_DIR  # noqa: E402

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


def _save(figures_dir, name):
    path = Path(figures_dir) / name
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", path)


def plot_training_history(history, figures_dir=FIGURES_DIR):
    """Loss and accuracy curves across both training phases."""
    epochs = range(1, len(history["train_loss"]) + 1)
    warmup_end = history["phase"].count("warmup")

    _, axes = plt.subplots(1, 2, figsize=(14, 5))
    plt.suptitle("Training History — DeepfakeDetector", fontsize=14, fontweight="bold")

    # Loss
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train Loss")
    ax.plot(epochs, history["val_loss"],   "r-o", markersize=4, label="Val Loss")
    ax.axvline(x=warmup_end + 0.5, color="gray", linestyle="--", alpha=0.6, label="Phase boundary")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCEWithLogits Loss")
    ax.legend()

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], "b-o", markersize=4, label="Train Acc")
    ax.plot(epochs, history["val_acc"],   "r-o", markersize=4, label="Val Acc")
    ax.axvline(x=warmup_end + 0.5, color="gray", linestyle="--", alpha=0.6, label="Phase boundary")
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(min(0.5, min(history["val_acc"] + history["train_acc"]) - 0.02), 1.0)
    ax.legend()

    _save(figures_dir, "training_history.png")


def plot_confusion_matrix(metrics, figures_dir=FIGURES_DIR):
    """Annotated confusion matrix with risk labels."""
    cm = np.asarray(metrics["confusion_matrix"])
    total = cm.sum()
    labels = np.array([[f"{v}\n({v/total:.1%})" for v in row] for row in cm])

    _, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues",
                xticklabels=["Predicted REAL", "Predicted AI"],
                yticklabels=["Actual REAL", "Actual AI"],
                linewidths=0.5, ax=ax, cbar=False,
                annot_kws={"size": 13})

    ax.set_title("Confusion Matrix — DeepfakeDetector", fontsize=14, fontweight="bold", pad=15)

    # Risk annotations
    ax.text(1.85, 0.5, "← Overcorrection\nRisk (FP)", fontsize=9,
            color="darkorange", ha="center", va="center", transform=ax.transData)
    ax.text(0.15, 1.5, "← Misinformation\nRisk (FN)", fontsize=9,
            color="crimson", ha="center", va="center", transform=ax.transData)

    _save(figures_dir, "confusion_matrix.png")


def plot_roc_curve(metrics, figures_dir=FIGURES_DIR):
    """ROC curve with AUC annotation."""
    if metrics["roc_auc"] is None:
        logger.info("  Skipping ROC curve: test set has a single class.")
        return
    fpr, tpr, _ = roc_curve(metrics["_labels"], metrics["_probs"])
    auc = metrics["roc_auc"]

    _, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, "b-", linewidth=2, label=f"EfficientNet-B0  (AUC = {auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color="blue")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier (AUC = 0.5)")
    ax.annotate("Optimal\nRegion", xy=(0.05, 0.92), fontsize=9,
                color="green", fontstyle="italic",
                arrowprops=dict(arrowstyle="->", color="green"),
                xytext=(0.2, 0.78))
    ax.set_xlabel("False Positive Rate (Overcorrection Risk)")
    ax.set_ylabel("True Positive Rate (Detection Rate)")
    ax.set_title("ROC Curve — DeepfakeDetector", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    _save(figures_dir, "roc_curve.png")


def plot_probability_distribution(metrics, figures_dir=FIGURES_DIR):
    """Distribution of fake probability scores by true class."""
    probs  = metrics["_probs"]
    labels = metrics["_labels"]

    _, ax = plt.subplots(figsize=(9, 5))
    ax.hist(probs[labels == 0], bins=30, alpha=0.6, color="steelblue",
            label="Real images", density=True)
    ax.hist(probs[labels == 1], bins=30, alpha=0.6, color="tomato",
            label="AI-generated images", density=True)
    ax.axvline(x=0.5, color="black", linestyle="--", linewidth=1.5, label="Decision threshold (0.5)")
    ax.set_xlabel("P(AI-generated) — model score")
    ax.set_ylabel("Density")
    ax.set_title("Model Score Distribution by True Class", fontsize=14, fontweight="bold")
    ax.legend()
    _save(figures_dir, "score_distribution.png")


def plot_all(history, metrics, figures_dir=FIGURES_DIR):
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    plot_training_history(history, figures_dir)
    plot_confusion_matrix(metrics, figures_dir)
    plot_roc_curve(metrics, figures_dir)
    plot_probability_distribution(metrics, figures_dir)
    logger.info("  All plots saved to %s", figures_dir)
