"""
visualize.py
------------
Generates all training and evaluation plots.
Uses non-interactive Agg backend — safe for headless/server environments.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import roc_curve

sns.set_theme(style="whitegrid")
FIGURES_DIR = os.path.join("reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def _save(name):
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_training_history(history):
    """Loss and accuracy curves across both training phases."""
    epochs = range(1, len(history["train_loss"]) + 1)
    warmup_end = history["phase"].count("warmup")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — DeepfakeDetector", fontsize=14, fontweight="bold")

    # Loss
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train Loss")
    ax.plot(epochs, history["val_loss"],   "r-o", markersize=4, label="Val Loss")
    ax.axvline(x=warmup_end + 0.5, color="gray", linestyle="--", alpha=0.6, label="Phase boundary")
    ax.set_title("Loss"); ax.set_xlabel("Epoch"); ax.set_ylabel("BCEWithLogits Loss")
    ax.legend()

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], "b-o", markersize=4, label="Train Acc")
    ax.plot(epochs, history["val_acc"],   "r-o", markersize=4, label="Val Acc")
    ax.axvline(x=warmup_end + 0.5, color="gray", linestyle="--", alpha=0.6, label="Phase boundary")
    ax.set_title("Accuracy"); ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05); ax.legend()

    _save("training_history.png")


def plot_confusion_matrix(metrics):
    """Annotated confusion matrix with risk labels."""
    cm = metrics["confusion_matrix"]
    total = cm.sum()
    labels = np.array([[f"{v}\n({v/total:.1%})" for v in row] for row in cm])

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues",
                xticklabels=["Predicted REAL", "Predicted FAKE"],
                yticklabels=["Actual REAL", "Actual FAKE"],
                linewidths=0.5, ax=ax, cbar=False,
                annot_kws={"size": 13})

    ax.set_title("Confusion Matrix — DeepfakeDetector", fontsize=14, fontweight="bold", pad=15)

    # Risk annotations
    ax.text(1.85, 0.5, "← Overcorrection\nRisk (FP)", fontsize=9,
            color="darkorange", ha="center", va="center", transform=ax.transData)
    ax.text(0.15, 1.5, "← Misinformation\nRisk (FN)", fontsize=9,
            color="crimson", ha="center", va="center", transform=ax.transData)

    _save("confusion_matrix.png")


def plot_roc_curve(metrics):
    """ROC curve with AUC annotation."""
    fpr, tpr, _ = roc_curve(metrics["_labels"], metrics["_probs"])
    auc = metrics["roc_auc"]

    fig, ax = plt.subplots(figsize=(7, 6))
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
    _save("roc_curve.png")


def plot_probability_distribution(metrics):
    """Distribution of fake probability scores by true class."""
    probs  = metrics["_probs"]
    labels = metrics["_labels"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(probs[labels == 0], bins=30, alpha=0.6, color="steelblue",
            label="Real Images", density=True)
    ax.hist(probs[labels == 1], bins=30, alpha=0.6, color="tomato",
            label="Fake Images", density=True)
    ax.axvline(x=0.5, color="black", linestyle="--", linewidth=1.5, label="Decision threshold (0.5)")
    ax.set_xlabel("P(Fake) — Model confidence score")
    ax.set_ylabel("Density")
    ax.set_title("Confidence Score Distribution by True Class", fontsize=14, fontweight="bold")
    ax.legend()
    _save("score_distribution.png")


def plot_all(history, metrics):
    print("\nGenerating visualisations...")
    plot_training_history(history)
    plot_confusion_matrix(metrics)
    plot_roc_curve(metrics)
    plot_probability_distribution(metrics)
    print("  All plots saved to reports/figures/")
