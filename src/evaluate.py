"""
evaluate.py
-----------
Held-out evaluation.

Risk framing used throughout the project:
    False Negative = AI-generated image passed as real  → Misinformation Risk
    False Positive = real image wrongly flagged as AI   → Overcorrection Risk
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@torch.inference_mode()
def predict_probs(model, loader, device):
    """Runs a model over a loader of (inputs, labels). Returns (labels, probs) arrays."""
    model.eval()
    all_labels, all_probs = [], []
    for inputs, labels in loader:
        logits = model(inputs.to(device).float())
        all_probs.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
        all_labels.append(np.asarray(labels))
    return np.concatenate(all_labels).astype(int), np.concatenate(all_probs).astype(float)


def calibration_error(labels, probs, n_bins=10):
    """Expected calibration error of P(AI): weighted |mean score − observed AI rate| over score bins."""
    bins = np.clip((probs * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return float(ece)


def compute_metrics(labels, probs, threshold=0.5):
    """
    Metrics for binary labels (1 = AI-generated) and scores P(AI).
    Returns a dict of plain Python values (JSON-serialisable) plus the raw
    arrays under "_labels" / "_probs" for plotting.
    """
    labels = np.asarray(labels).astype(int)
    probs  = np.asarray(probs).astype(float)
    if labels.shape != probs.shape or labels.size == 0:
        raise ValueError("labels and probs must be non-empty arrays of equal shape")

    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    both_classes = len(np.unique(labels)) == 2

    return {
        "n": int(labels.size),
        "threshold": float(threshold),
        "accuracy":  float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)) if both_classes else None,
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall":    float(recall_score(labels, preds, zero_division=0)),
        "f1":        float(f1_score(labels, preds, zero_division=0)),
        "roc_auc":   float(roc_auc_score(labels, probs)) if both_classes else None,
        "brier":     float(brier_score_loss(labels, probs, pos_label=1)),
        "calibration_error": calibration_error(labels, probs),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "misinformation_risk": float(fn / (fn + tp)) if (fn + tp) else 0.0,   # miss rate
        "overcorrection_risk": float(fp / (fp + tn)) if (fp + tn) else 0.0,   # false-alarm rate
        "_labels": labels,
        "_probs":  probs,
    }


def public_metrics(metrics):
    """Metrics without the raw arrays — safe to store in a checkpoint or JSON."""
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def evaluate_model(model, loader, device, threshold=0.5):
    labels, probs = predict_probs(model, loader, device)
    return compute_metrics(labels, probs, threshold)


def _fmt(value, spec):
    return "n/a" if value is None else format(value, spec)


def format_report(metrics):
    lines = [
        "═" * 60,
        "  EVALUATION REPORT",
        "═" * 60,
        f"  Images            : {metrics['n']}",
        f"  Accuracy          : {_fmt(metrics['accuracy'], '.4f')}",
        f"  Balanced accuracy : {_fmt(metrics['balanced_accuracy'], '.4f')}",
        f"  Precision         : {_fmt(metrics['precision'], '.4f')}",
        f"  Recall            : {_fmt(metrics['recall'], '.4f')}",
        f"  F1-Score          : {_fmt(metrics['f1'], '.4f')}",
        f"  ROC-AUC           : {_fmt(metrics['roc_auc'], '.4f')}",
        f"  Brier score       : {_fmt(metrics['brier'], '.4f')}",
        f"  Calibration error : {_fmt(metrics['calibration_error'], '.4f')}",
        "─" * 60,
        f"  True  Positives   : {metrics['tp']}   (AI images correctly flagged)",
        f"  True  Negatives   : {metrics['tn']}   (real images correctly passed)",
        f"  False Positives   : {metrics['fp']}   (real images wrongly flagged)",
        f"  False Negatives   : {metrics['fn']}   (AI images missed)",
        "─" * 60,
        f"  Misinformation Risk : {metrics['misinformation_risk']:.2%}  (AI images that slipped through)",
        f"  Overcorrection Risk : {metrics['overcorrection_risk']:.2%}  (real images wrongly flagged)",
        "═" * 60,
    ]
    return "\n".join(lines)
