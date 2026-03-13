"""
evaluate.py
-----------
Full evaluation on the held-out test set.

Returns accuracy, precision, recall, F1, ROC-AUC, and confusion matrix.
Same risk-modelling framing as TruthLens:
    False Negative = real deepfake missed   → Misinformation Risk
    False Positive = real image wrongly flagged → Overcorrection Risk
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)


def evaluate_model(model, test_loader, device):
    """
    Runs inference on the test set.
    Returns dict of metrics + raw arrays for plotting.
    """
    model.eval()
    all_labels = []
    all_probs  = []
    all_preds  = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs   = torch.sigmoid(outputs).squeeze(1).cpu().numpy()
            preds   = (probs >= 0.5).astype(int)

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    all_preds  = np.array(all_preds)

    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy":  accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall":    recall_score(all_labels, all_preds, zero_division=0),
        "f1":        f1_score(all_labels, all_preds, zero_division=0),
        "roc_auc":   roc_auc_score(all_labels, all_probs),
        "confusion_matrix": cm,
        "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp),
        # Risk framing
        "misinformation_risk": fn / (fn + tp) if (fn + tp) > 0 else 0,  # miss rate
        "overcorrection_risk": fp / (fp + tn) if (fp + tn) > 0 else 0,  # false alarm rate
    }

    # Raw arrays for ROC curve plotting
    metrics["_probs"]  = all_probs
    metrics["_labels"] = all_labels

    return metrics


def print_report(metrics):
    """Pretty-prints the evaluation report."""
    print("\n" + "═" * 56)
    print("  EVALUATION REPORT")
    print("═" * 56)
    print(f"  Accuracy          : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.1f}%)")
    print(f"  Precision         : {metrics['precision']:.4f}")
    print(f"  Recall            : {metrics['recall']:.4f}")
    print(f"  F1-Score          : {metrics['f1']:.4f}")
    print(f"  ROC-AUC           : {metrics['roc_auc']:.4f}")
    print("─" * 56)
    print(f"  True  Positives   : {metrics['tp']}   (deepfakes correctly caught)")
    print(f"  True  Negatives   : {metrics['tn']}   (real images correctly passed)")
    print(f"  False Positives   : {metrics['fp']}   (real images wrongly flagged)")
    print(f"  False Negatives   : {metrics['fn']}   (deepfakes missed ⚠️)")
    print("─" * 56)
    print(f"  Misinformation Risk : {metrics['misinformation_risk']:.2%}  (deepfakes that slipped through)")
    print(f"  Overcorrection Risk : {metrics['overcorrection_risk']:.2%}  (real images wrongly blocked)")
    print("═" * 56)
