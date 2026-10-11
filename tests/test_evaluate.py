import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import calibration_error, compute_metrics, evaluate_model, format_report, public_metrics


def test_compute_metrics_known_values():
    labels = np.array([0, 0, 0, 1, 1, 1])
    probs  = np.array([0.1, 0.6, 0.2, 0.9, 0.4, 0.8])   # one FP (0.6), one FN (0.4)
    m = compute_metrics(labels, probs)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["misinformation_risk"] == pytest.approx(1 / 3)
    assert m["overcorrection_risk"] == pytest.approx(1 / 3)
    assert m["roc_auc"] == pytest.approx(8 / 9)
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]


def test_threshold_changes_decisions():
    labels = np.array([0, 1])
    probs = np.array([0.55, 0.7])
    assert compute_metrics(labels, probs, 0.5)["fp"] == 1
    assert compute_metrics(labels, probs, 0.6)["fp"] == 0


def test_single_class_metrics_are_defined():
    m = compute_metrics(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.3]))
    assert m["roc_auc"] is None and m["balanced_accuracy"] is None
    assert m["recall"] == pytest.approx(2 / 3)
    assert "n/a" in format_report(m)


def test_compute_metrics_rejects_bad_input():
    with pytest.raises(ValueError):
        compute_metrics(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.array([0.5]))


def test_calibration_error():
    labels = np.array([0, 0, 1, 1])
    assert calibration_error(labels, np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert calibration_error(labels, np.array([1.0, 1.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_public_metrics_is_json_serialisable():
    m = compute_metrics(np.array([0, 1, 0, 1]), np.array([0.2, 0.7, 0.4, 0.9]))
    public = public_metrics(m)
    assert "_probs" not in public
    json.dumps(public)


def test_evaluate_model_runs_model_over_loader():
    class Constant(torch.nn.Module):
        def forward(self, x):                       # logit = first feature
            return x[:, :1]

    x = torch.tensor([[-3.0], [-2.0], [2.0], [3.0]])
    y = torch.tensor([0, 0, 1, 1])
    m = evaluate_model(Constant(), DataLoader(TensorDataset(x, y), batch_size=3), torch.device("cpu"))
    assert m["accuracy"] == 1.0 and m["n"] == 4
