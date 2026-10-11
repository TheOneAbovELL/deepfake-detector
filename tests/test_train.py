"""
End-to-end training on a tiny synthetic dataset. Uses random-initialised
weights (no download), so it checks plumbing, not accuracy.
"""

import json

import torch
from torch.utils.data import DataLoader, TensorDataset

from src import train as train_mod
from src.dataset import generate_demo_dataset
from src.model import DeepfakeDetector, load_checkpoint
from src.train import TrainConfig, check_free_disk, estimate_cache_mb, run_training, train_model


def test_train_model_learns_separable_features():
    torch.manual_seed(0)
    model = DeepfakeDetector(freeze_backbone=True, pretrained=False)
    stem, _ = model.split(2)
    # Feature maps where the class is encoded in the sign of the input.
    x = torch.cat([torch.randn(64, 3, 64, 64) + 2, torch.randn(64, 3, 64, 64) - 2])
    y = torch.cat([torch.zeros(64, dtype=torch.long), torch.ones(64, dtype=torch.long)])
    with torch.no_grad():
        feats = stem.eval()(x)
    loader = DataLoader(TensorDataset(feats, y), batch_size=32, shuffle=True)
    config = TrainConfig(warmup_epochs=2, finetune_epochs=3, patience=5, warmup_lr=1e-2, finetune_lr=1e-3)
    history = train_model(model, loader, loader, torch.device("cpu"), config)

    assert history["phase"][:2] == ["warmup", "warmup"] and history["phase"][2:] == ["finetune"] * 3
    assert 1 <= history["best_epoch"] <= 5
    assert min(history["val_loss"]) < history["val_loss"][0] or history["val_acc"][0] == 1.0
    assert not model.training


def test_early_stopping_stops_on_plateau():
    model = DeepfakeDetector(freeze_backbone=True, pretrained=False)
    stem, _ = model.split(2)
    with torch.no_grad():
        feats = stem.eval()(torch.randn(16, 3, 64, 64))
    labels = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(feats, labels), batch_size=16)
    config = TrainConfig(warmup_epochs=0, finetune_epochs=50, patience=2, finetune_lr=0.0)
    history = train_model(model, loader, loader, torch.device("cpu"), config)
    assert len(history["val_loss"]) < 50                       # lr=0 → no improvement → stops early


def test_run_training_end_to_end(tmp_path):
    generate_demo_dataset(tmp_path / "real", tmp_path / "fake", n_per_class=20)
    config = TrainConfig(input_size=64, warmup_epochs=1, finetune_epochs=1, batch_size=16,
                         extract_batch_size=16, val_frac=0.2, test_frac=0.2)
    model_path = tmp_path / "models" / "m.pth"
    metrics, meta = run_training(config, tmp_path / "real", tmp_path / "fake", model_path, "synthetic-demo",
                                 make_plots=False, reports_dir=tmp_path / "reports", pretrained=False)

    assert metrics["n"] == 8 and 0 <= metrics["accuracy"] <= 1
    assert meta["dataset"]["split"]["test"] == {"real": 4, "fake": 4}
    _, loaded_meta = load_checkpoint(model_path, torch.device("cpu"))
    assert loaded_meta["input_size"] == 64 and loaded_meta["dataset"]["name"] == "synthetic-demo"
    assert loaded_meta["metrics"]["n"] == 8
    report = json.loads((tmp_path / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert len(report["history"]["val_loss"]) == 2


def test_check_free_disk_fails_early(tmp_path, monkeypatch):
    monkeypatch.setattr(train_mod, "MIN_FREE_DISK_MB", 10**12)
    try:
        check_free_disk(tmp_path)
    except OSError as exc:
        assert "MB free" in str(exc)
    else:
        raise AssertionError("expected OSError")


def test_estimate_cache_mb():
    # 128px → 4x4 spatial, 192 channels, float16 → 6 KB per image
    assert estimate_cache_mb(1024, 128) == 1024 * 192 * 16 * 2 / 2**20
