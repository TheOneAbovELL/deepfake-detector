"""
train.py
--------
Two-phase fine-tuning on cached stem features, with early stopping.

Why cache features?
    Everything before the last `trainable_blocks` EfficientNet blocks is
    frozen, so its output for a given image never changes. Running it once
    per image and caching the result (float16, in RAM) makes every training
    epoch ~20x cheaper on CPU than recomputing the full network. At 128px the
    cache costs ~6 KB per image (~0.7 GB for all 110k CIFAKE images); use
    --max-per-class on machines with less free memory. The trade-off is that
    images are not randomly augmented between epochs.

Phase 1 — Warm-up: only the classifier head trains (higher LR).
Phase 2 — Fine-tuning: the last `trainable_blocks` blocks + head train at a
    low LR. ReduceLROnPlateau halves the LR when val loss plateaus; early
    stopping ends training when it stops improving. The best weights seen in
    either phase are restored at the end.

Loss: BCEWithLogitsLoss with pos_weight = n_real / n_fake, so the class
    imbalance (CIFAKE as shipped here: 50k real vs 60k fake) does not bias
    the decision threshold.
"""

import copy
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import FIGURES_DIR, IMAGENET_MEAN, IMAGENET_STD, REPORTS_DIR
from src.dataset import ImageDataset, class_counts, scan_dataset, stratified_split
from src.evaluate import evaluate_model, format_report, public_metrics
from src.model import STEM_CHANNELS, get_model, save_checkpoint
from src.preprocessing import build_transform

logger = logging.getLogger(__name__)

MIN_FREE_DISK_MB = 40   # model file is ~16 MB; leave headroom for the atomic write + reports


@dataclass
class TrainConfig:
    input_size: int = 128           # network input resolution
    source_size: int = 32           # dataset native resolution (CIFAKE = 32)
    trainable_blocks: int = 2
    warmup_epochs: int = 2
    finetune_epochs: int = 15
    warmup_lr: float = 1e-3
    finetune_lr: float = 1e-4
    patience: int = 4               # early stopping (fine-tune phase)
    batch_size: int = 256           # on cached features
    extract_batch_size: int = 64    # stem forward passes over images
    val_frac: float = 0.1
    test_frac: float = 0.1
    max_per_class: int | None = None
    seed: int = 42
    num_workers: int = 0
    threads: int | None = None


# ── Feature caching ────────────────────────────────────────────────────────────

def extract_features(stem, samples, transform, device, batch_size=64, num_workers=0, desc="features"):
    """
    Runs the frozen stem over every sample once. Returns (features float16
    tensor [N, C, H, W], labels int64 tensor [N]).
    """
    from tqdm import tqdm

    loader = DataLoader(ImageDataset(samples, transform), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    stem.eval()
    use_channels_last = device.type == "cpu"
    if use_channels_last:
        stem.to(memory_format=torch.channels_last)

    features, labels, offset = None, torch.empty(len(samples), dtype=torch.long), 0
    # no_grad rather than inference_mode: the cached tensors are later used as
    # inputs to a training graph, which inference tensors do not allow.
    with torch.no_grad():
        for images, batch_labels in tqdm(loader, desc=f"  {desc}", unit="batch", leave=False):
            images = images.to(device)
            if use_channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            out = stem(images).to("cpu", torch.float16).contiguous()
            if features is None:
                features = torch.empty((len(samples), *out.shape[1:]), dtype=torch.float16)
                logger.info("  Feature cache %s: %.0f MB", desc,
                            features.numel() * features.element_size() / 2**20)
            features[offset:offset + len(out)] = out
            labels[offset:offset + len(out)] = batch_labels
            offset += len(out)

    if use_channels_last:
        stem.to(memory_format=torch.contiguous_format)
    return features, labels


def estimate_cache_mb(n_images, input_size):
    spatial = -(-input_size // 32)  # ceil(input_size / 32)
    return n_images * STEM_CHANNELS * spatial * spatial * 2 / 2**20


# ── Training loop ──────────────────────────────────────────────────────────────

def train_epoch(module, loader, criterion, optimiser, device):
    """Single training epoch. Returns average loss and accuracy."""
    module.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs = inputs.to(device).float()
        labels = labels.float().unsqueeze(1).to(device)

        optimiser.zero_grad()
        outputs = module(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimiser.step()

        running_loss += loss.item() * inputs.size(0)
        correct += ((outputs >= 0).float() == labels).sum().item()
        total   += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def eval_epoch(module, loader, criterion, device):
    """Single evaluation epoch. Returns average loss and accuracy."""
    module.eval()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs = inputs.to(device).float()
        labels = labels.float().unsqueeze(1).to(device)
        outputs = module(inputs)
        running_loss += criterion(outputs, labels).item() * inputs.size(0)
        correct += ((outputs >= 0).float() == labels).sum().item()
        total   += labels.size(0)
    return running_loss / total, correct / total


def train_model(model, train_loader, val_loader, device, config, pos_weight=1.0):
    """
    Two-phase training of the model's tail on cached stem features.
    Updates `model` in place with the best weights. Returns history dict:
        {'train_loss', 'val_loss', 'train_acc', 'val_acc', 'lr', 'phase'} lists.
    """
    _, tail = model.split(config.trainable_blocks)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": [], "phase": []}
    best = {"loss": float("inf"), "state": None, "epoch": 0}

    def run_epoch(phase, label, optimiser):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(tail, train_loader, criterion, optimiser, device)
        vl_loss, vl_acc = eval_epoch(tail, val_loader, criterion, device)
        lr = optimiser.param_groups[0]["lr"]
        for key, value in (("train_loss", tr_loss), ("val_loss", vl_loss), ("train_acc", tr_acc),
                           ("val_acc", vl_acc), ("lr", lr), ("phase", phase)):
            history[key].append(value)
        improved = vl_loss < best["loss"]
        if improved:
            best.update(loss=vl_loss, state=copy.deepcopy(model.state_dict()), epoch=len(history["val_loss"]))
        logger.info("  %s [%.1fs] | train loss %.4f acc %.4f | val loss %.4f acc %.4f | lr %.1e%s",
                    label, time.time() - t0, tr_loss, tr_acc, vl_loss, vl_acc, lr,
                    "  ✓ best" if improved else "")
        return vl_loss, improved

    # Phase 1: classifier head only
    logger.info("── Phase 1: warm-up (classifier head only) ──")
    model.freeze_backbone()
    optimiser = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config.warmup_lr)
    for epoch in range(1, config.warmup_epochs + 1):
        run_epoch("warmup", f"Epoch {epoch:02d}/{config.warmup_epochs}", optimiser)

    # Phase 2: last blocks + head
    logger.info("── Phase 2: fine-tuning (last %d blocks + head) ──", config.trainable_blocks)
    model.unfreeze_last_blocks(config.trainable_blocks)
    optimiser = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config.finetune_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="min", factor=0.5, patience=2)
    stale = 0
    for epoch in range(1, config.finetune_epochs + 1):
        vl_loss, improved = run_epoch("finetune", f"Epoch {epoch:02d}/{config.finetune_epochs}", optimiser)
        scheduler.step(vl_loss)
        stale = 0 if improved else stale + 1
        if stale >= config.patience:
            logger.info("  Early stopping after %d fine-tune epochs.", epoch)
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
        logger.info("  Restored best weights from epoch %d (val loss %.4f).", best["epoch"], best["loss"])
    history["best_epoch"] = best["epoch"]
    model.eval()
    return history


# ── Full pipeline ──────────────────────────────────────────────────────────────

def check_free_disk(path, min_mb=None):
    min_mb = MIN_FREE_DISK_MB if min_mb is None else min_mb
    path.mkdir(parents=True, exist_ok=True)
    free_mb = shutil.disk_usage(path).free / 2**20
    if free_mb < min_mb:
        raise OSError(f"Only {free_mb:.0f} MB free on the drive holding {path}; "
                      f"need at least {min_mb} MB to save the model and reports.")


def run_training(config, real_dir, fake_dir, model_path, dataset_name, make_plots=True,
                 reports_dir=REPORTS_DIR, pretrained=True):
    """
    Scan → split → cache stem features → two-phase training → end-to-end
    test evaluation → save checkpoint + reports. Returns (test_metrics, meta).
    """
    model_path, reports_dir = Path(model_path), Path(reports_dir)
    check_free_disk(model_path.parent)
    check_free_disk(reports_dir)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if config.threads:
        torch.set_num_threads(config.threads)

    samples = scan_dataset(real_dir, fake_dir)
    logger.info("Dataset: %s", class_counts(samples))
    train_s, val_s, test_s = stratified_split(samples, config.val_frac, config.test_frac,
                                              config.seed, config.max_per_class)
    counts = {"train": class_counts(train_s), "val": class_counts(val_s), "test": class_counts(test_s)}
    logger.info("Split: %s", counts)
    logger.info("Estimated feature cache: %.0f MB",
                estimate_cache_mb(len(train_s) + len(val_s), config.input_size))

    model, device = get_model(freeze_backbone=True, pretrained=pretrained)
    transform = build_transform(config.input_size, config.source_size)
    stem, _ = model.split(config.trainable_blocks)

    t0 = time.time()
    train_x, train_y = extract_features(stem, train_s, transform, device, config.extract_batch_size,
                                        config.num_workers, desc="train")
    val_x, val_y = extract_features(stem, val_s, transform, device, config.extract_batch_size,
                                    config.num_workers, desc="val")
    logger.info("Feature extraction took %.1f min.", (time.time() - t0) / 60)

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=config.batch_size,
                              shuffle=True, generator=generator)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=config.batch_size)

    pos_weight = counts["train"]["real"] / counts["train"]["fake"]
    history = train_model(model, train_loader, val_loader, device, config, pos_weight=pos_weight)
    del train_x, val_x, train_loader, val_loader

    # Honest test number: full model, raw image files, production preprocessing.
    logger.info("Evaluating on %d held-out test images (end-to-end)...", len(test_s))
    test_loader = DataLoader(ImageDataset(test_s, transform), batch_size=config.extract_batch_size,
                             num_workers=config.num_workers)
    metrics = evaluate_model(model, test_loader, device, threshold=0.5)
    print(format_report(metrics))

    meta = {
        "arch": "efficientnet_b0",
        "input_size": config.input_size,
        "source_size": config.source_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "threshold": 0.5,
        "uncertainty_margin": 0.15,
        "trainable_blocks": config.trainable_blocks,
        "dataset": {"name": dataset_name, "split": counts, "seed": config.seed},
        "metrics": public_metrics(metrics),
        "training": {"config": asdict(config), "best_epoch": history["best_epoch"],
                     "epochs_run": len(history["val_loss"])},
    }
    save_checkpoint(model, model_path, meta)
    logger.info("Model saved to %s (%.1f MB)", model_path, model_path.stat().st_size / 2**20)

    report = {"meta": meta, "history": history}
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Report saved to %s", reports_dir / "metrics.json")

    if make_plots:
        from src.visualize import plot_all
        plot_all(history, metrics, reports_dir / FIGURES_DIR.name)
    return metrics, meta
