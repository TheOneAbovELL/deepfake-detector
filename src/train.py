"""
train.py
--------
Two-phase fine-tuning training loop with early stopping.

Phase 1 — Warm-up (3 epochs):
    Only the classifier head is trainable. Higher learning rate (1e-3).
    Goal: initialise the new head without destabilising pretrained features.

Phase 2 — Fine-tuning (up to 20 epochs):
    Last 2 EfficientNet blocks + classifier are trainable. Low LR (1e-4).
    ReduceLROnPlateau scheduler halves LR if val loss plateaus for 3 epochs.
    Early stopping halts training if val loss doesn't improve for 5 epochs.

Loss function:
    BCEWithLogitsLoss — combines sigmoid + binary cross-entropy in one
    numerically stable operation. Better than applying sigmoid then BCE.

Optimiser:
    Adam — adaptive learning rates per parameter. Default betas (0.9, 0.999).
"""

import torch
import torch.nn as nn
import copy
import time


def train_epoch(model, loader, criterion, optimiser, device):
    """Single training epoch. Returns average loss and accuracy."""
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimiser.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimiser.step()

        running_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return running_loss / total, correct / total


def eval_epoch(model, loader, criterion, device):
    """Single evaluation epoch. Returns average loss and accuracy."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return running_loss / total, correct / total


def train_model(model, train_loader, val_loader, device,
                warmup_epochs=3, finetune_epochs=20,
                warmup_lr=1e-3, finetune_lr=1e-4,
                patience=5):
    """
    Full two-phase training. Returns trained model and history dict.

    history = {
        'train_loss': [...], 'val_loss': [...],
        'train_acc':  [...], 'val_acc':  [...],
        'phase': [...]        # 'warmup' or 'finetune' per epoch
    }
    """
    criterion = nn.BCEWithLogitsLoss()
    history   = {"train_loss": [], "val_loss": [],
                 "train_acc":  [], "val_acc":  [], "phase": []}

    best_val_loss  = float("inf")
    best_weights   = None
    patience_count = 0

    # ── Phase 1: Warm-up ──────────────────────────────────────────────────────
    print("\n── Phase 1: Warm-up (classifier head only) ──────────────────────")
    optimiser = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=warmup_lr
    )

    for epoch in range(1, warmup_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimiser, device)
        vl_loss, vl_acc = eval_epoch(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        history["phase"].append("warmup")

        print(f"  Epoch {epoch:02d}/{warmup_epochs} [{elapsed:.1f}s] "
              f"| train loss {tr_loss:.4f} acc {tr_acc:.3f} "
              f"| val loss {vl_loss:.4f} acc {vl_acc:.3f}")

    # ── Phase 2: Fine-tuning ──────────────────────────────────────────────────
    print("\n── Phase 2: Fine-tuning (last 2 blocks + head) ──────────────────")
    model.unfreeze_last_blocks(n_blocks=2)
    optimiser = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=finetune_lr
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=3, verbose=True
    )

    for epoch in range(1, finetune_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimiser, device)
        vl_loss, vl_acc = eval_epoch(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        history["phase"].append("finetune")

        print(f"  Epoch {epoch:02d}/{finetune_epochs} [{elapsed:.1f}s] "
              f"| train loss {tr_loss:.4f} acc {tr_acc:.3f} "
              f"| val loss {vl_loss:.4f} acc {vl_acc:.3f}")

        scheduler.step(vl_loss)

        # Save best weights
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_weights  = copy.deepcopy(model.state_dict())
            patience_count = 0
            print(f"    ✓ New best val loss: {best_val_loss:.4f} — saving checkpoint")
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"    Early stopping triggered after {epoch} fine-tune epochs.")
                break

    # Restore best weights
    if best_weights:
        model.load_state_dict(best_weights)
        print(f"\n  Restored best model (val loss: {best_val_loss:.4f})")

    return model, history
