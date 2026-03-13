"""
main.py
-------
Full pipeline:
  1. Generate demo dataset (or load CIFAKE if available)
  2. Build DataLoaders
  3. Build EfficientNet-B0 model
  4. Two-phase training (warm-up + fine-tune)
  5. Evaluate on test set
  6. Generate visualisations
  7. Save trained model

Run:
    python main.py

After this, run:
    python app.py
to launch the web interface.
"""

import os
import torch

from src.dataset   import generate_demo_dataset, get_dataloaders
from src.model     import get_model
from src.train     import train_model
from src.evaluate  import evaluate_model, print_report
from src.visualize import plot_all

REAL_DIR    = os.path.join("data", "real")
FAKE_DIR    = os.path.join("data", "fake")
MODEL_PATH  = os.path.join("models", "deepfake_detector.pth")
BATCH_SIZE  = 32
DEMO_IMAGES = 300   # per class — fast training demo


def main():
    print("=" * 56)
    print("  DeepfakeLens — Training Pipeline")
    print("=" * 56)

    # ── Step 1: Dataset ───────────────────────────────────────────
    real_count = len([f for f in os.listdir(REAL_DIR) if f.endswith((".jpg", ".png"))]) \
        if os.path.exists(REAL_DIR) else 0
    fake_count = len([f for f in os.listdir(FAKE_DIR) if f.endswith((".jpg", ".png"))]) \
        if os.path.exists(FAKE_DIR) else 0

    if real_count < 50 or fake_count < 50:
        print("\n[1/7] Generating demo dataset...")
        print("      (Replace with CIFAKE for production performance)")
        generate_demo_dataset(REAL_DIR, FAKE_DIR, n_per_class=DEMO_IMAGES)
    else:
        print(f"\n[1/7] Dataset found: {real_count} real, {fake_count} fake images.")

    # ── Step 2: DataLoaders ───────────────────────────────────────
    print("\n[2/7] Building DataLoaders...")
    train_loader, val_loader, test_loader, n_total = get_dataloaders(
        REAL_DIR, FAKE_DIR, batch_size=BATCH_SIZE
    )

    # ── Step 3: Model ─────────────────────────────────────────────
    print("\n[3/7] Building EfficientNet-B0 model...")
    model, device = get_model(freeze_backbone=True)

    # ── Step 4: Train ─────────────────────────────────────────────
    print("\n[4/7] Training (two-phase fine-tuning)...")
    model, history = train_model(
        model, train_loader, val_loader, device,
        warmup_epochs=3,
        finetune_epochs=15,
        warmup_lr=1e-3,
        finetune_lr=1e-4,
        patience=5
    )

    # ── Step 5: Evaluate ──────────────────────────────────────────
    print("\n[5/7] Evaluating on test set...")
    metrics = evaluate_model(model, test_loader, device)
    print_report(metrics)

    # ── Step 6: Visualise ─────────────────────────────────────────
    print("\n[6/7] Generating visualisations...")
    plot_all(history, metrics)

    # ── Step 7: Save model ────────────────────────────────────────
    print("\n[7/7] Saving model...")
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    print(f"  Model saved to {MODEL_PATH} ({size_mb:.1f} MB)")

    print("\n" + "=" * 56)
    print("  Training complete!")
    print(f"  Accuracy : {metrics['accuracy']:.1%}")
    print(f"  F1-Score : {metrics['f1']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print("=" * 56)
    print("\n  Next: python app.py  →  http://localhost:5000")


if __name__ == "__main__":
    main()
