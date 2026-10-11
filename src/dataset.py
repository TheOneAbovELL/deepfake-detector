"""
dataset.py
----------
Dataset discovery, deterministic stratified splitting, and the synthetic demo
dataset generator.

Expected layout (labels: 0 = REAL, 1 = AI-generated):
    data/real/   ← real photographs        (CIFAKE: train/REAL + test/REAL)
    data/fake/   ← AI-generated images     (CIFAKE: train/FAKE + test/FAKE)

CIFAKE download:
    https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

The synthetic demo dataset (python main.py demo-data) is written to
data/demo/ and is ONLY meant to smoke-test the pipeline: its "real" images are
colour gradients and its "fake" images are noise, so a model trained on it is
useless on real images. Checkpoints trained on it are labelled as such.
"""

import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.config import IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)

REAL, FAKE = 0, 1


def list_images(directory):
    """Sorted list of image paths in a directory (non-recursive, case-insensitive extensions)."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    with os.scandir(directory) as entries:
        names = [e.name for e in entries if e.is_file() and e.name.lower().endswith(IMAGE_EXTENSIONS)]
    return [str(directory / name) for name in sorted(names)]


def scan_dataset(real_dir, fake_dir):
    """Returns a list of (path, label) samples. Raises if either class is empty."""
    real = list_images(real_dir)
    fake = list_images(fake_dir)
    if not real or not fake:
        raise ValueError(
            f"Need images in both class folders; found {len(real)} in {real_dir} and "
            f"{len(fake)} in {fake_dir}.\n"
            "Download CIFAKE into data/real and data/fake (see README), or smoke-test the "
            "pipeline with: python main.py demo-data && python main.py train --demo"
        )
    return [(p, REAL) for p in real] + [(p, FAKE) for p in fake]


def stratified_split(samples, val_frac=0.1, test_frac=0.1, seed=42, max_per_class=None):
    """
    Deterministic per-class shuffle and split, so both classes keep the same
    proportions in train/val/test. `max_per_class` subsamples each class first
    (useful on low-memory machines). Returns (train, val, test) sample lists.
    """
    if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to less than 1")

    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for label in (REAL, FAKE):
        items = [s for s in samples if s[1] == label]
        order = rng.permutation(len(items))
        if max_per_class is not None:
            order = order[:max_per_class]
        items = [items[i] for i in order]

        n_test = max(1, int(round(len(items) * test_frac)))
        n_val  = max(1, int(round(len(items) * val_frac)))
        if len(items) - n_test - n_val < 1:
            raise ValueError(f"Not enough images of class {label} to split ({len(items)})")
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])
    return train, val, test


def class_counts(samples):
    labels = [label for _, label in samples]
    return {"real": labels.count(REAL), "fake": labels.count(FAKE)}


class ImageDataset(Dataset):
    """(path, label) samples → (tensor, label)."""

    def __init__(self, samples, transform):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            with Image.open(path) as image:
                tensor = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Could not read training image {path}: {exc}") from exc
        return tensor, label


# ── Demo Dataset Generator ─────────────────────────────────────────────────────

def generate_demo_dataset(real_dir, fake_dir, n_per_class=200, seed=42):
    """
    Writes deliberately easy synthetic images for pipeline smoke tests:
        real → smooth colour gradients, fake → noise with a periodic pattern.
    Skips generation if enough demo images already exist.
    """
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    if len(list_images(real_dir)) >= n_per_class and len(list_images(fake_dir)) >= n_per_class:
        logger.info("Demo dataset already present in %s and %s — skipping.", real_dir, fake_dir)
        return

    rng = np.random.default_rng(seed)
    for i in range(n_per_class):
        base_color = rng.integers(60, 200, size=3)
        img = np.zeros((64, 64, 3), dtype=np.int64)
        for c in range(3):
            gradient = np.linspace(max(0, base_color[c] - 40), min(255, base_color[c] + 40), 64)
            img[:, :, c] = np.tile(gradient, (64, 1)) + rng.integers(-10, 10, (64, 64))
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(
            os.path.join(real_dir, f"real_{i:04d}.jpg"))

        noise = rng.integers(0, 255, (64, 64, 3)).astype(np.int64)
        for x in range(0, 64, 4):
            for y in range(0, 64, 4):
                noise[x:x + 2, y:y + 2] += 60
        Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8)).save(
            os.path.join(fake_dir, f"fake_{i:04d}.jpg"))

    logger.info("Generated %d real + %d fake demo images.", n_per_class, n_per_class)
