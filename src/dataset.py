"""
dataset.py
----------
Handles demo dataset generation and real CIFAKE dataset loading.

Demo mode: generates small synthetic images (noise patterns) so
the pipeline runs immediately with zero setup.

CIFAKE mode: loads from data/real and data/fake directories after
you download and extract the dataset.

CIFAKE Download (once you have a Kaggle account):
    1. Go to: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
    2. Download and unzip
    3. Copy REAL images to data/real/
    4. Copy FAKE images to data/fake/
    5. Run python main.py  (no other changes needed)
"""

import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms(mode="train"):
    """
    Training: augmentation (flip, rotate, colour jitter) to prevent overfitting.
    Validation/Test: only resize + normalise.
    ImageNet mean/std used because EfficientNet was pretrained on ImageNet.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if mode == "train":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ── Custom Dataset ─────────────────────────────────────────────────────────────

class DeepfakeDataset(Dataset):
    """
    Expects:
        data/real/  ← real photographs
        data/fake/  ← AI-generated images

    Labels: 0 = REAL, 1 = FAKE
    """

    def __init__(self, real_dir, fake_dir, transform=None):
        self.transform = transform
        self.samples = []

        for fname in os.listdir(real_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                self.samples.append((os.path.join(real_dir, fname), 0))

        for fname in os.listdir(fake_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                self.samples.append((os.path.join(fake_dir, fname), 1))

        if not self.samples:
            raise ValueError(
                "No images found in data/real or data/fake.\n"
                "Run: python main.py  — it will generate a demo dataset automatically."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ── Demo Dataset Generator ─────────────────────────────────────────────────────

def generate_demo_dataset(real_dir, fake_dir, n_per_class=200):
    """
    Generates synthetic demo images so the pipeline runs immediately
    without downloading CIFAKE.

    Real images  → natural colour gradient patches (simulates photographs)
    Fake images  → high-frequency noise patterns (simulates GAN artefacts)

    These are deliberately distinguishable so the model trains to ~90%+
    accuracy on this demo set, proving the pipeline works end-to-end.
    Replace with CIFAKE for real-world performance.
    """
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    existing_real = len([f for f in os.listdir(real_dir) if f.endswith(".jpg")])
    existing_fake = len([f for f in os.listdir(fake_dir) if f.endswith(".jpg")])

    if existing_real >= n_per_class and existing_fake >= n_per_class:
        print(f"  Demo dataset already exists ({existing_real} real, {existing_fake} fake). Skipping.")
        return

    print(f"  Generating {n_per_class} demo images per class...")

    rng = np.random.default_rng(42)

    for i in range(n_per_class):
        # Real: smooth gradient image — mimics natural photo colour distribution
        base_color = rng.integers(60, 200, size=3)
        img_array = np.zeros((64, 64, 3), dtype=np.uint8)
        for c in range(3):
            gradient = np.linspace(
                max(0, base_color[c] - 40),
                min(255, base_color[c] + 40),
                64
            )
            img_array[:, :, c] = np.tile(gradient, (64, 1)) + rng.integers(-10, 10, (64, 64))
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
        Image.fromarray(img_array).save(os.path.join(real_dir, f"real_{i:04d}.jpg"))

        # Fake: structured noise — mimics GAN checkerboard/frequency artefacts
        noise = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        # Add a subtle periodic pattern (GAN upsampling artefact signature)
        for x in range(0, 64, 4):
            for y in range(0, 64, 4):
                noise[x:x+2, y:y+2] = np.clip(noise[x:x+2, y:y+2] + 60, 0, 255)
        Image.fromarray(noise).save(os.path.join(fake_dir, f"fake_{i:04d}.jpg"))

    print(f"  Done. {n_per_class} real + {n_per_class} fake images generated.")


# ── DataLoader factory ─────────────────────────────────────────────────────────

def get_dataloaders(real_dir, fake_dir, batch_size=32, val_split=0.2, test_split=0.1):
    """
    Loads dataset, splits into train/val/test, returns DataLoaders.
    Stratified split is approximated by shuffling before splitting.
    """
    full_dataset = DeepfakeDataset(real_dir, fake_dir, transform=None)

    n = len(full_dataset)
    n_test = int(n * test_split)
    n_val  = int(n * val_split)
    n_train = n - n_val - n_test

    train_set, val_set, test_set = random_split(
        full_dataset, [n_train, n_val, n_test],
        generator=__import__('torch').Generator().manual_seed(42)
    )

    # Apply transforms per split
    train_set.dataset = DeepfakeDataset(real_dir, fake_dir, transform=get_transforms("train"))
    val_set.dataset   = DeepfakeDataset(real_dir, fake_dir, transform=get_transforms("val"))
    test_set.dataset  = DeepfakeDataset(real_dir, fake_dir, transform=get_transforms("test"))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  Dataset split: {n_train} train | {n_val} val | {n_test} test")
    return train_loader, val_loader, test_loader, n
