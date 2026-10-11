"""
model.py
--------
EfficientNet-B0 fine-tuned for binary AI-generated-image detection, plus the
checkpoint format shared by training and inference.

Architecture decision:
    EfficientNet-B0 is the smallest EfficientNet variant — 5.3M parameters,
    ~16MB on disk, fast enough to run on CPU at inference. It was pretrained
    on ImageNet, so it already understands edges, textures and colour
    statistics. We freeze most of these learned features and retrain only the
    last blocks plus a new classifier head.

Fine-tuning strategy:
    Phase 1 — Feature extraction: train only the new classifier head.
    Phase 2 — Fine-tuning: also unfreeze the last `trainable_blocks` feature
    blocks and train at a low learning rate.

    Because everything before those last blocks stays frozen, its output is
    deterministic. Training therefore runs the frozen "stem" once per image,
    caches the result, and trains the "tail" on the cache (see train.py).
    `split()` returns those two halves; they share modules with the full
    model, so training the tail updates the model in place.
"""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models

logger = logging.getLogger(__name__)

CHECKPOINT_FORMAT_VERSION = 1
N_FEATURE_BLOCKS = 9          # torchvision EfficientNet-B0: features[0..8]
STEM_CHANNELS = 192           # output channels of features[6]

# Metadata assumed for checkpoints saved by the original pipeline
# (a bare state_dict trained at 224px on images resized straight to 224).
LEGACY_META = {
    "arch": "efficientnet_b0",
    "input_size": 224,
    "source_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "threshold": 0.5,
    "uncertainty_margin": 0.15,
    "trainable_blocks": 2,
    "dataset": {"name": "unknown (legacy checkpoint)"},
    "metrics": None,
}


class DeepfakeDetector(nn.Module):
    """
    EfficientNet-B0 with a custom binary classification head.

    Head: Dropout(0.3) → Linear(1280 → 256) → ReLU → Dropout(0.2) → Linear(256 → 1)

    Output: a single logit for P(AI-generated). Apply sigmoid for a score.
    Train with BCEWithLogitsLoss (numerically more stable than sigmoid + BCE).
    """

    def __init__(self, freeze_backbone=True, pretrained=True):
        super().__init__()

        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.avgpool  = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 1),
        )

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        """Freeze all feature extractor layers."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self, n_blocks=2):
        """
        Unfreeze the last n feature blocks for fine-tuning.
        With n=2 that is the final MBConv stage (192→320) and the 1x1 conv
        head (320→1280): ~1.5M trainable parameters including the classifier.
        """
        if not 0 < n_blocks <= N_FEATURE_BLOCKS:
            raise ValueError(f"n_blocks must be in 1..{N_FEATURE_BLOCKS}")
        for block in list(self.features.children())[-n_blocks:]:
            for param in block.parameters():
                param.requires_grad = True
        _, n_trainable = self.count_parameters()
        logger.info("Unfrozen last %d blocks. Trainable parameters: %s", n_blocks, f"{n_trainable:,}")

    def train(self, mode=True):
        """
        Like nn.Module.train, but feature blocks whose parameters are all
        frozen stay in eval mode, so their BatchNorm running statistics and
        stochastic depth are not affected by training batches.
        """
        super().train(mode)
        if mode:
            _keep_frozen_blocks_in_eval(self.features)
        return self

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def predict_proba(self, x):
        """Returns P(AI-generated) for each image in the batch."""
        return torch.sigmoid(self.forward(x))

    def split(self, trainable_blocks=2):
        """
        Returns (stem, tail) such that tail(stem(x)) == forward(x).
        The stem is the frozen part; the tail holds the trainable blocks + head.
        """
        if not 0 < trainable_blocks < N_FEATURE_BLOCKS:
            raise ValueError(f"trainable_blocks must be in 1..{N_FEATURE_BLOCKS - 1}")
        cut = N_FEATURE_BLOCKS - trainable_blocks
        return self.features[:cut], _Tail(self.features[cut:], self.avgpool, self.classifier)

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def _keep_frozen_blocks_in_eval(blocks):
    for block in blocks.children():
        if not any(p.requires_grad for p in block.parameters()):
            block.eval()


class _Tail(nn.Module):
    """Trainable half of DeepfakeDetector; shares its modules (see split())."""

    def __init__(self, blocks, avgpool, classifier):
        super().__init__()
        self.blocks = blocks
        self.avgpool = avgpool
        self.classifier = classifier

    def forward(self, x):
        x = self.avgpool(self.blocks(x))
        return self.classifier(torch.flatten(x, 1))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            _keep_frozen_blocks_in_eval(self.blocks)
        return self


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model(freeze_backbone=True, pretrained=True, device=None):
    """Factory — returns (model, device) on the best available device."""
    device = device or get_device()
    model  = DeepfakeDetector(freeze_backbone=freeze_backbone, pretrained=pretrained).to(device)
    total, trainable = model.count_parameters()
    logger.info("Device: %s | parameters: %s total, %s trainable", device, f"{total:,}", f"{trainable:,}")
    return model, device


# ── Checkpoints ────────────────────────────────────────────────────────────────

def save_checkpoint(model, path, meta):
    """
    Saves weights plus the metadata inference needs (preprocessing sizes,
    decision threshold, dataset provenance, test metrics).

    `meta` must contain only plain Python types so the file can be loaded
    with torch.load(weights_only=True). The write is atomic: an interrupted
    save (e.g. disk full) never corrupts an existing model file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "torch_version": str(torch.__version__)}  # TorchVersion is not weights_only-loadable
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    }
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


def load_checkpoint(path, device=None):
    """
    Loads a checkpoint written by save_checkpoint (or a legacy bare
    state_dict). Never downloads pretrained weights. Returns (model, meta).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model found at {path}. Train one with: python main.py train")

    device = device or get_device()
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if isinstance(payload, dict) and "state_dict" in payload and "meta" in payload:
        version = payload.get("format_version")
        if version != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"Unsupported checkpoint format version {version!r} in {path}")
        state_dict, meta = payload["state_dict"], {**LEGACY_META, **payload["meta"]}
    else:
        state_dict, meta = payload, dict(LEGACY_META)

    if meta["arch"] != "efficientnet_b0":
        raise ValueError(f"Unsupported architecture {meta['arch']!r} in {path}")

    model = DeepfakeDetector(freeze_backbone=False, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, meta
