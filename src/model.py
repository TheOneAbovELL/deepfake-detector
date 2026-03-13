"""
model.py
--------
EfficientNet-B0 fine-tuned for binary deepfake detection.

Architecture decision:
    EfficientNet-B0 is the smallest EfficientNet variant — 5.3M parameters,
    ~14MB on disk, fast enough to run on CPU at inference. It was pretrained
    on ImageNet (1.28M images, 1000 classes), so it already understands edges,
    textures, shapes, and colour patterns. We freeze most of these learned
    features and only retrain the final classifier to distinguish real vs fake.

    This is called Transfer Learning — we leverage what the model already
    knows about images and teach it one new binary distinction on top.

Why EfficientNet over ResNet?
    EfficientNet uniformly scales width/depth/resolution. At the B0 size it
    achieves similar accuracy to ResNet-50 with ~5x fewer parameters, making
    it practical for CPU-only training and deployment.

Fine-tuning strategy:
    Phase 1 — Feature extraction: freeze ALL layers, train only the new
    classifier head for 3 epochs. This "warms up" the head without corrupting
    the pretrained features.

    Phase 2 — Fine-tuning: unfreeze the last 2 blocks + classifier, train
    at a low learning rate. This adapts the high-level features to the
    deepfake detection task.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class DeepfakeDetector(nn.Module):
    """
    EfficientNet-B0 with a custom binary classification head.

    The original EfficientNet-B0 final classifier:
        Linear(1280 → 1000)   [1000 ImageNet classes]

    Our replacement head:
        Dropout(0.3) → Linear(1280 → 256) → ReLU → Dropout(0.2) → Linear(256 → 1)

    Output: single logit (before sigmoid).
    Use sigmoid to get probability at inference.
    Use BCEWithLogitsLoss during training (numerically more stable than BCE + sigmoid).
    """

    def __init__(self, freeze_backbone=True):
        super(DeepfakeDetector, self).__init__()

        # Load pretrained EfficientNet-B0
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        backbone = models.efficientnet_b0(weights=weights)

        # Extract feature extractor (everything except classifier)
        self.features = backbone.features
        self.avgpool  = backbone.avgpool

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, 1)
        )

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        """Freeze all feature extractor layers."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_last_blocks(self, n_blocks=2):
        """
        Unfreeze the last n blocks of EfficientNet for fine-tuning.
        EfficientNet-B0 has 9 feature blocks (indices 0-8).
        Unfreezing blocks 7 and 8 exposes ~30% of parameters.
        """
        # Always unfreeze from the end
        blocks_to_unfreeze = list(self.features.children())[-(n_blocks):]
        for block in blocks_to_unfreeze:
            for param in block.parameters():
                param.requires_grad = True
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"  Unfrozen last {n_blocks} blocks. Trainable parameters: {n_trainable:,}")

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def predict_proba(self, x):
        """Returns probability of being FAKE (class 1)."""
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def get_model(freeze_backbone=True):
    """Factory function — returns model on the best available device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = DeepfakeDetector(freeze_backbone=freeze_backbone).to(device)
    total, trainable = model.count_parameters()
    print(f"  Device: {device}")
    print(f"  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    return model, device
