"""
predict.py
----------
Single-image inference for the web app and CLI.
Loads model once, re-uses for all subsequent calls.
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import os

from src.model import DeepfakeDetector

MODEL_PATH = os.path.join("models", "deepfake_detector.pth")

# Module-level cache — loaded once, reused per request
_model  = None
_device = None

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def load_model():
    """Loads model from disk into memory. Called once at app startup."""
    global _model, _device
    if _model is not None:
        return _model, _device

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model  = DeepfakeDetector(freeze_backbone=False)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model found at {MODEL_PATH}.\n"
            "Run: python main.py  to train first."
        )

    _model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
    _model.to(_device)
    _model.eval()
    print(f"  Model loaded from {MODEL_PATH} on {_device}")
    return _model, _device


def predict_image(image_input):
    """
    Accepts a PIL Image or a file path string.
    Returns a dict:
    {
        'label':      'REAL' | 'FAKE',
        'is_fake':    bool,
        'confidence': float (0.0 - 1.0),   # P(fake)
        'risk_level': 'LOW' | 'MEDIUM' | 'HIGH',
        'risk_pct':   float (0 - 100),
    }
    """
    model, device = load_model()

    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    else:
        image = image_input.convert("RGB")

    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():
        prob_fake = torch.sigmoid(model(tensor)).item()

    is_fake = prob_fake >= 0.5
    label   = "FAKE" if is_fake else "REAL"

    if prob_fake < 0.35:
        risk_level = "LOW"
    elif prob_fake < 0.65:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return {
        "label":      label,
        "is_fake":    is_fake,
        "confidence": round(prob_fake, 4),
        "risk_level": risk_level,
        "risk_pct":   round(prob_fake * 100, 1),
    }
