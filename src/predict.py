"""
predict.py
----------
Single-image inference for the web app and CLI.

A Predictor loads a checkpoint once and reuses it. Preprocessing settings
(input size, native dataset resolution, normalisation) come from the
checkpoint, so inference always matches how the model was trained.

Verdicts use a three-way decision with an explicit uncertainty band around
the threshold rather than forcing every score into REAL/FAKE:

    score >= threshold + margin  → "ai_generated"  (risk HIGH)
    score <= threshold - margin  → "real"          (risk LOW)
    otherwise                    → "inconclusive"  (risk MEDIUM)

The score is the model's sigmoid output for "AI-generated". It is a model
score, not a guarantee: see the model card (Predictor.info) for test metrics
and the data it was trained on.
"""

import threading
import time

import torch

from src.config import DEFAULT_MODEL_PATH
from src.model import load_checkpoint
from src.preprocessing import build_transform, model_view, to_rgb

VERDICT_AI = "ai_generated"
VERDICT_REAL = "real"
VERDICT_INCONCLUSIVE = "inconclusive"

LABELS = {VERDICT_AI: "AI-GENERATED", VERDICT_REAL: "REAL", VERDICT_INCONCLUSIVE: "INCONCLUSIVE"}
RISK = {VERDICT_AI: "HIGH", VERDICT_REAL: "LOW", VERDICT_INCONCLUSIVE: "MEDIUM"}


def classify_score(prob_ai, threshold=0.5, margin=0.15):
    """Maps a score in [0, 1] to a verdict string."""
    if not 0.0 <= prob_ai <= 1.0:
        raise ValueError(f"score must be within [0, 1], got {prob_ai}")
    if prob_ai >= threshold + margin:
        return VERDICT_AI
    if prob_ai <= threshold - margin:
        return VERDICT_REAL
    return VERDICT_INCONCLUSIVE


class Predictor:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, device=None):
        self.model_path = model_path
        self.model, self.meta = load_checkpoint(model_path, device)
        self.device = next(self.model.parameters()).device
        self.transform = build_transform(self.meta["input_size"], self.meta["source_size"],
                                         self.meta["mean"], self.meta["std"])
        self.threshold = float(self.meta["threshold"])
        self.margin = float(self.meta["uncertainty_margin"])

    @property
    def info(self):
        """Public model card: provenance, preprocessing and held-out metrics."""
        dataset = self.meta.get("dataset") or {}
        return {
            "arch": self.meta["arch"],
            "input_size": self.meta["input_size"],
            "source_size": self.meta["source_size"],
            "threshold": self.threshold,
            "uncertainty_band": [round(self.threshold - self.margin, 4), round(self.threshold + self.margin, 4)],
            "dataset": dataset,
            "is_demo_model": dataset.get("name") == "synthetic-demo",
            "metrics": self.meta.get("metrics"),
            "saved_at": self.meta.get("saved_at"),
        }

    @torch.inference_mode()
    def predict(self, image):
        """
        image: a PIL Image or a file path.
        Returns a JSON-serialisable dict:
        {
            'verdict':        'ai_generated' | 'real' | 'inconclusive',
            'label':          'AI-GENERATED' | 'REAL' | 'INCONCLUSIVE',
            'probability_ai': float in [0, 1],
            'risk_level':     'HIGH' | 'LOW' | 'MEDIUM',
            'risk_pct':       probability_ai * 100 (1 decimal),
            'is_fake':        probability_ai >= threshold (binary decision),
            'threshold':      float,
            'uncertainty_band': [low, high],
            'inference_ms':   float,
        }
        """
        if isinstance(image, str | bytes) or hasattr(image, "__fspath__"):
            from PIL import Image
            with Image.open(image) as img:
                return self.predict(to_rgb(img))

        t0 = time.perf_counter()
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        prob_ai = float(torch.sigmoid(self.model(tensor)).item())
        verdict = classify_score(prob_ai, self.threshold, self.margin)
        return {
            "verdict": verdict,
            "label": LABELS[verdict],
            "probability_ai": round(prob_ai, 4),
            "risk_level": RISK[verdict],
            "risk_pct": round(prob_ai * 100, 1),
            "is_fake": prob_ai >= self.threshold,
            "threshold": self.threshold,
            "uncertainty_band": [round(self.threshold - self.margin, 4), round(self.threshold + self.margin, 4)],
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def model_view(self, image):
        """The low-resolution image the classifier actually judged."""
        return model_view(image, self.meta["source_size"])


# ── Module-level convenience API (kept for scripts using the old interface) ──

_predictor = None
_lock = threading.Lock()


def load_model(model_path=DEFAULT_MODEL_PATH):
    """Loads (once) and returns the default Predictor."""
    global _predictor
    with _lock:
        if _predictor is None:
            _predictor = Predictor(model_path)
    return _predictor


def predict_image(image_input):
    """Predicts a PIL Image or file path with the default model."""
    return load_model().predict(image_input)
