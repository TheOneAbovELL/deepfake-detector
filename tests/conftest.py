"""
Shared fixtures. Nothing here downloads pretrained weights or touches the
real dataset, model file or reports directory: models are built with
pretrained=False and everything is written under pytest's tmp_path.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import WebSettings  # noqa: E402
from src.model import DeepfakeDetector, save_checkpoint  # noqa: E402

TINY_META = {
    "arch": "efficientnet_b0",
    "input_size": 64,
    "source_size": 32,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "threshold": 0.5,
    "uncertainty_margin": 0.15,
    "trainable_blocks": 2,
    "dataset": {"name": "unit-test"},
    "metrics": {"n": 10, "accuracy": 0.9, "threshold": 0.5, "roc_auc": 0.95,
                "misinformation_risk": 0.1, "overcorrection_risk": 0.1},
}


def make_image(size=(48, 40), mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    w, h = size
    if mode in ("RGB", "RGBA", "CMYK"):
        arr = rng.integers(0, 256, (h, w, len(mode)), dtype=np.uint8)
        return Image.fromarray(arr, mode=mode) if mode != "CMYK" else Image.fromarray(arr[:, :, :3]).convert("CMYK")
    if mode == "L":
        return Image.fromarray(rng.integers(0, 256, (h, w), dtype=np.uint8), mode="L")
    if mode == "I;16":
        return Image.fromarray(rng.integers(0, 65536, (h, w), dtype=np.uint16))
    if mode == "P":
        return make_image(size, "RGB", seed).convert("P")
    raise ValueError(mode)


def image_bytes(fmt="PNG", size=(48, 40), mode="RGB", **save_kwargs):
    buf = io.BytesIO()
    make_image(size, mode).save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    model = DeepfakeDetector(freeze_backbone=False, pretrained=False).eval()
    path = tmp_path_factory.mktemp("model") / "tiny.pth"
    save_checkpoint(model, path, TINY_META)
    return path


@pytest.fixture(scope="session")
def predictor(tiny_checkpoint):
    from src.predict import Predictor
    return Predictor(tiny_checkpoint, device=torch.device("cpu"))


def make_settings(model_path, **overrides):
    values = dict(model_path=Path(model_path), max_upload_mb=2, max_image_pixels=4_000_000,
                  torch_threads=0, eager_model_load=True)
    values.update(overrides)
    return WebSettings(**values)


@pytest.fixture()
def client(tiny_checkpoint, predictor):
    from src.web import create_app
    app = create_app(make_settings(tiny_checkpoint), predictor=predictor)
    app.testing = True
    return app.test_client()
