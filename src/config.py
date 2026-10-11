"""
config.py
---------
Central configuration. Paths are resolved from the project root (not the
current working directory) so the CLI, web app and tests behave the same no
matter where they are launched from.

Runtime settings for the web app are read from environment variables; see
.env.example for the full list.
"""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR    = PROJECT_ROOT / "data"
REAL_DIR    = DATA_DIR / "real"
FAKE_DIR    = DATA_DIR / "fake"
DEMO_DIR    = DATA_DIR / "demo"
MODELS_DIR  = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_MODEL_PATH = MODELS_DIR / "deepfake_detector.pth"

# File types accepted for training data. Inference accepts the formats
# listed in web.ALLOWED_FORMATS (validated by content, not extension).
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ImageNet statistics — EfficientNet-B0 was pretrained with these.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class WebSettings:
    """Settings for the Flask app, populated from environment variables."""
    model_path: Path
    max_upload_mb: int
    max_image_pixels: int
    torch_threads: int
    eager_model_load: bool

    @classmethod
    def from_env(cls):
        model_path = Path(os.environ.get("DFL_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path

        settings = cls(
            model_path=model_path,
            max_upload_mb=_env_int("DFL_MAX_UPLOAD_MB", 10),
            max_image_pixels=_env_int("DFL_MAX_IMAGE_PIXELS", 40_000_000),
            torch_threads=_env_int("DFL_TORCH_THREADS", 0),
            eager_model_load=os.environ.get("DFL_EAGER_MODEL_LOAD", "1") not in ("0", "false", "False"),
        )
        if settings.max_upload_mb <= 0:
            raise ValueError("DFL_MAX_UPLOAD_MB must be positive")
        if settings.max_image_pixels <= 0:
            raise ValueError("DFL_MAX_IMAGE_PIXELS must be positive")
        if settings.torch_threads < 0:
            raise ValueError("DFL_TORCH_THREADS must be >= 0 (0 = PyTorch default)")
        return settings
