"""
web.py
------
Flask application for DeepfakeLens.

Endpoints:
    GET  /              → drag-and-drop UI
    POST /api/analyse   → multipart field 'image' → JSON verdict
    GET  /api/model     → model card (provenance, preprocessing, test metrics)
    GET  /healthz       → liveness (process is up)
    GET  /readyz        → readiness (model loaded; 503 otherwise)

Uploaded images are decoded in memory, scored, and discarded. Nothing is
written to disk and image contents are never logged.

Production: python app.py --host 0.0.0.0 (serves with waitress), or any WSGI
server via the factory: waitress-serve --call src.web:create_app
"""

import base64
import io
import logging
import re
import threading
import time
import uuid
import warnings

from flask import Flask, g, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from src.config import PROJECT_ROOT, WebSettings
from src.preprocessing import to_rgb

logger = logging.getLogger("deepfakelens.web")

# Validated against the decoded content, not the filename. MPO is how Pillow
# reports multi-picture JPEGs written by many phones and cameras.
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP"}
MULTIPART_OVERHEAD = 64 * 1024
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


class ImageRejected(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


class ModelState:
    """
    Holds the Predictor. Loads it on first use; if loading fails, remembers
    why and retries at most every RETRY_SECONDS (so a model file trained or
    mounted after startup is picked up without a restart).
    """

    RETRY_SECONDS = 30

    def __init__(self, settings, predictor=None):
        self.settings = settings
        self.predictor = predictor
        self.error = None
        self._last_attempt = None
        self._lock = threading.Lock()

    def get(self):
        if self.predictor is not None:
            return self.predictor
        with self._lock:
            due = self._last_attempt is None or time.monotonic() - self._last_attempt >= self.RETRY_SECONDS
            if self.predictor is None and due:
                self._last_attempt = time.monotonic()
                self.load()
        return self.predictor

    def load(self):
        from src.predict import Predictor
        try:
            self.predictor = Predictor(self.settings.model_path)
            self.error = None
            logger.info("Model loaded from %s", self.settings.model_path)
        except FileNotFoundError:
            self.error = "No trained model found. Train one with: python main.py train"
            logger.error("Model file missing: %s", self.settings.model_path)
        except Exception:
            self.error = "The model file could not be loaded. Check the server logs."
            logger.exception("Failed to load model from %s", self.settings.model_path)


def decode_image(data, max_pixels):
    """Bytes → (RGB PIL image, info dict). Raises ImageRejected for anything unusable."""
    if not data:
        raise ImageRejected("The uploaded file is empty.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            fmt = image.format
            if fmt not in ALLOWED_FORMATS:
                raise ImageRejected(f"Unsupported image format ({fmt or 'unknown'}). "
                                    "Use JPEG, PNG, WEBP or BMP.", 415)
            width, height = image.size
            if width * height > max_pixels:
                raise ImageRejected(f"Image is too large ({width}×{height}). "
                                    f"Maximum is {max_pixels // 1_000_000} megapixels.", 413)
            image.load()
            rgb = to_rgb(image)
    except ImageRejected:
        raise
    except UnidentifiedImageError:
        raise ImageRejected("The file is not a recognised image. Use JPEG, PNG, WEBP or BMP.", 415) from None
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageRejected("Image dimensions are too large to process safely.", 413) from None
    except (OSError, SyntaxError, ValueError, EOFError):
        raise ImageRejected("The image appears to be corrupted or truncated.") from None
    return rgb, {"format": fmt, "width": width, "height": height}


def _png_data_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(settings=None, predictor=None):
    """
    Application factory.
    settings:  WebSettings (defaults to WebSettings.from_env()).
    predictor: optional pre-built Predictor (used by tests).
    """
    settings = settings or WebSettings.from_env()
    app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"),
                static_folder=str(PROJECT_ROOT / "static"))
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024 + MULTIPART_OVERHEAD
    app.json.sort_keys = False

    if settings.torch_threads:
        import torch
        torch.set_num_threads(settings.torch_threads)

    state = ModelState(settings, predictor)
    app.extensions["deepfakelens"] = state
    if predictor is None and settings.eager_model_load:
        state.get()

    def api_error(message, status):
        return jsonify({"error": message, "request_id": g.get("request_id")}), status

    # ── Request lifecycle ────────────────────────────────────────────────

    @app.before_request
    def start_request():
        incoming = request.headers.get("X-Request-ID", "")
        g.request_id = incoming if REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        g.started = time.perf_counter()

    @app.after_request
    def finish_request(response):
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        response.headers["X-Request-ID"] = g.get("request_id", "")
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if request.path not in ("/healthz", "/readyz"):
            logger.info("%s %s %s %.0fms rid=%s", request.method, request.path, response.status_code,
                        (time.perf_counter() - g.get("started", time.perf_counter())) * 1000,
                        g.get("request_id"))
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc):
        return api_error(f"File is too large. Maximum upload size is {settings.max_upload_mb} MB.", 413)

    @app.errorhandler(HTTPException)
    def http_error(exc):
        if request.path.startswith("/api/"):
            return api_error(exc.description or exc.name, exc.code)
        return exc

    @app.errorhandler(Exception)
    def unhandled(exc):
        logger.exception("Unhandled error rid=%s", g.get("request_id"))
        return api_error("Internal server error.", 500)

    # ── Routes ───────────────────────────────────────────────────────────

    @app.get("/")
    def index():
        return render_template("index.html", max_upload_mb=settings.max_upload_mb)

    @app.get("/healthz")
    def healthz():
        return jsonify({"status": "ok"})

    @app.get("/readyz")
    def readyz():
        if state.get() is None:
            return jsonify({"status": "unavailable", "reason": state.error}), 503
        return jsonify({"status": "ready"})

    @app.get("/api/model")
    def model_info():
        predictor_ = state.get()
        if predictor_ is None:
            return api_error(state.error, 503)
        return jsonify(predictor_.info)

    @app.post("/api/analyse")
    def analyse():
        predictor_ = state.get()
        if predictor_ is None:
            return api_error(state.error, 503)

        file = request.files.get("image")
        if file is None:
            return api_error("No image provided. Send it as multipart field 'image'.", 400)
        if not file.filename:
            return api_error("No file selected.", 400)

        try:
            image, info = decode_image(file.read(), settings.max_image_pixels)
        except ImageRejected as exc:
            return api_error(exc.message, exc.status)

        result = predictor_.predict(image)
        result["image"] = info
        result["model_view"] = _png_data_url(predictor_.model_view(image))
        result["request_id"] = g.request_id
        return jsonify(result)

    return app
