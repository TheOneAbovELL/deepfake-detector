import base64
import io

import pytest
from PIL import Image

from src.web import ImageRejected, ModelState, create_app, decode_image
from tests.conftest import image_bytes, make_settings


def solid_png(size):
    buf = io.BytesIO()
    Image.new("L", size, 128).save(buf, format="PNG")
    return buf.getvalue()


def upload(client, data, filename="photo.png"):
    return client.post("/api/analyse", data={"image": (io.BytesIO(data), filename)},
                       content_type="multipart/form-data")


# ── Pages & probes ────────────────────────────────────────────────────────────

def test_index_renders_with_upload_limit(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert 'data-max-upload-mb="2"' in html
    assert "app.js" in html and "fonts.googleapis" not in html


def test_static_assets_served(client):
    for path in ("/static/app.js", "/static/app.css", "/static/favicon.svg"):
        assert client.get(path).status_code == 200


def test_security_headers(client):
    res = client.get("/")
    csp = res.headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe-inline" not in csp
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert res.headers["Referrer-Policy"] == "no-referrer"


def test_request_id_generated_and_propagated(client):
    assert len(client.get("/healthz").headers["X-Request-ID"]) == 32
    assert client.get("/healthz", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    # Unsafe incoming IDs are replaced, never reflected.
    assert client.get("/healthz", headers={"X-Request-ID": "<script>"}).headers["X-Request-ID"] != "<script>"


def test_health_and_ready(client):
    assert client.get("/healthz").get_json() == {"status": "ok"}
    assert client.get("/readyz").get_json() == {"status": "ready"}


def test_model_info(client):
    data = client.get("/api/model").get_json()
    assert data["dataset"]["name"] == "unit-test"
    assert data["uncertainty_band"] == [0.35, 0.65]
    assert data["is_demo_model"] is False


# ── Analysis ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("fmt,filename", [("PNG", "a.png"), ("JPEG", "a.jpg"), ("WEBP", "a.webp"), ("BMP", "a.bmp")])
def test_analyse_success_for_supported_formats(client, fmt, filename):
    res = upload(client, image_bytes(fmt, size=(120, 90)), filename)
    assert res.status_code == 200, res.get_json()
    data = res.get_json()
    assert data["verdict"] in ("real", "inconclusive", "ai_generated")
    assert 0 <= data["probability_ai"] <= 1
    assert data["image"] == {"format": fmt, "width": 120, "height": 90}
    assert data["request_id"] == res.headers["X-Request-ID"]
    assert res.headers["Cache-Control"] == "no-store"
    png = base64.b64decode(data["model_view"].split(",", 1)[1])
    assert Image.open(io.BytesIO(png)).size == (32, 32)


def test_analyse_uses_content_not_extension(client):
    # A PNG named .txt is still a valid image; a text file named .jpg is not.
    assert upload(client, image_bytes("PNG"), "misnamed.txt").status_code == 200
    res = upload(client, b"hello world", "fake.jpg")
    assert res.status_code == 415
    assert "not a recognised image" in res.get_json()["error"]


def test_analyse_rejects_unsupported_format(client):
    res = upload(client, image_bytes("GIF"), "anim.gif")
    assert res.status_code == 415
    assert "GIF" in res.get_json()["error"]


def test_analyse_missing_field(client):
    res = client.post("/api/analyse", data={}, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "No image provided" in res.get_json()["error"]


def test_analyse_empty_filename(client):
    assert upload(client, image_bytes(), "").status_code == 400


def test_analyse_empty_file(client):
    res = upload(client, b"", "empty.png")
    assert res.status_code == 400 and "empty" in res.get_json()["error"]


def test_analyse_truncated_image(client):
    data = image_bytes("PNG", size=(200, 200))
    res = upload(client, data[: len(data) // 2], "cut.png")
    assert res.status_code == 400
    assert "corrupted" in res.get_json()["error"]


def test_analyse_upload_too_large(client):
    res = upload(client, b"\0" * (3 * 1024 * 1024), "big.png")   # limit is 2 MB in tests
    assert res.status_code == 413
    assert "2 MB" in res.get_json()["error"]


def test_analyse_too_many_pixels(client):
    data = solid_png((2100, 2000))                 # 4.2 MP > 4 MP limit, but only a few KB
    assert len(data) < 1024 * 1024
    res = upload(client, data, "huge.png")
    assert res.status_code == 413
    assert "Image is too large (2100×2000)" in res.get_json()["error"]


def test_decode_image_rejects_decompression_bomb():
    with pytest.raises(ImageRejected) as exc:
        decode_image(solid_png((3000, 3000)), max_pixels=1_000_000)
    assert exc.value.status == 413


def test_get_on_analyse_is_json_405(client):
    res = client.get("/api/analyse")
    assert res.status_code == 405 and "error" in res.get_json()


def test_unknown_api_route_is_json_404(client):
    res = client.get("/api/nope")
    assert res.status_code == 404 and "error" in res.get_json()


def test_internal_errors_do_not_leak_details(client, predictor, monkeypatch):
    def boom(_image):
        raise RuntimeError("secret internal path C:/x")
    monkeypatch.setattr(predictor, "predict", boom)
    res = upload(client, image_bytes(), "a.png")
    assert res.status_code == 500
    assert res.get_json()["error"] == "Internal server error."


# ── Model unavailable ─────────────────────────────────────────────────────────

@pytest.fixture()
def client_without_model(tmp_path):
    app = create_app(make_settings(tmp_path / "missing.pth"))
    app.testing = True
    return app.test_client()


def test_missing_model_degrades_gracefully(client_without_model):
    c = client_without_model
    assert c.get("/").status_code == 200
    assert c.get("/healthz").status_code == 200
    ready = c.get("/readyz")
    assert ready.status_code == 503 and "python main.py train" in ready.get_json()["reason"]
    assert c.get("/api/model").status_code == 503
    res = upload(c, image_bytes(), "a.png")
    assert res.status_code == 503 and "No trained model" in res.get_json()["error"]


def test_model_state_retries_after_interval(tmp_path, tiny_checkpoint, monkeypatch):
    missing = tmp_path / "later.pth"
    state = ModelState(make_settings(missing))
    assert state.get() is None and state.error

    missing.write_bytes(tiny_checkpoint.read_bytes())           # model appears after startup
    assert state.get() is None                                   # throttled: no immediate retry
    monkeypatch.setattr(ModelState, "RETRY_SECONDS", 0)
    assert state.get() is not None and state.error is None


def test_corrupt_model_file_reports_generic_error(tmp_path):
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"garbage")
    state = ModelState(make_settings(bad))
    assert state.get() is None
    assert "could not be loaded" in state.error
