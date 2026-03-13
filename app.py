"""
app.py
------
Flask web application for DeepfakeLens.

Endpoints:
    GET  /              → Serves the drag-and-drop UI
    POST /api/analyse   → Accepts image upload, returns JSON verdict

Run:
    python app.py
    Open: http://localhost:5000
"""

import os
import io
import base64
from flask import Flask, request, jsonify, render_template
from PIL import Image

from src.predict import load_model, predict_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyse", methods=["POST"])
def analyse():
    """
    Accepts:
        multipart/form-data with field 'image'
    Returns:
        JSON with verdict, confidence, risk level
    """
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, PNG, or WEBP."}), 400

    try:
        img_bytes = file.read()
        image     = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        result    = predict_image(image)

        # Return a thumbnail preview as base64 for the UI
        thumb = image.copy()
        thumb.thumbnail((300, 300))
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=85)
        preview_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        result["preview"] = f"data:image/jpeg;base64,{preview_b64}"
        result["filename"] = file.filename

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Loading model...")
    load_model()
    print("Starting DeepfakeLens at http://localhost:5000")
    app.run(debug=False, port=5000)
