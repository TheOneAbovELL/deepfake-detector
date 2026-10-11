# DeepfakeLens web app (CPU inference).
#
#   docker build -t deepfakelens .
#   docker run -p 5000:5000 -v "$PWD/models:/app/models:ro" deepfakelens
#
# The trained checkpoint is NOT part of the repository. Either mount it at
# /app/models (as above) or train before building: models/deepfake_detector.pth
# is copied into the image when present at build time.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3" "torchvision>=0.17,<1" \
 && pip install -r requirements.txt

RUN useradd --create-home --uid 10001 app
COPY --chown=app:app src ./src
COPY --chown=app:app templates ./templates
COPY --chown=app:app static ./static
COPY --chown=app:app models ./models
COPY --chown=app:app app.py main.py ./

ENV DFL_MODEL_PATH=/app/models/deepfake_detector.pth \
    DFL_HOST=0.0.0.0 \
    PORT=5000

USER app
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, sys, urllib.request; u = 'http://127.0.0.1:%s/readyz' % os.environ.get('PORT', '5000'); sys.exit(0 if urllib.request.urlopen(u, timeout=4).status == 200 else 1)"

CMD ["python", "app.py"]
