# Dashcam speed API. The ONNX models are not in the image: mount the folder made by deploy/export_onnx.py and
# deploy/quantize_int8.py (td_int8_dynamic.onnx, fg.onnx) at /models.
# Build from the repository root:  docker build -f deploy/api/Dockerfile -t dashcam-speed-api .
# Run:  docker run --rm -p 8000:8000 -v "<repo>/deploy/onnx:/models:ro" dashcam-speed-api
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ONNX_DIR=/models
WORKDIR /app

COPY deploy/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY deploy/__init__.py deploy/__init__.py
COPY deploy/api/__init__.py deploy/api/predictor.py deploy/api/app.py deploy/api/

RUN useradd --create-home api
USER api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "deploy.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
