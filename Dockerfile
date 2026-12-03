# Fraud detection API.
#
# Build (after `python main.py train`, so models/ contains the trained files):
#   docker build -t fraud-api .
# Run:
#   docker run -p 8000:8000 fraud-api
# Or keep the models outside the image:
#   docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" fraud-api

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRAUD_MODEL_DIR=/app/models

# LightGBM needs the OpenMP runtime, which the slim image does not ship.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes.
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src ./src
COPY models ./models

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Reports unhealthy (503) if no trained model was baked in or mounted.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'))"

# Hosts such as Render and Cloud Run provide the port in $PORT.
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
