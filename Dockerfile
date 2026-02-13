# ─────────────────────────────────────────────────
#  Emotional Gait Recognition — Docker Image
# ─────────────────────────────────────────────────
FROM python:3.11-slim

LABEL maintainer="Gait Emotion AI"
LABEL description="CNN-BiLSTM Emotional Gait Recognition API"

# System deps for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY config.py .
COPY model/ ./model/
COPY api/ ./api/
COPY preprocessing/ ./preprocessing/
COPY frontend/ ./frontend/
COPY utils/ ./utils/
COPY scripts/ ./scripts/
COPY saved_models/ ./saved_models/

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the API server
CMD ["python", "-m", "api.app"]
