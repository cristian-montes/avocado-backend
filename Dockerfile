FROM python:3.10-slim

WORKDIR /app

ENV MPLCONFIGDIR=/tmp/matplotlib \
    RFDETR_DOWNLOAD_DIR=/tmp/rfdetr \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# --extra-index-url pulls CPU-only torch wheels (no CUDA), which drastically
# reduces image size for CPU inference on Cloud Run (several GB smaller).
RUN python -m pip install --no-cache-dir --upgrade pip==25.2 \
    && python -m pip install --no-cache-dir \
       --extra-index-url https://download.pytorch.org/whl/cpu \
       -r requirements.txt

RUN useradd --create-home --uid 10001 appuser

COPY --chown=appuser:appuser . .

USER appuser

CMD ["uvicorn","main:app","--host","0.0.0.0","--port","8080"]