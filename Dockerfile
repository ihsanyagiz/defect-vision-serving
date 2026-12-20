# syntax=docker/dockerfile:1

# --- Stage 1: Build lightweight serving virtualenv ---
FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install only production serving dependencies to keep the runtime image minimal
RUN pip install --upgrade pip && \
    pip install \
        fastapi==0.115.6 \
        "uvicorn[standard]==0.34.0" \
        pydantic==2.10.4 \
        python-multipart==0.0.20 \
        pillow==11.0.0 \
        numpy==1.26.4 \
        onnxruntime==1.20.1 \
        PyYAML==6.0.2 \
        prometheus-fastapi-instrumentator==7.0.0 \
        prometheus-client==0.21.1

# --- Stage 2: Minimal production runtime ---
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    CONFIG_PATH="/app/configs/config.yaml" \
    MODEL_PATH="/app/models/model_int8.onnx"

RUN groupadd --system appgroup && \
    useradd --system --gid appgroup --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY app/ ./app/
COPY configs/ ./configs/

RUN mkdir -p /app/models && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
