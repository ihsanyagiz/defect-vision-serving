# Edge Vision Serving & Optimization Pipeline (NEU Surface Defect)

An end-to-end, production-ready computer vision classification, model optimization (**ONNX FP32 + INT8 Quantization**), high-performance inference serving (**FastAPI + ONNX Runtime**), and observability (**Prometheus + Grafana**) pipeline built for industrial quality control on the **NEU Surface Defect** dataset (6 steel surface defect classes).

## 1. Architecture

```mermaid
flowchart LR
    A["NEU Surface Defect Dataset\n(6 Classes)"] --> B["PyTorch Fine-Tuning\n(timm MobileNetV3 / ResNet18)\nsrc/train.py"]
    B --> C["models/best.pt"]
    C --> D["ONNX Export & INT8 Quantization\nsrc/export_onnx.py"]
    D --> E["models/model_fp32.onnx\nmodels/model_int8.onnx"]
    E --> F["Benchmark Suite\nsrc/benchmark.py"]
    E --> G["FastAPI + ONNX Runtime\n/health, /predict, /metrics"]
    G --> H["Prometheus\n(:9090)"]
    H --> I["Grafana\n(:3000)"]
```

## 2. Project Structure

```text
defect-vision-serving/
├── configs/
│   └── config.yaml           # Model, training, quantization, and serving configuration
├── src/
│   ├── __init__.py           # YAML config loader
│   ├── dataset.py            # NEU dataset loading, augmentation, and stratified split
│   ├── train.py              # PyTorch fine-tuning -> models/best.pt
│   ├── export_onnx.py        # best.pt -> model_fp32.onnx -> model_int8.onnx
│   └── benchmark.py          # PyTorch vs ONNX FP32 vs ONNX INT8 benchmark suite
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI service (/health, /predict, /metrics)
│   ├── access.py             # API key authentication and rate limiting
│   ├── limits.py             # Request size, pixel, and concurrency limits
│   ├── inference.py          # ONNX Runtime session management and Pillow/NumPy preprocessing
│   └── schemas.py            # Pydantic v2 request/response schemas
├── tests/
│   ├── test_inference.py     # ONNX output shape & preprocessing unit tests
│   ├── test_api.py           # /health, /predict, /metrics integration tests
│   ├── test_access.py        # API keys and rate limiting
│   ├── test_limits.py        # Upload limits, load shedding, readiness
│   ├── test_dataset.py       # Discovery, split, train/serve preprocessing parity
│   └── test_export.py        # ONNX export and INT8 quality gate
├── scripts/
│   └── smoke_test_image.sh   # Smoke test for a built API image (used by CI)
├── monitoring/
│   ├── prometheus.yml        # Prometheus scrape configuration
│   ├── alerts.yml            # Alert rules
│   └── grafana/              # Provisioned data source and dashboard
├── .github/workflows/
│   └── ci.yml                # Ruff + Pytest, Docker image build and smoke test
├── Dockerfile                # Multi-stage python:3.12-slim production image
├── docker-compose.yml        # api + prometheus + grafana stack
├── requirements-serving.txt  # Pinned API runtime dependencies (used by Dockerfile and CI)
├── requirements.txt          # Full environment: serving + training + dev tools
└── README.md
```

## 3. Setup & Training Pipeline

### 3.1 Local Environment

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3.2 Dataset Preparation

Extract the NEU Surface Defect dataset under `data/NEU-DET/` (configurable in `configs/config.yaml`). `src/dataset.py` automatically detects standard `ImageFolder` layouts (`data/NEU-DET/<class_name>/*.jpg`), nested NEU-DET directories, and flat NEU-CLS filename prefixes (`Cr_`, `In_`, `Pa_`, `PS_`, `RS_`, `Sc_`).

Static quantization calibrates on training images and then compares the INT8 and FP32 predictions on the validation split. If the data is missing, or fewer than 95% of predictions agree, `src.export_onnx` exits with an error and leaves any existing INT8 model untouched.

For end-to-end smoke testing without downloading the dataset, pass the `--synthetic` flag.

### 3.3 Train, Export to ONNX & Benchmark

```bash
# 1) PyTorch fine-tuning -> models/best.pt
python -m src.train --config configs/config.yaml

# 2) ONNX FP32 export & INT8 quantization (static QDQ recommended for CNNs, or dynamic)
python -m src.export_onnx --config configs/config.yaml --mode static

# 3) PyTorch FP32 vs ONNX FP32 vs ONNX INT8 benchmark
python -m src.benchmark --config configs/config.yaml --runs 200
```

## 4. Single-Command Production Deployment (`docker-compose`)

```bash
cp .env.example .env    # then set API_KEYS and GRAFANA_ADMIN_PASSWORD
docker compose up --build -d
```

Grafana applies the password only when its volume is first created. With an existing volume, change it with `docker compose exec grafana grafana cli admin reset-admin-password <new-password>`.

Available endpoints and dashboards:
- **FastAPI Serving & Swagger UI:** http://localhost:8000/docs
- **Readiness:** http://localhost:8000/readyz (`503` until a valid model is loaded; used by the Docker healthcheck)
- **Liveness:** http://localhost:8000/livez
- **Status Details:** http://localhost:8000/health (always `200`)
- **Prometheus Metrics:** http://localhost:8000/metrics
- **Prometheus UI:** http://localhost:9090 (local machine only)
- **Grafana UI:** http://localhost:3000 (local machine only, user `admin`), with the provisioned **Defect Vision Serving** dashboard

Alert rules in `monitoring/alerts.yml` cover an unreachable API, a missing model, a 5xx rate above 5%, and p95 latency above 500 ms. They show up in Prometheus and on the dashboard; no Alertmanager is configured, so nothing is sent by email or chat yet.

The trained models are not part of the repository. Place `model_int8.onnx` (or `model_fp32.onnx`) in `models/` first (see section 3.3); otherwise the API container reports `unhealthy`.

### Authentication and Rate Limiting

`POST /predict` expects one of the keys from `API_KEYS` in the `X-API-Key` header and answers `401` otherwise, before reading the upload. Compose refuses to start without keys. When the app runs without `API_KEYS`, for example in local development, `/predict` is open and a warning is logged.

- Give each client its own key. To revoke or rotate one, edit `API_KEYS` and run `docker compose up -d api`.
- Each key may send `RATE_LIMIT_PER_MINUTE` requests (default 300, `0` disables the limit) with bursts of up to `RATE_LIMIT_BURST` (default 30). Beyond that the API answers `429` with `Retry-After`. Without keys the limit applies per IP address.
- Counters are kept in memory per process, so several workers or replicas each apply the limit separately.
- `/`, `/docs`, `/health`, `/livez`, `/readyz`, and `/metrics` need no key. When exposing the service to the internet, put it behind a reverse proxy that terminates TLS (keys are sent in plain text otherwise) and publishes only the paths clients need.

### Serving Limits

| Environment variable | Default | Response when exceeded |
| --- | ---: | --- |
| `MAX_REQUEST_BYTES` | 10485760 (10 MiB) | `413` |
| `MAX_IMAGE_PIXELS` | 25000000 (25 MP) | `413` |
| `MAX_CONCURRENT_PREDICTIONS` | 2 | request is queued |
| `MAX_QUEUED_PREDICTIONS` | 32 | `503` with `Retry-After` |

Images are decoded only as JPEG, PNG, BMP, TIFF, or WebP, whatever content type the client declares. Images with more than 8 bits per channel (typical for 12/16-bit industrial cameras) are rejected with `415`; scale them to 8 bits first.

### Sample Inference Request

```bash
curl -X POST "http://localhost:8000/predict?top_k=3" \
  -H "accept: application/json" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@sample_defect.jpg"
```

## 5. Benchmark Results

Measured on CPU (`batch_size=1`, `224x224`, 20 warmup + 200 timed runs) on the held-out **7-class** test set (6 NEU Surface Defect classes + `non_steel` out-of-domain rejection class, 315 images total, 45 per class).

### Primary Backbone: `resnet18` — 7 Classes (`6 NEU Defects + non_steel`, Static INT8 QDQ)

| Backend | Accuracy (%) | p50 Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 99.37 | 54.35 | 79.80 | 16.9 | 42.72 |
| ONNX Runtime FP32 | 99.37 | 39.18 | 49.54 | 25.8 | 42.64 |
| **ONNX Runtime INT8 (Static QDQ)** | **97.14** | **27.84** | **34.75** | **36.9** | **10.78** |

**Key Takeaways (`resnet18`, 7-class with OOD rejection):**
- **2.18x higher throughput** (`16.9 → 36.9 FPS`) and **1.95x lower p50 latency** (`54.35 → 27.84 ms`) vs PyTorch FP32.
- **3.96x smaller footprint** (`42.72 → 10.78 MB`) with **97.14%** test accuracy including `non_steel` out-of-domain rejection.

### Baseline 6-Class Architecture Comparison (NEU-DET Only)

| Model & Backend | Accuracy (%) | p50 Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `resnet18` — ONNX Runtime INT8 (Static QDQ) | 98.89 | 24.18 | 34.69 | 38.6 | 10.78 |
| `mobilenetv3_large_100` — ONNX Runtime FP32 | 100.00 | 6.76 | 7.70 | 144.6 | 16.05 |
| `mobilenetv3_large_100` — ONNX Runtime INT8 (Selective QDQ) | 77.78 | 10.55 | 15.98 | 83.4 | 8.85 |

> **Engineering Note:** `mobilenetv3_large_100` achieves **144.6 FPS (6.76 ms p50)** at 100% accuracy in ONNX FP32, but its HardSwish + Squeeze-and-Excite blocks degrade under Post-Training INT8 Quantization (PTQ). `resnet18` uses standard `Conv + ReLU` blocks, making it substantially more PTQ-friendly (`97.14%–98.89%` INT8 accuracy, `3.96x` compression, and ~2.2–2.4x faster than PyTorch FP32).

## 6. Live API Evaluation & Verification Report

### 6.1 End-to-End HTTP Serving Evaluation (`model_int8.onnx`)

Latency measured live against `POST http://127.0.0.1:8000/predict` (`ResNet18` Static INT8 QDQ, `CPUExecutionProvider`) over 360 NEU-DET images:

- **ONNX INT8 Model Latency (CPU):** `p50 = 11.18 ms` | `p95 = 14.59 ms` | `mean = 12.24 ms` (~89 FPS)
- **End-to-End HTTP Latency (upload + decode + preprocess + inference + JSON):** `p50 = 26.39 ms` | `p95 = 32.80 ms` | `mean = 27.35 ms`

> **Correction:** An earlier version of this section reported 99.72% accuracy on these 360 images as a held-out result. It was not held out: `src/dataset.py` pools the `train/` and `validation/` folders of the Kaggle archive and re-splits them, so with the default seed 308 of the 360 images fall into this project's own train (258) or validation (50) split. The figures in [section 5](#5-benchmark-results) use the project's test split, which is disjoint from both.

### 6.2 Out-of-Domain Rejection (`non_steel` 7th Class) & Domain-Shift Notes

To prevent the closed-set 6-class classifier from forcing arbitrary non-steel uploads into a defect label, a balanced 7th class (`non_steel`, 300 images: 150 RGB + 150 grayscale samples from CIFAR-10) was added to the training pipeline and serving UI (`GET /`):

- **7-Class Held-Out Test Accuracy:** **99.37%** (ONNX FP32) / **97.14%** (ONNX Static INT8, `10.78 MB`, `27.84 ms` p50, `36.9 FPS`).
- **Live Serving Behavior:** General non-steel images (e.g., landscapes, everyday objects) are classified as `non_steel` (`Non-Steel (Out of Domain)` badge in the web UI, ~12 ms on local CPU).
- **Domain-Shift Observation:** High-contrast grayscale off-angle metal imagery (e.g., bundled ribbed steel rebar) shares strong linear metallic texture features with flat-sheet `scratches`. In production, fixed overhead line-scan cameras constrain the input domain; for open-upload scenarios, expanding `non_steel` with industrial off-angle metal negatives further hardens rejection.

### 6.3 Automated Testing & Code Quality (CI)

All automated checks run via GitHub Actions (`.github/workflows/ci.yml`) on every push and pull request:

- **Linting (`ruff check .`):** 0 errors
- **Unit & Integration Tests (`python -m pytest -v`):** **86 / 86 passed**
  - `tests/test_inference.py` (6 tests): RGB/Grayscale/RGBA preprocessing shapes & dtypes, ImageNet normalization accuracy, numerically stable softmax, real ONNX Runtime 6-class session execution.
  - `tests/test_api.py` (7 tests): `GET /` interactive QA dashboard, `GET /health` (healthy & degraded modes), `POST /predict` (valid image, HTTP 415 invalid media type, HTTP 400 corrupted image, HTTP 503 missing model), and `GET /metrics` Prometheus counters/histograms.
  - `tests/test_limits.py` (26 tests): request size (incl. chunked) and pixel limits, decoder allowlist, high bit-depth rejection, load shedding with a responsive event loop, and `/livez` / `/readyz` with missing, corrupted, or mismatched models.
  - `tests/test_access.py` (21 tests): API keys, per-client rate limits, rejection before the upload is read.
  - `tests/test_dataset.py` (20 tests): folder layouts, disjoint and stratified splits, training/serving preprocessing parity.
  - `tests/test_export.py` (6 tests): INT8 export, calibration data separation, rejection on missing data or low agreement.
- **Docker image:** built and smoke-tested with and without a model; Compose, Prometheus, and alert configuration are validated.

```bash
ruff check .
python -m pytest -v
```
