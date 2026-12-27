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
│   ├── inference.py          # ONNX Runtime session management and Pillow/NumPy preprocessing
│   └── schemas.py            # Pydantic v2 request/response schemas
├── tests/
│   ├── test_inference.py     # ONNX output shape & preprocessing unit tests
│   └── test_api.py           # /health, /predict, /metrics integration tests
├── monitoring/
│   └── prometheus.yml        # Prometheus scrape configuration
├── .github/workflows/
│   └── ci.yml                # Automated Ruff lint + Pytest CI pipeline
├── Dockerfile                # Multi-stage python:3.10-slim production image
├── docker-compose.yml        # api + prometheus + grafana stack
├── requirements.txt          # Pinned dependencies
└── README.md
```

## 3. Setup & Training Pipeline

### 3.1 Local Environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3.2 Dataset Preparation

Extract the NEU Surface Defect dataset under `data/NEU-DET/` (configurable in `configs/config.yaml`). `src/dataset.py` automatically detects standard `ImageFolder` layouts (`data/NEU-DET/<class_name>/*.jpg`), nested NEU-DET directories, and flat NEU-CLS filename prefixes (`Cr_`, `In_`, `Pa_`, `PS_`, `RS_`, `Sc_`).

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
docker-compose up --build -d
```

Available endpoints and dashboards:
- **FastAPI Serving & Swagger UI:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **Prometheus Metrics:** http://localhost:8000/metrics
- **Prometheus UI:** http://localhost:9090
- **Grafana UI:** http://localhost:3000 (`admin` / `admin`)

### Sample Inference Request

```bash
curl -X POST "http://localhost:8000/predict?top_k=3" \
  -H "accept: application/json" \
  -F "file=@sample_defect.jpg"
```

## 5. Benchmark Results

Measured on CPU (`batch_size=1`, `224x224`, 20 warmup + 200 timed runs) on the held-out NEU Surface Defect test set (270 images, 45 per class).

### Primary Backbone: `resnet18` (Static INT8 QDQ)

| Backend | Accuracy (%) | p50 Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 100.00 | 56.00 | 83.25 | 16.1 | 42.72 |
| ONNX Runtime FP32 | 100.00 | 32.89 | 51.02 | 28.0 | 42.64 |
| **ONNX Runtime INT8 (Static QDQ)** | **98.89** | **24.18** | **34.69** | **38.6** | **10.78** |

**Key Takeaways (`resnet18`):**
- **2.40x higher throughput** (`16.1 → 38.6 FPS`) and **2.32x lower p50 latency** (`56.00 → 24.18 ms`) vs PyTorch FP32.
- **3.96x smaller footprint** (`42.72 → 10.78 MB`) with only a **1.11%** accuracy trade-off (`99.0%` FP32–INT8 calibration agreement).

### Architecture Comparison: `mobilenetv3_large_100`

| Backend | Accuracy (%) | p50 Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 100.00 | 19.63 | 29.36 | 48.7 | 16.24 |
| **ONNX Runtime FP32** | **100.00** | **6.76** | **7.70** | **144.6** | **16.05** |
| ONNX Runtime INT8 (Selective QDQ) | 77.78 | 10.55 | 15.98 | 83.4 | 8.85 |

> **Engineering Note:** `mobilenetv3_large_100` achieves **144.6 FPS (6.76 ms p50)** at 100% accuracy in ONNX FP32, but its HardSwish + Squeeze-and-Excite blocks degrade under Post-Training INT8 Quantization (PTQ). `resnet18` uses standard `Conv + ReLU` blocks, making it substantially more PTQ-friendly (`98.89%` INT8 accuracy, `3.96x` compression, and faster than FP32).

## 6. Testing & Code Quality

```bash
ruff check .
python -m pytest -v
```
