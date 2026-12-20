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

Run `python -m src.benchmark` on your target hardware to populate exact numbers (`mobilenetv3_large_100`, `224x224`, CPU `batch_size=1` reference footprint):

| Backend | Accuracy (%) | p50 Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | _TBD (run benchmark)_ | _TBD_ | _TBD_ | _TBD_ | ~16.5 |
| ONNX Runtime FP32 | _TBD (run benchmark)_ | _TBD_ | _TBD_ | _TBD_ | ~16.2 |
| ONNX Runtime INT8 | _TBD (run benchmark)_ | _TBD_ | _TBD_ | _TBD_ | ~4.3 |

## 6. Testing & Code Quality

```bash
ruff check .
python -m pytest -v
```
