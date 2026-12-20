# Edge Vision Serving & Optimization Pipeline (NEU Surface Defect)

Endüstriyel kalite kontrol senaryosu (**NEU Surface Defect — 6 sınıf çelik yüzey kusuru**) için uçtan uca, production-ready görüntü sınıflandırma, model optimizasyonu (**ONNX FP32 + INT8 Quantization**), yüksek performanslı inference serving (**FastAPI + ONNX Runtime**) ve gözlemlenebilirlik (**Prometheus + Grafana**) pipeline'ı.

## 1. Mimari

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

## 2. Proje Yapısı

```text
defect-vision-serving/
├── configs/
│   └── config.yaml           # Model, eğitim, quantization ve serving ayarları
├── src/
│   ├── __init__.py           # YAML config loader
│   ├── dataset.py            # NEU veri yükleme, augmentation ve stratified split
│   ├── train.py              # PyTorch fine-tuning -> models/best.pt
│   ├── export_onnx.py        # best.pt -> model_fp32.onnx -> model_int8.onnx
│   └── benchmark.py          # PyTorch vs ONNX FP32 vs ONNX INT8 karşılaştırması
├── app/
│   ├── __init__.py
│   ├── main.py               # FastAPI (/health, /predict, /metrics)
│   ├── inference.py          # ONNX Runtime session ve Pillow/NumPy preprocessing
│   └── schemas.py            # Pydantic v2 kontratları
├── tests/
│   ├── test_inference.py     # ONNX çıktı şekli & preprocessing unit testleri
│   └── test_api.py           # /health, /predict, /metrics integration testleri
├── monitoring/
│   └── prometheus.yml        # Prometheus scrape konfigürasyonu
├── .github/workflows/
│   └── ci.yml                # Ruff lint + Pytest CI pipeline
├── Dockerfile                # Multi-stage python:3.10-slim production image
├── docker-compose.yml        # api + prometheus + grafana servisleri
├── requirements.txt          # Sürüm sabitli bağımlılıklar
└── README.md
```

## 3. Kurulum ve Eğitim Pipeline'ı

### 3.1 Yerel Ortam Kurulumu

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3.2 Veri Seti Hazırlığı

NEU Surface Defect veri setini `data/NEU-DET/` altına çıkarın (`configs/config.yaml` içinde değiştirilebilir). `src/dataset.py` hem standart `ImageFolder` (`data/NEU-DET/<sinif>/*.jpg`), hem NEU-DET iç içe klasör yapısını hem de klasik `Cr_`, `In_`, `Pa_`, `PS_`, `RS_`, `Sc_` önekli düz klasör yapısını otomatik tanır.

Veri seti olmadan uçtan uca smoke test için `--synthetic` bayrağı kullanılabilir.

### 3.3 Eğitim, ONNX Dönüşümü ve Benchmark

```bash
# 1) PyTorch Fine-Tuning -> models/best.pt
python -m src.train --config configs/config.yaml

# 2) ONNX FP32 & INT8 Quantization (dynamic veya static)
python -m src.export_onnx --config configs/config.yaml --mode dynamic

# 3) PyTorch vs ONNX FP32 vs ONNX INT8 Benchmark
python -m src.benchmark --config configs/config.yaml --runs 200
```

## 4. Tek Komutla Production Deployment (`docker-compose`)

```bash
docker-compose up --build -d
```

Ayağa kalkan servisler:
- **FastAPI Serving & Swagger UI:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **Prometheus Metrics:** http://localhost:8000/metrics
- **Prometheus UI:** http://localhost:9090
- **Grafana UI:** http://localhost:3000 (`admin` / `admin`)

### Örnek Tahmin İsteği

```bash
curl -X POST "http://localhost:8000/predict?top_k=3" \
  -H "accept: application/json" \
  -F "file=@sample_defect.jpg"
```

## 5. Benchmark Sonuç Tablosu

`python -m src.benchmark` çıktısını kendi donanımınızda elde ettikten sonra aşağıdaki tabloyu güncelleyebilirsiniz (`mobilenetv3_large_100`, `224x224`, CPU `batch_size=1` referans değerleri):

| Backend | Accuracy (%) | p50 Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | _TBD (run benchmark)_ | _TBD_ | _TBD_ | _TBD_ | ~16.5 |
| ONNX Runtime FP32 | _TBD (run benchmark)_ | _TBD_ | _TBD_ | _TBD_ | ~16.2 |
| ONNX Runtime INT8 | _TBD (run benchmark)_ | _TBD_ | _TBD_ | _TBD_ | ~4.3 |

## 6. Test ve Kod Kalitesi

```bash
ruff check .
python -m pytest -v
```
