"""Benchmark PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from src import DEFAULT_CONFIG_PATH, load_config
from src.dataset import create_dataloaders
from src.export_onnx import load_pytorch_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkResult:
    """Aggregated performance and quality metrics for a model runtime."""

    backend: str
    accuracy_pct: float
    p50_latency_ms: float
    p95_latency_ms: float
    fps: float
    size_mb: float


def _file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def _compute_latency_metrics(latencies_ms: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean_ms = float(np.mean(arr))
    fps = 1000.0 / max(mean_ms, 1e-6)
    return p50, p95, fps


@torch.no_grad()
def benchmark_pytorch(
    checkpoint_path: Path,
    config: dict[str, Any],
    test_loader: DataLoader[tuple[torch.Tensor, int]],
    warmup_runs: int,
    num_runs: int,
) -> BenchmarkResult:
    """Benchmark PyTorch FP32 inference on CPU."""
    model, image_size = load_pytorch_model(checkpoint_path, config)
    model.eval()

    correct = 0
    total = 0
    for images, labels in test_loader:
        preds = model(images).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)
    accuracy_pct = 100.0 * correct / max(total, 1)

    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    for _ in range(warmup_runs):
        _ = model(dummy)

    latencies_ms: list[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = model(dummy)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50, p95, fps = _compute_latency_metrics(latencies_ms)
    return BenchmarkResult(
        backend="PyTorch FP32",
        accuracy_pct=accuracy_pct,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        fps=fps,
        size_mb=_file_size_mb(checkpoint_path),
    )


def benchmark_onnx(
    model_path: Path,
    label: str,
    image_size: int,
    test_loader: DataLoader[tuple[torch.Tensor, int]],
    warmup_runs: int,
    num_runs: int,
) -> BenchmarkResult:
    """Benchmark an ONNX Runtime model on CPU."""
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    correct = 0
    total = 0
    for images, labels in test_loader:
        logits = session.run([output_name], {input_name: images.numpy().astype(np.float32)})[0]
        preds = np.argmax(logits, axis=1)
        correct += int(np.sum(preds == labels.numpy()))
        total += labels.size(0)
    accuracy_pct = 100.0 * correct / max(total, 1)

    dummy = np.random.default_rng(42).standard_normal((1, 3, image_size, image_size), dtype=np.float32)
    for _ in range(warmup_runs):
        _ = session.run([output_name], {input_name: dummy})

    latencies_ms: list[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = session.run([output_name], {input_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50, p95, fps = _compute_latency_metrics(latencies_ms)
    return BenchmarkResult(
        backend=label,
        accuracy_pct=accuracy_pct,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        fps=fps,
        size_mb=_file_size_mb(model_path),
    )


def format_markdown_table(results: list[BenchmarkResult]) -> str:
    """Render benchmark results as a Markdown comparison table."""
    lines = [
        "| Backend | Accuracy (%) | p50 Latency (ms) | p95 Latency (ms) | Throughput (FPS) | Size (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.backend} | {r.accuracy_pct:.2f} | {r.p50_latency_ms:.2f} | "
            f"{r.p95_latency_ms:.2f} | {r.fps:.1f} | {r.size_mb:.2f} |"
        )
    return "\n".join(lines)


def run_benchmark(
    config: dict[str, Any],
    warmup_runs: int | None = None,
    num_runs: int | None = None,
    synthetic: bool = False,
) -> list[BenchmarkResult]:
    """Run all three runtime benchmarks and return structured results."""
    bench_cfg = config["benchmark"]
    paths = config["paths"]
    image_size = int(config["model"]["image_size"])
    warmup = int(warmup_runs if warmup_runs is not None else bench_cfg["warmup_runs"])
    runs = int(num_runs if num_runs is not None else bench_cfg["num_runs"])

    _, _, test_loader = create_dataloaders(config, synthetic=synthetic)

    results = [
        benchmark_pytorch(
            checkpoint_path=Path(paths["best_checkpoint"]),
            config=config,
            test_loader=test_loader,
            warmup_runs=warmup,
            num_runs=runs,
        ),
        benchmark_onnx(
            model_path=Path(paths["onnx_fp32"]),
            label="ONNX Runtime FP32",
            image_size=image_size,
            test_loader=test_loader,
            warmup_runs=warmup,
            num_runs=runs,
        ),
        benchmark_onnx(
            model_path=Path(paths["onnx_int8"]),
            label="ONNX Runtime INT8",
            image_size=image_size,
            test_loader=test_loader,
            warmup_runs=warmup,
            num_runs=runs,
        ),
    ]
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX FP32 vs ONNX INT8.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=None, help="Measured inference iterations")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic test set")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    results = run_benchmark(
        config=config,
        warmup_runs=args.warmup,
        num_runs=args.runs,
        synthetic=args.synthetic,
    )
    table = format_markdown_table(results)
    print("\n" + table + "\n")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(r) for r in results], indent=2),
            encoding="utf-8",
        )
        logger.info("Saved JSON benchmark report to %s", args.json_out)


if __name__ == "__main__":
    main()
