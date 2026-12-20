"""FastAPI production serving application with Prometheus instrumentation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import io
import logging
import os

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from PIL import Image, UnidentifiedImageError
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from app.inference import ONNXDefectClassifier
from app.schemas import ClassProbability, HealthResponse, PredictionResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PREDICTIONS_COUNTER = Counter(
    "defect_predictions_total",
    "Total number of surface defect predictions by predicted class.",
    ["predicted_class"],
)
INFERENCE_LATENCY_HISTOGRAM = Histogram(
    "defect_inference_duration_seconds",
    "ONNX Runtime model inference duration in seconds.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/tiff",
    "image/webp",
    "application/octet-stream",
}


def _get_classifier(request: Request) -> ONNXDefectClassifier | None:
    return getattr(request.app.state, "classifier", None)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize ONNX Runtime classifier on startup if not pre-injected."""
    if not hasattr(application.state, "classifier") or application.state.classifier is None:
        config_path = os.getenv("CONFIG_PATH", "configs/config.yaml")
        model_override = os.getenv("MODEL_PATH")
        application.state.classifier = ONNXDefectClassifier.from_config(
            config_path=config_path,
            model_path_override=model_override,
        )
    yield


def create_app(classifier: ONNXDefectClassifier | None = None) -> FastAPI:
    """Application factory enabling clean dependency injection in tests."""
    application = FastAPI(
        title="NEU Surface Defect Vision Serving API",
        description="High-performance ONNX Runtime inference API for industrial steel surface defect classification.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.classifier = classifier

    Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=True,
        excluded_handlers=["/metrics"],
    ).instrument(application).expose(application, endpoint="/metrics", include_in_schema=True)

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        clf = _get_classifier(request)
        loaded = clf is not None and clf.is_loaded
        return HealthResponse(
            status="healthy" if loaded else "degraded",
            model_loaded=loaded,
            model_path=str(clf.model_path) if clf is not None else None,
            runtime_providers=clf.active_providers if clf is not None else [],
            classes=clf.classes if clf is not None else [],
        )

    @application.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Steel surface image file (JPEG/PNG/BMP)."),
        top_k: int = Query(default=3, ge=1, le=6, description="Number of top classes to return."),
    ) -> PredictionResponse:
        clf = _get_classifier(request)
        if clf is None or not clf.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference model is not loaded. Export an ONNX model before serving.",
            )

        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported media type '{file.content_type}'. Upload an image file.",
            )

        payload = await file.read()
        if not payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        try:
            with Image.open(io.BytesIO(payload)) as img:
                img.load()
                result = clf.predict(img, top_k=top_k)
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or corrupted image file: {exc}",
            ) from exc

        PREDICTIONS_COUNTER.labels(predicted_class=result.predicted_class).inc()
        INFERENCE_LATENCY_HISTOGRAM.observe(result.inference_time_ms / 1000.0)

        return PredictionResponse(
            predicted_class=result.predicted_class,
            confidence=result.confidence,
            inference_time_ms=round(result.inference_time_ms, 3),
            probabilities=result.probabilities,
            top_k=[
                ClassProbability(class_name=name, probability=prob)
                for name, prob in result.top_k
            ],
        )

    return application


app = create_app()
