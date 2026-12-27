"""Pydantic v2 request and response schemas for the inference API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Response contract for GET /health."""

    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., examples=["healthy"])
    model_loaded: bool = Field(..., description="Whether an ONNX Runtime session is active.")
    model_path: str | None = Field(default=None, description="Path to the active ONNX model.")
    runtime_providers: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    auth_required: bool = Field(default=False, description="Whether /predict needs an API key.")


class ClassProbability(BaseModel):
    """Single class prediction entry."""

    class_name: str = Field(..., examples=["scratches"])
    probability: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Response contract for POST /predict."""

    predicted_class: str = Field(..., examples=["scratches"])
    confidence: float = Field(..., ge=0.0, le=1.0)
    inference_time_ms: float = Field(..., ge=0.0)
    probabilities: dict[str, float] = Field(
        ..., description="Mapping of all defect class names to predicted probabilities."
    )
    top_k: list[ClassProbability] = Field(
        ..., description="Top-K predicted defect classes sorted by descending probability."
    )
