"""FastAPI production serving application with Prometheus instrumentation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import os
from typing import BinaryIO

from anyio import CapacityLimiter, to_thread
from fastapi import FastAPI, File, HTTPException, Query, Request, Security, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader
from PIL import Image, UnidentifiedImageError
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from app.access import API_KEY_HEADER, AccessControlMiddleware, AccessPolicy
from app.inference import InferenceResult, ONNXDefectClassifier, UnsupportedBitDepthError
from app.limits import RequestSizeLimitMiddleware, ServingLimits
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
CONFIDENCE_HISTOGRAM = Histogram(
    "defect_prediction_confidence",
    "Top-1 probability of each prediction.",
    buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
MODEL_READY_GAUGE = Gauge(
    "defect_model_ready",
    "1 when a validated model is loaded, 0 when the API is serving in degraded mode.",
)
HTTP_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/tiff",
    "image/webp",
    "application/octet-stream",
}
# Decoders Pillow may use, whatever the declared content type. Without this list Pillow
# probes every bundled parser (PSD, FITS, ...), exposing far more attack surface.
ALLOWED_IMAGE_FORMATS = ("JPEG", "PNG", "BMP", "TIFF", "WEBP")

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Surface Defect QA Dashboard</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --panel-2: #1c232d; --border: #2a3340;
    --text: #e6edf3; --muted: #8b98a8; --accent: #f0a500; --accent-2: #ffbf3c;
    --ok: #2ea043; --bad: #da3633; --bar: #3b82f6;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  header { display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding: 16px 28px; border-bottom: 1px solid var(--border); background: var(--panel); flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo { width: 34px; height: 34px; border-radius: 8px;
    background: repeating-linear-gradient(45deg, var(--accent) 0 6px, #1b1b1b 6px 12px); }
  .brand h1 { font-size: 18px; margin: 0; letter-spacing: .3px; }
  .brand p { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
  .status-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 13px; }
  .pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--panel-2); font-weight: 600; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); }
  .pill.healthy .dot { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .pill.degraded .dot { background: var(--bad); box-shadow: 0 0 8px var(--bad); }
  .meta { color: var(--muted); font-family: ui-monospace, Consolas, monospace; font-size: 12px; }
  .links a { color: var(--accent-2); text-decoration: none; margin-left: 10px; font-size: 13px; }
  .links a:hover { text-decoration: underline; }
  main { display: grid; grid-template-columns: minmax(300px, 1fr) minmax(300px, 1fr); gap: 20px;
    padding: 24px 28px; max-width: 1200px; margin: 0 auto; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
  .card h2 { margin: 0 0 14px; font-size: 13px; text-transform: uppercase; letter-spacing: 1.2px; color: var(--muted); }
  #dropzone { position: relative; border: 2px dashed var(--border); border-radius: 10px; min-height: 300px;
    display: flex; align-items: center; justify-content: center; text-align: center; cursor: pointer;
    background: var(--panel-2); transition: border-color .15s, background .15s; overflow: hidden; }
  #dropzone:hover, #dropzone.dragover { border-color: var(--accent); background: #222a35; }
  #dropzone img { max-width: 100%; max-height: 360px; display: none; image-rendering: auto; }
  #dropzone.has-image img { display: block; }
  #dropzone.has-image .hint { display: none; }
  .hint { color: var(--muted); font-size: 14px; line-height: 1.6; padding: 16px; }
  .hint strong { color: var(--text); }
  .file-name { margin-top: 10px; font-size: 12px; color: var(--muted); min-height: 16px;
    font-family: ui-monospace, Consolas, monospace; word-break: break-all; }
  .actions { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
  button { font: inherit; font-weight: 600; border-radius: 8px; padding: 11px 18px; cursor: pointer;
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text); transition: filter .15s, opacity .15s; }
  button:hover:not(:disabled) { filter: brightness(1.2); }
  button:disabled { opacity: .45; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #111; flex: 1; }
  .result-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .badge { display: inline-block; padding: 8px 16px; border-radius: 8px; font-size: 18px; font-weight: 700;
    background: rgba(240,165,0,.12); color: var(--accent-2); border: 1px solid rgba(240,165,0,.45); letter-spacing: .3px; }
  .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 16px 0 20px; }
  .stat { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .stat .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }
  .stat .value { font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
  .bars { display: flex; flex-direction: column; gap: 10px; }
  .bar-row { display: grid; grid-template-columns: 130px 1fr 64px; align-items: center; gap: 10px; font-size: 13px; }
  .bar-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bar-track { height: 12px; background: var(--panel-2); border-radius: 6px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; width: 0; background: var(--bar); border-radius: 6px; transition: width .5s ease; }
  .bar-row.top .bar-fill { background: var(--accent); }
  .bar-row.top .bar-name { color: var(--accent-2); font-weight: 700; }
  .bar-pct { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); }
  .empty { color: var(--muted); font-size: 14px; padding: 40px 0; text-align: center; }
  .api-key { display: none; margin-top: 12px; }
  .api-key label { display: block; margin-bottom: 4px; color: var(--muted); font-size: 13px; }
  .api-key input { width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); font: inherit; }
  .error { margin-top: 12px; padding: 10px 12px; border-radius: 8px; background: rgba(218,54,51,.12);
    border: 1px solid rgba(218,54,51,.5); color: #ff9b97; font-size: 13px; display: none; }
  .spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid #111; border-top-color: transparent;
    border-radius: 50%; animation: spin .8s linear infinite; vertical-align: -2px; margin-right: 8px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  footer { text-align: center; color: var(--muted); font-size: 12px; padding: 10px 0 24px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo" aria-hidden="true"></div>
    <div>
      <h1>Steel Surface Defect Inspection</h1>
      <p>NEU-DET classifier &middot; ONNX Runtime</p>
    </div>
  </div>
  <div class="status-row">
    <span id="statusPill" class="pill"><span class="dot"></span><span id="statusText">Checking...</span></span>
    <span id="modelMeta" class="meta">model: &ndash;</span>
    <span id="providerMeta" class="meta">provider: &ndash;</span>
    <span class="links"><a href="/docs" target="_blank" rel="noopener">API Docs</a><a href="/metrics" target="_blank" rel="noopener">Metrics</a></span>
  </div>
</header>

<main>
  <section class="card">
    <h2>Surface Image</h2>
    <div id="dropzone" tabindex="0" role="button" aria-label="Upload a surface image">
      <img id="preview" alt="Uploaded surface preview">
      <div class="hint"><strong>Drag &amp; drop</strong> a steel surface image here<br>or <strong>click to browse</strong><br><small>JPEG, PNG, BMP, TIFF, WEBP</small></div>
    </div>
    <input id="fileInput" type="file" accept="image/*" hidden>
    <div id="fileName" class="file-name"></div>
    <div id="apiKeyRow" class="api-key">
      <label for="apiKey">API key</label>
      <input id="apiKey" type="password" autocomplete="off" placeholder="Required for inspection">
    </div>
    <div class="actions">
      <button id="inspectBtn" class="primary" disabled>Inspect Surface</button>
      <button id="sampleBtn" type="button">Load Sample</button>
      <button id="clearBtn" type="button" disabled>Clear</button>
    </div>
    <div id="errorBox" class="error"></div>
  </section>

  <section class="card">
    <div class="result-head">
      <h2>Inspection Result</h2>
      <span id="classBadge" class="badge" style="display:none"></span>
    </div>
    <div class="stats">
      <div class="stat"><div class="label">Confidence</div><div id="confVal" class="value">&ndash;</div></div>
      <div class="stat"><div class="label">Latency</div><div id="latVal" class="value">&ndash;</div></div>
      <div class="stat"><div class="label">Throughput</div><div id="fpsVal" class="value">&ndash;</div></div>
    </div>
    <h2>Class Probabilities</h2>
    <div id="bars" class="bars"><div class="empty">Upload an image and run an inspection to see results.</div></div>
  </section>
</main>
<footer>Industrial QA Dashboard &middot; Served by FastAPI</footer>

<script>
(function () {
  "use strict";
  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("fileInput");
  var preview = document.getElementById("preview");
  var fileNameEl = document.getElementById("fileName");
  var inspectBtn = document.getElementById("inspectBtn");
  var sampleBtn = document.getElementById("sampleBtn");
  var clearBtn = document.getElementById("clearBtn");
  var errorBox = document.getElementById("errorBox");
  var badge = document.getElementById("classBadge");
  var confVal = document.getElementById("confVal");
  var latVal = document.getElementById("latVal");
  var fpsVal = document.getElementById("fpsVal");
  var bars = document.getElementById("bars");
  var apiKeyRow = document.getElementById("apiKeyRow");
  var apiKeyInput = document.getElementById("apiKey");
  var currentFile = null;
  var previewUrl = null;

  function showError(msg) { errorBox.textContent = msg; errorBox.style.display = msg ? "block" : "none"; }

  function prettyName(name) {
    return String(name).replace(/[_-]+/g, " ").replace(/\b\w/g, function (c) { return c.toUpperCase(); });
  }

  function setFile(file) {
    if (!file) { return; }
    if (file.type && file.type.indexOf("image/") !== 0) { showError("Please select an image file."); return; }
    showError("");
    currentFile = file;
    if (previewUrl) { URL.revokeObjectURL(previewUrl); }
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    dropzone.classList.add("has-image");
    fileNameEl.textContent = file.name + " (" + (file.size / 1024).toFixed(1) + " KB)";
    inspectBtn.disabled = false;
    clearBtn.disabled = false;
  }

  function resetResults() {
    badge.style.display = "none";
    badge.textContent = "";
    confVal.textContent = latVal.textContent = fpsVal.textContent = "\u2013";
    bars.innerHTML = '<div class="empty">Upload an image and run an inspection to see results.</div>';
  }

  function clearAll() {
    currentFile = null;
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
    preview.removeAttribute("src");
    dropzone.classList.remove("has-image");
    fileInput.value = "";
    fileNameEl.textContent = "";
    inspectBtn.disabled = true;
    clearBtn.disabled = true;
    showError("");
    resetResults();
  }

  function renderBars(probabilities, predicted) {
    var entries = Object.keys(probabilities).map(function (k) { return [k, probabilities[k]]; });
    entries.sort(function (a, b) { return b[1] - a[1]; });
    bars.innerHTML = "";
    entries.forEach(function (entry) {
      var row = document.createElement("div");
      row.className = "bar-row" + (entry[0] === predicted ? " top" : "");
      var name = document.createElement("div");
      name.className = "bar-name";
      name.textContent = prettyName(entry[0]);
      name.title = entry[0];
      var track = document.createElement("div");
      track.className = "bar-track";
      var fill = document.createElement("div");
      fill.className = "bar-fill";
      track.appendChild(fill);
      var pct = document.createElement("div");
      pct.className = "bar-pct";
      pct.textContent = (entry[1] * 100).toFixed(2) + "%";
      row.appendChild(name); row.appendChild(track); row.appendChild(pct);
      bars.appendChild(row);
      requestAnimationFrame(function () { fill.style.width = Math.max(0, Math.min(100, entry[1] * 100)) + "%"; });
    });
  }

  function inspect() {
    if (!currentFile) { return; }
    showError("");
    inspectBtn.disabled = true;
    inspectBtn.innerHTML = '<span class="spinner"></span>Inspecting...';
    var form = new FormData();
    form.append("file", currentFile, currentFile.name);
    var headers = {};
    if (apiKeyInput.value.trim()) { headers["X-API-Key"] = apiKeyInput.value.trim(); }
    fetch("/predict?top_k=7", { method: "POST", body: form, headers: headers })
      .then(function (res) {
        return res.json().catch(function () { return {}; }).then(function (body) {
          if (!res.ok) { throw new Error(body.detail ? String(body.detail) : "Request failed with HTTP " + res.status); }
          return body;
        });
      })
      .then(function (data) {
        badge.textContent = data.predicted_class === "non_steel"
          ? "Non-Steel (Out of Domain)"
          : prettyName(data.predicted_class);
        badge.style.display = "inline-block";
        confVal.textContent = (data.confidence * 100).toFixed(2) + "%";
        var ms = Number(data.inference_time_ms);
        latVal.textContent = ms.toFixed(2) + " ms";
        fpsVal.textContent = ms > 0 ? (1000 / ms).toFixed(1) + " FPS" : "\u2013";
        renderBars(data.probabilities || {}, data.predicted_class);
      })
      .catch(function (err) { resetResults(); showError("Inspection failed: " + err.message); })
      .then(function () {
        inspectBtn.textContent = "Inspect Surface";
        inspectBtn.disabled = !currentFile;
      });
  }

  function makeSample() {
    // Procedurally generate a grayscale steel-like texture with a scratch defect.
    var size = 200;
    var canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    var ctx = canvas.getContext("2d");
    var img = ctx.createImageData(size, size);
    for (var y = 0; y < size; y++) {
      for (var x = 0; x < size; x++) {
        var v = 128 + 18 * Math.sin(y * 0.35) + (Math.random() - 0.5) * 40;
        var i = (y * size + x) * 4;
        img.data[i] = img.data[i + 1] = img.data[i + 2] = Math.max(0, Math.min(255, v));
        img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    ctx.strokeStyle = "rgba(235,235,235,0.85)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(30, 40);
    ctx.bezierCurveTo(80, 70, 120, 120, 175, 165);
    ctx.stroke();
    canvas.toBlob(function (blob) {
      if (!blob) { showError("Could not generate sample image."); return; }
      setFile(new File([blob], "sample_surface.png", { type: "image/png" }));
      resetResults();
    }, "image/png");
  }

  function loadHealth() {
    var pill = document.getElementById("statusPill");
    var text = document.getElementById("statusText");
    var modelMeta = document.getElementById("modelMeta");
    var providerMeta = document.getElementById("providerMeta");
    fetch("/health")
      .then(function (res) { if (!res.ok) { throw new Error("HTTP " + res.status); } return res.json(); })
      .then(function (h) {
        apiKeyRow.style.display = h.auth_required ? "block" : "none";
        var healthy = h.status === "healthy";
        pill.className = "pill " + (healthy ? "healthy" : "degraded");
        text.textContent = healthy ? "Healthy" : "Degraded";
        var file = h.model_path ? String(h.model_path).split(/[\\/]/).pop() : "not loaded";
        modelMeta.textContent = "model: " + file;
        modelMeta.title = h.model_path || "";
        var providers = h.runtime_providers || [];
        providerMeta.textContent = "provider: " + (providers.indexOf("CPUExecutionProvider") >= 0
          ? "CPUExecutionProvider" : (providers[0] || "none"));
      })
      .catch(function () {
        pill.className = "pill degraded";
        text.textContent = "Degraded";
        modelMeta.textContent = "model: unavailable";
        providerMeta.textContent = "provider: unavailable";
      });
  }

  dropzone.addEventListener("click", function () { fileInput.click(); });
  dropzone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener("change", function () { setFile(fileInput.files[0]); resetResults(); });
  ["dragenter", "dragover"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) { e.preventDefault(); dropzone.classList.add("dragover"); });
  });
  ["dragleave", "drop"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) { e.preventDefault(); dropzone.classList.remove("dragover"); });
  });
  dropzone.addEventListener("drop", function (e) {
    if (e.dataTransfer && e.dataTransfer.files.length) { setFile(e.dataTransfer.files[0]); resetResults(); }
  });
  inspectBtn.addEventListener("click", inspect);
  sampleBtn.addEventListener("click", makeSample);
  clearBtn.addEventListener("click", clearAll);

  loadHealth();
  setInterval(loadHealth, 15000);
})();
</script>
</body>
</html>
"""


def _get_classifier(request: Request) -> ONNXDefectClassifier | None:
    return getattr(request.app.state, "classifier", None)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize ONNX Runtime classifier on startup if not pre-injected."""
    if not hasattr(application.state, "classifier") or application.state.classifier is None:
        config_path = os.getenv("CONFIG_PATH", "configs/config.yaml")
        model_override = os.getenv("MODEL_PATH")
        try:
            application.state.classifier = ONNXDefectClassifier.from_config(
                config_path=config_path,
                model_path_override=model_override,
            )
        except Exception:
            # Stay up but not ready: /readyz and /predict return 503 until this is fixed.
            logger.exception("Failed to load the inference model; serving in degraded mode.")
    clf = application.state.classifier
    MODEL_READY_GAUGE.set(1 if clf is not None and clf.is_loaded else 0)
    limits: ServingLimits = application.state.limits
    application.state.predict_limiter = CapacityLimiter(limits.max_concurrent_predictions)
    yield


def _is_ready(request: Request) -> bool:
    clf = _get_classifier(request)
    return clf is not None and clf.is_loaded


def _decode_and_predict(
    clf: ONNXDefectClassifier, stream: BinaryIO, top_k: int, max_pixels: int
) -> InferenceResult:
    """Decode an uploaded image and classify it. CPU-bound: must run in a worker thread."""
    try:
        img = Image.open(stream, formats=ALLOWED_IMAGE_FORMATS)
        # Image.open only parses the header; check dimensions before decoding any pixels.
        if img.width * img.height > max_pixels:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Image is {img.width}x{img.height}; the limit is {max_pixels} pixels.",
            )
        img.load()
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image exceeds the limit of {max_pixels} pixels.",
        ) from exc
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Not a readable image. Supported formats: {', '.join(ALLOWED_IMAGE_FORMATS)}.",
        ) from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted image file: {exc}",
        ) from exc
    try:
        return clf.predict(img, top_k=top_k)
    except UnsupportedBitDepthError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        ) from exc


def create_app(classifier: ONNXDefectClassifier | None = None) -> FastAPI:
    """Application factory enabling clean dependency injection in tests."""
    application = FastAPI(
        title="NEU Surface Defect Vision Serving API",
        description="High-performance ONNX Runtime inference API for industrial steel surface defect classification.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.classifier = classifier
    limits = ServingLimits.from_env()
    application.state.limits = limits

    access = AccessPolicy.from_env()
    if not access.auth_required:
        logger.warning("API_KEYS is not set: /predict accepts unauthenticated requests.")

    # The last middleware added runs first: metrics (so rejections are counted), then access
    # control, then the size limit.
    application.add_middleware(RequestSizeLimitMiddleware, max_bytes=limits.max_request_bytes)
    application.add_middleware(AccessControlMiddleware, policy=access)
    Instrumentator(
        should_group_status_codes=False,
        should_ignore_untemplated=True,
        excluded_handlers=["/metrics"],
    ).instrument(application, latency_lowr_buckets=HTTP_LATENCY_BUCKETS).expose(application, endpoint="/metrics", include_in_schema=True)

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        """Descriptive status for humans and the dashboard. Always 200; probe /readyz instead."""
        clf = _get_classifier(request)
        loaded = _is_ready(request)
        return HealthResponse(
            status="healthy" if loaded else "degraded",
            model_loaded=loaded,
            model_path=str(clf.model_path) if clf is not None else None,
            runtime_providers=clf.active_providers if clf is not None else [],
            classes=clf.classes if clf is not None else [],
            auth_required=access.auth_required,
        )

    @application.get("/livez", tags=["System"])
    async def livez() -> dict[str, str]:
        """Liveness: the process is up and its event loop responds."""
        return {"status": "alive"}

    @application.get(
        "/readyz", tags=["System"], responses={503: {"description": "No usable model loaded."}}
    )
    async def readyz(request: Request) -> JSONResponse:
        """Readiness: 200 only when a validated model can serve predictions."""
        if _is_ready(request):
            return JSONResponse({"status": "ready"})
        return JSONResponse(
            {"status": "not_ready"}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["Inference"],
        # Documents the header in OpenAPI only; AccessControlMiddleware enforces it.
        dependencies=[Security(APIKeyHeader(name=API_KEY_HEADER, auto_error=False))],
        responses={
            401: {"description": "Missing or invalid API key."},
            429: {"description": "Rate limit exceeded."},
        },
    )
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Steel surface image file (JPEG/PNG/BMP)."),
        top_k: int = Query(default=3, ge=1, le=7, description="Number of top classes to return."),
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

        if not file.size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        # Decode and inference run off the event loop. The limiter bounds how many decoded
        # images are in memory at once; beyond the queue limit, shed load.
        limiter: CapacityLimiter = request.app.state.predict_limiter
        if limiter.statistics().tasks_waiting >= limits.max_queued_predictions:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server is at capacity. Retry shortly.",
                headers={"Retry-After": "1"},
            )
        result = await to_thread.run_sync(
            _decode_and_predict, clf, file.file, top_k, limits.max_image_pixels, limiter=limiter
        )

        PREDICTIONS_COUNTER.labels(predicted_class=result.predicted_class).inc()
        CONFIDENCE_HISTOGRAM.observe(result.confidence)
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
