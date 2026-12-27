#!/usr/bin/env bash
# Smoke-test a built API image: not ready without a model, serves a prediction with one.
# Usage, from the repository root with requirements.txt installed:
#   scripts/smoke_test_image.sh <image>
set -euo pipefail

image="${1:?usage: $0 <image>}"
port="${SMOKE_PORT:-18000}"
base="http://127.0.0.1:${port}"
name="defect-vision-smoke-$$"
workdir="$(mktemp -d)"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$workdir"' EXIT

fail() {
    echo "FAIL: $1" >&2
    docker logs "$name" >&2 || true
    exit 1
}

start() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker run -d --name "$name" -p "127.0.0.1:${port}:8000" "$@" "$image" >/dev/null
    for _ in $(seq 60); do
        curl -fsS "$base/livez" >/dev/null 2>&1 && return
        sleep 0.5
    done
    fail "API did not start"
}

status() { curl -sS -o /dev/null -w '%{http_code}' "$@"; }

expect() {
    [[ "$2" == "$3" ]] || fail "$1: expected $2, got $3"
    echo "ok: $1 -> $3"
}

# Run the image's own HEALTHCHECK command instead of waiting for Docker's 30s interval.
healthcheck() {
    local cmd
    cmd="$(docker inspect -f '{{index .Config.Healthcheck.Test 1}}' "$image")"
    if docker exec "$name" sh -c "$cmd" >/dev/null 2>&1; then echo pass; else echo fail; fi
}

start
expect "user is not root" "appuser" "$(docker exec "$name" id -un)"
expect "/readyz without model" 503 "$(status "$base/readyz")"
expect "healthcheck without model" fail "$(healthcheck)"

"${PYTHON:-python3}" - "$workdir" <<'PY'
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, ".")
from tests.test_inference import build_dummy_onnx_model

out = Path(sys.argv[1])
build_dummy_onnx_model(out / "model_int8.onnx")
Image.new("RGB", (200, 200), (120, 140, 160)).save(out / "sample.png")
PY
# The container user must be able to read the mounted model.
chmod 755 "$workdir"
chmod 644 "$workdir"/*

start -v "$workdir:/app/models:ro"
expect "/readyz with model" 200 "$(status "$base/readyz")"
expect "healthcheck with model" pass "$(healthcheck)"
expect "/predict" 200 "$(status -F "file=@$workdir/sample.png;type=image/png" "$base/predict")"
echo "Smoke test passed."
