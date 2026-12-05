#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?Usage: bash scripts/start_federated_api.sh <MODEL_PATH> [REMOTE_URL] [PORT]}"
REMOTE_URL="${2:-}"
PORT="${3:-8750}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PY="${PYTHON_BIN:-/opt/homebrew/Caskroom/miniforge/base/bin/python3}"

EXTRA_ARGS=()
if [[ -n "${REMOTE_URL}" ]]; then
  EXTRA_ARGS+=(--remote-url "${REMOTE_URL}")
fi
if [[ -n "${BORROW_FED_TELEMETRY_LOG:-}" ]]; then
  EXTRA_ARGS+=(--telemetry-log "${BORROW_FED_TELEMETRY_LOG}")
fi

exec env PYTHONPATH="${REPO_DIR}/src" "${PY}" -u -m borrow_fed.server.openai_gateway \
  --bind 127.0.0.1 \
  --port "${PORT}" \
  --model-path "${MODEL_PATH}" \
  --dtype float16 \
  "${EXTRA_ARGS[@]}"
