#!/usr/bin/env bash
# Two-machine .local LAN launcher for MOSS-2.local (primary) <-> MacBook-Air.local (edge stage)
# Strictly enforces MacBook Air disk headroom floor (>= 6 GiB free) so its ~10 GiB free SSD is never threatened.
set -euo pipefail

MODE="${1:-help}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src"

MOSS_HOST="${MOSS_HOST:-MOSS-2.local}"
AIR_HOST="${AIR_HOST:-MacBook-Air.local}"
STORE_PORT="${STORE_PORT:-8740}"
STAGE1_PORT="${STAGE1_PORT:-8742}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"

case "$MODE" in
  store-moss)
    echo "[MOSS] Starting Seam A LeasedTensorService on 0.0.0.0:${STORE_PORT} ..."
    exec python3 -m borrow_fed.leased_store_cli \
      --bind 0.0.0.0 \
      --port "${STORE_PORT}" \
      --root "/tmp/borrow-fed-store-moss" \
      --ram-budget-mb 1024 \
      --disk-budget-mb 4096 \
      --min-free-disk-gb 6.0
    ;;
  stage1-air)
    echo "[AIR] Starting Seam B Stage-1 Worker (layers 14..24) on 0.0.0.0:${STAGE1_PORT} ..."
    exec python3 -m borrow_fed.exp2_hybrid_pp.stage_worker \
      --role stage1 \
      --bind 0.0.0.0 \
      --port "${STAGE1_PORT}" \
      --model-path "${MODEL_PATH}" \
      --start-layer 14 \
      --end-layer 24 \
      --is-last \
      --max-resident-layers 6 \
      --lease-url "http://${MOSS_HOST}:${STORE_PORT}"
    ;;
  run-exp1-moss)
    echo "[MOSS] Running Exp 1 against Seam A at http://${MOSS_HOST}:${STORE_PORT} ..."
    exec python3 -m borrow_fed.exp1_kv_borrow.benchmark \
      --model-path "${MODEL_PATH}" \
      --store-url "http://${MOSS_HOST}:${STORE_PORT}" \
      --out-dir "${ROOT_DIR}/results"
    ;;
  run-exp2-moss)
    echo "[MOSS] Running Exp 2 Hybrid PP: Stage 0 on ${MOSS_HOST} -> Stage 1 on http://${AIR_HOST}:${STAGE1_PORT} ..."
    exec python3 -m borrow_fed.exp2_hybrid_pp.benchmark \
      --model-path "${MODEL_PATH}" \
      --stage1-url "http://${AIR_HOST}:${STAGE1_PORT}" \
      --out-dir "${ROOT_DIR}/results"
    ;;
  *)
    cat <<EOF
Usage: $0 <mode>

Modes for 2-machine .local execution (MOSS-2.local <-> MacBook-Air.local):
  1) On MOSS-2.local:      $0 store-moss      # Start Seam A Leased Tensor Store (:8740)
  2) On MacBook-Air.local: $0 stage1-air      # Start Seam B Stage-1 Worker (:8742, layers 14..24)
  3) On MOSS-2.local:      $0 run-exp1-moss   # Run Exp 1 KV Borrowing over LAN store
  4) On MOSS-2.local:      $0 run-exp2-moss   # Run Exp 2 Hybrid PP (MOSS Stage 0 -> Air Stage 1)

Optional env vars: MOSS_HOST, AIR_HOST, STORE_PORT, STAGE1_PORT, MODEL_PATH
EOF
    ;;
esac
