#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src"

echo "=== [1/3] Running all unit & equivalence tests ==="
python3 -m pytest -v "${ROOT_DIR}/tests"

echo "=== [2/3] Running Experiment 1: Bounded-RAM KV Borrowing ==="
python3 -m borrow_fed.exp1_kv_borrow.benchmark --out-dir "${ROOT_DIR}/results"

echo "=== [3/3] Running Experiment 2: Sub-RAM Hybrid Serial-Parallel PP ==="
python3 -m borrow_fed.exp2_hybrid_pp.benchmark --out-dir "${ROOT_DIR}/results"

echo "Done! Reports saved under ${ROOT_DIR}/results/"
