English | [中文](README_ZH.md)

# Borrow Federated LLM

[![CI](https://github.com/TongLiu678/borrow-federated-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/TongLiu678/borrow-federated-llm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A cross-OS storage-compute federated LLM runtime that combines **Borrow Storage** (fixed-lease content-addressed tensor pools), **`borrow-offload`** (cross-node memory/disk headroom contracts), and **heterogeneous cross-framework execution** (PyTorch MPS/CUDA <-> Pure Apple MLX Metal) to run multi-turn agents and 14B models across fragmented personal or lab machines without exhausting RAM or disk space.

## Architecture Overview

```mermaid
flowchart LR
    Client["OpenAI SDK / Agent Client<br/>(/v1/chat/completions, SSE)"] --> GW["OpenAI Gateway + Coordinator<br/>(Primary Node: PyTorch MPS / MLX)"]
    GW -->|"Seam A: Fixed-Lease KV & Cold Layers<br/>(RAM LRU + Disk Guard, SHA-256)"| Store["LeasedTensorStore<br/>(Async Prefetch + INT8 Streaming)"]
    GW -->|"Seam B: USB-C / LAN Keep-Alive<br/>(Zero-Disk Weight Push / Sampling Pushdown)"| Edge["Edge Node (e.g. 16 GB MacBook Air)<br/>Pure MLX Metal Stage / Decode Worker"]
    Edge -. "Graceful Fallback<br/>on Unplug / Timeout" .-> GW
```

### Core Modules

1. **Seam A ([leased_store.py](src/borrow_fed/leased_store.py))**: Fixed-lease tensor object pool supporting in-process, LAN, and direct USB-C transport (bounded RAM LRU + disk tiering, SHA-256 verification, TTL expiry, and free-disk headroom watermarks).
2. **Experiment 1 ([exp1_kv_borrow/](src/borrow_fed/exp1_kv_borrow/))**: Bounded-RAM multi-turn Agent KV borrowing engine with 6 ablation policies (`evict_recompute`, `local_disk_offload`, `remote_lease_borrow`, `remote_lease_prefetch`, `remote_lease_async_wb`, `remote_lease_async_wb_fp16`).
3. **Experiment 2 ([exp2_hybrid_pp/](src/borrow_fed/exp2_hybrid_pp/) / Seam B)**: Layer-sharded **Qwen2.5 & Qwen3** execution across asymmetric stages (PyTorch MPS <-> zero-PyTorch Pure Apple MLX Metal [mlx_stage_qwen.py](src/borrow_fed/exp2_hybrid_pp/mlx_stage_qwen.py)), terminal sampling pushdown (**31.8x–55.3x** traffic reduction), and sub-RAM cold-layer streaming.
4. **Experiment 3 ([exp3_pd_disagg/](src/borrow_fed/exp3_pd_disagg/))**: Cross-framework Prefill-Decode (PD) disaggregation streaming layer-wise KV caches from a primary prefill node to a Pure MLX decode worker ([mlx_decode_worker.py](src/borrow_fed/exp3_pd_disagg/mlx_decode_worker.py)).
5. **Zero-Disk OpenAI Gateway ([openai_gateway.py](src/borrow_fed/server/openai_gateway.py))**: Streams pre-quantized 4-bit MLX shards (e.g., `Qwen2.5-14B-Instruct-4bit`) directly into an edge node's RAM over USB-C with **0 bytes written to edge disk**, serving standard OpenAI `/v1/chat/completions`, `/v1/models`, and `/v1/health` with automatic single-node fallback.

---

## Verified Dual-Node Benchmarks (`M4 32GB Primary <-> USB-C <-> M4 16GB Edge`)

All benchmarks passed **100% token-for-token exact match verification (`PASS`)**. See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) and `results/figures/` for full plots and methodology.

| Experiment | Model & Topology | Verified Results | Details |
| :--- | :--- | :--- | :--- |
| **Exp 1: Bounded KV Borrow** | `Qwen2.5-1.5B` (M4 MPS <-> Air RAM) | Async bidirectional RAM borrowing reaches **10.19x** speedup at 1024 tokens (`142.1 ms` vs `1447.2 ms`), beating local NVMe (`7.98x`) and mapping the phase transition against 88 Mbps Wi-Fi | [exp1_kv_borrow.md](results/live_moss_air_usbc/exp1_kv_borrow.md) |
| **Exp 2: Cross-Framework PP** | `Qwen2.5-0.5B -> 1.5B -> Qwen3-4B` (PyTorch MPS -> Air MLX) | Sampling pushdown cuts cross-node wire traffic by **31.8x–55.3x**; 1.5B reaches **94.2%** of solo throughput (`17.31 tok/s`); 8 GB `Qwen3-4B` hits `7.85 tok/s` (`1.21x` solo MPS, `2.03x` TTFT) | [exp2_15b_pushdown.md](results/live_moss_air_usbc/exp2_15b_pushdown.md) / [exp2_qwen3_4b_pushdown.md](results/live_moss_air_usbc/exp2_qwen3_4b_pushdown.md) |
| **Opt 1: Full Pure-MLX + Q4** | `Qwen3-4B` (Pure MLX 0-24 -> Air Pure MLX 24-36) | Removes Stage-0 PyTorch bottleneck: FP16 reaches `9.79 tok/s`; **4-bit quantization compresses weights 3.55x (`1.51 GiB` + `0.86 GiB`) and reaches `26.90 tok/s` (3.43x speedup vs PyTorch+MLX, 100% exact)** | [exp2_pure_mlx_qwen3_4b.md](results/live_moss_air_usbc/exp2_pure_mlx_qwen3_4b.md) |
| **Exp 2b: Sub-RAM Batching** | `Qwen2.5-0.5B` (`113.8 MiB` resident layers / `-83.3%` RAM) | Same 188 cold-layer fetches scale linearly from `0.41 -> 1.63 -> 3.30 tok/s` across `Batch = 1 -> 4 -> 8` (**8.12x** scaling) | [exp2_hybrid_pp_summary.md](results/live_moss_mps/exp2_hybrid_pp_summary.md) |
| **Exp 3 & Opt 2: Streaming INT8 PD** | `Qwen2.5-0.5B` (`6 req x 512 -> 48`) | Keep-Alive PD reaches **`58.56 tok/s` (`1.87x`)**; **per-layer async INT8 KV streaming drops critical-path `KV Put` tail wait from `176.1 ms` to `3.9 ms` (FP16) / `1.1 ms` (INT8, `-48.2%` KV traffic), 288/288 tokens exact** | [exp3_pd_disagg.md](results/live_moss_air_usbc/exp3_pd_disagg.md) / [exp3_pd_streaming.md](results/live_moss_air_usbc/exp3_pd_streaming.md) |
| **Exp 4: Zero-Disk 14B Gateway** | `Qwen2.5-14B-Instruct-4bit` (`0-32 + 32-48`, USB-C) | **0 bytes written to Air disk** (`2780.7 MiB` streamed directly into RAM @ `33.94 MiB/s`), `-35.1%` primary RAM (`5143.7 MiB`), **`10.30 tok/s` decode with live OpenAI SSE gateway PASS** | [exp4_zero_disk_14b.md](results/live_moss_air_usbc/exp4_zero_disk_14b.md) |

---

## Quickstart

```bash
# 1. Install editable package (add .[mlx] on Apple Silicon)
pip install -e ".[dev]"

# 2. Run unit & OpenAI gateway integration tests
PYTHONPATH=src python3 -m pytest -v tests

# 3. Regenerate publication figures (PNG 300dpi + SVG)
python3 scripts/generate_figures.py

# 4. Launch the OpenAI-compatible federated API gateway
# Runs solo locally, or pushes Stage-1 shards directly to standby RAM when URL is provided
bash scripts/start_federated_api.sh /path/to/model [http://192.168.2.1:8742] [8750]
```

Call via any OpenAI client or `curl`:

```bash
curl --noproxy '*' http://127.0.0.1:8750/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain federated storage-compute LLM serving."}],"stream":true}'
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
