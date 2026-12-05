# Experiment 1: Bounded-RAM Cross-OS KV Borrowing

- **Timestamp (UTC)**: `2026-12-01T09:02:23.442433+00:00`
- **Model**: `/Users/lt/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **Device / Dtype**: `mps` / `torch.float16`
- **Seam A Mode**: `http_live` (`http://10.10.32.131:8740`)
- **Schedule**: 6-turn alternating sessions (`A1 -> B1 -> [prefetch A] B2 -> A2 -> [prefetch B] A3 -> B3`), `max_new_tokens=16`, `turn_delta_tokens=16`
- **Exact Token Equivalence (Lossless Policies)**: `PASS`
- **Strict RAM Budget Compliance**: `PASS`

## Summary Table (Evicted-Session Resume Turns `A2` & `B3`)

| Prompt Len | Link Profile | Policy | KV Size (MiB) | Wire Put (MiB) | Resume TTFT (ms) | Fetch (ms) | Evict (ms) | Prefill (ms) | TTFT Speedup | Peak / Budget (MiB) | Prefetch Hits | Exact |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 256 | `live_lan` | `evict_recompute` | 8.72 | 0.00 | 477.1 | 0.0 | 0.0 | 477.1 | 1.00x | 9.16 / 10.53 | 0 | YES |
| 256 | `live_lan` | `local_disk_offload` | 8.72 | 0.00 | 134.3 | 19.8 | 29.5 | 85.0 | 3.55x | 9.16 / 10.53 | 0 | YES |
| 256 | `live_lan` | `remote_lease_borrow` | 8.72 | 24.87 | 3913.0 | 2134.0 | 1635.6 | 143.4 | 0.12x | 9.16 / 10.53 | 0 | YES |
| 256 | `live_lan` | `remote_lease_prefetch` | 8.72 | 24.87 | 1815.5 | 402.0 | 1286.9 | 126.7 | 0.26x | 9.16 / 10.53 | 2 | YES |
| 256 | `live_lan` | `remote_lease_async_wb` | 8.72 | 24.87 | 2240.0 | 2115.6 | 13.1 | 111.3 | 0.21x | 9.16 / 10.53 | 2 | YES |
| 256 | `live_lan` | `remote_lease_async_wb_fp16` | 8.72 | 22.92 | 262.8 | 166.4 | 12.3 | 84.2 | 1.82x | 9.16 / 10.53 | 2 | YES |
| 512 | `live_lan` | `evict_recompute` | 15.72 | 0.00 | 719.9 | 0.0 | 0.0 | 719.8 | 1.00x | 16.16 / 18.57 | 0 | YES |
| 512 | `live_lan` | `local_disk_offload` | 15.72 | 0.00 | 167.4 | 24.2 | 55.5 | 87.6 | 4.30x | 16.16 / 18.57 | 0 | YES |
| 512 | `live_lan` | `remote_lease_borrow` | 15.72 | 45.87 | 3158.5 | 1220.6 | 1797.4 | 140.5 | 0.23x | 16.16 / 18.57 | 0 | YES |
| 512 | `live_lan` | `remote_lease_prefetch` | 15.72 | 45.87 | 2366.8 | 22.7 | 2196.3 | 147.7 | 0.30x | 16.16 / 18.57 | 2 | YES |
| 512 | `live_lan` | `remote_lease_async_wb` | 15.72 | 45.87 | 2220.8 | 2044.0 | 16.3 | 160.4 | 0.32x | 16.16 / 18.57 | 2 | YES |
| 512 | `live_lan` | `remote_lease_async_wb_fp16` | 15.72 | 42.14 | 1567.2 | 1431.9 | 20.1 | 115.2 | 0.46x | 16.16 / 18.57 | 2 | YES |
| 1024 | `live_lan` | `evict_recompute` | 29.72 | 0.00 | 1420.8 | 0.0 | 0.0 | 1420.7 | 1.00x | 30.16 / 34.67 | 0 | YES |
| 1024 | `live_lan` | `local_disk_offload` | 29.72 | 0.00 | 390.6 | 104.4 | 156.5 | 129.8 | 3.64x | 30.16 / 34.67 | 0 | YES |
| 1024 | `live_lan` | `remote_lease_borrow` | 29.72 | 87.87 | 6174.6 | 2686.4 | 3093.1 | 395.1 | 0.23x | 30.16 / 34.67 | 0 | YES |
| 1024 | `live_lan` | `remote_lease_prefetch` | 29.72 | 87.87 | 7748.3 | 49.1 | 7352.8 | 346.4 | 0.18x | 30.16 / 34.67 | 2 | YES |
| 1024 | `live_lan` | `remote_lease_async_wb` | 29.72 | 87.87 | 4176.5 | 3997.5 | 17.4 | 161.6 | 0.34x | 30.16 / 34.67 | 2 | YES |
| 1024 | `live_lan` | `remote_lease_async_wb_fp16` | 29.72 | 80.56 | 5049.0 | 4880.2 | 20.6 | 148.3 | 0.28x | 30.16 / 34.67 | 2 | YES |
