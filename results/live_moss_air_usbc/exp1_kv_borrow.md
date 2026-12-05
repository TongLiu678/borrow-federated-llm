# Experiment 1: Bounded-RAM Cross-OS KV Borrowing

- **Timestamp (UTC)**: `2026-12-01T09:16:26.161847+00:00`
- **Model**: `/Users/lt/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- **Device / Dtype**: `mps` / `torch.float16`
- **Seam A Mode**: `http_live` (`http://192.168.2.1:8740`)
- **Schedule**: 6-turn alternating sessions (`A1 -> B1 -> [prefetch A] B2 -> A2 -> [prefetch B] A3 -> B3`), `max_new_tokens=16`, `turn_delta_tokens=16`
- **Exact Token Equivalence (Lossless Policies)**: `PASS`
- **Strict RAM Budget Compliance**: `PASS`

## Summary Table (Evicted-Session Resume Turns `A2` & `B3`)

| Prompt Len | Link Profile | Policy | KV Size (MiB) | Wire Put (MiB) | Resume TTFT (ms) | Fetch (ms) | Evict (ms) | Prefill (ms) | TTFT Speedup | Peak / Budget (MiB) | Prefetch Hits | Exact |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 256 | `live_lan` | `evict_recompute` | 8.72 | 0.00 | 473.8 | 0.0 | 0.0 | 473.8 | 1.00x | 9.16 / 10.53 | 0 | YES |
| 256 | `live_lan` | `local_disk_offload` | 8.72 | 0.00 | 140.9 | 22.0 | 23.9 | 94.9 | 3.36x | 9.16 / 10.53 | 0 | YES |
| 256 | `live_lan` | `remote_lease_borrow` | 8.72 | 24.87 | 665.4 | 254.6 | 276.8 | 134.0 | 0.71x | 9.16 / 10.53 | 0 | YES |
| 256 | `live_lan` | `remote_lease_prefetch` | 8.72 | 24.87 | 408.7 | 20.4 | 271.4 | 117.0 | 1.16x | 9.16 / 10.53 | 2 | YES |
| 256 | `live_lan` | `remote_lease_async_wb` | 8.72 | 24.87 | 113.9 | 14.1 | 13.0 | 86.7 | 4.16x | 9.16 / 10.53 | 2 | YES |
| 256 | `live_lan` | `remote_lease_async_wb_fp16` | 8.72 | 22.92 | 125.5 | 14.4 | 14.0 | 97.1 | 3.78x | 9.16 / 10.53 | 2 | YES |
| 512 | `live_lan` | `evict_recompute` | 15.72 | 0.00 | 692.2 | 0.0 | 0.0 | 692.2 | 1.00x | 16.16 / 18.57 | 0 | YES |
| 512 | `live_lan` | `local_disk_offload` | 15.72 | 0.00 | 138.3 | 24.2 | 25.0 | 89.1 | 5.00x | 16.16 / 18.57 | 0 | YES |
| 512 | `live_lan` | `remote_lease_borrow` | 15.72 | 45.87 | 997.0 | 441.0 | 460.9 | 95.2 | 0.69x | 16.16 / 18.57 | 0 | YES |
| 512 | `live_lan` | `remote_lease_prefetch` | 15.72 | 45.87 | 600.3 | 17.2 | 485.7 | 97.4 | 1.15x | 16.16 / 18.57 | 2 | YES |
| 512 | `live_lan` | `remote_lease_async_wb` | 15.72 | 45.87 | 135.7 | 20.5 | 15.6 | 99.6 | 5.10x | 16.16 / 18.57 | 2 | YES |
| 512 | `live_lan` | `remote_lease_async_wb_fp16` | 15.72 | 42.14 | 134.8 | 17.7 | 20.3 | 96.8 | 5.14x | 16.16 / 18.57 | 2 | YES |
| 1024 | `live_lan` | `evict_recompute` | 29.72 | 0.00 | 1447.2 | 0.0 | 0.0 | 1447.2 | 1.00x | 30.16 / 34.67 | 0 | YES |
| 1024 | `live_lan` | `local_disk_offload` | 29.72 | 0.00 | 181.4 | 37.8 | 43.6 | 100.0 | 7.98x | 30.16 / 34.67 | 0 | YES |
| 1024 | `live_lan` | `remote_lease_borrow` | 29.72 | 87.87 | 1853.8 | 852.5 | 849.1 | 152.3 | 0.78x | 30.16 / 34.67 | 0 | YES |
| 1024 | `live_lan` | `remote_lease_prefetch` | 29.72 | 87.87 | 1013.8 | 23.3 | 883.3 | 107.2 | 1.43x | 30.16 / 34.67 | 2 | YES |
| 1024 | `live_lan` | `remote_lease_async_wb` | 29.72 | 87.87 | 142.1 | 19.8 | 19.8 | 102.5 | 10.19x | 30.16 / 34.67 | 2 | YES |
| 1024 | `live_lan` | `remote_lease_async_wb_fp16` | 29.72 | 80.56 | 162.8 | 43.0 | 21.4 | 98.3 | 8.89x | 30.16 / 34.67 | 2 | YES |
