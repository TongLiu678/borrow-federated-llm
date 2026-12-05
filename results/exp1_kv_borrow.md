# Experiment 1: Bounded-RAM Cross-OS KV Borrowing

- **Timestamp (UTC)**: `2026-12-01T08:40:38.676110+00:00`
- **Model**: `/Users/lt/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775`
- **Device / Dtype**: `cpu` / `torch.float32`
- **Seam A Mode**: `direct_in_process`
- **Schedule**: 6-turn alternating sessions (`A1 -> B1 -> [prefetch A] B2 -> A2 -> [prefetch B] A3 -> B3`), `max_new_tokens=8`, `turn_delta_tokens=16`
- **Exact Token Equivalence (Lossless Policies)**: `PASS`
- **Strict RAM Budget Compliance**: `PASS`

## Summary Table (Evicted-Session Resume Turns `A2` & `B3`)

| Prompt Len | Link Profile | Policy | KV Size (MiB) | Wire Put (MiB) | Resume TTFT (ms) | Fetch (ms) | Evict (ms) | Prefill (ms) | TTFT Speedup | Peak / Budget (MiB) | Prefetch Hits | Exact |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64 | `lan_1gbps` | `evict_recompute` | 2.51 | 0.00 | 136.1 | 0.0 | 0.0 | 136.1 | 1.00x | 2.79 / 3.05 | 0 | YES |
| 64 | `lan_1gbps` | `local_disk_offload` | 2.51 | 0.00 | 75.7 | 1.6 | 2.5 | 71.5 | 1.80x | 2.79 / 3.05 | 0 | YES |
| 64 | `lan_1gbps` | `remote_lease_borrow` | 2.51 | 6.69 | 122.6 | 27.4 | 26.5 | 68.7 | 1.11x | 2.79 / 3.05 | 0 | YES |
| 64 | `lan_1gbps` | `remote_lease_prefetch` | 2.51 | 6.69 | 100.8 | 0.3 | 28.4 | 72.1 | 1.35x | 2.79 / 3.05 | 2 | YES |
| 64 | `lan_1gbps` | `remote_lease_async_wb` | 2.51 | 6.69 | 70.6 | 0.6 | 0.1 | 69.9 | 1.93x | 2.79 / 3.05 | 2 | YES |
| 64 | `lan_1gbps` | `remote_lease_async_wb_fp16` | 2.51 | 3.12 | 80.8 | 0.6 | 0.1 | 80.1 | 1.68x | 2.79 / 3.05 | 2 | YES |
| 64 | `wifi_200mbps` | `evict_recompute` | 2.51 | 0.00 | 136.1 | 0.0 | 0.0 | 136.1 | 1.00x | 2.79 / 3.05 | 0 | YES |
| 64 | `wifi_200mbps` | `local_disk_offload` | 2.51 | 0.00 | 75.7 | 1.6 | 2.5 | 71.5 | 1.80x | 2.79 / 3.05 | 0 | YES |
| 64 | `wifi_200mbps` | `remote_lease_borrow` | 2.51 | 6.69 | 303.8 | 91.0 | 117.0 | 95.7 | 0.45x | 2.79 / 3.05 | 0 | YES |
| 64 | `wifi_200mbps` | `remote_lease_prefetch` | 2.51 | 6.69 | 191.9 | 0.3 | 120.0 | 71.6 | 0.71x | 2.79 / 3.05 | 2 | YES |
| 64 | `wifi_200mbps` | `remote_lease_async_wb` | 2.51 | 6.69 | 75.7 | 0.8 | 0.1 | 74.9 | 1.80x | 2.79 / 3.05 | 2 | YES |
| 64 | `wifi_200mbps` | `remote_lease_async_wb_fp16` | 2.51 | 3.12 | 73.6 | 0.7 | 0.1 | 72.9 | 1.85x | 2.79 / 3.05 | 2 | YES |
| 64 | `tailscale_50mbps` | `evict_recompute` | 2.51 | 0.00 | 136.1 | 0.0 | 0.0 | 136.1 | 1.00x | 2.79 / 3.05 | 0 | YES |
| 64 | `tailscale_50mbps` | `local_disk_offload` | 2.51 | 0.00 | 75.7 | 1.6 | 2.5 | 71.5 | 1.80x | 2.79 / 3.05 | 0 | YES |
| 64 | `tailscale_50mbps` | `remote_lease_borrow` | 2.51 | 6.69 | 893.8 | 350.0 | 446.2 | 97.6 | 0.15x | 2.79 / 3.05 | 0 | YES |
| 64 | `tailscale_50mbps` | `remote_lease_prefetch` | 2.51 | 6.69 | 557.4 | 0.3 | 446.1 | 110.9 | 0.24x | 2.79 / 3.05 | 2 | YES |
| 64 | `tailscale_50mbps` | `remote_lease_async_wb` | 2.51 | 6.69 | 161.6 | 86.8 | 0.1 | 74.8 | 0.84x | 2.79 / 3.05 | 2 | YES |
| 64 | `tailscale_50mbps` | `remote_lease_async_wb_fp16` | 2.51 | 3.12 | 76.4 | 0.8 | 0.1 | 75.6 | 1.78x | 2.79 / 3.05 | 2 | YES |
| 192 | `lan_1gbps` | `evict_recompute` | 5.51 | 0.00 | 240.0 | 0.0 | 0.1 | 239.9 | 1.00x | 5.79 / 6.66 | 0 | YES |
| 192 | `lan_1gbps` | `local_disk_offload` | 5.51 | 0.00 | 86.8 | 3.7 | 5.0 | 78.1 | 2.76x | 5.79 / 6.66 | 0 | YES |
| 192 | `lan_1gbps` | `remote_lease_borrow` | 5.51 | 15.69 | 193.4 | 55.2 | 62.9 | 75.3 | 1.24x | 5.79 / 6.66 | 0 | YES |
| 192 | `lan_1gbps` | `remote_lease_prefetch` | 5.51 | 15.69 | 132.4 | 0.5 | 56.3 | 75.7 | 1.81x | 5.79 / 6.66 | 2 | YES |
| 192 | `lan_1gbps` | `remote_lease_async_wb` | 5.51 | 15.69 | 75.3 | 1.2 | 0.1 | 73.9 | 3.19x | 5.79 / 6.66 | 2 | YES |
| 192 | `lan_1gbps` | `remote_lease_async_wb_fp16` | 5.51 | 7.23 | 83.6 | 0.9 | 0.1 | 82.6 | 2.87x | 5.79 / 6.66 | 2 | YES |
| 192 | `wifi_200mbps` | `evict_recompute` | 5.51 | 0.00 | 240.0 | 0.0 | 0.1 | 239.9 | 1.00x | 5.79 / 6.66 | 0 | YES |
| 192 | `wifi_200mbps` | `local_disk_offload` | 5.51 | 0.00 | 86.8 | 3.7 | 5.0 | 78.1 | 2.76x | 5.79 / 6.66 | 0 | YES |
| 192 | `wifi_200mbps` | `remote_lease_borrow` | 5.51 | 15.69 | 554.9 | 223.0 | 244.8 | 87.1 | 0.43x | 5.79 / 6.66 | 0 | YES |
| 192 | `wifi_200mbps` | `remote_lease_prefetch` | 5.51 | 15.69 | 336.5 | 0.6 | 252.0 | 83.9 | 0.71x | 5.79 / 6.66 | 2 | YES |
| 192 | `wifi_200mbps` | `remote_lease_async_wb` | 5.51 | 15.69 | 77.5 | 1.3 | 0.1 | 76.2 | 3.10x | 5.79 / 6.66 | 2 | YES |
| 192 | `wifi_200mbps` | `remote_lease_async_wb_fp16` | 5.51 | 7.23 | 82.4 | 1.0 | 0.1 | 81.4 | 2.91x | 5.79 / 6.66 | 2 | YES |
| 192 | `tailscale_50mbps` | `evict_recompute` | 5.51 | 0.00 | 240.0 | 0.0 | 0.1 | 239.9 | 1.00x | 5.79 / 6.66 | 0 | YES |
| 192 | `tailscale_50mbps` | `local_disk_offload` | 5.51 | 0.00 | 86.8 | 3.7 | 5.0 | 78.1 | 2.76x | 5.79 / 6.66 | 0 | YES |
| 192 | `tailscale_50mbps` | `remote_lease_borrow` | 5.51 | 15.69 | 1910.4 | 855.9 | 951.8 | 102.7 | 0.13x | 5.79 / 6.66 | 0 | YES |
| 192 | `tailscale_50mbps` | `remote_lease_prefetch` | 5.51 | 15.69 | 1058.7 | 0.7 | 950.1 | 107.8 | 0.23x | 5.79 / 6.66 | 2 | YES |
| 192 | `tailscale_50mbps` | `remote_lease_async_wb` | 5.51 | 15.69 | 702.1 | 599.3 | 0.1 | 102.7 | 0.34x | 5.79 / 6.66 | 2 | YES |
| 192 | `tailscale_50mbps` | `remote_lease_async_wb_fp16` | 5.51 | 7.23 | 214.1 | 119.0 | 0.1 | 95.0 | 1.12x | 5.79 / 6.66 | 2 | YES |
| 384 | `lan_1gbps` | `evict_recompute` | 10.01 | 0.00 | 402.0 | 0.0 | 0.6 | 401.4 | 1.00x | 10.29 / 11.81 | 0 | YES |
| 384 | `lan_1gbps` | `local_disk_offload` | 10.01 | 0.00 | 121.5 | 7.8 | 8.9 | 104.8 | 3.31x | 10.29 / 11.81 | 0 | YES |
| 384 | `lan_1gbps` | `remote_lease_borrow` | 10.01 | 29.19 | 293.2 | 93.6 | 102.2 | 97.4 | 1.37x | 10.29 / 11.81 | 0 | YES |
| 384 | `lan_1gbps` | `remote_lease_prefetch` | 10.01 | 29.19 | 191.8 | 0.9 | 101.5 | 89.4 | 2.10x | 10.29 / 11.81 | 2 | YES |
| 384 | `lan_1gbps` | `remote_lease_async_wb` | 10.01 | 29.19 | 106.4 | 2.3 | 0.1 | 104.0 | 3.78x | 10.29 / 11.81 | 2 | YES |
| 384 | `lan_1gbps` | `remote_lease_async_wb_fp16` | 10.01 | 13.38 | 93.8 | 2.1 | 0.1 | 91.6 | 4.28x | 10.29 / 11.81 | 2 | YES |
| 384 | `wifi_200mbps` | `evict_recompute` | 10.01 | 0.00 | 402.0 | 0.0 | 0.6 | 401.4 | 1.00x | 10.29 / 11.81 | 0 | YES |
| 384 | `wifi_200mbps` | `local_disk_offload` | 10.01 | 0.00 | 121.5 | 7.8 | 8.9 | 104.8 | 3.31x | 10.29 / 11.81 | 0 | YES |
| 384 | `wifi_200mbps` | `remote_lease_borrow` | 10.01 | 29.19 | 954.3 | 412.4 | 439.2 | 102.7 | 0.42x | 10.29 / 11.81 | 0 | YES |
| 384 | `wifi_200mbps` | `remote_lease_prefetch` | 10.01 | 29.19 | 653.1 | 4.7 | 440.2 | 208.2 | 0.62x | 10.29 / 11.81 | 2 | YES |
| 384 | `wifi_200mbps` | `remote_lease_async_wb` | 10.01 | 29.19 | 164.3 | 2.9 | 0.1 | 161.3 | 2.45x | 10.29 / 11.81 | 2 | YES |
| 384 | `wifi_200mbps` | `remote_lease_async_wb_fp16` | 10.01 | 13.38 | 119.2 | 7.8 | 0.1 | 111.3 | 3.37x | 10.29 / 11.81 | 2 | YES |
| 384 | `tailscale_50mbps` | `evict_recompute` | 10.01 | 0.00 | 402.0 | 0.0 | 0.6 | 401.4 | 1.00x | 10.29 / 11.81 | 0 | YES |
| 384 | `tailscale_50mbps` | `local_disk_offload` | 10.01 | 0.00 | 121.5 | 7.8 | 8.9 | 104.8 | 3.31x | 10.29 / 11.81 | 0 | YES |
| 384 | `tailscale_50mbps` | `remote_lease_borrow` | 10.01 | 29.19 | 3419.6 | 1611.3 | 1711.1 | 97.2 | 0.12x | 10.29 / 11.81 | 0 | YES |
| 384 | `tailscale_50mbps` | `remote_lease_prefetch` | 10.01 | 29.19 | 1830.2 | 1.6 | 1712.4 | 116.2 | 0.22x | 10.29 / 11.81 | 2 | YES |
| 384 | `tailscale_50mbps` | `remote_lease_async_wb` | 10.01 | 29.19 | 1806.4 | 1697.3 | 0.5 | 108.7 | 0.22x | 10.29 / 11.81 | 2 | YES |
| 384 | `tailscale_50mbps` | `remote_lease_async_wb_fp16` | 10.01 | 13.38 | 555.5 | 439.9 | 0.1 | 115.5 | 0.72x | 10.29 / 11.81 | 2 | YES |
