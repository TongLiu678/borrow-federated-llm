# Experiment 2: Sub-RAM Hybrid Serial-Parallel Execution Benchmark

- **Model**: `/Users/lt/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775`
- **Device / Dtype**: `mps` / `torch.bfloat16`
- **Prompt tokens / Max new tokens**: `21` / `16`
- **Seam A link**: `4000.0` Mbps, `0.25` ms RTT
- **Seam B LAN profile**: `1000.0` Mbps, `0.5` ms RTT
- **Live Stage 1 URL**: `simulated_local`
- **All modes 100% greedy exact match**: `True`

| Mode | Stages | Split | Peak Res. Layers (max node) | Peak Layer RAM (MiB) | RAM Savings | Fetches | Prefetch Hits | I/O Wait (s) | Wire Bytes | TTFT (s) | Decode (tok/s) | Exact Match |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `monolithic_full_ram` | 1 | `0-24` | 24/24 | 682.63 | 0.0% | 0 | 0 | 0.000 | 0 | 0.523 | 44.84 | PASS |
| `single_node_subram_sync` | 1 | `0-24` | 4/4 | 113.77 | 83.3% | 380 | 0 | 38.136 | 4901899 | 2.251 | 0.41 | PASS |
| `single_node_subram_prefetch` | 1 | `0-24` | 4/4 | 113.77 | 83.3% | 380 | 365 | 36.972 | 4901900 | 2.010 | 0.42 | PASS |
| `two_node_pp_aggregate_ram` | 2 | `0-17+17-24` | 17/17 | 483.53 | 29.2% | 0 | 0 | 0.000 | 5040864 | 0.038 | 38.38 | PASS |
| `two_node_hybrid_pp_lan` | 2 | `0-17+17-24` | 6/6 | 170.66 | 75.0% | 372 | 342 | 36.797 | 5040786 | 1.191 | 0.42 | PASS |

## Sub-RAM Weight-Loading Amortization Sweep (`single_node_subram_prefetch`, `max_resident_layers=4`)

| Batch Size | Peak Layer RAM (MiB) | Layer Fetches | Prefetch Hits | TTFT (s) | Decode (s) | Aggregate Decode (tok/s) | Scaling vs B=1 | Exact Match |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 113.77 | 188 | 181 | 2.318 | 17.196 | 0.41 | 1.00x | PASS |
| 4 | 113.77 | 188 | 181 | 3.003 | 17.193 | 1.63 | 4.00x | PASS |
| 8 | 113.77 | 188 | 181 | 2.370 | 16.951 | 3.30 | 8.12x | PASS |
