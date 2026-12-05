# Experiment 3: Disaggregated Prefill-Decode (PD Separation) over Seam A KV Handoff

- **Timestamp (UTC)**: `2026-12-02T10:31:58.590203+00:00`
- **Model**: `/Users/lt/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775`
- **Prefill Device / Dtype**: `mps` / `torch.float16`
- **Workload**: `6` requests × `512` prompt tokens → `48` generated tokens each
- **Decode Target**: `http://192.168.2.1:8744`

| Mode | Decode Backend | KV Wire (MiB) | Mean Prefill (ms) | KV Put (ms) | KV Get (ms) | Mean Decode (ms) | Total Wall (s) | Throughput (tok/s) | Speedup | Match |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `colocated_sequential` | `colocated_mps` | 0.00 | 263.0 | 0.0 | 0.0 | 1270.9 | 9.206 | 31.28 | 1.00x | PASS |
| `disaggregated_pd_bulk_fp16` | `mlx_metal_remote` | 6.00 | 249.0 | 176.1 | 14.6 | 724.9 | 4.918 | 58.56 | 1.87x | PASS |
| `disaggregated_pd_stream_fp16` | `mlx_metal_remote` | 6.01 | 221.4 | 3.9 | 20.8 | 779.5 | 5.102 | 56.45 | 1.80x | PASS |
| `disaggregated_pd_stream_int8` | `mlx_metal_remote` | 3.11 | 219.4 | 1.1 | 23.6 | 785.0 | 5.151 | 55.91 | 1.79x | PASS |
