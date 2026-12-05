# Experiment 3: Disaggregated Prefill-Decode (PD Separation) over Seam A KV Handoff

- **Timestamp (UTC)**: `2026-12-02T00:37:01.312449+00:00`
- **Model**: `/Users/lt/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775`
- **Prefill Device / Dtype**: `mps` / `torch.float16`
- **Workload**: `6` requests × `512` prompt tokens → `48` generated tokens each
- **Decode Target**: `http://192.168.2.1:8744`

| Mode | Decode Backend | KV Wire (MiB) | Mean Prefill (ms) | KV Put (ms) | KV Get (ms) | Mean Decode (ms) | Total Wall (s) | Throughput (tok/s) | Speedup | Exact Match |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `colocated_sequential` | `colocated_mps` | 0.00 | 343.5 | 0.0 | 0.0 | 1273.4 | 9.704 | 29.68 | 1.00x | PASS |
| `disaggregated_pd_live` | `mlx_metal_remote` | 6.00 | 245.2 | 176.9 | 15.5 | 778.9 | 5.256 | 54.80 | 1.85x | PASS |
