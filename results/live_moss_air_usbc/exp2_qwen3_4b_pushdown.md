# Live Two-Machine Cross-Framework Qwen3-4B (8 GB / 36 Layers): Sampling Pushdown A/B

- **Model**: Qwen3-4B (`float16`, 36 layers, split `0-24` MOSS PyTorch MPS + `24-36` Air MLX Metal)
- **Inter-Stage Wire Reduction**: **31.8x** (`7479.7 KB` -> `235.5 KB` over 24 steps)

| Mode | MOSS Layer RAM (MiB) | Air Layer RAM (MiB) | Inter-Stage Wire (KB) | TTFT (ms) | Decode (tok/s) | Exact Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `monolithic_qwen3_4b_moss_mps` | 6930.37 | 0.00 | 0.0 | 360.5 | 6.47 | PASS |
| `two_node_qwen3_4b_full_logits` | 4620.25 | 2310.12 | 7479.7 | 287.6 | 7.36 | PASS |
| `two_node_qwen3_4b_sampling_pushdown` | 4620.25 | 2310.12 | 235.5 | 177.5 | 7.85 | PASS |

### Generated Text Verification
- **monolithic_qwen3_4b_moss_mps**: ` Pipeline parallelism divides the model into segments, allowing each segment to process a different part of the input sequence, thereby reducing`
- **two_node_qwen3_4b_full_logits**: ` Pipeline parallelism divides the model into segments, allowing each segment to process a different part of the input sequence, thereby reducing`
- **two_node_qwen3_4b_sampling_pushdown**: ` Pipeline parallelism divides the model into segments, allowing each segment to process a different part of the input sequence, thereby reducing`
