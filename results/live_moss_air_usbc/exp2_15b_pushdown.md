# Live Two-Machine Cross-Framework Qwen2.5-1.5B: Sampling Pushdown A/B

- **Model**: Qwen2.5-1.5B-Instruct (float16, 28 layers, split `0-19` MOSS PyTorch MPS + `19-28` Air MLX Metal)
- **Inter-Stage Wire Reduction**: **55.3x** (`9771.6 KB` -> `176.6 KB` over 32 steps)

| Mode | MOSS Layer RAM (MiB) | Air Layer RAM (MiB) | Inter-Stage Wire (KB) | TTFT (ms) | Decode (tok/s) | Exact Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `monolithic_1.5b_moss_mps` | 2499.27 | 0.00 | 0.0 | 476.1 | 18.37 | PASS |
| `two_node_1.5b_full_logits` | 1695.94 | 803.34 | 9771.6 | 172.9 | 15.43 | PASS |
| `two_node_1.5b_sampling_pushdown` | 1695.94 | 803.34 | 176.6 | 109.9 | 17.31 | PASS |

### Generated Text Verification
- **monolithic_1.5b_moss_mps**: ` Pipeline parallelism allows for the execution of multiple sub-tasks concurrently on different nodes, thereby reducing the memory footprint per node by offloading some of the computation to`
- **two_node_1.5b_full_logits**: ` Pipeline parallelism allows for the execution of multiple sub-tasks concurrently on different nodes, thereby reducing the memory footprint per node by offloading some of the computation to`
- **two_node_1.5b_sampling_pushdown**: ` Pipeline parallelism allows for the execution of multiple sub-tasks concurrently on different nodes, thereby reducing the memory footprint per node by offloading some of the computation to`
