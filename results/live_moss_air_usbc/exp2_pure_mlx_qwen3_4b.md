# Optimization 1: Full-Chain Pure Apple MLX Stage 0 + Stage 1 + 4-bit Quantization (`Qwen3-4B`)

- **Timestamp (UTC)**: `2026-12-02T10:28:00.617091+00:00`
- **Model**: `Qwen3-4B` (`36` layers, split `0-24+24-36`)
- **Link**: `USB-C 192.168.2.1:8742` (`greedy_pushdown=True`, `max_new_tokens=32`)

| Mode | Quant | MOSS Weight (MiB) | Air Weight (MiB) | Total Wire (KB) | TTFT (ms) | Decode (tok/s) | Speedup vs Solo FP16 | Exact Match |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `monolithic_pure_mlx_fp16` | `fp16` | 7672.2 | 0.0 | 0.0 | 223.1 | 9.80 | 1.00x | PASS |
| `two_node_pure_mlx_fp16` | `fp16` | 5362.1 | 3052.0 | 265.6 | 179.3 | 9.79 | 1.00x | PASS |
| `monolithic_pure_mlx_q4_gs64` | `q4_gs64` | 2158.1 | 0.0 | 0.0 | 109.8 | 32.07 | 3.27x | PASS |
| `two_node_pure_mlx_q4_gs64` | `q4_gs64` | 1508.3 | 858.5 | 265.6 | 176.4 | 26.90 | 2.74x | PASS |

- **monolithic_pure_mlx_fp16**: ` Pipeline parallelism is a technique used in parallel computing to divide a task into a sequence of steps, each of which is executed in a pipeline. In the context`
- **two_node_pure_mlx_fp16**: ` Pipeline parallelism is a technique used in parallel computing to divide a task into a sequence of steps, each of which is executed in a pipeline. In the context`
- **monolithic_pure_mlx_q4_gs64**: ` Pipeline parallelism is a technique used in parallel computing to divide the execution of a task into multiple stages, each of which is executed in sequence. In the context`
- **two_node_pure_mlx_q4_gs64**: ` Pipeline parallelism is a technique used in parallel computing to divide the execution of a task into multiple stages, each of which is executed in sequence. In the context`
