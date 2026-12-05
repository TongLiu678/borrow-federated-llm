# Live Two-Machine Cross-Framework Hybrid PP (MOSS-2.local PyTorch MPS <-> USB-C <-> MacBook-Air.local MLX Metal)

- **Model**: Qwen2.5-0.5B-Instruct (float16, 24 layers)
- **Interconnect**: Direct USB-C cable (MOSS 192.168.2.3 -> Air 192.168.2.1:8742, ~0.5 ms RTT)
- **Air Backend**: Pure Apple MLX Metal GPU (Device(gpu, 0), ZERO PyTorch installed, 199.1 MiB layer slice)

| Mode | Frameworks | Layer Split | MOSS Layer RAM (MiB) | Air Layer RAM (MiB) | Inter-Stage Wire (KB) | TTFT (ms) | Decode (tok/s) | Exact Match |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `monolithic_full_ram_moss_mps` | PyTorch (MPS) | 0-24 (MOSS) | 682.63 | 0.00 | 0.0 | 240.1 | 39.86 | PASS |
| `two_node_pp_live_cross_framework_usbc` | PyTorch MPS (MOSS) -> MLX Metal (Air) | 0-17 (MOSS) + 17-24 (Air) | 483.53 | 199.10 | 7257.4 | 168.6 | 27.89 | PASS |
| `two_node_hybrid_pp_live_subram_usbc` | PyTorch MPS Sub-RAM (MOSS) -> MLX Metal (Air) | 0-17 [cap 6] + 17-24 (Air) | 170.66 | 199.10 | 3709.5 | 1186.2 | 0.55 | PASS |

### Generated Text Verification
- **monolithic_full_ram_moss_mps**: ` Pipeline parallelism significantly reduces the memory footprint per node during large language model inference by distributing the inference tasks across multiple nodes,`
- **two_node_pp_live_cross_framework_usbc**: ` Pipeline parallelism significantly reduces the memory footprint per node during large language model inference by distributing the inference tasks across multiple nodes,`
- **two_node_hybrid_pp_live_subram_usbc**: ` Pipeline parallelism significantly reduces the memory footprint per node during large`
