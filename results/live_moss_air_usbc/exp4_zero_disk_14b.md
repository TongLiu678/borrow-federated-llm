# Experiment 4: Zero-Disk Remote Weight Push + OpenAI Gateway (`mlx-community/Qwen2.5-14B-Instruct-4bit`)

- **Timestamp (UTC)**: `2026-12-03T12:33:15.939487+00:00`
- **Model**: `mlx-community/Qwen2.5-14B-Instruct-4bit` (`48` layers, split `0-32+32-48`, native 4-bit MLX)
- **Link**: `USB-C 192.168.2.1:8742` (`greedy_pushdown=True`, `max_new_tokens=32`)
- **Air SSD Before -> After Zero-Disk Push**: `8.87 GiB -> 8.88 GiB` (**model disk delta = `-8.30 MiB`**)
- **USB-C Direct RAM Push**: `2780.7 MiB` in `81.94 s` (`33.94 MiB/s`, **0 bytes written to Air SSD**)

| Mode | MOSS Weight (MiB) | Air Weight (MiB) | Wire (KB) | TTFT (ms) | Decode (tok/s) | Exact Match |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `monolithic_moss_14b_q4` | 7924.4 | 0.0 | 0.0 | 268.2 | 10.23 | PASS |
| `two_node_zero_disk_14b_q4` | 5143.7 | 2780.7 | 570.6 | 341.3 | 10.30 | PASS |

## OpenAI API Gateway (`/v1`) Live Smoke Verification
- **Health**: `mode=two_node_zero_disk`, `split=0-32+32-48`, `/v1/models` OK
- **Non-Streaming (`stream=False`)**: `35` tok, TTFT `598.4 ms`, Decode `10.44 tok/s`
- **SSE Streaming (`stream=True`)**: `DONE PASS`, Stream vs Non-Stream exact text match = `PASS`
- **Sample Reply**: `存算分离大模型推理是指在处理大规模模型的推理任务时，将模型的存储和计算过程分开处理的技术方法，以提高效率和灵活性。`
