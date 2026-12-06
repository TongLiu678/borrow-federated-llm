# Borrow Federated LLM：跨 OS 存算一体联邦大模型系统技术报告

本报告汇总了 `borrow-federated-llm` 在真实 Apple M4 双机环境（`MOSS-2.local` 32 GB ↔ `MacBook-Air.local` 16 GB，Air 零 PyTorch 安装）上针对 **Qwen2.5-0.5B / Qwen2.5-1.5B / Qwen3-4B / Qwen2.5-14B-4bit** 的完整架构与实测验证。全部实测均通过 **100% Token-for-Token 严格等价校验 (`PASS`)**，全套 19 项单元与真实 HTTP Keep-Alive / SSE 网关集成测试 **19/19 PASS**。

---

## 1. 实测硬件与链路画像

- **`MOSS-2.local`**：Apple M4 / 32 GB 统一内存，PyTorch 2.12.1 (MPS GPU)
- **`MacBook-Air.local`**：Apple M4 / 16 GB 统一内存，纯 Apple MLX Metal GPU（零 PyTorch 依赖，磁盘保护水位 $\ge 6\text{ GiB}$）
- **实测 Wi-Fi 局域网**（`192.0.2.10` 示例匿名化地址）：RTT `36.36 ms`，有效吞吐 `~88 Mbps`
- **实测 USB-C 直连**（`192.168.2.3 → 192.168.2.1`）：RTT `0.40–0.60 ms`（-90×），有效吞吐 `~295 Mbps`（+3.3×）

---

## 2. 实验 1：有界内存跨机 KV 借用相变（Wi-Fi vs USB-C vs NVMe）

![Experiment 1: KV Phase Transition](results/figures/fig1_exp1_kv_phase_transition.png)

在 `Qwen2.5-1.5B-Instruct`（M4 MPS `float16`）1024-token 场景下，双向异步写回+预取（`remote_lease_async_wb`）通过 USB-C 借用 Air 内存（0 字节写盘）实现 **10.19×** 恢复 TTFT 加速（`142.1 ms` vs `1447.2 ms` 重算），在 256 / 512 / 1024 全长度全面反超 M4 内置 NVMe 硬盘（`7.98×`）。详见 [results/live_moss_air_usbc/exp1_kv_borrow.md](results/live_moss_air_usbc/exp1_kv_borrow.md)。

---

## 3. 实验 2：跨框架异构流水线（0.5B → 1.5B → Qwen3-4B）与采样下推

![Experiment 2: Cross-Framework PP Scaling](results/figures/fig2_exp2_cross_framework_scaling.png)

| 模型 | 模式 | 层切分 (MOSS + Air) | MOSS / Air 层内存 (MiB) | 跨机流量 (KB) | TTFT (ms) | Decode (tok/s) | 相对单机 | 精确一致 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| Qwen2.5-0.5B | 单机 PyTorch MPS | `0-24` | 682.6 / 0 | 0 | 240.1 | 39.86 | 100.0% | PASS |
| Qwen2.5-0.5B | 双机 Full Logits | `0-17` + `17-24` | 483.5 / 199.1 | 7257.4 | 168.6 | 27.89 | 70.0% | PASS |
| Qwen2.5-1.5B | 单机 PyTorch MPS | `0-28` | 2499.3 / 0 | 0 | 476.1 | 18.37 | 100.0% | PASS |
| Qwen2.5-1.5B | 双机采样下推 | `0-19` + `19-28` | 1695.9 / 803.3 | **176.6 (-55.3×)** | **109.9** | **17.31** | **94.2%** | PASS |
| Qwen3-4B (8GB) | 单机 PyTorch MPS | `0-36` | 6930.4 / 0 | 0 | 360.5 | 6.47 | 100.0% | PASS |
| **Qwen3-4B (8GB)** | **双机采样下推** | **`0-24` + `24-36`** | **4620.3 / 2310.1** | **235.5 (-31.8×)** | **177.5 (2.03×)** | **7.85** | **121.3%** | **PASS** |

---

## 4. 实验 2b：亚内存相变悬崖与 Batch 线性加载摊销

![Experiment 2b: Sub-RAM Batch Amortization](results/figures/fig3_exp2_batch_amortization.png)

单节点仅保留 4 层（`113.8 MiB`，-83.3% RAM）被迫冷换入时，`Batch = 1 → 4 → 8` 摊薄相同的 188 次冷层读取，聚合吐字吞吐从 `0.41 → 1.63 → 3.30 tok/s`（**8.12× 线性扩展**）。详见 [results/live_moss_mps/exp2_hybrid_pp_summary.md](results/live_moss_mps/exp2_hybrid_pp_summary.md)。

---

## 5. 实验 3：真实双机跨框架 PD 分离流水线

![Experiment 3: Disaggregated PD Serving](results/figures/fig4_exp3_pd_disaggregation.png)

在 6 请求 × 512 上下文 → 48 生成 Token 负载上，MOSS PyTorch MPS Prefill 通过 USB-C 租约接力 KV 至 Air 纯 MLX Metal Decode Worker，端到端耗时从 `9.704 s` 降至 **`5.256 s`**，吞吐从 `29.68 → 54.80 tok/s`（**1.85× 实测净加速**，288/288 Token 精确一致）。详见 [results/live_moss_air_usbc/exp3_pd_disagg.md](results/live_moss_air_usbc/exp3_pd_disagg.md)。

---

## 6. 系统深度优化：全链路纯 MLX + 4-bit 量化 & 逐层流式 INT8 KV 接力

![System Optimizations: Pure-MLX 4-bit PP & Layer-wise Streaming INT8 KV Handoff](results/figures/fig5_optimizations.png)

1. **优化 1：全链路纯 Apple MLX（Stage 0 + Stage 1）+ 4-bit 原生 Metal 量化（`Qwen3-4B`，`0-24+24-36`）**：
   - 将 MOSS Stage 0 也迁移至原生 Apple MLX 后，双机 FP16 吐字提升至 `9.79 tok/s`（较 MPS+MLX 提速 **+24.7%**，100% 精确一致）；
   - 开启 4-bit 原生 Metal 量化（`group_size=64`）后，两台机器总权重占用压缩 **3.55×**（MOSS `1508.3 MiB` + Air `858.5 MiB`），双机吐字速度跃升至 **`26.90 tok/s`（较最初 PyTorch-MPS+MLX 提升 `3.43×`）**，且与单机 4-bit 基线 **100% 逐字一致**。详见 [results/live_moss_air_usbc/exp2_pure_mlx_qwen3_4b.md](results/live_moss_air_usbc/exp2_pure_mlx_qwen3_4b.md)。
2. **优化 2：Seam A HTTP Keep-Alive + 逐层异步流式 KV 接力 + 对称 INT8 KV（`Qwen2.5-0.5B`，`6 req × 512 → 48`）**：
   - 启用 Keep-Alive 后，Bulk FP16 端到端吞吐达到 **`58.56 tok/s`（1.87×）**；
   - 启用逐层异步流式上传后，Prefill 结束后的关键路径 `KV Put` 尾等待从 `176.1 ms` 暴降至 **`3.9 ms`（FP16，压降 45×）/ `1.1 ms`（INT8，压降 160×）**；
   - 对称 INT8 KV 将单请求 KV 传输量从 `6.00 MiB` 压缩至 **`3.11 MiB`（-48.2%）**，且全部 288 个生成 Token 与同位基线 **100% 精确匹配 (`PASS`)**。详见 [results/live_moss_air_usbc/exp3_pd_streaming.md](results/live_moss_air_usbc/exp3_pd_streaming.md)。

---

## 7. 实验 4：Zero-Disk 远端内存直推（`Qwen2.5-14B-4bit`）与 OpenAI API 服务化网关

![Experiment 4: Zero-Disk Remote Weight Push (14B-4bit) & Air SSD Savings](results/figures/fig6_zero_disk_14b.png)

1. **Zero-Disk 内存直推（零磁盘增量）**：`MacBook-Air.local` 仅驻留约 `45 KB` 的 `--zero-disk-standby` 空壳脚本；MOSS 本地读取原生预量化 `mlx-community/Qwen2.5-14B-Instruct-4bit`（48 层），经 USB-C 将后 16 层（`32–48` + `norm` + `lm_head`，`2780.7 MiB @ 33.94 MiB/s`）直接灌入 Air 统一内存，Air 磁盘余量保持 `8.87 → 8.88 GiB`（**模型写盘量为 0 字节**）。
2. **`14B-4bit` 双机性能**：MOSS 权重从 `7924.4 MiB` 降至 **`5143.7 MiB`（-35.1%）**，跨机激活传输仅 `570.6 KB`，Decode 达 **`10.30 tok/s`**（单机全量 `10.23 tok/s`），**100% 逐 Token 严格一致 (`PASS`)**。
3. **OpenAI `/v1` 网关 + 自动容灾**：[src/borrow_fed/server/openai_gateway.py](src/borrow_fed/server/openai_gateway.py) 对外提供 `/v1/models`、`/v1/chat/completions`（SSE 流式与非流式输出 100% 一致）与 `/v1/health`，并在从机不可达或断线时自动回退单机执行。详见 [results/live_moss_air_usbc/exp4_zero_disk_14b.md](results/live_moss_air_usbc/exp4_zero_disk_14b.md)。
