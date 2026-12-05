[English](README.md) | 中文

# Borrow Federated LLM

跨 OS 存算一体联邦大模型原型：将 **Borrow Storage（固定租约内容寻址对象池）**、**`borrow-offload`（跨节点容量与内存压力契约）** 和 **异构跨框架张量执行（PyTorch MPS/CUDA ↔ Pure Apple MLX Metal）** 合流，实测验证在个人/实验室碎片化异构设备上突破单机内存墙的三条路径：

1. **Seam A（[leased_store.py](src/borrow_fed/leased_store.py)）**：支持回环与局域网/USB-C 直连的固定租约张量对象池（RAM LRU + 磁盘双层、SHA-256 完整性校验、过期自动回收、主机剩余磁盘保护水位，默认守护 MacBook Air 磁盘余量）。
2. **实验 1（[exp1_kv_borrow/](src/borrow_fed/exp1_kv_borrow/)）**：有界内存多轮 Agent KV 借用引擎，支持 6 种策略消融（`evict_recompute` / `local_disk_offload` / `remote_lease_borrow` / `remote_lease_prefetch` / `remote_lease_async_wb` / `remote_lease_async_wb_fp16`）。
3. **实验 2（[exp2_hybrid_pp/](src/borrow_fed/exp2_hybrid_pp/) / Seam B）**：支持 **Qwen2.5 + Qwen3** 真实分层加载、2 阶段非对称跨框架流水线（PyTorch MPS ↔ 零 PyTorch 依赖的纯 Apple MLX Metal [mlx_stage_qwen.py](src/borrow_fed/exp2_hybrid_pp/mlx_stage_qwen.py)）、末段采样下推（**31.8×–55.3× 通信缩减**）与极端亚内存冷层预取及 Batch 摊销。
4. **实验 3（[exp3_pd_disagg/](src/borrow_fed/exp3_pd_disagg/)）**：跨框架 PD 分离（Prefill-Decode Disaggregation），MOSS PyTorch MPS 负责 Prefill 并通过 Seam A 租约接力 KV 到 Air 纯 MLX Metal Decode Worker（[mlx_decode_worker.py](src/borrow_fed/exp3_pd_disagg/mlx_decode_worker.py)），实现请求级流水线重叠。
5. **Zero-Disk 网关服务（[openai_gateway.py](src/borrow_fed/server/openai_gateway.py)）**：支持原生预量化 MLX 4-bit 模型（如 `Qwen2.5-14B-Instruct-4bit`）经 USB-C **零落盘直接推送权重到 Air 内存**，对外暴露标准 OpenAI `/v1/chat/completions`（SSE 流式与非流式）、`/v1/models`、`/v1/health`，支持从机拔线/宕机无感回退单机运行。

---

## 真机实测核心亮点（`MOSS-2.local` M4 32GB ↔ USB-C ↔ `MacBook-Air.local` M4 16GB）

全部实测均通过 **100% Token-for-Token 严格等价校验 (`PASS`)**，全套 19 项单元测试与真实 HTTP Keep-Alive / SSE 网关测试 **19/19 PASS**。详见完整技术报告 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) 与 `results/figures/`：

| 实验 | 模型 & 拓扑 | 核心实测结果 | 详细数据 |
| :--- | :--- | :--- | :--- |
| **实验 1：KV 借用** | `Qwen2.5-1.5B` (M4 MPS ↔ Air RAM) | 1024 token 下双向异步借用 Air RAM 达 **10.19×** 加速（142.1 ms vs 1447.2 ms），全面反超本机 M4 NVMe（7.98×）；对比 88 Mbps Wi-Fi 实测出精确相变边界 | [exp1_kv_borrow.md](results/live_moss_air_usbc/exp1_kv_borrow.md) |
| **实验 2：跨框架 PP** | `Qwen2.5-0.5B → 1.5B → Qwen3-4B` (PyTorch MPS → Air MLX) | 末段采样下推将跨机流量压降 **31.8×–55.3×**；1.5B 达单机速度 **94.2%**（17.31 tok/s）；8 GB `Qwen3-4B` 双机 `7.85 tok/s`（较单机 MPS 快 1.21×、TTFT 快 2.03×） | [exp2_15b_pushdown.md](results/live_moss_air_usbc/exp2_15b_pushdown.md) / [exp2_qwen3_4b_pushdown.md](results/live_moss_air_usbc/exp2_qwen3_4b_pushdown.md) |
| **优化 1：全链路纯 MLX + Q4** | `Qwen3-4B` (MOSS Pure MLX 0-24 → Air Pure MLX 24-36) | 消除 Stage 0 PyTorch 瓶颈：FP16 双机提至 `9.79 tok/s`；**原生 4-bit 量化将总权重压缩 3.55×（MOSS 1.51 GiB + Air 0.86 GiB），双机吐字达 `26.90 tok/s`（较 PyTorch-MPS+MLX 提速 3.43×，100% 精确匹配）** | [exp2_pure_mlx_qwen3_4b.md](results/live_moss_air_usbc/exp2_pure_mlx_qwen3_4b.md) |
| **实验 2b：亚内存摊销** | `Qwen2.5-0.5B` (M4 MPS, 仅 113.8 MiB 常驻层 / -83.3% RAM) | 相同 188 次冷层加载在 `Batch = 1 → 4 → 8` 下吞吐从 `0.41 → 1.63 → 3.30 tok/s`（**8.12× 线性扩展**） | [exp2_hybrid_pp_summary.md](results/live_moss_mps/exp2_hybrid_pp_summary.md) |
| **实验 3 & 优化 2：流式 INT8 PD** | `Qwen2.5-0.5B` (6 req × 512 → 48, MOSS Prefill → Air MLX Decode) | Keep-Alive PD 端到端达 **`58.56 tok/s`（1.87×）**；**逐层异步流式上传把关键路径 `KV Put` 尾等待从 `176.1 ms` 压降至 `3.9 ms`（FP16）/ `1.1 ms`（INT8，-48.2% KV 流量），全部 288 token 100% 精确匹配** | [exp3_pd_disagg.md](results/live_moss_air_usbc/exp3_pd_disagg.md) / [exp3_pd_streaming.md](results/live_moss_air_usbc/exp3_pd_streaming.md) |
| **实验 4：Zero-Disk 14B + 网关** | `Qwen2.5-14B-Instruct-4bit` (`0-32 + 32-48`, MOSS → USB-C → Air RAM) | **Air 磁盘写盘 0 字节**（直接灌入 `2780.7 MiB` 到 Air 内存 @ `33.94 MiB/s`），MOSS 降压 **-35.1%**（`5143.7 MiB`），Decode **`10.30 tok/s`（100% 精确匹配 + OpenAI SSE 网关验证 PASS）** | [exp4_zero_disk_14b.md](results/live_moss_air_usbc/exp4_zero_disk_14b.md) |

---

## 快速复现与 OpenAI API 网关启动

```bash
# 1. 运行全套 19 项单元与真实 HTTP Keep-Alive / OpenAI 网关集成测试
PYTHONPATH=src python3 -m pytest -v tests

# 2. 重新生成全部 6 张论文级对比图 (PNG 300dpi + SVG)
python3 scripts/generate_figures.py

# 3. 启动本地 OpenAI API 网关（单机自动运行；若传入 Air standby URL 则自动触发 Zero-Disk 权重直推，拔线自动回退单机）
bash scripts/start_federated_api.sh /path/to/model [http://192.168.2.1:8742] [8750]

# 4. 通过任意 OpenAI SDK / curl 调用（支持 SSE 流式）
curl --noproxy '*' http://127.0.0.1:8750/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好，介绍一下存算分离推理"}],"stream":true}'

# 5. 本地一键全量评测
bash scripts/run_local_all.sh
```
