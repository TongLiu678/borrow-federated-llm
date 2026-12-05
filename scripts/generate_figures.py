"""Generate publication-grade evaluation figures from all verified live JSON benchmark results."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
OUT_FIG_DIR = RESULTS_DIR / "figures"
ARTIFACT_FIG_DIR = (
    Path(os.environ["BORROW_FED_ARTIFACT_FIG_DIR"])
    if os.environ.get("BORROW_FED_ARTIFACT_FIG_DIR")
    else None
)

# Clean Nature/MLSys-inspired visual palette (Okabe-Ito colorblind-safe)
C_GRAY = "#6B7280"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def _save_fig(fig: plt.Figure, name: str) -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    p_png = OUT_FIG_DIR / f"{name}.png"
    p_svg = OUT_FIG_DIR / f"{name}.svg"
    fig.savefig(p_png)
    fig.savefig(p_svg)
    if ARTIFACT_FIG_DIR is not None:
        ARTIFACT_FIG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p_png, ARTIFACT_FIG_DIR / f"{name}.png")
    plt.close(fig)


def plot_fig1_exp1_kv_phase_transition() -> None:
    wifi = json.loads((RESULTS_DIR / "live_moss_air" / "exp1_kv_borrow.json").read_text())["summary"]
    usbc = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp1_kv_borrow.json").read_text())["summary"]

    lengths = [256, 512, 1024]

    def _lookup(rows, plen, pol):
        for r in rows:
            if r["prompt_length"] == plen and r["policy"] == pol:
                return r
        raise KeyError((plen, pol))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Resume TTFT across policies at 1024 tokens (Wi-Fi vs USB-C)
    policies = [
        ("evict_recompute", "Recompute\n(M4 MPS)", C_GRAY),
        ("local_disk_offload", "Local NVMe\n(M4 SSD)", C_SKY),
        ("remote_lease_borrow", "Air Sync\nBorrow", C_VERMILION),
        ("remote_lease_prefetch", "Air One-Way\nPrefetch", C_ORANGE),
        ("remote_lease_async_wb", "Air Bidir\nAsync WB", C_GREEN),
    ]
    x = np.arange(len(policies))
    w = 0.36
    wifi_ttft = [_lookup(wifi, 1024, p[0])["mean_resume_ttft_ms"] for p in policies]
    usbc_ttft = [_lookup(usbc, 1024, p[0])["mean_resume_ttft_ms"] for p in policies]

    b1 = ax1.bar(x - w / 2, wifi_ttft, width=w, label="Wi-Fi LAN (~88 Mbps, 36 ms RTT)", color="#94A3B8", edgecolor="#334155", linewidth=0.7)
    b2 = ax1.bar(x + w / 2, usbc_ttft, width=w, label="Direct USB-C (~295 Mbps, 0.4 ms RTT)", color=C_BLUE, edgecolor="#0F172A", linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylabel("Evicted-Session Resume TTFT (ms, log scale)")
    ax1.set_title("A. 1024-Token KV Borrow Ablation (Qwen2.5-1.5B, M4 MPS)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[1] for p in policies], fontsize=8.8)
    ax1.set_ylim(80, 14000)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    for rect, val in zip(b2, usbc_ttft):
        ax1.text(rect.get_x() + rect.get_width() / 2, val * 1.12, f"{val:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=C_BLUE)

    # Panel B: Speedup vs Recompute across context lengths (256, 512, 1024)
    nvme_sp = [_lookup(usbc, l, "local_disk_offload")["ttft_speedup_vs_recompute"] for l in lengths]
    usbc_async_sp = [_lookup(usbc, l, "remote_lease_async_wb")["ttft_speedup_vs_recompute"] for l in lengths]
    usbc_pref_sp = [_lookup(usbc, l, "remote_lease_prefetch")["ttft_speedup_vs_recompute"] for l in lengths]
    wifi_fp16_sp = [_lookup(wifi, l, "remote_lease_async_wb_fp16")["ttft_speedup_vs_recompute"] for l in lengths]

    ax2.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.2, label="M4 MPS Recompute Baseline (1.0x)")
    ax2.plot(lengths, usbc_async_sp, marker="o", linewidth=2.4, color=C_GREEN, label="USB-C Air Bidir Async WB (ours)")
    ax2.plot(lengths, nvme_sp, marker="s", linewidth=2.0, linestyle="--", color=C_BLUE, label="Local M4 NVMe Offload")
    ax2.plot(lengths, usbc_pref_sp, marker="^", linewidth=1.8, color=C_ORANGE, label="USB-C One-Way Prefetch (sync evict)")
    ax2.plot(lengths, wifi_fp16_sp, marker="d", linewidth=1.8, color=C_VERMILION, label="Wi-Fi (~88 Mbps) Async WB+FP16")

    for lx, sy in zip(lengths, usbc_async_sp):
        ax2.annotate(f"{sy:.2f}x", (lx, sy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=C_GREEN)
    for lx, sy in zip(lengths, nvme_sp):
        ax2.annotate(f"{sy:.2f}x", (lx, sy), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=C_BLUE)

    ax2.set_xticks(lengths)
    ax2.set_xlabel("Prompt Context Length (tokens)")
    ax2.set_ylabel("Resume TTFT Speedup vs Recompute (x)")
    ax2.set_title("B. Real Hardware Phase Transition: Wi-Fi vs USB-C vs NVMe")
    ax2.set_ylim(0, 11.8)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig1_exp1_kv_phase_transition")


def plot_fig2_exp2_cross_framework_scaling() -> None:
    r05 = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp2_cross_framework.json").read_text())["rows"]
    r15 = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp2_15b_pushdown.json").read_text())["rows"]
    r4b = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp2_qwen3_4b_pushdown.json").read_text())["rows"]

    models = ["Qwen2.5-0.5B\n(24L, 0.7 GB)", "Qwen2.5-1.5B\n(28L, 2.5 GB)", "Qwen3-4B\n(36L, 6.9 GB)"]
    mono_tps = [r05[0]["decode_tps"], r15[0]["decode_tps"], r4b[0]["decode_tps"]]
    full_tps = [r05[1]["decode_tps"], r15[1]["decode_tps"], r4b[1]["decode_tps"]]
    # For 0.5B we ran full_logits; for 1.5B and 4B we ran both full_logits and sampling_pushdown
    push_tps = [None, r15[2]["decode_tps"], r4b[2]["decode_tps"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Relative Decode Speed vs Monolithic (and exact tok/s labels)
    x = np.arange(len(models))
    w = 0.26
    rel_mono = [100.0] * 3
    rel_full = [100.0 * f / m for f, m in zip(full_tps, mono_tps)]
    rel_push = [0.0, 100.0 * push_tps[1] / mono_tps[1], 100.0 * push_tps[2] / mono_tps[2]]

    b0 = ax1.bar(x - w, rel_mono, width=w, color=C_GRAY, label="Monolithic MOSS (PyTorch MPS)")
    b1 = ax1.bar(x, rel_full, width=w, color=C_ORANGE, label="2-Node Cross-FW: Full Logits")
    b2 = ax1.bar(x[1:] + w, rel_push[1:], width=w, color=C_GREEN, label="2-Node Cross-FW: Sampling Pushdown")

    ax1.axhline(100.0, color="#334155", linestyle=":", linewidth=1.1)
    for rect, tps in zip(b0, mono_tps):
        ax1.text(rect.get_x() + rect.get_width() / 2, 102, f"{tps:.1f}\ntok/s", ha="center", va="bottom", fontsize=7.8, color="#374151")
    for rect, rel, tps in zip(b1, rel_full, full_tps):
        ax1.text(rect.get_x() + rect.get_width() / 2, rel + 2, f"{rel:.0f}%\n({tps:.1f})", ha="center", va="bottom", fontsize=7.8, color="#B45309")
    for rect, rel, tps in zip(b2, rel_push[1:], push_tps[1:]):
        ax1.text(rect.get_x() + rect.get_width() / 2, rel + 2, f"{rel:.1f}%\n({tps:.2f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylabel("Decode Throughput (% of Single-Node Monolithic)")
    ax1.set_title("A. Cross-FW PP (PyTorch MPS -> MLX Metal)")
    ax1.set_ylim(0, 145)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")

    # Panel B: Per-Node Layer RAM Split (GiB) + Wire Reduction Callouts
    mono_gb = [r05[0]["moss_layer_mb"] / 1024, r15[0]["moss_layer_mb"] / 1024, r4b[0]["moss_layer_mb"] / 1024]
    moss_gb = [r05[1]["moss_layer_mb"] / 1024, r15[2]["moss_layer_mb"] / 1024, r4b[2]["moss_layer_mb"] / 1024]
    air_gb = [r05[1]["air_layer_mb"] / 1024, r15[2]["air_layer_mb"] / 1024, r4b[2]["air_layer_mb"] / 1024]

    w2 = 0.34
    ax2.bar(x - w2 / 2, mono_gb, width=w2, color=C_GRAY, label="Monolithic Single-Node Layer RAM")
    ax2.bar(x + w2 / 2, moss_gb, width=w2, color=C_BLUE, label="Stage 0: MOSS PyTorch MPS")
    ax2.bar(x + w2 / 2, air_gb, width=w2, bottom=moss_gb, color=C_SKY, label="Stage 1: Air Pure MLX Metal")

    for i in range(len(models)):
        ax2.text(x[i] + w2 / 2, moss_gb[i] / 2, f"{moss_gb[i]:.2f}G", ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        ax2.text(x[i] + w2 / 2, moss_gb[i] + air_gb[i] / 2, f"{air_gb[i]:.2f}G", ha="center", va="center", fontsize=8, color="#0F172A", fontweight="bold")

    ax2.annotate("55.3x wire cut\n(5.5 KB/step)", xy=(1 + w2 / 2, 2.55), xytext=(0.45, 4.0),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2), fontsize=8.2, fontweight="bold", color=C_GREEN)
    ax2.annotate("31.8x wire cut\n1.21x faster than solo!", xy=(2 + w2 / 2, 6.82), xytext=(0.55, 5.55),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2), fontsize=8.2, fontweight="bold", color=C_GREEN)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=9)
    ax2.set_ylabel("Model Layer Weights Resident in RAM (GiB)")
    ax2.set_title("B. Asymmetric RAM Split (0.5B -> 1.5B -> Qwen3-4B)")
    ax2.set_ylim(0, 8.2)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.tight_layout(w_pad=2.5)
    _save_fig(fig, "fig2_exp2_cross_framework_scaling")


def plot_fig3_exp2_batch_amortization() -> None:
    mps = json.loads((RESULTS_DIR / "live_moss_mps" / "exp2_hybrid_pp_results.json").read_text())
    batches = mps["batch_amortization"]
    modes = {r["mode"]: r for r in mps["results"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Panel A: Aggregate-RAM PP vs Sub-RAM Cold Streaming (Memory vs Speed Trade-off)
    labels = ["Monolithic\n(24L)", "2-Node Agg-RAM PP\n(17L+7L, 0 fetch)", "2-Node Sub-RAM\n(cap 6L, prefetch)", "1-Node Sub-RAM\n(cap 4L, prefetch)"]
    m_keys = ["monolithic_full_ram", "two_node_pp_aggregate_ram", "two_node_hybrid_pp_lan", "single_node_subram_prefetch"]
    tps_vals = [modes[k]["decode_tokens_per_sec"] for k in m_keys]
    ram_vals = [modes[k]["peak_resident_layer_mb"] for k in m_keys]
    colors = [C_GRAY, C_GREEN, C_ORANGE, C_VERMILION]

    bars = ax1.bar(np.arange(len(labels)), tps_vals, color=colors, width=0.55, edgecolor="#1E293B", linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_ylabel("Decode Throughput (tok/s, log scale)")
    ax1.set_title("A. Aggregate-RAM PP vs Sub-RAM Streaming (MPS)")
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0.2, 110)
    for rect, tv, rv in zip(bars, tps_vals, ram_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, tv * 1.15, f"{tv:.2f} tok/s\n({rv:.0f} MiB)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel B: Batch Loading Amortization under -83.3% RAM (113.8 MiB)
    bsz = [b["batch_size"] for b in batches]
    agg_tps = [b["aggregate_decode_tokens_per_sec"] for b in batches]
    ideal = [agg_tps[0] * b for b in bsz]
    scaling = [b["throughput_scaling_vs_b1"] for b in batches]

    ax2.plot(bsz, ideal, linestyle="--", color=C_GRAY, linewidth=1.4, label="Ideal Linear Scaling (B x 0.41 tok/s)")
    ax2.plot(bsz, agg_tps, marker="o", linewidth=2.5, markersize=8, color=C_BLUE, label="Measured M4 MPS Sub-RAM Prefetch (-83.3% RAM)")
    for b, t, sc in zip(bsz, agg_tps, scaling):
        ax2.annotate(f"{t:.2f} tok/s\n({sc:.2f}x)", (b, t), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5, fontweight="bold", color=C_BLUE)

    ax2.set_xticks(bsz)
    ax2.set_xlabel("Batch Size (B, identical 188 layer fetches amortized)")
    ax2.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax2.set_title("B. Sub-RAM Loading Amortization (113.8 MiB RAM)")
    ax2.set_ylim(0, 4.3)
    ax2.legend(frameon=False, fontsize=8.4, loc="upper left")

    fig.tight_layout(w_pad=2.5)
    _save_fig(fig, "fig3_exp2_batch_amortization")


def plot_fig4_exp3_pd_disaggregation() -> None:
    d = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp3_pd_disagg.json").read_text())
    col = d["colocated"]
    dis = d["disaggregated"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel A: End-to-end Throughput & Total Wall Time (6 reqs x 512 prompt -> 48 gen tokens)
    x = np.arange(2)
    labels = ["Colocated Sequential\n(MOSS PyTorch MPS)", "Disaggregated PD Live\n(MOSS Prefill -> Air MLX Decode)"]
    tps = [col["output_tokens_per_sec"], dis["output_tokens_per_sec"]]
    wall = [col["total_wall_seconds"], dis["total_wall_seconds"]]
    bars = ax1.bar(x, tps, width=0.48, color=[C_GRAY, C_GREEN], edgecolor="#1E293B", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("End-to-End Output Throughput (tok/s)")
    ax1.set_title("A. Live Two-Machine PD Throughput (6 Reqs x 512->48)")
    ax1.set_ylim(0, 68)
    for rect, tv, wv in zip(bars, tps, wall):
        ax1.text(rect.get_x() + rect.get_width() / 2, tv + 1.5, f"{tv:.2f} tok/s\n(wall {wv:.2f}s)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.annotate("1.85x speedup\n(288/288 exact match)", xy=(1, tps[1]), xytext=(0.12, 54),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.4), fontsize=9, fontweight="bold", color=C_GREEN)

    # Panel B: Per-Request Stage Breakdown (ms) showing overlap budget
    cats = ["Colocated\n(MOSS Solo)", "Disaggregated\nPrefill Node (MOSS)", "Disaggregated\nDecode Node (Air MLX)"]
    pref = [col["mean_prefill_ms"], dis["mean_prefill_ms"], 0.0]
    kv_put = [0.0, dis["mean_kv_put_ms"], 0.0]
    kv_get = [0.0, 0.0, dis["mean_kv_get_ms"]]
    dec = [col["mean_decode_ms"], 0.0, dis["mean_decode_ms"]]

    x2 = np.arange(len(cats))
    ax2.bar(x2, pref, width=0.48, color=C_BLUE, label="Prefill Compute")
    ax2.bar(x2, kv_put, width=0.48, bottom=pref, color=C_ORANGE, label="USB-C KV Put (6 MiB -> Air RAM)")
    ax2.bar(x2, kv_get, width=0.48, bottom=np.array(pref) + np.array(kv_put), color=C_PURPLE, label="Local Loopback KV Get (Air)")
    ax2.bar(x2, dec, width=0.48, bottom=np.array(pref) + np.array(kv_put) + np.array(kv_get), color=C_GREEN, label="Autoregressive Decode")

    totals = [
        col["mean_prefill_ms"] + col["mean_decode_ms"],
        dis["mean_prefill_ms"] + dis["mean_kv_put_ms"],
        dis["mean_kv_get_ms"] + dis["mean_decode_ms"],
    ]
    for i, tot in enumerate(totals):
        ax2.text(x2[i], tot + 35, f"{tot:.0f} ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("Per-Request Stage Time (ms)")
    ax2.set_title("B. Per-Request Pipeline Stage Decomposition (Overlapped)")
    ax2.set_ylim(0, 1900)
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, "fig4_exp3_pd_disaggregation")


def plot_fig5_optimizations() -> None:
    qwen_mps_mlx = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp2_qwen3_4b_pushdown.json").read_text())["rows"]
    qwen_pure_mlx = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp2_pure_mlx_qwen3_4b.json").read_text())["rows"]
    pd_stream = json.loads((RESULTS_DIR / "live_moss_air_usbc" / "exp3_pd_streaming.json").read_text())["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Qwen3-4B Decode Speed (tok/s) & Total Weight Footprint (GiB)
    a_labels = [
        "MPS Solo\nFP16",
        "MPS+MLX\nFP16 (2-Node)",
        "Pure MLX\nFP16 (2-Node)",
        "Pure MLX\n4-bit (2-Node)",
        "Pure MLX\n4-bit (Solo)",
    ]
    tps_vals = [
        qwen_mps_mlx[0]["decode_tps"],
        qwen_mps_mlx[2]["decode_tps"],
        qwen_pure_mlx[1]["decode_tps"],
        qwen_pure_mlx[3]["decode_tps"],
        qwen_pure_mlx[2]["decode_tps"],
    ]
    gib_vals = [
        (qwen_mps_mlx[0]["moss_layer_mb"] + qwen_mps_mlx[0]["air_layer_mb"]) / 1024.0,
        (qwen_mps_mlx[2]["moss_layer_mb"] + qwen_mps_mlx[2]["air_layer_mb"]) / 1024.0,
        (qwen_pure_mlx[1]["moss_weight_mb"] + qwen_pure_mlx[1]["air_weight_mb"]) / 1024.0,
        (qwen_pure_mlx[3]["moss_weight_mb"] + qwen_pure_mlx[3]["air_weight_mb"]) / 1024.0,
        (qwen_pure_mlx[2]["moss_weight_mb"] + qwen_pure_mlx[2]["air_weight_mb"]) / 1024.0,
    ]
    colors_a = [C_GRAY, C_SKY, C_BLUE, C_GREEN, C_ORANGE]
    x1 = np.arange(len(a_labels))
    bars_a = ax1.bar(x1, tps_vals, width=0.54, color=colors_a, edgecolor="#0F172A", linewidth=0.7)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(a_labels, fontsize=8.4)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("A. Opt 1: Qwen3-4B (36L) Pure-MLX + 4-bit over USB-C")
    ax1.set_ylim(0, max(tps_vals) * 1.24)
    for rect, tv, gb in zip(bars_a, tps_vals, gib_vals):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            tv + 0.7,
            f"{tv:.2f} tok/s\n({gb:.1f} GiB)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    # Panel B: Exp 3 Streaming + INT8 Critical-Path Prefill+Put Breakdown & KV Wire
    b_labels = [
        "Colocated\nSequential",
        "Bulk FP16\n(6.00 MiB)",
        "Stream FP16\n(6.01 MiB)",
        "Stream INT8\n(3.11 MiB)",
    ]
    prefill_ms = [r["mean_prefill_ms"] for r in pd_stream]
    put_ms = [r["mean_kv_put_ms"] for r in pd_stream]
    tps_b = [r["output_tokens_per_sec"] for r in pd_stream]

    x2 = np.arange(len(b_labels))
    ax2.bar(x2, prefill_ms, width=0.48, color=C_BLUE, label="Prefill Compute (ms)")
    ax2.bar(x2, put_ms, width=0.48, bottom=prefill_ms, color=C_VERMILION, label="Critical-Path KV Put Wait (ms)")
    totals_ms = [p + q for p, q in zip(prefill_ms, put_ms)]
    for idx_b, (tot, qv, tv) in enumerate(zip(totals_ms, put_ms, tps_b)):
        lbl = f"{tot:.0f} ms\n(Put: {qv:.1f}ms)" if idx_b > 0 else f"{tot:.0f} ms\n({tv:.1f} tok/s)"
        if idx_b > 0:
            lbl = f"{tot:.0f} ms\n(Put {qv:.1f}ms | {tv:.1f}t/s)"
        ax2.text(x2[idx_b], tot + 10, lbl, ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(b_labels, fontsize=8.5)
    ax2.set_ylabel("Prefill + Critical-Path KV Put Latency (ms)")
    ax2.set_title("B. Opt 2: Exp 3 Layer-wise Streaming + INT8 KV Handoff")
    ax2.set_ylim(0, max(totals_ms) * 1.28)
    ax2.legend(frameon=False, fontsize=8.4, loc="upper right")

    fig.tight_layout(w_pad=2.5)
    _save_fig(fig, "fig5_optimizations")


def plot_fig6_zero_disk_14b() -> None:
    p = RESULTS_DIR / "live_moss_air_usbc" / "exp4_zero_disk_14b.json"
    if not p.is_file():
        return
    d = json.loads(p.read_text())
    rows = d["rows"]
    disk = d["air_disk"]
    push = d["zero_disk_push"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    # Panel A: Air SSD Budget vs Model Disk Staging vs Zero-Disk RAM Push
    cats_a = [
        "Full 14B-Q4\nDisk Staging",
        "Stage 1 (16L)\nDisk Staging",
        "Zero-Disk\nRAM Push (Ours)",
    ]
    moss_ram = [r["moss_weight_mb"] / 1024.0 for r in rows]
    air_ram_gb = (rows[-1]["air_weight_mb"] / 1024.0) if len(rows) > 1 else 0.0
    ssd_used_gb = [7.74, air_ram_gb, max(0.0, disk["delta_mib"] / 1024.0)]
    bar_colors = [C_VERMILION, C_ORANGE, C_GREEN]
    x1 = np.arange(len(cats_a))
    bars1 = ax1.bar(x1, ssd_used_gb, width=0.50, color=bar_colors, edgecolor="#0F172A", linewidth=0.7)
    ax1.axhline(3.0, color=C_VERMILION, linestyle="--", linewidth=1.2, label="Air Disk Headroom Budget (~3.0 GiB above 6 GiB floor)")
    for rect, val in zip(bars1, ssd_used_gb):
        lbl = f"{val:.2f} GiB\n(Exceeds Air SSD)" if val > 7.0 else (f"{val:.2f} GiB\n(Tight / Slow Stage)" if val > 1.0 else f"{max(0.0, disk['delta_mib']):.1f} MiB\n(0 Model Write)")
        y_text = max(val + 0.18, 3.15) if 2.0 < val <= 3.05 else (val + 0.18)
        ax1.text(rect.get_x() + rect.get_width() / 2, y_text, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats_a, fontsize=8.6)
    ax1.set_ylabel("Air SSD Consumed (GiB)")
    ax1.set_title("A. Zero-Disk USB-C Push vs Air SSD Safety Floor")
    ax1.set_ylim(0, 9.5)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel B: 14B-4bit Solo vs Two-Node Zero-Disk RAM Split
    b_labels = [r["mode"].replace("monolithic_moss_14b_q4", "MOSS Solo\n14B-Q4 (0-48)").replace("two_node_zero_disk_14b_q4", "2-Node Zero-Disk\n14B-Q4 (0-32+32-48)") for r in rows]
    tps_b = [r["decode_tps"] for r in rows]
    ttft_b = [r["ttft_ms"] for r in rows]
    colors_b = [C_GRAY, C_BLUE][: len(rows)]
    x2 = np.arange(len(rows))
    bars2 = ax2.bar(x2, tps_b, width=0.46, color=colors_b, edgecolor="#0F172A", linewidth=0.7)
    for rect, tv, tf, r in zip(bars2, tps_b, ttft_b, rows):
        m_gb = r["moss_weight_mb"] / 1024.0
        a_gb = r["air_weight_mb"] / 1024.0
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            tv + 0.35,
            f"{tv:.2f} tok/s\nTTFT {tf:.0f}ms\n({m_gb:.2f}+{a_gb:.2f} GiB)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(b_labels, fontsize=8.8)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_title(f"B. Qwen2.5-14B-4bit Two-Node USB-C ({push['total_wire_mib']/1024.0:.2f} GiB @ {push['mb_per_sec']:.1f} MiB/s)")
    ax2.set_ylim(0, max(tps_b + [5.0]) * 1.38)

    fig.tight_layout(w_pad=2.5)
    _save_fig(fig, "fig6_zero_disk_14b")


def main() -> None:
    plot_fig1_exp1_kv_phase_transition()
    plot_fig2_exp2_cross_framework_scaling()
    plot_fig3_exp2_batch_amortization()
    plot_fig4_exp3_pd_disaggregation()
    plot_fig5_optimizations()
    plot_fig6_zero_disk_14b()
    if ARTIFACT_FIG_DIR is not None:
        print("Generated figures in:", OUT_FIG_DIR, "and", ARTIFACT_FIG_DIR)
    else:
        print("Generated figures in:", OUT_FIG_DIR)


if __name__ == "__main__":
    main()
