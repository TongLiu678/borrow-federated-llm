"""Experiment 2 Benchmark: Monolithic vs Sub-RAM Streaming (Sync/Prefetch) vs 2-Node Hybrid PP.

Compares four execution modes on real Qwen2.5-0.5B-Instruct:
  1. `monolithic_full_ram`: standard single-process `AutoModelForCausalLM` reference
  2. `single_node_subram_sync`: 1 stage, `max_resident_layers=4`, `enable_prefetch=False`
  3. `single_node_subram_prefetch`: 1 stage, `max_resident_layers=4`, `enable_prefetch=True`
  4. `two_node_hybrid_pp_lan`: 2 stages (asymmetric split from `plan_hybrid_pp`),
     `max_resident_layers=6` + Seam A async prefetch over LAN (`1000 Mbps`, `0.5 ms` RTT)
     or a live remote stage worker via `--stage1-url http://MacBook-Air.local:8742`.

Verifies 100% exact token-for-token greedy match against `monolithic_full_ram` and writes
JSON + Markdown summary reports to `--out-dir`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config
from transformers.cache_utils import DynamicCache

from ..inventory import load_fleet_inventory
from ..leased_store import DirectLeasedTensorClient, LeasedTensorStore
from ..placement import plan_hybrid_pp
from .sharded_qwen import (
    DEFAULT_QWEN_MODEL_PATH,
    ShardedQwenStage,
    resolve_device,
    resolve_dtype,
)
from .stage_worker import DirectStageClient, HttpStageClient, HybridPipelineRunner


DEFAULT_PROMPT = (
    "Explain in one concise sentence why pipeline parallelism reduces per-node memory "
    "footprint during large language model inference:"
)
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[3] / "results"


def _run_monolithic_reference(
    model_path: str | Path,
    tokenizer: Any,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    stop_on_eos: bool = True,
) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=dtype).to(device).eval()
    load_seconds = time.perf_counter() - t_load0

    layer_bytes = sum(
        p.numel() * p.element_size()
        for layer in model.model.layers
        for p in layer.parameters()
    )
    num_layers = len(model.model.layers)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    eos_set = {int(x) for x in eos_id} if isinstance(eos_id, (list, tuple, set)) else ({int(eos_id)} if eos_id is not None else set())

    ids_dev = input_ids.to(device=device, dtype=torch.long)
    generated_ids: list[int] = []
    cache = DynamicCache(config=model.config)

    t_total0 = time.perf_counter()
    with torch.no_grad():
        t_prefill0 = time.perf_counter()
        out = model(input_ids=ids_dev, past_key_values=cache, use_cache=True)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ttft = time.perf_counter() - t_prefill0

        first_id = int(next_token.item())
        generated_ids.append(first_id)

        t_decode0 = time.perf_counter()
        if not (stop_on_eos and first_id in eos_set):
            for _step in range(1, max_new_tokens):
                out = model(input_ids=next_token, past_key_values=cache, use_cache=True)
                next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tok_id = int(next_token.item())
                generated_ids.append(tok_id)
                if stop_on_eos and tok_id in eos_set:
                    break
        decode_seconds = time.perf_counter() - t_decode0

    total_seconds = time.perf_counter() - t_total0
    decode_tokens = max(0, len(generated_ids) - 1)
    decode_tps = (decode_tokens / decode_seconds) if decode_seconds > 0 and decode_tokens > 0 else 0.0
    full_ids = input_ids[0].tolist() + generated_ids
    text = tokenizer.decode(full_ids, skip_special_tokens=False)

    del model, cache
    gc.collect()

    return {
        "mode": "monolithic_full_ram",
        "stages": 1,
        "layer_split": f"0-{num_layers}",
        "max_resident_layers": num_layers,
        "peak_resident_layers": num_layers,
        "peak_resident_layer_mb": round(layer_bytes / (1024**2), 2),
        "total_model_layer_mb": round(layer_bytes / (1024**2), 2),
        "ram_reduction_vs_full_pct": 0.0,
        "layer_fetches": 0,
        "prefetch_hits": 0,
        "io_wait_seconds": 0.0,
        "total_wire_bytes": 0,
        "load_seconds": round(load_seconds, 4),
        "ttft_seconds": round(ttft, 4),
        "decode_seconds": round(decode_seconds, 4),
        "total_seconds": round(total_seconds, 4),
        "decode_tokens_per_sec": round(decode_tps, 2),
        "generated_tokens": len(generated_ids),
        "generated_token_ids": generated_ids,
        "exact_match_vs_monolithic": True,
        "text": text,
    }


def _make_seam_a_client(
    root_dir: Path,
    *,
    ram_budget_mb: int = 1024,
    simulated_bw_mbps: float | None = None,
    simulated_rtt_ms: float = 0.0,
) -> DirectLeasedTensorClient:
    store = LeasedTensorStore(
        root_dir,
        ram_budget_bytes=ram_budget_mb * 1024**2,
        disk_budget_bytes=2048 * 1024**2,
        min_host_free_disk_bytes=64 * 1024**2,
    )
    client = DirectLeasedTensorClient(
        store,
        simulated_bw_mbps=simulated_bw_mbps,
        simulated_rtt_ms=simulated_rtt_ms,
    )
    client.open_lease(owner="exp2-benchmark", max_bytes=2048 * 1024**2, ttl_seconds=3600.0)
    return client


def _summarize_pipeline_run(
    mode: str,
    res: Any,
    *,
    load_seconds: float,
    ref_token_ids: list[int],
    full_model_layer_bytes: int,
) -> dict[str, Any]:
    stages = [s["stage"] for s in res.stage_stats]
    layer_split = "+".join(f"{s['start_layer']}-{s['end_layer']}" for s in stages)
    max_res_per_node = max(int(s["max_resident_layers"]) for s in stages)
    peak_res_layers_max_node = max(int(s["peak_resident_layers"]) for s in stages)
    peak_res_bytes_max_node = max(int(s["peak_resident_layer_bytes"]) for s in stages)
    total_fetches = sum(int(s["layer_fetches"]) for s in stages)
    total_prefetch_hits = sum(int(s["prefetch_hits"]) for s in stages)
    total_io_wait = sum(float(s["io_wait_seconds"]) for s in stages)
    reduction_pct = (
        100.0 * (1.0 - (peak_res_bytes_max_node / max(1, full_model_layer_bytes)))
    )

    return {
        "mode": mode,
        "stages": len(stages),
        "layer_split": layer_split,
        "max_resident_layers": max_res_per_node,
        "peak_resident_layers": peak_res_layers_max_node,
        "peak_resident_layer_mb": round(peak_res_bytes_max_node / (1024**2), 2),
        "total_model_layer_mb": round(full_model_layer_bytes / (1024**2), 2),
        "ram_reduction_vs_full_pct": round(reduction_pct, 1),
        "layer_fetches": total_fetches,
        "prefetch_hits": total_prefetch_hits,
        "io_wait_seconds": round(total_io_wait, 4),
        "total_wire_bytes": int(res.total_wire_bytes),
        "load_seconds": round(load_seconds, 4),
        "ttft_seconds": round(res.ttft_seconds, 4),
        "decode_seconds": round(res.decode_seconds, 4),
        "total_seconds": round(res.total_seconds, 4),
        "decode_tokens_per_sec": round(res.decode_tokens_per_sec, 2),
        "generated_tokens": int(res.generated_tokens),
        "generated_token_ids": list(res.generated_token_ids),
        "exact_match_vs_monolithic": list(res.generated_token_ids) == list(ref_token_ids),
        "per_stage_latency_seconds": [round(x, 4) for x in res.per_stage_latency_seconds],
        "per_stage_wire_bytes": list(res.per_stage_wire_bytes),
        "text": res.text,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Experiment 2: Sub-RAM Hybrid Serial-Parallel Execution Benchmark",
        "",
        f"- **Model**: `{report['model_path']}`",
        f"- **Device / Dtype**: `{report['device']}` / `{report['dtype']}`",
        f"- **Prompt tokens / Max new tokens**: `{report['prompt_tokens']}` / `{report['max_new_tokens']}`",
        f"- **Seam A link**: `{report['seam_a_bw_mbps']}` Mbps, `{report['seam_a_rtt_ms']}` ms RTT",
        f"- **Seam B LAN profile**: `{report['lan_bw_mbps']}` Mbps, `{report['lan_rtt_ms']}` ms RTT",
        f"- **Live Stage 1 URL**: `{report['stage1_url'] or 'simulated_local'}`",
        f"- **All modes 100% greedy exact match**: `{report['all_exact_match']}`",
        "",
        "| Mode | Stages | Split | Peak Res. Layers (max node) | Peak Layer RAM (MiB) | RAM Savings | Fetches | Prefetch Hits | I/O Wait (s) | Wire Bytes | TTFT (s) | Decode (tok/s) | Exact Match |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in report["results"]:
        lines.append(
            f"| `{row['mode']}` | {row['stages']} | `{row['layer_split']}` | "
            f"{row['peak_resident_layers']}/{row['max_resident_layers']} | "
            f"{row['peak_resident_layer_mb']:.2f} | {row['ram_reduction_vs_full_pct']:.1f}% | "
            f"{row['layer_fetches']} | {row['prefetch_hits']} | {row['io_wait_seconds']:.3f} | "
            f"{row['total_wire_bytes']} | {row['ttft_seconds']:.3f} | "
            f"{row['decode_tokens_per_sec']:.2f} | {'PASS' if row['exact_match_vs_monolithic'] else 'FAIL'} |"
        )
    lines.append("")

    batch_rows = report.get("batch_amortization") or []
    if batch_rows:
        lines.extend(
            [
                "## Sub-RAM Weight-Loading Amortization Sweep (`single_node_subram_prefetch`, `max_resident_layers=4`)",
                "",
                "| Batch Size | Peak Layer RAM (MiB) | Layer Fetches | Prefetch Hits | TTFT (s) | Decode (s) | Aggregate Decode (tok/s) | Scaling vs B=1 | Exact Match |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for brow in batch_rows:
            lines.append(
                f"| {brow['batch_size']} | {brow['peak_resident_layer_mb']:.2f} | "
                f"{brow['layer_fetches']} | {brow['prefetch_hits']} | {brow['ttft_seconds']:.3f} | "
                f"{brow['decode_seconds']:.3f} | {brow['aggregate_decode_tokens_per_sec']:.2f} | "
                f"{brow['throughput_scaling_vs_b1']:.2f}x | {'PASS' if brow['exact_match_vs_monolithic'] else 'FAIL'} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    model_path: str | Path = DEFAULT_QWEN_MODEL_PATH,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 12,
    device: str = "auto",
    dtype: str | None = None,
    seam_a_bw_mbps: float | None = 4000.0,
    seam_a_rtt_ms: float = 0.25,
    lan_bw_mbps: float = 1000.0,
    lan_rtt_ms: float = 0.5,
    stage1_url: str | None = None,
    moss_budget_gb: float | None = None,
    batch_sizes: list[int] | None = None,
    batch_max_new_tokens: int = 6,
    out_dir: Path | None = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    cfg = Qwen2Config.from_pretrained(str(model_path))
    total_layers = int(cfg.num_hidden_layers)
    resolved_dev = resolve_device(device)
    resolved_dt = resolve_dtype(dtype, cfg)

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    prompt_tokens = int(input_ids.shape[1])

    results: list[dict[str, Any]] = []

    # 1. Monolithic full RAM reference
    mono = _run_monolithic_reference(
        model_path,
        tokenizer,
        input_ids,
        max_new_tokens=max_new_tokens,
        device=resolved_dev,
        dtype=resolved_dt,
    )
    results.append(mono)
    ref_ids = mono["generated_token_ids"]
    full_layer_bytes = int(round(mono["total_model_layer_mb"] * (1024**2)))
    avg_layer_bytes = max(1, full_layer_bytes // total_layers)

    # 2 & 3. Single-node Sub-RAM sync vs async prefetch
    for mode, enable_prefetch in [
        ("single_node_subram_sync", False),
        ("single_node_subram_prefetch", True),
    ]:
        with tempfile.TemporaryDirectory(prefix=f"borrow-fed-{mode}-") as tmp:
            seam_a = _make_seam_a_client(
                Path(tmp),
                simulated_bw_mbps=seam_a_bw_mbps,
                simulated_rtt_ms=seam_a_rtt_ms,
            )
            t0 = time.perf_counter()
            stage = ShardedQwenStage(
                model_path=model_path,
                start_layer=0,
                end_layer=total_layers,
                is_first=True,
                is_last=True,
                device=resolved_dev,
                dtype=resolved_dt,
                max_resident_layers=4,
                lease_client=seam_a,
                enable_prefetch=enable_prefetch,
            )
            load_s = time.perf_counter() - t0
            client = DirectStageClient(stage)
            try:
                runner = HybridPipelineRunner([client], tokenizer)
                gen = runner.generate_greedy(input_ids, max_new_tokens=max_new_tokens)
                results.append(
                    _summarize_pipeline_run(
                        mode,
                        gen,
                        load_seconds=load_s,
                        ref_token_ids=ref_ids,
                        full_model_layer_bytes=full_layer_bytes,
                    )
                )
            finally:
                stage.close()
                gc.collect()

    # 4 & 5. Two-node PP: (a) Aggregate-RAM (zero cold fetches, full speed across 2 nodes)
    #        and (b) Sub-RAM Hybrid PP (tight per-node cap + Seam A async prefetch)
    with tempfile.TemporaryDirectory(prefix="borrow-fed-two-node-") as tmp:
        tmp_path = Path(tmp)
        if stage1_url:
            client1: Any = HttpStageClient(stage1_url)
            s1_health = client1.health()["stage"]
            split_layer = int(s1_health["start_layer"])
            seam_a0 = _make_seam_a_client(
                tmp_path / "stage0",
                simulated_bw_mbps=seam_a_bw_mbps,
                simulated_rtt_ms=seam_a_rtt_ms,
            )
            t0 = time.perf_counter()
            stage0 = ShardedQwenStage(
                model_path=model_path,
                start_layer=0,
                end_layer=split_layer,
                is_first=True,
                is_last=False,
                device=resolved_dev,
                dtype=resolved_dt,
                max_resident_layers=min(6, split_layer),
                lease_client=seam_a0,
                enable_prefetch=True,
            )
            load_s = time.perf_counter() - t0
            client0 = DirectStageClient(stage0)
            try:
                runner = HybridPipelineRunner([client0, client1], tokenizer)
                gen = runner.generate_greedy(input_ids, max_new_tokens=max_new_tokens)
                results.append(
                    _summarize_pipeline_run(
                        "two_node_hybrid_pp_live",
                        gen,
                        load_seconds=load_s,
                        ref_token_ids=ref_ids,
                        full_model_layer_bytes=full_layer_bytes,
                    )
                )
            finally:
                client1.close()
                stage0.close()
                gc.collect()
        else:
            local_budget = int(moss_budget_gb * (1024**3)) if moss_budget_gb is not None else None
            fleet = load_fleet_inventory(local_ram_budget_bytes=local_budget)
            allocs = plan_hybrid_pp(
                total_layers=total_layers,
                layer_bytes=avg_layer_bytes,
                nodes=[fleet["moss"], fleet["air"]],
            )
            a0, a1 = allocs[0], allocs[1]

            # 4a. Aggregate-RAM 2-Node PP (asymmetric split from plan_hybrid_pp, zero cold fetches)
            t0 = time.perf_counter()
            agg_s0 = ShardedQwenStage(
                model_path=model_path,
                start_layer=a0.start_layer,
                end_layer=a0.end_layer,
                is_first=True,
                is_last=False,
                device=resolved_dev,
                dtype=resolved_dt,
            )
            agg_s1 = ShardedQwenStage(
                model_path=model_path,
                start_layer=a1.start_layer,
                end_layer=a1.end_layer,
                is_first=False,
                is_last=True,
                device=resolved_dev,
                dtype=resolved_dt,
            )
            agg_load_s = time.perf_counter() - t0
            agg_c0 = DirectStageClient(agg_s0)
            agg_c1 = DirectStageClient(
                agg_s1,
                simulated_bw_mbps=lan_bw_mbps,
                simulated_rtt_ms=lan_rtt_ms,
            )
            try:
                runner = HybridPipelineRunner([agg_c0, agg_c1], tokenizer)
                gen = runner.generate_greedy(input_ids, max_new_tokens=max_new_tokens)
                results.append(
                    _summarize_pipeline_run(
                        "two_node_pp_aggregate_ram",
                        gen,
                        load_seconds=agg_load_s,
                        ref_token_ids=ref_ids,
                        full_model_layer_bytes=full_layer_bytes,
                    )
                )
            finally:
                agg_s0.close()
                agg_s1.close()
                gc.collect()

            # 4b. Sub-RAM 2-Node Hybrid PP (both nodes capped at 6 resident layers + Seam A prefetch)
            seam_a0 = _make_seam_a_client(
                tmp_path / "stage0",
                simulated_bw_mbps=seam_a_bw_mbps,
                simulated_rtt_ms=seam_a_rtt_ms,
            )
            seam_a1 = _make_seam_a_client(
                tmp_path / "stage1",
                simulated_bw_mbps=seam_a_bw_mbps,
                simulated_rtt_ms=seam_a_rtt_ms,
            )
            t0 = time.perf_counter()
            stage0 = ShardedQwenStage(
                model_path=model_path,
                start_layer=a0.start_layer,
                end_layer=a0.end_layer,
                is_first=True,
                is_last=False,
                device=resolved_dev,
                dtype=resolved_dt,
                max_resident_layers=min(6, a0.num_layers),
                lease_client=seam_a0,
                enable_prefetch=True,
            )
            stage1 = ShardedQwenStage(
                model_path=model_path,
                start_layer=a1.start_layer,
                end_layer=a1.end_layer,
                is_first=False,
                is_last=True,
                device=resolved_dev,
                dtype=resolved_dt,
                max_resident_layers=min(6, a1.num_layers),
                lease_client=seam_a1,
                enable_prefetch=True,
            )
            load_s = time.perf_counter() - t0
            client0 = DirectStageClient(stage0)
            client1 = DirectStageClient(
                stage1,
                simulated_bw_mbps=lan_bw_mbps,
                simulated_rtt_ms=lan_rtt_ms,
            )
            try:
                runner = HybridPipelineRunner([client0, client1], tokenizer)
                gen = runner.generate_greedy(input_ids, max_new_tokens=max_new_tokens)
                results.append(
                    _summarize_pipeline_run(
                        "two_node_hybrid_pp_lan",
                        gen,
                        load_seconds=load_s,
                        ref_token_ids=ref_ids,
                        full_model_layer_bytes=full_layer_bytes,
                    )
                )
            finally:
                stage0.close()
                stage1.close()
                gc.collect()

    # 6. Sub-RAM Batch Loading Amortization Sweep (B = 1, 4, 8)
    sweep_batches = batch_sizes if batch_sizes is not None else [1, 4, 8]
    batch_amortization: list[dict[str, Any]] = []
    if sweep_batches:
        ref_prefix = ref_ids[:batch_max_new_tokens]
        b1_tps: float | None = None
        for bsz in sweep_batches:
            with tempfile.TemporaryDirectory(prefix=f"borrow-fed-batch-{bsz}-") as tmp_b:
                seam_ab = _make_seam_a_client(
                    Path(tmp_b),
                    simulated_bw_mbps=seam_a_bw_mbps,
                    simulated_rtt_ms=seam_a_rtt_ms,
                )
                stage_b = ShardedQwenStage(
                    model_path=model_path,
                    start_layer=0,
                    end_layer=total_layers,
                    is_first=True,
                    is_last=True,
                    device=resolved_dev,
                    dtype=resolved_dt,
                    max_resident_layers=4,
                    lease_client=seam_ab,
                    enable_prefetch=True,
                )
                client_b = DirectStageClient(stage_b)
                try:
                    runner_b = HybridPipelineRunner([client_b], tokenizer)
                    batched_ids = input_ids.repeat(bsz, 1)
                    bres = runner_b.generate_greedy_batch(
                        batched_ids,
                        max_new_tokens=batch_max_new_tokens,
                    )
                    st = bres["stage_stats"][0]["stage"]
                    agg_tps = float(bres["aggregate_decode_tokens_per_sec"])
                    if b1_tps is None:
                        b1_tps = max(agg_tps, 1e-9)
                    exact_b = all(seq[:len(ref_prefix)] == ref_prefix for seq in bres["generated_token_ids_per_seq"])
                    batch_amortization.append(
                        {
                            "batch_size": bsz,
                            "peak_resident_layer_mb": round(int(st["peak_resident_layer_bytes"]) / (1024**2), 2),
                            "layer_fetches": int(st["layer_fetches"]),
                            "prefetch_hits": int(st["prefetch_hits"]),
                            "ttft_seconds": round(float(bres["ttft_seconds"]), 4),
                            "decode_seconds": round(float(bres["decode_seconds"]), 4),
                            "aggregate_decode_tokens_per_sec": round(agg_tps, 2),
                            "throughput_scaling_vs_b1": round(agg_tps / b1_tps, 2),
                            "exact_match_vs_monolithic": exact_b,
                        }
                    )
                finally:
                    stage_b.close()
                    gc.collect()

    all_exact = all(bool(r["exact_match_vs_monolithic"]) for r in results) and all(
        bool(b["exact_match_vs_monolithic"]) for b in batch_amortization
    )
    report = {
        "model_path": str(model_path),
        "device": str(resolved_dev),
        "dtype": str(resolved_dt),
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "seam_a_bw_mbps": seam_a_bw_mbps,
        "seam_a_rtt_ms": seam_a_rtt_ms,
        "lan_bw_mbps": lan_bw_mbps,
        "lan_rtt_ms": lan_rtt_ms,
        "stage1_url": stage1_url,
        "all_exact_match": all_exact,
        "results": results,
        "batch_amortization": batch_amortization,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "exp2_hybrid_pp_results.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (out_path / "exp2_hybrid_pp_summary.md").write_text(
            _render_markdown(report), encoding="utf-8"
        )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 2: Sub-RAM Hybrid PP Benchmark")
    parser.add_argument("--model-path", default=DEFAULT_QWEN_MODEL_PATH)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--seam-a-bw-mbps", type=float, default=4000.0, help="Seam A bandwidth (<=0 disables shaping)")
    parser.add_argument("--seam-a-rtt-ms", type=float, default=0.25)
    parser.add_argument("--lan-bw-mbps", type=float, default=1000.0)
    parser.add_argument("--lan-rtt-ms", type=float, default=0.5)
    parser.add_argument("--stage1-url", default=None, help="Live remote Stage 1 worker URL (e.g. http://MacBook-Air.local:8742)")
    parser.add_argument("--moss-budget-gb", type=float, default=None, help="Optional override for MOSS RAM budget in GiB")
    parser.add_argument("--batch-sizes", default="1,4,8", help="Comma-separated batch sizes for Sub-RAM amortization sweep (empty to skip)")
    parser.add_argument("--batch-max-new-tokens", type=int, default=6, help="Tokens per sequence in batch amortization sweep")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    seam_a_bw = args.seam_a_bw_mbps if args.seam_a_bw_mbps > 0 else None
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    report = run_benchmark(
        model_path=args.model_path,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        dtype=args.dtype,
        seam_a_bw_mbps=seam_a_bw,
        seam_a_rtt_ms=args.seam_a_rtt_ms,
        lan_bw_mbps=args.lan_bw_mbps,
        lan_rtt_ms=args.lan_rtt_ms,
        stage1_url=args.stage1_url,
        moss_budget_gb=args.moss_budget_gb,
        batch_sizes=batch_sizes,
        batch_max_new_tokens=args.batch_max_new_tokens,
        out_dir=args.out_dir,
    )
    print(_render_markdown(report))
    if not report["all_exact_match"]:
        print("ERROR: Greedy token mismatch detected vs monolithic_full_ram!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
