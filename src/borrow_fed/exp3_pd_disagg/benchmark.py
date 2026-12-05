"""Experiment 3 Benchmark: Colocated Sequential vs Disaggregated PD Pipeline over Seam A."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from borrow_fed.exp1_kv_borrow.kv_runtime import DEFAULT_MODEL_PATH, resolve_device_and_dtype
from borrow_fed.leased_store import DirectLeasedTensorClient, LeasedTensorClient, LeasedTensorStore

from .pd_runtime import DecodeWorker, DisaggregatedPdCluster, HttpDecodeClient, PrefillWorker, _sync_device


DEFAULT_OUT_DIR = Path(__file__).resolve().parents[3] / "results"

_BASE_CORPUS = (
    "Disaggregated prefill-decode serving separates compute-intensive prompt processing "
    "from memory-bandwidth-intensive autoregressive token generation across heterogeneous nodes. "
    "By transferring the prompt key-value cache through a fixed-deadline leased tensor store, "
    "the prefill accelerator can immediately begin processing the next long-context request "
    "while an edge unified-memory device streams out decoded tokens independently. "
)


def _make_prompts(tokenizer: Any, num_requests: int, prompt_len: int) -> list[list[int]]:
    prompts: list[list[int]] = []
    for i in range(num_requests):
        text = f"Request {i}: " + _BASE_CORPUS
        ids = tokenizer.encode(text, add_special_tokens=True)
        while len(ids) < prompt_len:
            text = text + f" [Segment {i}-{len(ids)}] " + _BASE_CORPUS
            ids = tokenizer.encode(text, add_special_tokens=True)
        prompts.append(ids[:prompt_len])
    return prompts


def _run_colocated_sequential(
    model: AutoModelForCausalLM,
    device: torch.device,
    prompts_ids: list[list[int]],
    *,
    max_new_tokens: int,
) -> dict[str, Any]:
    outputs: list[list[int]] = []
    prefill_times: list[float] = []
    decode_times: list[float] = []

    t_wall0 = time.perf_counter()
    with torch.no_grad():
        for pids in prompts_ids:
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            out = model(input_ids=inp, use_cache=True)
            cache = out.past_key_values
            nxt = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            _sync_device(device)
            prefill_times.append(time.perf_counter() - t0)

            seq = [nxt]
            td0 = time.perf_counter()
            for _ in range(max(0, max_new_tokens - 1)):
                step_inp = torch.tensor([[nxt]], dtype=torch.long, device=device)
                out = model(input_ids=step_inp, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                nxt = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                seq.append(nxt)
            _sync_device(device)
            decode_times.append(time.perf_counter() - td0)
            outputs.append(seq)
    total_wall_s = time.perf_counter() - t_wall0
    total_toks = sum(len(s) for s in outputs)
    return {
        "mode": "colocated_sequential",
        "num_requests": len(prompts_ids),
        "total_wall_seconds": total_wall_s,
        "requests_per_sec": len(prompts_ids) / max(total_wall_s, 1e-9),
        "output_tokens_per_sec": total_toks / max(total_wall_s, 1e-9),
        "mean_prefill_ms": 1000.0 * sum(prefill_times) / max(1, len(prefill_times)),
        "mean_kv_put_ms": 0.0,
        "mean_kv_get_ms": 0.0,
        "mean_decode_ms": 1000.0 * sum(decode_times) / max(1, len(decode_times)),
        "mean_kv_wire_mb": 0.0,
        "decode_backend": f"colocated_{device.type}",
        "outputs": outputs,
    }


def _token_agreement_pct(ref_outputs: list[list[int]], cand_outputs: list[list[int]]) -> float:
    total = sum(len(r) for r in ref_outputs)
    if total == 0:
        return 100.0
    matched = sum(
        1 for ref, cand in zip(ref_outputs, cand_outputs) for a, b in zip(ref, cand) if int(a) == int(b)
    )
    return 100.0 * matched / total


def render_markdown(report: dict[str, Any]) -> str:
    rows = report.get("rows") or [report["colocated"], report["disaggregated"]]
    lines = [
        "# Experiment 3: Disaggregated Prefill-Decode (PD Separation) over Seam A KV Handoff",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Model**: `{report['model_path']}`",
        f"- **Prefill Device / Dtype**: `{report['device']}` / `{report['dtype']}`",
        f"- **Workload**: `{report['num_requests']}` requests × `{report['prompt_length']}` prompt tokens → `{report['max_new_tokens']}` generated tokens each",
        f"- **Decode Target**: `{report['decode_url'] or 'local_in_process_worker'}`",
        "",
        "| Mode | Decode Backend | KV Wire (MiB) | Mean Prefill (ms) | KV Put (ms) | KV Get (ms) | Mean Decode (ms) | Total Wall (s) | Throughput (tok/s) | Speedup | Match |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    base_wall = report["colocated"]["total_wall_seconds"]
    for row in rows:
        sp = base_wall / max(row["total_wall_seconds"], 1e-9)
        exact = row.get("exact_match", True)
        pct = row.get("token_match_pct", 100.0 if exact else 0.0)
        match_str = "PASS" if exact else f"{pct:.1f}%"
        lines.append(
            f"| `{row['mode']}` | `{row['decode_backend']}` | {row['mean_kv_wire_mb']:.2f} | "
            f"{row['mean_prefill_ms']:.1f} | {row['mean_kv_put_ms']:.1f} | {row['mean_kv_get_ms']:.1f} | "
            f"{row['mean_decode_ms']:.1f} | {row['total_wall_seconds']:.3f} | "
            f"{row['output_tokens_per_sec']:.2f} | {sp:.2f}x | {match_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def _open_store_and_decode(
    tmp: str,
    model_path: str,
    dev: torch.device,
    dt: torch.dtype,
    *,
    store_url: str | None,
    decode_url: str | None,
    decode_store_url_override: str | None,
    simulated_bw_mbps: float | None,
    simulated_rtt_ms: float,
) -> tuple[Any, Any]:
    if store_url:
        lease_client: Any = LeasedTensorClient(store_url)
        lease_client.open_lease(owner="exp3-pd-live", max_bytes=1024 * 1024**2, ttl_seconds=3600.0)
    else:
        store = LeasedTensorStore(
            Path(tmp),
            ram_budget_bytes=512 * 1024**2,
            disk_budget_bytes=1024 * 1024**2,
            min_host_free_disk_bytes=64 * 1024**2,
        )
        lease_client = DirectLeasedTensorClient(
            store,
            simulated_bw_mbps=simulated_bw_mbps,
            simulated_rtt_ms=simulated_rtt_ms,
        )
        lease_client.open_lease(owner="exp3-pd-direct", max_bytes=512 * 1024**2, ttl_seconds=3600.0)

    if decode_url:
        decode_w: Any = HttpDecodeClient(decode_url, store_url_override=decode_store_url_override)
    else:
        dec_model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True, dtype=dt).to(dev).eval()
        decode_w = DecodeWorker(model_path, lease_client=lease_client, model=dec_model)
    return lease_client, decode_w


def run_benchmark(
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    num_requests: int = 4,
    prompt_length: int = 256,
    max_new_tokens: int = 24,
    device: str = "auto",
    store_url: str | None = None,
    decode_url: str | None = None,
    decode_store_url_override: str | None = None,
    streaming_layers: bool = False,
    quantize_kv_int8: bool = False,
    simulated_bw_mbps: float | None = 1000.0,
    simulated_rtt_ms: float = 0.5,
    out_dir: Path | None = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    dev, dt = resolve_device_and_dtype(device=device)
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True, dtype=dt).to(dev).eval()
    prompts_ids = _make_prompts(tok, num_requests, prompt_length)

    with torch.no_grad():
        _ = model(input_ids=torch.tensor([prompts_ids[0][:8]], dtype=torch.long, device=dev), use_cache=True)
        _sync_device(dev)

    colocated = _run_colocated_sequential(model, dev, prompts_ids, max_new_tokens=max_new_tokens)
    colocated["exact_match"] = True
    colocated["token_match_pct"] = 100.0

    with tempfile.TemporaryDirectory(prefix="borrow-fed-exp3-") as tmp:
        lease_client, decode_w = _open_store_and_decode(
            tmp,
            model_path,
            dev,
            dt,
            store_url=store_url,
            decode_url=decode_url,
            decode_store_url_override=decode_store_url_override,
            simulated_bw_mbps=simulated_bw_mbps,
            simulated_rtt_ms=simulated_rtt_ms,
        )
        try:
            prefill_w = PrefillWorker(
                model_path,
                lease_client=lease_client,
                model=model,
                streaming_layers=streaming_layers,
                quantize_kv_int8=quantize_kv_int8,
            )
            if decode_url:
                warm_ticket = prefill_w.run_prefill(prompts_ids[0][:16], max_new_tokens=2, req_id="warmup")
                _ = decode_w.run_decode(warm_ticket)

            cluster = DisaggregatedPdCluster(prefill_w, decode_w)
            disagg = cluster.run_pipelined_requests(prompts_ids, max_new_tokens=max_new_tokens)
            disagg["mode"] = "disaggregated_pd_live" if decode_url else "disaggregated_pd_local"
            disagg["exact_match"] = disagg["outputs"] == colocated["outputs"]
            disagg["token_match_pct"] = _token_agreement_pct(colocated["outputs"], disagg["outputs"])
        finally:
            if hasattr(lease_client, "close"):
                lease_client.close()

    report = {
        "experiment": "exp3_pd_disagg",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "device": str(dev),
        "dtype": str(dt),
        "num_requests": num_requests,
        "prompt_length": prompt_length,
        "max_new_tokens": max_new_tokens,
        "store_url": store_url,
        "decode_url": decode_url,
        "streaming_layers": streaming_layers,
        "quantize_kv_int8": quantize_kv_int8,
        "colocated": colocated,
        "disaggregated": disagg,
    }
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "exp3_pd_disagg.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_p / "exp3_pd_disagg.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def run_ablation_benchmark(
    *,
    model_path: str = DEFAULT_MODEL_PATH,
    num_requests: int = 6,
    prompt_length: int = 512,
    max_new_tokens: int = 48,
    device: str = "auto",
    store_url: str | None = None,
    decode_url: str | None = None,
    decode_store_url_override: str | None = None,
    simulated_bw_mbps: float | None = 300.0,
    simulated_rtt_ms: float = 0.5,
    out_dir: Path | None = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Compare Colocated vs Bulk FP16 vs Layer-wise Stream FP16 vs Stream INT8 KV."""
    dev, dt = resolve_device_and_dtype(device=device)
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True, dtype=dt).to(dev).eval()
    prompts_ids = _make_prompts(tok, num_requests, prompt_length)

    with torch.no_grad():
        _ = model(input_ids=torch.tensor([prompts_ids[0][:8]], dtype=torch.long, device=dev), use_cache=True)
        _sync_device(dev)

    colocated = _run_colocated_sequential(model, dev, prompts_ids, max_new_tokens=max_new_tokens)
    colocated["exact_match"] = True
    colocated["token_match_pct"] = 100.0
    rows: list[dict[str, Any]] = [colocated]

    configs = [
        ("disaggregated_pd_bulk_fp16", False, False),
        ("disaggregated_pd_stream_fp16", True, False),
        ("disaggregated_pd_stream_int8", True, True),
    ]

    with tempfile.TemporaryDirectory(prefix="borrow-fed-exp3-ab-") as tmp:
        lease_client, decode_w = _open_store_and_decode(
            tmp,
            model_path,
            dev,
            dt,
            store_url=store_url,
            decode_url=decode_url,
            decode_store_url_override=decode_store_url_override,
            simulated_bw_mbps=simulated_bw_mbps,
            simulated_rtt_ms=simulated_rtt_ms,
        )
        try:
            for mode_name, use_stream, use_int8 in configs:
                prefill_w = PrefillWorker(
                    model_path,
                    lease_client=lease_client,
                    model=model,
                    streaming_layers=use_stream,
                    quantize_kv_int8=use_int8,
                )
                warm_ticket = prefill_w.run_prefill(prompts_ids[0][:16], max_new_tokens=2, req_id=f"warm-{mode_name}")
                _ = decode_w.run_decode(warm_ticket)

                cluster = DisaggregatedPdCluster(prefill_w, decode_w)
                res = cluster.run_pipelined_requests(prompts_ids, max_new_tokens=max_new_tokens)
                res["mode"] = mode_name
                res["streaming_layers"] = use_stream
                res["quantized_int8"] = use_int8
                res["exact_match"] = res["outputs"] == colocated["outputs"]
                res["token_match_pct"] = _token_agreement_pct(colocated["outputs"], res["outputs"])
                rows.append(res)
        finally:
            if hasattr(lease_client, "close"):
                lease_client.close()

    report = {
        "experiment": "exp3_pd_streaming",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(model_path),
        "device": str(dev),
        "dtype": str(dt),
        "num_requests": num_requests,
        "prompt_length": prompt_length,
        "max_new_tokens": max_new_tokens,
        "store_url": store_url,
        "decode_url": decode_url,
        "colocated": colocated,
        "rows": rows,
    }
    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "exp3_pd_streaming.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_p / "exp3_pd_streaming.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Disaggregated Prefill-Decode Benchmark")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--store-url", default=None, help="Live Seam A HTTP URL (e.g. http://192.168.2.1:8740)")
    parser.add_argument("--decode-url", default=None, help="Live remote Decode Worker URL (e.g. http://192.168.2.1:8744)")
    parser.add_argument(
        "--decode-store-url-override",
        default=None,
        help="Optional store URL as seen by the remote decode worker (e.g. http://127.0.0.1:8740 when Seam A is co-located on Air!)",
    )
    parser.add_argument("--streaming-layers", action="store_true")
    parser.add_argument("--quantize-kv-int8", action="store_true")
    parser.add_argument("--compare-modes", action="store_true", help="Run 4-way ablation (colocated, bulk FP16, stream FP16, stream INT8)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    if args.compare_modes:
        report = run_ablation_benchmark(
            model_path=args.model_path,
            num_requests=args.num_requests,
            prompt_length=args.prompt_length,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            store_url=args.store_url,
            decode_url=args.decode_url,
            decode_store_url_override=args.decode_store_url_override,
            out_dir=args.out_dir,
        )
    else:
        report = run_benchmark(
            model_path=args.model_path,
            num_requests=args.num_requests,
            prompt_length=args.prompt_length,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            store_url=args.store_url,
            decode_url=args.decode_url,
            decode_store_url_override=args.decode_store_url_override,
            streaming_layers=args.streaming_layers,
            quantize_kv_int8=args.quantize_kv_int8,
            out_dir=args.out_dir,
        )
    print(render_markdown(report))


if __name__ == "__main__":
    main()
