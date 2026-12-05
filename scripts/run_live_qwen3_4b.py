"""Live Two-Machine Cross-Framework Qwen3-4B (8 GB / 36 Layers) Benchmark.

Splits Qwen3-4B asymmetrically across:
  - MOSS-2.local (Apple M4 32 GB, PyTorch MPS): layers 0..split
  - MacBook-Air.local (Apple M4 16 GB, Pure MLX Metal GPU, zero PyTorch): layers split..36
over direct USB-C (`192.168.2.1:8742`), comparing monolithic vs full-logits PP vs
terminal sampling pushdown.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from borrow_fed.exp2_hybrid_pp.sharded_qwen import ShardedQwenStage
from borrow_fed.exp2_hybrid_pp.stage_worker import DirectStageClient, HttpStageClient, HybridPipelineRunner
from borrow_fed.inventory import resolve_hf_model_path


DEFAULT_4B_MODEL = resolve_hf_model_path(
    "Qwen/Qwen3-4B",
    "models--Qwen--Qwen3-4B",
)
DEFAULT_PROMPT = (
    "Explain in one concise sentence why pipeline parallelism reduces per-node memory "
    "footprint during large language model inference:"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=DEFAULT_4B_MODEL)
    parser.add_argument("--stage1-url", default="http://192.168.2.1:8742")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/live_moss_air_usbc",
    )
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    dev = torch.device("mps")
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    ids = tok(DEFAULT_PROMPT, return_tensors="pt")["input_ids"]

    # 1. Monolithic Qwen3-4B reference on MOSS M4 MPS
    mono = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=dtype).to(dev).eval()
    full_layer_mb = sum(p.numel() * p.element_size() for l in mono.model.layers for p in l.parameters()) / (1024**2)
    cache = DynamicCache(config=mono.config)
    with torch.no_grad():
        _ = mono(input_ids=ids[:, :4].to(dev), use_cache=True)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        out = mono(input_ids=ids.to(dev), past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.mps.synchronize()
        mono_ttft = time.perf_counter() - t0
        ref_ids = [int(nxt.item())]
        td0 = time.perf_counter()
        for _ in range(1, args.max_new_tokens):
            out = mono(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_ids.append(int(nxt.item()))
        torch.mps.synchronize()
        mono_dec = time.perf_counter() - td0
    mono_tps = (args.max_new_tokens - 1) / mono_dec
    ref_text = tok.decode(ref_ids, skip_special_tokens=True)
    del mono, cache
    gc.collect()
    torch.mps.empty_cache()

    # 2. Live Two-Machine Cross-Framework PP (MOSS PyTorch MPS -> USB-C -> Air MLX Metal)
    c1 = HttpStageClient(args.stage1_url)
    h1 = c1.health()["stage"]
    split = int(h1["start_layer"])
    total_layers = int(h1["end_layer"])
    air_mb = h1["total_stage_layer_bytes"] / (1024**2)

    s0 = ShardedQwenStage(
        args.model_path,
        start_layer=0,
        end_layer=split,
        is_first=True,
        is_last=False,
        device="mps",
        dtype=dtype,
    )
    c0 = DirectStageClient(s0)
    runner = HybridPipelineRunner([c0, c1], tok)

    # Warmup
    _ = runner.generate_greedy(ids[:, :4], max_new_tokens=2, stop_on_eos=False, greedy_pushdown=True)

    res_full = runner.generate_greedy(ids, max_new_tokens=args.max_new_tokens, stop_on_eos=False, greedy_pushdown=False)
    res_push = runner.generate_greedy(ids, max_new_tokens=args.max_new_tokens, stop_on_eos=False, greedy_pushdown=True)

    s0_mb = s0.stats()["peak_resident_layer_bytes"] / (1024**2)
    s0.close()
    c1.close()

    rows = [
        {
            "mode": "monolithic_qwen3_4b_moss_mps",
            "moss_layer_mb": round(full_layer_mb, 2),
            "air_layer_mb": 0.0,
            "inter_stage_kb": 0.0,
            "ttft_ms": round(mono_ttft * 1000, 1),
            "decode_tps": round(mono_tps, 2),
            "exact_match": True,
            "text": ref_text,
        },
        {
            "mode": "two_node_qwen3_4b_full_logits",
            "moss_layer_mb": round(s0_mb, 2),
            "air_layer_mb": round(air_mb, 2),
            "inter_stage_kb": round(res_full.per_stage_wire_bytes[1] / 1024.0, 1),
            "ttft_ms": round(res_full.ttft_seconds * 1000, 1),
            "decode_tps": round(res_full.decode_tokens_per_sec, 2),
            "exact_match": (res_full.generated_token_ids == ref_ids),
            "text": tok.decode(res_full.generated_token_ids, skip_special_tokens=True),
        },
        {
            "mode": "two_node_qwen3_4b_sampling_pushdown",
            "moss_layer_mb": round(s0_mb, 2),
            "air_layer_mb": round(air_mb, 2),
            "inter_stage_kb": round(res_push.per_stage_wire_bytes[1] / 1024.0, 1),
            "ttft_ms": round(res_push.ttft_seconds * 1000, 1),
            "decode_tps": round(res_push.decode_tokens_per_sec, 2),
            "exact_match": (res_push.generated_token_ids == ref_ids),
            "text": tok.decode(res_push.generated_token_ids, skip_special_tokens=True),
        },
    ]
    wire_cut = rows[1]["inter_stage_kb"] / max(rows[2]["inter_stage_kb"], 1e-6)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "exp2_qwen3_4b_pushdown.json").write_text(
        json.dumps(
            {
                "model": args.model_path,
                "dtype": args.dtype,
                "split": f"0-{split}+{split}-{total_layers}",
                "wire_reduction_factor": round(wire_cut, 1),
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines = [
        "# Live Two-Machine Cross-Framework Qwen3-4B (8 GB / 36 Layers): Sampling Pushdown A/B",
        "",
        f"- **Model**: Qwen3-4B (`{args.dtype}`, 36 layers, split `0-{split}` MOSS PyTorch MPS + `{split}-{total_layers}` Air MLX Metal)",
        f"- **Inter-Stage Wire Reduction**: **{wire_cut:.1f}x** (`{rows[1]['inter_stage_kb']:.1f} KB` -> `{rows[2]['inter_stage_kb']:.1f} KB` over {args.max_new_tokens} steps)",
        "",
        "| Mode | MOSS Layer RAM (MiB) | Air Layer RAM (MiB) | Inter-Stage Wire (KB) | TTFT (ms) | Decode (tok/s) | Exact Match |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['mode']}` | {r['moss_layer_mb']:.2f} | {r['air_layer_mb']:.2f} | "
            f"{r['inter_stage_kb']:.1f} | {r['ttft_ms']:.1f} | {r['decode_tps']:.2f} | "
            f"{'PASS' if r['exact_match'] else 'FAIL'} |"
        )
    md_lines.append("")
    md_lines.append("### Generated Text Verification")
    for r in rows:
        md_lines.append(f"- **{r['mode']}**: `{r['text']}`")
    md_text = "\n".join(md_lines) + "\n"
    (args.out_dir / "exp2_qwen3_4b_pushdown.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
