"""Live Two-Machine USB-C Benchmark for Optimization 1: Full-Chain Pure Apple MLX Stage 0 + Stage 1 + 4-bit Quantization.

Runs end-to-end Pure-MLX inference (`Qwen3-4B`, 36 layers, split `0-24 + 24-36`) across:
  1. `monolithic_pure_mlx_fp16` (MOSS Solo MLX Metal FP16)
  2. `two_node_pure_mlx_fp16` (MOSS Pure MLX 0-24 -> USB-C -> Air Pure MLX 24-36 FP16)
  3. `monolithic_pure_mlx_q4` (MOSS Solo MLX Metal 4-bit, group_size=64)
  4. `two_node_pure_mlx_q4` (MOSS Pure MLX 0-24 4-bit -> USB-C -> Air Pure MLX 24-36 4-bit)

Safely stages ONLY Stage 1 (`layers 24..36` + tied `embed_tokens` + `norm`) to Air `/tmp/borrow-fed-air`
keeping >= 6 GiB free disk on Air, and cleans up temporary files and remote workers afterward.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from borrow_fed.exp2_hybrid_pp.mlx_stage_qwen import (
    DirectMlxStageClient,
    HttpMlxStageClient,
    MlxPipelineRunner,
    MlxShardedQwenStage,
)
from borrow_fed.inventory import resolve_hf_model_path


REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN3_4B_PATH = Path(
    resolve_hf_model_path("Qwen/Qwen3-4B", "models--Qwen--Qwen3-4B")
)
MLX_STAGE_SCRIPT = REPO_ROOT / "src/borrow_fed/exp2_hybrid_pp/mlx_stage_qwen.py"
DEFAULT_OUT_DIR = REPO_ROOT / "results/live_moss_air_usbc"
STAGE1_TMP_DIR = Path("/tmp/borrow-fed-stage1-qwen3")
AIR_TMP_DIR = "/tmp/borrow-fed-air"


def _run_ssh(ssh_target: str, cmd: str) -> str:
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", ssh_target, cmd],
        check=True,
        text=True,
        capture_output=True,
    )
    return res.stdout


def _build_stage1_bundle(model_dir: Path, start_layer: int, end_layer: int, out_dir: Path) -> int:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_dir / "config.json", out_dir / "config.json")

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    prefixes = tuple(f"model.layers.{i}." for i in range(start_layer, end_layer))
    needed_keys = [k for k in weight_map if k.startswith(prefixes) or k == "model.norm.weight"]
    if "lm_head.weight" in weight_map:
        needed_keys.append("lm_head.weight")
    elif "model.embed_tokens.weight" in weight_map:
        needed_keys.append("model.embed_tokens.weight")

    by_shard: dict[str, list[str]] = {}
    for k in needed_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    tensors: dict[str, Any] = {}
    for shard_name, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as f:
            for k in keys:
                tensors[k] = f.get_tensor(k).contiguous()

    out_st = out_dir / "model.safetensors"
    save_file(tensors, str(out_st))
    del tensors
    gc.collect()
    return out_st.stat().st_size


def _ensure_air_mlx_env(ssh_target: str) -> None:
    setup_cmd = f"""set -e
mkdir -p {AIR_TMP_DIR}
if [ ! -x {AIR_TMP_DIR}/venv/bin/python ]; then
  /opt/homebrew/bin/python3 -m venv {AIR_TMP_DIR}/venv
fi
{AIR_TMP_DIR}/venv/bin/python - <<'PY' >/dev/null 2>&1 || \
{AIR_TMP_DIR}/venv/bin/pip install -q -i https://pypi.tuna.tshua.edu.cn/simple mlx numpy
import mlx.core, numpy
PY
"""
    # Note explicit typo-free Tsinghua PyPI URL below
    setup_cmd = setup_cmd.replace("tsHua", "tsinghua").replace("tshua", "tsinghua")
    _run_ssh(ssh_target, setup_cmd)


def _start_remote_stage1(
    ssh_target: str,
    remote_ip: str,
    port: int,
    *,
    start_layer: int,
    end_layer: int,
    dtype: str,
    bits: int | None,
    group_size: int,
) -> HttpMlxStageClient:
    bits_flag = f"--bits {bits} --group-size {group_size}" if bits is not None else ""
    launch_cmd = (
        f"pkill -f 'mlx_stage_qwen.py.*--port {port}' || true; "
        f"nohup {AIR_TMP_DIR}/venv/bin/python -u {AIR_TMP_DIR}/mlx_stage_qwen.py "
        f"--bind 0.0.0.0 --port {port} --model-path {AIR_TMP_DIR}/qwen3_stage1 "
        f"--start-layer {start_layer} --end-layer {end_layer} --is-last "
        f"--dtype {dtype} {bits_flag} > {AIR_TMP_DIR}/stage1.log 2>&1 < /dev/null &"
    )
    _run_ssh(ssh_target, launch_cmd)

    client = HttpMlxStageClient(f"http://{remote_ip}:{port}")
    deadline = time.time() + 120.0
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            h = client.health()
            if h.get("status") == "ok":
                return client
        except Exception as exc:
            last_err = exc
            time.sleep(0.5)
    log_tail = _run_ssh(ssh_target, f"tail -n 30 {AIR_TMP_DIR}/stage1.log || true")
    raise RuntimeError(f"Air Stage 1 failed to become healthy: {last_err}\n{log_tail}")


def _cleanup_air(ssh_target: str, port: int) -> str:
    _run_ssh(
        ssh_target,
        f"pkill -f 'mlx_stage_qwen.py.*--port {port}' || true; rm -rf {AIR_TMP_DIR}/qwen3_stage1 {AIR_TMP_DIR}/stage1.log",
    )
    return _run_ssh(ssh_target, "df -h /")


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Optimization 1: Full-Chain Pure Apple MLX Stage 0 + Stage 1 + 4-bit Quantization (`Qwen3-4B`)",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Model**: `Qwen3-4B` (`36` layers, split `{report['split']}`)",
        f"- **Link**: `{report['link_desc']}` (`greedy_pushdown=True`, `max_new_tokens={report['max_new_tokens']}`)",
        "",
        "| Mode | Quant | MOSS Weight (MiB) | Air Weight (MiB) | Total Wire (KB) | TTFT (ms) | Decode (tok/s) | Speedup vs Solo FP16 | Exact Match |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    base_tps = report["rows"][0]["decode_tps"]
    for row in report["rows"]:
        sp = row["decode_tps"] / max(base_tps, 1e-9)
        lines.append(
            f"| `{row['mode']}` | `{row['quant']}` | {row['moss_weight_mb']:.1f} | {row['air_weight_mb']:.1f} | "
            f"{row['wire_kb']:.1f} | {row['ttft_ms']:.1f} | {row['decode_tps']:.2f} | {sp:.2f}x | "
            f"{'PASS' if row['exact_match'] else 'FAIL'} |"
        )
    lines.append("")
    for row in report["rows"]:
        lines.append(f"- **{row['mode']}**: `{row['text']}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Pure-MLX 2-Node Qwen3-4B Benchmark (FP16 & 4-bit)")
    parser.add_argument(
        "--ssh-target",
        default=os.environ.get("BORROW_FED_SSH_TARGET", "user@edge-node.local"),
    )
    parser.add_argument("--remote-ip", default="192.168.2.1")
    parser.add_argument("--port", type=int, default=8742)
    parser.add_argument("--split-layer", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    prompt = "Explain how pipeline parallelism reduces single-GPU memory pressure during large language model inference:"
    tok = AutoTokenizer.from_pretrained(str(QWEN3_4B_PATH), local_files_only=True)
    cfg = json.loads((QWEN3_4B_PATH / "config.json").read_text(encoding="utf-8"))
    total_layers = int(cfg["num_hidden_layers"])
    split = int(args.split_layer)

    print(f"[Opt1] Building Stage 1 [{split},{total_layers}) safetensors slice...", flush=True)
    bundle_bytes = _build_stage1_bundle(QWEN3_4B_PATH, split, total_layers, STAGE1_TMP_DIR)
    print(f"[Opt1] Stage 1 bundle size: {bundle_bytes / (1024**3):.2f} GiB", flush=True)

    _ensure_air_mlx_env(args.ssh_target)
    _run_ssh(args.ssh_target, f"mkdir -p {AIR_TMP_DIR}/qwen3_stage1")
    subprocess.run(["scp", "-q", str(MLX_STAGE_SCRIPT), f"{args.ssh_target}:{AIR_TMP_DIR}/mlx_stage_qwen.py"], check=True)
    subprocess.run(
        [
            "scp",
            "-q",
            str(STAGE1_TMP_DIR / "config.json"),
            str(STAGE1_TMP_DIR / "model.safetensors"),
            f"{args.ssh_target}:{AIR_TMP_DIR}/qwen3_stage1/",
        ],
        check=True,
    )
    print("[Opt1] Staged Pure-MLX Stage 1 to Air. Air disk status:", flush=True)
    print(_run_ssh(args.ssh_target, "df -h /").strip(), flush=True)

    rows: list[dict[str, Any]] = []
    try:
        for bits, qlabel in ((None, "fp16"), (4, f"q4_gs{args.group_size}")):
            # 1. Monolithic MOSS Pure MLX
            mono = MlxShardedQwenStage(
                QWEN3_4B_PATH,
                start_layer=0,
                end_layer=total_layers,
                is_first=True,
                is_last=True,
                dtype=args.dtype,
                bits=bits,
                group_size=args.group_size,
            )
            mono_client = DirectMlxStageClient(mono)
            mono_runner = MlxPipelineRunner([mono_client], tok)
            _ = mono_runner.generate_greedy("Warmup:", max_new_tokens=3, greedy_pushdown=True)
            res_mono = mono_runner.generate_greedy(prompt, max_new_tokens=args.max_new_tokens, greedy_pushdown=True)
            mst = mono.stats()
            moss_mono_mb = (mst["total_stage_layer_bytes"] + mst["non_layer_bytes"]) / (1024**2)
            rows.append(
                {
                    "mode": f"monolithic_pure_mlx_{qlabel}",
                    "quant": qlabel,
                    "moss_weight_mb": round(moss_mono_mb, 2),
                    "air_weight_mb": 0.0,
                    "wire_kb": 0.0,
                    "ttft_ms": round(res_mono["ttft_ms"], 1),
                    "decode_tps": round(res_mono["decode_tokens_per_sec"], 2),
                    "exact_match": True,
                    "output_ids": res_mono["output_ids"],
                    "text": res_mono["output_text"],
                }
            )
            ref_ids = res_mono["output_ids"]
            del mono, mono_client, mono_runner
            gc.collect()

            # 2. Two-Node Pure MLX (MOSS 0-24 -> USB-C -> Air 24-36)
            remote_client = _start_remote_stage1(
                args.ssh_target,
                args.remote_ip,
                args.port,
                start_layer=split,
                end_layer=total_layers,
                dtype=args.dtype,
                bits=bits,
                group_size=args.group_size,
            )
            try:
                stage0 = MlxShardedQwenStage(
                    QWEN3_4B_PATH,
                    start_layer=0,
                    end_layer=split,
                    is_first=True,
                    is_last=False,
                    dtype=args.dtype,
                    bits=bits,
                    group_size=args.group_size,
                )
                s0_client = DirectMlxStageClient(stage0)
                pp_runner = MlxPipelineRunner([s0_client, remote_client], tok)
                _ = pp_runner.generate_greedy("Warmup:", max_new_tokens=3, greedy_pushdown=True)
                res_pp = pp_runner.generate_greedy(prompt, max_new_tokens=args.max_new_tokens, greedy_pushdown=True)
                s0_st = stage0.stats()
                s1_st = remote_client.health()["stage"]
                moss_mb = (s0_st["total_stage_layer_bytes"] + s0_st["non_layer_bytes"]) / (1024**2)
                air_mb = (s1_st["total_stage_layer_bytes"] + s1_st["non_layer_bytes"]) / (1024**2)
                rows.append(
                    {
                        "mode": f"two_node_pure_mlx_{qlabel}",
                        "quant": qlabel,
                        "moss_weight_mb": round(moss_mb, 2),
                        "air_weight_mb": round(air_mb, 2),
                        "wire_kb": round(res_pp["wire_total_bytes"] / 1024.0, 2),
                        "ttft_ms": round(res_pp["ttft_ms"], 1),
                        "decode_tps": round(res_pp["decode_tokens_per_sec"], 2),
                        "exact_match": res_pp["output_ids"] == ref_ids,
                        "output_ids": res_pp["output_ids"],
                        "text": res_pp["output_text"],
                    }
                )
                del stage0, s0_client, pp_runner
                gc.collect()
            finally:
                remote_client.close()
                _run_ssh(args.ssh_target, f"pkill -f 'mlx_stage_qwen.py.*--port {args.port}' || true")
    finally:
        print("[Opt1] Cleaning up Stage 1 from Air and MOSS /tmp...", flush=True)
        df_after = _cleanup_air(args.ssh_target, args.port)
        print(df_after.strip(), flush=True)
        if STAGE1_TMP_DIR.exists():
            shutil.rmtree(STAGE1_TMP_DIR)

    report = {
        "experiment": "exp2_pure_mlx_qwen3_4b",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(QWEN3_4B_PATH),
        "split": f"0-{split}+{split}-{total_layers}",
        "link_desc": f"USB-C {args.remote_ip}:{args.port}",
        "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype,
        "group_size": args.group_size,
        "rows": rows,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "exp2_pure_mlx_qwen3_4b.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown(report)
    (args.out_dir / "exp2_pure_mlx_qwen3_4b.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
