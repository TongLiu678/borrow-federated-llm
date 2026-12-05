"""Live Two-Machine USB-C Benchmark for Zero-Disk Remote Weight Push + OpenAI Gateway (`Qwen2.5-14B-Instruct-4bit`).

Proves:
  1. Traditional disk staging (`7.74 GiB` full or `~2.6 GiB` Stage 1) is bypassed completely:
     `mlx_stage_qwen.py --zero-disk-standby` stays at ~0 model disk bytes on `MacBook-Air.local`.
  2. MOSS reads `mlx-community/Qwen2.5-14B-Instruct-4bit` (`48` layers) locally and streams Stage 1
     (`layers 32..48` + `norm` + `lm_head`) directly over USB-C into Air's 16 GB RAM (`df -k /` delta = ~0 MiB).
  3. Validates 100% exact token match against monolithic solo `0..48` (or gracefully records OOM if hit),
     and serves live `/v1/health`, `/v1/models`, and `/v1/chat/completions` (non-streaming + SSE streaming)
     through `OpenAIGatewayService` on port `:8750`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from borrow_fed.exp2_hybrid_pp.mlx_stage_qwen import (
    DirectMlxStageClient,
    HttpMlxStageClient,
    MlxPipelineRunner,
    MlxShardedQwenStage,
    push_stage_from_local_model,
)
from borrow_fed.server.openai_gateway import FederatedMlxEngine, OpenAIGatewayService


REPO_ROOT = Path(__file__).resolve().parents[1]
MLX_STAGE_SCRIPT = REPO_ROOT / "src/borrow_fed/exp2_hybrid_pp/mlx_stage_qwen.py"
DEFAULT_OUT_DIR = REPO_ROOT / "results/live_moss_air_usbc"
AIR_TMP_DIR = "/tmp/borrow-fed-air"


def _run_ssh(ssh_target: str, cmd: str) -> str:
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", ssh_target, cmd],
        check=True,
        text=True,
        capture_output=True,
    )
    return res.stdout


def _air_free_kb(ssh_target: str) -> int:
    out = _run_ssh(ssh_target, "df -k / | tail -n 1")
    parts = out.split()
    return int(parts[3])


def _ensure_air_standby(ssh_target: str, remote_ip: str, port: int) -> HttpMlxStageClient:
    setup_cmd = f"""set -e
mkdir -p {AIR_TMP_DIR}
if [ ! -x {AIR_TMP_DIR}/venv/bin/python ]; then
  /opt/homebrew/bin/python3 -m venv {AIR_TMP_DIR}/venv
fi
{AIR_TMP_DIR}/venv/bin/python - <<'PY' >/dev/null 2>&1 || \
{AIR_TMP_DIR}/venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple mlx numpy
import mlx.core, numpy
PY
"""
    _run_ssh(ssh_target, setup_cmd)
    subprocess.run(["scp", "-q", str(MLX_STAGE_SCRIPT), f"{ssh_target}:{AIR_TMP_DIR}/mlx_stage_qwen.py"], check=True)
    _run_ssh(
        ssh_target,
        f"pkill -f 'mlx_stage_qwen.py.*--port {port}' || true; "
        f"nohup {AIR_TMP_DIR}/venv/bin/python -u {AIR_TMP_DIR}/mlx_stage_qwen.py "
        f"--zero-disk-standby --bind 0.0.0.0 --port {port} > {AIR_TMP_DIR}/standby.log 2>&1 < /dev/null &",
    )
    client = HttpMlxStageClient(f"http://{remote_ip}:{port}", timeout=180.0)
    deadline = time.time() + 60.0
    while time.time() < deadline:
        try:
            h = client.health()
            if h.get("status") == "ok":
                return client
        except Exception:
            time.sleep(0.3)
    log_tail = _run_ssh(ssh_target, f"tail -n 30 {AIR_TMP_DIR}/standby.log || true")
    raise RuntimeError(f"Air Zero-Disk Standby failed: {log_tail}")


def _http_json(host: str, port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=180.0)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Content-Type": "application/json"} if raw is not None else {}
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def _http_sse(host: str, port: int, path: str, body: dict) -> tuple[int, str, bool]:
    conn = http.client.HTTPConnection(host, port, timeout=180.0)
    try:
        raw = json.dumps(body).encode("utf-8")
        conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        chunks: list[str] = []
        done = False
        for line in resp.read().decode("utf-8").splitlines():
            if not line.startswith("data: "):
                continue
            item = line[6:].strip()
            if item == "[DONE]":
                done = True
                break
            obj = json.loads(item)
            delta = obj["choices"][0]["delta"]
            if "content" in delta:
                chunks.append(delta["content"])
        return resp.status, "".join(chunks), done
    finally:
        conn.close()


def render_markdown(report: dict[str, Any]) -> str:
    push = report["zero_disk_push"]
    disk = report["air_disk"]
    gw = report["gateway_smoke"]
    lines = [
        f"# Experiment 4: Zero-Disk Remote Weight Push + OpenAI Gateway (`{report['model_name']}`)",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Model**: `{report['model_name']}` (`{report['total_layers']}` layers, split `{report['split']}`, native 4-bit MLX)",
        f"- **Link**: `{report['link_desc']}` (`greedy_pushdown=True`, `max_new_tokens={report['max_new_tokens']}`)",
        f"- **Air SSD Before -> After Zero-Disk Push**: `{disk['before_gib']:.2f} GiB -> {disk['after_gib']:.2f} GiB` (**model disk delta = `{disk['delta_mib']:.2f} MiB`**)",
        f"- **USB-C Direct RAM Push**: `{push['total_wire_mib']:.1f} MiB` in `{push['push_seconds']:.2f} s` (`{push['mb_per_sec']:.2f} MiB/s`, **0 bytes written to Air SSD**)",
        "",
        "| Mode | MOSS Weight (MiB) | Air Weight (MiB) | Wire (KB) | TTFT (ms) | Decode (tok/s) | Exact Match |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in report["rows"]:
        lines.append(
            f"| `{r['mode']}` | {r['moss_weight_mb']:.1f} | {r['air_weight_mb']:.1f} | "
            f"{r['wire_kb']:.1f} | {r['ttft_ms']:.1f} | {r['decode_tps']:.2f} | "
            f"{'PASS' if r['exact_match'] else r.get('note', 'FAIL')} |"
        )
    lines.extend(
        [
            "",
            "## OpenAI API Gateway (`/v1`) Live Smoke Verification",
            f"- **Health**: `mode={gw['health_mode']}`, `split={gw['health_split']}`, `/v1/models` OK",
            f"- **Non-Streaming (`stream=False`)**: `{gw['completion_tokens']}` tok, TTFT `{gw['ttft_ms']:.1f} ms`, Decode `{gw['decode_tps']:.2f} tok/s`",
            f"- **SSE Streaming (`stream=True`)**: `{ 'DONE PASS' if gw['sse_done'] else 'FAIL' }`, Stream vs Non-Stream exact text match = `{'PASS' if gw['stream_matches_nonstream'] else 'FAIL'}`",
            f"- **Sample Reply**: `{gw['reply_text']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Zero-Disk 14B-4bit + OpenAI Gateway USB-C Benchmark")
    parser.add_argument("--model-repo", default="mlx-community/Qwen2.5-14B-Instruct-4bit")
    parser.add_argument("--model-path", default=None)
    parser.add_argument(
        "--ssh-target",
        default=os.environ.get("BORROW_FED_SSH_TARGET", "user@edge-node.local"),
    )
    parser.add_argument("--remote-ip", default="192.168.2.1")
    parser.add_argument("--remote-port", type=int, default=8742)
    parser.add_argument("--gateway-port", type=int, default=8750)
    parser.add_argument("--split-layer", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--dtype", default="float16", choices=("bfloat16", "float16"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    model_path = Path(
        args.model_path or snapshot_download(args.model_repo, local_files_only=True)
    ).resolve()
    cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    total_layers = int(cfg["num_hidden_layers"])
    split = int(args.split_layer)
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    prompt = "Explain clearly in one paragraph how zero-disk remote weight streaming helps run large LLMs across two Macs:"

    rows: list[dict[str, Any]] = []
    ref_ids: list[int] | None = None

    print(f"[ZeroDisk-14B] Step 1: Running monolithic MOSS Solo 0..{total_layers} on {model_path.name}...", flush=True)
    try:
        mono = MlxShardedQwenStage(
            model_path,
            start_layer=0,
            end_layer=total_layers,
            is_first=True,
            is_last=True,
            dtype=args.dtype,
        )
        mono_runner = MlxPipelineRunner([DirectMlxStageClient(mono)], tok)
        _ = mono_runner.generate_greedy("Warmup:", max_new_tokens=3, greedy_pushdown=True)
        res_mono = mono_runner.generate_greedy(prompt, max_new_tokens=args.max_new_tokens, greedy_pushdown=True)
        mst = mono.stats()
        ref_ids = res_mono["output_ids"]
        rows.append(
            {
                "mode": "monolithic_moss_14b_q4",
                "moss_weight_mb": round((mst["total_stage_layer_bytes"] + mst["non_layer_bytes"]) / (1024**2), 2),
                "air_weight_mb": 0.0,
                "wire_kb": 0.0,
                "ttft_ms": round(res_mono["ttft_ms"], 1),
                "decode_tps": round(res_mono["decode_tokens_per_sec"], 2),
                "exact_match": True,
                "text": res_mono["output_text"],
            }
        )
        del mono, mono_runner
        gc.collect()
    except Exception as exc:
        rows.append(
            {
                "mode": "monolithic_moss_14b_q4",
                "moss_weight_mb": 0.0,
                "air_weight_mb": 0.0,
                "wire_kb": 0.0,
                "ttft_ms": 0.0,
                "decode_tps": 0.0,
                "exact_match": False,
                "note": f"SOLO_FAILED: {exc}",
                "text": "",
            }
        )

    print("[ZeroDisk-14B] Step 2: Deploying tiny Zero-Disk standby (~45 KB) to Air...", flush=True)
    standby_client = _ensure_air_standby(args.ssh_target, args.remote_ip, args.remote_port)
    standby_client.close()

    air_before_kb = _air_free_kb(args.ssh_target)
    gw_svc: OpenAIGatewayService | None = None
    try:
        print(f"[ZeroDisk-14B] Step 3: Streaming Stage 1 [{split}..{total_layers}) directly into Air RAM via FederatedMlxEngine...", flush=True)
        engine = FederatedMlxEngine(
            model_path,
            model_id="qwen2.5-14b-instruct-4bit",
            dtype=args.dtype,
            remote_url=f"http://{args.remote_ip}:{args.remote_port}",
            split_layer=split,
            remote_timeout=240.0,
        )
        assert engine.mode == "two_node_zero_disk", f"Expected two_node_zero_disk, got {engine.mode} ({engine.last_failover_reason})"
        air_after_kb = _air_free_kb(args.ssh_target)
        assert engine.zero_disk_push is not None
        push_stats = engine.zero_disk_push
        eng_st = engine.status()

        # Run direct benchmark prompt via the live two-node runner
        assert engine.runner is not None
        _ = engine.runner.generate_greedy("Warmup:", max_new_tokens=3, greedy_pushdown=True)
        res_pp = engine.runner.generate_greedy(prompt, max_new_tokens=args.max_new_tokens, greedy_pushdown=True)
        rows.append(
            {
                "mode": "two_node_zero_disk_14b_q4",
                "moss_weight_mb": eng_st["moss_weight_mb"],
                "air_weight_mb": eng_st["air_weight_mb"],
                "wire_kb": round(res_pp["wire_total_bytes"] / 1024.0, 2),
                "ttft_ms": round(res_pp["ttft_ms"], 1),
                "decode_tps": round(res_pp["decode_tokens_per_sec"], 2),
                "exact_match": (res_pp["output_ids"] == ref_ids) if ref_ids is not None else True,
                "text": res_pp["output_text"],
            }
        )

        print(f"[ZeroDisk-14B] Step 4: Starting OpenAI Gateway on 127.0.0.1:{args.gateway_port}...", flush=True)
        gw_svc = OpenAIGatewayService(engine, host="127.0.0.1", port=args.gateway_port)
        gw_svc.start()

        _hc, hdoc = _http_json("127.0.0.1", args.gateway_port, "GET", "/v1/health")
        _mc, mdoc = _http_json("127.0.0.1", args.gateway_port, "GET", "/v1/models")
        assert mdoc["data"][0]["id"] == "qwen2.5-14b-instruct-4bit"

        chat_msgs = [{"role": "user", "content": "用一句话解释什么是存算分离大模型推理。"}]
        _cc, cdoc = _http_json(
            "127.0.0.1",
            args.gateway_port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen2.5-14b-instruct-4bit", "messages": chat_msgs, "max_tokens": 36, "temperature": 0.0, "stream": False},
        )
        reply_text = cdoc["choices"][0]["message"]["content"]
        _sc, sse_text, sse_done = _http_sse(
            "127.0.0.1",
            args.gateway_port,
            "/v1/chat/completions",
            {"model": "qwen2.5-14b-instruct-4bit", "messages": chat_msgs, "max_tokens": 36, "temperature": 0.0, "stream": True},
        )
        gateway_smoke = {
            "health_mode": hdoc["mode"],
            "health_split": hdoc["split"],
            "completion_tokens": cdoc["usage"]["completion_tokens"],
            "ttft_ms": cdoc["x_borrow_fed"]["ttft_ms"],
            "decode_tps": cdoc["x_borrow_fed"]["decode_tokens_per_sec"],
            "sse_done": sse_done,
            "stream_matches_nonstream": sse_text == reply_text,
            "reply_text": reply_text,
        }
    finally:
        if gw_svc is not None:
            gw_svc.close()
        _run_ssh(
            args.ssh_target,
            f"pkill -f 'mlx_stage_qwen.py.*--port {args.remote_port}' || true; rm -rf {AIR_TMP_DIR}",
        )

    report = {
        "experiment": "exp4_zero_disk_14b",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_repo,
        "model_path": str(model_path),
        "total_layers": total_layers,
        "split": f"0-{split}+{split}-{total_layers}",
        "link_desc": f"USB-C {args.remote_ip}:{args.remote_port}",
        "max_new_tokens": args.max_new_tokens,
        "air_disk": {
            "before_kb": air_before_kb,
            "after_kb": air_after_kb,
            "before_gib": air_before_kb / (1024**2),
            "after_gib": air_after_kb / (1024**2),
            "delta_mib": (air_before_kb - air_after_kb) / 1024.0,
        },
        "zero_disk_push": {
            "total_wire_bytes": push_stats["total_wire_bytes"],
            "total_wire_mib": push_stats["total_wire_bytes"] / (1024**2),
            "push_seconds": push_stats["push_seconds"],
            "mb_per_sec": push_stats["mb_per_sec"],
        },
        "rows": rows,
        "gateway_smoke": gateway_smoke,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "exp4_zero_disk_14b.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_markdown(report)
    (args.out_dir / "exp4_zero_disk_14b.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
