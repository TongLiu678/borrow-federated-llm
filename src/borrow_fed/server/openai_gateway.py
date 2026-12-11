"""Pure-stdlib OpenAI-Compatible API Gateway for Borrow Federated LLM.

Exposes:
  - `GET  /v1/health`: Cluster & Zero-Disk weight split telemetry + failover state
  - `GET  /v1/models`: OpenAI model listing
  - `POST /v1/chat/completions`: Standard OpenAI Chat Completions (`stream=True` SSE & `stream=False`)

Automatic Two-Node <-> Solo Failover:
  - When `--remote-url` is provided and reachable in standby/ready state, Stage 1 layers
    are Zero-Disk streamed into the remote node's RAM (`push_stage_from_local_model`).
  - If the remote node is unreachable at startup OR disconnects / errors prior to the first
    output token, `FederatedMlxEngine` automatically falls back to `local_solo` on MOSS.
"""

from __future__ import annotations

import argparse
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import signal
import sys
import threading
import time
from typing import Any, Iterator

from transformers import AutoTokenizer

_MLX_IMPORT_ERROR: ImportError | None = None
try:
    from borrow_fed.exp2_hybrid_pp.mlx_stage_qwen import (
        DirectMlxStageClient,
        HttpMlxStageClient,
        MlxPipelineRunner,
        MlxShardedQwenStage,
        push_stage_from_local_model,
    )
except ImportError as _exc:
    _MLX_IMPORT_ERROR = _exc
    DirectMlxStageClient = None  # type: ignore[assignment]
    HttpMlxStageClient = None  # type: ignore[assignment]
    MlxPipelineRunner = None  # type: ignore[assignment]
    MlxShardedQwenStage = None  # type: ignore[assignment]
    push_stage_from_local_model = None  # type: ignore[assignment]
from borrow_fed.telemetry import TelemetryLogger


_HEALTH_ROUTE = re.compile(r"^/v1/health/?$")
_MODELS_ROUTE = re.compile(r"^/v1/models/?$")
_CHAT_ROUTE = re.compile(r"^/v1/chat/completions/?$")


class FederatedMlxEngine:
    """Thread-safe Federated Pure-MLX inference engine with Zero-Disk remote push and auto-failover."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_id: str | None = None,
        dtype: str = "bfloat16",
        bits: int | None = None,
        group_size: int = 64,
        remote_url: str | None = None,
        split_layer: int | None = None,
        remote_timeout: float = 180.0,
        probe_timeout: float = 3.0,
    ) -> None:
        if _MLX_IMPORT_ERROR is not None:
            raise ImportError(
                "FederatedMlxEngine requires Apple Silicon optional dependencies ('pip install -e .[mlx]')"
            ) from _MLX_IMPORT_ERROR
        self.model_path = Path(model_path).resolve()
        self.cfg = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        self.total_layers = int(self.cfg["num_hidden_layers"])
        self.model_id = model_id or self.model_path.parent.parent.name.replace("models--", "").replace("--", "/")
        self.dtype = dtype
        self.bits = bits
        self.group_size = int(group_size)
        self.remote_url = remote_url.rstrip("/") if remote_url else None
        self.remote_timeout = float(remote_timeout)
        self.probe_timeout = float(probe_timeout)

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        self._gen_lock = threading.Lock()
        self.remote_client: HttpMlxStageClient | None = None
        self.stages: list[MlxShardedQwenStage] = []
        self.runner: MlxPipelineRunner | None = None
        self.mode = "uninitialized"
        self.split_layer: int | None = split_layer
        self.zero_disk_push: dict[str, Any] | None = None
        self.requests_served = 0
        self.failover_count = 0
        self.last_failover_reason: str | None = None

        self._init_backend()

    def _init_backend(self) -> None:
        if self.remote_url:
            probe = HttpMlxStageClient(self.remote_url, timeout=self.probe_timeout)
            try:
                h = probe.health()
                probe.close()
                if h.get("status") == "ok":
                    split = (
                        int(self.split_layer)
                        if self.split_layer is not None
                        else max(1, min(self.total_layers - 1, round(self.total_layers * 2 / 3)))
                    )
                    self.split_layer = split
                    remote_client = HttpMlxStageClient(self.remote_url, timeout=self.remote_timeout)
                    self.zero_disk_push = push_stage_from_local_model(
                        remote_client,
                        self.model_path,
                        start_layer=split,
                        end_layer=self.total_layers,
                        is_first=False,
                        is_last=True,
                        dtype=self.dtype,
                        bits=self.bits,
                        group_size=self.group_size,
                    )
                    stage0 = MlxShardedQwenStage(
                        self.model_path,
                        start_layer=0,
                        end_layer=split,
                        is_first=True,
                        is_last=False,
                        dtype=self.dtype,
                        bits=self.bits,
                        group_size=self.group_size,
                    )
                    self.remote_client = remote_client
                    self.stages = [stage0]
                    self.runner = MlxPipelineRunner([DirectMlxStageClient(stage0), remote_client], self.tokenizer)
                    self.mode = "two_node_zero_disk"
                    return
            except Exception as exc:
                self.last_failover_reason = f"startup_probe_failed: {exc}"
                try:
                    probe.close()
                except Exception:
                    pass

        self._load_local_solo()

    def _load_local_solo(self) -> None:
        self.remote_client = None
        self.zero_disk_push = None
        self.split_layer = self.total_layers
        solo = MlxShardedQwenStage(
            self.model_path,
            start_layer=0,
            end_layer=self.total_layers,
            is_first=True,
            is_last=True,
            dtype=self.dtype,
            bits=self.bits,
            group_size=self.group_size,
        )
        self.stages = [solo]
        self.runner = MlxPipelineRunner([DirectMlxStageClient(solo)], self.tokenizer)
        self.mode = "local_solo"

    def _failover_to_local_solo(self, reason: str) -> None:
        if self.runner is not None and hasattr(self.runner, "clear_prefix_cache"):
            try:
                self.runner.clear_prefix_cache()
            except Exception:
                pass
        if self.remote_client is not None:
            try:
                self.remote_client.close()
            except Exception:
                pass
        self.remote_client = None
        self.stages.clear()
        self.runner = None
        gc.collect()
        self.failover_count += 1
        self.last_failover_reason = reason
        self._load_local_solo()

    def format_messages(self, messages: list[dict[str, Any]]) -> list[int]:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return [int(x) for x in self.tokenizer.encode(rendered, add_special_tokens=False)]
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        parts.append("assistant:")
        return [int(x) for x in self.tokenizer.encode("\n".join(parts))]

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: list[str] | str | None = None,
    ) -> tuple[int, Iterator[dict[str, Any]]]:
        prompt_ids = self.format_messages(messages)
        if isinstance(stop, str):
            stop_list = [stop]
        elif isinstance(stop, list):
            stop_list = [str(s) for s in stop if s]
        else:
            stop_list = []

        def _gen() -> Iterator[dict[str, Any]]:
            with self._gen_lock:
                assert self.runner is not None
                emitted_any = False
                did_failover = False
                try:
                    for item in self.runner.generate_stream(
                        prompt_ids,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        stop_sequences=stop_list,
                        greedy_pushdown=True,
                    ):
                        emitted_any = True
                        step_out = dict(item)
                        step_out["failover_triggered"] = False
                        yield step_out
                    self.requests_served += 1
                    return
                except Exception as exc:
                    if emitted_any or self.mode != "two_node_zero_disk":
                        raise
                    did_failover = True
                    self._failover_to_local_solo(f"runtime_failover: {exc}")

                # Retry seamlessly on freshly loaded local_solo
                assert self.runner is not None
                for item in self.runner.generate_stream(
                    prompt_ids,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    stop_sequences=stop_list,
                    greedy_pushdown=True,
                ):
                    step_out = dict(item)
                    step_out["failover_triggered"] = did_failover
                    yield step_out
                self.requests_served += 1

        return len(prompt_ids), _gen()

    def status(self) -> dict[str, Any]:
        moss_mb = 0.0
        if self.stages:
            st0 = self.stages[0].stats()
            moss_mb = (st0["total_stage_layer_bytes"] + st0["non_layer_bytes"]) / (1024**2)
        air_mb = 0.0
        if self.zero_disk_push and "stage_stats" in self.zero_disk_push:
            st1 = self.zero_disk_push["stage_stats"]
            air_mb = (st1["total_stage_layer_bytes"] + st1["non_layer_bytes"]) / (1024**2)
        split_str = (
            f"0-{self.split_layer}+{self.split_layer}-{self.total_layers}"
            if self.mode == "two_node_zero_disk"
            else f"0-{self.total_layers}"
        )
        return {
            "status": "ok",
            "mode": self.mode,
            "model_id": self.model_id,
            "model_path": str(self.model_path),
            "total_layers": self.total_layers,
            "split": split_str,
            "moss_weight_mb": round(moss_mb, 2),
            "air_weight_mb": round(air_mb, 2),
            "zero_disk_push": self.zero_disk_push,
            "requests_served": self.requests_served,
            "failover_count": self.failover_count,
            "last_failover_reason": self.last_failover_reason,
        }

    def close(self) -> None:
        if self.runner is not None and hasattr(self.runner, "clear_prefix_cache"):
            try:
                self.runner.clear_prefix_cache()
            except Exception:
                pass
        if self.remote_client is not None:
            self.remote_client.close()


class _GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        addr: tuple[str, int],
        engine: FederatedMlxEngine,
        telemetry: TelemetryLogger | None = None,
    ):
        self.engine = engine
        self.telemetry = telemetry
        super().__init__(addr, _GatewayHandler)


class _GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, doc: dict[str, Any]) -> None:
        raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors_headers()
        self.end_headers()

    def _record_telemetry(
        self,
        *,
        comp_id: str,
        model_name: str,
        stream: bool,
        prompt_tokens: int,
        completion_tokens: int,
        ttft_ms: float,
        decode_tps: float,
        total_ms: float,
        wire_bytes: int,
        finish_reason: str | None,
        failovers_before: int,
        prefix_cached_tokens: int = 0,
        failover_triggered: bool | None = None,
        error: str = "",
    ) -> None:
        logger = getattr(self.server, "telemetry", None)
        if logger is None:
            return
        failover_now = int(getattr(self.server.engine, "failover_count", 0))
        eff_failover = bool(failover_triggered) if failover_triggered is not None else (failover_now > failovers_before)
        logger.record(
            {
                "event": "chat_completion",
                "request_id": comp_id,
                "model": model_name,
                "mode": getattr(self.server.engine, "mode", "unknown"),
                "stream": bool(stream),
                "prompt_tokens": int(prompt_tokens),
                "prefix_cached_tokens": int(prefix_cached_tokens),
                "completion_tokens": int(completion_tokens),
                "ttft_ms": round(float(ttft_ms), 2),
                "decode_tokens_per_sec": round(float(decode_tps), 2),
                "total_ms": round(float(total_ms), 2),
                "wire_bytes": int(wire_bytes),
                "finish_reason": finish_reason,
                "failover_triggered": eff_failover,
                "failover_count": failover_now,
                "error": error or None,
            }
        )

    def do_GET(self) -> None:
        if _HEALTH_ROUTE.match(self.path):
            health = dict(self.server.engine.status())
            telemetry = getattr(self.server, "telemetry", None)
            health["telemetry_log"] = str(telemetry.path) if telemetry is not None else None
            self._send_json(200, health)
            return
        if _MODELS_ROUTE.match(self.path):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.engine.model_id,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "borrow-federated-llm",
                        }
                    ],
                },
            )
            return
        self._send_json(404, {"error": {"message": "Not found", "type": "not_found"}})

    def do_POST(self) -> None:
        if not _CHAT_ROUTE.match(self.path):
            self._send_json(404, {"error": {"message": "Not found", "type": "not_found"}})
            return
        comp_id = f"chatcmpl-{secrets.token_hex(8)}"
        model_name = getattr(self.server.engine, "model_id", "unknown")
        stream = False
        prompt_tokens = 0
        prefix_cached_tokens = 0
        completion_tokens = 0
        ttft_ms = 0.0
        wire_bytes = 0
        finish_reason: str | None = None
        failovers_before = int(getattr(self.server.engine, "failover_count", 0))
        step_failover: bool | None = None
        headers_sent = False
        t0 = time.perf_counter()
        t_first_token: float | None = None
        telemetry_recorded = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages") or [{"role": "user", "content": str(req.get("prompt", ""))}]
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 256)
            temperature = float(req.get("temperature", 0.0))
            stream = bool(req.get("stream", False))
            stop = req.get("stop")
            model_name = str(req.get("model") or model_name)
            created = int(time.time())

            prompt_tokens, gen_iter = self.server.engine.stream_chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._cors_headers()
                self.end_headers()
                headers_sent = True
                self.close_connection = True

                first_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

                last_reason: str | None = None
                for step in gen_iter:
                    completion_tokens += 1
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    if "failover_triggered" in step:
                        step_failover = bool(step_failover) or bool(step["failover_triggered"])
                    if step.get("ttft_ms") is not None:
                        ttft_ms = float(step["ttft_ms"])
                    if step.get("prefix_cached_tokens"):
                        prefix_cached_tokens = max(prefix_cached_tokens, int(step["prefix_cached_tokens"]))
                    wire_bytes += int(step.get("wire_tx_bytes") or 0) + int(step.get("wire_rx_bytes") or 0)
                    last_reason = step["finish_reason"]
                    delta_obj: dict[str, Any] = {"content": step["delta_text"]} if step["delta_text"] else {}
                    chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": last_reason}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if last_reason is None:
                    end_chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    finish_reason = "stop"
                else:
                    finish_reason = str(last_reason)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                t_end = time.perf_counter()
                total_s = t_end - t0
                dec_s = max(t_end - t_first_token, 1e-9) if t_first_token is not None else max(total_s - (ttft_ms / 1000.0), 1e-9)
                dec_tps = max(0, completion_tokens - 1) / dec_s if completion_tokens > 1 else 0.0
                self._record_telemetry(
                    comp_id=comp_id,
                    model_name=model_name,
                    stream=True,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=ttft_ms,
                    decode_tps=dec_tps,
                    total_ms=total_s * 1000.0,
                    wire_bytes=wire_bytes,
                    finish_reason=finish_reason,
                    failovers_before=failovers_before,
                    prefix_cached_tokens=prefix_cached_tokens,
                    failover_triggered=step_failover,
                )
                telemetry_recorded = True
                return

            chunks: list[str] = []
            finish_reason = "stop"
            for step in gen_iter:
                completion_tokens += 1
                if t_first_token is None:
                    t_first_token = time.perf_counter()
                if "failover_triggered" in step:
                    step_failover = bool(step_failover) or bool(step["failover_triggered"])
                if step.get("ttft_ms") is not None:
                    ttft_ms = float(step["ttft_ms"])
                if step.get("prefix_cached_tokens"):
                    prefix_cached_tokens = max(prefix_cached_tokens, int(step["prefix_cached_tokens"]))
                wire_bytes += int(step.get("wire_tx_bytes") or 0) + int(step.get("wire_rx_bytes") or 0)
                chunks.append(step["delta_text"])
                if step["finish_reason"] is not None:
                    finish_reason = str(step["finish_reason"])
            t_end = time.perf_counter()
            total_s = t_end - t0
            dec_s = max(t_end - t_first_token, 1e-9) if t_first_token is not None else max(total_s - (ttft_ms / 1000.0), 1e-9)
            dec_tps = max(0, completion_tokens - 1) / dec_s if completion_tokens > 1 else 0.0

            self._record_telemetry(
                comp_id=comp_id,
                model_name=model_name,
                stream=False,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                decode_tps=dec_tps,
                total_ms=total_s * 1000.0,
                wire_bytes=wire_bytes,
                finish_reason=finish_reason,
                failovers_before=failovers_before,
                prefix_cached_tokens=prefix_cached_tokens,
                failover_triggered=step_failover,
            )
            telemetry_recorded = True
            self._send_json(
                200,
                {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(chunks)},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "x_borrow_fed": {
                        "mode": self.server.engine.mode,
                        "split": self.server.engine.status()["split"],
                        "ttft_ms": round(ttft_ms, 2),
                        "decode_tokens_per_sec": round(dec_tps, 2),
                        "wire_bytes": wire_bytes,
                        "failover_count": self.server.engine.failover_count,
                        "prefix_cached_tokens": prefix_cached_tokens,
                    },
                },
            )
        except Exception as exc:
            if not telemetry_recorded:
                self._record_telemetry(
                    comp_id=comp_id,
                    model_name=model_name,
                    stream=stream,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=ttft_ms,
                    decode_tps=0.0,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    wire_bytes=wire_bytes,
                    finish_reason=finish_reason,
                    failovers_before=failovers_before,
                    failover_triggered=step_failover,
                    error=str(exc),
                )
            if not headers_sent:
                self._send_json(500, {"error": {"message": str(exc), "type": "internal_error"}})
            else:
                try:
                    self.wfile.write(f"data: {json.dumps({'error': {'message': str(exc), 'type': 'internal_error'}}, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass


class OpenAIGatewayService:
    """Managed HTTP daemon wrapper for `FederatedMlxEngine`."""

    def __init__(
        self,
        engine: FederatedMlxEngine,
        host: str = "127.0.0.1",
        port: int = 8750,
        telemetry_log: str | Path | None = None,
    ) -> None:
        self.engine = engine
        self.telemetry = TelemetryLogger(telemetry_log) if telemetry_log else None
        self.server = _GatewayHTTPServer((host, int(port)), engine, telemetry=self.telemetry)
        bound_host, bound_port = self.server.server_address
        self.host = bound_host
        self.port = int(bound_port)
        self.base_url = f"http://{'127.0.0.1' if bound_host == '0.0.0.0' else bound_host}:{bound_port}"
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self.base_url

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.engine.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAI-Compatible Federated MLX API Gateway")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8750)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--bits", type=int, default=None, choices=(4, 8))
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--remote-url", default=None, help="Optional Seam B Zero-Disk standby URL (e.g. http://192.168.2.1:8742)")
    parser.add_argument("--split-layer", type=int, default=None)
    parser.add_argument(
        "--telemetry-log",
        default=os.environ.get("BORROW_FED_TELEMETRY_LOG"),
        help="Optional path to append JSONL Loop Engineering request telemetry",
    )
    args = parser.parse_args(argv)

    engine = FederatedMlxEngine(
        args.model_path,
        model_id=args.model_id,
        dtype=args.dtype,
        bits=args.bits,
        group_size=args.group_size,
        remote_url=args.remote_url,
        split_layer=args.split_layer,
    )
    svc = OpenAIGatewayService(
        engine,
        host=args.bind,
        port=args.port,
        telemetry_log=args.telemetry_log,
    )
    url = svc.start()
    st = engine.status()
    print(
        f"[Gateway] Listening on {url}/v1 (mode={st['mode']}, split={st['split']}, "
        f"moss={st['moss_weight_mb']:.1f} MiB, air={st['air_weight_mb']:.1f} MiB)",
        flush=True,
    )

    stop = False

    def _sig(_s, _f):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        while not stop:
            time.sleep(0.25)
    finally:
        svc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
