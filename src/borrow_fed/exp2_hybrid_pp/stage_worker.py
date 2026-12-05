"""Seam B: Stage Worker Service, Direct/HTTP Stage Clients, and Hybrid Pipeline Runner.

Provides:
  - `DirectStageClient`: in-process transport that still packs/unpacks activations
    through `borrow_fed.tensor_wire` and applies deterministic bandwidth/RTT shaping
    for sandboxed tests and LAN sweeps.
  - `StageWorkerService` + `HttpStageClient`: real persistent HTTP/1.1 worker daemon
    and keep-alive client exposing `POST /v1/forward`, `POST /v1/release`, and
    `GET /v1/health` for multi-machine `.local` execution (e.g., MOSS-2.local +
    MacBook-Air.local).
  - `HybridPipelineRunner`: end-to-end greedy generation across 1 or 2+ stages with
    per-stage latency, wire bytes, peak resident RAM, and Seam A prefetch telemetry.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import signal
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

import torch
from transformers import Qwen2Config

from ..leased_store import DirectLeasedTensorClient, LeasedTensorClient, LeasedTensorStore
from ..tensor_wire import pack_tensors, unpack_tensors
from .sharded_qwen import DEFAULT_QWEN_MODEL_PATH, ShardedQwenStage


_HEALTH_ROUTE = re.compile(r"^/v1/health$")
_FORWARD_ROUTE = re.compile(r"^/v1/forward$")
_RELEASE_ROUTE = re.compile(r"^/v1/release$")


def _shape_transfer_seconds(nbytes: int, bw_mbps: float | None, rtt_ms: float) -> float:
    delay = max(0.0, float(rtt_ms)) / 1000.0
    if bw_mbps is not None and bw_mbps > 0:
        delay += (nbytes * 8.0) / (float(bw_mbps) * 1_000_000.0)
    return delay


def _pack_forward_request(
    session_id: str,
    *,
    input_ids: torch.Tensor | None,
    hidden_states: torch.Tensor | None,
    past_len: int,
    last_token_only: bool,
    greedy_token_only: bool = False,
    compress: bool,
) -> bytes:
    tensors: dict[str, torch.Tensor] = {}
    if input_ids is not None:
        tensors["input_ids"] = input_ids
    if hidden_states is not None:
        tensors["hidden_states"] = hidden_states
    if not tensors:
        raise ValueError("forward request requires input_ids or hidden_states")
    return pack_tensors(
        tensors,
        metadata={
            "session_id": session_id,
            "past_len": int(past_len),
            "last_token_only": bool(last_token_only),
            "greedy_token_only": bool(greedy_token_only),
        },
        compress=compress,
    )


def _pack_forward_response(
    hidden_out: torch.Tensor,
    logits: torch.Tensor | None,
    *,
    stage: ShardedQwenStage,
    stage_compute_seconds: float,
    last_token_only: bool,
    greedy_token_only: bool = False,
    compress: bool,
) -> bytes:
    if stage.is_last and greedy_token_only and logits is not None:
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True).to(dtype=torch.int64)
        return pack_tensors(
            {"next_token": next_tok},
            metadata={
                "is_last": stage.is_last,
                "start_layer": stage.start_layer,
                "end_layer": stage.end_layer,
                "greedy_token_only": True,
                "stage_compute_seconds": float(stage_compute_seconds),
            },
            compress=compress,
        )

    out_hidden = (
        hidden_out[:, -1:, :]
        if (stage.is_last and last_token_only and hidden_out.shape[1] > 1)
        else hidden_out
    )
    tensors: dict[str, torch.Tensor] = {"hidden_states": out_hidden}
    if logits is not None:
        tensors["logits"] = logits
    return pack_tensors(
        tensors,
        metadata={
            "is_last": stage.is_last,
            "start_layer": stage.start_layer,
            "end_layer": stage.end_layer,
            "greedy_token_only": False,
            "stage_compute_seconds": float(stage_compute_seconds),
        },
        compress=compress,
    )


class DirectStageClient:
    """In-process Seam B stage client with real `tensor_wire` serialization & link shaping."""

    def __init__(
        self,
        stage: ShardedQwenStage,
        *,
        simulated_bw_mbps: float | None = None,
        simulated_rtt_ms: float = 0.0,
        compress: bool = False,
        output_device: str | torch.device = "cpu",
    ) -> None:
        self.stage = stage
        self.simulated_bw_mbps = simulated_bw_mbps
        self.simulated_rtt_ms = float(simulated_rtt_ms)
        self.compress = bool(compress)
        self.output_device = output_device

        self._lock = threading.Lock()
        self._requests = 0
        self._bytes_sent = 0
        self._bytes_received = 0
        self._link_wait_seconds = 0.0
        self._stage_compute_seconds = 0.0
        self._total_rpc_seconds = 0.0

    def forward(
        self,
        session_id: str,
        *,
        input_ids: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        past_len: int = 0,
        last_token_only: bool = False,
        greedy_token_only: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        t_rpc0 = time.perf_counter()
        req_payload = _pack_forward_request(
            session_id,
            input_ids=input_ids,
            hidden_states=hidden_states,
            past_len=past_len,
            last_token_only=last_token_only,
            greedy_token_only=greedy_token_only,
            compress=self.compress,
        )
        req_bytes = len(req_payload)

        # Unpack on the receiving stage's device (exercising full wire path)
        req_tensors, req_meta = unpack_tensors(req_payload, device=self.stage.device)

        t_stage0 = time.perf_counter()
        hidden_out, logits = self.stage.forward_stage(
            str(req_meta["session_id"]),
            input_ids=req_tensors.get("input_ids"),
            hidden_states=req_tensors.get("hidden_states"),
            past_len=int(req_meta["past_len"]),
            last_token_only=bool(req_meta.get("last_token_only", False)),
        )
        stage_elapsed = time.perf_counter() - t_stage0

        resp_payload = _pack_forward_response(
            hidden_out,
            logits,
            stage=self.stage,
            stage_compute_seconds=stage_elapsed,
            last_token_only=bool(req_meta.get("last_token_only", False)),
            greedy_token_only=bool(req_meta.get("greedy_token_only", False)),
            compress=self.compress,
        )
        resp_bytes = len(resp_payload)

        # Apply bidirectional link shaping (1 RTT + uplink/downlink serialization time)
        link_delay = _shape_transfer_seconds(req_bytes + resp_bytes, self.simulated_bw_mbps, self.simulated_rtt_ms)
        if link_delay > 0:
            time.sleep(link_delay)

        resp_tensors, _resp_meta = unpack_tensors(resp_payload, device=self.output_device)
        rpc_elapsed = time.perf_counter() - t_rpc0

        with self._lock:
            self._requests += 1
            self._bytes_sent += req_bytes
            self._bytes_received += resp_bytes
            self._link_wait_seconds += link_delay
            self._stage_compute_seconds += stage_elapsed
            self._total_rpc_seconds += rpc_elapsed

        if "next_token" in resp_tensors:
            return None, resp_tensors["next_token"]
        return resp_tensors.get("hidden_states"), resp_tensors.get("logits")

    def release_session(self, session_id: str) -> None:
        self.stage.release_session(session_id)

    def transport_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "transport": "direct_wire",
                "requests": self._requests,
                "bytes_sent": self._bytes_sent,
                "bytes_received": self._bytes_received,
                "wire_bytes_total": self._bytes_sent + self._bytes_received,
                "link_wait_seconds": self._link_wait_seconds,
                "stage_compute_seconds": self._stage_compute_seconds,
                "total_rpc_seconds": self._total_rpc_seconds,
                "simulated_bw_mbps": self.simulated_bw_mbps,
                "simulated_rtt_ms": self.simulated_rtt_ms,
                "compress": self.compress,
            }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "stage": self.stage.stats(),
            "transport": self.transport_stats(),
        }

    def close(self) -> None:
        return


class _StageHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], stage: ShardedQwenStage, compress_responses: bool = False):
        self.stage = stage
        self.compress_responses = bool(compress_responses)
        super().__init__(addr, _StageHandler)


class _StageHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        try:
            if _HEALTH_ROUTE.match(self.path):
                self._send_json(200, {"status": "ok", "stage": self.server.stage.stats()})
                return
            self._send_json(404, {"error": "not_found"})
        except Exception as exc:
            self._send_json(500, {"error": "internal_error", "detail": str(exc)})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""

            if _FORWARD_ROUTE.match(self.path):
                req_tensors, req_meta = unpack_tensors(body, device=self.server.stage.device)
                t0 = time.perf_counter()
                hidden_out, logits = self.server.stage.forward_stage(
                    str(req_meta["session_id"]),
                    input_ids=req_tensors.get("input_ids"),
                    hidden_states=req_tensors.get("hidden_states"),
                    past_len=int(req_meta.get("past_len", 0)),
                    last_token_only=bool(req_meta.get("last_token_only", False)),
                )
                elapsed = time.perf_counter() - t0
                resp_compress = self.server.compress_responses or (
                    self.headers.get("X-Borrow-Compress", "0") == "1"
                )
                resp_payload = _pack_forward_response(
                    hidden_out,
                    logits,
                    stage=self.server.stage,
                    stage_compute_seconds=elapsed,
                    last_token_only=bool(req_meta.get("last_token_only", False)),
                    greedy_token_only=bool(req_meta.get("greedy_token_only", False)),
                    compress=resp_compress,
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(resp_payload)))
                self.send_header("X-Borrow-Stage-Compute-Ms", f"{elapsed * 1000.0:.3f}")
                self.end_headers()
                self.wfile.write(resp_payload)
                return

            if _RELEASE_ROUTE.match(self.path):
                doc = json.loads(body.decode("utf-8")) if body else {}
                session_id = str(doc.get("session_id", ""))
                if not session_id:
                    self._send_json(400, {"error": "missing_session_id"})
                    return
                self.server.stage.release_session(session_id)
                self._send_json(200, {"released": True, "session_id": session_id})
                return

            self._send_json(404, {"error": "not_found"})
        except Exception as exc:
            self._send_json(500, {"error": "internal_error", "detail": str(exc)})


class StageWorkerService:
    """Persistent HTTP/1.1 Seam B stage worker daemon (loopback or LAN 0.0.0.0)."""

    def __init__(
        self,
        stage: ShardedQwenStage,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        compress_responses: bool = False,
    ) -> None:
        self.stage = stage
        self.server = _StageHTTPServer((host, int(port)), stage, compress_responses=compress_responses)
        bound_host, bound_port = self.server.server_address
        self.host = bound_host
        self.port = bound_port
        self.base_url = f"http://{'127.0.0.1' if bound_host == '0.0.0.0' else bound_host}:{bound_port}"
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        self._thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self.base_url

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class HttpStageClient:
    """Persistent keep-alive HTTP/1.1 client for remote Seam B stage workers."""

    def __init__(
        self,
        base_url: str,
        *,
        simulated_bw_mbps: float | None = None,
        simulated_rtt_ms: float = 0.0,
        timeout: float = 120.0,
        compress: bool = False,
        output_device: str | torch.device = "cpu",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid StageWorkerService URL: {base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")

        self.simulated_bw_mbps = simulated_bw_mbps
        self.simulated_rtt_ms = float(simulated_rtt_ms)
        self.timeout = float(timeout)
        self.compress = bool(compress)
        self.output_device = output_device

        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._requests = 0
        self._bytes_sent = 0
        self._bytes_received = 0
        self._link_wait_seconds = 0.0
        self._stage_compute_seconds = 0.0
        self._total_rpc_seconds = 0.0

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(self._host, self._port, timeout=self.timeout)
            else:
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        full_path = f"{self._base_path}{path}"
        hdrs = dict(headers or {})
        hdrs.setdefault("Connection", "keep-alive")
        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, full_path, body=body, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                return resp.status, resp_headers, data
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError) as exc:
                last_exc = exc
                self._reset_conn()
                if attempt == 1:
                    raise
        assert last_exc is not None
        raise last_exc

    def forward(
        self,
        session_id: str,
        *,
        input_ids: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        past_len: int = 0,
        last_token_only: bool = False,
        greedy_token_only: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        t_rpc0 = time.perf_counter()
        req_payload = _pack_forward_request(
            session_id,
            input_ids=input_ids,
            hidden_states=hidden_states,
            past_len=past_len,
            last_token_only=last_token_only,
            greedy_token_only=greedy_token_only,
            compress=self.compress,
        )
        req_bytes = len(req_payload)

        with self._lock:
            status, headers, resp_payload = self._request(
                "POST",
                "/v1/forward",
                body=req_payload,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-Borrow-Compress": "1" if self.compress else "0",
                },
            )

        if status != 200:
            raise RuntimeError(f"StageWorker /v1/forward failed ({status}): {resp_payload[:256]!r}")

        resp_bytes = len(resp_payload)
        link_delay = _shape_transfer_seconds(req_bytes + resp_bytes, self.simulated_bw_mbps, self.simulated_rtt_ms)
        if link_delay > 0:
            time.sleep(link_delay)

        resp_tensors, resp_meta = unpack_tensors(resp_payload, device=self.output_device)
        stage_elapsed = float(resp_meta.get("stage_compute_seconds", 0.0))
        if stage_elapsed == 0.0 and "x-borrow-stage-compute-ms" in headers:
            stage_elapsed = float(headers["x-borrow-stage-compute-ms"]) / 1000.0
        rpc_elapsed = time.perf_counter() - t_rpc0

        with self._lock:
            self._requests += 1
            self._bytes_sent += req_bytes
            self._bytes_received += resp_bytes
            self._link_wait_seconds += link_delay
            self._stage_compute_seconds += stage_elapsed
            self._total_rpc_seconds += rpc_elapsed

        if "next_token" in resp_tensors:
            return None, resp_tensors["next_token"]
        return resp_tensors.get("hidden_states"), resp_tensors.get("logits")

    def release_session(self, session_id: str) -> None:
        payload = json.dumps({"session_id": session_id}).encode("utf-8")
        with self._lock:
            status, _headers, resp = self._request(
                "POST",
                "/v1/release",
                body=payload,
                headers={"Content-Type": "application/json"},
            )
        if status != 200:
            raise RuntimeError(f"StageWorker /v1/release failed ({status}): {resp[:256]!r}")

    def transport_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "transport": "http_keepalive",
                "base_url": self.base_url,
                "requests": self._requests,
                "bytes_sent": self._bytes_sent,
                "bytes_received": self._bytes_received,
                "wire_bytes_total": self._bytes_sent + self._bytes_received,
                "link_wait_seconds": self._link_wait_seconds,
                "stage_compute_seconds": self._stage_compute_seconds,
                "total_rpc_seconds": self._total_rpc_seconds,
                "simulated_bw_mbps": self.simulated_bw_mbps,
                "simulated_rtt_ms": self.simulated_rtt_ms,
                "compress": self.compress,
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            status, _headers, resp = self._request("GET", "/v1/health")
        if status != 200:
            raise RuntimeError(f"StageWorker /v1/health failed ({status}): {resp[:256]!r}")
        doc = json.loads(resp.decode("utf-8"))
        doc["transport"] = self.transport_stats()
        return doc

    def close(self) -> None:
        with self._lock:
            self._reset_conn()


@dataclass
class GenerationResult:
    prompt_tokens: int
    generated_tokens: int
    generated_token_ids: list[int]
    full_token_ids: list[int]
    text: str
    ttft_seconds: float
    decode_seconds: float
    total_seconds: float
    decode_tokens_per_sec: float
    per_stage_latency_seconds: list[float]
    per_stage_wire_bytes: list[int]
    total_wire_bytes: int
    stage_stats: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HybridPipelineRunner:
    """Orchestrates end-to-end greedy generation across 1 or 2+ Seam B stage clients."""

    def __init__(self, stage_clients: list[Any], tokenizer: Any) -> None:
        if not stage_clients:
            raise ValueError("HybridPipelineRunner requires at least one stage client")
        self.stage_clients = list(stage_clients)
        self.tokenizer = tokenizer

    def _run_step(
        self,
        session_id: str,
        *,
        input_ids: torch.Tensor,
        past_len: int,
        per_stage_latency: list[float],
        greedy_pushdown: bool = False,
    ) -> torch.Tensor:
        hidden: torch.Tensor | None = None
        final_out: torch.Tensor | None = None
        last_idx = len(self.stage_clients) - 1
        for idx, client in enumerate(self.stage_clients):
            is_last = idx == last_idx
            t0 = time.perf_counter()
            if idx == 0:
                hidden, final_out = client.forward(
                    session_id,
                    input_ids=input_ids,
                    past_len=past_len,
                    last_token_only=is_last,
                    greedy_token_only=(is_last and greedy_pushdown),
                )
            else:
                hidden, final_out = client.forward(
                    session_id,
                    hidden_states=hidden,
                    past_len=past_len,
                    last_token_only=is_last,
                    greedy_token_only=(is_last and greedy_pushdown),
                )
            per_stage_latency[idx] += time.perf_counter() - t0
        if final_out is None:
            raise RuntimeError("Final pipeline stage did not return logits or next_token (check is_last=True)")
        return final_out

    def generate_greedy(
        self,
        prompt_or_ids: str | torch.Tensor,
        *,
        max_new_tokens: int = 16,
        session_id: str | None = None,
        stop_on_eos: bool = True,
        greedy_pushdown: bool = True,
    ) -> GenerationResult:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        if isinstance(prompt_or_ids, str):
            enc = self.tokenizer(prompt_or_ids, return_tensors="pt")
            input_ids = enc["input_ids"].to(dtype=torch.long)
        else:
            input_ids = prompt_or_ids.to(dtype=torch.long)
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)

        sid = session_id or ("sess-" + secrets.token_hex(8))
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_id, (list, tuple, set)):
            eos_set = {int(x) for x in eos_id}
        elif eos_id is not None:
            eos_set = {int(eos_id)}
        else:
            eos_set = set()

        wire_before = [int(c.transport_stats().get("wire_bytes_total", 0)) for c in self.stage_clients]
        per_stage_latency = [0.0 for _ in self.stage_clients]
        generated_ids: list[int] = []
        prompt_len = int(input_ids.shape[1])

        t_total0 = time.perf_counter()
        try:
            # Prefill step
            t_prefill0 = time.perf_counter()
            step_out = self._run_step(
                sid,
                input_ids=input_ids,
                past_len=0,
                per_stage_latency=per_stage_latency,
                greedy_pushdown=greedy_pushdown,
            )
            next_token = step_out if greedy_pushdown else step_out[:, -1, :].argmax(dim=-1, keepdim=True)
            ttft = time.perf_counter() - t_prefill0

            first_id = int(next_token.item())
            generated_ids.append(first_id)
            cur_past_len = prompt_len

            # Incremental decode steps
            t_decode0 = time.perf_counter()
            if not (stop_on_eos and first_id in eos_set):
                for _step in range(1, max_new_tokens):
                    step_out = self._run_step(
                        sid,
                        input_ids=next_token,
                        past_len=cur_past_len,
                        per_stage_latency=per_stage_latency,
                        greedy_pushdown=greedy_pushdown,
                    )
                    next_token = step_out if greedy_pushdown else step_out[:, -1, :].argmax(dim=-1, keepdim=True)
                    tok_id = int(next_token.item())
                    generated_ids.append(tok_id)
                    cur_past_len += 1
                    if stop_on_eos and tok_id in eos_set:
                        break
            decode_seconds = time.perf_counter() - t_decode0
        finally:
            for client in self.stage_clients:
                try:
                    client.release_session(sid)
                except Exception:
                    pass

        total_seconds = time.perf_counter() - t_total0
        wire_after = [int(c.transport_stats().get("wire_bytes_total", 0)) for c in self.stage_clients]
        per_stage_wire = [a - b for a, b in zip(wire_after, wire_before)]
        decode_tokens = max(0, len(generated_ids) - 1)
        decode_tps = (decode_tokens / decode_seconds) if decode_seconds > 0 and decode_tokens > 0 else 0.0

        full_ids = input_ids[0].tolist() + generated_ids
        text = self.tokenizer.decode(full_ids, skip_special_tokens=False)
        stage_stats = [c.health() for c in self.stage_clients]

        return GenerationResult(
            prompt_tokens=prompt_len,
            generated_tokens=len(generated_ids),
            generated_token_ids=generated_ids,
            full_token_ids=full_ids,
            text=text,
            ttft_seconds=ttft,
            decode_seconds=decode_seconds,
            total_seconds=total_seconds,
            decode_tokens_per_sec=decode_tps,
            per_stage_latency_seconds=per_stage_latency,
            per_stage_wire_bytes=per_stage_wire,
            total_wire_bytes=sum(per_stage_wire),
            stage_stats=stage_stats,
        )

    def generate_greedy_batch(
        self,
        input_ids_batch: torch.Tensor,
        *,
        max_new_tokens: int = 12,
        session_id: str | None = None,
        greedy_pushdown: bool = True,
    ) -> dict[str, Any]:
        """Run batched greedy generation `[B, S]` to measure weight-loading amortization."""
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        ids = input_ids_batch.to(dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        batch_size, prompt_len = int(ids.shape[0]), int(ids.shape[1])

        sid = session_id or ("batch-" + secrets.token_hex(8))
        wire_before = [int(c.transport_stats().get("wire_bytes_total", 0)) for c in self.stage_clients]
        per_stage_latency = [0.0 for _ in self.stage_clients]
        generated_cols: list[list[int]] = [[] for _ in range(batch_size)]

        t_total0 = time.perf_counter()
        try:
            t_prefill0 = time.perf_counter()
            step_out = self._run_step(
                sid,
                input_ids=ids,
                past_len=0,
                per_stage_latency=per_stage_latency,
                greedy_pushdown=greedy_pushdown,
            )
            next_tokens = step_out if greedy_pushdown else step_out[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
            ttft = time.perf_counter() - t_prefill0

            for b in range(batch_size):
                generated_cols[b].append(int(next_tokens[b, 0].item()))
            cur_past_len = prompt_len

            t_decode0 = time.perf_counter()
            for _step in range(1, max_new_tokens):
                step_out = self._run_step(
                    sid,
                    input_ids=next_tokens,
                    past_len=cur_past_len,
                    per_stage_latency=per_stage_latency,
                    greedy_pushdown=greedy_pushdown,
                )
                next_tokens = step_out if greedy_pushdown else step_out[:, -1, :].argmax(dim=-1, keepdim=True)
                for b in range(batch_size):
                    generated_cols[b].append(int(next_tokens[b, 0].item()))
                cur_past_len += 1
            decode_seconds = time.perf_counter() - t_decode0
        finally:
            for client in self.stage_clients:
                try:
                    client.release_session(sid)
                except Exception:
                    pass

        total_seconds = time.perf_counter() - t_total0
        wire_after = [int(c.transport_stats().get("wire_bytes_total", 0)) for c in self.stage_clients]
        per_stage_wire = [a - b for a, b in zip(wire_after, wire_before)]
        decode_steps = max(0, max_new_tokens - 1)
        agg_decode_tokens = batch_size * decode_steps
        agg_decode_tps = (agg_decode_tokens / decode_seconds) if decode_seconds > 0 and agg_decode_tokens > 0 else 0.0
        per_seq_decode_tps = (decode_steps / decode_seconds) if decode_seconds > 0 and decode_steps > 0 else 0.0
        stage_stats = [c.health() for c in self.stage_clients]

        return {
            "batch_size": batch_size,
            "prompt_tokens": prompt_len,
            "max_new_tokens": max_new_tokens,
            "generated_token_ids_per_seq": generated_cols,
            "ttft_seconds": ttft,
            "decode_seconds": decode_seconds,
            "total_seconds": total_seconds,
            "aggregate_decode_tokens_per_sec": agg_decode_tps,
            "per_seq_decode_tokens_per_sec": per_seq_decode_tps,
            "per_stage_latency_seconds": per_stage_latency,
            "per_stage_wire_bytes": per_stage_wire,
            "total_wire_bytes": sum(per_stage_wire),
            "stage_stats": stage_stats,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Borrow Federated Seam B Stage Worker Daemon")
    parser.add_argument("--role", default="stage1", help="Informational worker role label (e.g. stage0, stage1)")
    parser.add_argument("--bind", default="0.0.0.0", help="Bind host (e.g. 0.0.0.0 for .local LAN)")
    parser.add_argument("--port", type=int, default=8742, help="Bind port")
    parser.add_argument("--model-path", default=DEFAULT_QWEN_MODEL_PATH, help="Local HuggingFace Qwen2 snapshot path")
    parser.add_argument("--start-layer", type=int, required=True, help="Inclusive start layer index")
    parser.add_argument("--end-layer", type=int, required=True, help="Exclusive end layer index")
    parser.add_argument("--is-first", action="store_true", help="Force is_first=True (auto-true when start-layer==0)")
    parser.add_argument("--is-last", action="store_true", help="Force is_last=True (auto-true when end-layer==num_layers)")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, mps, cuda")
    parser.add_argument("--dtype", default=None, help="Optional dtype override: bfloat16, float16, float32")
    parser.add_argument("--max-resident-layers", type=int, default=None, help="Sub-RAM resident layer cap")
    parser.add_argument("--lease-url", default=None, help="Optional Seam A HTTP base URL (e.g. http://MOSS-2.local:8740)")
    parser.add_argument("--lease-dir", type=Path, default=None, help="Optional local Seam A directory if --lease-url unset")
    parser.add_argument("--no-prefetch", action="store_true", help="Disable Seam A async layer prefetching")
    parser.add_argument("--compress-responses", action="store_true", help="Enable zlib compression on responses")
    parser.add_argument("--peer", default=None, help="Optional peer stage URL (informational/mesh metadata)")
    args = parser.parse_args(argv)

    cfg = Qwen2Config.from_pretrained(str(args.model_path))
    is_first = bool(args.is_first or args.start_layer == 0)
    is_last = bool(args.is_last or args.end_layer == int(cfg.num_hidden_layers))

    lease_client: Any | None = None
    if args.lease_url:
        lease_client = LeasedTensorClient(args.lease_url)
    elif args.lease_dir is not None:
        store = LeasedTensorStore(args.lease_dir)
        lease_client = DirectLeasedTensorClient(store)

    stage = ShardedQwenStage(
        model_path=args.model_path,
        start_layer=args.start_layer,
        end_layer=args.end_layer,
        is_first=is_first,
        is_last=is_last,
        device=args.device,
        dtype=args.dtype,
        max_resident_layers=args.max_resident_layers,
        lease_client=lease_client,
        enable_prefetch=not args.no_prefetch,
    )
    service = StageWorkerService(
        stage,
        host=args.bind,
        port=args.port,
        compress_responses=args.compress_responses,
    )
    url = service.start()
    print(
        f"[Seam B:{args.role}] StageWorkerService listening on {args.bind}:{service.port} "
        f"(local url: {url}, layers=[{args.start_layer},{args.end_layer}), "
        f"device={stage.device}, dtype={stage.dtype}, max_resident={stage.max_resident_layers}, "
        f"peer={args.peer})",
        flush=True,
    )

    stop = False

    def _handle(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)
    try:
        while not stop:
            time.sleep(0.25)
    finally:
        service.close()
        stage.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
