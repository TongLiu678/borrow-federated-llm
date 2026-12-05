"""Pure-MLX Metal Disaggregated Decode Worker (Zero PyTorch Dependency).

Runs on an edge Apple Silicon node (e.g., MacBook-Air.local) as the Decode half of
Experiment 3 (PD Disaggregation):
  - Receives a compact JSON `PdHandoffTicket` on `POST /v1/decode_handoff`
  - Fetches the borrowed `kv_block` from Seam A (local loopback RAM when Seam A is
    co-located on Air, or remote HTTP)
  - Injects the unpacked `(k, v)` tensors into `MlxShardedQwenStage` (full layers 0..N)
  - Runs autoregressive greedy decoding natively on Air's Apple M4 MLX Metal GPU!
"""

from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import signal
import sys
import threading
import time
from typing import Any
import urllib.parse

import mlx.core as mx

from borrow_fed.exp2_hybrid_pp.mlx_stage_qwen import (
    MlxShardedQwenStage,
    unpack_mx_kv_payload,
    unpack_mx_single_kv_layer,
)


_DECODE_ROUTE = re.compile(r"^/v1/decode_handoff$")
_HEALTH_ROUTE = re.compile(r"^/v1/health$")


class MlxDisaggregatedDecodeEngine:
    def __init__(
        self,
        model_path: str | Path,
        *,
        dtype: str = "float16",
        bits: int | None = None,
        group_size: int = 64,
    ) -> None:
        cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        self.num_layers = int(cfg["num_hidden_layers"])
        self.stage = MlxShardedQwenStage(
            model_path,
            start_layer=0,
            end_layer=self.num_layers,
            is_first=True,
            is_last=True,
            dtype=dtype,
            bits=bits,
            group_size=group_size,
        )
        self._lock = threading.Lock()
        self._conns: dict[tuple[str, int], http.client.HTTPConnection] = {}
        self._requests_served = 0

    def _seam_a_request(self, store_url: str, method: str, rel_path: str, token: str) -> bytes:
        parsed = urllib.parse.urlsplit(store_url.rstrip("/"))
        host = parsed.hostname or "127.0.0.1"
        port = int(parsed.port or 80)
        key = (host, port)
        full_path = f"{parsed.path.rstrip('/')}{rel_path}"
        hdrs = {"Authorization": f"Bearer {token}", "Connection": "keep-alive"}
        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._conns.get(key)
            if conn is None:
                conn = http.client.HTTPConnection(host, port, timeout=60.0)
                self._conns[key] = conn
            try:
                conn.request(method, full_path, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                if resp.getheader("Connection", "").lower() == "close":
                    conn.close()
                    self._conns.pop(key, None)
                if resp.status >= 400:
                    raise RuntimeError(f"Seam A {method} {full_path} failed ({resp.status})")
                return data
            except (OSError, http.client.HTTPException) as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                self._conns.pop(key, None)
                if attempt == 0:
                    continue
        raise RuntimeError(f"Seam A HTTP request failed: {last_exc}") from last_exc

    def _fetch_kv_from_seam_a(self, store_url: str, lease_id: str, token: str, kv_key: str) -> bytes:
        return self._seam_a_request(
            store_url, "GET", f"/v1/leases/{lease_id}/objects/kv_block/{kv_key}", token
        )

    def _delete_kv_from_seam_a(self, store_url: str, lease_id: str, token: str, kv_key: str) -> None:
        try:
            self._seam_a_request(
                store_url, "DELETE", f"/v1/leases/{lease_id}/objects/kv_block/{kv_key}", token
            )
        except Exception:
            pass

    def decode_handoff(self, ticket: dict[str, Any]) -> dict[str, Any]:
        req_id = str(ticket["req_id"])
        store_url = str(ticket["store_url"])
        lease_id = str(ticket["lease_id"])
        lease_token = str(ticket["lease_token"])
        kv_key = str(ticket["kv_key"])
        first_token_id = int(ticket["first_token_id"])
        past_len = int(ticket["prompt_tokens"])
        max_new_tokens = int(ticket["max_new_tokens"])
        cleanup_kv = bool(ticket.get("cleanup_kv", True))
        streaming_layers = bool(ticket.get("streaming_layers", False))

        with self._lock:
            t_get = time.perf_counter()
            if streaming_layers:
                n_layers = int(ticket.get("num_layers") or self.num_layers)
                caches: list[tuple[mx.array, mx.array] | None] = []
                for idx in range(n_layers):
                    payload = self._fetch_kv_from_seam_a(store_url, lease_id, lease_token, f"{kv_key}-L{idx}")
                    _lidx, kv_pair = unpack_mx_single_kv_layer(payload, self.stage.dtype)
                    caches.append(kv_pair)
            else:
                payload = self._fetch_kv_from_seam_a(store_url, lease_id, lease_token, kv_key)
                caches = list(unpack_mx_kv_payload(payload, self.stage.dtype))
            mx.eval(*[arr for pair in caches if pair is not None for arr in pair])
            get_s = time.perf_counter() - t_get

            sid = f"pd-{req_id}"
            self.stage._sessions[sid] = caches
            outputs = [first_token_id]
            next_tok = first_token_id
            cur_past = past_len

            t_dec = time.perf_counter()
            try:
                for _ in range(max(0, max_new_tokens - 1)):
                    inp = mx.array([[next_tok]], dtype=mx.int64)
                    _h, logits = self.stage.forward_stage(
                        sid,
                        input_ids=inp,
                        past_len=cur_past,
                        last_token_only=True,
                    )
                    assert logits is not None
                    next_arr = mx.argmax(logits[:, -1, :], axis=-1)
                    mx.eval(next_arr)
                    next_tok = int(next_arr.item())
                    outputs.append(next_tok)
                    cur_past += 1
            finally:
                self.stage.release_session(sid)
            dec_s = time.perf_counter() - t_dec

            if cleanup_kv:
                if streaming_layers:
                    n_layers = int(ticket.get("num_layers") or self.num_layers)
                    for idx in range(n_layers):
                        self._delete_kv_from_seam_a(store_url, lease_id, lease_token, f"{kv_key}-L{idx}")
                else:
                    self._delete_kv_from_seam_a(store_url, lease_id, lease_token, kv_key)

            self._requests_served += 1
            dec_tokens = max(0, len(outputs) - 1)
            tps = (dec_tokens / dec_s) if dec_s > 0 and dec_tokens > 0 else 0.0
            return {
                "req_id": req_id,
                "output_tokens": outputs,
                "kv_get_seconds": get_s,
                "decode_seconds": dec_s,
                "decode_tokens_per_sec": tps,
                "backend": "mlx_metal_remote",
            }


class _DecodeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], engine: MlxDisaggregatedDecodeEngine):
        self.engine = engine
        super().__init__(addr, _DecodeHandler)


class _DecodeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, doc: dict[str, Any]) -> None:
        raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if _HEALTH_ROUTE.match(self.path):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "backend": "mlx_metal_decode",
                    "requests_served": self.server.engine._requests_served,
                    "stage": self.server.engine.stage.stats(),
                },
            )
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            if _DECODE_ROUTE.match(self.path):
                ticket = json.loads(body.decode("utf-8"))
                res = self.server.engine.decode_handoff(ticket)
                self._send_json(200, res)
                return
            self._send_json(404, {"error": "not_found"})
        except Exception as exc:
            self._send_json(500, {"error": "internal_error", "detail": str(exc)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-MLX Metal Disaggregated Decode Worker (Exp 3)")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8744)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dtype", default="float16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--bits", type=int, default=None, choices=(4, 8))
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args(argv)

    engine = MlxDisaggregatedDecodeEngine(
        args.model_path, dtype=args.dtype, bits=args.bits, group_size=args.group_size
    )
    srv = _DecodeHTTPServer((args.bind, int(args.port)), engine)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    qtag = f", q={args.bits}bit" if args.bits else ""
    print(f"[Exp3:MLX-Decode] Listening on {args.bind}:{args.port} (dtype={args.dtype}, layers={engine.num_layers}{qtag})", flush=True)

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
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
