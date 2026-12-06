from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from borrow_fed.server.openai_gateway import OpenAIGatewayService
from borrow_fed.telemetry import TelemetryLogger, format_telemetry_report, summarize_telemetry


class _FakeGatewayEngine:
    def __init__(self) -> None:
        self.model_id = "fake-qwen"
        self.mode = "two_node_zero_disk"
        self.failover_count = 0
        self.trigger_failover_next = False
        self.trigger_error_next = False
        self.closed = False

    def status(self) -> dict:
        return {
            "status": "ok",
            "mode": self.mode,
            "model_id": self.model_id,
            "split": "0-16+16-32" if self.mode == "two_node_zero_disk" else "0-32",
            "moss_weight_mb": 100.0,
            "air_weight_mb": 50.0,
            "failover_count": self.failover_count,
        }

    def stream_chat(self, messages, *, max_tokens=256, temperature=0.0, stop=None):
        if self.trigger_error_next:
            self.trigger_error_next = False
            raise RuntimeError("simulated inference error")
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in messages) + 4

        def _iter():
            if self.trigger_failover_next:
                self.trigger_failover_next = False
                self.failover_count += 1
                self.mode = "local_solo"
            yield {
                "delta_text": "hello ",
                "ttft_ms": 12.5,
                "wire_tx_bytes": 128,
                "wire_rx_bytes": 64,
                "finish_reason": None,
            }
            yield {
                "delta_text": "world",
                "ttft_ms": None,
                "wire_tx_bytes": 64,
                "wire_rx_bytes": 32,
                "finish_reason": "stop",
            }

        return prompt_tokens, _iter()

    def close(self) -> None:
        self.closed = True


def test_telemetry_logger_and_summary_frictions(tmp_path: Path) -> None:
    log_path = tmp_path / "gw.jsonl"
    logger = TelemetryLogger(log_path)
    logger.record(
        {
            "event": "chat_completion",
            "stream": False,
            "prompt_tokens": 20,
            "completion_tokens": 12,
            "ttft_ms": 20.0,
            "decode_tokens_per_sec": 25.0,
            "wire_bytes": 512,
            "failover_triggered": False,
        }
    )
    logger.record(
        {
            "event": "chat_completion",
            "stream": True,
            "prompt_tokens": 30,
            "completion_tokens": 10,
            "ttft_ms": 25.0,
            "decode_tokens_per_sec": 2.1,
            "wire_bytes": 1024,
            "failover_triggered": True,
        }
    )
    logger.record(
        {
            "event": "chat_completion",
            "stream": False,
            "prompt_tokens": 25,
            "completion_tokens": 10,
            "ttft_ms": 280.0,
            "decode_tokens_per_sec": 18.0,
            "wire_bytes": 256,
            "failover_triggered": False,
        }
    )
    logger.record(
        {
            "event": "chat_completion",
            "stream": False,
            "prompt_tokens": 10,
            "completion_tokens": 0,
            "ttft_ms": 0.0,
            "decode_tokens_per_sec": 0.0,
            "wire_bytes": 0,
            "failover_triggered": False,
            "error": "worker connection reset",
        }
    )

    summary = summarize_telemetry(log_path)
    assert summary["requests_total"] == 4
    assert summary["stream_requests"] == 1
    assert summary["errors_total"] == 1
    assert summary["failover_events"] == 1
    assert summary["total_prompt_tokens"] == 85
    assert summary["total_completion_tokens"] == 32
    assert summary["total_wire_bytes"] == 1792
    assert summary["ttft_ms_p50"] == 25.0

    kinds = {f["kind"] for f in summary["frictions"]}
    assert {"failover_triggered", "request_error", "ttft_outlier", "low_throughput"} <= kinds

    md = format_telemetry_report(summary)
    assert "failover_triggered" in md
    assert "worker connection reset" in md

    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src
    proc = subprocess.run(
        [sys.executable, "-m", "borrow_fed.telemetry", "--log", str(log_path), "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["requests_total"] == 4


def test_gateway_http_records_stream_nonstream_failover_and_error(tmp_path: Path) -> None:
    log_path = tmp_path / "live_gw.jsonl"
    engine = _FakeGatewayEngine()
    try:
        svc = OpenAIGatewayService(engine, host="127.0.0.1", port=0, telemetry_log=log_path)
    except PermissionError:
        pytest.skip("Localhost socket bind not permitted in sandbox")

    svc.start()
    try:
        # 1. Health endpoint exposes telemetry_log
        conn = http.client.HTTPConnection("127.0.0.1", svc.port, timeout=10.0)
        try:
            conn.request("GET", "/v1/health")
        except PermissionError:
            conn.close()
            pytest.skip("Localhost socket connect not permitted in sandbox")
        resp = conn.getresponse()
        health = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200
        assert health["telemetry_log"] == str(log_path)

        # 2. Non-streaming completion
        conn = http.client.HTTPConnection("127.0.0.1", svc.port, timeout=10.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        r2 = conn.getresponse()
        body2 = json.loads(r2.read().decode("utf-8"))
        conn.close()
        assert r2.status == 200
        assert body2["choices"][0]["message"]["content"] == "hello world"

        # 3. Streaming SSE completion with failover
        engine.trigger_failover_next = True
        conn = http.client.HTTPConnection("127.0.0.1", svc.port, timeout=10.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "stream test"}], "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        r3 = conn.getresponse()
        raw_sse = r3.read().decode("utf-8")
        conn.close()
        assert r3.status == 200
        assert "data: [DONE]" in raw_sse

        # 4. Simulated error
        engine.trigger_error_next = True
        conn = http.client.HTTPConnection("127.0.0.1", svc.port, timeout=10.0)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "err"}], "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        r4 = conn.getresponse()
        r4.read()
        conn.close()
        assert r4.status == 500
    finally:
        svc.close()

    summary = summarize_telemetry(log_path)
    assert summary["requests_total"] == 3
    assert summary["stream_requests"] == 1
    assert summary["failover_events"] == 1
    assert summary["errors_total"] == 1
    assert summary["total_wire_bytes"] == 576


def test_telemetry_handles_corrupt_values_u2028_and_unwritable_dir(tmp_path: Path) -> None:
    log_path = tmp_path / "hardened.jsonl"
    logger = TelemetryLogger(log_path)
    # Non-JSON-serializable value + U+2028 Unicode line separator + explicit None ts must never raise or split line
    logger.record(
        {
            "ts": None,
            "event": "chat_completion",
            "stream": False,
            "prompt_tokens": 100,
            "prefix_cached_tokens": 150,  # exceeds prompt_tokens -> must clamp to 1.0
            "completion_tokens": 5,
            "ttft_ms": 15.0,
            "decode_tokens_per_sec": 30.0,
            "obj": object(),
        }
    )
    logger.record(
        {
            "ts": None,
            "event": "chat_completion",
            "stream": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "error": "diagnostic\u2028continued",
        }
    )
    # Malformed numeric / Infinity rows alongside valid row must not abort aggregation
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "chat_completion", "prompt_tokens": "N/A", "ttft_ms": "bad"}) + "\n")
        f.write('{"event": "chat_completion", "ttft_ms": Infinity, "decode_tokens_per_sec": NaN}\n')

    summary = summarize_telemetry(log_path)
    assert summary["requests_total"] == 4
    assert summary["errors_total"] == 1
    assert summary["prefix_cache_hit_rate"] == 1.0
    assert json.loads(json.dumps(summary))["ttft_ms_p50"] == 15.0

    # Unwritable path must be ignored safely (best-effort guarantee)
    file_as_dir = tmp_path / "not_a_dir"
    file_as_dir.write_text("x", encoding="utf-8")
    bad_logger = TelemetryLogger(file_as_dir / "nested.jsonl")
    bad_logger.record({"event": "chat_completion"})

