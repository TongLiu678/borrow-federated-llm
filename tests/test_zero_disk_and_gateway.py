"""Tests for Zero-Disk remote weight push, uint32 wire roundtrip, OpenAI gateway & auto-failover."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import threading

import mlx.core as mx
import numpy as np
import pytest
from transformers import AutoTokenizer

from borrow_fed.exp1_kv_borrow.kv_runtime import DEFAULT_MODEL_PATH
from borrow_fed.exp2_hybrid_pp.mlx_stage_qwen import (
    DirectMlxStageClient,
    HttpMlxStageClient,
    MlxPipelineRunner,
    MlxShardedQwenStage,
    _MlxStageHTTPServer,
    pack_mx_tensors,
    push_stage_from_local_model,
    unpack_mx_tensors,
)
from borrow_fed.server.openai_gateway import FederatedMlxEngine, OpenAIGatewayService


def _metal_available() -> bool:
    try:
        a = mx.array([1.0, 2.0], dtype=mx.float16)
        mx.eval(a + a)
        return True
    except Exception:
        return False


def test_uint32_bftw01_roundtrip():
    if not _metal_available():
        pytest.skip("Metal GPU blocked by sandbox")
    packed_q = mx.array(np.arange(16, dtype=np.uint32).reshape(2, 8))
    scales = mx.array(np.ones((2, 1), dtype=np.float16))
    payload = pack_mx_tensors({"q.weight": packed_q, "q.scales": scales}, metadata={"bits": 4})
    restored, meta = unpack_mx_tensors(payload)
    assert meta["bits"] == 4
    assert restored["q.weight"].dtype == mx.uint32
    assert np.array_equal(np.asarray(restored["q.weight"]), np.asarray(packed_q))
    assert np.array_equal(np.asarray(restored["q.scales"]), np.asarray(scales))


def _start_standby_loopback() -> tuple[_MlxStageHTTPServer, threading.Thread, str]:
    srv = _MlxStageHTTPServer(("127.0.0.1", 0), stage=None)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    return srv, th, f"http://127.0.0.1:{port}"


def test_zero_disk_standby_push_and_exact_equivalence():
    if not _metal_available() or not Path(DEFAULT_MODEL_PATH).is_dir():
        pytest.skip("Requires Metal GPU and local cached Qwen2.5-0.5B-Instruct")

    try:
        srv, _th, url = _start_standby_loopback()
    except PermissionError:
        pytest.skip("Loopback TCP bind blocked by sandbox")

    try:
        tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_PATH, local_files_only=True)
        prompt = "Briefly explain why unified memory helps local AI:"

        mono = MlxShardedQwenStage(
            DEFAULT_MODEL_PATH,
            start_layer=0,
            end_layer=24,
            is_first=True,
            is_last=True,
            dtype="float16",
            bits=4,
            group_size=64,
        )
        res_mono = MlxPipelineRunner([DirectMlxStageClient(mono)], tok).generate_greedy(
            prompt, max_new_tokens=16, greedy_pushdown=True
        )

        remote_client = HttpMlxStageClient(url)
        assert remote_client.health()["mode"] == "standby"
        push_info = push_stage_from_local_model(
            remote_client,
            DEFAULT_MODEL_PATH,
            start_layer=12,
            end_layer=24,
            is_first=False,
            is_last=True,
            dtype="float16",
            bits=4,
            group_size=64,
        )
        assert push_info["total_wire_bytes"] > 0
        assert push_info["stage_stats"]["zero_disk"] is True
        assert push_info["stage_stats"]["ready"] is True

        stage0 = MlxShardedQwenStage(
            DEFAULT_MODEL_PATH,
            start_layer=0,
            end_layer=12,
            is_first=True,
            is_last=False,
            dtype="float16",
            bits=4,
            group_size=64,
        )
        res_pp = MlxPipelineRunner([DirectMlxStageClient(stage0), remote_client], tok).generate_greedy(
            prompt, max_new_tokens=16, greedy_pushdown=True
        )
        assert res_pp["output_ids"] == res_mono["output_ids"]
        remote_client.close()
    finally:
        srv.shutdown()
        srv.server_close()


def _http_json(host: str, port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=60.0)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Content-Type": "application/json"} if raw is not None else {}
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def _http_sse(host: str, port: int, path: str, body: dict) -> tuple[int, str, bool]:
    conn = http.client.HTTPConnection(host, port, timeout=60.0)
    try:
        raw = json.dumps(body).encode("utf-8")
        conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        text_out = []
        done = False
        for raw_line in resp.read().decode("utf-8").splitlines():
            if not raw_line.startswith("data: "):
                continue
            payload = raw_line[6:].strip()
            if payload == "[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                text_out.append(delta["content"])
        return resp.status, "".join(text_out), done
    finally:
        conn.close()


def test_openai_gateway_streaming_nonstreaming_and_failover():
    if not _metal_available() or not Path(DEFAULT_MODEL_PATH).is_dir():
        pytest.skip("Requires Metal GPU and local cached Qwen2.5-0.5B-Instruct")

    try:
        remote_srv, _th, remote_url = _start_standby_loopback()
    except PermissionError:
        pytest.skip("Loopback TCP bind blocked by sandbox")

    gw: OpenAIGatewayService | None = None
    try:
        engine = FederatedMlxEngine(
            DEFAULT_MODEL_PATH,
            model_id="qwen2.5-0.5b-q4",
            dtype="float16",
            bits=4,
            group_size=64,
            remote_url=remote_url,
            split_layer=16,
        )
        gw = OpenAIGatewayService(engine, host="127.0.0.1", port=0)
        gw.start()

        st_code, health = _http_json("127.0.0.1", gw.port, "GET", "/v1/health")
        assert st_code == 200
        assert health["mode"] == "two_node_zero_disk"
        assert health["split"] == "0-16+16-24"

        m_code, models = _http_json("127.0.0.1", gw.port, "GET", "/v1/models")
        assert m_code == 200 and models["data"][0]["id"] == "qwen2.5-0.5b-q4"

        msgs = [{"role": "user", "content": "Say hello in five words."}]
        c_code, comp = _http_json(
            "127.0.0.1",
            gw.port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen2.5-0.5b-q4", "messages": msgs, "max_tokens": 12, "temperature": 0.0, "stream": False},
        )
        assert c_code == 200
        assert comp["usage"]["completion_tokens"] > 0
        assert comp["x_borrow_fed"]["mode"] == "two_node_zero_disk"
        non_stream_text = comp["choices"][0]["message"]["content"]
        assert len(non_stream_text.strip()) > 0

        s_code, sse_text, done = _http_sse(
            "127.0.0.1",
            gw.port,
            "/v1/chat/completions",
            {"model": "qwen2.5-0.5b-q4", "messages": msgs, "max_tokens": 12, "temperature": 0.0, "stream": True},
        )
        assert s_code == 200 and done is True
        assert sse_text == non_stream_text

        # Simulate remote node process exit / cable unplug (listening socket closed + active socket dropped)
        remote_srv.shutdown()
        remote_srv.server_close()
        assert engine.remote_client is not None
        engine.remote_client._reset_conn()

        f_code, comp_fo = _http_json(
            "127.0.0.1",
            gw.port,
            "POST",
            "/v1/chat/completions",
            {"model": "qwen2.5-0.5b-q4", "messages": msgs, "max_tokens": 12, "temperature": 0.0, "stream": False},
        )
        assert f_code == 200
        assert comp_fo["x_borrow_fed"]["mode"] == "local_solo"
        assert comp_fo["x_borrow_fed"]["failover_count"] == 1
        assert len(comp_fo["choices"][0]["message"]["content"].strip()) > 0
    finally:
        if gw is not None:
            gw.close()
        try:
            remote_srv.shutdown()
            remote_srv.server_close()
        except Exception:
            pass
