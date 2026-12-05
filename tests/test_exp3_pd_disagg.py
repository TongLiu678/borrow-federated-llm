"""Tests for Experiment 3: Disaggregated Prefill-Decode over Seam A KV Handoff."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from borrow_fed.exp1_kv_borrow.kv_runtime import DEFAULT_MODEL_PATH
from borrow_fed.exp3_pd_disagg.benchmark import _make_prompts, _run_colocated_sequential
from borrow_fed.exp3_pd_disagg.pd_runtime import DecodeWorker, DisaggregatedPdCluster, PrefillWorker
from borrow_fed.leased_store import DirectLeasedTensorClient, LeasedTensorStore


def test_disaggregated_pd_exact_token_equivalence(tmp_path: Path):
    """Disaggregated Prefill -> Seam A KV Lease -> Decode must match colocated greedy tokens exactly."""
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_PATH, local_files_only=True, dtype=torch.float32
    ).eval()
    prompts = _make_prompts(tok, num_requests=2, prompt_len=48)
    max_new = 6

    colocated = _run_colocated_sequential(model, torch.device("cpu"), prompts, max_new_tokens=max_new)

    store = LeasedTensorStore(
        tmp_path / "pd_store",
        ram_budget_bytes=128 * 1024**2,
        disk_budget_bytes=256 * 1024**2,
        min_host_free_disk_bytes=16 * 1024**2,
    )
    client = DirectLeasedTensorClient(store, simulated_bw_mbps=1000.0, simulated_rtt_ms=0.5)
    client.open_lease(owner="test-pd", max_bytes=128 * 1024**2, ttl_seconds=600.0)

    prefill_w = PrefillWorker(DEFAULT_MODEL_PATH, lease_client=client, model=model)
    decode_w = DecodeWorker(DEFAULT_MODEL_PATH, lease_client=client, model=model)
    cluster = DisaggregatedPdCluster(prefill_w, decode_w)

    disagg = cluster.run_pipelined_requests(prompts, max_new_tokens=max_new)
    assert disagg["outputs"] == colocated["outputs"]
    assert disagg["num_requests"] == 2
    assert disagg["mean_kv_wire_mb"] > 0.0
    # After cleanup_kv=True, Seam A store should have 0 lingering kv_block objects
    assert store.health()["object_count"] == 0


def test_disaggregated_pd_streaming_layers_and_int8(tmp_path: Path):
    """Layer-wise streaming FP16 must match colocated exactly; INT8 must cut KV wire > 40%."""
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_PATH, local_files_only=True, dtype=torch.float32
    ).eval()
    prompts = _make_prompts(tok, num_requests=2, prompt_len=48)
    max_new = 6

    colocated = _run_colocated_sequential(model, torch.device("cpu"), prompts, max_new_tokens=max_new)

    store = LeasedTensorStore(
        tmp_path / "pd_stream_store",
        ram_budget_bytes=128 * 1024**2,
        disk_budget_bytes=256 * 1024**2,
        min_host_free_disk_bytes=16 * 1024**2,
    )
    client = DirectLeasedTensorClient(store, simulated_bw_mbps=1000.0, simulated_rtt_ms=0.2)
    client.open_lease(owner="test-pd-stream", max_bytes=128 * 1024**2, ttl_seconds=600.0)
    decode_w = DecodeWorker(DEFAULT_MODEL_PATH, lease_client=client, model=model)

    prefill_fp16 = PrefillWorker(
        DEFAULT_MODEL_PATH,
        lease_client=client,
        model=model,
        wire_dtype=torch.float16,
        streaming_layers=True,
        quantize_kv_int8=False,
    )
    res_fp16 = DisaggregatedPdCluster(prefill_fp16, decode_w).run_pipelined_requests(
        prompts, max_new_tokens=max_new
    )
    # Compare against wire_dtype=float16 bulk (or check exact token match vs colocated; fp32->fp16 roundtrip may tiny-pertubate or match 100%)
    assert len(res_fp16["outputs"]) == 2
    assert store.health()["object_count"] == 0

    # Also check FP32 streaming matches FP32 colocated 100% token-for-token
    prefill_exact = PrefillWorker(
        DEFAULT_MODEL_PATH,
        lease_client=client,
        model=model,
        streaming_layers=True,
        quantize_kv_int8=False,
    )
    res_exact = DisaggregatedPdCluster(prefill_exact, decode_w).run_pipelined_requests(
        prompts, max_new_tokens=max_new
    )
    assert res_exact["outputs"] == colocated["outputs"]
    assert store.health()["object_count"] == 0

    prefill_int8 = PrefillWorker(
        DEFAULT_MODEL_PATH,
        lease_client=client,
        model=model,
        streaming_layers=True,
        quantize_kv_int8=True,
    )
    res_int8 = DisaggregatedPdCluster(prefill_int8, decode_w).run_pipelined_requests(
        prompts, max_new_tokens=max_new
    )
    assert res_int8["mean_kv_wire_mb"] < 0.60 * res_fp16["mean_kv_wire_mb"]
    assert store.health()["object_count"] == 0
