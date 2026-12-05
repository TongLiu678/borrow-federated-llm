"""Tests for Experiment 1: Bounded-RAM Cross-OS KV Borrowing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from borrow_fed.exp1_kv_borrow import (
    DEFAULT_MODEL_PATH,
    VALID_POLICIES,
    BoundedKvRuntime,
    estimate_kv_bytes_for_tokens,
)
from borrow_fed.exp1_kv_borrow.benchmark import (
    build_session_prompts,
    compute_single_session_budget_bytes,
    run_benchmark,
    run_policy_schedule,
)
from borrow_fed.leased_store import DirectLeasedTensorClient, LeasedTensorStore
from borrow_fed.placement import LinkProfile


@pytest.fixture(scope="module")
def shared_qwen_cpu():
    """Load real cached Qwen2.5-0.5B-Instruct once on CPU for fast deterministic tests."""
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_PATH,
        local_files_only=True,
        dtype=torch.float32,
    )
    model.eval()
    return model, tokenizer


def test_exact_token_equivalence_and_budget_across_all_four_policies(tmp_path: Path, shared_qwen_cpu):
    model, tokenizer = shared_qwen_cpu
    prompt_len = 64
    turn_delta = 12
    max_new_tokens = 8

    prompts = build_session_prompts(tokenizer, prompt_len, turn_delta)
    _, budget_bytes = compute_single_session_budget_bytes(
        model.config, torch.float32, prompt_len, turn_delta, max_new_tokens
    )

    results_by_policy = {}
    stores_by_policy = {}

    for policy in VALID_POLICIES:
        lease_client = None
        disk_dir = None
        if policy == "local_disk_offload":
            disk_dir = tmp_path / "disk_offload"
        elif policy in ("remote_lease_borrow", "remote_lease_prefetch", "remote_lease_async_wb"):
            store = LeasedTensorStore(
                tmp_path / f"store_{policy}",
                ram_budget_bytes=64 * 1024**2,
                disk_budget_bytes=128 * 1024**2,
                min_host_free_disk_bytes=16 * 1024**2,
            )
            stores_by_policy[policy] = store
            # Shape link like Tailscale (50 Mbps / 15 ms RTT) so prefetch + async write-back clearly beat blocking
            lease_client = DirectLeasedTensorClient(store, simulated_bw_mbps=50.0, simulated_rtt_ms=15.0)

        with BoundedKvRuntime(
            model_path=DEFAULT_MODEL_PATH,
            policy=policy,
            ram_budget_bytes=budget_bytes,
            device="cpu",
            dtype=torch.float32,
            disk_offload_dir=disk_dir,
            lease_client=lease_client,
            model=model,
            tokenizer=tokenizer,
        ) as rt:
            results_by_policy[policy] = run_policy_schedule(rt, prompts, max_new_tokens=max_new_tokens)

    baseline_outputs = results_by_policy["evict_recompute"]["outputs_by_turn"]
    assert len(baseline_outputs) == 6
    for turn_label, toks in baseline_outputs.items():
        assert len(toks) == max_new_tokens, f"Unexpected token count on {turn_label}"

    # 1. Exact token-for-token equivalence across ALL 4 policies on ALL 6 turns
    for policy in VALID_POLICIES:
        res = results_by_policy[policy]
        assert res["outputs_by_turn"] == baseline_outputs, f"Token mismatch for policy={policy}"

        # 2. Strict RAM budget enforcement via MemorySnapshot
        snap = res["memory_snapshot"]
        assert snap["peak_committed_bytes"] > 0
        assert snap["peak_committed_bytes"] <= budget_bytes
        assert snap["current_committed_bytes"] <= budget_bytes
        assert snap["refusal_count"] == 0
        # A evicted on B1, B evicted on A2, A evicted on B3 -> 3 evictions
        assert snap["eviction_count"] == 3

        # RAM hits on B2 and A3 for every policy
        assert res["stats"]["ram_hits"] == 2

    # 3. Verify policy-specific cache hit tiers and reuse counts
    assert results_by_policy["evict_recompute"]["resume_tiers"] == ["recompute", "recompute"]
    assert results_by_policy["evict_recompute"]["mean_resume_reused_tokens"] == 0

    assert results_by_policy["local_disk_offload"]["resume_tiers"] == ["disk", "disk"]
    assert results_by_policy["local_disk_offload"]["mean_resume_reused_tokens"] >= prompt_len
    assert results_by_policy["local_disk_offload"]["stats"]["disk_hits"] == 2

    assert results_by_policy["remote_lease_borrow"]["resume_tiers"] == ["remote", "remote"]
    assert results_by_policy["remote_lease_borrow"]["mean_resume_reused_tokens"] >= prompt_len
    assert results_by_policy["remote_lease_borrow"]["stats"]["remote_hits"] == 2
    assert stores_by_policy["remote_lease_borrow"].health()["stats"]["puts"] >= 3
    assert stores_by_policy["remote_lease_borrow"].health()["stats"]["gets"] >= 2

    assert results_by_policy["remote_lease_prefetch"]["resume_tiers"] == ["prefetch_hit", "prefetch_hit"]
    assert results_by_policy["remote_lease_prefetch"]["mean_resume_reused_tokens"] >= prompt_len
    assert results_by_policy["remote_lease_prefetch"]["stats"]["prefetch_requests"] == 2
    assert results_by_policy["remote_lease_prefetch"]["stats"]["prefetch_hits"] == 2

    # 4. Async prefetch must genuinely hide remote fetch latency compared to blocking borrow
    blocking_fetch = results_by_policy["remote_lease_borrow"]["mean_resume_fetch_seconds"]
    prefetch_fetch = results_by_policy["remote_lease_prefetch"]["mean_resume_fetch_seconds"]
    assert prefetch_fetch < blocking_fetch * 0.5, (
        f"Expected prefetch foreground fetch ({prefetch_fetch:.4f}s) << blocking fetch ({blocking_fetch:.4f}s)"
    )

    # 5. Bidirectional async write-back must hide foreground eviction latency too!
    async_wb_res = results_by_policy["remote_lease_async_wb"]
    assert async_wb_res["resume_tiers"] == ["prefetch_hit", "prefetch_hit"]
    assert async_wb_res["stats"]["writeback_submitted"] == 3
    sync_evict = results_by_policy["remote_lease_prefetch"]["mean_resume_evict_seconds"]
    async_evict = async_wb_res["mean_resume_evict_seconds"]
    assert async_evict < sync_evict * 0.25, (
        f"Expected async write-back evict ({async_evict:.4f}s) << sync evict ({sync_evict:.4f}s)"
    )

    # 6. FP16 + zlib wire compression should cut wire payload by > 45%
    store_fp16 = LeasedTensorStore(
        tmp_path / "store_fp16",
        ram_budget_bytes=64 * 1024**2,
        disk_budget_bytes=128 * 1024**2,
        min_host_free_disk_bytes=16 * 1024**2,
    )
    client_fp16 = DirectLeasedTensorClient(store_fp16, simulated_bw_mbps=200.0, simulated_rtt_ms=3.0)
    with BoundedKvRuntime(
        model_path=DEFAULT_MODEL_PATH,
        policy="remote_lease_async_wb",
        ram_budget_bytes=budget_bytes,
        device="cpu",
        dtype=torch.float32,
        lease_client=client_fp16,
        wire_dtype=torch.float16,
        compress_wire=True,
        model=model,
        tokenizer=tokenizer,
    ) as rt_fp16:
        res_fp16 = run_policy_schedule(rt_fp16, prompts, max_new_tokens=max_new_tokens)
        rt_fp16.reset()  # drain async write-backs cleanly before comparing wire bytes
    lossless_bytes = results_by_policy["remote_lease_borrow"]["stats"]["total_wire_bytes_put"]
    fp16_bytes = res_fp16["stats"]["total_wire_bytes_put"]
    assert fp16_bytes < lossless_bytes * 0.55, (
        f"Expected FP16+zlib wire bytes ({fp16_bytes}) < 55% of lossless ({lossless_bytes})"
    )


def test_memory_budget_refusal_and_prefix_crop(shared_qwen_cpu):
    model, tokenizer = shared_qwen_cpu
    prompt_a = tokenizer.encode("Distributed memory borrowing across heterogeneous laptops enables fast inference.", add_special_tokens=True)
    # Budget fits only 8 tokens -> requesting a longer prompt must increment refusal_count and raise MemoryError
    tiny_budget = estimate_kv_bytes_for_tokens(model.config, 8, torch.float32)

    with BoundedKvRuntime(
        model_path=DEFAULT_MODEL_PATH,
        policy="evict_recompute",
        ram_budget_bytes=tiny_budget,
        device="cpu",
        dtype=torch.float32,
        model=model,
        tokenizer=tokenizer,
    ) as rt:
        with pytest.raises(MemoryError):
            rt.generate_turn("oversized", prompt_a, max_new_tokens=4)
        snap = rt.memory_snapshot()
        assert snap.refusal_count == 1
        assert snap.current_committed_bytes == 0

    # Verify branched prefix cropping produces exact same tokens as fresh recompute
    ample_budget = estimate_kv_bytes_for_tokens(model.config, 256, torch.float32)
    branch_prompt = prompt_a[:-3] + tokenizer.encode(" with strict bounds:", add_special_tokens=False)

    with BoundedKvRuntime(
        model_path=DEFAULT_MODEL_PATH,
        policy="evict_recompute",
        ram_budget_bytes=ample_budget,
        device="cpu",
        dtype=torch.float32,
        model=model,
        tokenizer=tokenizer,
    ) as rt_cached, BoundedKvRuntime(
        model_path=DEFAULT_MODEL_PATH,
        policy="evict_recompute",
        ram_budget_bytes=ample_budget,
        device="cpu",
        dtype=torch.float32,
        model=model,
        tokenizer=tokenizer,
    ) as rt_fresh:
        rt_cached.generate_turn("s1", prompt_a, max_new_tokens=6)
        m_branch = rt_cached.generate_turn("s1", branch_prompt, max_new_tokens=6)
        m_fresh = rt_fresh.generate_turn("s1", branch_prompt, max_new_tokens=6)
        assert m_branch.cache_hit_tier == "ram"
        assert m_branch.reused_tokens == len(prompt_a) - 3
        assert m_branch.output_tokens == m_fresh.output_tokens


def test_benchmark_writes_json_and_markdown(tmp_path: Path):
    """End-to-end smoke test including default local_files_only=True model loading."""
    report = run_benchmark(
        model_path=DEFAULT_MODEL_PATH,
        prompt_lengths=[48],
        max_new_tokens=4,
        turn_delta_tokens=8,
        link_profiles={"lan_1gbps": LinkProfile(bandwidth_mbps=1000.0, rtt_ms=0.5)},
        device="cpu",
        out_dir=tmp_path,
    )
    assert report["invariants"]["all_exact_token_match"] is True
    assert report["invariants"]["all_within_ram_budget"] is True
    assert len(report["summary"]) == 6

    json_file = tmp_path / "exp1_kv_borrow.json"
    md_file = tmp_path / "exp1_kv_borrow.md"
    assert json_file.is_file()
    assert md_file.is_file()

    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["experiment"] == "exp1_kv_borrow"
    md_text = md_file.read_text(encoding="utf-8")
    assert "Experiment 1: Bounded-RAM Cross-OS KV Borrowing" in md_text
    assert "`remote_lease_prefetch`" in md_text
