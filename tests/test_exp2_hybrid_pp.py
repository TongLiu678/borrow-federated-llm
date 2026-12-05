"""Tests for Experiment 2: Sub-RAM Hybrid Serial-Parallel Qwen2 Execution & Seam B Stage Worker."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from borrow_fed.exp2_hybrid_pp.sharded_qwen import DEFAULT_QWEN_MODEL_PATH, ShardedQwenStage
from borrow_fed.exp2_hybrid_pp.stage_worker import (
    DirectStageClient,
    HttpStageClient,
    HybridPipelineRunner,
    StageWorkerService,
)
from borrow_fed.leased_store import DirectLeasedTensorClient, LeasedTensorStore


MODEL_PATH = Path(DEFAULT_QWEN_MODEL_PATH)
TEST_PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 10


def _monolithic_greedy_reference(
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[int], torch.Tensor]:
    """Run monolithic AutoModelForCausalLM greedy decode and return (token_ids, prefill_logits)."""
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_PATH), dtype=dtype).eval()
    cache = DynamicCache(config=model.config)
    generated: list[int] = []
    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        prefill_logits = out.logits.detach().clone()
        next_tok = prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(int(next_tok.item()))
        for _ in range(1, max_new_tokens):
            out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(int(next_tok.item()))
    return generated, prefill_logits


@pytest.fixture(scope="module")
def tokenizer_and_reference():
    if not MODEL_PATH.is_dir():
        pytest.skip(f"Cached Qwen2.5-0.5B-Instruct snapshot not found at {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    input_ids = tokenizer(TEST_PROMPT, return_tensors="pt")["input_ids"]
    ref_tokens, prefill_logits = _monolithic_greedy_reference(
        input_ids,
        max_new_tokens=MAX_NEW_TOKENS,
        dtype=torch.bfloat16,
    )
    return tokenizer, input_ids, ref_tokens, prefill_logits


def _make_direct_lease_client(root: Path, owner: str) -> DirectLeasedTensorClient:
    store = LeasedTensorStore(
        root,
        ram_budget_bytes=1024 * 1024**2,
        disk_budget_bytes=2048 * 1024**2,
        min_host_free_disk_bytes=64 * 1024**2,
    )
    client = DirectLeasedTensorClient(store, simulated_bw_mbps=None, simulated_rtt_ms=0.0)
    client.open_lease(owner=owner, max_bytes=2048 * 1024**2, ttl_seconds=3600.0)
    return client


def test_two_stage_asymmetric_pp_exact_equivalence(tokenizer_and_reference):
    """2-stage asymmetric PP (14 + 10 layers) must match monolithic logits & greedy tokens exactly."""
    tokenizer, input_ids, ref_tokens, ref_prefill_logits = tokenizer_and_reference

    stage0 = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=0,
        end_layer=14,
        is_first=True,
        is_last=False,
        device="cpu",
        dtype=torch.bfloat16,
    )
    stage1 = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=14,
        end_layer=24,
        is_first=False,
        is_last=True,
        device="cpu",
        dtype=torch.bfloat16,
    )
    try:
        # 1. Verify full-sequence prefill logits match monolithic exactly
        h0, l0 = stage0.forward_stage("logit-check", input_ids=input_ids, past_len=0)
        assert l0 is None
        _h1, sharded_prefill_logits = stage1.forward_stage("logit-check", hidden_states=h0, past_len=0)
        assert sharded_prefill_logits is not None
        assert sharded_prefill_logits.shape == ref_prefill_logits.shape
        assert torch.allclose(sharded_prefill_logits, ref_prefill_logits, atol=1e-2, rtol=1e-2)
        assert torch.equal(
            sharded_prefill_logits.argmax(dim=-1),
            ref_prefill_logits.argmax(dim=-1),
        )
        stage0.release_session("logit-check")
        stage1.release_session("logit-check")
        assert stage0.stats()["active_sessions"] == 0
        assert stage1.stats()["active_sessions"] == 0

        # 2. Verify end-to-end greedy generation via Seam B DirectStageClient + HybridPipelineRunner
        # Compare full-logits vs terminal sampling pushdown (must cut stage-1 wire bytes > 50x!)
        c0 = DirectStageClient(stage0)
        c1 = DirectStageClient(stage1, simulated_bw_mbps=1000.0, simulated_rtt_ms=0.2)
        runner = HybridPipelineRunner([c0, c1], tokenizer)
        res_full = runner.generate_greedy(input_ids, max_new_tokens=MAX_NEW_TOKENS, stop_on_eos=False, greedy_pushdown=False)
        res_push = runner.generate_greedy(input_ids, max_new_tokens=MAX_NEW_TOKENS, stop_on_eos=False, greedy_pushdown=True)

        assert res_full.generated_token_ids == ref_tokens
        assert res_push.generated_token_ids == ref_tokens
        assert res_push.per_stage_wire_bytes[1] * 50 < res_full.per_stage_wire_bytes[1]
        assert len(res_push.per_stage_latency_seconds) == 2
        assert stage0.stats()["active_sessions"] == 0
        assert stage1.stats()["active_sessions"] == 0
    finally:
        stage0.close()
        stage1.close()


def test_two_stage_hybrid_pp_subram_streaming_and_prefetch(tmp_path: Path, tokenizer_and_reference):
    """2-stage asymmetric PP (14 + 10) + Sub-RAM (max_resident_layers=4) + Seam A async prefetch."""
    tokenizer, input_ids, ref_tokens, _ = tokenizer_and_reference

    lease0 = _make_direct_lease_client(tmp_path / "store0", owner="stage0")
    lease1 = _make_direct_lease_client(tmp_path / "store1", owner="stage1")

    stage0 = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=0,
        end_layer=14,
        is_first=True,
        is_last=False,
        device="cpu",
        dtype=torch.bfloat16,
        max_resident_layers=4,
        lease_client=lease0,
        enable_prefetch=True,
    )
    stage1 = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=14,
        end_layer=24,
        is_first=False,
        is_last=True,
        device="cpu",
        dtype=torch.bfloat16,
        max_resident_layers=4,
        lease_client=lease1,
        enable_prefetch=True,
    )
    try:
        c0 = DirectStageClient(stage0)
        c1 = DirectStageClient(stage1, simulated_bw_mbps=1000.0, simulated_rtt_ms=0.2)
        runner = HybridPipelineRunner([c0, c1], tokenizer)
        res = runner.generate_greedy(input_ids, max_new_tokens=MAX_NEW_TOKENS, stop_on_eos=False)

        assert res.generated_token_ids == ref_tokens

        s0 = stage0.stats()
        s1 = stage1.stats()
        for s in (s0, s1):
            assert s["streaming_enabled"] is True
            assert s["enable_prefetch"] is True
            assert s["peak_resident_layers"] <= 4
            assert s["resident_layers"] <= 4
            assert s["peak_resident_layer_bytes"] < s["total_stage_layer_bytes"]
            assert s["layer_fetches"] > 0
            assert s["prefetch_hits"] > 0
            assert s["evictions"] > 0
            assert s["active_sessions"] == 0
    finally:
        stage0.close()
        stage1.close()


def test_single_stage_subram_sync_vs_prefetch_equivalence(tmp_path: Path, tokenizer_and_reference):
    """Single-stage Sub-RAM sync (no prefetch) matches monolithic greedy tokens and enforces cap."""
    tokenizer, input_ids, ref_tokens, _ = tokenizer_and_reference

    lease = _make_direct_lease_client(tmp_path / "store-sync", owner="sync-stage")
    stage = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=0,
        end_layer=24,
        is_first=True,
        is_last=True,
        device="cpu",
        dtype=torch.bfloat16,
        max_resident_layers=4,
        lease_client=lease,
        enable_prefetch=False,
    )
    try:
        client = DirectStageClient(stage)
        runner = HybridPipelineRunner([client], tokenizer)
        res = runner.generate_greedy(input_ids, max_new_tokens=4, stop_on_eos=False)

        assert res.generated_token_ids == ref_tokens[:4]
        st = stage.stats()
        assert st["peak_resident_layers"] <= 4
        assert st["layer_fetches"] > 0
        assert st["prefetch_hits"] == 0
        assert st["active_sessions"] == 0
    finally:
        stage.close()


def test_stage_worker_http_service_when_sockets_permitted(tokenizer_and_reference):
    """Verify persistent HTTP StageWorkerService + HttpStageClient when OS sandbox permits sockets."""
    tokenizer, input_ids, ref_tokens, _ = tokenizer_and_reference

    stage0 = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=0,
        end_layer=14,
        is_first=True,
        is_last=False,
        device="cpu",
        dtype=torch.bfloat16,
    )
    stage1 = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=14,
        end_layer=24,
        is_first=False,
        is_last=True,
        device="cpu",
        dtype=torch.bfloat16,
    )
    try:
        try:
            svc1 = StageWorkerService(stage1, host="127.0.0.1", port=0)
        except PermissionError:
            return
        url1 = svc1.start()
        c0 = DirectStageClient(stage0)
        c1 = HttpStageClient(url1)
        try:
            health = c1.health()
            assert health["status"] == "ok"
            assert health["stage"]["start_layer"] == 14
            assert health["stage"]["end_layer"] == 24

            runner = HybridPipelineRunner([c0, c1], tokenizer)
            res = runner.generate_greedy(input_ids, max_new_tokens=4, stop_on_eos=False)
            assert res.generated_token_ids == ref_tokens[:4]
        except PermissionError:
            return
        finally:
            c1.close()
            svc1.close()
    finally:
        stage0.close()
        stage1.close()


def test_subram_batch_loading_amortization(tmp_path: Path, tokenizer_and_reference):
    """Batched decoding amortizes Seam A layer fetches across B sequences with exact equivalence."""
    tokenizer, input_ids, ref_tokens, _ = tokenizer_and_reference
    n_tok = 4

    store = LeasedTensorStore(
        tmp_path / "store_batch",
        ram_budget_bytes=1024 * 1024**2,
        disk_budget_bytes=2048 * 1024**2,
        min_host_free_disk_bytes=64 * 1024**2,
    )
    lease = DirectLeasedTensorClient(store, simulated_bw_mbps=4000.0, simulated_rtt_ms=0.2)
    lease.open_lease(owner="batch-test", max_bytes=2048 * 1024**2, ttl_seconds=3600.0)

    stage = ShardedQwenStage(
        model_path=MODEL_PATH,
        start_layer=0,
        end_layer=24,
        is_first=True,
        is_last=True,
        device="cpu",
        dtype=torch.bfloat16,
        max_resident_layers=4,
        lease_client=lease,
        enable_prefetch=True,
    )
    try:
        client = DirectStageClient(stage)
        runner = HybridPipelineRunner([client], tokenizer)
        res_b1 = runner.generate_greedy_batch(input_ids.repeat(1, 1), max_new_tokens=n_tok)
        res_b4 = runner.generate_greedy_batch(input_ids.repeat(4, 1), max_new_tokens=n_tok)

        assert res_b1["generated_token_ids_per_seq"] == [ref_tokens[:n_tok]]
        assert res_b4["generated_token_ids_per_seq"] == [ref_tokens[:n_tok]] * 4
        # Amortizing the same layer fetches across 4 sequences must yield > 2x aggregate tok/s
        assert res_b4["aggregate_decode_tokens_per_sec"] > res_b1["aggregate_decode_tokens_per_sec"] * 2.0
    finally:
        stage.close()
