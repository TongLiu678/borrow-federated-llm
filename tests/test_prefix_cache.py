from __future__ import annotations

from pathlib import Path
import threading

import pytest
from transformers import AutoTokenizer

from borrow_fed.exp2_hybrid_pp.mlx_stage_qwen import (
    DirectMlxStageClient,
    HttpMlxStageClient,
    MlxPipelineRunner,
    MlxShardedQwenStage,
    _MlxStageHandler,
    _MlxStageHTTPServer,
)
from borrow_fed.exp2_hybrid_pp.sharded_qwen import DEFAULT_QWEN_MODEL_PATH


def _metal_available() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def _shared_prompts() -> tuple[str, str]:
    shared = (
        "System architecture context: "
        + " ".join(
            f"Shared-Prefix KV cache pins invariant context segment {i} in unified memory so parallel branches avoid recomputing early layers."
            for i in range(18)
        )
        + "\n\nBranch Question:\n"
    )
    p1 = shared + "Summarize the role of MVCC rollback in one short sentence:"
    p2 = shared + "Explain why USB-C zero-disk push reduces edge SSD wear in one short sentence:"
    return p1, p2


def _collect_tokens(runner: MlxPipelineRunner, prompt: str, *, enable_prefix_cache: bool) -> tuple[list[int], float, int]:
    toks: list[int] = []
    ttft = 0.0
    cached = 0
    for step in runner.generate_stream(
        prompt,
        max_new_tokens=10,
        temperature=0.0,
        greedy_pushdown=True,
        enable_prefix_cache=enable_prefix_cache,
    ):
        toks.append(int(step["token_id"]))
        if step["ttft_ms"] is not None:
            ttft = float(step["ttft_ms"])
        if step.get("prefix_cached_tokens"):
            cached = int(step["prefix_cached_tokens"])
    return toks, ttft, cached


def test_mlx_shared_prefix_kv_fork_exact_and_ttft_speedup() -> None:
    if not _metal_available() or not Path(DEFAULT_QWEN_MODEL_PATH).is_dir():
        pytest.skip("Requires Apple Silicon MLX Metal GPU and cached Qwen2.5-0.5B-Instruct")

    tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH)
    solo = MlxShardedQwenStage(
        DEFAULT_QWEN_MODEL_PATH,
        start_layer=0,
        end_layer=24,
        is_first=True,
        is_last=True,
        dtype="float16",
    )
    runner = MlxPipelineRunner([DirectMlxStageClient(solo)], tok, max_prefix_sessions=4, min_prefix_cache_tokens=64)
    p1, p2 = _shared_prompts()

    # Exact baseline without prefix cache
    ref2, ttft_cold2, cached_off = _collect_tokens(runner, p2, enable_prefix_cache=False)
    assert cached_off == 0

    # Cached flow: p1 pins shared prefix, p2 forks it cleanly
    _, _, cached1 = _collect_tokens(runner, p1, enable_prefix_cache=True)
    assert cached1 == 0
    got2, ttft_cached2, cached2 = _collect_tokens(runner, p2, enable_prefix_cache=True)

    print(
        f"[PrefixCache SingleStage] cached_tokens={cached2}, "
        f"ttft_cold_ms={ttft_cold2:.2f}, ttft_cached_ms={ttft_cached2:.2f}, "
        f"ttft_speedup={ttft_cold2 / max(ttft_cached2, 1e-6):.2f}x"
    )
    assert cached2 >= 150
    assert got2 == ref2
    assert ttft_cached2 < ttft_cold2
    runner.clear_prefix_cache()


def test_mlx_two_stage_http_prefix_fork_exact_match() -> None:
    if not _metal_available() or not Path(DEFAULT_QWEN_MODEL_PATH).is_dir():
        pytest.skip("Requires Apple Silicon MLX Metal GPU and cached Qwen2.5-0.5B-Instruct")

    tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH)
    st0 = MlxShardedQwenStage(
        DEFAULT_QWEN_MODEL_PATH,
        start_layer=0,
        end_layer=12,
        is_first=True,
        is_last=False,
        dtype="float16",
    )
    st1 = MlxShardedQwenStage(
        DEFAULT_QWEN_MODEL_PATH,
        start_layer=12,
        end_layer=24,
        is_first=False,
        is_last=True,
        dtype="float16",
    )
    try:
        srv = _MlxStageHTTPServer(("127.0.0.1", 0), st1)
    except PermissionError:
        pytest.skip("Localhost socket bind not permitted in sandbox")

    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    client1 = HttpMlxStageClient(f"http://127.0.0.1:{srv.server_address[1]}")
    runner = MlxPipelineRunner([DirectMlxStageClient(st0), client1], tok, max_prefix_sessions=2, min_prefix_cache_tokens=64)
    try:
        p1, p2 = _shared_prompts()
        ref2, _, _ = _collect_tokens(runner, p2, enable_prefix_cache=False)
        _collect_tokens(runner, p1, enable_prefix_cache=True)
        got2, _, cached2 = _collect_tokens(runner, p2, enable_prefix_cache=True)
        assert cached2 >= 150
        assert got2 == ref2
        runner.clear_prefix_cache()
    finally:
        client1.close()
        srv.shutdown()
        srv.server_close()
