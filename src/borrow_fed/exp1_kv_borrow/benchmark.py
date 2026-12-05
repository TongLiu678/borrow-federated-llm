"""Experiment 1 Benchmark: Bounded-RAM Cross-OS KV Borrowing.

Runs a realistic multi-session, multi-turn workload on real Qwen2.5-0.5B-Instruct under a
strict per-node KV RAM budget that fits 1 active session at a time (forcing LRU eviction
between alternating sessions A and B).

Compares all 4 policies across context lengths and link profiles (or against a live
Seam A HTTP server via `--store-url`):
  1. `evict_recompute`
  2. `local_disk_offload`
  3. `remote_lease_borrow`
  4. `remote_lease_prefetch`

Outputs:
  - `<out-dir>/exp1_kv_borrow.json`
  - `<out-dir>/exp1_kv_borrow.md`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from borrow_fed.leased_store import (
    DirectLeasedTensorClient,
    LeasedTensorClient,
    LeasedTensorStore,
)
from borrow_fed.placement import LinkProfile, decide_kv_action

from .kv_runtime import (
    DEFAULT_MODEL_PATH,
    VALID_POLICIES,
    BoundedKvRuntime,
    TurnMetrics,
    estimate_kv_bytes_for_tokens,
    resolve_device_and_dtype,
)


DEFAULT_OUT_DIR = Path(__file__).resolve().parents[3] / "results"

DEFAULT_LINK_PROFILES: dict[str, LinkProfile] = {
    "lan_1gbps": LinkProfile(bandwidth_mbps=1000.0, rtt_ms=0.5),
    "wifi_200mbps": LinkProfile(bandwidth_mbps=200.0, rtt_ms=3.0),
    "tailscale_50mbps": LinkProfile(bandwidth_mbps=50.0, rtt_ms=15.0),
}


_SESSION_A_CORPUS = (
    "Session A investigates distributed operating systems and cross-device memory borrowing. "
    "When a laptop or workstation runs large language model inference under a strict resident RAM ceiling, "
    "inactive conversational sessions must either drop their key-value attention caches and recompute "
    "the full prompt prefix later, spill serialized key-value tensors to local solid-state storage, "
    "or lease remote host memory over a local area network or overlay mesh. "
    "Measuring time-to-first-token, serialization overhead, and asynchronous prefetch overlap reveals "
    "where remote borrowing outperforms recomputation without violating local memory headroom. "
)

_SESSION_B_CORPUS = (
    "Session B analyzes pipeline parallelism across heterogeneous consumer accelerators. "
    "Edge devices with unified memory frequently possess fast local bandwidth yet limited free SSD space "
    "and smaller total memory than primary desktop workstations. "
    "By partitioning transformer decoder layers asymmetrically according to each node's resident budget "
    "and keeping cold layers in a content-addressed leased tensor store with SHA-256 verification, "
    "a two-machine cluster can execute multi-turn generation deterministically while preserving strict "
    "disk headroom guards on constrained edge nodes. "
)


def _make_exact_token_ids(tokenizer: AutoTokenizer, text: str, target_len: int, *, add_special_tokens: bool) -> list[int]:
    ids: list[int] = []
    chunk = text
    while len(ids) < target_len:
        ids = tokenizer.encode(chunk, add_special_tokens=add_special_tokens)
        if len(ids) < target_len:
            chunk = chunk + " " + text
    return ids[:target_len]


def build_session_prompts(
    tokenizer: AutoTokenizer,
    prompt_length: int,
    turn_delta_tokens: int,
) -> dict[str, Any]:
    """Create deterministic exact-length initial prompts and follow-up user deltas for sessions A & B."""
    p_a1 = _make_exact_token_ids(tokenizer, _SESSION_A_CORPUS, prompt_length, add_special_tokens=True)
    p_b1 = _make_exact_token_ids(tokenizer, _SESSION_B_CORPUS, prompt_length, add_special_tokens=True)
    u_a2 = _make_exact_token_ids(
        tokenizer,
        "\nUser follow-up: Summarize the key latency trade-off between remote KV borrowing and recomputation: ",
        turn_delta_tokens,
        add_special_tokens=False,
    )
    u_a3 = _make_exact_token_ids(
        tokenizer,
        "\nUser follow-up: Explain how background prefetching hides network RTT during another session's turn: ",
        turn_delta_tokens,
        add_special_tokens=False,
    )
    u_b2 = _make_exact_token_ids(
        tokenizer,
        "\nUser follow-up: Describe why asymmetric layer splitting protects constrained edge devices: ",
        turn_delta_tokens,
        add_special_tokens=False,
    )
    u_b3 = _make_exact_token_ids(
        tokenizer,
        "\nUser follow-up: State how SHA-256 leases maintain integrity across cross-OS tensor transfers: ",
        turn_delta_tokens,
        add_special_tokens=False,
    )
    return {
        "p_a1": p_a1,
        "p_b1": p_b1,
        "u_a2": u_a2,
        "u_a3": u_a3,
        "u_b2": u_b2,
        "u_b3": u_b3,
    }


def compute_single_session_budget_bytes(
    model_config: Any,
    dtype: torch.dtype,
    prompt_length: int,
    turn_delta_tokens: int,
    max_new_tokens: int,
) -> tuple[int, int]:
    """Compute a RAM budget that fits 1 full 3-turn session but forces eviction before a 2nd session."""
    len_turn1 = prompt_length + max(0, max_new_tokens - 1)
    len_turn3 = prompt_length + 3 * max_new_tokens + 2 * turn_delta_tokens - 1
    two_sessions_t1 = 2 * len_turn1
    if len_turn3 + 2 < two_sessions_t1:
        budget_tokens = min(int(len_turn3 * 1.15), (len_turn3 + two_sessions_t1) // 2)
        budget_tokens = max(budget_tokens, len_turn3 + 2)
    else:
        # Very short prompt relative to follow-ups: still strictly fit 1 full session and evict on turn 2+
        budget_tokens = len_turn3 + 2
    budget_bytes = estimate_kv_bytes_for_tokens(model_config, budget_tokens, dtype)
    return budget_tokens, budget_bytes


def run_policy_schedule(
    runtime: BoundedKvRuntime,
    prompts: dict[str, Any],
    *,
    max_new_tokens: int,
    tool_wait_ms: float = 0.0,
) -> dict[str, Any]:
    """Execute the 6-turn alternating schedule: A1 -> B1 -> [prefetch A] B2 -> A2 -> [prefetch B] A3 -> B3."""
    turns: list[dict[str, Any]] = []
    outputs_by_turn: dict[str, list[int]] = {}

    def _record(label: str, m: TurnMetrics) -> TurnMetrics:
        rec = m.to_dict()
        rec["turn_label"] = label
        turns.append(rec)
        outputs_by_turn[label] = list(m.output_tokens)
        return m

    t_all = time.perf_counter()

    # Turn 1: Session A cold prefill
    m_a1 = _record("A1_cold", runtime.generate_turn("session_A", prompts["p_a1"], max_new_tokens=max_new_tokens))

    # Turn 2: Session B cold prefill (forces LRU eviction of Session A)
    m_b1 = _record("B1_cold_evictA", runtime.generate_turn("session_B", prompts["p_b1"], max_new_tokens=max_new_tokens))

    # Overlap prefetch of Session A with Session B's Turn 2 real compute!
    runtime.prefetch_session("session_A")
    p_b2 = prompts["p_b1"] + m_b1.output_tokens + prompts["u_b2"]
    m_b2 = _record("B2_ram_hit", runtime.generate_turn("session_B", p_b2, max_new_tokens=max_new_tokens))

    if tool_wait_ms > 0:
        time.sleep(tool_wait_ms / 1000.0)

    # Turn 4: Resume Session A (evicted resume #1; forces LRU eviction of Session B)
    p_a2 = prompts["p_a1"] + m_a1.output_tokens + prompts["u_a2"]
    m_a2 = _record("A2_resume", runtime.generate_turn("session_A", p_a2, max_new_tokens=max_new_tokens))

    # Overlap prefetch of Session B with Session A's Turn 3 real compute!
    runtime.prefetch_session("session_B")
    p_a3 = p_a2 + m_a2.output_tokens + prompts["u_a3"]
    m_a3 = _record("A3_ram_hit", runtime.generate_turn("session_A", p_a3, max_new_tokens=max_new_tokens))

    if tool_wait_ms > 0:
        time.sleep(tool_wait_ms / 1000.0)

    # Turn 6: Resume Session B (evicted resume #2; even longer multi-turn prefix)
    p_b3 = p_b2 + m_b2.output_tokens + prompts["u_b3"]
    m_b3 = _record("B3_resume", runtime.generate_turn("session_B", p_b3, max_new_tokens=max_new_tokens))

    total_wall_seconds = time.perf_counter() - t_all
    runtime.flush_writebacks()
    resume_turns = [m_a2, m_b3]
    mean_resume_ttft = sum(m.ttft_seconds for m in resume_turns) / len(resume_turns)
    mean_resume_fetch = sum(m.fetch_seconds for m in resume_turns) / len(resume_turns)
    mean_resume_evict = sum(m.evict_seconds for m in resume_turns) / len(resume_turns)
    mean_resume_prefill = sum(max(0.0, m.ttft_seconds - m.fetch_seconds - m.evict_seconds) for m in resume_turns) / len(resume_turns)
    mean_resume_kv_bytes = int(sum(m.kv_bytes for m in resume_turns) / len(resume_turns))
    mean_resume_reused = sum(m.reused_tokens for m in resume_turns) / len(resume_turns)
    mean_resume_prefill_tokens = sum(m.prefill_tokens for m in resume_turns) / len(resume_turns)

    snap = runtime.memory_snapshot()
    st = runtime.stats()
    return {
        "policy": runtime.policy,
        "turns": turns,
        "outputs_by_turn": outputs_by_turn,
        "total_wall_seconds": total_wall_seconds,
        "mean_resume_ttft_seconds": mean_resume_ttft,
        "mean_resume_fetch_seconds": mean_resume_fetch,
        "mean_resume_evict_seconds": mean_resume_evict,
        "mean_resume_prefill_seconds": mean_resume_prefill,
        "mean_resume_kv_bytes": mean_resume_kv_bytes,
        "mean_resume_reused_tokens": mean_resume_reused,
        "mean_resume_prefill_tokens": mean_resume_prefill_tokens,
        "resume_tiers": [m.cache_hit_tier for m in resume_turns],
        "memory_snapshot": snap.to_dict(),
        "stats": st,
    }


def _make_lease_client(
    *,
    store_url: str | None,
    store_root: Path,
    link: LinkProfile | None,
    ram_budget_bytes: int,
) -> tuple[DirectLeasedTensorClient | LeasedTensorClient, LeasedTensorStore | None]:
    bw = link.bandwidth_mbps if link is not None else None
    rtt = link.rtt_ms if link is not None else 0.0
    if store_url:
        client = LeasedTensorClient(store_url, simulated_bw_mbps=bw, simulated_rtt_ms=rtt)
        client.open_lease(owner="exp1-kv-borrow", max_bytes=max(512 * 1024**2, ram_budget_bytes * 32), ttl_seconds=3600.0)
        return client, None

    store = LeasedTensorStore(
        store_root,
        ram_budget_bytes=max(256 * 1024**2, ram_budget_bytes * 16),
        disk_budget_bytes=1 * 1024**3,
        min_host_free_disk_bytes=128 * 1024**2,
    )
    direct = DirectLeasedTensorClient(store, simulated_bw_mbps=bw, simulated_rtt_ms=rtt)
    direct.open_lease(owner="exp1-kv-borrow-direct", max_bytes=max(512 * 1024**2, ram_budget_bytes * 32), ttl_seconds=3600.0)
    return direct, store


def run_benchmark(
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    prompt_lengths: list[int] | None = None,
    max_new_tokens: int = 8,
    turn_delta_tokens: int = 16,
    link_profiles: dict[str, LinkProfile | None] | None = None,
    store_url: str | None = None,
    device: str = "auto",
    compress_wire: bool = False,
    tool_wait_ms: float = 0.0,
    out_dir: str | Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Run the full Experiment 1 sweep and write JSON + Markdown artifacts to `out_dir`."""
    prompt_lengths = prompt_lengths or [64, 192, 384]
    if link_profiles is None:
        if store_url:
            link_profiles = {"live_lan": None}
        else:
            link_profiles = dict(DEFAULT_LINK_PROFILES)

    resolved_device, resolved_dtype = resolve_device_and_dtype(device=device)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        dtype=resolved_dtype,
    )
    model.to(resolved_device)
    model.eval()

    # Quick warmup so first-call JIT/allocator overhead doesn't skew the first measurement
    with torch.no_grad():
        warm_ids = torch.tensor([[tokenizer.eos_token_id or 0, 1, 2, 3]], dtype=torch.long, device=resolved_device)
        _ = model(input_ids=warm_ids, use_cache=True)
    if resolved_device.type == "cuda":
        torch.cuda.synchronize(resolved_device)
    elif resolved_device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()

    summary_rows: list[dict[str, Any]] = []
    detailed_runs: list[dict[str, Any]] = []
    all_tokens_exact = True
    all_within_budget = True

    with tempfile.TemporaryDirectory(prefix="borrow_fed_exp1_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)

        for prompt_len in prompt_lengths:
            prompts = build_session_prompts(tokenizer, prompt_len, turn_delta_tokens)
            budget_tokens, budget_bytes = compute_single_session_budget_bytes(
                model.config, resolved_dtype, prompt_len, turn_delta_tokens, max_new_tokens
            )

            # Link-independent baselines: run once per prompt_length
            local_results: dict[str, dict[str, Any]] = {}
            for local_policy in ("evict_recompute", "local_disk_offload"):
                disk_dir = tmp_root / f"disk_p{prompt_len}_{local_policy}"
                with BoundedKvRuntime(
                    model_path=model_path,
                    policy=local_policy,
                    ram_budget_bytes=budget_bytes,
                    device=resolved_device,
                    dtype=resolved_dtype,
                    disk_offload_dir=disk_dir if local_policy == "local_disk_offload" else None,
                    compress_wire=compress_wire,
                    model=model,
                    tokenizer=tokenizer,
                ) as rt:
                    local_results[local_policy] = run_policy_schedule(
                        rt, prompts, max_new_tokens=max_new_tokens, tool_wait_ms=tool_wait_ms
                    )

            baseline_outputs = local_results["evict_recompute"]["outputs_by_turn"]
            recompute_ttft = local_results["evict_recompute"]["mean_resume_ttft_seconds"]
            # Estimate empirical prefill rate from recompute resume turns for analytical comparison
            rec_resume_turns = [t for t in local_results["evict_recompute"]["turns"] if t["turn_label"].endswith("_resume")]
            empirical_prefill_tps = (
                sum(t["prefill_tokens"] for t in rec_resume_turns)
                / max(1e-6, sum(t["ttft_seconds"] - t["evict_seconds"] for t in rec_resume_turns))
            )

            for link_name, link_prof in link_profiles.items():
                analytical = None
                if link_prof is not None:
                    analytical = decide_kv_action(
                        kv_bytes=local_results["local_disk_offload"]["mean_resume_kv_bytes"],
                        prefix_tokens=int(local_results["local_disk_offload"]["mean_resume_reused_tokens"]),
                        link=link_prof,
                        prefill_tokens_per_sec=empirical_prefill_tps,
                        local_disk_admitted=False,  # compare remote borrow vs recompute directly
                        remote_disk_admitted=True,
                    ).to_dict()

                policy_results_for_link: dict[str, dict[str, Any]] = {
                    "evict_recompute": local_results["evict_recompute"],
                    "local_disk_offload": local_results["local_disk_offload"],
                }

                remote_specs: list[tuple[str, str, torch.dtype | None, bool]] = [
                    ("remote_lease_borrow", "remote_lease_borrow", None, compress_wire),
                    ("remote_lease_prefetch", "remote_lease_prefetch", None, compress_wire),
                    ("remote_lease_async_wb", "remote_lease_async_wb", None, compress_wire),
                    ("remote_lease_async_wb_fp16", "remote_lease_async_wb", torch.float16, True),
                ]
                ordered_labels = [
                    "evict_recompute",
                    "local_disk_offload",
                    *[label for label, _, _, _ in remote_specs],
                ]

                for label, remote_policy, wire_dt, comp in remote_specs:
                    client, _ = _make_lease_client(
                        store_url=store_url,
                        store_root=tmp_root / f"store_p{prompt_len}_{link_name}_{label}",
                        link=link_prof,
                        ram_budget_bytes=budget_bytes,
                    )
                    with BoundedKvRuntime(
                        model_path=model_path,
                        policy=remote_policy,
                        ram_budget_bytes=budget_bytes,
                        device=resolved_device,
                        dtype=resolved_dtype,
                        lease_client=client,
                        compress_wire=comp,
                        wire_dtype=wire_dt,
                        model=model,
                        tokenizer=tokenizer,
                    ) as rt:
                        policy_results_for_link[label] = run_policy_schedule(
                            rt, prompts, max_new_tokens=max_new_tokens, tool_wait_ms=tool_wait_ms
                        )

                for policy_name in ordered_labels:
                    res = policy_results_for_link[policy_name]
                    exact_match = res["outputs_by_turn"] == baseline_outputs
                    snap = res["memory_snapshot"]
                    within_budget = snap["peak_committed_bytes"] <= snap["limit_bytes"] and snap["refusal_count"] == 0
                    if policy_name != "remote_lease_async_wb_fp16":
                        all_tokens_exact = all_tokens_exact and exact_match
                    all_within_budget = all_within_budget and within_budget

                    speedup = recompute_ttft / max(res["mean_resume_ttft_seconds"], 1e-9)
                    row = {
                        "prompt_length": prompt_len,
                        "budget_tokens": budget_tokens,
                        "ram_budget_bytes": budget_bytes,
                        "link_profile": link_name,
                        "link_bandwidth_mbps": link_prof.bandwidth_mbps if link_prof else None,
                        "link_rtt_ms": link_prof.rtt_ms if link_prof else None,
                        "policy": policy_name,
                        "mean_resume_kv_bytes": res["mean_resume_kv_bytes"],
                        "total_wire_bytes_put": res["stats"].get("total_wire_bytes_put", 0),
                        "mean_resume_reused_tokens": res["mean_resume_reused_tokens"],
                        "mean_resume_prefill_tokens": res["mean_resume_prefill_tokens"],
                        "mean_resume_ttft_ms": res["mean_resume_ttft_seconds"] * 1000.0,
                        "mean_resume_fetch_ms": res["mean_resume_fetch_seconds"] * 1000.0,
                        "mean_resume_evict_ms": res["mean_resume_evict_seconds"] * 1000.0,
                        "mean_resume_prefill_ms": res["mean_resume_prefill_seconds"] * 1000.0,
                        "total_wall_seconds": res["total_wall_seconds"],
                        "ttft_speedup_vs_recompute": speedup,
                        "peak_ram_bytes": snap["peak_committed_bytes"],
                        "eviction_count": snap["eviction_count"],
                        "prefetch_hits": res["stats"]["prefetch_hits"],
                        "writeback_submitted": res["stats"].get("writeback_submitted", 0),
                        "resume_tiers": res["resume_tiers"],
                        "within_budget": within_budget,
                        "exact_token_match": exact_match,
                        "analytical_remote_vs_recompute": analytical,
                    }
                    summary_rows.append(row)
                    detailed_runs.append(
                        {
                            "prompt_length": prompt_len,
                            "link_profile": link_name,
                            "policy": policy_name,
                            "exact_token_match": exact_match,
                            "within_budget": within_budget,
                            "result": res,
                        }
                    )

    report = {
        "experiment": "exp1_kv_borrow",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model_path": str(model_path),
            "device": str(resolved_device),
            "dtype": str(resolved_dtype),
            "store_mode": "http_live" if store_url else "direct_in_process",
            "store_url": store_url,
            "prompt_lengths": prompt_lengths,
            "max_new_tokens": max_new_tokens,
            "turn_delta_tokens": turn_delta_tokens,
            "compress_wire": compress_wire,
            "tool_wait_ms": tool_wait_ms,
            "link_profiles": {
                k: ({"bandwidth_mbps": v.bandwidth_mbps, "rtt_ms": v.rtt_ms} if v else {"live_unshaped": True})
                for k, v in link_profiles.items()
            },
        },
        "invariants": {
            "all_exact_token_match": all_tokens_exact,
            "all_within_ram_budget": all_within_budget,
        },
        "summary": summary_rows,
        "runs": detailed_runs,
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "exp1_kv_borrow.json"
    md_path = out_path / "exp1_kv_borrow.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    cfg = report["config"]
    inv = report["invariants"]
    lines = [
        "# Experiment 1: Bounded-RAM Cross-OS KV Borrowing",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Model**: `{cfg['model_path']}`",
        f"- **Device / Dtype**: `{cfg['device']}` / `{cfg['dtype']}`",
        f"- **Seam A Mode**: `{cfg['store_mode']}`" + (f" (`{cfg['store_url']}`)" if cfg["store_url"] else ""),
        f"- **Schedule**: 6-turn alternating sessions (`A1 -> B1 -> [prefetch A] B2 -> A2 -> [prefetch B] A3 -> B3`), `max_new_tokens={cfg['max_new_tokens']}`, `turn_delta_tokens={cfg['turn_delta_tokens']}`",
        f"- **Exact Token Equivalence (Lossless Policies)**: `{'PASS' if inv['all_exact_token_match'] else 'FAIL'}`",
        f"- **Strict RAM Budget Compliance**: `{'PASS' if inv['all_within_ram_budget'] else 'FAIL'}`",
        "",
        "## Summary Table (Evicted-Session Resume Turns `A2` & `B3`)",
        "",
        "| Prompt Len | Link Profile | Policy | KV Size (MiB) | Wire Put (MiB) | Resume TTFT (ms) | Fetch (ms) | Evict (ms) | Prefill (ms) | TTFT Speedup | Peak / Budget (MiB) | Prefetch Hits | Exact |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in report["summary"]:
        kv_mib = row["mean_resume_kv_bytes"] / (1024**2)
        wire_mib = row.get("total_wire_bytes_put", 0) / (1024**2)
        peak_mib = row["peak_ram_bytes"] / (1024**2)
        budget_mib = row["ram_budget_bytes"] / (1024**2)
        lines.append(
            f"| {row['prompt_length']} | `{row['link_profile']}` | `{row['policy']}` | "
            f"{kv_mib:.2f} | {wire_mib:.2f} | {row['mean_resume_ttft_ms']:.1f} | {row['mean_resume_fetch_ms']:.1f} | "
            f"{row['mean_resume_evict_ms']:.1f} | {row['mean_resume_prefill_ms']:.1f} | "
            f"{row['ttft_speedup_vs_recompute']:.2f}x | {peak_mib:.2f} / {budget_mib:.2f} | "
            f"{row['prefetch_hits']} | "
            f"{'YES' if row['exact_token_match'] else 'NO'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1: Bounded-RAM Cross-OS KV Borrowing Benchmark")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Local HF snapshot directory for Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt-lengths", default="64,192,384", help="Comma-separated initial prompt lengths")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="Greedy decoded tokens per turn")
    parser.add_argument("--turn-delta-tokens", type=int, default=16, help="New user tokens appended on Turn 2 and Turn 3")
    parser.add_argument(
        "--link-profiles",
        default="",
        help="Comma-separated link profiles (lan_1gbps,wifi_200mbps,tailscale_50mbps). Default: all 3 locally, or live_lan when --store-url is set.",
    )
    parser.add_argument("--store-url", default=None, help="Optional live Seam A HTTP URL (e.g. http://MOSS-2.local:8740)")
    parser.add_argument("--device", default="auto", help="Torch device: auto, cpu, mps, cuda")
    parser.add_argument("--compress-wire", action="store_true", help="Enable zlib level-1 compression on tensor wire")
    parser.add_argument("--tool-wait-ms", type=float, default=0.0, help="Optional simulated tool wait (ms) between turns")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Directory for JSON and Markdown outputs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    prompt_lengths = [int(x.strip()) for x in args.prompt_lengths.split(",") if x.strip()]

    link_profiles: dict[str, LinkProfile | None] | None = None
    if args.link_profiles.strip():
        selected = [x.strip() for x in args.link_profiles.split(",") if x.strip()]
        link_profiles = {}
        for name in selected:
            if name == "live_lan":
                link_profiles[name] = None
            elif name in DEFAULT_LINK_PROFILES:
                link_profiles[name] = DEFAULT_LINK_PROFILES[name]
            else:
                raise ValueError(f"Unknown link profile '{name}'. Choose from {list(DEFAULT_LINK_PROFILES.keys()) + ['live_lan']}")

    report = run_benchmark(
        model_path=args.model_path,
        prompt_lengths=prompt_lengths,
        max_new_tokens=args.max_new_tokens,
        turn_delta_tokens=args.turn_delta_tokens,
        link_profiles=link_profiles,
        store_url=args.store_url,
        device=args.device,
        compress_wire=args.compress_wire,
        tool_wait_ms=args.tool_wait_ms,
        out_dir=args.out_dir,
    )
    print(render_markdown_report(report))


if __name__ == "__main__":
    main()
