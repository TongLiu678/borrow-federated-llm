"""Lightweight Loop Engineering telemetry sidecar & friction analyzer for Borrow Federated LLM.

Pure stdlib append-only JSONL observer that runs out of the critical inference path
(best-effort writes, never raises into serving) and summarizes empirical operational
frictions (failovers, errors, TTFT outliers, low-throughput runs) for offline tuning.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
from typing import Any


def _safe_int(val: Any) -> int:
    try:
        if isinstance(val, bool):
            return 0
        return int(val or 0)
    except (TypeError, ValueError):
        return 0


def _safe_pos_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


class TelemetryLogger:
    """Thread-safe, best-effort JSONL logger for gateway & runtime telemetry."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    def record(self, event: dict[str, Any]) -> None:
        try:
            payload = dict(event)
            if not payload.get("schema_version"):
                payload["schema_version"] = 1
            if not payload.get("ts"):
                payload["ts"] = _now_iso()
            line = (
                json.dumps(payload, ensure_ascii=False, default=str)
                .replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029")
            )
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except (OSError, TypeError, ValueError, UnicodeError):
            return


def load_telemetry_events(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path).expanduser()
    if not p.is_file():
        return []
    try:
        raw_text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for raw in raw_text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


def summarize_telemetry(path: str | Path) -> dict[str, Any]:
    """Aggregate gateway JSONL records and detect empirical friction signals."""
    events = load_telemetry_events(path)
    reqs = [e for e in events if e.get("event", "chat_completion") == "chat_completion"]
    stream_reqs = sum(1 for e in reqs if e.get("stream"))
    error_reqs = [e for e in reqs if e.get("error")]
    failover_reqs = [e for e in reqs if e.get("failover_triggered")]

    total_prompt_tokens = sum(_safe_int(e.get("prompt_tokens")) for e in reqs)
    total_prefix_cached_tokens = sum(_safe_int(e.get("prefix_cached_tokens")) for e in reqs)
    total_completion_tokens = sum(_safe_int(e.get("completion_tokens")) for e in reqs)
    total_wire_bytes = sum(_safe_int(e.get("wire_bytes")) for e in reqs)
    raw_hit = total_prefix_cached_tokens / total_prompt_tokens if total_prompt_tokens > 0 else 0.0
    prefix_hit_rate = round(min(1.0, max(0.0, raw_hit)), 4)

    ttfts = sorted(
        v
        for e in reqs
        if not e.get("error") and (v := _safe_pos_float(e.get("ttft_ms"))) is not None
    )
    tps_vals = sorted(
        v
        for e in reqs
        if not e.get("error") and (v := _safe_pos_float(e.get("decode_tokens_per_sec"))) is not None
    )

    ttft_p50 = round(_percentile(ttfts, 50.0), 2)
    ttft_p95 = round(_percentile(ttfts, 95.0), 2)
    tps_median = round(statistics.median(tps_vals), 2) if tps_vals else 0.0

    frictions: list[dict[str, Any]] = []
    if failover_reqs:
        frictions.append(
            {
                "kind": "failover_triggered",
                "severity": "high",
                "count": len(failover_reqs),
                "evidence": f"{len(failover_reqs)} request(s) fell back from two_node_zero_disk to local_solo",
                "suggested_action": "Inspect remote worker link health, USB-C Keep-Alive timeouts, and memory headroom.",
            }
        )
    if error_reqs:
        frictions.append(
            {
                "kind": "request_error",
                "severity": "high",
                "count": len(error_reqs),
                "evidence": "; ".join(str(e.get("error"))[:120] for e in error_reqs[:3]),
                "suggested_action": "Turn failing payload/condition into a hermetic pytest regression in tests/test_zero_disk_and_gateway.py.",
            }
        )
    outliers = [
        e for e in reqs
        if not e.get("error")
        and (tv := _safe_pos_float(e.get("ttft_ms"))) is not None
        and ttft_p50 > 0
        and tv > 2.5 * ttft_p50
        and tv > 100.0
    ]
    if outliers:
        worst = max(_safe_pos_float(e.get("ttft_ms")) or 0.0 for e in outliers)
        frictions.append(
            {
                "kind": "ttft_outlier",
                "severity": "medium",
                "count": len(outliers),
                "evidence": f"max ttft_ms={worst:.1f} vs p50={ttft_p50:.1f}ms",
                "suggested_action": "Check prompt KV cache hit rate, prefix eviction, or cold-layer prefetch overlap.",
            }
        )
    low_tps = [
        e for e in reqs
        if not e.get("error")
        and _safe_int(e.get("completion_tokens")) >= 8
        and (dv := _safe_pos_float(e.get("decode_tokens_per_sec"))) is not None
        and dv < 3.0
    ]
    if low_tps:
        worst_tps = min(_safe_pos_float(e.get("decode_tokens_per_sec")) or 0.0 for e in low_tps)
        frictions.append(
            {
                "kind": "low_throughput",
                "severity": "medium",
                "count": len(low_tps),
                "evidence": f"min decode_tokens_per_sec={worst_tps:.2f} tok/s (< 3.0 tok/s)",
                "suggested_action": "Verify Pure-MLX 4-bit mode vs MPS fallback and wire INT8/pushdown activation.",
            }
        )

    return {
        "schema_version": 1,
        "log_path": str(Path(path).expanduser()),
        "requests_total": len(reqs),
        "stream_requests": stream_reqs,
        "errors_total": len(error_reqs),
        "failover_events": len(failover_reqs),
        "total_prompt_tokens": total_prompt_tokens,
        "total_prefix_cached_tokens": total_prefix_cached_tokens,
        "prefix_cache_hit_rate": prefix_hit_rate,
        "total_completion_tokens": total_completion_tokens,
        "total_wire_bytes": total_wire_bytes,
        "ttft_ms_p50": ttft_p50,
        "ttft_ms_p95": ttft_p95,
        "decode_tps_median": tps_median,
        "frictions": frictions,
    }


def format_telemetry_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# Borrow Federated LLM Telemetry Summary ({summary['log_path']})",
        "",
        f"- Requests: `{summary['requests_total']}` (stream=`{summary['stream_requests']}`, errors=`{summary['errors_total']}`, failovers=`{summary['failover_events']}`)",
        f"- Tokens: prompt=`{summary['total_prompt_tokens']}` (prefix_cached=`{summary.get('total_prefix_cached_tokens', 0)}`, hit_rate=`{summary.get('prefix_cache_hit_rate', 0.0):.2%}`), completion=`{summary['total_completion_tokens']}`, wire_bytes=`{summary['total_wire_bytes']}`",
        f"- Latency/Speed: TTFT p50=`{summary['ttft_ms_p50']} ms`, p95=`{summary['ttft_ms_p95']} ms`, decode median=`{summary['decode_tps_median']} tok/s`",
        "",
        "## Empirical Frictions",
    ]
    frictions = summary.get("frictions") or []
    if not frictions:
        lines.append("- None observed.")
    else:
        for fr in frictions:
            lines.append(
                f"- **[{fr['severity'].upper()}] {fr['kind']}** (count={fr['count']}): {fr['evidence']} -> {fr['suggested_action']}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and summarize Borrow Federated LLM gateway telemetry")
    parser.add_argument(
        "--log",
        default=os.environ.get("BORROW_FED_TELEMETRY_LOG", "results/gateway_telemetry.jsonl"),
        help="Path to gateway JSONL telemetry log",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args(argv)
    summary = summarize_telemetry(args.log)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_telemetry_report(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
