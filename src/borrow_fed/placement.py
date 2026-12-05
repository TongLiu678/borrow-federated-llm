"""Hybrid serial-parallel placement & KV Fetch-vs-Recompute analytical cost model.

Combines Borrow Storage node profiles (RAM budget, disk headroom) with link
bandwidth/RTT to choose:
  1. KV eviction action: `remote_lease_borrow` vs `local_disk_offload` vs `evict_recompute`
  2. Asymmetric Pipeline Parallelism (PP) layer split across heterogeneous nodes
     (e.g., MOSS-2.local + MacBook-Air.local) + per-stage hot-layer resident window.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .inventory import NodeProfile


@dataclass(frozen=True)
class LinkProfile:
    bandwidth_mbps: float
    rtt_ms: float

    def transfer_seconds(self, nbytes: int) -> float:
        return (self.rtt_ms / 1000.0) + (nbytes * 8.0) / (max(self.bandwidth_mbps, 1e-6) * 1_000_000.0)


@dataclass(frozen=True)
class KvDecision:
    policy: str  # "remote_lease_borrow", "local_disk_offload", "evict_recompute"
    estimated_fetch_seconds: float
    estimated_disk_seconds: float
    estimated_recompute_seconds: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StageAllocation:
    stage_id: int
    node_id: str
    start_layer: int
    end_layer: int  # exclusive
    max_resident_layers: int
    uses_cold_prefetch: bool

    @property
    def num_layers(self) -> int:
        return self.end_layer - self.start_layer

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["num_layers"] = self.num_layers
        return d


def decide_kv_action(
    *,
    kv_bytes: int,
    prefix_tokens: int,
    link: LinkProfile,
    local_disk_bw_mbps: float = 24000.0,  # ~3 GB/s NVMe
    prefill_tokens_per_sec: float = 400.0,
    remote_disk_admitted: bool = True,
    local_disk_admitted: bool = True,
) -> KvDecision:
    """Decide whether fetching borrowed remote KV beats recomputing or local disk spill."""
    t_remote = link.transfer_seconds(kv_bytes)
    t_disk = (kv_bytes * 8.0) / (max(local_disk_bw_mbps, 1e-6) * 1_000_000.0)
    # Approximate prefill cost (linear + quadratic attention growth for longer contexts)
    t_recompute = (prefix_tokens / max(prefill_tokens_per_sec, 1e-6)) * (1.0 + prefix_tokens / 4096.0)

    candidates: list[tuple[float, str, str]] = [(t_recompute, "evict_recompute", "recompute_cheapest")]
    if local_disk_admitted:
        candidates.append((t_disk, "local_disk_offload", "local_nvme_faster_than_recompute_and_remote"))
    if remote_disk_admitted:
        candidates.append((t_remote, "remote_lease_borrow", "remote_lease_faster_than_recompute"))

    best_t, best_policy, reason = min(candidates, key=lambda x: x[0])
    return KvDecision(
        policy=best_policy,
        estimated_fetch_seconds=t_remote,
        estimated_disk_seconds=t_disk,
        estimated_recompute_seconds=t_recompute,
        reason=reason,
    )


def plan_hybrid_pp(
    *,
    total_layers: int,
    layer_bytes: int,
    nodes: list[NodeProfile],
    overhead_bytes_per_node: int = 256 * 1024**2,
) -> list[StageAllocation]:
    """Asymmetrically partition layers proportional to node RAM budgets.

    If a node's assigned slice still exceeds its RAM budget, automatically caps
    `max_resident_layers` and enables Seam A cold-layer async prefetching.
    """
    if not nodes or total_layers <= 0:
        raise ValueError("Need at least one node and positive total_layers")

    weights = [max(1, n.ram_budget_bytes) for n in nodes]
    total_w = sum(weights)

    counts: list[int] = []
    assigned = 0
    for idx, w in enumerate(weights):
        if idx == len(weights) - 1:
            c = total_layers - assigned
        else:
            c = max(1, round(total_layers * (w / total_w)))
            c = min(c, total_layers - assigned - (len(weights) - 1 - idx))
        counts.append(c)
        assigned += c

    allocations: list[StageAllocation] = []
    cursor = 0
    for stage_id, (node, count) in enumerate(zip(nodes, counts)):
        avail_for_layers = max(layer_bytes, node.ram_budget_bytes - overhead_bytes_per_node)
        max_res = max(1, min(count, avail_for_layers // max(1, layer_bytes)))
        uses_cold = max_res < count
        allocations.append(
            StageAllocation(
                stage_id=stage_id,
                node_id=node.node_id,
                start_layer=cursor,
                end_layer=cursor + count,
                max_resident_layers=max_res,
                uses_cold_prefetch=uses_cold,
            )
        )
        cursor += count

    return allocations
