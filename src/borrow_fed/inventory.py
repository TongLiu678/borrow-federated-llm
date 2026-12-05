"""Read-only fleet inventory reader & portable memory/storage contract.

Integrates passively with existing borrow-offload storage-inventory-v1 snapshots
(moss.json, air.json) without modifying any background LaunchAgent services.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
import platform
import shutil
import time
from typing import Any


DEFAULT_INVENTORY_DIR = Path.home() / ".local/share/borrow-offload/storage-inventory-v1"
DEFAULT_MIN_DISK_RESERVE_BYTES = 4 * 1024**3  # Never let a host drop below 4 GiB free disk


@dataclass(frozen=True)
class NodeProfile:
    node_id: str
    host: str
    os_name: str
    ram_total_bytes: int
    ram_budget_bytes: int
    disk_free_bytes: int
    disk_reserve_bytes: int
    backend: str  # "mps", "cuda", "cpu"
    role: str  # "primary_compute", "edge_stage", "cold_storage"
    observed_at: float

    @property
    def usable_disk_bytes(self) -> int:
        return max(0, self.disk_free_bytes - self.disk_reserve_bytes)

    def can_admit_disk(self, size_bytes: int) -> bool:
        return size_bytes >= 0 and self.usable_disk_bytes >= size_bytes

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["usable_disk_bytes"] = self.usable_disk_bytes
        return data


@dataclass(frozen=True)
class MemorySnapshot:
    """Portable memory accounting aligned with borrow_offload.native_memory_contract."""

    current_committed_bytes: int
    peak_committed_bytes: int
    limit_bytes: int
    eviction_count: int = 0
    refusal_count: int = 0

    @property
    def headroom_bytes(self) -> int:
        return max(0, self.limit_bytes - self.current_committed_bytes)

    @property
    def under_pressure(self) -> bool:
        return self.current_committed_bytes >= int(self.limit_bytes * 0.85)

    def fits(self, request_bytes: int) -> bool:
        return self.current_committed_bytes + request_bytes <= self.limit_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_committed_bytes": self.current_committed_bytes,
            "peak_committed_bytes": self.peak_committed_bytes,
            "limit_bytes": self.limit_bytes,
            "headroom_bytes": self.headroom_bytes,
            "under_pressure": self.under_pressure,
            "eviction_count": self.eviction_count,
            "refusal_count": self.refusal_count,
        }


def detect_torch_backend() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _local_ram_total_bytes() -> int:
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        pass
    return 16 * 1024**3


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def load_fleet_inventory(
    inventory_dir: Path = DEFAULT_INVENTORY_DIR,
    *,
    local_ram_budget_bytes: int | None = None,
    air_ram_total_bytes: int = 16 * 1024**3,
    air_ram_budget_bytes: int = 6 * 1024**3,
    disk_reserve_bytes: int = DEFAULT_MIN_DISK_RESERVE_BYTES,
) -> dict[str, NodeProfile]:
    """Read borrow-offload inventory snapshots for moss + air (read-only)."""
    now = time.time()
    local_disk = shutil.disk_usage(str(Path.home())).free
    local_ram = _local_ram_total_bytes()
    local_budget = local_ram_budget_bytes or int(local_ram * 0.5)
    local_backend = detect_torch_backend()

    nodes: dict[str, NodeProfile] = {}

    moss_doc = _read_json_safe(inventory_dir / "moss.json")
    moss_host = "MOSS-2.local"
    moss_free = local_disk
    moss_ts = now
    if moss_doc and isinstance(moss_doc.get("volumes"), list):
        for vol in moss_doc["volumes"]:
            if vol.get("id") == "moss":
                moss_host = str(vol.get("host") or moss_host)
                moss_free = int(vol.get("free_bytes") or local_disk)
                moss_ts = float(vol.get("observed_at") or now)
                break

    nodes["moss"] = NodeProfile(
        node_id="moss",
        host=moss_host,
        os_name=platform.system().lower(),
        ram_total_bytes=local_ram,
        ram_budget_bytes=local_budget,
        disk_free_bytes=moss_free,
        disk_reserve_bytes=disk_reserve_bytes,
        backend=local_backend,
        role="primary_compute",
        observed_at=moss_ts,
    )

    air_doc = _read_json_safe(inventory_dir / "air.json")
    if air_doc:
        air_free = int(air_doc.get("free_bytes") or 0)
        # Air has tight SSD space (~10 GiB): keep a strict 6 GiB reserve so we never fill its disk.
        air_reserve = max(disk_reserve_bytes, 6 * 1024**3)
        nodes["air"] = NodeProfile(
            node_id="air",
            host=str(air_doc.get("host") or "MacBook-Air.local"),
            os_name="darwin",
            ram_total_bytes=air_ram_total_bytes,
            ram_budget_bytes=air_ram_budget_bytes,
            disk_free_bytes=air_free,
            disk_reserve_bytes=air_reserve,
            backend="mps",
            role="edge_stage",
            observed_at=float(air_doc.get("observed_at") or now),
        )
    else:
        nodes["air"] = NodeProfile(
            node_id="air",
            host="MacBook-Air.local",
            os_name="darwin",
            ram_total_bytes=air_ram_total_bytes,
            ram_budget_bytes=air_ram_budget_bytes,
            disk_free_bytes=10 * 1024**3,
            disk_reserve_bytes=6 * 1024**3,
            backend="mps",
            role="edge_stage",
            observed_at=now,
        )

    return nodes


def resolve_hf_model_path(
    repo_id: str,
    cache_dir_name: str,
    env_var: str = "BORROW_FED_MODEL_PATH",
) -> str:
    """Resolve a local cached HuggingFace snapshot if present, else fall back to env/repo ID."""
    override = os.environ.get(env_var)
    if override:
        return override
    snapshots_dir = Path.home() / ".cache/huggingface/hub" / cache_dir_name / "snapshots"
    if snapshots_dir.is_dir():
        candidates = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
        if candidates:
            return str(candidates[0])
    return repo_id
