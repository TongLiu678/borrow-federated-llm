"""Bounded-RAM Multi-Session KV Runtime with Cross-OS Seam A Borrowing & Async Prefetch.

Implements four eviction/restoration policies under a strict resident KV memory budget:
  1. `evict_recompute`: Drop evicted KV cache; recompute full prompt prefix on resume.
  2. `local_disk_offload`: Serialize evicted KV via `pack_kv_layers` to local disk; reload on resume.
  3. `remote_lease_borrow`: Serialize evicted KV via `pack_kv_layers` to Seam A (`kv_block`); fetch on resume.
  4. `remote_lease_prefetch`: Same as `remote_lease_borrow`, plus background `prefetch_session` on a
     `ThreadPoolExecutor` so remote I/O + deserialization overlaps with another session's compute or wait.

Supports `transformers` 5.x (`DynamicCache.layers`) as well as 4.x (`key_cache`/`value_cache`),
and seamlessly runs on CPU (`float32`), Apple Silicon MPS (`float16`), or CUDA (`float16`).
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from borrow_fed.inventory import MemorySnapshot, detect_torch_backend, resolve_hf_model_path
from borrow_fed.leased_store import DirectLeasedTensorClient, LeasedTensorClient
from borrow_fed.tensor_wire import pack_kv_layers, unpack_kv_layers


DEFAULT_MODEL_PATH = resolve_hf_model_path(
    "Qwen/Qwen2.5-0.5B-Instruct",
    "models--Qwen--Qwen2.5-0.5B-Instruct",
)

VALID_POLICIES = (
    "evict_recompute",
    "local_disk_offload",
    "remote_lease_borrow",
    "remote_lease_prefetch",
    "remote_lease_async_wb",
)

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_.:-]")


def resolve_device_and_dtype(
    device: str | torch.device = "auto",
    dtype: torch.dtype | None = None,
) -> tuple[torch.device, torch.dtype]:
    """Resolve runtime device (`auto` -> cuda/mps/cpu) and matching default dtype."""
    if isinstance(device, torch.device):
        resolved = device
    elif device == "auto":
        resolved = torch.device(detect_torch_backend())
    else:
        resolved = torch.device(device)

    if dtype is None:
        resolved_dtype = torch.float32 if resolved.type == "cpu" else torch.float16
    else:
        resolved_dtype = dtype
    return resolved, resolved_dtype


def extract_kv_layers(past_key_values: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract per-layer (key, value) tensors from transformers 5.x or 4.x DynamicCache."""
    if past_key_values is None:
        return []
    if hasattr(past_key_values, "layers"):
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in past_key_values.layers:
            if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
                out.append((layer.keys, layer.values))
        return out
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    return [(k, v) for k, v in past_key_values]


def build_dynamic_cache(
    kv_layers: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> DynamicCache:
    """Reconstruct a transformers DynamicCache from per-layer (key, value) tuples."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_layers):
        if device is not None or dtype is not None:
            k = k.to(device=device if device is not None else k.device, dtype=dtype if dtype is not None else k.dtype)
            v = v.to(device=device if device is not None else v.device, dtype=dtype if dtype is not None else v.dtype)
        cache.update(k, v, layer_idx)
    return cache


def dynamic_cache_nbytes(past_key_values: Any) -> int:
    """Exact total bytes occupied by all key and value tensors in a DynamicCache."""
    total = 0
    for k, v in extract_kv_layers(past_key_values):
        total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total


def estimate_kv_bytes_for_tokens(model_config: Any, num_tokens: int, dtype: torch.dtype) -> int:
    """Exact expected KV cache bytes for a batch-size-1 sequence of `num_tokens` tokens."""
    if num_tokens <= 0:
        return 0
    num_layers = int(getattr(model_config, "num_hidden_layers"))
    num_kv_heads = int(getattr(model_config, "num_key_value_heads", getattr(model_config, "num_attention_heads")))
    head_dim = getattr(model_config, "head_dim", None)
    if head_dim is None:
        head_dim = int(getattr(model_config, "hidden_size")) // int(getattr(model_config, "num_attention_heads"))
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    return 2 * num_layers * num_kv_heads * int(head_dim) * int(num_tokens) * elem_bytes


def _crop_dynamic_cache(cache: DynamicCache, max_length: int) -> DynamicCache:
    """Crop DynamicCache in-place (or rebuild if crop is unavailable) to `max_length` tokens."""
    if hasattr(cache, "crop"):
        cache.crop(max_length)
        return cache
    layers = [(k[:, :, :max_length, :].contiguous(), v[:, :, :max_length, :].contiguous()) for k, v in extract_kv_layers(cache)]
    return build_dynamic_cache(layers)


def _safe_object_key(session_id: str, revision: int) -> str:
    """Create a Seam A compliant object key matching `[A-Za-z0-9_.:-]{1,128}`."""
    sanitized = _SAFE_KEY_RE.sub("_", session_id)
    if not sanitized or len(sanitized) > 64:
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
        sanitized = f"{sanitized[:40]}_{digest}" if sanitized else digest
    return f"kv-{sanitized}-r{revision}"


@dataclass(frozen=True)
class TurnMetrics:
    output_tokens: list[int]
    reused_tokens: int
    prefill_tokens: int
    ttft_seconds: float
    decode_seconds: float
    fetch_seconds: float
    evict_seconds: float
    wall_seconds: float
    cache_hit_tier: str  # "ram" | "disk" | "remote" | "prefetch_hit" | "recompute"
    kv_bytes: int
    session_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _ResidentSession:
    session_id: str
    token_ids: list[int]
    cache: DynamicCache
    kv_bytes: int


@dataclass
class _OffloadedMeta:
    session_id: str
    token_ids: list[int]
    kv_bytes: int
    tier: str  # "disk" or "remote"
    location: str  # filesystem path for disk, Seam A object key for remote
    revision: int


@dataclass
class _PrefetchResult:
    session_id: str
    revision: int
    token_ids: list[int]
    kv_layers: list[tuple[torch.Tensor, torch.Tensor]]
    kv_bytes: int
    io_seconds: float


class BoundedKvRuntime:
    """Bounded-RAM multi-session causal LM runtime with LRU KV eviction and Seam A borrowing."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        *,
        policy: str = "evict_recompute",
        ram_budget_bytes: int = 16 * 1024**2,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
        disk_offload_dir: str | Path | None = None,
        lease_client: DirectLeasedTensorClient | LeasedTensorClient | None = None,
        compress_wire: bool = False,
        wire_dtype: torch.dtype | None = None,
        model: AutoModelForCausalLM | None = None,
        tokenizer: AutoTokenizer | None = None,
        max_prefetch_workers: int = 2,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"Unsupported policy '{policy}'. Expected one of {VALID_POLICIES}")
        if ram_budget_bytes <= 0:
            raise ValueError("ram_budget_bytes must be positive")

        self.model_path = str(model_path)
        self.policy = policy
        self.ram_budget_bytes = int(ram_budget_bytes)
        self.device, self.dtype = resolve_device_and_dtype(device=device, dtype=dtype)
        self.compress_wire = bool(compress_wire)
        self.wire_dtype = wire_dtype

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)

        if model is not None:
            self.model = model
            first_param = next(self.model.parameters())
            self.device = first_param.device
            self.dtype = first_param.dtype
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                local_files_only=True,
                dtype=self.dtype,
            )
            self.model.to(self.device)
            self.model.eval()

        # Storage / transport backends
        self._owns_disk_dir = False
        self.disk_offload_dir: Path | None = None
        if self.policy == "local_disk_offload":
            if disk_offload_dir is None:
                self.disk_offload_dir = Path(tempfile.mkdtemp(prefix="borrow_fed_kv_disk_"))
                self._owns_disk_dir = True
            else:
                self.disk_offload_dir = Path(disk_offload_dir)
                self.disk_offload_dir.mkdir(parents=True, exist_ok=True)

        self.lease_client = lease_client
        if self.policy in ("remote_lease_borrow", "remote_lease_prefetch", "remote_lease_async_wb"):
            if self.lease_client is None:
                raise ValueError(f"Policy '{self.policy}' requires a lease_client (DirectLeasedTensorClient or LeasedTensorClient)")
            if not getattr(self.lease_client, "lease_id", None):
                self.lease_client.open_lease(
                    owner=f"exp1-{self.policy}",
                    max_bytes=max(256 * 1024**2, self.ram_budget_bytes * 16),
                    ttl_seconds=3600.0,
                )

        self._prefetch_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=max(1, int(max_prefetch_workers)), thread_name_prefix="kv-prefetch")
            if self.policy in ("remote_lease_prefetch", "remote_lease_async_wb")
            else None
        )
        self._writeback_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=max(1, int(max_prefetch_workers)), thread_name_prefix="kv-writeback")
            if self.policy == "remote_lease_async_wb"
            else None
        )

        # Runtime state
        self._lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._resident: OrderedDict[str, _ResidentSession] = OrderedDict()
        self._offloaded: dict[str, _OffloadedMeta] = {}
        self._revisions: dict[str, int] = {}
        self._prefetch_futures: dict[str, tuple[int, Future[_PrefetchResult]]] = {}
        self._writeback_futures: dict[str, tuple[int, Future[dict[str, Any]]]] = {}

        # Accounting
        self._current_committed_bytes = 0
        self._peak_committed_bytes = 0
        self._eviction_count = 0
        self._refusal_count = 0
        self._ram_hits = 0
        self._disk_hits = 0
        self._remote_hits = 0
        self._prefetch_hits = 0
        self._prefetch_requests = 0
        self._writeback_submitted = 0
        self._writeback_waits = 0
        self._total_wire_bytes_put = 0
        self._recomputes = 0

    def __enter__(self) -> "BoundedKvRuntime":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    def estimate_kv_bytes(self, num_tokens: int) -> int:
        return estimate_kv_bytes_for_tokens(self.model.config, num_tokens, self.dtype)

    def memory_snapshot(self) -> MemorySnapshot:
        with self._lock:
            return MemorySnapshot(
                current_committed_bytes=self._current_committed_bytes,
                peak_committed_bytes=self._peak_committed_bytes,
                limit_bytes=self.ram_budget_bytes,
                eviction_count=self._eviction_count,
                refusal_count=self._refusal_count,
            )

    def resident_session_ids(self) -> list[str]:
        with self._lock:
            return list(self._resident.keys())

    def offloaded_session_ids(self) -> list[str]:
        with self._lock:
            return list(self._offloaded.keys())

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "policy": self.policy,
                "device": str(self.device),
                "dtype": str(self.dtype),
                "wire_dtype": str(self.wire_dtype) if self.wire_dtype is not None else str(self.dtype),
                "compress_wire": self.compress_wire,
                "memory": self.memory_snapshot().to_dict(),
                "ram_hits": self._ram_hits,
                "disk_hits": self._disk_hits,
                "remote_hits": self._remote_hits,
                "prefetch_hits": self._prefetch_hits,
                "prefetch_requests": self._prefetch_requests,
                "writeback_submitted": self._writeback_submitted,
                "writeback_waits": self._writeback_waits,
                "total_wire_bytes_put": self._total_wire_bytes_put,
                "recomputes": self._recomputes,
                "resident_sessions": list(self._resident.keys()),
                "offloaded_sessions": list(self._offloaded.keys()),
            }

    def _cancel_prefetch(self, session_id: str) -> None:
        entry = self._prefetch_futures.pop(session_id, None)
        if entry is not None:
            _, fut = entry
            fut.cancel()

    def _evict_one_lru(self, protected_session_id: str | None = None) -> float:
        """Evict the least-recently-used resident session (excluding `protected_session_id`)."""
        victim_id: str | None = None
        for sid in self._resident.keys():
            if sid != protected_session_id:
                victim_id = sid
                break
        if victim_id is None:
            return 0.0

        t0 = time.perf_counter()
        victim = self._resident.pop(victim_id)
        self._current_committed_bytes = max(0, self._current_committed_bytes - victim.kv_bytes)
        self._eviction_count += 1
        self._cancel_prefetch(victim_id)

        rev = self._revisions.get(victim_id, 0) + 1
        self._revisions[victim_id] = rev

        if self.policy == "evict_recompute":
            # Drop KV cache entirely; full prompt prefix will be recomputed on resume.
            self._offloaded.pop(victim_id, None)
        elif self.policy == "local_disk_offload":
            assert self.disk_offload_dir is not None
            kv_layers = extract_kv_layers(victim.cache)
            payload = pack_kv_layers(
                kv_layers,
                metadata={"session_id": victim_id, "revision": rev, "seq_len": len(victim.token_ids)},
                compress=self.compress_wire,
            )
            key = _safe_object_key(victim_id, rev)
            target_path = self.disk_offload_dir / f"{key}.kv.bin"
            tmp_path = target_path.with_suffix(".tmp")
            tmp_path.write_bytes(payload)
            tmp_path.replace(target_path)
            # Clean up previous disk file for this session if any
            old = self._offloaded.get(victim_id)
            if old is not None and old.tier == "disk":
                old_path = Path(old.location)
                if old_path != target_path:
                    old_path.unlink(missing_ok=True)
            self._offloaded[victim_id] = _OffloadedMeta(
                session_id=victim_id,
                token_ids=list(victim.token_ids),
                kv_bytes=victim.kv_bytes,
                tier="disk",
                location=str(target_path),
                revision=rev,
            )
        elif self.policy in ("remote_lease_borrow", "remote_lease_prefetch"):
            assert self.lease_client is not None
            kv_layers = extract_kv_layers(victim.cache)
            payload = pack_kv_layers(
                kv_layers,
                metadata={"session_id": victim_id, "revision": rev, "seq_len": len(victim.token_ids)},
                wire_dtype=self.wire_dtype,
                compress=self.compress_wire,
            )
            key = _safe_object_key(victim_id, rev)
            old = self._offloaded.get(victim_id)
            self.lease_client.put("kv_block", key, payload)
            self._total_wire_bytes_put += len(payload)
            if old is not None and old.tier == "remote" and old.location != key:
                try:
                    self.lease_client.delete("kv_block", old.location)
                except Exception:
                    pass
            self._offloaded[victim_id] = _OffloadedMeta(
                session_id=victim_id,
                token_ids=list(victim.token_ids),
                kv_bytes=victim.kv_bytes,
                tier="remote",
                location=key,
                revision=rev,
            )
        elif self.policy == "remote_lease_async_wb":
            assert self.lease_client is not None
            assert self._writeback_executor is not None
            # Detach CPU tensor snapshots quickly so resident RAM is released immediately,
            # while serialization + network PUT execute asynchronously on a background thread.
            kv_layers_cpu = [
                (k.detach().to("cpu", copy=False), v.detach().to("cpu", copy=False))
                for k, v in extract_kv_layers(victim.cache)
            ]
            key = _safe_object_key(victim_id, rev)
            old = self._offloaded.get(victim_id)
            old_key = old.location if (old is not None and old.tier == "remote" and old.location != key) else None
            prev_wb_entry = self._writeback_futures.get(victim_id)
            prev_wb_fut = prev_wb_entry[1] if prev_wb_entry is not None else None
            seq_len = len(victim.token_ids)
            self._writeback_submitted += 1
            fut = self._writeback_executor.submit(
                self._bg_evict_upload,
                victim_id,
                rev,
                key,
                old_key,
                kv_layers_cpu,
                seq_len,
                prev_wb_fut,
            )
            self._writeback_futures[victim_id] = (rev, fut)
            self._offloaded[victim_id] = _OffloadedMeta(
                session_id=victim_id,
                token_ids=list(victim.token_ids),
                kv_bytes=victim.kv_bytes,
                tier="remote",
                location=key,
                revision=rev,
            )

        # Explicitly drop reference to victim tensors
        del victim
        return time.perf_counter() - t0

    def _evict_lru_until_fits(self, additional_bytes: int, protected_session_id: str | None = None) -> float:
        evict_seconds = 0.0
        while self._current_committed_bytes + additional_bytes > self.ram_budget_bytes:
            # Check whether any non-protected session remains to evict
            has_victim = any(sid != protected_session_id for sid in self._resident.keys())
            if not has_victim:
                break
            evict_seconds += self._evict_one_lru(protected_session_id=protected_session_id)
        return evict_seconds

    def evict_session(self, session_id: str) -> float:
        """Explicitly evict a specific resident session according to the active policy."""
        with self._lock:
            if session_id not in self._resident:
                return 0.0
            # Move target to LRU front and evict it
            self._resident.move_to_end(session_id, last=False)
            return self._evict_one_lru(protected_session_id=None)

    def _bg_evict_upload(
        self,
        session_id: str,
        revision: int,
        key: str,
        old_key: str | None,
        kv_layers_cpu: list[tuple[torch.Tensor, torch.Tensor]],
        seq_len: int,
        prev_wb_fut: Future[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        assert self.lease_client is not None
        if prev_wb_fut is not None:
            try:
                prev_wb_fut.result()
            except Exception:
                pass
        payload = pack_kv_layers(
            kv_layers_cpu,
            metadata={"session_id": session_id, "revision": revision, "seq_len": seq_len},
            wire_dtype=self.wire_dtype,
            compress=self.compress_wire,
        )
        res = self.lease_client.put("kv_block", key, payload)
        with self._stats_lock:
            self._total_wire_bytes_put += len(payload)
        if old_key is not None:
            try:
                self.lease_client.delete("kv_block", old_key)
            except Exception:
                pass
        return res

    def _await_writeback(self, session_id: str, revision: int) -> None:
        wb_entry = self._writeback_futures.get(session_id)
        if wb_entry is not None and wb_entry[0] == revision:
            fut = wb_entry[1]
            if not fut.done():
                with self._stats_lock:
                    self._writeback_waits += 1
            fut.result()

    def _bg_fetch_and_unpack(
        self,
        meta: _OffloadedMeta,
        wb_fut: Future[dict[str, Any]] | None = None,
    ) -> _PrefetchResult:
        assert self.lease_client is not None
        t0 = time.perf_counter()
        if wb_fut is not None:
            wb_fut.result()
        payload, _ = self.lease_client.get("kv_block", meta.location)
        # Unpack on CPU in background thread for full thread-safety across CPU/MPS/CUDA;
        # foreground moves to target device (zero-copy on CPU, fast unified memory on MPS).
        kv_layers, _ = unpack_kv_layers(payload, device="cpu", target_dtype=self.dtype)
        io_seconds = time.perf_counter() - t0
        return _PrefetchResult(
            session_id=meta.session_id,
            revision=meta.revision,
            token_ids=list(meta.token_ids),
            kv_layers=kv_layers,
            kv_bytes=meta.kv_bytes,
            io_seconds=io_seconds,
        )

    def prefetch_session(self, session_id: str) -> bool:
        """Schedule asynchronous remote fetch & unpack for an offloaded session.

        Active for `remote_lease_prefetch` and `remote_lease_async_wb`; returns True
        if a prefetch is scheduled or already in flight, False otherwise.
        """
        if self.policy not in ("remote_lease_prefetch", "remote_lease_async_wb") or self._prefetch_executor is None:
            return False
        with self._lock:
            if session_id in self._resident:
                return False
            meta = self._offloaded.get(session_id)
            if meta is None or meta.tier != "remote":
                return False
            existing = self._prefetch_futures.get(session_id)
            if existing is not None and existing[0] == meta.revision and not existing[1].cancelled():
                return True
            wb_entry = self._writeback_futures.get(session_id)
            wb_fut = wb_entry[1] if (wb_entry is not None and wb_entry[0] == meta.revision) else None
            self._prefetch_requests += 1
            fut = self._prefetch_executor.submit(self._bg_fetch_and_unpack, meta, wb_fut)
            self._prefetch_futures[session_id] = (meta.revision, fut)
            return True

    def generate_turn(
        self,
        session_id: str,
        prompt_ids: Sequence[int] | torch.Tensor,
        max_new_tokens: int = 16,
    ) -> TurnMetrics:
        """Run one multi-turn greedy decoding turn for `session_id` under `ram_budget_bytes`."""
        if isinstance(prompt_ids, torch.Tensor):
            prompt_list = [int(x) for x in prompt_ids.detach().reshape(-1).tolist()]
        else:
            prompt_list = [int(x) for x in prompt_ids]

        if not prompt_list:
            raise ValueError("prompt_ids must be non-empty")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")

        turn_start = time.perf_counter()
        final_seq_len = len(prompt_list) + max(0, max_new_tokens - 1)
        projected_bytes = self.estimate_kv_bytes(final_seq_len)

        with self._lock:
            if projected_bytes > self.ram_budget_bytes:
                self._refusal_count += 1
                raise MemoryError(
                    f"Session '{session_id}' projected KV size ({projected_bytes} B) "
                    f"exceeds ram_budget_bytes ({self.ram_budget_bytes} B)"
                )

            evict_seconds = 0.0
            fetch_seconds = 0.0
            cache: DynamicCache | None = None
            cached_ids: list[int] = []
            cache_hit_tier = "recompute"

            if session_id in self._resident:
                resident = self._resident[session_id]
                self._resident.move_to_end(session_id)
                extra_bytes = max(0, projected_bytes - resident.kv_bytes)
                evict_seconds = self._evict_lru_until_fits(extra_bytes, protected_session_id=session_id)
                cache = resident.cache
                cached_ids = list(resident.token_ids)
                cache_hit_tier = "ram"
                self._ram_hits += 1
            else:
                evict_seconds = self._evict_lru_until_fits(projected_bytes, protected_session_id=session_id)
                meta = self._offloaded.get(session_id)

                if meta is not None and self.policy == "local_disk_offload" and meta.tier == "disk":
                    t_fetch = time.perf_counter()
                    payload = Path(meta.location).read_bytes()
                    kv_layers, _ = unpack_kv_layers(payload, device=self.device, target_dtype=self.dtype)
                    cache = build_dynamic_cache(kv_layers)
                    self._sync_device()
                    fetch_seconds = time.perf_counter() - t_fetch
                    cached_ids = list(meta.token_ids)
                    cache_hit_tier = "disk"
                    self._disk_hits += 1
                    self._offloaded.pop(session_id, None)

                elif meta is not None and self.policy in ("remote_lease_prefetch", "remote_lease_async_wb") and meta.tier == "remote":
                    pref_entry = self._prefetch_futures.pop(session_id, None)
                    if pref_entry is not None and pref_entry[0] == meta.revision and not pref_entry[1].cancelled():
                        t_fetch = time.perf_counter()
                        pref_res = pref_entry[1].result()
                        cache = build_dynamic_cache(pref_res.kv_layers, device=self.device, dtype=self.dtype)
                        self._sync_device()
                        fetch_seconds = time.perf_counter() - t_fetch
                        cached_ids = list(pref_res.token_ids)
                        cache_hit_tier = "prefetch_hit"
                        self._prefetch_hits += 1
                        self._offloaded.pop(session_id, None)
                    else:
                        assert self.lease_client is not None
                        t_fetch = time.perf_counter()
                        self._await_writeback(session_id, meta.revision)
                        payload, _ = self.lease_client.get("kv_block", meta.location)
                        kv_layers, _ = unpack_kv_layers(payload, device=self.device, target_dtype=self.dtype)
                        cache = build_dynamic_cache(kv_layers)
                        self._sync_device()
                        fetch_seconds = time.perf_counter() - t_fetch
                        cached_ids = list(meta.token_ids)
                        cache_hit_tier = "remote"
                        self._remote_hits += 1
                        self._offloaded.pop(session_id, None)

                elif meta is not None and self.policy == "remote_lease_borrow" and meta.tier == "remote":
                    assert self.lease_client is not None
                    t_fetch = time.perf_counter()
                    payload, _ = self.lease_client.get("kv_block", meta.location)
                    kv_layers, _ = unpack_kv_layers(payload, device=self.device, target_dtype=self.dtype)
                    cache = build_dynamic_cache(kv_layers)
                    self._sync_device()
                    fetch_seconds = time.perf_counter() - t_fetch
                    cached_ids = list(meta.token_ids)
                    cache_hit_tier = "remote"
                    self._remote_hits += 1
                    self._offloaded.pop(session_id, None)

                else:
                    cache = None
                    cached_ids = []
                    cache_hit_tier = "recompute"
                    self._recomputes += 1

            # Match longest reusable prefix (leave at least 1 token to run forward pass)
            reused_tokens = 0
            if cache is not None and cached_ids:
                max_common = min(len(cached_ids), len(prompt_list) - 1)
                while reused_tokens < max_common and cached_ids[reused_tokens] == prompt_list[reused_tokens]:
                    reused_tokens += 1
                if reused_tokens > 0:
                    if len(cached_ids) > reused_tokens:
                        cache = _crop_dynamic_cache(cache, reused_tokens)
                else:
                    cache = None
                    if cache_hit_tier != "recompute":
                        cache_hit_tier = "recompute"
                        self._recomputes += 1

            suffix_ids = prompt_list[reused_tokens:]
            prefill_tokens = len(suffix_ids)

            inp = torch.tensor([suffix_ids], dtype=torch.long, device=self.device)
            output_tokens: list[int] = []

            with torch.no_grad():
                out = self.model(input_ids=inp, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                if max_new_tokens > 0:
                    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                    output_tokens.append(next_tok)
                self._sync_device()
                ttft_seconds = time.perf_counter() - turn_start

                decode_start = time.perf_counter()
                for _ in range(max(0, max_new_tokens - 1)):
                    step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=step_inp, past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                    output_tokens.append(next_tok)
                self._sync_device()
                decode_seconds = time.perf_counter() - decode_start

            final_cached_ids = list(prompt_list) + output_tokens[:-1] if max_new_tokens > 0 else list(prompt_list)
            actual_kv_bytes = dynamic_cache_nbytes(cache)

            self._resident[session_id] = _ResidentSession(
                session_id=session_id,
                token_ids=final_cached_ids,
                cache=cache,
                kv_bytes=actual_kv_bytes,
            )
            self._resident.move_to_end(session_id)
            self._current_committed_bytes = sum(s.kv_bytes for s in self._resident.values())
            if self._current_committed_bytes > self.ram_budget_bytes:
                evict_seconds += self._evict_lru_until_fits(0, protected_session_id=session_id)
                self._current_committed_bytes = sum(s.kv_bytes for s in self._resident.values())
            if self._current_committed_bytes > self._peak_committed_bytes:
                self._peak_committed_bytes = self._current_committed_bytes

            wall_seconds = time.perf_counter() - turn_start
            return TurnMetrics(
                output_tokens=output_tokens,
                reused_tokens=reused_tokens,
                prefill_tokens=prefill_tokens,
                ttft_seconds=ttft_seconds,
                decode_seconds=decode_seconds,
                fetch_seconds=fetch_seconds,
                evict_seconds=evict_seconds,
                wall_seconds=wall_seconds,
                cache_hit_tier=cache_hit_tier,
                kv_bytes=actual_kv_bytes,
                session_id=session_id,
            )

    def flush_writebacks(self) -> None:
        """Wait for all in-flight async write-back uploads to finish."""
        with self._lock:
            pending = [entry[1] for entry in self._writeback_futures.values()]
        for fut in pending:
            fut.result()

    def reset(self) -> None:
        """Clear all resident/offloaded sessions, cancel prefetches, and reset counters."""
        # Wait for in-flight write-backs outside the lock so background uploads don't deadlock on self._lock
        with self._lock:
            pending_wbs = [entry[1] for entry in self._writeback_futures.values()]
            self._writeback_futures.clear()
        for fut in pending_wbs:
            try:
                fut.result()
            except Exception:
                pass
        with self._lock:
            for sid in list(self._prefetch_futures.keys()):
                self._cancel_prefetch(sid)
            if self.policy == "local_disk_offload":
                for meta in self._offloaded.values():
                    if meta.tier == "disk":
                        Path(meta.location).unlink(missing_ok=True)
            elif self.policy in ("remote_lease_borrow", "remote_lease_prefetch", "remote_lease_async_wb") and self.lease_client is not None:
                for meta in self._offloaded.values():
                    if meta.tier == "remote":
                        try:
                            self.lease_client.delete("kv_block", meta.location)
                        except Exception:
                            pass
            self._resident.clear()
            self._offloaded.clear()
            self._revisions.clear()
            self._current_committed_bytes = 0
            self._peak_committed_bytes = 0
            self._eviction_count = 0
            self._refusal_count = 0
            self._ram_hits = 0
            self._disk_hits = 0
            self._remote_hits = 0
            self._prefetch_hits = 0
            self._prefetch_requests = 0
            self._writeback_submitted = 0
            self._writeback_waits = 0
            self._total_wire_bytes_put = 0
            self._recomputes = 0

    def close(self) -> None:
        """Shut down background executors and remove temporary offload directory if owned."""
        self.reset()
        if self._prefetch_executor is not None:
            self._prefetch_executor.shutdown(wait=True, cancel_futures=True)
            self._prefetch_executor = None
        if self._writeback_executor is not None:
            self._writeback_executor.shutdown(wait=True, cancel_futures=False)
            self._writeback_executor = None
        if self._owns_disk_dir and self.disk_offload_dir is not None and self.disk_offload_dir.exists():
            shutil.rmtree(self.disk_offload_dir, ignore_errors=True)
