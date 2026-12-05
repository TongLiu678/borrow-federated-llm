"""Sharded Qwen2 stage execution with Sub-RAM Seam A cold-layer streaming & async prefetch.

Loads ONLY the weights required for layers `[start_layer, end_layer)` (plus
`embed_tokens` if `is_first`, and `norm` + `lm_head` respecting `tie_word_embeddings`
if `is_last`) directly via `safetensors.safe_open`, never instantiating the full model.

When `max_resident_layers < (end_layer - start_layer)`, cold decoder layers are packed
through `borrow_fed.tensor_wire.pack_tensors` and stored in Seam A (`weight_shard`
objects keyed by `layer-{idx}`). During forward execution, an LRU keeps at most
`max_resident_layers` materialized `Qwen2DecoderLayer` modules resident in RAM and
optionally overlaps layer `L+1` Seam A fetch + unpack on a background thread with
layer `L` compute.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)
try:
    from transformers.models.qwen3.modeling_qwen3 import (
        Qwen3DecoderLayer,
        Qwen3RMSNorm,
        Qwen3RotaryEmbedding,
    )
except ImportError:
    Qwen3DecoderLayer = None  # type: ignore[assignment]
    Qwen3RMSNorm = None  # type: ignore[assignment]
    Qwen3RotaryEmbedding = None  # type: ignore[assignment]

from ..inventory import detect_torch_backend, resolve_hf_model_path
from ..leased_store import DirectLeasedTensorClient, LeasedTensorStore
from ..tensor_wire import pack_tensors, unpack_tensors


DEFAULT_QWEN_MODEL_PATH = resolve_hf_model_path(
    "Qwen/Qwen2.5-0.5B-Instruct",
    "models--Qwen--Qwen2.5-0.5B-Instruct",
)

_STR_TO_DTYPE = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if str(device).lower() == "auto":
        return torch.device(detect_torch_backend())
    return torch.device(device)


def resolve_dtype(dtype: torch.dtype | str | None, config: Any) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key not in _STR_TO_DTYPE:
            raise ValueError(f"Unsupported dtype: {dtype!r}")
        return _STR_TO_DTYPE[key]

    cfg_dt = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if isinstance(cfg_dt, torch.dtype):
        return cfg_dt
    if isinstance(cfg_dt, str) and cfg_dt.lower() in _STR_TO_DTYPE:
        return _STR_TO_DTYPE[cfg_dt.lower()]
    return torch.float32


class _SafetensorWeightReader:
    """Lazy, shard-aware reader over single or multi-shard safetensors checkpoints."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._weight_map: dict[str, Path] = {}

        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            doc = json.loads(index_path.read_text(encoding="utf-8"))
            for key, rel_file in doc.get("weight_map", {}).items():
                self._weight_map[key] = self.model_dir / rel_file
        else:
            single = self.model_dir / "model.safetensors"
            shard_files = [single] if single.is_file() else sorted(self.model_dir.glob("*.safetensors"))
            if not shard_files:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
            for sf in shard_files:
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        self._weight_map[key] = sf

    def has_key(self, key: str) -> bool:
        return key in self._weight_map

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return sorted(k for k in self._weight_map.keys() if k.startswith(prefix))

    def load_tensor(self, key: str, *, dtype: torch.dtype, device: torch.device | str = "cpu") -> torch.Tensor:
        shard_path = self._weight_map.get(key)
        if shard_path is None:
            raise KeyError(f"Tensor {key!r} not found in safetensors index under {self.model_dir}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
        return tensor.to(device=device, dtype=dtype).detach().contiguous()

    def load_prefix(
        self,
        prefix: str,
        *,
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        keys = self.keys_with_prefix(prefix)
        if not keys:
            raise KeyError(f"No tensors with prefix {prefix!r} under {self.model_dir}")

        by_shard: dict[Path, list[str]] = {}
        for k in keys:
            by_shard.setdefault(self._weight_map[k], []).append(k)

        out: dict[str, torch.Tensor] = {}
        plen = len(prefix)
        for shard_path, shard_keys in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for k in shard_keys:
                    out[k[plen:]] = f.get_tensor(k).to(device=device, dtype=dtype).detach().contiguous()
        return out


def _state_dict_nbytes(state_dict: dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in state_dict.values())


class ShardedQwenStage:
    """One pipeline stage of Qwen2 executing layers `[start_layer, end_layer)`.

    Supports both full-resident execution and Sub-RAM cold-layer streaming through Seam A
    with optional background thread prefetching overlapping layer `L` compute with
    layer `L+1` fetch and unpack.
    """

    def __init__(
        self,
        model_path: str | Path,
        start_layer: int,
        end_layer: int,
        is_first: bool,
        is_last: bool,
        device: str | torch.device = "auto",
        dtype: torch.dtype | str | None = None,
        max_resident_layers: int | None = None,
        lease_client: Any | None = None,
        enable_prefetch: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.full_config = AutoConfig.from_pretrained(str(self.model_path), local_files_only=True)
        model_type = str(getattr(self.full_config, "model_type", "qwen2")).lower()
        if model_type == "qwen3":
            if Qwen3DecoderLayer is None:
                raise RuntimeError("Installed transformers version does not provide Qwen3DecoderLayer")
            self._decoder_layer_cls = Qwen3DecoderLayer
            self._rms_norm_cls = Qwen3RMSNorm
            self._rotary_emb_cls = Qwen3RotaryEmbedding
        else:
            self._decoder_layer_cls = Qwen2DecoderLayer
            self._rms_norm_cls = Qwen2RMSNorm
            self._rotary_emb_cls = Qwen2RotaryEmbedding
        total_layers = int(self.full_config.num_hidden_layers)

        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer)
        if not (0 <= self.start_layer < self.end_layer <= total_layers):
            raise ValueError(
                f"Invalid layer range [{self.start_layer}, {self.end_layer}) for total_layers={total_layers}"
            )

        self.num_layers = self.end_layer - self.start_layer
        self.is_first = bool(is_first)
        self.is_last = bool(is_last)
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.full_config)

        # Build a stage-scoped config so DynamicCache and mask helpers only track this stage's layers
        self.stage_config = copy.deepcopy(self.full_config)
        self.stage_config._attn_implementation = "sdpa"
        self.stage_config.num_hidden_layers = self.num_layers
        if getattr(self.full_config, "layer_types", None):
            self.stage_config.layer_types = list(
                self.full_config.layer_types[self.start_layer : self.end_layer]
            )
        else:
            self.stage_config.layer_types = ["full_attention"] * self.num_layers
        self._has_sliding_layers = any(t == "sliding_attention" for t in self.stage_config.layer_types)

        if max_resident_layers is not None:
            if int(max_resident_layers) <= 0:
                raise ValueError("max_resident_layers must be positive when specified")
            self.max_resident_layers = min(int(max_resident_layers), self.num_layers)
        else:
            self.max_resident_layers = self.num_layers

        self.streaming_enabled = self.max_resident_layers < self.num_layers
        self.enable_prefetch = bool(enable_prefetch) and self.streaming_enabled
        self.lease_client = lease_client
        self._owned_tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._owned_store: LeasedTensorStore | None = None

        self._exec_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._sessions: dict[str, DynamicCache] = {}

        # Resident LRU of materialized Qwen2DecoderLayer modules keyed by global layer idx
        self._resident_layers: OrderedDict[int, Qwen2DecoderLayer] = OrderedDict()
        self._layer_bytes: dict[int, int] = {}
        self._resident_layer_bytes: int = 0
        self._peak_resident_layer_bytes: int = 0
        self._peak_resident_layers: int = 0
        self._non_layer_bytes: int = 0
        self._total_stage_layer_bytes: int = 0

        # Streaming / prefetch accounting
        self._layer_fetches: int = 0
        self._prefetch_hits: int = 0
        self._prefetch_submitted: int = 0
        self._evictions: int = 0
        self._io_wait_seconds: float = 0.0
        self._compute_seconds: float = 0.0
        self._forward_calls: int = 0

        self._prefetch_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"qwen-stage-{self.start_layer}-{self.end_layer}-prefetch",
            )
            if self.enable_prefetch
            else None
        )
        self._in_flight_prefetches: dict[int, Future[Qwen2DecoderLayer]] = {}

        # Load stage weights directly via safetensors without instantiating the full model
        reader = _SafetensorWeightReader(self.model_path)
        self.rotary_emb = self._rotary_emb_cls(config=self.stage_config, device=self.device)
        self.embed_tokens: nn.Embedding | None = None
        self.norm: nn.Module | None = None
        self.lm_head: nn.Linear | None = None

        with torch.no_grad():
            self._load_boundary_modules(reader)
            self._load_or_offload_layers(reader)

    def _load_boundary_modules(self, reader: _SafetensorWeightReader) -> None:
        if self.is_first:
            w = reader.load_tensor("model.embed_tokens.weight", dtype=self.dtype, device=self.device)
            emb = nn.Embedding(
                self.full_config.vocab_size,
                self.full_config.hidden_size,
                padding_idx=self.full_config.pad_token_id,
                device="meta",
            )
            emb.load_state_dict({"weight": w}, strict=True, assign=True)
            emb.requires_grad_(False).eval()
            self.embed_tokens = emb
            self._non_layer_bytes += w.numel() * w.element_size()

        if self.is_last:
            norm_w = reader.load_tensor("model.norm.weight", dtype=self.dtype, device=self.device)
            norm = self._rms_norm_cls(self.full_config.hidden_size, eps=self.full_config.rms_norm_eps)
            norm.load_state_dict({"weight": norm_w}, strict=True, assign=True)
            norm.requires_grad_(False).eval()
            self.norm = norm
            self._non_layer_bytes += norm_w.numel() * norm_w.element_size()

            with torch.device("meta"):
                lm_head = nn.Linear(self.full_config.hidden_size, self.full_config.vocab_size, bias=False)

            tie_emb = bool(getattr(self.full_config, "tie_word_embeddings", False))
            has_explicit_lm_head = reader.has_key("lm_head.weight")
            if self.is_first and tie_emb and not has_explicit_lm_head and self.embed_tokens is not None:
                # Share embedding weights directly (zero duplicate RAM)
                lm_head.load_state_dict({"weight": self.embed_tokens.weight}, strict=True, assign=True)
            elif has_explicit_lm_head:
                lm_w = reader.load_tensor("lm_head.weight", dtype=self.dtype, device=self.device)
                lm_head.load_state_dict({"weight": lm_w}, strict=True, assign=True)
                self._non_layer_bytes += lm_w.numel() * lm_w.element_size()
            else:
                # Tied embeddings on a non-first last stage: read embed_tokens.weight directly
                lm_w = reader.load_tensor("model.embed_tokens.weight", dtype=self.dtype, device=self.device)
                lm_head.load_state_dict({"weight": lm_w}, strict=True, assign=True)
                self._non_layer_bytes += lm_w.numel() * lm_w.element_size()

            lm_head.requires_grad_(False).eval()
            self.lm_head = lm_head

    def _materialize_layer(self, global_idx: int, state_dict: dict[str, torch.Tensor]) -> nn.Module:
        local_idx = global_idx - self.start_layer
        with torch.device("meta"):
            layer = self._decoder_layer_cls(self.stage_config, layer_idx=local_idx)
        # Ensure tensors live on target device and dtype without grad tracking
        prepared = {
            k: v.to(device=self.device, dtype=self.dtype, non_blocking=False).detach()
            for k, v in state_dict.items()
        }
        layer.load_state_dict(prepared, strict=True, assign=True)
        layer.requires_grad_(False).eval()
        return layer

    def _ensure_lease_client(self, estimated_total_bytes: int) -> Any:
        if self.lease_client is None:
            self._owned_tempdir = tempfile.TemporaryDirectory(prefix="borrow-fed-exp2-store-")
            store_budget = max(512 * 1024**2, int(estimated_total_bytes * 2))
            self._owned_store = LeasedTensorStore(
                Path(self._owned_tempdir.name),
                ram_budget_bytes=store_budget,
                disk_budget_bytes=store_budget * 2,
                min_host_free_disk_bytes=64 * 1024**2,
            )
            self.lease_client = DirectLeasedTensorClient(self._owned_store)

        if getattr(self.lease_client, "lease_id", None) is None:
            quota = max(256 * 1024**2, int(estimated_total_bytes * 2))
            self.lease_client.open_lease(
                owner=f"sharded-qwen-{self.start_layer}-{self.end_layer}",
                max_bytes=quota,
                ttl_seconds=3600.0,
            )
        return self.lease_client

    def _load_or_offload_layers(self, reader: _SafetensorWeightReader) -> None:
        if not self.streaming_enabled:
            for global_idx in range(self.start_layer, self.end_layer):
                sd = reader.load_prefix(
                    f"model.layers.{global_idx}.",
                    dtype=self.dtype,
                    device=self.device,
                )
                nbytes = _state_dict_nbytes(sd)
                self._layer_bytes[global_idx] = nbytes
                self._total_stage_layer_bytes += nbytes
                layer = self._materialize_layer(global_idx, sd)
                self._insert_resident(global_idx, layer, protect_idx=global_idx)
            return

        # Streaming mode: pack all stage layers into Seam A (`weight_shard`, `layer-{idx}`)
        # while keeping at most `max_resident_layers` materialized in RAM at any instant.
        client: Any | None = None
        for offset, global_idx in enumerate(range(self.start_layer, self.end_layer)):
            sd_cpu = reader.load_prefix(
                f"model.layers.{global_idx}.",
                dtype=self.dtype,
                device="cpu",
            )
            nbytes = _state_dict_nbytes(sd_cpu)
            self._layer_bytes[global_idx] = nbytes
            self._total_stage_layer_bytes += nbytes

            if client is None:
                client = self._ensure_lease_client(nbytes * self.num_layers)

            payload = pack_tensors(sd_cpu, metadata={"layer_idx": global_idx})
            client.put("weight_shard", f"layer-{global_idx}", payload)

            if offset < self.max_resident_layers:
                layer = self._materialize_layer(global_idx, sd_cpu)
                self._insert_resident(global_idx, layer, protect_idx=global_idx)
            # Release CPU staging tensors immediately before reading next layer
            del sd_cpu, payload

    def _evict_one_lru(self, *, protect_idx: int | None = None) -> bool:
        for candidate_idx in list(self._resident_layers.keys()):
            if protect_idx is not None and candidate_idx == protect_idx:
                continue
            self._resident_layers.pop(candidate_idx)
            self._resident_layer_bytes -= self._layer_bytes.get(candidate_idx, 0)
            self._evictions += 1
            return True
        return False

    def _insert_resident(
        self,
        global_idx: int,
        layer: Qwen2DecoderLayer,
        *,
        protect_idx: int | None = None,
    ) -> None:
        if global_idx in self._resident_layers:
            self._resident_layers.move_to_end(global_idx)
            return
        while len(self._resident_layers) >= self.max_resident_layers:
            if not self._evict_one_lru(protect_idx=protect_idx):
                break
        self._resident_layers[global_idx] = layer
        self._resident_layer_bytes += self._layer_bytes.get(global_idx, 0)
        if len(self._resident_layers) > self._peak_resident_layers:
            self._peak_resident_layers = len(self._resident_layers)
        if self._resident_layer_bytes > self._peak_resident_layer_bytes:
            self._peak_resident_layer_bytes = self._resident_layer_bytes

    def _fetch_and_materialize_layer(self, global_idx: int) -> Qwen2DecoderLayer:
        assert self.lease_client is not None
        payload, _meta = self.lease_client.get("weight_shard", f"layer-{global_idx}")
        sd, _wire_meta = unpack_tensors(payload, device=self.device)
        with self._metrics_lock:
            self._layer_fetches += 1
        return self._materialize_layer(global_idx, sd)

    def _acquire_layer(self, global_idx: int) -> Qwen2DecoderLayer:
        if global_idx in self._resident_layers:
            self._resident_layers.move_to_end(global_idx)
            return self._resident_layers[global_idx]

        fut = self._in_flight_prefetches.pop(global_idx, None)
        if fut is not None:
            t0 = time.perf_counter()
            layer = fut.result()
            self._io_wait_seconds += time.perf_counter() - t0
            self._prefetch_hits += 1
            self._insert_resident(global_idx, layer, protect_idx=global_idx)
            return layer

        t0 = time.perf_counter()
        layer = self._fetch_and_materialize_layer(global_idx)
        self._io_wait_seconds += time.perf_counter() - t0
        self._insert_resident(global_idx, layer, protect_idx=global_idx)
        return layer

    def _maybe_schedule_prefetch(self, current_idx: int) -> None:
        if not (self.streaming_enabled and self.enable_prefetch and self._prefetch_executor is not None):
            return
        next_idx = current_idx + 1
        if next_idx >= self.end_layer:
            return
        if next_idx in self._resident_layers or next_idx in self._in_flight_prefetches:
            return
        # When capacity >= 2, proactively evict the LRU layer (never `current_idx`)
        # before starting prefetch so resident + in-flight stays <= max_resident_layers.
        if self.max_resident_layers >= 2 and len(self._resident_layers) >= self.max_resident_layers:
            self._evict_one_lru(protect_idx=current_idx)
        self._in_flight_prefetches[next_idx] = self._prefetch_executor.submit(
            self._fetch_and_materialize_layer, next_idx
        )
        self._prefetch_submitted += 1

    def _get_or_create_session_cache(self, session_id: str) -> DynamicCache:
        cache = self._sessions.get(session_id)
        if cache is None:
            cache = DynamicCache(config=self.stage_config)
            self._sessions[session_id] = cache
        return cache

    def forward_stage(
        self,
        session_id: str,
        *,
        input_ids: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        past_len: int = 0,
        last_token_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run forward pass through layers `[start_layer, end_layer)` for `session_id`.

        Returns `(hidden_states_out, logits_or_None)` where `logits_or_None` is a tensor
        when `is_last=True` and `None` otherwise.
        """
        with self._exec_lock, torch.no_grad():
            if self.is_first:
                if input_ids is not None:
                    if self.embed_tokens is None:
                        raise RuntimeError("First stage missing embed_tokens")
                    ids = input_ids.to(device=self.device, dtype=torch.long)
                    if ids.ndim == 1:
                        ids = ids.unsqueeze(0)
                    hidden = self.embed_tokens(ids)
                elif hidden_states is not None:
                    hidden = hidden_states.to(device=self.device, dtype=self.dtype)
                else:
                    raise ValueError("First stage requires input_ids or hidden_states")
            else:
                if hidden_states is None:
                    raise ValueError("Non-first stage requires hidden_states")
                hidden = hidden_states.to(device=self.device, dtype=self.dtype)

            cache = self._get_or_create_session_cache(session_id)
            cache_seen = cache.get_seq_length()
            effective_past = int(past_len) if int(past_len) > 0 else cache_seen
            if cache_seen != effective_past:
                raise ValueError(
                    f"Session {session_id!r} KV cache length ({cache_seen}) does not match past_len ({past_len})"
                )

            seq_len = hidden.shape[1]
            position_ids = (
                torch.arange(seq_len, device=self.device, dtype=torch.long) + effective_past
            ).unsqueeze(0)

            mask_kwargs = {
                "config": self.stage_config,
                "inputs_embeds": hidden,
                "attention_mask": None,
                "past_key_values": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping: dict[str, Any] = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if self._has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

            position_embeddings = self.rotary_emb(hidden, position_ids)

            for global_idx in range(self.start_layer, self.end_layer):
                local_idx = global_idx - self.start_layer
                layer = self._acquire_layer(global_idx)
                self._maybe_schedule_prefetch(global_idx)

                layer_type = self.stage_config.layer_types[local_idx]
                t_c0 = time.perf_counter()
                hidden = layer(
                    hidden,
                    attention_mask=causal_mask_mapping[layer_type],
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
                self._compute_seconds += time.perf_counter() - t_c0

            logits: torch.Tensor | None = None
            if self.is_last:
                assert self.norm is not None and self.lm_head is not None
                t_c0 = time.perf_counter()
                hidden = self.norm(hidden)
                if last_token_only and hidden.shape[1] > 1:
                    logits = self.lm_head(hidden[:, -1:, :])
                else:
                    logits = self.lm_head(hidden)
                self._compute_seconds += time.perf_counter() - t_c0

            self._forward_calls += 1
            return hidden, logits

    def release_session(self, session_id: str) -> None:
        with self._exec_lock:
            self._sessions.pop(session_id, None)

    def stats(self) -> dict[str, Any]:
        with self._metrics_lock:
            layer_fetches = self._layer_fetches
        return {
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "num_layers": self.num_layers,
            "is_first": self.is_first,
            "is_last": self.is_last,
            "device": str(self.device),
            "dtype": str(self.dtype),
            "streaming_enabled": self.streaming_enabled,
            "enable_prefetch": self.enable_prefetch,
            "max_resident_layers": self.max_resident_layers,
            "resident_layers": len(self._resident_layers),
            "peak_resident_layers": self._peak_resident_layers,
            "resident_layer_bytes": self._resident_layer_bytes,
            "peak_resident_layer_bytes": self._peak_resident_layer_bytes,
            "total_stage_layer_bytes": self._total_stage_layer_bytes,
            "non_layer_bytes": self._non_layer_bytes,
            "layer_fetches": layer_fetches,
            "prefetch_hits": self._prefetch_hits,
            "prefetch_submitted": self._prefetch_submitted,
            "evictions": self._evictions,
            "io_wait_seconds": self._io_wait_seconds,
            "compute_seconds": self._compute_seconds,
            "forward_calls": self._forward_calls,
            "active_sessions": len(self._sessions),
        }

    def close(self) -> None:
        with self._exec_lock:
            for fut in list(self._in_flight_prefetches.values()):
                try:
                    fut.result(timeout=10.0)
                except Exception:
                    pass
            self._in_flight_prefetches.clear()
            if self._prefetch_executor is not None:
                self._prefetch_executor.shutdown(wait=True)
                self._prefetch_executor = None
            self._sessions.clear()
            if self._owned_tempdir is not None:
                self._owned_tempdir.cleanup()
                self._owned_tempdir = None
                self._owned_store = None
