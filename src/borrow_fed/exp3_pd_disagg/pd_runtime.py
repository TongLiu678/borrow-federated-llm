"""Experiment 3 Runtime: Disaggregated Prefill-Decode over Seam A Leased KV Handoff.

Separates compute-bound Prefill from memory-bandwidth-bound Decode across two workers
(same host or two physical nodes such as MOSS-2.local PyTorch MPS -> USB-C ->
MacBook-Air.local Apple MLX Metal):
  1. `PrefillWorker` executes prompt prefill, packs KV layers via `pack_kv_layers`,
     uploads them to Seam A (`kv_block`), and emits a compact `PdHandoffTicket`.
  2. `DecodeWorker` (local/PyTorch) or `HttpDecodeClient` (remote Air MLX Decode Worker)
     fetches the leased KV cache from Seam A and completes autoregressive decoding
     while `PrefillWorker` overlaps Prefill for the next request.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import secrets
import time
from typing import Any
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from borrow_fed.exp1_kv_borrow.kv_runtime import (
    DEFAULT_MODEL_PATH,
    build_dynamic_cache,
    extract_kv_layers,
    resolve_device_and_dtype,
)
from borrow_fed.leased_store import DirectLeasedTensorClient, LeasedTensorClient
from borrow_fed.tensor_wire import (
    pack_kv_layers,
    pack_single_kv_layer,
    unpack_kv_layers,
    unpack_single_kv_layer,
)


@dataclass(frozen=True)
class PdHandoffTicket:
    req_id: str
    kv_key: str
    kv_wire_bytes: int
    prompt_tokens: int
    first_token_id: int
    max_new_tokens: int
    prefill_seconds: float
    kv_put_seconds: float
    lease_id: str | None = None
    lease_token: str | None = None
    store_url: str | None = None
    streaming_layers: bool = False
    num_layers: int = 0
    quantized_int8: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PdDecodeResult:
    req_id: str
    output_tokens: list[int]
    kv_get_seconds: float
    decode_seconds: float
    decode_tokens_per_sec: float
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


class PrefillWorker:
    """Compute-focused Prefill node that hands off KV caches via Seam A."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        *,
        lease_client: DirectLeasedTensorClient | LeasedTensorClient,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
        wire_dtype: torch.dtype | None = None,
        compress_wire: bool = False,
        quantize_kv_int8: bool = False,
        streaming_layers: bool = False,
        stream_upload_workers: int = 2,
        model: AutoModelForCausalLM | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.lease_client = lease_client
        self.device, self.dtype = resolve_device_and_dtype(device=device, dtype=dtype)
        self.wire_dtype = wire_dtype
        self.compress_wire = bool(compress_wire)
        self.quantize_kv_int8 = bool(quantize_kv_int8)
        self.streaming_layers = bool(streaming_layers)
        self.stream_upload_workers = max(1, int(stream_upload_workers))

        if not getattr(self.lease_client, "lease_id", None):
            self.lease_client.open_lease(owner="exp3-pd-prefill", max_bytes=1024 * 1024**2, ttl_seconds=3600.0)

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
            ).to(self.device).eval()

    @staticmethod
    def _get_layer_kv(cache: Any, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(cache, "layers"):
            layer_cache = cache.layers[idx]
            return layer_cache.keys, layer_cache.values
        return cache.key_cache[idx], cache.value_cache[idx]

    def _upload_single_layer(self, req_id: str, kv_key: str, idx: int, k_cpu: torch.Tensor, v_cpu: torch.Tensor) -> int:
        payload = pack_single_kv_layer(
            idx,
            k_cpu,
            v_cpu,
            metadata={"req_id": req_id},
            wire_dtype=self.wire_dtype,
            compress=self.compress_wire,
            quantize_int8=self.quantize_kv_int8,
        )
        self.lease_client.put("kv_block", f"{kv_key}-L{idx}", payload)
        return len(payload)

    def _run_prefill_streaming(self, inp: torch.Tensor, rid: str, kv_key: str) -> tuple[int, int, int, float, float]:
        backbone = self.model.model
        layers = backbone.layers
        num_layers = len(layers)
        seq_len = inp.shape[1]
        layer_types = list(getattr(self.model.config, "layer_types", None) or ["full_attention"] * num_layers)
        has_sliding = "sliding_attention" in layer_types

        t0 = time.perf_counter()
        upload_futs = []
        with ThreadPoolExecutor(max_workers=self.stream_upload_workers, thread_name_prefix="pd-kv-put") as pool:
            with torch.no_grad():
                hidden = backbone.embed_tokens(inp)
                position_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
                cache = DynamicCache(config=self.model.config)
                mask_kwargs = {
                    "config": self.model.config,
                    "inputs_embeds": hidden,
                    "attention_mask": None,
                    "past_key_values": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping: dict[str, Any] = {
                    "full_attention": create_causal_mask(**mask_kwargs),
                }
                if has_sliding:
                    causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
                position_embeddings = backbone.rotary_emb(hidden, position_ids)

                for idx, layer in enumerate(layers):
                    ltype = layer_types[idx] if idx < len(layer_types) else "full_attention"
                    attn_mask = causal_mask_mapping.get(ltype, causal_mask_mapping["full_attention"])
                    hidden = layer(
                        hidden,
                        attention_mask=attn_mask,
                        position_embeddings=position_embeddings,
                        position_ids=position_ids,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    k_layer, v_layer = self._get_layer_kv(cache, idx)
                    k_cpu = k_layer.detach().cpu()
                    v_cpu = v_layer.detach().cpu()
                    upload_futs.append(pool.submit(self._upload_single_layer, rid, kv_key, idx, k_cpu, v_cpu))

                hidden = backbone.norm(hidden)
                logits = self.model.lm_head(hidden[:, -1:, :])
                first_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                _sync_device(self.device)
            prefill_s = time.perf_counter() - t0

            t_tail = time.perf_counter()
            total_wire_bytes = sum(f.result() for f in upload_futs)
            put_tail_s = time.perf_counter() - t_tail
        return first_tok, num_layers, total_wire_bytes, prefill_s, put_tail_s

    def run_prefill(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        req_id: str | None = None,
    ) -> PdHandoffTicket:
        rid = req_id or ("pd-" + secrets.token_hex(6))
        kv_key = f"pd-kv-{rid}"
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        if self.streaming_layers:
            first_tok, num_layers, wire_bytes, prefill_s, put_s = self._run_prefill_streaming(inp, rid, kv_key)
        else:
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self.model(input_ids=inp, use_cache=True)
                first_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                kv_layers = extract_kv_layers(out.past_key_values)
                _sync_device(self.device)
            prefill_s = time.perf_counter() - t0
            num_layers = len(kv_layers)

            t_put = time.perf_counter()
            payload = pack_kv_layers(
                kv_layers,
                metadata={"req_id": rid, "prompt_tokens": len(prompt_ids)},
                wire_dtype=self.wire_dtype,
                compress=self.compress_wire,
                quantize_int8=self.quantize_kv_int8,
            )
            self.lease_client.put("kv_block", kv_key, payload)
            put_s = time.perf_counter() - t_put
            wire_bytes = len(payload)

        return PdHandoffTicket(
            req_id=rid,
            kv_key=kv_key,
            kv_wire_bytes=wire_bytes,
            prompt_tokens=len(prompt_ids),
            first_token_id=first_tok,
            max_new_tokens=int(max_new_tokens),
            prefill_seconds=prefill_s,
            kv_put_seconds=put_s,
            lease_id=self.lease_client.lease_id,
            lease_token=self.lease_client.token,
            store_url=getattr(self.lease_client, "base_url", None),
            streaming_layers=self.streaming_layers,
            num_layers=num_layers,
            quantized_int8=self.quantize_kv_int8,
        )


class DecodeWorker:
    """Memory-bandwidth-focused PyTorch Decode node consuming Seam A KV leases."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        *,
        lease_client: DirectLeasedTensorClient | LeasedTensorClient,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
        model: AutoModelForCausalLM | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.lease_client = lease_client
        self.device, self.dtype = resolve_device_and_dtype(device=device, dtype=dtype)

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
            ).to(self.device).eval()

    def run_decode(self, ticket: PdHandoffTicket, *, cleanup_kv: bool = True) -> PdDecodeResult:
        t_get = time.perf_counter()
        if ticket.streaming_layers:
            kv_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx in range(int(ticket.num_layers)):
                payload, _ = self.lease_client.get("kv_block", f"{ticket.kv_key}-L{idx}")
                _layer_idx, kv_pair, _meta = unpack_single_kv_layer(
                    payload, device=self.device, target_dtype=self.dtype
                )
                kv_layers.append(kv_pair)
        else:
            payload, _ = self.lease_client.get("kv_block", ticket.kv_key)
            kv_layers, _ = unpack_kv_layers(payload, device=self.device, target_dtype=self.dtype)
        cache = build_dynamic_cache(kv_layers)
        _sync_device(self.device)
        get_s = time.perf_counter() - t_get

        outputs = [int(ticket.first_token_id)]
        next_tok = int(ticket.first_token_id)
        t_dec = time.perf_counter()
        with torch.no_grad():
            for _ in range(max(0, ticket.max_new_tokens - 1)):
                step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
                out = self.model(input_ids=step_inp, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                outputs.append(next_tok)
            _sync_device(self.device)
        dec_s = time.perf_counter() - t_dec

        if cleanup_kv:
            keys = (
                [f"{ticket.kv_key}-L{idx}" for idx in range(int(ticket.num_layers))]
                if ticket.streaming_layers
                else [ticket.kv_key]
            )
            for k_name in keys:
                try:
                    self.lease_client.delete("kv_block", k_name)
                except Exception:
                    pass

        dec_tokens = max(0, len(outputs) - 1)
        tps = (dec_tokens / dec_s) if dec_s > 0 and dec_tokens > 0 else 0.0
        return PdDecodeResult(
            req_id=ticket.req_id,
            output_tokens=outputs,
            kv_get_seconds=get_s,
            decode_seconds=dec_s,
            decode_tokens_per_sec=tps,
            backend=f"pytorch_{self.device.type}",
        )


class HttpDecodeClient:
    """Remote HTTP client for a disaggregated Decode worker (e.g. Air MLX Decode Worker)."""

    def __init__(self, base_url: str, *, store_url_override: str | None = None, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.store_url_override = store_url_override
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def health(self) -> dict[str, Any]:
        with self._opener.open(f"{self.base_url}/v1/health", timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def run_decode(self, ticket: PdHandoffTicket, *, cleanup_kv: bool = True) -> PdDecodeResult:
        body = ticket.to_dict()
        if self.store_url_override:
            body["store_url"] = self.store_url_override
        body["cleanup_kv"] = bool(cleanup_kv)
        req = urllib.request.Request(
            f"{self.base_url}/v1/decode_handoff",
            data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        return PdDecodeResult(
            req_id=str(doc["req_id"]),
            output_tokens=[int(x) for x in doc["output_tokens"]],
            kv_get_seconds=float(doc["kv_get_seconds"]),
            decode_seconds=float(doc["decode_seconds"]),
            decode_tokens_per_sec=float(doc["decode_tokens_per_sec"]),
            backend=str(doc.get("backend", "remote_http")),
        )


class DisaggregatedPdCluster:
    """Coordinates overlapped Prefill -> Seam A KV Lease -> Decode across a request stream."""

    def __init__(self, prefill_worker: PrefillWorker, decode_worker: Any) -> None:
        self.prefill_worker = prefill_worker
        self.decode_worker = decode_worker

    def run_pipelined_requests(
        self,
        prompts_ids: list[list[int]],
        *,
        max_new_tokens: int,
    ) -> dict[str, Any]:
        """Overlap Prefill(req i+1) with Decode(req i) via a 2-stage pipeline."""
        tickets: list[PdHandoffTicket] = []
        results: list[PdDecodeResult] = []
        decode_futures = []

        t_wall0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pd-decode") as dec_pool:
            for idx, pids in enumerate(prompts_ids):
                ticket = self.prefill_worker.run_prefill(
                    pids,
                    max_new_tokens=max_new_tokens,
                    req_id=f"req-{idx}",
                )
                tickets.append(ticket)
                decode_futures.append(dec_pool.submit(self.decode_worker.run_decode, ticket))

            for fut in decode_futures:
                results.append(fut.result())

        total_wall_s = time.perf_counter() - t_wall0
        total_out_tokens = sum(len(r.output_tokens) for r in results)
        return {
            "num_requests": len(prompts_ids),
            "total_wall_seconds": total_wall_s,
            "requests_per_sec": len(prompts_ids) / max(total_wall_s, 1e-9),
            "output_tokens_per_sec": total_out_tokens / max(total_wall_s, 1e-9),
            "mean_prefill_ms": 1000.0 * sum(t.prefill_seconds for t in tickets) / max(1, len(tickets)),
            "mean_kv_put_ms": 1000.0 * sum(t.kv_put_seconds for t in tickets) / max(1, len(tickets)),
            "mean_kv_get_ms": 1000.0 * sum(r.kv_get_seconds for r in results) / max(1, len(results)),
            "mean_decode_ms": 1000.0 * sum(r.decode_seconds for r in results) / max(1, len(results)),
            "mean_kv_wire_mb": (sum(t.kv_wire_bytes for t in tickets) / max(1, len(tickets))) / (1024**2),
            "decode_backend": results[0].backend if results else "unknown",
            "outputs": [r.output_tokens for r in results],
            "tickets": [t.to_dict() for t in tickets],
            "results": [r.to_dict() for r in results],
        }
