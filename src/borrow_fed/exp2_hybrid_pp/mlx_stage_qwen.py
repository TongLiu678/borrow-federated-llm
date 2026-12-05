"""Lightweight Pure-MLX Seam B Stage Worker for Qwen2 / Qwen2.5 (Zero PyTorch Dependency).

Designed for constrained Apple Silicon edge nodes (e.g., MacBook Air with tight SSD space)
to participate in cross-framework heterogeneous Pipeline Parallelism:
  - Stage 0 on MOSS-2.local (PyTorch MPS) -> USB-C / LAN -> Stage 1 on MacBook-Air.local (Apple MLX Metal)

Speaks the exact Seam B HTTP/1.1 wire protocol (`BFTW01` binary framing, `/v1/forward`,
`/v1/release`, `/v1/health`) so `HttpStageClient` connects seamlessly with zero protocol changes.
Only requires `mlx` + `numpy` (reads `.safetensors` slices directly via stdlib `mmap` + `json`).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mmap
from pathlib import Path
import re
import secrets
import signal
import struct
import sys
import threading
import time
from typing import Any, Iterator
import urllib.parse
import zlib

import mlx.core as mx
import numpy as np


_WIRE_MAGIC = b"BFTW01\x00\x00"
_FORWARD_ROUTE = re.compile(r"^/v1/forward$")
_RELEASE_ROUTE = re.compile(r"^/v1/release$")
_FORK_ROUTE = re.compile(r"^/v1/session/fork/?$")
_HEALTH_ROUTE = re.compile(r"^/v1/health$")
_INIT_STAGE_ROUTE = re.compile(r"^/v1/init_stage$")
_LOAD_LAYER_ROUTE = re.compile(r"^/v1/load_layer$")
_FINALIZE_STAGE_ROUTE = re.compile(r"^/v1/finalize_stage$")


# ---------------------------------------------------------------------------
# Pure-NumPy BFTW01 Tensor Wire (100% byte-compatible with borrow_fed.tensor_wire)
# ---------------------------------------------------------------------------

def _mx_to_wire_entry(arr: mx.array) -> tuple[str, list[int], bytes]:
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        raw = np.asarray(arr.view(mx.uint16), dtype=np.uint16).tobytes()
        return "bfloat16", list(arr.shape), raw
    if arr.dtype == mx.float16:
        raw = np.asarray(arr, dtype=np.float16).tobytes()
        return "float16", list(arr.shape), raw
    if arr.dtype == mx.int8:
        raw = np.asarray(arr, dtype=np.int8).tobytes()
        return "int8", list(arr.shape), raw
    if arr.dtype == mx.uint8:
        raw = np.asarray(arr, dtype=np.uint8).tobytes()
        return "uint8", list(arr.shape), raw
    if arr.dtype == mx.int64:
        raw = np.asarray(arr, dtype=np.int64).tobytes()
        return "int64", list(arr.shape), raw
    if arr.dtype == mx.uint32:
        raw = np.asarray(arr, dtype=np.uint32).tobytes()
        return "uint32", list(arr.shape), raw
    arr32 = arr.astype(mx.float32)
    mx.eval(arr32)
    raw = np.asarray(arr32, dtype=np.float32).tobytes()
    return "float32", list(arr32.shape), raw


def _wire_entry_to_mx(dtype_name: str, shape: list[int], raw: bytes) -> mx.array:
    if dtype_name == "bfloat16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        return mx.array(u16).view(mx.bfloat16)
    np_map = {
        "float16": np.float16,
        "float32": np.float32,
        "int8": np.int8,
        "int64": np.int64,
        "uint8": np.uint8,
        "uint32": np.uint32,
    }
    arr = np.frombuffer(raw, dtype=np_map[dtype_name]).reshape(shape).copy()
    return mx.array(arr)


def pack_mx_tensors(
    tensors: dict[str, mx.array],
    *,
    metadata: dict[str, Any] | None = None,
    compress: bool = False,
) -> bytes:
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype_name, shape, raw = _mx_to_wire_entry(tensors[name])
        entries.append(
            {"name": name, "dtype": dtype_name, "shape": shape, "offset": offset, "nbytes": len(raw)}
        )
        chunks.append(raw)
        offset += len(raw)

    body = b"".join(chunks)
    if compress:
        body = zlib.compress(body, level=1)

    header = {
        "compressed": bool(compress),
        "tensors": entries,
        "metadata": metadata or {},
        "body_sha256": hashlib.sha256(body).hexdigest(),
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _WIRE_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + body


def unpack_mx_tensors(payload: bytes, *, verify_sha256: bool = True) -> tuple[dict[str, mx.array], dict[str, Any]]:
    if len(payload) < 12 or payload[:8] != _WIRE_MAGIC:
        raise ValueError("Invalid Borrow Federated Tensor Wire magic")
    header_len = struct.unpack("<I", payload[8:12])[0]
    header_end = 12 + header_len
    if header_end > len(payload):
        raise ValueError("Truncated tensor wire header")
    header = json.loads(payload[12:header_end].decode("utf-8"))
    body = payload[header_end:]
    if verify_sha256 and hashlib.sha256(body).hexdigest() != header["body_sha256"]:
        raise ValueError("Tensor wire payload SHA-256 mismatch")
    if header.get("compressed"):
        body = zlib.decompress(body)
    out: dict[str, mx.array] = {}
    for entry in header["tensors"]:
        s = int(entry["offset"])
        e = s + int(entry["nbytes"])
        out[entry["name"]] = _wire_entry_to_mx(entry["dtype"], entry["shape"], body[s:e])
    return out, dict(header.get("metadata") or {})


def unpack_mx_kv_payload(payload: bytes, target_dtype: mx.Dtype) -> list[tuple[mx.array, mx.array]]:
    """Unpack bulk `pack_kv_layers` payload (FP16/BF16/FP32 or symmetric INT8) into MLX arrays."""
    tensors, meta = unpack_mx_tensors(payload)
    num_layers = int(meta["num_layers"])
    is_int8 = bool(meta.get("quantized_int8", False))
    caches: list[tuple[mx.array, mx.array]] = []
    for idx in range(num_layers):
        if is_int8:
            k = tensors[f"k.{idx}"].astype(target_dtype) * tensors[f"k_scale.{idx}"].astype(target_dtype)
            v = tensors[f"v.{idx}"].astype(target_dtype) * tensors[f"v_scale.{idx}"].astype(target_dtype)
        else:
            k = tensors[f"k.{idx}"].astype(target_dtype)
            v = tensors[f"v.{idx}"].astype(target_dtype)
        caches.append((k, v))
    return caches


def unpack_mx_single_kv_layer(payload: bytes, target_dtype: mx.Dtype) -> tuple[int, tuple[mx.array, mx.array]]:
    """Unpack single-layer `pack_single_kv_layer` payload (FP16 or INT8) into `(idx, (k, v))`."""
    tensors, meta = unpack_mx_tensors(payload)
    is_int8 = bool(meta.get("quantized_int8", False))
    if is_int8:
        k = tensors["k"].astype(target_dtype) * tensors["k_scale"].astype(target_dtype)
        v = tensors["v"].astype(target_dtype) * tensors["v_scale"].astype(target_dtype)
    else:
        k = tensors["k"].astype(target_dtype)
        v = tensors["v"].astype(target_dtype)
    return int(meta["layer_idx"]), (k, v)


# ---------------------------------------------------------------------------
# Zero-Dependency Selective Safetensors Reader (loads ONLY assigned stage layers)
# ---------------------------------------------------------------------------

class _SelectiveSafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir).resolve()
        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            shard_names = sorted(set(weight_map.values()))
        elif (self.model_dir / "model.safetensors").is_file():
            shard_names = ["model.safetensors"]
        else:
            shard_names = sorted(p.name for p in self.model_dir.glob("*.safetensors"))
            if not shard_names:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")

        self._key_to_meta: dict[str, tuple[Path, int, str, list[int], int, int]] = {}
        for name in shard_names:
            path = self.model_dir / name
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
                data_base = 8 + hlen
            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                off0, off1 = info["data_offsets"]
                self._key_to_meta[k] = (path, data_base, info["dtype"], info["shape"], int(off0), int(off1))

    def has_key(self, key: str) -> bool:
        return key in self._key_to_meta

    def load_raw_mx(self, key: str) -> mx.array:
        path, data_base, st_dtype, shape, off0, off1 = self._key_to_meta[key]
        with open(path, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                raw = bytes(mm[data_base + off0 : data_base + off1])
        if st_dtype == "BF16":
            arr = mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()).view(mx.bfloat16)
        elif st_dtype == "F16":
            arr = mx.array(np.frombuffer(raw, dtype=np.float16).reshape(shape).copy())
        elif st_dtype == "F32":
            arr = mx.array(np.frombuffer(raw, dtype=np.float32).reshape(shape).copy())
        elif st_dtype == "U32":
            arr = mx.array(np.frombuffer(raw, dtype=np.uint32).reshape(shape).copy())
        elif st_dtype == "I32":
            arr = mx.array(np.frombuffer(raw, dtype=np.int32).reshape(shape).copy())
        elif st_dtype == "U8":
            arr = mx.array(np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy())
        else:
            raise ValueError(f"Unsupported safetensors dtype: {st_dtype}")
        mx.eval(arr)
        return arr

    def load_mx(self, key: str, dtype: mx.Dtype) -> mx.array:
        arr = self.load_raw_mx(key)
        if arr.dtype not in (mx.uint32, mx.int32, mx.uint8, mx.int8, mx.int64) and arr.dtype != dtype:
            arr = arr.astype(dtype)
            mx.eval(arr)
        return arr


# ---------------------------------------------------------------------------
# Pure-MLX Qwen2 / Qwen2.5 Sharded Stage
# ---------------------------------------------------------------------------

class _MlxLinear:
    """Dense or affine-quantized (`bits` in {4, 8}) linear layer on MLX Metal."""

    def __init__(self, w: mx.array | None, *, bits: int | None = None, group_size: int = 64) -> None:
        self.bits = int(bits) if bits is not None else None
        self.group_size = int(group_size)
        if w is None:
            self.w = None
            self.wq = None
            self.scales = None
            self.biases = None
            self.nbytes = 0
        elif self.bits is not None:
            wq, scales, biases = mx.quantize(w, group_size=self.group_size, bits=self.bits, mode="affine")
            mx.eval(wq, scales, biases)
            self.wq = wq
            self.scales = scales
            self.biases = biases
            self.w = None
            self.nbytes = int(wq.nbytes + scales.nbytes + biases.nbytes)
        else:
            self.w = w
            self.wq = None
            self.scales = None
            self.biases = None
            self.nbytes = int(w.nbytes)

    @classmethod
    def from_quantized(
        cls,
        wq: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int = 4,
        group_size: int = 64,
    ) -> "_MlxLinear":
        obj = cls(None, bits=bits, group_size=group_size)
        mx.eval(wq, scales, biases)
        obj.wq = wq
        obj.scales = scales
        obj.biases = biases
        obj.nbytes = int(wq.nbytes + scales.nbytes + biases.nbytes)
        return obj

    def export_tensors(self, prefix: str) -> dict[str, mx.array]:
        if self.bits is not None:
            assert self.wq is not None and self.scales is not None and self.biases is not None
            return {
                f"{prefix}.weight": self.wq,
                f"{prefix}.scales": self.scales,
                f"{prefix}.biases": self.biases,
            }
        assert self.w is not None
        return {f"{prefix}.weight": self.w}

    def __call__(self, x: mx.array) -> mx.array:
        if self.bits is not None:
            return mx.quantized_matmul(
                x,
                self.wq,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=int(self.bits),
                mode="affine",
            )
        assert self.w is not None
        return x @ self.w.T


class _MlxEmbedding:
    """Dense or affine-quantized token embedding (also callable as tied LM head)."""

    def __init__(self, w: mx.array | None, *, bits: int | None = None, group_size: int = 64) -> None:
        self.bits = int(bits) if bits is not None else None
        self.group_size = int(group_size)
        if w is None:
            self.w = None
            self.wq = None
            self.scales = None
            self.biases = None
            self.nbytes = 0
        elif self.bits is not None:
            wq, scales, biases = mx.quantize(w, group_size=self.group_size, bits=self.bits, mode="affine")
            mx.eval(wq, scales, biases)
            self.wq = wq
            self.scales = scales
            self.biases = biases
            self.w = None
            self.nbytes = int(wq.nbytes + scales.nbytes + biases.nbytes)
        else:
            self.w = w
            self.wq = None
            self.scales = None
            self.biases = None
            self.nbytes = int(w.nbytes)

    @classmethod
    def from_quantized(
        cls,
        wq: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int = 4,
        group_size: int = 64,
    ) -> "_MlxEmbedding":
        obj = cls(None, bits=bits, group_size=group_size)
        mx.eval(wq, scales, biases)
        obj.wq = wq
        obj.scales = scales
        obj.biases = biases
        obj.nbytes = int(wq.nbytes + scales.nbytes + biases.nbytes)
        return obj

    def export_tensors(self, prefix: str) -> dict[str, mx.array]:
        if self.bits is not None:
            assert self.wq is not None and self.scales is not None and self.biases is not None
            return {
                f"{prefix}.weight": self.wq,
                f"{prefix}.scales": self.scales,
                f"{prefix}.biases": self.biases,
            }
        assert self.w is not None
        return {f"{prefix}.weight": self.w}

    def embed(self, ids: mx.array, dtype: mx.Dtype) -> mx.array:
        if self.bits is not None:
            assert self.wq is not None and self.scales is not None and self.biases is not None
            return mx.dequantize(
                self.wq[ids],
                self.scales[ids],
                self.biases[ids],
                group_size=self.group_size,
                bits=int(self.bits),
                mode="affine",
                dtype=dtype,
            )
        assert self.w is not None
        return self.w[ids]

    def as_linear(self, x: mx.array) -> mx.array:
        if self.bits is not None:
            return mx.quantized_matmul(
                x,
                self.wq,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=int(self.bits),
                mode="affine",
            )
        assert self.w is not None
        return x @ self.w.T

    def __call__(self, x: mx.array) -> mx.array:
        return self.as_linear(x)


def _load_linear(
    reader: _SelectiveSafetensorsReader,
    prefix: str,
    dtype: mx.Dtype,
    *,
    bits: int | None,
    group_size: int,
    cfg_quant: dict[str, Any] | None,
) -> _MlxLinear:
    if reader.has_key(f"{prefix}.scales"):
        qbits = int((cfg_quant or {}).get("bits", bits or 4))
        qgs = int((cfg_quant or {}).get("group_size", group_size))
        return _MlxLinear.from_quantized(
            reader.load_mx(f"{prefix}.weight", dtype),
            reader.load_mx(f"{prefix}.scales", dtype),
            reader.load_mx(f"{prefix}.biases", dtype),
            bits=qbits,
            group_size=qgs,
        )
    return _MlxLinear(reader.load_mx(f"{prefix}.weight", dtype), bits=bits, group_size=group_size)


def _load_embedding(
    reader: _SelectiveSafetensorsReader,
    prefix: str,
    dtype: mx.Dtype,
    *,
    bits: int | None,
    group_size: int,
    cfg_quant: dict[str, Any] | None,
) -> _MlxEmbedding:
    if reader.has_key(f"{prefix}.scales"):
        qbits = int((cfg_quant or {}).get("bits", bits or 4))
        qgs = int((cfg_quant or {}).get("group_size", group_size))
        return _MlxEmbedding.from_quantized(
            reader.load_mx(f"{prefix}.weight", dtype),
            reader.load_mx(f"{prefix}.scales", dtype),
            reader.load_mx(f"{prefix}.biases", dtype),
            bits=qbits,
            group_size=qgs,
        )
    return _MlxEmbedding(reader.load_mx(f"{prefix}.weight", dtype), bits=bits, group_size=group_size)


def _linear_from_tensors(
    tensors: dict[str, mx.array],
    prefix: str,
    dtype: mx.Dtype,
    *,
    bits: int | None,
    group_size: int,
) -> _MlxLinear:
    if f"{prefix}.scales" in tensors:
        assert bits is not None
        return _MlxLinear.from_quantized(
            tensors[f"{prefix}.weight"],
            tensors[f"{prefix}.scales"].astype(dtype),
            tensors[f"{prefix}.biases"].astype(dtype),
            bits=bits,
            group_size=group_size,
        )
    return _MlxLinear(tensors[f"{prefix}.weight"].astype(dtype), bits=bits, group_size=group_size)


def _embedding_from_tensors(
    tensors: dict[str, mx.array],
    prefix: str,
    dtype: mx.Dtype,
    *,
    bits: int | None,
    group_size: int,
) -> _MlxEmbedding:
    if f"{prefix}.scales" in tensors:
        assert bits is not None
        return _MlxEmbedding.from_quantized(
            tensors[f"{prefix}.weight"],
            tensors[f"{prefix}.scales"].astype(dtype),
            tensors[f"{prefix}.biases"].astype(dtype),
            bits=bits,
            group_size=group_size,
        )
    return _MlxEmbedding(tensors[f"{prefix}.weight"].astype(dtype), bits=bits, group_size=group_size)


class _MlxQwen2Layer:
    def __init__(
        self,
        reader: _SelectiveSafetensorsReader | None,
        layer_idx: int,
        cfg: dict[str, Any],
        dtype: mx.Dtype,
        *,
        bits: int | None = None,
        group_size: int = 64,
        cfg_quant: dict[str, Any] | None = None,
        tensors: dict[str, mx.array] | None = None,
    ) -> None:
        self.layer_idx = int(layer_idx)
        p = f"model.layers.{layer_idx}"
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg.get("num_key_value_heads", self.num_heads))
        self.head_dim = int(cfg.get("head_dim") or (int(cfg["hidden_size"]) // self.num_heads))
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))

        if tensors is not None:
            self.in_norm_w = tensors[f"{p}.input_layernorm.weight"].astype(dtype)
            self.post_norm_w = tensors[f"{p}.post_attention_layernorm.weight"].astype(dtype)
            self.q_proj = _linear_from_tensors(tensors, f"{p}.self_attn.q_proj", dtype, bits=bits, group_size=group_size)
            self.q_b = tensors[f"{p}.self_attn.q_proj.bias"].astype(dtype) if f"{p}.self_attn.q_proj.bias" in tensors else None
            self.k_proj = _linear_from_tensors(tensors, f"{p}.self_attn.k_proj", dtype, bits=bits, group_size=group_size)
            self.k_b = tensors[f"{p}.self_attn.k_proj.bias"].astype(dtype) if f"{p}.self_attn.k_proj.bias" in tensors else None
            self.v_proj = _linear_from_tensors(tensors, f"{p}.self_attn.v_proj", dtype, bits=bits, group_size=group_size)
            self.v_b = tensors[f"{p}.self_attn.v_proj.bias"].astype(dtype) if f"{p}.self_attn.v_proj.bias" in tensors else None
            self.o_proj = _linear_from_tensors(tensors, f"{p}.self_attn.o_proj", dtype, bits=bits, group_size=group_size)
            self.q_norm_w = tensors[f"{p}.self_attn.q_norm.weight"].astype(dtype) if f"{p}.self_attn.q_norm.weight" in tensors else None
            self.k_norm_w = tensors[f"{p}.self_attn.k_norm.weight"].astype(dtype) if f"{p}.self_attn.k_norm.weight" in tensors else None
            self.gate_proj = _linear_from_tensors(tensors, f"{p}.mlp.gate_proj", dtype, bits=bits, group_size=group_size)
            self.up_proj = _linear_from_tensors(tensors, f"{p}.mlp.up_proj", dtype, bits=bits, group_size=group_size)
            self.down_proj = _linear_from_tensors(tensors, f"{p}.mlp.down_proj", dtype, bits=bits, group_size=group_size)
        else:
            assert reader is not None
            self.in_norm_w = reader.load_mx(f"{p}.input_layernorm.weight", dtype)
            self.post_norm_w = reader.load_mx(f"{p}.post_attention_layernorm.weight", dtype)
            self.q_proj = _load_linear(reader, f"{p}.self_attn.q_proj", dtype, bits=bits, group_size=group_size, cfg_quant=cfg_quant)
            self.q_b = reader.load_mx(f"{p}.self_attn.q_proj.bias", dtype) if reader.has_key(f"{p}.self_attn.q_proj.bias") else None
            self.k_proj = _load_linear(reader, f"{p}.self_attn.k_proj", dtype, bits=bits, group_size=group_size, cfg_quant=cfg_quant)
            self.k_b = reader.load_mx(f"{p}.self_attn.k_proj.bias", dtype) if reader.has_key(f"{p}.self_attn.k_proj.bias") else None
            self.v_proj = _load_linear(reader, f"{p}.self_attn.v_proj", dtype, bits=bits, group_size=group_size, cfg_quant=cfg_quant)
            self.v_b = reader.load_mx(f"{p}.self_attn.v_proj.bias", dtype) if reader.has_key(f"{p}.self_attn.v_proj.bias") else None
            self.o_proj = _load_linear(reader, f"{p}.self_attn.o_proj", dtype, bits=bits, group_size=group_size, cfg_quant=cfg_quant)
            # Qwen3 optional per-head QK-Norm
            self.q_norm_w = reader.load_mx(f"{p}.self_attn.q_norm.weight", dtype) if reader.has_key(f"{p}.self_attn.q_norm.weight") else None
            self.k_norm_w = reader.load_mx(f"{p}.self_attn.k_norm.weight", dtype) if reader.has_key(f"{p}.self_attn.k_norm.weight") else None
            self.gate_proj = _load_linear(reader, f"{p}.mlp.gate_proj", dtype, bits=bits, group_size=group_size, cfg_quant=cfg_quant)
            self.up_proj = _load_linear(reader, f"{p}.mlp.up_proj", dtype, bits=bits, group_size=group_size, cfg_quant=cfg_quant)
            self.down_proj = _load_linear(reader, f"{p}.mlp.down_proj", dtype, bits=bits, group_size=group_size, cfg_quant=cfg_quant)

        dense_w = [self.in_norm_w, self.post_norm_w]
        for opt in (self.q_b, self.k_b, self.v_b, self.q_norm_w, self.k_norm_w):
            if opt is not None:
                dense_w.append(opt)
        mx.eval(*dense_w)
        linears = [self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.gate_proj, self.up_proj, self.down_proj]
        self.nbytes = sum(w.nbytes for w in dense_w) + sum(lin.nbytes for lin in linears)

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, mx.array],
        layer_idx: int,
        cfg: dict[str, Any],
        dtype: mx.Dtype,
        *,
        bits: int | None = None,
        group_size: int = 64,
    ) -> "_MlxQwen2Layer":
        return cls(None, layer_idx, cfg, dtype, bits=bits, group_size=group_size, tensors=tensors)

    def export_tensors(self) -> dict[str, mx.array]:
        p = f"model.layers.{self.layer_idx}"
        out: dict[str, mx.array] = {
            f"{p}.input_layernorm.weight": self.in_norm_w,
            f"{p}.post_attention_layernorm.weight": self.post_norm_w,
        }
        for sub, lin in (
            ("self_attn.q_proj", self.q_proj),
            ("self_attn.k_proj", self.k_proj),
            ("self_attn.v_proj", self.v_proj),
            ("self_attn.o_proj", self.o_proj),
            ("mlp.gate_proj", self.gate_proj),
            ("mlp.up_proj", self.up_proj),
            ("mlp.down_proj", self.down_proj),
        ):
            out.update(lin.export_tensors(f"{p}.{sub}"))
        if self.q_b is not None:
            out[f"{p}.self_attn.q_proj.bias"] = self.q_b
        if self.k_b is not None:
            out[f"{p}.self_attn.k_proj.bias"] = self.k_b
        if self.v_b is not None:
            out[f"{p}.self_attn.v_proj.bias"] = self.v_b
        if self.q_norm_w is not None:
            out[f"{p}.self_attn.q_norm.weight"] = self.q_norm_w
        if self.k_norm_w is not None:
            out[f"{p}.self_attn.k_norm.weight"] = self.k_norm_w
        return out

    def __call__(
        self,
        x: mx.array,
        kv_cache: tuple[mx.array, mx.array] | None,
        past_len: int,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        bsz, seq_len, _ = x.shape
        h = mx.fast.rms_norm(x, self.in_norm_w, self.rms_eps)

        q = self.q_proj(h)
        if self.q_b is not None:
            q = q + self.q_b
        k = self.k_proj(h)
        if self.k_b is not None:
            k = k + self.k_b
        v = self.v_proj(h)
        if self.v_b is not None:
            v = v + self.v_b

        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if self.q_norm_w is not None:
            q = mx.fast.rms_norm(q, self.q_norm_w, self.rms_eps)
        if self.k_norm_w is not None:
            k = mx.fast.rms_norm(k, self.k_norm_w, self.rms_eps)

        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=past_len)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=past_len)

        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = mx.concatenate([prev_k, k], axis=2)
            v = mx.concatenate([prev_v, v], axis=2)

        mask = "causal" if seq_len > 1 else None
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        x = x + self.o_proj(attn_out)

        h2 = mx.fast.rms_norm(x, self.post_norm_w, self.rms_eps)
        gate = self.gate_proj(h2)
        up = self.up_proj(h2)
        # SiLU(gate) * up
        mlp_h = (gate * mx.sigmoid(gate)) * up
        x = x + self.down_proj(mlp_h)
        return x, (k, v)


class MlxShardedQwenStage:
    """Pure-MLX stage executing layers `[start_layer, end_layer)` on Apple Silicon Metal GPU."""

    def __init__(
        self,
        model_path: str | Path | None,
        *,
        start_layer: int,
        end_layer: int,
        is_first: bool,
        is_last: bool,
        dtype: str = "bfloat16",
        bits: int | None = None,
        group_size: int = 64,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.model_path = Path(model_path).resolve() if model_path is not None else None
        if cfg is not None:
            self.cfg = dict(cfg)
        elif self.model_path is not None:
            self.cfg = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        else:
            raise ValueError("Either model_path or cfg must be provided")

        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer)
        self.num_layers = self.end_layer - self.start_layer
        self.is_first = bool(is_first)
        self.is_last = bool(is_last)
        self.rms_eps = float(self.cfg.get("rms_norm_eps", 1e-6))

        dt_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
        self.dtype_name = dtype
        self.dtype = dt_map[dtype]
        cfg_quant = self.cfg.get("quantization") if isinstance(self.cfg.get("quantization"), dict) else None
        if bits is None and cfg_quant is not None:
            bits = int(cfg_quant.get("bits", 4))
            group_size = int(cfg_quant.get("group_size", group_size))
        self.bits = int(bits) if bits is not None else None
        self.group_size = int(group_size)

        self.embed_proj: _MlxEmbedding | None = None
        self.norm_w: mx.array | None = None
        self.lm_head_proj: _MlxLinear | _MlxEmbedding | None = None
        self._non_layer_bytes = 0
        self.layers: list[_MlxQwen2Layer | None] = []
        self._total_layer_bytes = 0
        self.ready = False

        if self.model_path is not None:
            reader = _SelectiveSafetensorsReader(self.model_path)
            if self.is_first:
                self.embed_proj = _load_embedding(
                    reader,
                    "model.embed_tokens",
                    self.dtype,
                    bits=self.bits,
                    group_size=self.group_size,
                    cfg_quant=cfg_quant,
                )
                self._non_layer_bytes += self.embed_proj.nbytes

            loaded_layers: list[_MlxQwen2Layer | None] = [
                _MlxQwen2Layer(
                    reader,
                    idx,
                    self.cfg,
                    self.dtype,
                    bits=self.bits,
                    group_size=self.group_size,
                    cfg_quant=cfg_quant,
                )
                for idx in range(self.start_layer, self.end_layer)
            ]
            self.layers = loaded_layers
            self._total_layer_bytes = sum(l.nbytes for l in loaded_layers if l is not None)

            if self.is_last:
                self.norm_w = reader.load_mx("model.norm.weight", self.dtype)
                self._non_layer_bytes += self.norm_w.nbytes
                if reader.has_key("lm_head.weight"):
                    self.lm_head_proj = _load_linear(
                        reader,
                        "lm_head",
                        self.dtype,
                        bits=self.bits,
                        group_size=self.group_size,
                        cfg_quant=cfg_quant,
                    )
                    self._non_layer_bytes += self.lm_head_proj.nbytes
                elif self.embed_proj is not None:
                    self.lm_head_proj = self.embed_proj
                else:
                    self.lm_head_proj = _load_linear(
                        reader,
                        "model.embed_tokens",
                        self.dtype,
                        bits=self.bits,
                        group_size=self.group_size,
                        cfg_quant=cfg_quant,
                    )
                    self._non_layer_bytes += self.lm_head_proj.nbytes
            self.ready = True
        else:
            self.layers = [None] * self.num_layers
            self.ready = False

        self._lock = threading.Lock()
        self._sessions: dict[str, list[tuple[mx.array, mx.array] | None]] = {}
        self._forward_calls = 0
        self._compute_seconds = 0.0

    @classmethod
    def empty_from_config(
        cls,
        cfg: dict[str, Any],
        *,
        start_layer: int,
        end_layer: int,
        is_first: bool,
        is_last: bool,
        dtype: str = "bfloat16",
        bits: int | None = None,
        group_size: int = 64,
    ) -> "MlxShardedQwenStage":
        """Create a Zero-Disk empty shell stage populated purely in RAM via `/v1/load_layer`."""
        return cls(
            None,
            start_layer=start_layer,
            end_layer=end_layer,
            is_first=is_first,
            is_last=is_last,
            dtype=dtype,
            bits=bits,
            group_size=group_size,
            cfg=cfg,
        )

    def load_part_from_tensors(
        self,
        part: str,
        tensors: dict[str, mx.array],
        *,
        layer_idx: int | None = None,
    ) -> int:
        with self._lock:
            if part == "layer":
                if layer_idx is None:
                    raise ValueError("layer_idx is required when part == 'layer'")
                local_idx = int(layer_idx) - self.start_layer
                if not (0 <= local_idx < self.num_layers):
                    raise IndexError(f"layer_idx {layer_idx} outside stage [{self.start_layer}, {self.end_layer})")
                layer = _MlxQwen2Layer.from_tensors(
                    tensors,
                    int(layer_idx),
                    self.cfg,
                    self.dtype,
                    bits=self.bits,
                    group_size=self.group_size,
                )
                self.layers[local_idx] = layer
                self._total_layer_bytes = sum(l.nbytes for l in self.layers if l is not None)
                return layer.nbytes
            if part == "embed":
                self.embed_proj = _embedding_from_tensors(
                    tensors,
                    "model.embed_tokens",
                    self.dtype,
                    bits=self.bits,
                    group_size=self.group_size,
                )
                self._recompute_non_layer_bytes()
                return self.embed_proj.nbytes
            if part == "tail":
                self.norm_w = tensors["model.norm.weight"].astype(self.dtype)
                mx.eval(self.norm_w)
                if "lm_head.weight" in tensors:
                    self.lm_head_proj = _linear_from_tensors(
                        tensors, "lm_head", self.dtype, bits=self.bits, group_size=self.group_size
                    )
                elif "model.embed_tokens.weight" in tensors:
                    self.lm_head_proj = _linear_from_tensors(
                        tensors, "model.embed_tokens", self.dtype, bits=self.bits, group_size=self.group_size
                    )
                elif self.embed_proj is not None:
                    self.lm_head_proj = self.embed_proj
                else:
                    raise ValueError("tail payload missing lm_head.weight or model.embed_tokens.weight")
                self._recompute_non_layer_bytes()
                head_bytes = 0 if self.lm_head_proj is self.embed_proj else self.lm_head_proj.nbytes
                return int(self.norm_w.nbytes + head_bytes)
            raise ValueError(f"Unknown stage part: {part!r}")

    def _recompute_non_layer_bytes(self) -> None:
        total = 0
        if self.embed_proj is not None:
            total += self.embed_proj.nbytes
        if self.norm_w is not None:
            total += self.norm_w.nbytes
        if self.lm_head_proj is not None and self.lm_head_proj is not self.embed_proj:
            total += self.lm_head_proj.nbytes
        self._non_layer_bytes = int(total)

    def finalize_loaded_stage(self) -> dict[str, Any]:
        with self._lock:
            missing = [self.start_layer + i for i, l in enumerate(self.layers) if l is None]
            if missing:
                raise RuntimeError(f"Cannot finalize stage: missing layers {missing}")
            if self.is_first and self.embed_proj is None:
                raise RuntimeError("Cannot finalize first stage: missing embed_tokens")
            if self.is_last and (self.norm_w is None or self.lm_head_proj is None):
                raise RuntimeError("Cannot finalize last stage: missing norm or lm_head")
            self.ready = True
        return self.stats()

    def forward_stage(
        self,
        session_id: str,
        *,
        input_ids: mx.array | None = None,
        hidden_states: mx.array | None = None,
        past_len: int = 0,
        last_token_only: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        with self._lock:
            t0 = time.perf_counter()
            if self.is_first and input_ids is not None:
                assert self.embed_proj is not None
                ids = input_ids if input_ids.ndim == 2 else input_ids[None, :]
                x = self.embed_proj.embed(ids, self.dtype)
            else:
                if hidden_states is None:
                    raise ValueError("hidden_states required for non-first stage")
                x = hidden_states.astype(self.dtype) if hidden_states.dtype != self.dtype else hidden_states

            caches = self._sessions.get(session_id)
            if caches is None:
                caches = [None] * self.num_layers
                self._sessions[session_id] = caches

            new_caches: list[tuple[mx.array, mx.array] | None] = []
            for local_idx, layer in enumerate(self.layers):
                assert layer is not None
                x, kv_out = layer(x, caches[local_idx], past_len=int(past_len))
                new_caches.append(kv_out)
            self._sessions[session_id] = new_caches

            logits: mx.array | None = None
            if self.is_last:
                assert self.norm_w is not None and self.lm_head_proj is not None
                x = mx.fast.rms_norm(x, self.norm_w, self.rms_eps)
                if last_token_only and x.shape[1] > 1:
                    logits = self.lm_head_proj(x[:, -1:, :])
                else:
                    logits = self.lm_head_proj(x)
                mx.eval(x, logits)
            else:
                mx.eval(x)

            self._compute_seconds += time.perf_counter() - t0
            self._forward_calls += 1
            return x, logits

    def release_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def fork_session(self, src_session_id: str, dst_session_id: str, prefix_len: int) -> bool:
        """Clone/slice the first `prefix_len` tokens of KV state into a fresh session (thread-safe materialized CoW)."""
        plen = int(prefix_len)
        if plen <= 0:
            return False
        with self._lock:
            src_caches = self._sessions.get(src_session_id)
            if not src_caches or len(src_caches) != self.num_layers:
                return False
            forked: list[tuple[mx.array, mx.array] | None] = []
            to_eval: list[mx.array] = []
            for kv in src_caches:
                if kv is None:
                    return False
                k, v = kv
                cur_len = int(k.shape[2])
                if cur_len < plen or int(v.shape[2]) < plen:
                    return False
                if cur_len == plen and int(v.shape[2]) == plen:
                    k_sl, v_sl = k, v
                else:
                    k_sl = k[:, :, :plen, :]
                    v_sl = v[:, :, :plen, :]
                to_eval.extend((k_sl, v_sl))
                forked.append((k_sl, v_sl))
            if to_eval:
                mx.eval(*to_eval)
            self._sessions[dst_session_id] = forked
            return True

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "mlx_metal",
            "device": str(mx.default_device()),
            "dtype": f"mlx.{self.dtype_name}",
            "bits": self.bits,
            "group_size": self.group_size if self.bits is not None else None,
            "ready": self.ready,
            "zero_disk": self.model_path is None,
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "num_layers": self.num_layers,
            "is_first": self.is_first,
            "is_last": self.is_last,
            "streaming_enabled": False,
            "enable_prefetch": False,
            "max_resident_layers": self.num_layers,
            "resident_layers": sum(1 for l in self.layers if l is not None),
            "peak_resident_layers": self.num_layers,
            "resident_layer_bytes": self._total_layer_bytes,
            "peak_resident_layer_bytes": self._total_layer_bytes,
            "total_stage_layer_bytes": self._total_layer_bytes,
            "non_layer_bytes": self._non_layer_bytes,
            "layer_fetches": 0,
            "prefetch_submitted": 0,
            "prefetch_hits": 0,
            "evictions": 0,
            "io_wait_seconds": 0.0,
            "compute_seconds": self._compute_seconds,
            "forward_calls": self._forward_calls,
            "active_sessions": len(self._sessions),
        }


# ---------------------------------------------------------------------------
# Seam B HTTP/1.1 Server (supports static disk load AND zero-disk RAM push)
# ---------------------------------------------------------------------------

class _MlxStageHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], stage: MlxShardedQwenStage | None = None):
        self.stage = stage
        self._stage_lock = threading.Lock()
        super().__init__(addr, _MlxStageHandler)


class _MlxStageHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if _HEALTH_ROUTE.match(self.path):
            stage = self.server.stage
            if stage is None:
                self._send_json(200, {"status": "ok", "mode": "standby", "stage": None})
            else:
                mode = "ready" if stage.ready else "loading"
                self._send_json(200, {"status": "ok", "mode": mode, "stage": stage.stats()})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            if _INIT_STAGE_ROUTE.match(self.path):
                doc = json.loads(body.decode("utf-8"))
                with self.server._stage_lock:
                    old = self.server.stage
                    self.server.stage = None
                    del old
                    gc.collect()
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                    self.server.stage = MlxShardedQwenStage.empty_from_config(
                        doc["config"],
                        start_layer=int(doc["start_layer"]),
                        end_layer=int(doc["end_layer"]),
                        is_first=bool(doc["is_first"]),
                        is_last=bool(doc["is_last"]),
                        dtype=str(doc.get("dtype", "bfloat16")),
                        bits=doc.get("bits"),
                        group_size=int(doc.get("group_size", 64)),
                    )
                    st = self.server.stage.stats()
                self._send_json(200, {"initialized": True, "stage": st})
                return

            if _LOAD_LAYER_ROUTE.match(self.path):
                tensors, meta = unpack_mx_tensors(body)
                stage = self.server.stage
                if stage is None:
                    self._send_json(409, {"error": "stage_not_initialized"})
                    return
                nbytes = stage.load_part_from_tensors(
                    str(meta["part"]),
                    tensors,
                    layer_idx=meta.get("layer_idx"),
                )
                self._send_json(
                    200,
                    {
                        "loaded_bytes": nbytes,
                        "part": meta["part"],
                        "layer_idx": meta.get("layer_idx"),
                    },
                )
                return

            if _FINALIZE_STAGE_ROUTE.match(self.path):
                stage = self.server.stage
                if stage is None:
                    self._send_json(409, {"error": "stage_not_initialized"})
                    return
                st = stage.finalize_loaded_stage()
                self._send_json(200, {"ready": True, "stage": st})
                return

            if _FORWARD_ROUTE.match(self.path):
                stage = self.server.stage
                if stage is None or not stage.ready:
                    self._send_json(503, {"error": "stage_not_ready"})
                    return
                tensors, meta = unpack_mx_tensors(body)
                t0 = time.perf_counter()
                hidden, logits = stage.forward_stage(
                    str(meta["session_id"]),
                    input_ids=tensors.get("input_ids"),
                    hidden_states=tensors.get("hidden_states"),
                    past_len=int(meta.get("past_len", 0)),
                    last_token_only=bool(meta.get("last_token_only", False)),
                )
                elapsed = time.perf_counter() - t0
                out_tensors: dict[str, mx.array] = {}
                last_only = bool(meta.get("last_token_only", False))
                greedy_only = bool(meta.get("greedy_token_only", False))
                if stage.is_last and greedy_only and logits is not None:
                    next_tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True).astype(mx.int64)
                    out_tensors["next_token"] = next_tok
                else:
                    out_tensors["hidden_states"] = (
                        hidden[:, -1:, :] if (last_only and hidden.shape[1] > 1) else hidden
                    )
                    if logits is not None:
                        out_tensors["logits"] = logits
                resp_payload = pack_mx_tensors(
                    out_tensors,
                    metadata={
                        "stage_compute_seconds": elapsed,
                        "start_layer": stage.start_layer,
                        "end_layer": stage.end_layer,
                        "is_last": stage.is_last,
                        "greedy_token_only": bool(stage.is_last and greedy_only),
                    },
                    compress=False,
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(resp_payload)))
                self.send_header("X-Borrow-Stage-Compute-Ms", f"{elapsed * 1000.0:.3f}")
                self.end_headers()
                self.wfile.write(resp_payload)
                return

            if _RELEASE_ROUTE.match(self.path):
                stage = self.server.stage
                doc = json.loads(body.decode("utf-8")) if body else {}
                sid = str(doc.get("session_id", ""))
                if stage is not None:
                    stage.release_session(sid)
                self._send_json(200, {"released": True, "session_id": sid})
                return

            if _FORK_ROUTE.match(self.path):
                stage = self.server.stage
                doc = json.loads(body.decode("utf-8")) if body else {}
                src_sid = str(doc.get("src_session_id", ""))
                dst_sid = str(doc.get("dst_session_id", ""))
                plen = int(doc.get("prefix_len") or 0)
                ok = stage.fork_session(src_sid, dst_sid, plen) if stage is not None else False
                self._send_json(200, {"forked": bool(ok), "dst_session_id": dst_sid, "prefix_len": plen})
                return

            self._send_json(404, {"error": "not_found"})
        except Exception as exc:
            self._send_json(500, {"error": "internal_error", "detail": str(exc)})


def _to_wire_shape_hidden(hidden: mx.array, last_token_only: bool) -> mx.array:
    return hidden[:, -1:, :] if (last_token_only and hidden.shape[1] > 1) else hidden


class DirectMlxStageClient:
    """In-process pure-MLX stage client (zero TCP serialization overhead for Stage 0)."""

    def __init__(self, stage: MlxShardedQwenStage) -> None:
        self.stage = stage

    def forward(
        self,
        session_id: str,
        *,
        input_ids: mx.array | None = None,
        hidden_states: mx.array | None = None,
        past_len: int = 0,
        last_token_only: bool = False,
        greedy_token_only: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        hidden, logits = self.stage.forward_stage(
            session_id,
            input_ids=input_ids,
            hidden_states=hidden_states,
            past_len=past_len,
            last_token_only=last_token_only,
        )
        elapsed = time.perf_counter() - t0
        next_tok: int | None = None
        if self.stage.is_last and greedy_token_only and logits is not None:
            tok_arr = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(tok_arr)
            next_tok = int(tok_arr.item())
        return {
            "hidden_states": None if next_tok is not None else _to_wire_shape_hidden(hidden, last_token_only),
            "logits": None if next_tok is not None else logits,
            "next_token": next_tok,
            "wire_tx_bytes": 0,
            "wire_rx_bytes": 0,
            "stage_compute_seconds": elapsed,
        }

    def release(self, session_id: str) -> None:
        self.stage.release_session(session_id)

    def fork_session(self, src_session_id: str, dst_session_id: str, prefix_len: int) -> bool:
        return self.stage.fork_session(src_session_id, dst_session_id, prefix_len)

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "stage": self.stage.stats()}

    def close(self) -> None:
        return


class HttpMlxStageClient:
    """Pure-MLX persistent HTTP/1.1 Keep-Alive Seam B client (zero PyTorch dependency)."""

    def __init__(self, base_url: str, *, compress: bool = False, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"HttpMlxStageClient expects http://host[:port], got {base_url!r}")
        self._host = parsed.hostname
        self._port = int(parsed.port or 80)
        self._base_path = parsed.path.rstrip("/")
        self.compress = bool(compress)
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _request(self, method: str, rel_path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
        path = f"{self._base_path}{rel_path}"
        hdrs = {"Connection": "keep-alive"}
        if headers:
            hdrs.update(headers)
        if body is not None:
            hdrs["Content-Length"] = str(len(body))
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                conn = self._get_conn()
                try:
                    conn.request(method, path, body=body, headers=hdrs)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.getheader("Connection", "").lower() == "close":
                        self._reset_conn()
                    return resp.status, raw
                except (OSError, http.client.HTTPException) as exc:
                    last_exc = exc
                    self._reset_conn()
                    if attempt == 0:
                        continue
            raise RuntimeError(f"HttpMlxStageClient {method} {path} failed: {last_exc}") from last_exc

    def forward(
        self,
        session_id: str,
        *,
        input_ids: mx.array | None = None,
        hidden_states: mx.array | None = None,
        past_len: int = 0,
        last_token_only: bool = False,
        greedy_token_only: bool = False,
    ) -> dict[str, Any]:
        tensors: dict[str, mx.array] = {}
        if input_ids is not None:
            tensors["input_ids"] = input_ids
        if hidden_states is not None:
            tensors["hidden_states"] = hidden_states
        payload = pack_mx_tensors(
            tensors,
            metadata={
                "session_id": session_id,
                "past_len": int(past_len),
                "last_token_only": bool(last_token_only),
                "greedy_token_only": bool(greedy_token_only),
            },
            compress=self.compress,
        )
        status, resp_raw = self._request(
            "POST",
            "/v1/forward",
            body=payload,
            headers={"Content-Type": "application/octet-stream"},
        )
        if status != 200:
            raise RuntimeError(f"Remote MLX /v1/forward failed ({status}): {resp_raw[:256]!r}")
        out_tensors, out_meta = unpack_mx_tensors(resp_raw)
        next_tok: int | None = None
        if "next_token" in out_tensors:
            nt = out_tensors["next_token"]
            mx.eval(nt)
            next_tok = int(nt.reshape(-1)[0].item())
        return {
            "hidden_states": out_tensors.get("hidden_states"),
            "logits": out_tensors.get("logits"),
            "next_token": next_tok,
            "wire_tx_bytes": len(payload),
            "wire_rx_bytes": len(resp_raw),
            "stage_compute_seconds": float(out_meta.get("stage_compute_seconds", 0.0)),
        }

    def release(self, session_id: str) -> None:
        status, resp_raw = self._request(
            "POST",
            "/v1/release",
            body=json.dumps({"session_id": session_id}, separators=(",", ":")).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        if status != 200:
            raise RuntimeError(f"Remote MLX /v1/release failed ({status}): {resp_raw[:256]!r}")

    def fork_session(self, src_session_id: str, dst_session_id: str, prefix_len: int) -> bool:
        payload = json.dumps(
            {
                "src_session_id": src_session_id,
                "dst_session_id": dst_session_id,
                "prefix_len": int(prefix_len),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        status, resp_raw = self._request(
            "POST",
            "/v1/session/fork",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        if status != 200:
            return False
        try:
            doc = json.loads(resp_raw.decode("utf-8"))
            return bool(doc.get("forked"))
        except Exception:
            return False

    def health(self) -> dict[str, Any]:
        status, raw = self._request("GET", "/v1/health")
        if status != 200:
            raise RuntimeError(f"Remote MLX /v1/health failed ({status}): {raw[:256]!r}")
        return json.loads(raw.decode("utf-8"))

    def init_stage(
        self,
        cfg: dict[str, Any],
        *,
        start_layer: int,
        end_layer: int,
        is_first: bool,
        is_last: bool,
        dtype: str = "bfloat16",
        bits: int | None = None,
        group_size: int = 64,
    ) -> dict[str, Any]:
        payload = json.dumps(
            {
                "config": cfg,
                "start_layer": int(start_layer),
                "end_layer": int(end_layer),
                "is_first": bool(is_first),
                "is_last": bool(is_last),
                "dtype": dtype,
                "bits": bits,
                "group_size": int(group_size),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        status, raw = self._request(
            "POST", "/v1/init_stage", body=payload, headers={"Content-Type": "application/json"}
        )
        if status != 200:
            raise RuntimeError(f"Remote MLX /v1/init_stage failed ({status}): {raw[:256]!r}")
        return json.loads(raw.decode("utf-8"))

    def load_layer(self, *, part: str, tensors: dict[str, mx.array], layer_idx: int | None = None) -> int:
        meta: dict[str, Any] = {"part": part}
        if layer_idx is not None:
            meta["layer_idx"] = int(layer_idx)
        payload = pack_mx_tensors(tensors, metadata=meta, compress=False)
        status, raw = self._request(
            "POST", "/v1/load_layer", body=payload, headers={"Content-Type": "application/octet-stream"}
        )
        if status != 200:
            raise RuntimeError(f"Remote MLX /v1/load_layer failed ({status}): {raw[:256]!r}")
        return len(payload)

    def finalize_stage(self) -> dict[str, Any]:
        status, raw = self._request(
            "POST", "/v1/finalize_stage", body=b"{}", headers={"Content-Type": "application/json"}
        )
        if status != 200:
            raise RuntimeError(f"Remote MLX /v1/finalize_stage failed ({status}): {raw[:256]!r}")
        return json.loads(raw.decode("utf-8"))

    def close(self) -> None:
        with self._lock:
            self._reset_conn()


def push_stage_from_local_model(
    remote_client: HttpMlxStageClient,
    model_path: str | Path,
    *,
    start_layer: int,
    end_layer: int,
    is_first: bool,
    is_last: bool,
    dtype: str = "bfloat16",
    bits: int | None = None,
    group_size: int = 64,
    verbose: bool = False,
) -> dict[str, Any]:
    """Stream ONLY Stage `[start_layer, end_layer)` weights from local disk straight into remote RAM (0 disk write)."""
    mpath = Path(model_path).resolve()
    cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
    dt_map = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}
    mx_dtype = dt_map[dtype]
    cfg_quant = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else None
    eff_bits = int(cfg_quant.get("bits", 4)) if (bits is None and cfg_quant is not None) else (int(bits) if bits is not None else None)
    eff_gs = int(cfg_quant.get("group_size", group_size)) if (bits is None and cfg_quant is not None) else int(group_size)

    t0 = time.perf_counter()
    remote_client.init_stage(
        cfg,
        start_layer=start_layer,
        end_layer=end_layer,
        is_first=is_first,
        is_last=is_last,
        dtype=dtype,
        bits=eff_bits,
        group_size=eff_gs,
    )
    reader = _SelectiveSafetensorsReader(mpath)
    total_wire_bytes = 0

    if is_first:
        emb = _load_embedding(reader, "model.embed_tokens", mx_dtype, bits=eff_bits, group_size=eff_gs, cfg_quant=cfg_quant)
        total_wire_bytes += remote_client.load_layer(part="embed", tensors=emb.export_tensors("model.embed_tokens"))
        del emb
        gc.collect()

    for idx in range(int(start_layer), int(end_layer)):
        layer = _MlxQwen2Layer(
            reader, idx, cfg, mx_dtype, bits=eff_bits, group_size=eff_gs, cfg_quant=cfg_quant
        )
        wire_len = remote_client.load_layer(part="layer", layer_idx=idx, tensors=layer.export_tensors())
        total_wire_bytes += wire_len
        del layer
        gc.collect()
        if verbose:
            print(f"[Zero-Disk Push] Layer {idx}/{end_layer - 1} -> {wire_len / (1024**2):.1f} MiB", flush=True)

    if is_last:
        norm_w = reader.load_mx("model.norm.weight", mx_dtype)
        tail_tensors: dict[str, mx.array] = {"model.norm.weight": norm_w}
        if reader.has_key("lm_head.weight"):
            head = _load_linear(reader, "lm_head", mx_dtype, bits=eff_bits, group_size=eff_gs, cfg_quant=cfg_quant)
            tail_tensors.update(head.export_tensors("lm_head"))
            del head
        elif not is_first:
            head = _load_linear(
                reader, "model.embed_tokens", mx_dtype, bits=eff_bits, group_size=eff_gs, cfg_quant=cfg_quant
            )
            tail_tensors.update(head.export_tensors("model.embed_tokens"))
            del head
        total_wire_bytes += remote_client.load_layer(part="tail", tensors=tail_tensors)
        del tail_tensors, norm_w
        gc.collect()

    fin = remote_client.finalize_stage()
    elapsed = time.perf_counter() - t0
    return {
        "total_wire_bytes": total_wire_bytes,
        "push_seconds": elapsed,
        "mb_per_sec": (total_wire_bytes / (1024**2)) / max(elapsed, 1e-9),
        "stage_stats": fin["stage"],
    }


class MlxPipelineRunner:
    """End-to-end pure-MLX multi-stage greedy & streaming runner with sampling pushdown & Shared-Prefix KV cache."""

    def __init__(
        self,
        stage_clients: list[Any],
        tokenizer: Any,
        *,
        max_prefix_sessions: int = 4,
        min_prefix_cache_tokens: int = 64,
    ) -> None:
        if not stage_clients:
            raise ValueError("MlxPipelineRunner requires at least one stage client")
        self.stage_clients = list(stage_clients)
        self.tokenizer = tokenizer
        self.max_prefix_sessions = max(0, int(max_prefix_sessions))
        self.min_prefix_cache_tokens = max(1, int(min_prefix_cache_tokens))
        self._prefix_lru: OrderedDict[str, list[int]] = OrderedDict()

    def clear_prefix_cache(self) -> None:
        """Release all pinned Shared-Prefix KV snapshots across all pipeline stages."""
        sids = list(self._prefix_lru.keys())
        self._prefix_lru.clear()
        for psid in sids:
            for client in self.stage_clients:
                try:
                    client.release(psid)
                except Exception:
                    pass

    def _run_step(
        self,
        session_id: str,
        *,
        input_ids: mx.array,
        past_len: int,
        greedy_pushdown: bool,
        temperature: float = 0.0,
    ) -> tuple[int, int, int]:
        hidden: mx.array | None = None
        last_res: dict[str, Any] = {}
        tx_bytes = 0
        rx_bytes = 0
        last_idx = len(self.stage_clients) - 1
        use_pushdown = bool(greedy_pushdown and float(temperature) <= 0.0)
        for idx, client in enumerate(self.stage_clients):
            is_last = idx == last_idx
            res = client.forward(
                session_id,
                input_ids=input_ids if idx == 0 else None,
                hidden_states=None if idx == 0 else hidden,
                past_len=past_len,
                last_token_only=is_last,
                greedy_token_only=(is_last and use_pushdown),
            )
            tx_bytes += int(res["wire_tx_bytes"])
            rx_bytes += int(res["wire_rx_bytes"])
            hidden = res["hidden_states"]
            last_res = res

        if last_res.get("next_token") is not None:
            next_tok = int(last_res["next_token"])
        elif last_res.get("logits") is not None:
            step_logits = last_res["logits"][:, -1, :]
            if float(temperature) > 0.0:
                tok_arr = mx.random.categorical(step_logits / float(temperature))
            else:
                tok_arr = mx.argmax(step_logits, axis=-1)
            mx.eval(tok_arr)
            next_tok = int(tok_arr.item())
        else:
            raise RuntimeError("Final MLX stage returned neither next_token nor logits (check is_last=True)")
        return next_tok, tx_bytes, rx_bytes

    def generate_stream(
        self,
        prompt_or_ids: str | list[int],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        greedy_pushdown: bool = True,
        stop_on_eos: bool = True,
        stop_sequences: list[str] | None = None,
        session_id: str | None = None,
        enable_prefix_cache: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield per-token streaming dicts safe for SSE / OpenAI chat completions."""
        if isinstance(prompt_or_ids, str):
            prompt_ids = [int(x) for x in self.tokenizer.encode(prompt_or_ids)]
        else:
            prompt_ids = [int(x) for x in prompt_or_ids]

        sid = session_id or f"mlx-pp-{secrets.token_hex(6)}"
        raw_eos = getattr(self.tokenizer, "eos_token_id", None)
        eos_set = (
            {int(x) for x in raw_eos}
            if isinstance(raw_eos, (list, tuple, set))
            else ({int(raw_eos)} if raw_eos is not None else set())
        )
        stops = [s for s in (stop_sequences or []) if s]
        gen_ids: list[int] = []
        prev_text = ""

        cached_prefix_len = 0
        prefill_past_len = 0
        prefill_ids = prompt_ids
        prefill_done = False

        if enable_prefix_cache and self.max_prefix_sessions > 0 and len(prompt_ids) > self.min_prefix_cache_tokens:
            best_sid = ""
            best_lcp = 0
            for psid, ptokens in self._prefix_lru.items():
                limit = min(len(ptokens), len(prompt_ids) - 1)
                lcp = 0
                while lcp < limit and ptokens[lcp] == prompt_ids[lcp]:
                    lcp += 1
                if lcp >= self.min_prefix_cache_tokens and lcp > best_lcp:
                    best_lcp = lcp
                    best_sid = psid
            if best_sid and best_lcp >= self.min_prefix_cache_tokens:
                fork_ok = True
                for client in self.stage_clients:
                    fork_fn = getattr(client, "fork_session", None)
                    if fork_fn is None or not fork_fn(best_sid, sid, best_lcp):
                        fork_ok = False
                        break
                if fork_ok:
                    cached_prefix_len = best_lcp
                    prefill_past_len = best_lcp
                    prefill_ids = prompt_ids[best_lcp:]
                    self._prefix_lru.move_to_end(best_sid)
                else:
                    for client in self.stage_clients:
                        try:
                            client.release(sid)
                        except Exception:
                            pass

        try:
            t_prefill0 = time.perf_counter()
            next_tok, tx0, rx0 = self._run_step(
                sid,
                input_ids=mx.array([prefill_ids], dtype=mx.int64),
                past_len=prefill_past_len,
                greedy_pushdown=greedy_pushdown,
                temperature=temperature,
            )
            prefill_done = True
            ttft_ms: float | None = (time.perf_counter() - t_prefill0) * 1000.0
            past_len = len(prompt_ids)
            cur_tx, cur_rx = tx0, rx0

            for step_idx in range(max_new_tokens):
                step_cached = cached_prefix_len if step_idx == 0 else 0
                if step_idx > 0:
                    next_tok, cur_tx, cur_rx = self._run_step(
                        sid,
                        input_ids=mx.array([[next_tok]], dtype=mx.int64),
                        past_len=past_len,
                        greedy_pushdown=greedy_pushdown,
                        temperature=temperature,
                    )
                    ttft_ms = None

                if stop_on_eos and next_tok in eos_set:
                    yield {
                        "token_id": next_tok,
                        "delta_text": "",
                        "step": step_idx,
                        "ttft_ms": ttft_ms,
                        "prefix_cached_tokens": step_cached,
                        "wire_tx_bytes": cur_tx,
                        "wire_rx_bytes": cur_rx,
                        "finish_reason": "stop",
                    }
                    return

                gen_ids.append(next_tok)
                past_len += 1
                cur_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True) if self.tokenizer is not None else ""

                hit_stop = False
                for sq in stops:
                    pos = cur_text.find(sq)
                    if pos != -1:
                        trimmed = cur_text[:pos]
                        delta = trimmed[len(prev_text) :]
                        yield {
                            "token_id": next_tok,
                            "delta_text": delta,
                            "step": step_idx,
                            "ttft_ms": ttft_ms,
                            "prefix_cached_tokens": step_cached,
                            "wire_tx_bytes": cur_tx,
                            "wire_rx_bytes": cur_rx,
                            "finish_reason": "stop",
                        }
                        hit_stop = True
                        break
                if hit_stop:
                    return

                # Hold back partial replacement char U+FFFD if multi-byte UTF-8 sequence spans tokens
                if "\ufffd" in cur_text[len(prev_text) :]:
                    delta = ""
                else:
                    delta = cur_text[len(prev_text) :]
                    prev_text = cur_text

                finish_reason = "length" if (step_idx + 1 >= max_new_tokens) else None
                yield {
                    "token_id": next_tok,
                    "delta_text": delta,
                    "step": step_idx,
                    "ttft_ms": ttft_ms,
                    "prefix_cached_tokens": step_cached,
                    "wire_tx_bytes": cur_tx,
                    "wire_rx_bytes": cur_rx,
                    "finish_reason": finish_reason,
                }
        finally:
            if (
                enable_prefix_cache
                and prefill_done
                and self.max_prefix_sessions > 0
                and len(prompt_ids) >= self.min_prefix_cache_tokens
            ):
                # Pin only the prompt KV slice if prefix isn't already covered near-completely
                already_pinned = any(
                    len(pt) == len(prompt_ids) and pt == prompt_ids for pt in self._prefix_lru.values()
                )
                if not already_pinned:
                    pin_sid = f"pfx-{secrets.token_hex(6)}"
                    pin_ok = True
                    for client in self.stage_clients:
                        fork_fn = getattr(client, "fork_session", None)
                        if fork_fn is None or not fork_fn(sid, pin_sid, len(prompt_ids)):
                            pin_ok = False
                            break
                    if pin_ok:
                        self._prefix_lru[pin_sid] = list(prompt_ids)
                        while len(self._prefix_lru) > self.max_prefix_sessions:
                            evict_sid, _ = self._prefix_lru.popitem(last=False)
                            for client in self.stage_clients:
                                try:
                                    client.release(evict_sid)
                                except Exception:
                                    pass
                    else:
                        for client in self.stage_clients:
                            try:
                                client.release(pin_sid)
                            except Exception:
                                pass
            for client in self.stage_clients:
                try:
                    client.release(sid)
                except Exception:
                    pass

    def generate_greedy(
        self,
        prompt_or_ids: str | list[int],
        *,
        max_new_tokens: int = 32,
        greedy_pushdown: bool = True,
        stop_on_eos: bool = True,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(prompt_or_ids, str):
            prompt_ids = [int(x) for x in self.tokenizer.encode(prompt_or_ids)]
        else:
            prompt_ids = [int(x) for x in prompt_or_ids]

        sid = session_id or f"mlx-pp-{secrets.token_hex(6)}"
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        wire_tx = 0
        wire_rx = 0
        gen_ids: list[int] = []

        t_total0 = time.perf_counter()
        try:
            t_prefill0 = time.perf_counter()
            next_tok, tx0, rx0 = self._run_step(
                sid,
                input_ids=mx.array([prompt_ids], dtype=mx.int64),
                past_len=0,
                greedy_pushdown=greedy_pushdown,
            )
            ttft_s = time.perf_counter() - t_prefill0
            wire_tx += tx0
            wire_rx += rx0
            gen_ids.append(next_tok)

            t_dec0 = time.perf_counter()
            past_len = len(prompt_ids)
            while len(gen_ids) < max_new_tokens:
                if stop_on_eos and eos_id is not None and next_tok == int(eos_id):
                    break
                next_tok, txi, rxi = self._run_step(
                    sid,
                    input_ids=mx.array([[next_tok]], dtype=mx.int64),
                    past_len=past_len,
                    greedy_pushdown=greedy_pushdown,
                )
                wire_tx += txi
                wire_rx += rxi
                gen_ids.append(next_tok)
                past_len += 1
            decode_s = time.perf_counter() - t_dec0
        finally:
            for client in self.stage_clients:
                try:
                    client.release(sid)
                except Exception:
                    pass

        total_s = time.perf_counter() - t_total0
        dec_steps = max(0, len(gen_ids) - 1)
        decode_tps = (dec_steps / decode_s) if decode_s > 0 and dec_steps > 0 else 0.0
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True) if self.tokenizer is not None else ""
        return {
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "output_ids": gen_ids,
            "output_text": text,
            "ttft_ms": ttft_s * 1000.0,
            "decode_seconds": decode_s,
            "decode_tokens_per_sec": decode_tps,
            "total_seconds": total_s,
            "wire_tx_bytes": wire_tx,
            "wire_rx_bytes": wire_rx,
            "wire_total_bytes": wire_tx + wire_rx,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-MLX Seam B Stage Worker for Qwen2/Qwen2.5/Qwen3")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8742)
    parser.add_argument("--zero-disk-standby", action="store_true", help="Start empty RAM standby awaiting /v1/init_stage + /v1/load_layer")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--start-layer", type=int, default=None)
    parser.add_argument("--end-layer", type=int, default=None)
    parser.add_argument("--is-first", action="store_true")
    parser.add_argument("--is-last", action="store_true")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--bits", type=int, default=None, choices=(4, 8))
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args(argv)

    stage: MlxShardedQwenStage | None = None
    if not args.zero_disk_standby:
        if not args.model_path or args.start_layer is None or args.end_layer is None:
            parser.error("--model-path, --start-layer, and --end-layer are required unless --zero-disk-standby is set")
        cfg = json.loads((Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
        is_first = bool(args.is_first or args.start_layer == 0)
        is_last = bool(args.is_last or args.end_layer == int(cfg["num_hidden_layers"]))
        stage = MlxShardedQwenStage(
            args.model_path,
            start_layer=args.start_layer,
            end_layer=args.end_layer,
            is_first=is_first,
            is_last=is_last,
            dtype=args.dtype,
            bits=args.bits,
            group_size=args.group_size,
        )

    server = _MlxStageHTTPServer((args.bind, int(args.port)), stage)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    if stage is None:
        print(f"[Seam B:MLX Zero-Disk Standby] Listening on {args.bind}:{args.port} (0 disk bytes)", flush=True)
    else:
        st = stage.stats()
        qtag = f", q={st['bits']}bit/gs{st['group_size']}" if st["bits"] else ""
        print(
            f"[Seam B:MLX] Listening on {args.bind}:{args.port} "
            f"(layers=[{args.start_layer},{args.end_layer}), device={st['device']}, "
            f"layer_mb={st['total_stage_layer_bytes']/(1024**2):.1f} MiB{qtag})",
            flush=True,
        )

    stop = False

    def _sig(_s, _f):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        while not stop:
            time.sleep(0.25)
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
