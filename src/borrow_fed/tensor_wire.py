"""Fast, zero-pickle binary serialization for PyTorch tensors and KV caches.

Supports exact FP16/BF16/FP32/INT8 wire encoding plus optional zlib compression
for low-bandwidth links (Wi-Fi / Tailscale) and SHA-256 integrity verification.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any
import zlib

import numpy as np
import torch


_MAGIC = b"BFTW01\x00\x00"  # Borrow Federated Tensor Wire v1 (8 bytes)

_TORCH_TO_NAME = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int8: "int8",
    torch.int64: "int64",
    torch.uint8: "uint8",
}

_NAME_TO_TORCH = {v: k for k, v in _TORCH_TO_NAME.items()}


def _tensor_to_raw_bytes(t: torch.Tensor) -> tuple[str, list[int], bytes]:
    cpu_t = t.detach().contiguous().cpu()
    dtype_name = _TORCH_TO_NAME.get(cpu_t.dtype)
    if dtype_name is None:
        cpu_t = cpu_t.to(torch.float32)
        dtype_name = "float32"
    # bfloat16 has no native numpy dtype; view as uint16 for zero-loss raw copy
    if cpu_t.dtype == torch.bfloat16:
        raw = cpu_t.view(torch.uint16).numpy().tobytes()
    else:
        raw = cpu_t.numpy().tobytes()
    return dtype_name, list(cpu_t.shape), raw


def _raw_bytes_to_tensor(dtype_name: str, shape: list[int], raw: bytes, device: str | torch.device = "cpu") -> torch.Tensor:
    dtype = _NAME_TO_TORCH[dtype_name]
    if dtype == torch.bfloat16:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        t = torch.from_numpy(arr).view(torch.bfloat16).reshape(shape)
    else:
        np_dtype = {
            "float16": np.float16,
            "float32": np.float32,
            "int8": np.int8,
            "int64": np.int64,
            "uint8": np.uint8,
        }[dtype_name]
        arr = np.frombuffer(raw, dtype=np_dtype).copy()
        t = torch.from_numpy(arr).reshape(shape)
    return t.to(device)


def pack_tensors(
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, Any] | None = None,
    compress: bool = False,
) -> bytes:
    """Serialize a dict of named tensors into a self-describing binary payload."""
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        dtype_name, shape, raw = _tensor_to_raw_bytes(tensors[name])
        entries.append(
            {
                "name": name,
                "dtype": dtype_name,
                "shape": shape,
                "offset": offset,
                "nbytes": len(raw),
            }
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
    return _MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + body


def unpack_tensors(
    payload: bytes,
    *,
    device: str | torch.device = "cpu",
    verify_sha256: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Deserialize binary payload back into named tensors + metadata."""
    if len(payload) < 12 or payload[:8] != _MAGIC:
        raise ValueError("Invalid Borrow Federated Tensor Wire magic")
    header_len = struct.unpack("<I", payload[8:12])[0]
    header_end = 12 + header_len
    if header_end > len(payload):
        raise ValueError("Truncated tensor wire header")
    header = json.loads(payload[12:header_end].decode("utf-8"))
    body = payload[header_end:]

    if verify_sha256:
        actual = hashlib.sha256(body).hexdigest()
        if actual != header["body_sha256"]:
            raise ValueError("Tensor wire payload SHA-256 mismatch")

    if header.get("compressed"):
        body = zlib.decompress(body)

    out: dict[str, torch.Tensor] = {}
    for entry in header["tensors"]:
        start = int(entry["offset"])
        end = start + int(entry["nbytes"])
        out[entry["name"]] = _raw_bytes_to_tensor(
            entry["dtype"], entry["shape"], body[start:end], device=device
        )
    return out, dict(header.get("metadata") or {})


def quantize_tensor_int8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-last-dim INT8 quantization: returns `(q_int8, scale_fp16)`."""
    t_f = t.detach().float()
    scale = (t_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    q = torch.clamp(torch.round(t_f / scale), -127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_tensor_int8(
    q: torch.Tensor,
    scale: torch.Tensor,
    target_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reconstruct floating tensor from symmetric per-last-dim INT8 `(q_int8, scale)`."""
    out = q.to(torch.float32) * scale.to(torch.float32)
    return out.to(target_dtype) if target_dtype is not None else out.to(torch.float16)


def pack_kv_layers(
    kv_layers: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    metadata: dict[str, Any] | None = None,
    wire_dtype: torch.dtype | None = None,
    compress: bool = False,
    quantize_int8: bool = False,
) -> bytes:
    """Serialize per-layer (key, value) cache tuples (FP16/BF16/FP32 or symmetric INT8)."""
    tensors: dict[str, torch.Tensor] = {}
    if quantize_int8:
        for idx, (k, v) in enumerate(kv_layers):
            kq, ks = quantize_tensor_int8(k)
            vq, vs = quantize_tensor_int8(v)
            tensors[f"k.{idx}"] = kq
            tensors[f"k_scale.{idx}"] = ks
            tensors[f"v.{idx}"] = vq
            tensors[f"v_scale.{idx}"] = vs
    else:
        for idx, (k, v) in enumerate(kv_layers):
            tensors[f"k.{idx}"] = k.to(wire_dtype) if wire_dtype is not None else k
            tensors[f"v.{idx}"] = v.to(wire_dtype) if wire_dtype is not None else v
    meta = dict(metadata or {})
    meta["num_layers"] = len(kv_layers)
    if quantize_int8:
        meta["quantized_int8"] = True
    return pack_tensors(tensors, metadata=meta, compress=compress)


def unpack_kv_layers(
    payload: bytes,
    *,
    device: str | torch.device = "cpu",
    target_dtype: torch.dtype | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    tensors, meta = unpack_tensors(payload, device=device)
    num_layers = int(meta["num_layers"])
    is_int8 = bool(meta.get("quantized_int8", False))
    layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx in range(num_layers):
        if is_int8:
            k = dequantize_tensor_int8(tensors[f"k.{idx}"], tensors[f"k_scale.{idx}"], target_dtype)
            v = dequantize_tensor_int8(tensors[f"v.{idx}"], tensors[f"v_scale.{idx}"], target_dtype)
        else:
            k = tensors[f"k.{idx}"]
            v = tensors[f"v.{idx}"]
            if target_dtype is not None:
                k = k.to(target_dtype)
                v = v.to(target_dtype)
        layers.append((k, v))
    return layers, meta


def pack_single_kv_layer(
    layer_idx: int,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    metadata: dict[str, Any] | None = None,
    wire_dtype: torch.dtype | None = None,
    compress: bool = False,
    quantize_int8: bool = False,
) -> bytes:
    """Serialize one layer's `(k, v)` cache tuple for layer-wise async streaming handoff."""
    tensors: dict[str, torch.Tensor] = {}
    if quantize_int8:
        kq, ks = quantize_tensor_int8(k)
        vq, vs = quantize_tensor_int8(v)
        tensors["k"] = kq
        tensors["k_scale"] = ks
        tensors["v"] = vq
        tensors["v_scale"] = vs
    else:
        tensors["k"] = k.to(wire_dtype) if wire_dtype is not None else k
        tensors["v"] = v.to(wire_dtype) if wire_dtype is not None else v
    meta = dict(metadata or {})
    meta["layer_idx"] = int(layer_idx)
    meta["quantized_int8"] = bool(quantize_int8)
    return pack_tensors(tensors, metadata=meta, compress=compress)


def unpack_single_kv_layer(
    payload: bytes,
    *,
    device: str | torch.device = "cpu",
    target_dtype: torch.dtype | None = None,
) -> tuple[int, tuple[torch.Tensor, torch.Tensor], dict[str, Any]]:
    """Deserialize one layer's streamed KV cache payload back into `(layer_idx, (k, v), meta)`."""
    tensors, meta = unpack_tensors(payload, device=device)
    is_int8 = bool(meta.get("quantized_int8", False))
    if is_int8:
        k = dequantize_tensor_int8(tensors["k"], tensors["k_scale"], target_dtype)
        v = dequantize_tensor_int8(tensors["v"], tensors["v_scale"], target_dtype)
    else:
        k = tensors["k"]
        v = tensors["v"]
        if target_dtype is not None:
            k = k.to(target_dtype)
            v = v.to(target_dtype)
    return int(meta["layer_idx"]), (k, v), meta
