"""Tests for Seam A (LeasedTensorStore + HTTP Service/Client + Tensor Wire + Inventory/Placement)."""

from __future__ import annotations

from pathlib import Path
import time
import urllib.error

import pytest
import torch

from borrow_fed.inventory import load_fleet_inventory
from borrow_fed.leased_store import (
    DirectLeasedTensorClient,
    LeasedTensorClient,
    LeasedTensorService,
    LeasedTensorStore,
    LeaseStoreError,
)
from borrow_fed.placement import LinkProfile, decide_kv_action, plan_hybrid_pp
from borrow_fed.tensor_wire import (
    pack_kv_layers,
    pack_single_kv_layer,
    pack_tensors,
    unpack_kv_layers,
    unpack_single_kv_layer,
    unpack_tensors,
)


def test_tensor_wire_roundtrip_all_dtypes():
    tensors = {
        "fp16": torch.randn(2, 4, dtype=torch.float16),
        "bf16": torch.randn(3, 5, dtype=torch.bfloat16),
        "fp32": torch.randn(2, 2, dtype=torch.float32),
        "i64": torch.tensor([1, 2, 3, 4], dtype=torch.int64),
    }
    raw = pack_tensors(tensors, metadata={"stage": 0}, compress=True)
    restored, meta = unpack_tensors(raw)
    assert meta["stage"] == 0
    for k, orig in tensors.items():
        assert restored[k].dtype == orig.dtype
        assert restored[k].shape == orig.shape
        assert torch.equal(restored[k], orig)


def test_kv_wire_roundtrip():
    kv = [(torch.randn(1, 2, 8, 16, dtype=torch.float16), torch.randn(1, 2, 8, 16, dtype=torch.float16)) for _ in range(4)]
    raw = pack_kv_layers(kv, metadata={"session": "s1"}, compress=False)
    restored, meta = unpack_kv_layers(raw)
    assert meta["session"] == "s1"
    assert len(restored) == 4
    for (k0, v0), (k1, v1) in zip(kv, restored):
        assert torch.equal(k0, k1)
        assert torch.equal(v0, v1)


def test_leased_store_ram_lru_eviction_and_expiry(tmp_path: Path):
    store = LeasedTensorStore(
        tmp_path,
        ram_budget_bytes=128,
        disk_budget_bytes=4096,
        min_host_free_disk_bytes=1024,
    )
    lease = store.create_lease(owner="test", max_bytes=2048, ttl_seconds=60.0)
    lid, tok = lease["lease_id"], lease["token"]

    r1 = store.put_object(lid, tok, "kv_block", "b1", b"A" * 100)
    assert r1["tier"] == "ram"
    # Second 100-byte object forces b1 eviction from RAM LRU to disk
    r2 = store.put_object(lid, tok, "kv_block", "b2", b"B" * 100)
    assert r2["tier"] == "ram"

    b1_data, b1_meta = store.get_object(lid, tok, "kv_block", "b1")
    assert b1_data == b"A" * 100
    assert b1_meta["served_tier"] == "disk"

    # Tamper detection on disk
    short_lease = store.create_lease(owner="exp", max_bytes=1024, ttl_seconds=0.05)
    store.put_object(short_lease["lease_id"], short_lease["token"], "weight_shard", "L0", b"1234")
    time.sleep(0.08)
    with pytest.raises(LeaseStoreError) as exc:
        store.get_object(short_lease["lease_id"], short_lease["token"], "weight_shard", "L0")
    assert exc.value.code == "lease_expired"


def test_leased_direct_client_and_http_service(tmp_path: Path):
    store = LeasedTensorStore(
        tmp_path,
        ram_budget_bytes=1024,
        disk_budget_bytes=1024 * 1024,
        min_host_free_disk_bytes=1024,
    )
    direct = DirectLeasedTensorClient(store, simulated_bw_mbps=None, simulated_rtt_ms=0.0)
    direct.open_lease(owner="moss-direct", max_bytes=65536, ttl_seconds=60.0)
    payload = pack_tensors({"h": torch.arange(16, dtype=torch.float16)})
    res = direct.put("weight_shard", "layer-0", payload)
    assert res["size_bytes"] == len(payload)
    got, meta = direct.get("weight_shard", "layer-0")
    assert got == payload
    assert meta["tier"] == "ram"

    # Also test real HTTP loopback transport when OS sandbox permits socket binds
    try:
        svc = LeasedTensorService(store, host="127.0.0.1", port=0)
    except PermissionError:
        return
    url = svc.start()
    try:
        client = LeasedTensorClient(url, simulated_bw_mbps=None, simulated_rtt_ms=0.0)
        client.open_lease(owner="moss", max_bytes=65536, ttl_seconds=60.0)
        res = client.put("weight_shard", "layer-1", payload)
        assert res["size_bytes"] == len(payload)

        got, meta = client.get("weight_shard", "layer-1")
        assert got == payload

        # Wrong token should be rejected with 403
        bad_client = LeasedTensorClient(url)
        bad_client.lease_id = client.lease_id
        bad_client.token = "wrong-token"
        with pytest.raises(urllib.error.HTTPError) as herr:
            bad_client.get("weight_shard", "layer-1")
        assert herr.value.code == 403
        client.close()
        bad_client.close()
    except PermissionError:
        pytest.skip("Loopback TCP connect blocked by sandbox; DirectLeasedTensorClient verified")
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, PermissionError):
            pytest.skip("Loopback TCP connect blocked by sandbox; DirectLeasedTensorClient verified")
        raise
    finally:
        svc.close()


def test_int8_kv_wire_and_single_layer_roundtrip():
    kv = [(torch.randn(1, 2, 32, 64, dtype=torch.float16), torch.randn(1, 2, 32, 64, dtype=torch.float16)) for _ in range(4)]
    fp16_raw = pack_kv_layers(kv, metadata={"mode": "fp16"}, compress=False, quantize_int8=False)
    int8_raw = pack_kv_layers(kv, metadata={"mode": "int8"}, compress=False, quantize_int8=True)
    assert len(int8_raw) < 0.60 * len(fp16_raw)

    restored, meta = unpack_kv_layers(int8_raw, target_dtype=torch.float16)
    assert meta["quantized_int8"] is True
    assert len(restored) == 4
    for (k0, v0), (k1, v1) in zip(kv, restored):
        assert k1.dtype == torch.float16
        assert (k0.float() - k1.float()).abs().max().item() < 0.05
        assert (v0.float() - v1.float()).abs().max().item() < 0.05

    # Single-layer FP16 exact + INT8 accurate
    k0, v0 = kv[2]
    layer_fp16 = pack_single_kv_layer(2, k0, v0, quantize_int8=False)
    idx_f, (kf, vf), meta_f = unpack_single_kv_layer(layer_fp16, target_dtype=torch.float16)
    assert idx_f == 2 and meta_f["quantized_int8"] is False
    assert torch.equal(k0, kf) and torch.equal(v0, vf)

    layer_int8 = pack_single_kv_layer(2, k0, v0, quantize_int8=True)
    idx_q, (kq, vq), meta_q = unpack_single_kv_layer(layer_int8, target_dtype=torch.float16)
    assert idx_q == 2 and meta_q["quantized_int8"] is True
    assert len(layer_int8) < 0.60 * len(layer_fp16)
    assert (k0.float() - kq.float()).abs().max().item() < 0.05
    assert (v0.float() - vq.float()).abs().max().item() < 0.05


def test_inventory_and_hybrid_placement():
    fleet = load_fleet_inventory()
    assert "moss" in fleet and "air" in fleet
    # Air disk reserve must strictly guard its ~10 GiB free space
    assert fleet["air"].disk_reserve_bytes >= 6 * 1024**3

    allocs = plan_hybrid_pp(
        total_layers=24,
        layer_bytes=200 * 1024**2,
        nodes=[fleet["moss"], fleet["air"]],
        overhead_bytes_per_node=512 * 1024**2,
    )
    assert len(allocs) == 2
    assert allocs[0].start_layer == 0
    assert allocs[0].end_layer == allocs[1].start_layer
    assert allocs[1].end_layer == 24

    # Under fast LAN and long context, remote KV borrow should beat recompute
    dec = decide_kv_action(
        kv_bytes=16 * 1024**2,
        prefix_tokens=4096,
        link=LinkProfile(bandwidth_mbps=1000.0, rtt_ms=1.0),
        local_disk_admitted=False,
        remote_disk_admitted=True,
    )
    assert dec.policy == "remote_lease_borrow"
