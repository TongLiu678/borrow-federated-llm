"""Seam A: Cross-OS Network-Capable Leased Tensor Store.

Extends the Borrow Storage fixed-deadline lease semantics (RAM LRU + disk tier +
SHA-256 content addressing + expiry reaper) from loopback-only prefix caching to
a LAN/.local-capable store supporting both:
  - `kv_block`: dynamically evicted KV caches under memory pressure
  - `weight_shard`: cold transformer layer / MoE expert shards for async prefetch

Includes a host disk-headroom guard (protecting low-free-space hosts like MacBook Air)
and an optional bandwidth/RTT shaper for deterministic local phase-transition sweeps.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
from typing import Any
import urllib.error
import urllib.parse


_LEASE_ROUTE = re.compile(r"^/v1/leases$")
_OBJECT_ROUTE = re.compile(
    r"^/v1/leases/(lease-[0-9a-f]{24})/objects/(kv_block|weight_shard)/([A-Za-z0-9_.:-]{1,128})$"
)
_HEALTH_ROUTE = re.compile(r"^/v1/health$")


class LeaseStoreError(RuntimeError):
    def __init__(self, status: int, code: str, message: str = ""):
        super().__init__(message or code)
        self.status = status
        self.code = code


@dataclass
class _LeaseRecord:
    lease_id: str
    token: str
    owner: str
    max_bytes: int
    expires_at: float
    used_bytes: int = 0


@dataclass
class _ObjectMeta:
    lease_id: str
    kind: str
    key: str
    sha256: str
    size_bytes: int
    tier: str  # "ram" or "disk"
    disk_path: Path | None
    created_at: float


class LeasedTensorStore:
    """Thread-safe RAM LRU + Disk backed content-verified leased object store."""

    def __init__(
        self,
        root_dir: Path,
        *,
        ram_budget_bytes: int = 256 * 1024**2,
        disk_budget_bytes: int = 2 * 1024**3,
        min_host_free_disk_bytes: int = 2 * 1024**3,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.ram_budget_bytes = int(ram_budget_bytes)
        self.disk_budget_bytes = int(disk_budget_bytes)
        self.min_host_free_disk_bytes = int(min_host_free_disk_bytes)

        self._lock = threading.RLock()
        self._leases: dict[str, _LeaseRecord] = {}
        self._objects: dict[tuple[str, str, str], _ObjectMeta] = {}
        self._ram_lru: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()
        self._ram_used_bytes = 0
        self._disk_used_bytes = 0
        self._stats = {
            "puts": 0,
            "gets": 0,
            "ram_hits": 0,
            "disk_hits": 0,
            "evictions_to_disk": 0,
            "reaped_leases": 0,
            "bytes_written": 0,
            "bytes_read": 0,
        }

    def create_lease(self, *, owner: str, max_bytes: int, ttl_seconds: float = 3600.0) -> dict[str, Any]:
        if max_bytes <= 0 or ttl_seconds <= 0:
            raise LeaseStoreError(400, "invalid_lease_spec")
        with self._lock:
            self.reap_expired()
            lease_id = "lease-" + secrets.token_hex(12)
            token = secrets.token_urlsafe(24)
            expires_at = time.time() + float(ttl_seconds)
            self._leases[lease_id] = _LeaseRecord(
                lease_id=lease_id,
                token=token,
                owner=owner,
                max_bytes=int(max_bytes),
                expires_at=expires_at,
            )
            return {
                "lease_id": lease_id,
                "token": token,
                "owner": owner,
                "max_bytes": int(max_bytes),
                "expires_at": expires_at,
            }

    def _auth_lease(self, lease_id: str, token: str) -> _LeaseRecord:
        rec = self._leases.get(lease_id)
        if rec is None:
            raise LeaseStoreError(404, "lease_not_found")
        if time.time() >= rec.expires_at:
            self._drop_lease_locked(lease_id)
            raise LeaseStoreError(410, "lease_expired")
        if not secrets.compare_digest(rec.token, token):
            raise LeaseStoreError(403, "invalid_lease_token")
        return rec

    def _evict_ram_for(self, needed_bytes: int) -> None:
        while self._ram_lru and (self._ram_used_bytes + needed_bytes > self.ram_budget_bytes):
            full_key, blob = self._ram_lru.popitem(last=False)
            self._ram_used_bytes -= len(blob)
            meta = self._objects.get(full_key)
            if meta is None:
                continue
            if meta.disk_path is None:
                disk_path = self._write_disk_locked(full_key, blob)
                meta.disk_path = disk_path
                self._disk_used_bytes += len(blob)
            meta.tier = "disk"
            self._stats["evictions_to_disk"] += 1

    def _write_disk_locked(self, full_key: tuple[str, str, str], data: bytes) -> Path:
        free_now = shutil.disk_usage(str(self.root_dir)).free
        if free_now - len(data) < self.min_host_free_disk_bytes:
            raise LeaseStoreError(507, "host_disk_headroom_guard")
        if self._disk_used_bytes + len(data) > self.disk_budget_bytes:
            raise LeaseStoreError(507, "store_disk_budget_exceeded")
        lease_id, kind, key = full_key
        safe_name = hashlib.sha256(f"{lease_id}:{kind}:{key}".encode("utf-8")).hexdigest()
        subdir = self.root_dir / lease_id
        subdir.mkdir(parents=True, exist_ok=True)
        path = subdir / f"{kind}-{safe_name}.bin"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        return path

    def put_object(
        self,
        lease_id: str,
        token: str,
        kind: str,
        key: str,
        data: bytes,
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        actual_sha = hashlib.sha256(data).hexdigest()
        if expected_sha256 and actual_sha != expected_sha256:
            raise LeaseStoreError(400, "sha256_mismatch")

        with self._lock:
            rec = self._auth_lease(lease_id, token)
            full_key = (lease_id, kind, key)
            old = self._objects.get(full_key)
            delta = len(data) - (old.size_bytes if old else 0)
            if rec.used_bytes + delta > rec.max_bytes:
                raise LeaseStoreError(507, "lease_quota_exceeded")

            if old is not None:
                self._remove_object_locked(full_key)

            tier = "ram"
            disk_path: Path | None = None
            if len(data) <= self.ram_budget_bytes:
                self._evict_ram_for(len(data))
                self._ram_lru[full_key] = data
                self._ram_used_bytes += len(data)
            else:
                disk_path = self._write_disk_locked(full_key, data)
                self._disk_used_bytes += len(data)
                tier = "disk"

            meta = _ObjectMeta(
                lease_id=lease_id,
                kind=kind,
                key=key,
                sha256=actual_sha,
                size_bytes=len(data),
                tier=tier,
                disk_path=disk_path,
                created_at=time.time(),
            )
            self._objects[full_key] = meta
            rec.used_bytes += len(data)
            self._stats["puts"] += 1
            self._stats["bytes_written"] += len(data)
            return {
                "lease_id": lease_id,
                "kind": kind,
                "key": key,
                "sha256": actual_sha,
                "size_bytes": len(data),
                "tier": tier,
            }

    def get_object(self, lease_id: str, token: str, kind: str, key: str) -> tuple[bytes, dict[str, Any]]:
        with self._lock:
            self._auth_lease(lease_id, token)
            full_key = (lease_id, kind, key)
            meta = self._objects.get(full_key)
            if meta is None:
                raise LeaseStoreError(404, "object_not_found")

            if full_key in self._ram_lru:
                data = self._ram_lru[full_key]
                self._ram_lru.move_to_end(full_key)
                self._stats["ram_hits"] += 1
                served_tier = "ram"
            else:
                if meta.disk_path is None or not meta.disk_path.is_file():
                    raise LeaseStoreError(500, "backing_file_missing")
                data = meta.disk_path.read_bytes()
                if hashlib.sha256(data).hexdigest() != meta.sha256:
                    raise LeaseStoreError(500, "backing_file_corrupted")
                self._stats["disk_hits"] += 1
                served_tier = "disk"
                # Promote hot read back into RAM if it fits
                if len(data) <= self.ram_budget_bytes:
                    self._evict_ram_for(len(data))
                    self._ram_lru[full_key] = data
                    self._ram_used_bytes += len(data)
                    meta.tier = "ram"

            self._stats["gets"] += 1
            self._stats["bytes_read"] += len(data)
            return data, {
                "sha256": meta.sha256,
                "size_bytes": meta.size_bytes,
                "served_tier": served_tier,
            }

    def delete_object(self, lease_id: str, token: str, kind: str, key: str) -> None:
        with self._lock:
            self._auth_lease(lease_id, token)
            self._remove_object_locked((lease_id, kind, key))

    def _remove_object_locked(self, full_key: tuple[str, str, str]) -> None:
        meta = self._objects.pop(full_key, None)
        if meta is None:
            return
        blob = self._ram_lru.pop(full_key, None)
        if blob is not None:
            self._ram_used_bytes -= len(blob)
        if meta.disk_path is not None and meta.disk_path.exists():
            meta.disk_path.unlink(missing_ok=True)
            self._disk_used_bytes = max(0, self._disk_used_bytes - meta.size_bytes)
        rec = self._leases.get(meta.lease_id)
        if rec is not None:
            rec.used_bytes = max(0, rec.used_bytes - meta.size_bytes)

    def _drop_lease_locked(self, lease_id: str) -> None:
        self._leases.pop(lease_id, None)
        keys = [k for k in self._objects.keys() if k[0] == lease_id]
        for full_key in keys:
            self._remove_object_locked(full_key)
        lease_dir = self.root_dir / lease_id
        if lease_dir.is_dir():
            shutil.rmtree(lease_dir, ignore_errors=True)
        self._stats["reaped_leases"] += 1

    def reap_expired(self) -> int:
        now = time.time()
        reaped = 0
        with self._lock:
            expired = [lid for lid, rec in self._leases.items() if now >= rec.expires_at]
            for lid in expired:
                self._drop_lease_locked(lid)
                reaped += 1
        return reaped

    def health(self) -> dict[str, Any]:
        with self._lock:
            self.reap_expired()
            return {
                "status": "ok",
                "active_leases": len(self._leases),
                "object_count": len(self._objects),
                "ram_used_bytes": self._ram_used_bytes,
                "ram_budget_bytes": self.ram_budget_bytes,
                "disk_used_bytes": self._disk_used_bytes,
                "disk_budget_bytes": self.disk_budget_bytes,
                "host_free_disk_bytes": shutil.disk_usage(str(self.root_dir)).free,
                "min_host_free_disk_bytes": self.min_host_free_disk_bytes,
                "stats": dict(self._stats),
            }


class _StoreHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], store: LeasedTensorStore):
        self.store = store
        super().__init__(addr, _StoreHandler)


class _StoreHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet by default

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bearer_token(self) -> str:
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[7:].strip()
        return ""

    def do_GET(self) -> None:
        try:
            if _HEALTH_ROUTE.match(self.path):
                self._send_json(200, self.server.store.health())
                return
            m = _OBJECT_ROUTE.match(self.path)
            if not m:
                self._send_json(404, {"error": "not_found"})
                return
            lease_id, kind, key = m.groups()
            data, meta = self.server.store.get_object(lease_id, self._bearer_token(), kind, key)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Borrow-SHA256", meta["sha256"])
            self.send_header("X-Borrow-Tier", meta["served_tier"])
            self.end_headers()
            self.wfile.write(data)
        except LeaseStoreError as exc:
            self._send_json(exc.status, {"error": exc.code})
        except Exception as exc:
            self._send_json(500, {"error": "internal_error", "detail": str(exc)})

    def do_POST(self) -> None:
        try:
            if not _LEASE_ROUTE.match(self.path):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            res = self.server.store.create_lease(
                owner=str(body.get("owner", "client")),
                max_bytes=int(body["max_bytes"]),
                ttl_seconds=float(body.get("ttl_seconds", 3600.0)),
            )
            self._send_json(201, res)
        except LeaseStoreError as exc:
            self._send_json(exc.status, {"error": exc.code})
        except Exception as exc:
            self._send_json(400, {"error": "bad_request", "detail": str(exc)})

    def do_PUT(self) -> None:
        try:
            m = _OBJECT_ROUTE.match(self.path)
            if not m:
                self._send_json(404, {"error": "not_found"})
                return
            lease_id, kind, key = m.groups()
            length = int(self.headers.get("Content-Length", "0"))
            data = self.rfile.read(length)
            expected_sha = self.headers.get("X-Borrow-SHA256")
            res = self.server.store.put_object(
                lease_id, self._bearer_token(), kind, key, data, expected_sha256=expected_sha
            )
            self._send_json(200, res)
        except LeaseStoreError as exc:
            self._send_json(exc.status, {"error": exc.code})
        except Exception as exc:
            self._send_json(500, {"error": "internal_error", "detail": str(exc)})

    def do_DELETE(self) -> None:
        try:
            m = _OBJECT_ROUTE.match(self.path)
            if not m:
                self._send_json(404, {"error": "not_found"})
                return
            lease_id, kind, key = m.groups()
            self.server.store.delete_object(lease_id, self._bearer_token(), kind, key)
            self._send_json(200, {"deleted": True})
        except LeaseStoreError as exc:
            self._send_json(exc.status, {"error": exc.code})


class LeasedTensorService:
    """Managed HTTP daemon wrapper for LeasedTensorStore (supports loopback or LAN 0.0.0.0)."""

    def __init__(self, store: LeasedTensorStore, host: str = "127.0.0.1", port: int = 0) -> None:
        self.store = store
        self.server = _StoreHTTPServer((host, int(port)), store)
        bound_host, bound_port = self.server.server_address
        self.host = bound_host
        self.port = bound_port
        self.base_url = f"http://{'127.0.0.1' if bound_host == '0.0.0.0' else bound_host}:{bound_port}"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reaper: threading.Thread | None = None

    def start(self) -> str:
        self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        self._reaper = threading.Thread(target=self._reap_loop, daemon=True)
        self._reaper.start()
        return self.base_url

    def _reap_loop(self) -> None:
        while not self._stop.wait(1.0):
            self.store.reap_expired()

    def close(self) -> None:
        self._stop.set()
        self.server.shutdown()
        self.server.server_close()


class LeasedTensorClient:
    """Persistent HTTP/1.1 Keep-Alive client for Seam A with optional LAN/RTT shaping."""

    def __init__(
        self,
        base_url: str,
        *,
        simulated_bw_mbps: float | None = None,
        simulated_rtt_ms: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"LeasedTensorClient expects http://host[:port], got {base_url!r}")
        self._host = parsed.hostname
        self._port = int(parsed.port or 80)
        self._base_path = parsed.path.rstrip("/")
        self.simulated_bw_mbps = simulated_bw_mbps
        self.simulated_rtt_ms = float(simulated_rtt_ms)
        self.timeout = float(timeout)
        self.lease_id: str | None = None
        self.token: str | None = None
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._conns: list[http.client.HTTPConnection] = []

    def _get_conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)
            self._local.conn = conn
            with self._conn_lock:
                self._conns.append(conn)
        return conn

    def _drop_thread_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def close(self) -> None:
        with self._conn_lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        self._local.conn = None

    def _request(
        self,
        method: str,
        rel_path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        path = f"{self._base_path}{rel_path}"
        hdrs = {"Connection": "keep-alive"}
        if headers:
            hdrs.update(headers)
        if body is not None:
            hdrs["Content-Length"] = str(len(body))

        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request(method, path, body=body, headers=hdrs)
                resp = conn.getresponse()
                resp_body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                if resp_headers.get("connection", "").lower() == "close":
                    self._drop_thread_conn()
                if resp.status >= 400:
                    raise urllib.error.HTTPError(
                        url=f"{self.base_url}{rel_path}",
                        code=resp.status,
                        msg=resp.reason,
                        hdrs=resp.headers,
                        fp=io.BytesIO(resp_body),
                    )
                return resp.status, resp_headers, resp_body
            except urllib.error.HTTPError:
                raise
            except PermissionError:
                self._drop_thread_conn()
                raise
            except (OSError, http.client.HTTPException) as exc:
                last_exc = exc
                self._drop_thread_conn()
                if attempt == 0:
                    continue
        raise RuntimeError(f"Seam A HTTP request {method} {path} failed: {last_exc}") from last_exc

    def _shape_link(self, nbytes: int) -> None:
        delay = self.simulated_rtt_ms / 1000.0
        if self.simulated_bw_mbps is not None and self.simulated_bw_mbps > 0:
            delay += (nbytes * 8.0) / (self.simulated_bw_mbps * 1_000_000.0)
        if delay > 0:
            time.sleep(delay)

    def open_lease(self, *, owner: str = "worker", max_bytes: int = 1 * 1024**3, ttl_seconds: float = 3600.0) -> dict[str, Any]:
        payload = json.dumps({"owner": owner, "max_bytes": max_bytes, "ttl_seconds": ttl_seconds}).encode("utf-8")
        _, _, raw = self._request(
            "POST",
            "/v1/leases",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        res = json.loads(raw.decode("utf-8"))
        self.lease_id = res["lease_id"]
        self.token = res["token"]
        return res

    def put(self, kind: str, key: str, data: bytes) -> dict[str, Any]:
        if not self.lease_id or not self.token:
            raise RuntimeError("Lease not opened")
        self._shape_link(len(data))
        sha = hashlib.sha256(data).hexdigest()
        _, _, raw = self._request(
            "PUT",
            f"/v1/leases/{self.lease_id}/objects/{kind}/{key}",
            body=data,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/octet-stream",
                "X-Borrow-SHA256": sha,
            },
        )
        return json.loads(raw.decode("utf-8"))

    def get(self, kind: str, key: str) -> tuple[bytes, dict[str, str]]:
        if not self.lease_id or not self.token:
            raise RuntimeError("Lease not opened")
        _, hdrs, data = self._request(
            "GET",
            f"/v1/leases/{self.lease_id}/objects/{kind}/{key}",
            headers={"Authorization": f"Bearer {self.token}"},
        )
        expected_sha = hdrs.get("x-borrow-sha256", "")
        tier = hdrs.get("x-borrow-tier", "unknown")
        self._shape_link(len(data))
        if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
            raise ValueError("Client-side SHA-256 verification failed")
        return data, {"sha256": expected_sha, "tier": tier}

    def delete(self, kind: str, key: str) -> None:
        if not self.lease_id or not self.token:
            return
        self._request(
            "DELETE",
            f"/v1/leases/{self.lease_id}/objects/{kind}/{key}",
            headers={"Authorization": f"Bearer {self.token}"},
        )

    def health(self) -> dict[str, Any]:
        _, _, raw = self._request("GET", "/v1/health")
        return json.loads(raw.decode("utf-8"))


class DirectLeasedTensorClient:
    """In-process client speaking the exact LeasedTensorClient interface.

    Useful for sandboxed unit tests and deterministic bandwidth/RTT sweeps without
    binding a TCP socket, while exercising the exact same LeaseEngine, RAM LRU,
    disk spill, and SHA-256 verification path.
    """

    def __init__(
        self,
        store: LeasedTensorStore,
        *,
        simulated_bw_mbps: float | None = None,
        simulated_rtt_ms: float = 0.0,
    ) -> None:
        self.store = store
        self.simulated_bw_mbps = simulated_bw_mbps
        self.simulated_rtt_ms = float(simulated_rtt_ms)
        self.lease_id: str | None = None
        self.token: str | None = None

    def _shape_link(self, nbytes: int) -> None:
        delay = self.simulated_rtt_ms / 1000.0
        if self.simulated_bw_mbps is not None and self.simulated_bw_mbps > 0:
            delay += (nbytes * 8.0) / (self.simulated_bw_mbps * 1_000_000.0)
        if delay > 0:
            time.sleep(delay)

    def open_lease(self, *, owner: str = "worker", max_bytes: int = 1 * 1024**3, ttl_seconds: float = 3600.0) -> dict[str, Any]:
        res = self.store.create_lease(owner=owner, max_bytes=max_bytes, ttl_seconds=ttl_seconds)
        self.lease_id = res["lease_id"]
        self.token = res["token"]
        return res

    def put(self, kind: str, key: str, data: bytes) -> dict[str, Any]:
        if not self.lease_id or not self.token:
            raise RuntimeError("Lease not opened")
        self._shape_link(len(data))
        sha = hashlib.sha256(data).hexdigest()
        return self.store.put_object(self.lease_id, self.token, kind, key, data, expected_sha256=sha)

    def get(self, kind: str, key: str) -> tuple[bytes, dict[str, str]]:
        if not self.lease_id or not self.token:
            raise RuntimeError("Lease not opened")
        data, meta = self.store.get_object(self.lease_id, self.token, kind, key)
        self._shape_link(len(data))
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError("Client-side SHA-256 verification failed")
        return data, {"sha256": meta["sha256"], "tier": meta["served_tier"]}

    def delete(self, kind: str, key: str) -> None:
        if not self.lease_id or not self.token:
            return
        self.store.delete_object(self.lease_id, self.token, kind, key)

    def health(self) -> dict[str, Any]:
        return self.store.health()

