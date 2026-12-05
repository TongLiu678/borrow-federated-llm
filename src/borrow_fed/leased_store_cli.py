"""Standalone CLI daemon for Seam A (LeasedTensorService) on loopback or LAN/.local."""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys
import time

from .leased_store import LeasedTensorService, LeasedTensorStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Borrow Federated Leased Tensor Store (Seam A)")
    parser.add_argument("--bind", default="127.0.0.1", help="Bind host (e.g. 127.0.0.1 or 0.0.0.0 for .local LAN)")
    parser.add_argument("--port", type=int, default=8740, help="Bind port")
    parser.add_argument("--root", type=Path, default=Path("/tmp/borrow-fed-store"), help="Backing store directory")
    parser.add_argument("--ram-budget-mb", type=int, default=512, help="RAM LRU budget in MiB")
    parser.add_argument("--disk-budget-mb", type=int, default=2048, help="Disk spill budget in MiB")
    parser.add_argument("--min-free-disk-gb", type=float, default=4.0, help="Host free-disk safety floor in GiB")
    args = parser.parse_args(argv)

    store = LeasedTensorStore(
        args.root,
        ram_budget_bytes=args.ram_budget_mb * 1024**2,
        disk_budget_bytes=args.disk_budget_mb * 1024**2,
        min_host_free_disk_bytes=int(args.min_free_disk_gb * 1024**3),
    )
    service = LeasedTensorService(store, host=args.bind, port=args.port)
    url = service.start()
    print(f"[Seam A] LeasedTensorService listening on {args.bind}:{service.port} (local url: {url})", flush=True)

    stop = False

    def _handle(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)
    try:
        while not stop:
            time.sleep(0.25)
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
