"""Per-job leases, so that two sessions do not run the same job at once (D-055).

The runner holding a job writes <queue>/leases/<job>.json and refreshes its heartbeat every
minute. Another machine treats the lease as live until the heartbeat is `stale_s` old. A dead
Colab session therefore blocks its job for at most that long, and `unlock` frees it at once.
On the same machine, the lease is live exactly while its process runs.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from homog.generate.shards import write_json_atomic

LEASE_DIR = "leases"


def lease_path(queue_dir: Path, job_id: str) -> Path:
    return queue_dir / LEASE_DIR / f"{job_id.replace('/', '__')}.json"


@dataclass(frozen=True)
class Lease:
    job_id: str
    host: str
    pid: int
    started: str
    heartbeat: str

    def age_s(self, now: datetime) -> float:
        return (now - datetime.fromisoformat(self.heartbeat)).total_seconds()


def read_lease(path: Path) -> Lease | None:
    try:
        return Lease(**json.loads(path.read_text(encoding="utf-8")))
    except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
        return None  # missing, or torn by a crash mid-write: no lease


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lease_is_live(lease: Lease, host: str, now: datetime, stale_s: float) -> bool:
    if lease.host == host:
        return pid_alive(lease.pid)
    return lease.age_s(now) < stale_s


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def hold_lease(
    queue_dir: Path, job_id: str, host: str, heartbeat_s: float = 60.0
) -> Iterator[Lease]:
    """Write the lease, refresh it from a background thread, delete it on exit."""
    path = lease_path(queue_dir, job_id)
    started = _utc_now()
    lease = Lease(job_id, host, os.getpid(), started, started)
    write_json_atomic(path, asdict(lease))
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(heartbeat_s):
            with suppress(OSError):  # a Drive hiccup: the next beat retries
                write_json_atomic(path, asdict(Lease(job_id, host, lease.pid, started, _utc_now())))

    thread = threading.Thread(target=beat, name=f"lease:{job_id}", daemon=True)
    thread.start()
    try:
        yield lease
    finally:
        stop.set()
        thread.join(timeout=10)
        current = read_lease(path)
        if current is None or (current.host, current.pid) == (host, lease.pid):
            path.unlink(missing_ok=True)


def break_lease(queue_dir: Path, job_id: str) -> Lease | None:
    """Delete a job's lease (the `unlock` command); returns what it held."""
    path = lease_path(queue_dir, job_id)
    lease = read_lease(path)
    path.unlink(missing_ok=True)
    return lease
