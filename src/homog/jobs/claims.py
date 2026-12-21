"""Exclusive job claims, so that no job runs twice at once (D-074; replaces D-055's leases).

A runner claims a job by creating <queue>/claims/<job>/<generation>.json with O_CREAT | O_EXCL:
exactly one creator of a generation succeeds. The file names the session, host, pid, GPU and
claim time, and its holder rewrites its heartbeat every `heartbeat_s` (3 minutes). The
newest generation is the claim in force:
- it is live while its heartbeat is younger than `stale_s` (20 minutes), or, on the same host,
  while its process runs;
- a released one (its job finished, failed or was unlocked) is not live;
- a stale or released claim is taken by creating the next generation, again exclusively, so of
  two runners that see the same stale claim only one wins. Nothing is deleted: the files are
  the claim history.

A holder that finds a newer generation than its own has lost the job (it was presumed dead):
its heartbeat thread reports that, and the runner stops the job's subprocess.

Across machines (Colab sessions sharing a Drive folder) O_EXCL is only as atomic as Drive's
sync, so a claim is re-read after `settle_s` and dropped if another session's file replaced it.
The stages are idempotent (deterministic seeds, atomic shards), so a job that still ran twice
costs compute, never correctness.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from homog.generate.shards import write_json_atomic

CLAIM_DIR = "claims"
HEARTBEAT_S = 180.0
STALE_S = 1200.0


def new_session_id(host: str) -> str:
    return f"{host}:{os.getpid()}:{uuid.uuid4().hex[:8]}"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Claim:
    job_id: str
    generation: int
    session: str
    host: str
    pid: int
    gpu: str | None
    claimed: str
    heartbeat: str
    released: bool = False
    note: str = ""

    def age_s(self, now: datetime) -> float:
        return (now - datetime.fromisoformat(self.heartbeat)).total_seconds()


def claim_dir(queue_dir: Path, job_id: str) -> Path:
    return queue_dir / CLAIM_DIR / job_id.replace("/", "__")


def _path(directory: Path, generation: int) -> Path:
    return directory / f"{generation:06d}.json"


def _generations(directory: Path) -> list[int]:
    if not directory.is_dir():
        return []
    out = []
    for p in directory.iterdir():
        stem = p.name.removesuffix(".json")
        if p.name.endswith(".json") and stem.isdigit():
            out.append(int(stem))
    return sorted(out)


def _read(path: Path) -> Claim | None:
    try:
        return Claim(**json.loads(path.read_text(encoding="utf-8")))
    except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
        return None


def current_claim(queue_dir: Path, job_id: str) -> Claim | None:
    """The newest generation's claim. A file still being written (empty or torn) counts as a
    live claim by an unknown holder until it is `STALE_S` old by its mtime."""
    directory = claim_dir(queue_dir, job_id)
    gens = _generations(directory)
    if not gens:
        return None
    path = _path(directory, gens[-1])
    claim = _read(path)
    if claim is not None:
        return claim
    try:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    except FileNotFoundError:
        return None
    return Claim(job_id, gens[-1], "?", "?", -1, None, mtime, mtime)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_live(claim: Claim, host: str, now: datetime, stale_s: float = STALE_S) -> bool:
    if claim.released:
        return False
    if claim.host == host and claim.pid > 0:
        return pid_alive(claim.pid)
    return claim.age_s(now) < stale_s


def try_claim(
    queue_dir: Path,
    job_id: str,
    session: str,
    host: str,
    gpu: str | None,
    stale_s: float = STALE_S,
    settle_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Claim | None:
    """Claim the job, or None if a live claim holds it or another runner won the race."""
    directory = claim_dir(queue_dir, job_id)
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    current = current_claim(queue_dir, job_id)
    if current is not None and is_live(current, host, now, stale_s):
        return None
    generation = (current.generation + 1) if current is not None else 1
    stamp = now.isoformat(timespec="seconds")
    claim = Claim(job_id, generation, session, host, os.getpid(), gpu, stamp, stamp)
    path = _path(directory, generation)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return None  # another runner created this generation first
    try:
        os.write(fd, (json.dumps(asdict(claim), indent=1) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    if settle_s > 0:
        sleep(settle_s)
        latest = current_claim(queue_dir, job_id)
        if latest is None or latest.generation != generation or latest.session != session:
            return None  # another machine's claim replaced ours while Drive synced
    return claim


def still_holds(queue_dir: Path, claim: Claim) -> bool:
    latest = current_claim(queue_dir, claim.job_id)
    return (
        latest is not None
        and latest.generation == claim.generation
        and latest.session == claim.session
    )


def heartbeat(queue_dir: Path, claim: Claim) -> bool:
    """Refresh the heartbeat; False if the claim was lost (a newer generation exists)."""
    if not still_holds(queue_dir, claim):
        return False
    path = _path(claim_dir(queue_dir, claim.job_id), claim.generation)
    write_json_atomic(path, asdict(replace(claim, heartbeat=_now_iso())))
    return True


def release(queue_dir: Path, claim: Claim, note: str = "") -> None:
    """Mark the claim released, if it is still ours; the job can be claimed again at once."""
    with suppress(OSError):
        if still_holds(queue_dir, claim):
            path = _path(claim_dir(queue_dir, claim.job_id), claim.generation)
            write_json_atomic(path, asdict(replace(claim, heartbeat=_now_iso(), released=True,
                                                   note=note)))  # fmt: skip


@contextmanager
def hold_claim(
    queue_dir: Path,
    claim: Claim,
    heartbeat_s: float = HEARTBEAT_S,
    on_lost: Callable[[], None] = lambda: None,
) -> Iterator[threading.Event]:
    """Heartbeat from a background thread while the body runs; release on exit. The yielded
    event is set (and `on_lost` called) if another runner took the job over."""
    lost = threading.Event()
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(heartbeat_s):
            try:
                ok = heartbeat(queue_dir, claim)
            except OSError:
                continue  # a Drive hiccup: the next beat retries
            if not ok:
                lost.set()
                on_lost()
                return

    thread = threading.Thread(target=beat, name=f"claim:{claim.job_id}", daemon=True)
    thread.start()
    try:
        yield lost
    finally:
        stop.set()
        thread.join(timeout=10)
        release(queue_dir, claim, "lost" if lost.is_set() else "")


def break_claim(queue_dir: Path, job_id: str, host: str) -> Claim | None:
    """Free a job held by a dead session (the `unlock` command): a new, released generation
    supersedes the claim in force. Returns the claim it replaced."""
    current = current_claim(queue_dir, job_id)
    if current is None or current.released:
        return None
    directory = claim_dir(queue_dir, job_id)
    stamp = _now_iso()
    tomb = Claim(job_id, current.generation + 1, f"unlock:{host}", host, -1, None, stamp, stamp,
                 released=True, note=f"unlocked; replaced {current.session}")  # fmt: skip
    with suppress(FileExistsError):
        fd = os.open(_path(directory, tomb.generation), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, (json.dumps(asdict(tomb), indent=1) + "\n").encode())
        finally:
            os.close(fd)
    return current
