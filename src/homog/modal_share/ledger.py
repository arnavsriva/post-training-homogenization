"""The Modal spend ledger (D-075), on the output Volume next to the results:

    modal/launch.json              the first launch (time, plan); written once
    modal/admitted/<job>.json      a job admitted under the cap; written once
    modal/rejected/<job>.json      a job handed to the Colab queue; written once
    modal/ledger/<job>/<stamp>.json  one container call of a job: GPU, CPU and memory seconds,
                                   dollars; rewritten only by that call while it runs
    modal/logs/<job>/<stamp>.log   the job's output

<job> is the job id with "/" as "__". Pure functions over a directory: the Volume mounted in a
container, or its copy on Drive (synced by scripts/sync_results.py).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from homog.generate.shards import write_json_atomic
from homog.modal_share.settings import ModalSettings

MODAL_DIR = "modal"
LAUNCH_FILE = "launch.json"
STALE_S = 600.0  # a running call with no heartbeat this long is lost (its container died)

FINAL = ("done", "incomplete", "failed", "stopped_allowance", "stopped_timeout")


def job_key(job_id: str) -> str:
    return job_id.replace("/", "__")


def modal_dir(root: Path) -> Path:
    return root / MODAL_DIR


def admitted_path(root: Path, job_id: str) -> Path:
    return modal_dir(root) / "admitted" / f"{job_key(job_id)}.json"


def rejected_path(root: Path, job_id: str) -> Path:
    return modal_dir(root) / "rejected" / f"{job_key(job_id)}.json"


def call_path(root: Path, job_id: str, stamp: str) -> Path:
    return modal_dir(root) / "ledger" / job_key(job_id) / f"{stamp}.json"


def log_path(root: Path, job_id: str, stamp: str) -> Path:
    return modal_dir(root) / "logs" / job_key(job_id) / f"{stamp}.log"


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def stamp_now() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def write_once(path: Path, data: Mapping[str, Any]) -> bool:
    """Create `path` with `data`; False (and nothing written) if it exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(dict(data), fh, indent=1, sort_keys=True)
        fh.write("\n")
    return True


def write_call(path: Path, record: Mapping[str, Any]) -> None:
    write_json_atomic(path, dict(record))


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _age_s(iso: str | None, now: datetime) -> float:
    if not iso:
        return float("inf")
    return (now - datetime.fromisoformat(iso)).total_seconds()


@dataclass
class JobLedger:
    job_id: str
    admitted: dict[str, Any] | None = None
    rejected: dict[str, Any] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)  # oldest first

    @property
    def cost_usd(self) -> float:
        return sum(float(c.get("cost_usd") or 0.0) for c in self.calls)

    @property
    def gpu_s(self) -> float:
        return sum(float(c.get("gpu_s") or 0.0) for c in self.calls)

    def state(self, now: datetime, stale_s: float = STALE_S) -> str:
        """done, moved (to Colab), running, lost (a call stopped beating without finishing),
        queued (admitted, not started), failed, or unadmitted."""
        if any(c.get("status") == "done" for c in self.calls):
            return "done"
        if self.rejected is not None:
            return "moved"
        if self.calls:
            last = self.calls[-1]
            if last.get("status") == "running":
                return "running" if _age_s(last.get("heartbeat"), now) < stale_s else "lost"
            return "failed"
        return "queued" if self.admitted is not None else "unadmitted"

    def committed_usd(self, now: datetime) -> float:
        """What the job may still spend: its allowance less what it spent, while it can run."""
        if self.admitted is None or self.state(now) not in ("queued", "running", "lost"):
            return 0.0
        return max(0.0, float(self.admitted.get("allowance_usd") or 0.0) - self.cost_usd)


@dataclass
class LedgerSummary:
    jobs: dict[str, JobLedger]
    launch: dict[str, Any] | None
    now: datetime

    @property
    def spent_usd(self) -> float:
        return sum(j.cost_usd for j in self.jobs.values())

    @property
    def committed_usd(self) -> float:
        return sum(j.committed_usd(self.now) for j in self.jobs.values())

    def available_usd(self, settings: ModalSettings) -> float:
        return settings.spend_cap_usd - settings.reserve_usd - self.spent_usd - self.committed_usd

    def by_state(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for jid, j in sorted(self.jobs.items()):
            out.setdefault(j.state(self.now), []).append(jid)
        return out

    def launched_at(self) -> datetime | None:
        t = (self.launch or {}).get("time")
        return datetime.fromisoformat(t) if t else None


def read_ledger(root: Path, now: datetime | None = None) -> LedgerSummary:
    now = now or datetime.now(UTC)
    base = modal_dir(root)
    jobs: dict[str, JobLedger] = {}

    def get(rec: Mapping[str, Any] | None) -> JobLedger | None:
        if not rec or "job_id" not in rec:
            return None
        return jobs.setdefault(rec["job_id"], JobLedger(rec["job_id"]))

    for kind in ("admitted", "rejected"):
        for p in sorted((base / kind).glob("*.json")):
            rec = _read(p)
            j = get(rec)
            if j is not None:
                setattr(j, kind, rec)
    for p in sorted((base / "ledger").glob("*/*.json")):
        rec = _read(p)
        j = get(rec)
        if j is not None:
            j.calls.append(rec)  # type: ignore[arg-type]
    for j in jobs.values():
        j.calls.sort(key=lambda c: c.get("started") or "")
    return LedgerSummary(jobs, _read(base / LAUNCH_FILE), now)
