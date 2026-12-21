"""The job queue on Drive: jobs_todo.yaml, jobs_done.yaml, jobs_failed.yaml (D-055).

A job is one call of a stage CLI (generate, verify or metrics) for one model of one experiment.
The stages are resumable and idempotent, so the queue only has to make each job run to a clean
exit once; running a finished job again is a no-op. That is what makes the queue safe on Google
Drive, which has no locking across machines. If two sessions write the files at the same moment,
one update can be lost. At worst a finished job goes back to todo, where it reruns as a no-op,
or a job drops out of the files, and the next `seed` adds it back.

Every write is atomic (temp file, then rename). A transition writes done/failed before todo,
so a crash between the two writes leaves the job in both lists. Loading resolves that: done
beats failed, and both beat todo.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict

from homog.generate.shards import write_bytes_atomic

JobKind = Literal["generate", "verify", "metrics", "check"]
Resource = Literal["gpu", "cpu"]  # gpu: needs a GPU; cpu: runs anywhere
# Where a GPU job runs (D-072): the Colab runner takes colab and any; the Modal share
# (modal_app.py) takes modal. CPU jobs run on the Drive side, wherever a CPU runner is.
Platform = Literal["colab", "modal", "any"]

TODO_FILE = "jobs_todo.yaml"
DONE_FILE = "jobs_done.yaml"
FAILED_FILE = "jobs_failed.yaml"
STOPS_FILE = "stops.yaml"  # lineages a sanity check stopped (D-066)
MOVES_FILE = "platform_moves.yaml"  # Modal jobs moved to the Colab queue (D-075)
LOCK_FILE = ".lock"
LOCK_STALE_S = 120.0  # a lock older than this was left by a dead process
HEADER = (
    "# Job queue (D-055), written by `python -m homog.jobs`. Hand edits are fine while no\n"
    "# runner is active. One entry = one stage (generate, verify, metrics) for one model.\n"
)


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Job(_Strict):
    id: str  # <experiment name>/<kind>/<lineage>/<stage>
    kind: JobKind
    experiment: str  # experiment YAML, relative to the repo root
    model: str  # lineage/stage (or lineage/step_XXX), as the stage CLIs' --model takes it
    resource: Resource
    large_model: bool = False  # a 7-8B checkpoint: needs a bf16 GPU with room (homog.jobs.gpu)
    after: tuple[str, ...] = ()  # job ids that must be done first
    decoders: tuple[str, ...] | None = None  # only these decoders (--decoding); None: all
    limit: int | None = None  # --limit: first N prompts per task (the CPU smoke queue, D-068)
    reuse_only: bool = False  # copy another run's shards; never load the model (D-063)
    group: str | None = None  # the queue plan group that queued it (D-062)
    # The smallest GPU memory (GB) it may run on (a model entry's min_gpu_memory_gb, D-070):
    # smaller GPUs leave it for a larger one and run the other jobs.
    min_gpu_memory_gb: float | None = None
    platform: Platform = "any"  # the plan group's (D-072); CPU jobs: any
    # Planned output tokens at the budget (samples x cap), set at seed time; the Colab GPU
    # runner ranks jobs by it (D-074). None: not estimated (plan order only).
    est_tokens: float | None = None
    moved: str | None = None  # set on load for a Modal job the Colab queue took over (D-075)

    @property
    def lineage(self) -> str:
        return self.model.split("/", 1)[0]

    def as_job(self) -> Job:
        return Job.model_validate(self.model_dump(include=set(Job.model_fields)))


class ErrorInfo(_Strict):
    time: str
    host: str
    gpu: str | None = None
    exit_code: int | None
    message: str
    log: str | None = None
    log_tail: list[str] = []


class TodoEntry(Job):
    attempts: int = 0
    last_error: ErrorInfo | None = None


class DoneEntry(Job):
    finished: str
    host: str
    gpu: str | None = None
    wall_s: float
    attempts: int


class FailedEntry(Job):
    attempts: int
    error: ErrorInfo


class StopEntry(_Strict):
    """A lineage whose later generation jobs are held after a failed sanity check (D-066)."""

    lineage: str
    by: str  # the check job
    time: str
    reasons: list[str] = []


class MoveEntry(_Strict):
    """A Modal job the Colab queue takes over (D-075): refused by the spend cap, failed on
    Modal, or moved by hand after the 36-hour fallback."""

    job_id: str
    to: Platform = "colab"
    reason: str
    time: str


class QueueState(_Strict):
    todo: list[TodoEntry] = []
    done: list[DoneEntry] = []
    failed: list[FailedEntry] = []

    def normalized(self) -> QueueState:
        """Each id once, in one list: done beats failed beats todo; first occurrence wins."""
        done = _unique(self.done)
        done_ids = {e.id for e in done}
        failed = [e for e in _unique(self.failed) if e.id not in done_ids]
        settled = done_ids | {e.id for e in failed}
        todo = [e for e in _unique(self.todo) if e.id not in settled]
        return QueueState(todo=todo, done=done, failed=failed)

    def ids(self) -> set[str]:
        return {e.id for e in [*self.todo, *self.done, *self.failed]}

    def done_ids(self) -> set[str]:
        return {e.id for e in self.done}

    def failed_ids(self) -> set[str]:
        return {e.id for e in self.failed}


_J = TypeVar("_J", bound=Job)


def _unique(entries: Iterable[_J]) -> list[_J]:
    seen: set[str] = set()
    out = []
    for e in entries:
        if e.id not in seen:
            seen.add(e.id)
            out.append(e)
    return out


class QueueLockTimeout(RuntimeError):
    pass


class JobQueue:
    """The three queue files in one directory (by default <output_root>/queue/)."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory

    # -- files ---------------------------------------------------------------------------------

    def _read(self, name: str) -> list[dict]:
        path = self.dir / name
        if not path.exists():
            return []
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data is None:
            return []
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a YAML list of jobs")
        return data

    def load(self) -> QueueState:
        """The queue, with the platform moves applied to the jobs they name."""
        state = QueueState(
            todo=[TodoEntry.model_validate(d) for d in self._read(TODO_FILE)],
            done=[DoneEntry.model_validate(d) for d in self._read(DONE_FILE)],
            failed=[FailedEntry.model_validate(d) for d in self._read(FAILED_FILE)],
        ).normalized()
        moves = {m.job_id: m for m in self.moves()}
        if moves:
            state.todo = [
                e.model_copy(update={"platform": moves[e.id].to, "moved": moves[e.id].reason})
                if e.id in moves and e.resource == "gpu"
                else e
                for e in state.todo
            ]
        return state

    # -- platform moves (D-075) ----------------------------------------------------------------

    def moves(self) -> list[MoveEntry]:
        return [MoveEntry.model_validate(d) for d in self._read(MOVES_FILE)]

    def add_moves(self, moves: Sequence[MoveEntry]) -> list[MoveEntry]:
        """Record moves (a job already moved keeps its first record). Returns the new ones."""
        with self._lock():
            old = self.moves()
            known = {m.job_id for m in old}
            new = [m for m in moves if m.job_id not in known]
            if new:
                rows = [m.model_dump(mode="json") for m in [*old, *new]]
                head = (
                    "# Modal jobs the Colab queue runs instead (D-075): refused by the spend\n"
                    "# cap, failed on Modal, or moved by `python -m homog.jobs move`.\n"
                )
                body = yaml.safe_dump(rows, sort_keys=False, width=100, allow_unicode=True)
                write_bytes_atomic(self.dir / MOVES_FILE, (head + body).encode("utf-8"))
            return new

    def _write(self, name: str, entries: Sequence[BaseModel]) -> None:
        rows = [e.model_dump(mode="json", exclude_defaults=False) for e in entries]
        body = yaml.safe_dump(rows, sort_keys=False, width=100, allow_unicode=True) if rows else ""
        write_bytes_atomic(self.dir / name, (HEADER + body).encode("utf-8"))

    def save(self, state: QueueState) -> None:
        state = state.normalized()
        self._write(DONE_FILE, state.done)  # settled lists first: see the module docstring
        self._write(FAILED_FILE, state.failed)
        self._write(TODO_FILE, state.todo)

    @contextmanager
    def _lock(self, timeout_s: float = 60.0) -> Iterator[None]:
        """Best-effort mutual exclusion: exact within one machine, advisory across machines."""
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / LOCK_FILE
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                try:
                    if time.time() - path.stat().st_mtime > LOCK_STALE_S:
                        path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise QueueLockTimeout(
                        f"{path} held for over {timeout_s:.0f}s; delete it if no runner is active"
                    ) from None
                time.sleep(0.2)
        try:
            os.write(fd, f"{os.uname().nodename} {os.getpid()} {now_iso()}\n".encode())
            os.close(fd)
            yield
        finally:
            path.unlink(missing_ok=True)

    @contextmanager
    def transaction(self) -> Iterator[QueueState]:
        """Read the files fresh, let the caller change the state, write it back."""
        with self._lock():
            state = self.load()
            yield state
            self.save(state)

    # -- transitions ---------------------------------------------------------------------------

    def seed(self, jobs: Iterable[Job]) -> list[Job]:
        """Append the jobs that are in none of the three files. Idempotent."""
        added: list[Job] = []
        with self.transaction() as state:
            known = state.ids()
            for job in jobs:
                if job.id in known:
                    continue
                state.todo.append(TodoEntry(**job.model_dump()))
                known.add(job.id)
                added.append(job)
        return added

    def seed_ordered(self, jobs: Sequence[Job], prune: bool = False) -> tuple[list[Job], list[str]]:
        """Seed a queue plan (D-062): todo becomes the plan's jobs in plan order (queued ones
        keep their attempt counts and take the plan's fields), then todo jobs the plan does not
        list, unless `prune` drops them. Done and failed jobs are left alone. Idempotent.
        Returns the jobs added and the ids of todo jobs outside the plan."""
        added: list[Job] = []
        with self.transaction() as state:
            settled = state.done_ids() | state.failed_ids()
            queued = {e.id: e for e in state.todo}
            ids = {j.id for j in jobs}
            todo: list[TodoEntry] = []
            for job in jobs:
                if job.id in settled:
                    continue
                old = queued.get(job.id)
                if old is None:
                    added.append(job)
                    todo.append(TodoEntry(**job.model_dump()))
                else:
                    todo.append(TodoEntry(**job.model_dump(), attempts=old.attempts,
                                          last_error=old.last_error))  # fmt: skip
            outside = [e for e in state.todo if e.id not in ids]
            state.todo = todo if prune else [*todo, *outside]
        return added, [e.id for e in outside]

    # -- lineage stops (D-066) -----------------------------------------------------------------

    def stops(self) -> list[StopEntry]:
        return [StopEntry.model_validate(d) for d in self._read(STOPS_FILE)]

    def _write_stops(self, stops: Sequence[StopEntry]) -> None:
        rows = [s.model_dump(mode="json") for s in stops]
        body = yaml.safe_dump(rows, sort_keys=False, width=100, allow_unicode=True) if rows else ""
        head = "# Lineages held by a failed sanity check (D-066); `python -m homog.jobs unstop`.\n"
        write_bytes_atomic(self.dir / STOPS_FILE, (head + body).encode("utf-8"))

    def add_stop(self, stop: StopEntry) -> None:
        with self._lock():
            others = [s for s in self.stops() if s.lineage != stop.lineage]
            self._write_stops([*others, stop])

    def remove_stop(self, lineage: str) -> StopEntry | None:
        with self._lock():
            stops = self.stops()
            gone = next((s for s in stops if s.lineage == lineage), None)
            if gone is not None:
                self._write_stops([s for s in stops if s.lineage != lineage])
            return gone

    def mark_done(self, job: Job, wall_s: float, host: str, gpu: str | None) -> None:
        """Move a job that exited cleanly to done. It need not still be in todo (a lost update
        may have dropped it); a job already in done is left as it is."""
        with self.transaction() as state:
            if job.id in state.done_ids():
                return
            entry = _find(state, job.id)
            state.done.append(
                DoneEntry(
                    **job.as_job().model_dump(),
                    finished=now_iso(),
                    host=host,
                    gpu=gpu,
                    wall_s=round(wall_s, 1),
                    attempts=(entry.attempts if entry else 0) + 1,
                )
            )
            state.failed = [e for e in state.failed if e.id != job.id]
            state.todo = [e for e in state.todo if e.id != job.id]

    def record_failure(self, job: Job, error: ErrorInfo, max_attempts: int) -> bool:
        """Count a failed attempt. Below `max_attempts` the job goes first in todo, to be retried
        next; at it, the job moves to jobs_failed.yaml. Returns True if it moved."""
        with self.transaction() as state:
            if job.id in state.done_ids() | state.failed_ids():
                return job.id in state.failed_ids()
            entry = _find(state, job.id)
            attempts = (entry.attempts if entry else 0) + 1
            base = job.as_job().model_dump()
            state.todo = [e for e in state.todo if e.id != job.id]
            if attempts >= max_attempts:
                state.failed.append(FailedEntry(**base, attempts=attempts, error=error))
                return True
            state.todo.insert(0, TodoEntry(**base, attempts=attempts, last_error=error))
            return False

    def retry(self, job_ids: Sequence[str] | None = None) -> list[str]:
        """Move failed jobs (all, or the listed ones) to the front of todo with a fresh count."""
        with self.transaction() as state:
            chosen = [e for e in state.failed if job_ids is None or e.id in job_ids]
            unknown = set(job_ids or ()) - {e.id for e in chosen}
            if unknown:
                raise KeyError(f"not in {FAILED_FILE}: {sorted(unknown)}")
            moved = [
                TodoEntry(**e.as_job().model_dump(), attempts=0, last_error=e.error) for e in chosen
            ]
            ids = {e.id for e in moved}
            state.failed = [e for e in state.failed if e.id not in ids]
            state.todo = [*moved, *(e for e in state.todo if e.id not in ids)]
        return [e.id for e in moved]


def _find(state: QueueState, job_id: str) -> TodoEntry | None:
    return next((e for e in state.todo if e.id == job_id), None)
