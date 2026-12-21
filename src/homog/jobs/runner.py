"""Run queued jobs one at a time, each as a stage CLI subprocess (D-055).

A job is done when its subprocess exits 0. The stages only exit 0 once every shard in scope is
complete; metrics jobs pass --require-complete so that shards still waiting for verdicts count
as a failure. A job killed with its session (no exit code) stays in todo and reruns from its
shards next time. A non-zero exit counts an attempt: the job is retried once, then moves to
jobs_failed.yaml with the exit code and the tail of its log. Logs are kept on Drive under
<queue>/logs/.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from homog.jobs.gpu import GpuInfo, large_model_check
from homog.jobs.lease import hold_lease, lease_is_live, lease_path, read_lease
from homog.jobs.queue import ErrorInfo, Job, JobQueue, QueueState, Resource, TodoEntry, now_iso

LOG_DIR = "logs"
TAIL_LINES = 40

# (command, cwd, env, log path) -> (exit code, last lines of output)
Executor = Callable[[Sequence[str], Path, dict[str, str], Path], tuple[int, list[str]]]


@dataclass(frozen=True)
class RunnerOptions:
    resource: Resource  # run only the jobs that need this resource
    repo_root: Path
    output_root: Path
    host: str = field(default_factory=lambda: os.uname().nodename)
    python: str = sys.executable
    workers: int = field(default_factory=lambda: os.cpu_count() or 1)  # verification
    max_jobs: int | None = None
    max_attempts: int = 2  # a non-zero exit is retried once
    max_consecutive_failures: int = 2  # then stop: the environment is likely broken
    stale_s: float = 900.0  # another machine's lease without a heartbeat this long is dead
    heartbeat_s: float = 60.0
    wait_s: float = 1200.0  # longest wait for another session's lease when nothing else is left
    poll_s: float = 60.0


def job_command(job: Job, opts: RunnerOptions) -> list[str]:
    common = ["--config", job.experiment, "--model", job.model,
              "--output-root", str(opts.output_root)]  # fmt: skip
    if job.kind == "generate":
        return [opts.python, "-u", "-m", "homog.generate", *common]
    if job.kind == "verify":
        return [opts.python, "-u", "-m", "homog.verify", *common, "--workers", str(opts.workers)]
    return [opts.python, "-u", "-m", "homog.metrics", *common, "--device", "auto",
            "--no-report", "--require-complete"]  # fmt: skip


def run_logged(
    cmd: Sequence[str], cwd: Path, env: dict[str, str], log_path: Path
) -> tuple[int, list[str]]:
    """Run a command, echoing its output to this process and appending it to `log_path`.

    If this process is interrupted (the notebook's stop button), the child is stopped too and
    the interrupt propagates: the job stays in todo.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"# {now_iso()} $ {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            list(cmd), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, errors="replace",
        )  # fmt: skip
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
                tail.append(line.rstrip("\n"))
            code = proc.wait()
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        log.write(f"# {now_iso()} exit {code}\n")
    return code, list(tail)


@dataclass
class Selection:
    runnable: list[TodoEntry] = field(default_factory=list)
    leased: list[tuple[TodoEntry, str]] = field(default_factory=list)  # (job, holder)
    blocked: list[tuple[TodoEntry, str]] = field(default_factory=list)  # (job, reason)


def select_jobs(state: QueueState, opts: RunnerOptions, queue_dir: Path) -> Selection:
    """This runner's jobs in todo order, split into runnable, leased elsewhere and blocked."""
    sel = Selection()
    done, failed = state.done_ids(), state.failed_ids()
    doomed = _blocked_by_failure(state)
    now = datetime.now(UTC)
    for e in state.todo:
        if e.resource != opts.resource:
            continue
        bad = [d for d in e.after if d in failed or d in doomed]
        waiting = [d for d in e.after if d not in done and d not in failed]
        if bad:
            sel.blocked.append((e, f"blocked: {', '.join(bad)} failed or blocked"))
            continue
        if waiting:
            sel.blocked.append((e, f"waiting for {', '.join(waiting)}"))
            continue
        lease = read_lease(lease_path(queue_dir, e.id))
        if lease is not None and lease_is_live(lease, opts.host, now, opts.stale_s):
            sel.leased.append(
                (e, f"{lease.host} pid {lease.pid}, heartbeat {lease.age_s(now):.0f}s ago")
            )
            continue
        sel.runnable.append(e)
    return sel


def _blocked_by_failure(state: QueueState) -> set[str]:
    """Todo jobs that can never run: a dependency failed, directly or further up the chain."""
    dead = set(state.failed_ids())
    blocked: set[str] = set()
    changed = True
    while changed:
        changed = False
        for e in state.todo:
            if e.id not in blocked and any(d in dead for d in e.after):
                blocked.add(e.id)
                dead.add(e.id)
                changed = True
    return blocked


@dataclass
class RunSummary:
    done: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)  # moved to jobs_failed.yaml
    retried: list[str] = field(default_factory=list)
    stop_reason: str = ""


def run_queue(
    queue: JobQueue,
    opts: RunnerOptions,
    gpu: GpuInfo | None,
    execute: Executor = run_logged,
    sleep: Callable[[float], None] = time.sleep,
    say: Callable[[str], None] = print,
) -> RunSummary:
    """Run this runner's jobs until none is runnable (or a limit is hit)."""
    summary = RunSummary()
    allowed, gpu_reason = large_model_check(gpu)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HOMOG_OUTPUT_ROOT": str(opts.output_root)}
    gpu_name = gpu.name if gpu else None
    failures_in_row = 0
    waited = 0.0
    while True:
        if (
            opts.max_jobs is not None
            and len(summary.done) + len(summary.failed) + len(summary.retried) >= opts.max_jobs
        ):
            summary.stop_reason = f"--max-jobs {opts.max_jobs} reached"
            break
        sel = select_jobs(queue.load(), opts, queue.dir)
        if opts.resource == "gpu" and not allowed and any(e.large_model for e in sel.runnable):
            summary.stop_reason = f"GPU refused: {gpu_reason}"
            say(summary.stop_reason)
            break
        if not sel.runnable:
            if sel.leased and waited < opts.wait_s:
                job, holder = sel.leased[0]
                say(
                    f"{job.id} is leased by {holder}. Waiting (up to {opts.wait_s / 60:.0f} min) "
                    f"for it to finish or go stale; if that session is dead, "
                    f"`python -m homog.jobs unlock {job.id}` frees it now."
                )
                sleep(opts.poll_s)
                waited += opts.poll_s
                continue
            summary.stop_reason = _idle_reason(sel)
            break
        waited = 0.0
        job = sel.runnable[0]
        say(f"=== {job.id} (attempt {job.attempts + 1}) on {gpu_name or 'CPU'} ===")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        log = queue.dir / LOG_DIR / job.id.replace("/", "__") / f"{stamp}_{opts.host}.log"
        start = time.monotonic()
        with hold_lease(queue.dir, job.id, opts.host, opts.heartbeat_s):
            code, tail = execute(job_command(job, opts), opts.repo_root, env, log)
        wall = time.monotonic() - start
        if code == 0:
            queue.mark_done(job, wall, opts.host, gpu_name)
            summary.done.append(job.id)
            failures_in_row = 0
            say(f"=== {job.id}: done in {wall / 60:.1f} min ===")
            continue
        error = ErrorInfo(
            time=now_iso(),
            host=opts.host,
            gpu=gpu_name,
            exit_code=code,
            message=_error_message(tail, code),
            log=str(log),
            log_tail=tail,
        )
        moved = queue.record_failure(job, error, opts.max_attempts)
        (summary.failed if moved else summary.retried).append(job.id)
        failures_in_row += 1
        where = "moved to jobs_failed.yaml" if moved else "will be retried"
        say(f"=== {job.id}: exit {code} ({error.message}); {where}. Log: {log} ===")
        if failures_in_row >= opts.max_consecutive_failures:
            summary.stop_reason = f"{failures_in_row} failures in a row; check the logs"
            break
    say(f"runner ({opts.resource}) stopped: {summary.stop_reason}")
    return summary


def _error_message(tail: Sequence[str], code: int) -> str:
    """The last line that looks like an error, else the last line of output."""
    for line in reversed(tail):
        s = line.strip()
        if s and (("Error" in s or "error:" in s or "Exception" in s) and not s.startswith("#")):
            return s[:300]
    return (tail[-1].strip()[:300] if tail else "") or f"exit code {code}, no output"


def _idle_reason(sel: Selection) -> str:
    if sel.leased:
        return f"only jobs leased by other sessions remain ({len(sel.leased)})"
    if sel.blocked:
        failed = sum(r.startswith("blocked") for _, r in sel.blocked)
        return (
            f"nothing runnable: {len(sel.blocked) - failed} waiting for other jobs, "
            f"{failed} blocked by failed jobs"
        )
    return "no jobs left for this runtime"
