"""Run queued jobs one at a time, each as a stage CLI subprocess (D-055, D-074).

A runner claims a job exclusively before running it (homog.jobs.claims) and heartbeats the claim
while the subprocess runs, so two sessions or workers never run one job at once. A job is done
when its subprocess exits 0 and its manifests are complete (homog.jobs.complete). The stages
only exit 0 once every shard in scope is complete; metrics jobs pass --require-complete so that
shards still waiting for verdicts count as a failure. A job killed with its session (no exit
code) stays in todo and reruns from its shards next time. A non-zero exit, or an exit 0 with
incomplete outputs, counts an attempt: the job is retried once, then moves to jobs_failed.yaml
with the reason and the tail of its log. Logs are kept on Drive under <queue>/logs/.

A GPU runner takes only the jobs of its platform (colab, or any); the Modal share runs its own
(modal_app.py). On a GPU with room for the A100-only jobs it takes those first within each plan
group, then the largest; on a smaller GPU the smallest first (D-074).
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

from homog.jobs import claims
from homog.jobs.complete import job_gaps
from homog.jobs.gpu import GpuInfo, large_model_check
from homog.jobs.queue import (
    ErrorInfo,
    Job,
    JobQueue,
    QueueState,
    Resource,
    StopEntry,
    TodoEntry,
    now_iso,
)

CHECK_STOP_EXIT = 3  # homog.checks: a finding reached its stop threshold (D-066)

LOG_DIR = "logs"
TAIL_LINES = 40

# (command, cwd, env, log path) -> (exit code, last lines of output)
Executor = Callable[[Sequence[str], Path, dict[str, str], Path], tuple[int, list[str]]]
# job -> what its outputs lack ([] when complete)
OutputCheck = Callable[[Job], list[str]]

# A GPU with at least this much memory takes the A100-only jobs (min_gpu_memory_gb) first.
LARGE_GPU_GB = 32.0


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
    stale_s: float = claims.STALE_S  # a claim without a heartbeat this long is dead (20 min)
    heartbeat_s: float = claims.HEARTBEAT_S  # every 3 minutes
    settle_s: float = 0.0  # re-read a new claim after this long (Drive across machines: 20 s)
    wait_s: float = 1200.0  # longest wait for another session's claim when nothing else is left
    poll_s: float = 60.0
    session: str = ""  # claim owner; default: host, pid and a random suffix
    platform: str = "colab"  # a GPU runner takes jobs of this platform and "any" (D-072)
    only_ids: frozenset[str] | None = None  # only these jobs (the sync's pending-copy fill)


def job_command(job: Job, opts: RunnerOptions) -> list[str]:
    common = ["--config", job.experiment, "--model", job.model,
              "--output-root", str(opts.output_root)]  # fmt: skip
    common += [x for d in job.decoders or () for x in ("--decoding", d)]
    if job.kind == "check":
        return [opts.python, "-u", "-m", "homog.checks", *common]
    if job.limit is not None:
        common += ["--limit", str(job.limit)]
    if job.kind == "generate":
        extra = ["--reuse-only"] if job.reuse_only else []
        return [opts.python, "-u", "-m", "homog.generate", *common, *extra]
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
        _CHILD["proc"] = proc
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
        finally:
            _CHILD.pop("proc", None)
        log.write(f"# {now_iso()} exit {code}\n")
    return code, list(tail)


_CHILD: dict[str, subprocess.Popen[str]] = {}  # the job subprocess run_logged is running


def _stop_child() -> None:
    """Called from the claim's heartbeat thread when another runner took the job over."""
    proc = _CHILD.get("proc")
    if proc is not None and proc.poll() is None:
        proc.terminate()


@dataclass
class Selection:
    runnable: list[TodoEntry] = field(default_factory=list)
    leased: list[tuple[TodoEntry, str]] = field(default_factory=list)  # (job, claim holder)
    blocked: list[tuple[TodoEntry, str]] = field(default_factory=list)  # (job, reason)
    elsewhere: list[tuple[TodoEntry, str]] = field(default_factory=list)  # another platform's


def gpu_too_small(job: TodoEntry, gpu: GpuInfo | None) -> str | None:
    """Why this GPU is too small for the job (D-070), or None. Unknown memory passes."""
    need = job.min_gpu_memory_gb
    if need is None or gpu is None or gpu.memory_mib is None:
        return None
    have = gpu.memory_mib / 1024
    if have >= need:
        return None
    return (f"needs a GPU with >= {need:g} GB ({gpu.name} has {have:.0f} GB): its long outputs "
            "need more KV cache than fits next to the bf16 weights (Q-007, D-070); left for an "
            "A100 session")  # fmt: skip


def select_jobs(
    state: QueueState,
    opts: RunnerOptions,
    queue_dir: Path,
    stops: dict[str, StopEntry] | None = None,
    gpu: GpuInfo | None = None,
) -> Selection:
    """This runner's jobs in todo order, split into runnable, leased elsewhere and blocked.
    Generation jobs of a stopped lineage are blocked (D-066), and so are jobs that need a larger
    GPU than `gpu` (D-070)."""
    sel = Selection()
    done, failed = state.done_ids(), state.failed_ids()
    doomed = _blocked_by_failure(state)
    now = datetime.now(UTC)
    stops = stops or {}
    for e in state.todo:
        if e.resource != opts.resource or (opts.only_ids is not None and e.id not in opts.only_ids):
            continue
        if e.resource == "gpu" and e.platform not in (opts.platform, "any"):
            sel.elsewhere.append((e, f"runs on {e.platform}"))
            continue
        stop = stops.get(e.lineage) if e.kind == "generate" else None
        if stop is not None:
            first = stop.reasons[0] if stop.reasons else "see its report"
            why = (f"stopped: lineage {e.lineage} held by {stop.by} ({first}); "
                   f"`python -m homog.jobs unstop {e.lineage}` after the fix")  # fmt: skip
            sel.blocked.append((e, why))
            continue
        bad = [d for d in e.after if d in failed or d in doomed]
        waiting = [d for d in e.after if d not in done and d not in failed]
        if bad:
            sel.blocked.append((e, f"blocked: {', '.join(bad)} failed or blocked"))
            continue
        if waiting:
            sel.blocked.append((e, f"waiting for {', '.join(waiting)}"))
            continue
        small = gpu_too_small(e, gpu) if opts.resource == "gpu" else None
        if small is not None:
            sel.blocked.append((e, f"gpu: {small}"))
            continue
        claim = claims.current_claim(queue_dir, e.id)
        if claim is not None and claims.is_live(claim, opts.host, now, opts.stale_s):
            sel.leased.append((e, f"{claim.session} on {claim.gpu or 'CPU'}, heartbeat "
                                  f"{claim.age_s(now):.0f}s ago"))  # fmt: skip
            continue
        sel.runnable.append(e)
    if opts.resource == "gpu":
        sel.runnable = gpu_preference(sel.runnable, state, gpu)
    return sel


def gpu_preference(
    jobs: list[TodoEntry], state: QueueState, gpu: GpuInfo | None
) -> list[TodoEntry]:
    """Order a GPU runner's runnable jobs (D-074). Plan groups keep their order, and jobs moved
    over from Modal come last (D-075). Within a group, a large GPU (A100) takes the jobs only it
    can run first, then the largest; a smaller GPU (L4) takes the smallest first. Unknown sizes
    keep plan order."""
    if gpu is None or gpu.memory_mib is None:
        return jobs
    big = gpu.memory_mib / 1024 >= LARGE_GPU_GB
    groups: dict[str | None, int] = {}
    for e in state.todo:
        groups.setdefault(e.group, len(groups))
    order = {e.id: i for i, e in enumerate(state.todo)}

    def key(e: TodoEntry) -> tuple[float, ...]:
        moved = 1.0 if e.moved is not None else 0.0
        size = e.est_tokens if e.est_tokens is not None else 0.0
        a100_only = 0.0 if e.min_gpu_memory_gb is not None else 1.0
        if big:
            return (moved, groups.get(e.group, 0), a100_only, -size, order[e.id])
        return (moved, groups.get(e.group, 0), size, order[e.id])

    return sorted(jobs, key=key)


def _session(opts: RunnerOptions) -> str:
    return opts.session or claims.new_session_id(opts.host)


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
    stopped: list[str] = field(default_factory=list)  # lineages a check stopped (D-066)
    stop_reason: str = ""


def run_queue(
    queue: JobQueue,
    opts: RunnerOptions,
    gpu: GpuInfo | None,
    execute: Executor = run_logged,
    sleep: Callable[[float], None] = time.sleep,
    say: Callable[[str], None] = print,
    check_outputs: OutputCheck | None = None,
) -> RunSummary:
    """Run this runner's jobs until none is runnable (or a limit is hit). `check_outputs`
    defaults to reading the job's manifests under the output root."""
    check = check_outputs or (lambda job: job_gaps(job, opts.output_root, opts.repo_root))
    session = _session(opts)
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
        stops = {s.lineage: s for s in queue.stops()}
        sel = select_jobs(queue.load(), opts, queue.dir, stops, gpu)
        if opts.resource == "gpu" and not allowed and any(e.large_model for e in sel.runnable):
            summary.stop_reason = f"GPU refused: {gpu_reason}"
            say(summary.stop_reason)
            break
        if not sel.runnable:
            if sel.leased and waited < opts.wait_s:
                job, holder = sel.leased[0]
                say(
                    f"{job.id} is claimed by {holder}. Waiting (up to {opts.wait_s / 60:.0f} min) "
                    f"for it to finish or go stale; if that session is dead, "
                    f"`python -m homog.jobs unlock {job.id}` frees it now."
                )
                sleep(opts.poll_s)
                waited += opts.poll_s
                continue
            summary.stop_reason = _idle_reason(sel)
            break
        waited = 0.0
        job, claim = _claim_first(queue, sel.runnable, opts, session, gpu_name, sleep)
        if job is None or claim is None:
            continue  # another runner won every race: look again
        say(f"=== {job.id} (attempt {job.attempts + 1}) on {gpu_name or 'CPU'} ===")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        log = queue.dir / LOG_DIR / job.id.replace("/", "__") / f"{stamp}_{opts.host}.log"
        start = time.monotonic()
        with claims.hold_claim(queue.dir, claim, opts.heartbeat_s, on_lost=_stop_child) as lost:
            code, tail = execute(job_command(job, opts), opts.repo_root, env, log)
            if lost.is_set():
                say(
                    f"=== {job.id}: another session took the job over (this one was presumed "
                    "dead); its subprocess was stopped and the job is left to that session ==="
                )
                continue
            gaps = check(job) if code == 0 else []
            wall = time.monotonic() - start
            outcome = _settle(queue, job, code, tail, gaps, wall, log, opts, gpu_name, summary,
                              say)  # fmt: skip
        failures_in_row = 0 if outcome == "done" else failures_in_row + 1
        if outcome == "failed" and failures_in_row >= opts.max_consecutive_failures:
            summary.stop_reason = f"{failures_in_row} failures in a row; check the logs"
            break
    say(f"runner ({opts.resource}) stopped: {summary.stop_reason}")
    return summary


def _claim_first(
    queue: JobQueue,
    runnable: Sequence[TodoEntry],
    opts: RunnerOptions,
    session: str,
    gpu_name: str | None,
    sleep: Callable[[float], None],
) -> tuple[TodoEntry | None, claims.Claim | None]:
    """Claim the first runnable job another runner has not taken. After winning a claim the
    queue is read again: a job another runner finished meanwhile is released and skipped."""
    for job in runnable:
        claim = claims.try_claim(queue.dir, job.id, session, opts.host, gpu_name, opts.stale_s,
                                 opts.settle_s, sleep)  # fmt: skip
        if claim is None:
            continue
        if job.id in {e.id for e in queue.load().todo}:
            return job, claim
        claims.release(queue.dir, claim, "already settled")
    return None, None


def _settle(
    queue: JobQueue,
    job: TodoEntry,
    code: int,
    tail: list[str],
    gaps: list[str],
    wall: float,
    log: Path,
    opts: RunnerOptions,
    gpu_name: str | None,
    summary: RunSummary,
    say: Callable[[str], None],
) -> str:
    """Record a finished attempt; returns done or failed."""
    if code == CHECK_STOP_EXIT and job.kind == "check":
        # the check's "STOP: <lineage>: <task>/<decoder>: <why>" lines, one per finding
        reasons = [line.removeprefix("STOP: ").split(": ", 1)[-1]
                   for line in tail if line.startswith("STOP: ")]  # fmt: skip
        queue.mark_done(job, wall, opts.host, gpu_name)
        queue.add_stop(StopEntry(lineage=job.lineage, by=job.id, time=now_iso(),
                                 reasons=reasons))  # fmt: skip
        summary.done.append(job.id)
        summary.stopped.append(job.lineage)
        say(f"!!! {job.id}: sanity check failed; lineage {job.lineage} STOPPED: its later "
            f"generation jobs are held. {reasons[0] if reasons else ''}")  # fmt: skip
        return "done"
    if code == 0 and not gaps:
        queue.mark_done(job, wall, opts.host, gpu_name)
        summary.done.append(job.id)
        say(f"=== {job.id}: done in {wall / 60:.1f} min ===")
        return "done"
    message = (
        _error_message(tail, code)
        if code
        else f"exited 0 but its outputs are incomplete: {gaps[0]}"
        + (f" (+{len(gaps) - 1} more units)" if len(gaps) > 1 else "")
    )
    error = ErrorInfo(
        time=now_iso(),
        host=opts.host,
        gpu=gpu_name,
        exit_code=code,
        message=message[:300],
        log=str(log),
        log_tail=tail,
    )
    moved = queue.record_failure(job, error, opts.max_attempts)
    (summary.failed if moved else summary.retried).append(job.id)
    where = "moved to jobs_failed.yaml" if moved else "will be retried"
    say(f"=== {job.id}: exit {code} ({error.message}); {where}. Log: {log} ===")
    return "failed"


def _error_message(tail: Sequence[str], code: int) -> str:
    """The last line that looks like an error, else the last line of output."""
    for line in reversed(tail):
        s = line.strip()
        if s and (("Error" in s or "error:" in s or "Exception" in s) and not s.startswith("#")):
            return s[:300]
    return (tail[-1].strip()[:300] if tail else "") or f"exit code {code}, no output"


def _idle_reason(sel: Selection) -> str:
    if sel.leased:
        return f"only jobs claimed by other sessions remain ({len(sel.leased)})"
    if sel.blocked:
        failed = sum(r.startswith("blocked") for _, r in sel.blocked)
        held = sum(r.startswith("stopped") for _, r in sel.blocked)
        big = sum(r.startswith("gpu:") for _, r in sel.blocked)
        why = (
            f"nothing runnable: {len(sel.blocked) - failed - held - big} waiting for other jobs, "
            f"{failed} blocked by failed jobs"
        )
        why += f", {held} held by stopped lineages" if held else ""
        return why + (f", {big} left for a larger GPU (an A100 runtime)" if big else "")
    if sel.elsewhere:
        return (f"no jobs left for this runtime ({len(sel.elsewhere)} GPU jobs run on another "
                "platform: Modal)")  # fmt: skip
    return "no jobs left for this runtime"
