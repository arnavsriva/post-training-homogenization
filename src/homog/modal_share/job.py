"""One Modal job in its GPU container (D-075): the unchanged stage CLI as a subprocess, metered.

The call writes its ledger record (modal/ledger/<job>/<stamp>.json) at the start and every
heartbeat: GPU seconds, CPU and memory seconds at what the container reserves (or the peak
used, if larger) and their dollars. Past its allowance, or near the container's timeout, the
job is stopped; its finished shards stay. A job that exits 0 is done only once its manifests
are complete (homog.jobs.complete). A failed or incomplete attempt is retried while attempts
and allowance remain. Whatever is not done at the end is handed to the Colab queue
(modal/rejected/<job>.json), and the Colab runner resumes it from its shards after the sync.

The Volume is committed every few minutes, so a container that dies loses at most that much.
Everything Modal-specific (commit, GPU name) is passed in.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from homog.generate.usage import USAGE_DIR, USAGE_FILE_ENV
from homog.jobs.complete import job_gaps
from homog.jobs.queue import Job
from homog.jobs.runner import RunnerOptions, job_command
from homog.modal_share.ledger import (
    call_path,
    job_key,
    log_path,
    now_iso,
    rejected_path,
    stamp_now,
    write_call,
    write_once,
)
from homog.modal_share.settings import ModalSettings

TIMEOUT_MARGIN_S = 1800.0  # stop this long before Modal's timeout, to commit and hand over


@dataclass(frozen=True)
class JobSpec:
    job: Job
    output_root: str  # relative to the Volume: "" for the real layout, or the test's root
    projected_usd: tuple[float, float]
    allowance_usd: float
    hand_over: bool = True  # write modal/rejected/ for what is not done (not for the test)

    def to_dict(self) -> dict[str, Any]:
        return {"job": self.job.model_dump(mode="json"), "output_root": self.output_root,
                "projected_usd": list(self.projected_usd), "allowance_usd": self.allowance_usd,
                "hand_over": self.hand_over}  # fmt: skip

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> JobSpec:
        return cls(Job.model_validate(d["job"]), d["output_root"], tuple(d["projected_usd"]),
                   float(d["allowance_usd"]), bool(d.get("hand_over", True)))  # fmt: skip


def modal_command(job: Job, repo: Path, output_root: Path) -> list[str]:
    """The Colab runner's command for the job, plus --keep-cache: the model cache is a Volume
    shared by the jobs, downloaded once (D-075)."""
    opts = RunnerOptions(resource="gpu", repo_root=repo, output_root=output_root,
                         python=sys.executable)  # fmt: skip
    cmd = job_command(job, opts)
    if job.kind == "generate":
        cmd.append("--keep-cache")
    return cmd


def peak_memory_gib() -> float | None:
    """The container's peak memory: cgroup v2, else v1, else (Modal's sandbox exposes neither)
    the largest finished child's peak RSS, a lower bound; None off Linux."""
    for p in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            return int(Path(p).read_text().strip()) / 2**30
        except (OSError, ValueError):
            continue
    if sys.platform.startswith("linux"):
        import resource

        kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # KiB on Linux
        return kib / 2**20 if kib else None
    return None


def usage_rel(job: Job, stamp: str) -> str:
    return f"{USAGE_DIR}/modal/{job_key(job.id)}__{stamp}.jsonl"


def throughput(usage_file: Path) -> dict[str, Any]:
    """Output tokens per second over the generated shards in a usage log."""
    tok = wall = 0.0
    n = 0
    if usage_file.exists():
        for line in usage_file.read_text(encoding="utf-8").splitlines():
            u = json.loads(line)
            if u.get("event") == "shard" and not u.get("reused_from") and u.get("wall_s"):
                tok += u.get("output_tokens") or 0
                wall += u["wall_s"]
                n += 1
    return {"shards": n, "output_tokens": int(tok), "generate_s": round(wall, 1),
            "tokens_per_s": round(tok / wall, 1) if wall else None}  # fmt: skip


def run_modal_job(
    spec: JobSpec,
    volume_root: Path,
    repo: Path,
    settings: ModalSettings,
    gpu_name: str | None,
    commit: Callable[[], None],
    heartbeat_s: float = 60.0,
    commit_every_s: float = 300.0,
    poll_s: float = 5.0,
    popen: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
    check: Callable[[Job, Path, Path], list[str]] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run the job's attempts in this container; returns the final ledger record."""
    job = spec.job
    out_root = volume_root / spec.output_root if spec.output_root else volume_root
    gpu = settings.gpu_type(gpu_name)
    if gpu is None:
        raise RuntimeError(f"GPU {gpu_name!r} is not priced in configs/modal.yaml")
    stamp = stamp_now()
    rec_path = call_path(volume_root, job.id, stamp)
    usage_file = out_root / usage_rel(job, stamp)
    c = settings.gpu_container
    assert c.timeout_h is not None
    deadline = c.timeout_h * 3600 - TIMEOUT_MARGIN_S
    rec: dict[str, Any] = {
        "job_id": job.id, "output_root": spec.output_root, "started": now_iso(),
        "heartbeat": now_iso(), "status": "running", "gpu_name": gpu_name, "gpu_type": gpu,
        "cpu_reserved": c.cpu, "memory_gib_reserved": c.memory_gib, "gpu_s": 0.0,
        "cpu_core_s": 0.0, "memory_gib_s": 0.0, "peak_memory_gib": None, "cost_usd": 0.0,
        "projected_usd": list(spec.projected_usd), "allowance_usd": spec.allowance_usd,
        "attempts": [], "usage_file": str(usage_file.relative_to(volume_root)),
        "log": str(log_path(volume_root, job.id, stamp).relative_to(volume_root)),
        "prices": settings.prices.model_dump(), "platform": "modal",
    }  # fmt: skip
    start = clock()

    def meter() -> None:
        elapsed = clock() - start
        peak = peak_memory_gib()
        mem = max(c.memory_gib, peak or 0.0)
        rec.update(heartbeat=now_iso(), gpu_s=round(elapsed, 1),
                   cpu_core_s=round(elapsed * c.cpu, 1), memory_gib_s=round(elapsed * mem, 1),
                   peak_memory_gib=round(peak, 2) if peak is not None else None,
                   cost_usd=round(elapsed * settings.gpu_job_rate_per_s(gpu, peak), 4))  # fmt: skip
        write_call(rec_path, rec)

    meter()
    commit()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HOMOG_OUTPUT_ROOT": str(out_root),
           "HOMOG_PLATFORM": "modal", USAGE_FILE_ENV: usage_rel(job, stamp)}  # fmt: skip
    cmd = modal_command(job, repo, out_root)
    check = check or (lambda j, root, r: job_gaps(j, root, r))
    status = "failed"
    log = log_path(volume_root, job.id, stamp)
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, settings.max_attempts + 1):
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"# {now_iso()} attempt {attempt} on {gpu_name}: {' '.join(cmd)}\n")
            fh.flush()
            proc = popen(cmd, cwd=repo, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
            code, stopped = _watch(proc, rec, spec, deadline, start, clock, meter, commit,
                                   heartbeat_s, commit_every_s, poll_s)  # fmt: skip
            fh.write(f"# {now_iso()} exit {code}\n")
        gaps = check(job, out_root, repo) if code == 0 and not stopped else []
        status = stopped or ("done" if code == 0 and not gaps else
                             "incomplete" if code == 0 else "failed")  # fmt: skip
        rec["attempts"].append({"attempt": attempt, "exit_code": code, "status": status,
                                "gaps": gaps[:5], "ended": now_iso()})  # fmt: skip
        meter()
        commit()
        if status in ("done", "stopped_allowance", "stopped_timeout"):
            break
    rec["status"] = status
    rec["ended"] = now_iso()
    rec["throughput"] = throughput(usage_file)
    meter()
    if status != "done" and spec.hand_over:
        why = (f"{status} on Modal ({gpu_name}) after {len(rec['attempts'])} attempts; "
               f"${rec['cost_usd']:.2f} spent")  # fmt: skip
        write_once(
            rejected_path(volume_root, job.id),
            {"job_id": job.id, "to": "colab", "time": now_iso(), "reason": why},
        )
    commit()
    return rec


def _watch(
    proc: subprocess.Popen[str],
    rec: dict[str, Any],
    spec: JobSpec,
    deadline: float,
    start: float,
    clock: Callable[[], float],
    meter: Callable[[], None],
    commit: Callable[[], None],
    heartbeat_s: float,
    commit_every_s: float,
    poll_s: float,
) -> tuple[int, str | None]:
    """Wait for the subprocess, metering it; stop it past the allowance or the deadline."""
    last_beat = last_commit = clock()
    stopped: str | None = None
    while True:
        code = proc.poll()
        if code is not None:
            return code, stopped
        time.sleep(poll_s)
        now = clock()
        if now - last_beat >= heartbeat_s:
            meter()
            last_beat = now
            if stopped is None and rec["cost_usd"] > spec.allowance_usd:
                stopped = "stopped_allowance"
            elif stopped is None and now - start > deadline:
                stopped = "stopped_timeout"
            if stopped:
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if now - last_commit >= commit_every_s:
            commit()
            last_commit = now


def summarize_call(rec: Mapping[str, Any]) -> list[str]:
    t = rec.get("throughput") or {}
    return [
        f"job {rec['job_id']}: {rec['status']} on {rec.get('gpu_name')} "
        f"({len(rec.get('attempts', []))} attempt(s))",
        f"  metered: {rec['gpu_s'] / 60:.1f} GPU-min, {rec['cpu_core_s']:.0f} core-s, "
        f"{rec['memory_gib_s']:.0f} GiB-s (peak {rec.get('peak_memory_gib')} GiB) "
        f"= ${rec['cost_usd']:.4f}",
        f"  generated: {t.get('shards')} shards, {t.get('output_tokens')} output tokens in "
        f"{t.get('generate_s')} s = {t.get('tokens_per_s')} tokens/s",
    ]
