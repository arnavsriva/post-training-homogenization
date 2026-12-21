"""The Drive queue's side of a sync (D-075, D-076).

After Modal's shards reach Drive:
- each Modal generate job whose outputs are now complete on Drive is marked done, so its
  verify, check and metrics jobs (CPU, run on the Drive side) become runnable;
- each job the Modal share handed over (modal/rejected/, synced down) is moved to the Colab
  queue (queue/platform_moves.yaml), where the Colab GPU runner takes it after its own jobs;
- the pending-copy jobs (reuse-only copies of Colab's Olmo core shards, D-063) whose source is
  done are run.
Units whose job holds a live claim on Drive are left out of the sync: their writer is running.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from homog.generate.config import QUEUE_DIR
from homog.jobs import claims
from homog.jobs.complete import expected_units, job_gaps
from homog.jobs.queue import JobQueue, MoveEntry, now_iso
from homog.jobs.runner import RunnerOptions, run_queue
from homog.modal_share.ledger import read_ledger


def live_units(drive_root: Path, repo: Path) -> set[str]:
    """Unit dirs (generation, verdicts, metrics) of jobs a live session holds on Drive."""
    qdir = drive_root / QUEUE_DIR
    if not qdir.exists():
        return set()
    out: set[str] = set()
    now = datetime.now(UTC)
    host = ""
    for e in JobQueue(qdir).load().todo:
        c = claims.current_claim(qdir, e.id)
        if c is None or not claims.is_live(c, host, now, claims.STALE_S):
            continue
        for u in expected_units(e, repo):
            rel = u.rel.as_posix()
            out |= {rel, f"verdicts/{rel}", f"metrics/{rel}"}
    return out


def apply_modal_state(drive_root: Path, repo: Path) -> list[str]:
    """Mark finished Modal jobs done and move the handed-over ones to Colab."""
    qdir = drive_root / QUEUE_DIR
    if not qdir.exists():
        return [f"no queue at {qdir}: seed it first (python -m homog.jobs seed --plan ...)"]
    queue = JobQueue(qdir)
    ledger = read_ledger(drive_root)
    lines = []
    for e in queue.load().todo:
        if e.kind != "generate" or e.resource != "gpu" or e.id not in ledger.jobs:
            continue
        held = ledger.jobs[e.id]
        if held.state(ledger.now) != "done":
            continue
        gaps = job_gaps(e, drive_root, repo)
        if gaps:
            lines.append(f"{e.id}: done on Modal, not yet complete on Drive ({gaps[0]})")
            continue
        gpu = next((c.get("gpu_name") for c in reversed(held.calls) if c.get("gpu_name")), None)
        queue.mark_done(e, held.gpu_s, "modal", gpu)
        lines.append(f"{e.id}: done (Modal, {gpu}, ${held.cost_usd:.2f})")
    todo = {e.id for e in queue.load().todo}
    moves = []
    for jid, j in sorted(ledger.jobs.items()):
        if j.rejected is not None and jid in todo and j.state(ledger.now) == "moved":
            why = f"Modal: {j.rejected.get('reason', '')}"
            moves.append(
                MoveEntry(job_id=jid, reason=why, time=j.rejected.get("time") or now_iso())
            )
    for m in queue.add_moves(moves):
        lines.append(f"{m.job_id}: moved to the Colab queue ({m.reason})")
    return lines


def pending_copies(drive_root: Path) -> tuple[list[str], list[str]]:
    """(runnable, waiting) reuse-only copy jobs: runnable once their source jobs are done."""
    qdir = drive_root / QUEUE_DIR
    if not qdir.exists():
        return [], []
    state = JobQueue(qdir).load()
    done = state.done_ids()
    runnable, waiting = [], []
    for e in state.todo:
        if e.kind == "generate" and e.reuse_only:
            (runnable if all(a in done for a in e.after) else waiting).append(e.id)
    return runnable, waiting


def fill_pending_copies(
    drive_root: Path, repo: Path, say: Callable[[str], None] = print
) -> list[str]:
    """Run the pending-copy jobs whose Colab sources are done."""
    runnable, _ = pending_copies(drive_root)
    if not runnable:
        return []
    opts = RunnerOptions(resource="cpu", repo_root=repo, output_root=drive_root, wait_s=0.0,
                         only_ids=frozenset(runnable))  # fmt: skip
    summary = run_queue(JobQueue(drive_root / QUEUE_DIR), opts, None, say=say)
    return summary.done


def modal_summary(drive_root: Path) -> dict[str, object]:
    ledger = read_ledger(drive_root)
    return {"spent_usd": round(ledger.spent_usd, 2), "states": ledger.by_state(),
            "launch": ledger.launch}  # fmt: skip


def dumps(d: object) -> str:
    return json.dumps(d, indent=1, sort_keys=True, default=str)
