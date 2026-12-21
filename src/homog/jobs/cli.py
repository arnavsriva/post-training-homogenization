"""`python -m homog.jobs`: the job queue on Drive (D-055).

    seed   --plan configs/queue.yaml [--group NAME ...] [--prune] [--limit N]
           queue a plan's jobs in plan order (D-062); todo is reordered to the plan
    seed   --experiment configs/experiments/pilot.yaml [--experiment ...]
           add each experiment's jobs that are not queued yet (idempotent)
    status show todo (runnable, waiting, claimed, on Modal), failed (with the error) and done
    run    --resource gpu|cpu [--platform colab] [--max-jobs N] [--no-wait] [--settle-s S]
           run this runtime's jobs in order until none is runnable; a GPU runner takes only
           its platform's jobs (D-072) and claims each one exclusively (D-074)
    retry  [JOB_ID ...]  move failed jobs (default: all) back to the front of todo
    unlock JOB_ID        free a job claimed by a dead session (a newer, released claim)
    unstop LINEAGE       release a lineage a sanity check stopped (D-066), after the fix
    move   (JOB_ID ... | --group G ... | --all-modal) --reason TEXT
           hand Modal jobs to the Colab queue (D-075: the 36-hour fallback, or by hand)
    smoke  --plan configs/queue.yaml [--dir outputs/smoke_queue] [--limit 2]
           write a CPU copy of the plan with every model replaced by the tiny test model and
           queue it under <dir>/out (D-068); then `run --resource cpu` runs all of it

The queue lives in <output_root>/queue/ (--queue-dir overrides). The output root is
--output-root or $HOMOG_OUTPUT_ROOT; stage subprocesses write there too.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from homog.generate.config import QUEUE_DIR
from homog.jobs.claims import break_claim, claim_dir
from homog.jobs.gpu import large_model_check, query_gpu
from homog.jobs.plan import experiment_jobs, plan_jobs
from homog.jobs.queue import FAILED_FILE, JobQueue, MoveEntry, now_iso
from homog.jobs.runner import RunnerOptions, run_queue, select_jobs
from homog.jobs.sizes import annotate_sizes
from homog.jobs.smoke import write_smoke_configs
from homog.platform import detect_platform


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m homog.jobs", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--output-root", type=Path, default=None, help="default: $HOMOG_OUTPUT_ROOT")
    p.add_argument("--queue-dir", type=Path, default=None, help="default: <output_root>/queue")
    p.add_argument("--repo-root", type=Path, default=Path.cwd(), help="default: the cwd")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("seed", help="queue the jobs of a plan or of experiment configs")
    how = s.add_mutually_exclusive_group(required=True)
    how.add_argument("--plan", type=Path, help="queue plan, e.g. configs/queue.yaml")
    how.add_argument("--experiment", action="append", type=Path)
    s.add_argument("--group", action="append", help="only these plan groups (repeatable)")
    s.add_argument("--prune", action="store_true", help="drop todo jobs the plan does not list")
    s.add_argument("--limit", type=int, default=None, help="first N prompts per task (smoke)")
    s.add_argument("--no-sizes", action="store_true",
                   help="skip the size estimate (it reads the task data)")  # fmt: skip
    sub.add_parser("status", help="show the queue")
    r = sub.add_parser("run", help="run queued jobs")
    r.add_argument("--resource", choices=["gpu", "cpu"], required=True)
    r.add_argument("--platform", choices=["colab", "modal", "local"], default=None,
                   help="GPU runner's platform (default: detected; local: colab)")  # fmt: skip
    r.add_argument("--max-jobs", type=int, default=None)
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="verification")
    r.add_argument("--no-wait", action="store_true", help="never wait for other sessions' claims")
    r.add_argument("--settle-s", type=float, default=None,
                   help="re-read a new claim after S s (default: 20 on Drive, else 0)")  # fmt: skip
    t = sub.add_parser("retry", help="move failed jobs back to todo")
    t.add_argument("job_ids", nargs="*")
    u = sub.add_parser("unlock", help="free a job claimed by a dead session")
    u.add_argument("job_id")
    mv = sub.add_parser("move", help="hand Modal jobs to the Colab queue")
    mv.add_argument("job_ids", nargs="*")
    mv.add_argument("--group", action="append", default=[])
    mv.add_argument("--all-modal", action="store_true")
    mv.add_argument("--reason", required=True)
    us = sub.add_parser("unstop", help="release a stopped lineage")
    us.add_argument("lineage")
    sm = sub.add_parser("smoke", help="queue a CPU smoke copy of a plan (tiny model)")
    sm.add_argument("--plan", type=Path, required=True)
    sm.add_argument("--dir", type=Path, default=Path("outputs/smoke_queue"))
    sm.add_argument("--limit", type=int, default=2)
    sm.add_argument("--max-new-tokens", type=int, default=48)
    return p


def _roots(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.command == "smoke" and args.output_root is None:
        args.output_root = args.dir / "out"
    root = args.output_root or (
        Path(os.environ["HOMOG_OUTPUT_ROOT"]) if os.environ.get("HOMOG_OUTPUT_ROOT") else None
    )
    if root is None:
        raise SystemExit("set --output-root or HOMOG_OUTPUT_ROOT")
    return root, args.queue_dir or root / QUEUE_DIR


def print_status(queue: JobQueue, repo_root: Path, root: Path) -> None:
    state = queue.load()
    stops = {s.lineage: s for s in queue.stops()}
    print(f"queue {queue.dir}: {len(state.todo)} todo, {len(state.done)} done, "
          f"{len(state.failed)} failed")  # fmt: skip
    for s in stops.values():
        print(f"!!! STOPPED lineage {s.lineage} by {s.by} at {s.time}: its generation jobs are "
              f"held; `python -m homog.jobs unstop {s.lineage}` after the fix")  # fmt: skip
        for r in s.reasons:
            print(f"      {r}")
    if state.todo:
        print("TODO (in run order)")
        for resource in ("gpu", "cpu"):
            opts = RunnerOptions(resource=resource, repo_root=repo_root, output_root=root)  # type: ignore[arg-type]
            sel = select_jobs(state, opts, queue.dir, stops)
            rows = [(e, "runnable") for e in sel.runnable]
            rows += [(e, f"claimed by {h}") for e, h in sel.leased]
            rows += list(sel.blocked)
            rows += [(e, "on Modal (modal_app.py; marked done by the sync)")
                     for e, _ in sel.elsewhere if e.platform == "modal"]  # fmt: skip
            order = {e.id: i for i, e in enumerate(state.todo)}
            for e, why in sorted(rows, key=lambda r: order[r[0].id]):
                again = f", attempt {e.attempts + 1}" if e.attempts else ""
                if e.min_gpu_memory_gb and resource == "gpu":
                    again += f"; needs a >= {e.min_gpu_memory_gb:g} GB GPU (A100)"
                if e.moved:
                    again += f"; moved from Modal: {e.moved}"
                print(f"  [{e.resource}] {e.id}: {why}{again}")
    if state.failed:
        print(f"FAILED (`python -m homog.jobs retry` moves them back; details in {FAILED_FILE})")
        for f in state.failed:
            print(f"  {f.id}: exit {f.error.exit_code} on {f.error.gpu or 'CPU'} at "
                  f"{f.error.time} after {f.attempts} attempts: {f.error.message}")  # fmt: skip
            print(f"    log: {f.error.log}")
    if state.done:
        print("DONE")
        for d in state.done:
            print(f"  {d.id}: {d.wall_s / 60:.1f} min on {d.gpu or 'CPU'} ({d.finished})")


def _on_drive(path: Path) -> bool:
    """A Google Drive mount (Colab's /content/drive, Drive for desktop's CloudStorage)."""
    p = str(path.resolve())
    return p.startswith("/content/drive") or "/CloudStorage/GoogleDrive" in p


def _move(queue: JobQueue, args: argparse.Namespace) -> int:
    state = queue.load()
    modal = [e for e in state.todo if e.resource == "gpu" and e.platform == "modal"]
    chosen = [e for e in modal if args.all_modal or e.id in args.job_ids or e.group in args.group]
    unknown = set(args.job_ids) - {e.id for e in modal}
    if unknown:
        raise SystemExit(f"not Modal GPU jobs in todo: {sorted(unknown)}")
    new = queue.add_moves([MoveEntry(job_id=e.id, reason=args.reason, time=now_iso())
                           for e in chosen])  # fmt: skip
    print(f"{len(new)} Modal jobs moved to the Colab queue (after its own jobs):")
    for m in new:
        print(f"  {m.job_id}")
    print(
        "If the Modal share is still running, stop it first (`modal app stop homog`), or a job "
        "may run on both: harmless for the results (idempotent shards), not for the budget."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root, qdir = _roots(args)
    queue = JobQueue(qdir)
    repo = args.repo_root.resolve()
    if args.command == "smoke":
        plan = write_smoke_configs(repo / args.plan, repo / args.dir / "configs",
                                   args.max_new_tokens)  # fmt: skip
        jobs = plan_jobs(plan, repo, limit=args.limit)
        added, _ = queue.seed_ordered(jobs, prune=True)
        print(f"smoke plan {plan.relative_to(repo)}: {len(jobs)} jobs ({len(added)} new) in {qdir}")
        print(f"run them: python -m homog.jobs --output-root {root} run --resource cpu")
        return 0
    if args.command == "seed":
        if args.plan is not None:
            jobs = plan_jobs(repo / args.plan, repo, limit=args.limit, groups=args.group)
            if not args.no_sizes:
                jobs, note = annotate_sizes(jobs, repo)
                if note:
                    print(note)
            added, outside = queue.seed_ordered(jobs, prune=args.prune)
            print(f"{len(added)} of {len(jobs)} plan jobs added to {qdir}; todo follows the plan")
            for j in added:
                print(f"  + {j.id}")
            if outside:
                verb = (
                    "dropped" if args.prune else "kept after the plan's jobs (--prune drops them)"
                )
                print(f"{len(outside)} todo jobs are not in the plan, {verb}:")
                for i in outside:
                    print(f"  ? {i}")
            return 0
        jobs = [j for exp in args.experiment for j in experiment_jobs(repo / exp, repo, args.limit)]
        added = queue.seed(jobs)
        print(f"{len(added)} of {len(jobs)} jobs added to {qdir} (the rest were queued already)")
        for j in added:
            print(f"  + {j.id}")
        return 0
    if args.command == "unstop":
        gone = queue.remove_stop(args.lineage)
        print(f"lineage {args.lineage} released (stopped by {gone.by})" if gone else
              f"lineage {args.lineage} is not stopped")  # fmt: skip
        return 0
    if args.command == "status":
        print_status(queue, repo, root)
        return 0
    if args.command == "retry":
        try:
            moved = queue.retry(args.job_ids or None)
        except KeyError as exc:
            raise SystemExit(str(exc)) from None
        print(f"{len(moved)} jobs back in todo: {moved}")
        return 0
    if args.command == "unlock":
        old = break_claim(qdir, args.job_id, os.uname().nodename)
        print(f"freed {args.job_id} (claim history: {claim_dir(qdir, args.job_id)}); it was held "
              f"by {old.session}" if old else f"{args.job_id}: no live claim")  # fmt: skip
        return 0
    if args.command == "move":
        return _move(queue, args)
    gpu = query_gpu()
    if args.resource == "gpu":
        print(large_model_check(gpu)[1])
    platform = args.platform or detect_platform()
    settle = args.settle_s if args.settle_s is not None else (20.0 if _on_drive(qdir) else 0.0)
    opts = RunnerOptions(
        resource=args.resource,
        repo_root=repo,
        output_root=root,
        workers=args.workers,
        max_jobs=args.max_jobs,
        wait_s=0.0 if args.no_wait else RunnerOptions.wait_s,
        settle_s=settle,
        platform="colab" if platform == "local" else platform,
    )
    summary = run_queue(queue, opts, gpu)
    print(f"done {len(summary.done)}, failed {len(summary.failed)}, "
          f"to retry {len(summary.retried)}")  # fmt: skip
    for lineage in summary.stopped:
        print(f"!!! lineage {lineage} STOPPED by a sanity check; see the check's log")
    print_status(queue, repo, root)
    return 0 if not summary.failed and not summary.stop_reason.startswith("GPU refused") else 1


if __name__ == "__main__":
    sys.exit(main())
