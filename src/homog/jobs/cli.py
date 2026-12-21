"""`python -m homog.jobs`: the job queue on Drive (D-055).

    seed   --experiment configs/experiments/pilot.yaml [--experiment ...]
           add each experiment's jobs that are not queued yet (idempotent)
    status show todo (runnable, waiting, leased), failed (with the error) and done
    run    --resource gpu|cpu [--max-jobs N] [--no-wait]
           run this runtime's jobs in order until none is runnable
    retry  [JOB_ID ...]  move failed jobs (default: all) back to the front of todo
    unlock JOB_ID        delete a job's lease (only if the session holding it is dead)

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
from homog.jobs.gpu import large_model_check, query_gpu
from homog.jobs.lease import break_lease, lease_path
from homog.jobs.plan import experiment_jobs
from homog.jobs.queue import FAILED_FILE, JobQueue
from homog.jobs.runner import RunnerOptions, run_queue, select_jobs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m homog.jobs", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--output-root", type=Path, default=None, help="default: $HOMOG_OUTPUT_ROOT")
    p.add_argument("--queue-dir", type=Path, default=None, help="default: <output_root>/queue")
    p.add_argument("--repo-root", type=Path, default=Path.cwd(), help="default: the cwd")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("seed", help="queue the jobs of experiment configs")
    s.add_argument("--experiment", action="append", type=Path, required=True)
    sub.add_parser("status", help="show the queue")
    r = sub.add_parser("run", help="run queued jobs")
    r.add_argument("--resource", choices=["gpu", "cpu"], required=True)
    r.add_argument("--max-jobs", type=int, default=None)
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="verification")
    r.add_argument("--no-wait", action="store_true", help="never wait for other sessions' leases")
    t = sub.add_parser("retry", help="move failed jobs back to todo")
    t.add_argument("job_ids", nargs="*")
    u = sub.add_parser("unlock", help="delete a job's lease")
    u.add_argument("job_id")
    return p


def _roots(args: argparse.Namespace) -> tuple[Path, Path]:
    root = args.output_root or (
        Path(os.environ["HOMOG_OUTPUT_ROOT"]) if os.environ.get("HOMOG_OUTPUT_ROOT") else None
    )
    if root is None:
        raise SystemExit("set --output-root or HOMOG_OUTPUT_ROOT")
    return root, args.queue_dir or root / QUEUE_DIR


def print_status(queue: JobQueue, repo_root: Path, root: Path) -> None:
    state = queue.load()
    print(f"queue {queue.dir}: {len(state.todo)} todo, {len(state.done)} done, "
          f"{len(state.failed)} failed")  # fmt: skip
    if state.todo:
        print("TODO (in run order)")
        for resource in ("gpu", "cpu"):
            opts = RunnerOptions(resource=resource, repo_root=repo_root, output_root=root)  # type: ignore[arg-type]
            sel = select_jobs(state, opts, queue.dir)
            rows = [(e, "runnable") for e in sel.runnable]
            rows += [(e, f"leased by {h}") for e, h in sel.leased]
            rows += list(sel.blocked)
            order = {e.id: i for i, e in enumerate(state.todo)}
            for e, why in sorted(rows, key=lambda r: order[r[0].id]):
                again = f", attempt {e.attempts + 1}" if e.attempts else ""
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root, qdir = _roots(args)
    queue = JobQueue(qdir)
    repo = args.repo_root.resolve()
    if args.command == "seed":
        jobs = [j for exp in args.experiment for j in experiment_jobs(repo / exp, repo)]
        added = queue.seed(jobs)
        print(f"{len(added)} of {len(jobs)} jobs added to {qdir} (the rest were queued already)")
        for j in added:
            print(f"  + {j.id}")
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
        lease = break_lease(qdir, args.job_id)
        print(f"removed {lease_path(qdir, args.job_id)}: {lease}" if lease else "no lease held")
        return 0
    gpu = query_gpu()
    if args.resource == "gpu":
        print(large_model_check(gpu)[1])
    opts = RunnerOptions(
        resource=args.resource,
        repo_root=repo,
        output_root=root,
        workers=args.workers,
        max_jobs=args.max_jobs,
        wait_s=0.0 if args.no_wait else RunnerOptions.wait_s,
    )
    summary = run_queue(queue, opts, gpu)
    print(f"done {len(summary.done)}, failed {len(summary.failed)}, "
          f"to retry {len(summary.retried)}")  # fmt: skip
    print_status(queue, repo, root)
    return 0 if not summary.failed and not summary.stop_reason.startswith("GPU refused") else 1


if __name__ == "__main__":
    sys.exit(main())
