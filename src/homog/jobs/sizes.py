"""Planned size of each generate job, for the Colab GPU runner's preference (D-074).

est_tokens = sum over the job's cells of prompts x k x the cell's token budget: the output it
would write if every sample ran to its cap. It ranks jobs (largest first on an A100, smallest
first on an L4); it is not a cost projection (scripts/status.py is). Reading the task data is
the only expensive step, and it is done once per experiment.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from homog.generate.cli import default_config_dir
from homog.generate.config import load_experiment
from homog.generate.plan import context_length, resolve_model, task_max_new_tokens
from homog.generate.runner import default_services, load_registries, select_tasks
from homog.jobs.queue import Job


def annotate_sizes(jobs: Sequence[Job], repo: Path) -> tuple[list[Job], str]:
    """The jobs with est_tokens set on generate jobs; a note if the data could not be read."""
    cache: dict[str, tuple | None] = {}
    out: list[Job] = []
    failed: list[str] = []
    for job in jobs:
        if job.kind != "generate" or job.reuse_only:
            out.append(job)
            continue
        if job.experiment not in cache:
            try:
                path = repo / job.experiment
                config = load_experiment(path)
                regs = load_registries(default_config_dir(path))
                cache[job.experiment] = (
                    config,
                    regs,
                    select_tasks(config, regs, default_services(config)),
                )
            except Exception as exc:  # offline, or a dataset not cached: plan order only
                failed.append(f"{job.experiment}: {type(exc).__name__}")
                cache[job.experiment] = None
        if cache[job.experiment] is None:
            out.append(job)
            continue
        config, regs, tasks = cache[job.experiment]
        ref = next(r for r in config.models
                   if f"{r.lineage}/{r.stage or r.checkpoint}" == job.model)  # fmt: skip
        spec = resolve_model(ref, regs.models)
        decs = job.decoders or config.decoders_for(ref)
        total = 0.0
        for td in tasks.values():
            if td.task not in config.tasks_for(ref):
                continue
            n = len(td.prompts) if job.limit is None else min(job.limit, len(td.prompts))
            cap = task_max_new_tokens(config, td, spec) or context_length(config, spec)
            total += n * config.k * cap * len(decs) * len(spec.formats)
        out.append(job.model_copy(update={"est_tokens": total}))
    note = ""
    if failed:
        note = ("no size estimate (GPU runners keep plan order) for "
                + "; ".join(sorted(set(failed))))  # fmt: skip
    return out, note
