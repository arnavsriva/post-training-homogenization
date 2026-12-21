"""Is a job's output complete? Checked from the manifests before a job moves to done (D-074).

A stage exits 0 only when every shard in scope is complete, but a job is marked done on that
check alone no more: the runner (and the Modal sync, which marks Modal's generate jobs done on
the Drive side) reads the unit manifests the job should have produced.
- generate (and copies): every unit of the model's formats x tasks x decoders has a manifest
  whose shards cover its prompts (the first `limit` for a --limit job), with the files at the
  recorded sizes;
- verify: every generation shard of a task with a verifier has its verdict shard;
- metrics: every generation shard has its metric shard;
- check: the report file exists.
Only configs and manifests are read: no dataset, no model, no Hub call.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from homog.generate.cli import default_config_dir
from homog.generate.config import CHECKS_DIR, METRICS_DIR, RESERVED_RUN_NAME, load_experiment
from homog.generate.plan import resolve_model
from homog.generate.shards import MANIFEST, shard_paths
from homog.jobs.queue import Job
from homog.models.registry import load_dataset_registry, load_model_registry

VERDICTS_DIR = RESERVED_RUN_NAME
# The tasks homog.verify grades (its VERIFIER_OF_TASK; NoveltyBench is scored by metrics only).
# Kept here so that this module does not import the verifiers' sandbox stack.
VERIFIED_TASKS = frozenset({"humanevalplus", "mbppplus", "math500"})


@dataclass(frozen=True)
class ExpectedUnit:
    rel: Path  # <run>/<model dir>/<task dir>/<decoder>
    task: str


def expected_units(job: Job, repo: Path) -> list[ExpectedUnit]:
    """The generation units a job's model covers, relative to the output root."""
    path = repo / job.experiment
    config = load_experiment(path)
    config_dir = default_config_dir(path)
    models = load_model_registry(config_dir / "models.yaml")
    datasets = load_dataset_registry(config_dir / "datasets.yaml")
    ref = next(r for r in config.models if f"{r.lineage}/{r.stage or r.checkpoint}" == job.model)
    spec = resolve_model(ref, models)
    decoders = job.decoders or config.decoders_for(ref)
    out = []
    for fmt in spec.formats:
        for t in config.tasks:
            if t.task not in config.tasks_for(ref):
                continue
            entry = datasets.get(t.task)
            split, _ = entry.split_file(t.split)
            task_dir = t.task if entry.is_default_split(split) else f"{t.task}-{split}"
            for d in decoders:
                out.append(ExpectedUnit(Path(config.name, spec.slug_for(fmt), task_dir, d), t.task))
    return out


def _manifest(unit_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((unit_dir / MANIFEST).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _files_ok(unit_dir: Path, index: int, entry: dict[str, Any]) -> bool:
    for path, meta in zip(shard_paths(unit_dir, index), (entry.get("jsonl"), entry.get("npz")),
                          strict=True):  # fmt: skip
        if meta is None:
            continue
        if not path.exists() or path.stat().st_size != meta["size"]:
            return False
    return True


def generation_gaps(unit_dir: Path, limit: int | None) -> list[str]:
    """Why a generation unit is incomplete ([] if complete)."""
    manifest = _manifest(unit_dir)
    if manifest is None:
        return ["no manifest"]
    fp = manifest["fingerprint"]
    n = int(fp["n_prompts"])
    planned = n if limit is None else min(limit, n)
    size = int(fp["shard_size"])
    gaps = []
    for i in range(math.ceil(planned / size)):
        entry = manifest["shards"].get(f"{i:04d}")
        want = min(size, planned - i * size)
        if entry is None or len(entry["prompt_ids"]) < want:
            gaps.append(f"shard {i} missing")
        elif not _files_ok(unit_dir, i, entry):
            gaps.append(f"shard {i} files differ from the manifest")
    return gaps


def derived_gaps(gen_dir: Path, derived_dir: Path) -> list[str]:
    """Generation shards without their verdict or metric shard."""
    gen = _manifest(gen_dir)
    if gen is None:
        return ["no generation manifest"]
    derived = _manifest(derived_dir)
    if derived is None:
        return ["no manifest"]
    gaps = []
    for key in sorted(gen["shards"]):
        entry = derived["shards"].get(key)
        if entry is None:
            gaps.append(f"shard {int(key)} missing")
        elif not _files_ok(derived_dir, int(key), entry):
            gaps.append(f"shard {int(key)} files differ from the manifest")
    return gaps


def job_gaps(job: Job, root: Path, repo: Path) -> list[str]:
    """What is missing from a job's outputs ([] when complete), one line per unit."""
    if job.kind == "check":
        config = load_experiment(repo / job.experiment)
        tag = "" if job.decoders is None else "@" + "+".join(job.decoders)
        report = root / CHECKS_DIR / config.name / f"{job.model.replace('/', '__')}{tag}.json"
        return [] if report.exists() else [f"no report {report}"]
    out = []
    for unit in expected_units(job, repo):
        gen_dir = root / unit.rel
        if job.kind == "generate":
            gaps = generation_gaps(gen_dir, job.limit)
        elif job.kind == "verify":
            if unit.task not in VERIFIED_TASKS:
                continue
            gaps = derived_gaps(gen_dir, root / VERDICTS_DIR / unit.rel)
        else:
            gaps = derived_gaps(gen_dir, root / METRICS_DIR / unit.rel)
        if gaps:
            out.append(f"{unit.rel}: {', '.join(gaps[:3])}" + (" ..." if len(gaps) > 3 else ""))
    return out
