"""The jobs of an experiment set: generate, then verify, check and metrics, per model (D-055,
D-062).

A queue plan (configs/queue.yaml) is an ordered list of groups. Each group takes some models and
decoders of one experiment; a model's decoders in a group become one generate job (one model
load), followed by a verify job, a sanity-check job (D-066) and a metrics job. Decoders whose
samples another experiment already draws (the experiment's `reuse`, D-063) get their own
generate job: a CPU job that copies the source shards (--reuse-only) after the source's own
generate job is done.

The job list is: every generate job in plan order, then each model's verify and check jobs in
plan order, then the metrics jobs. A runner takes the first runnable job of its resource, so the
GPU works through the groups in order, and a CPU runner checks each model as soon as it is
verified, filling the waits with metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from homog.generate.cli import default_config_dir
from homog.generate.config import ExperimentConfig, ModelRef, load_experiment, reuse_sources
from homog.generate.plan import resolve_model
from homog.jobs.queue import Job, Platform, Resource
from homog.models.registry import ModelRegistry, load_model_registry


def model_key(ref: ModelRef) -> str:
    """What every stage CLI's --model takes: lineage/stage or lineage/<checkpoint>."""
    return f"{ref.lineage}/{ref.stage or ref.checkpoint}"


def generation_resource(config: ExperimentConfig) -> Resource:
    if config.backend == "vllm" or config.transformers.device.startswith("cuda"):
        return "gpu"
    return "cpu"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PlanGroup(_Strict):
    name: str
    experiment: str  # YAML, relative to the plan file's directory
    models: tuple[str, ...] | None = None  # lineage/stage keys, in run order; None: all
    decoders: tuple[str, ...] | None = None  # None: each model's own decoders
    optional: bool = False  # run only if the budget allows (status.py reports it apart)
    note: str = ""
    platform: Platform = "colab"  # where its GPU jobs run (D-072)
    # Modal only: launch after the group's predecessors finish, and only if the projected spend
    # still stays under the cap (D-075)
    if_under_cap: bool = False


class QueuePlan(_Strict):
    groups: tuple[PlanGroup, ...]

    @model_validator(mode="after")
    def _unique_names(self) -> QueuePlan:
        names = [g.name for g in self.groups]
        if len(set(names)) != len(names):
            raise ValueError("queue plan group names must be unique")
        bad = [g.name for g in self.groups if g.if_under_cap and g.platform != "modal"]
        if bad:
            raise ValueError(f"groups {bad}: if_under_cap applies to modal groups only")
        return self


def load_plan(path: Path) -> QueuePlan:
    with path.open(encoding="utf-8") as fh:
        return QueuePlan.model_validate(yaml.safe_load(fh))


@dataclass(frozen=True)
class _Gen:
    job: Job
    cells: tuple[tuple[Path, str, str], ...]  # (experiment YAML, model key, decoder)
    sources: tuple[tuple[Path, str, str], ...]  # the cells a reuse job copies from


class _Experiments:
    def __init__(self, repo_root: Path) -> None:
        self.repo = repo_root.resolve()
        self.configs: dict[Path, ExperimentConfig] = {}
        self.models: dict[Path, ModelRegistry] = {}

    def get(self, path: Path) -> tuple[ExperimentConfig, ModelRegistry]:
        path = path.resolve()
        if path not in self.configs:
            self.configs[path] = load_experiment(path)
            reg = default_config_dir(path) / "models.yaml"
            self.models[path] = load_model_registry(reg)
        return self.configs[path], self.models[path]

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.repo).as_posix()


def _refs(config: ExperimentConfig, group: PlanGroup) -> list[ModelRef]:
    by_key = {model_key(r): r for r in config.models}
    if group.models is None:
        return list(config.models)
    unknown = [k for k in group.models if k not in by_key]
    if unknown:
        raise ValueError(f"group {group.name}: models {unknown} are not in {config.name}")
    return [by_key[k] for k in group.models]


def _job_id(config: ExperimentConfig, kind: str, ref: ModelRef, decs: tuple[str, ...]) -> str:
    suffix = "" if decs == config.decoders_for(ref) else "@" + "+".join(decs)
    return f"{config.name}/{kind}/{model_key(ref)}{suffix}"


def _generate_jobs(
    exps: _Experiments, path: Path, group: PlanGroup | None, limit: int | None
) -> list[_Gen]:
    config, models = exps.get(path)
    sources = reuse_sources(config, path)
    rel = exps.rel(path)
    grp = group or PlanGroup(name=config.name, experiment=rel)
    out: list[_Gen] = []
    for ref in _refs(config, grp):
        key = model_key(ref)
        decs = tuple(
            d for d in config.decoders_for(ref) if grp.decoders is None or d in grp.decoders
        )
        if not decs:
            if grp.models is not None:
                raise ValueError(f"group {grp.name}: {key} runs none of {grp.decoders}")
            continue
        spec = resolve_model(ref, models)
        reuse, src_cells = [], []
        for d in decs:
            if d not in sources:
                continue
            src_path, src = sources[d]
            src_ref = next((r for r in src.models if model_key(r) == key), None)
            if src_ref is None or d not in src.decoders_for(src_ref):
                continue
            if not set(config.tasks_for(ref)) <= set(src.tasks_for(src_ref)):
                continue
            reuse.append(d)
            src_cells.append((src_path.resolve(), key, d))
        generated = tuple(d for d in decs if d not in reuse)
        common = {"experiment": rel, "model": key, "limit": limit, "group": grp.name}
        for subset, copies in ((generated, False), (tuple(reuse), True)):
            if not subset:
                continue
            resource = "cpu" if copies else generation_resource(config)
            job = Job(
                id=_job_id(config, "generate", ref, subset),
                kind="generate",
                platform=grp.platform if resource == "gpu" else "any",
                resource=resource,
                large_model=spec.kind != "test" and not copies,
                min_gpu_memory_gb=None if copies else ref.min_gpu_memory_gb,
                decoders=None if subset == config.decoders_for(ref) else subset,
                reuse_only=copies,
                **common,
            )
            cells = tuple((path.resolve(), key, d) for d in subset)
            out.append(_Gen(job, cells, tuple(src_cells) if copies else ()))
    return out


def _stage_job(g: Job, kind: str, after: str) -> Job:
    return Job(
        id=g.id.replace("/generate/", f"/{kind}/", 1),
        kind=kind,  # type: ignore[arg-type]
        experiment=g.experiment,
        model=g.model,
        resource="cpu",
        after=(after,),
        decoders=g.decoders,
        limit=g.limit,
        group=g.group,
    )


def _assemble(gens: list[_Gen]) -> list[Job]:
    owner: dict[tuple[Path, str, str], str] = {}
    for g in gens:
        for cell in g.cells:
            if cell in owner:
                raise ValueError(f"{cell[1]} {cell[2]} of {cell[0].name} is queued twice "
                                 f"({owner[cell]} and {g.job.id})")  # fmt: skip
            owner[cell] = g.job.id
    generate: list[Job] = []
    platform_of = {g.job.id: g.job.platform for g in gens}
    for g in gens:
        missing = [c for c in g.sources if c not in owner]
        if missing:
            raise ValueError(f"{g.job.id} copies {[c[1:] for c in missing]} from "
                             f"{missing[0][0].name}, which no group queues")  # fmt: skip
        deps = tuple(dict.fromkeys(owner[c] for c in g.sources))
        if g.job.platform == "colab" and any(platform_of[d] == "modal" for d in deps):
            raise ValueError(f"{g.job.id} runs on Colab but waits for a Modal job: nothing in "
                             "the Colab queue may depend on Modal (D-072)")  # fmt: skip
        generate.append(g.job.model_copy(update={"after": deps}) if deps else g.job)
    checked, metrics = [], []
    for g in generate:
        v = _stage_job(g, "verify", g.id)
        checked.append(v)
        if not g.reuse_only:  # copied samples were checked in their own run
            checked.append(_stage_job(g, "check", v.id))
        metrics.append(_stage_job(g, "metrics", v.id))
    return [*generate, *checked, *metrics]


def experiment_jobs(config_path: Path, repo_root: Path, limit: int | None = None) -> list[Job]:
    """All jobs of one experiment, as one group."""
    exps = _Experiments(repo_root)
    return _assemble(_generate_jobs(exps, config_path, None, limit))


def plan_jobs(plan_path: Path, repo_root: Path, limit: int | None = None,
              groups: list[str] | None = None) -> list[Job]:  # fmt: skip
    """All jobs of a queue plan, in plan order (D-062). `groups` keeps only those groups'
    jobs (dependencies on other groups are kept: they must be seeded too)."""
    plan = load_plan(plan_path)
    exps = _Experiments(repo_root)
    base = plan_path.resolve().parent
    gens = [g for grp in plan.groups
            for g in _generate_jobs(exps, base / grp.experiment, grp, limit)]  # fmt: skip
    jobs = _assemble(gens)
    if groups is not None:
        unknown = sorted(set(groups) - {g.name for g in plan.groups})
        if unknown:
            raise ValueError(f"unknown groups {unknown}")
        jobs = [j for j in jobs if j.group in groups]
    return jobs
