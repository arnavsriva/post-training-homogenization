"""Run an experiment: one model at a time, skip complete shards, write records atomically.

Memory stays bounded by one shard: records are built per shard, written, and dropped.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from homog.generate.config import (
    DecoderRegistry,
    ExperimentConfig,
    ModelRef,
    PromptRegistry,
    TaskRef,
    load_decoder_registry,
    load_prompt_registry,
)
from homog.generate.entropy import TokenStats, summarize
from homog.generate.hub_io import PromptEncoder
from homog.generate.plan import (
    ModelSpec,
    TaskData,
    WorkUnit,
    context_length,
    max_tokens_for,
    prompt_seed,
    resolve_model,
    task_max_new_tokens,
    unit_fingerprint,
)
from homog.generate.prompting import ModelInput, build_input, resolve_exemplars
from homog.generate.records import DecodingRecord, GenerationRecord, TimingRecord, base_versions
from homog.generate.reuse import SourceUnit, copy_inputs, copy_shard, open_source
from homog.generate.shards import (
    jsonl_bytes,
    open_unit,
    remove_stale_tmp,
    shard_is_complete,
    write_bytes_atomic,
    write_shard,
)
from homog.generate.types import Backend, GenRequest
from homog.generate.usage import (
    ComputeRates,
    DeviceInfo,
    UsageLog,
    load_compute_rates,
    usage_path,
)
from homog.models.registry import (
    CHAT_TEMPLATE_FORMATS,
    DatasetEntry,
    DatasetRegistry,
    ModelRegistry,
    PromptFormat,
    load_dataset_registry,
    load_model_registry,
)
from homog.tasks.prompts import Prompt, select_subset

log = logging.getLogger("homog.generate")


@dataclass(frozen=True)
class Registries:
    models: ModelRegistry
    datasets: DatasetRegistry
    decoders: DecoderRegistry
    prompts: PromptRegistry
    compute: ComputeRates | None = None


def load_registries(config_dir: Path) -> Registries:
    compute = config_dir / "compute.yaml"
    return Registries(
        models=load_model_registry(config_dir / "models.yaml"),
        datasets=load_dataset_registry(config_dir / "datasets.yaml"),
        decoders=load_decoder_registry(config_dir / "decoding.yaml"),
        prompts=load_prompt_registry(config_dir / "prompts.yaml"),
        compute=load_compute_rates(compute) if compute.exists() else None,
    )


@dataclass(frozen=True)
class Services:
    """Everything that touches the network, the GPU or the disk cache, injected for testing."""

    resolve_sha: Callable[[str, str], str]
    load_prompts: Callable[[DatasetEntry, str | None], list[Prompt]]
    make_encoder: Callable[[str, str], PromptEncoder]
    make_backend: Callable[[ModelSpec, str], Backend]
    detect_device: Callable[[], DeviceInfo]
    purge_cache: Callable[[str, str], int]  # (model_id, sha) -> bytes freed


def default_services(config: ExperimentConfig) -> Services:
    from homog.generate.hf_cache import purge_model_revision
    from homog.generate.hub_io import HFPromptEncoder, resolve_sha
    from homog.generate.usage import detect_device
    from homog.tasks.loading import load_task_prompts

    def make_backend(spec: ModelSpec, sha: str) -> Backend:
        if config.backend == "vllm":
            from homog.generate.backend_vllm import VLLMBackend

            return VLLMBackend(
                spec.model_id,
                sha,
                config.vllm,
                context_length(config, spec),  # a model's own context (D-070)
                config.seed,
                config.entropy_topk,
            )
        from homog.generate.backend_hf import HFBackend

        opts = config.transformers
        return HFBackend(spec.model_id, sha, opts.device, opts.dtype)

    return Services(
        resolve_sha=resolve_sha,
        load_prompts=lambda entry, split: load_task_prompts(entry, split),
        make_encoder=HFPromptEncoder,
        make_backend=make_backend,
        detect_device=detect_device,
        purge_cache=purge_model_revision,
    )


@dataclass(frozen=True)
class RunOptions:
    """Per-invocation choices that do not change the samples (so not in any fingerprint)."""

    tasks: tuple[str, ...] | None = None  # None: every task of the experiment
    decoders: tuple[str, ...] | None = None  # None: every decoder of the experiment
    limit: int | None = None  # first N prompts per task
    keep_cache: bool = False
    # decoder -> the run its samples are copied from where possible (D-063)
    reuse_runs: tuple[tuple[str, str], ...] = ()
    reuse_only: bool = False  # fail rather than load the model if a shard cannot be copied

    def __post_init__(self) -> None:
        if self.limit is not None and self.limit <= 0:
            raise ValueError("limit must be positive")


def _check_filter(name: str, wanted: Sequence[str] | None, known: Sequence[str]) -> None:
    unknown = sorted(set(wanted or ()) - set(known))
    if unknown:
        raise ValueError(f"unknown {name} {unknown}; this experiment has {sorted(known)}")


def select_tasks(
    config: ExperimentConfig,
    regs: Registries,
    services: Services,
    only: Sequence[str] | None = None,
) -> dict[tuple[str, str], TaskData]:
    """(task, split) -> evaluation prompts and few-shot exemplars, loaded once for all models.

    Dataset prompts used as few-shot exemplars are removed before the seeded subset is drawn,
    for every model and format (D-036).
    """
    _check_filter("task", only, [t.task for t in config.tasks])
    out: dict[tuple[str, str], TaskData] = {}
    for ref in config.tasks:
        if only is not None and ref.task not in only:
            continue
        entry = regs.datasets.get(ref.task)
        split, _ = entry.split_file(ref.split)
        if (ref.task, split) in out:
            raise ValueError(f"task {ref.task}-{split} listed twice")
        all_prompts = services.load_prompts(entry, split)
        fmt = regs.prompts.get(ref.task).base_fewshot
        exemplars = resolve_exemplars(fmt, all_prompts)
        pool = [p for p in all_prompts if p.id not in set(fmt.shot_ids)]
        out[(ref.task, split)] = TaskData(
            task=ref.task,
            split=split,
            dir_name=ref.task if entry.is_default_split(split) else f"{ref.task}-{split}",
            prompts=tuple(_selected(pool, ref)),
            exemplars=exemplars,
            max_new_tokens=ref.max_new_tokens,
        )
    return out


def _selected(pool: Sequence[Prompt], ref: TaskRef) -> list[Prompt]:
    if ref.prompt_ids is None:
        return select_subset(pool, ref.n_prompts, ref.subset_seed)
    unknown = set(ref.prompt_ids) - {p.id for p in pool}
    if unknown:
        raise ValueError(
            f"{ref.task}: prompt_ids not among the evaluation prompts (unknown, or a few-shot "
            f"exemplar): {sorted(unknown)}"
        )
    wanted = set(ref.prompt_ids)
    return [p for p in pool if p.id in wanted]


def model_dir(root: Path, config: ExperimentConfig, spec: ModelSpec, fmt: PromptFormat) -> Path:
    return root / config.name / spec.slug_for(fmt)


@dataclass(frozen=True)
class PendingShard:
    unit: WorkUnit
    unit_dir: Path
    manifest: dict[str, Any]  # shared by every shard of the unit; updated as shards finish
    index: int
    prompts: tuple[Prompt, ...]


@dataclass
class ModelPlan:
    spec: ModelSpec
    resolved_sha: str
    n_shards: int = 0
    pending: list[PendingShard] = field(default_factory=list)


def plan_model(
    config: ExperimentConfig,
    ref: ModelRef,
    regs: Registries,
    services: Services,
    root: Path,
    tasks: dict[tuple[str, str], TaskData],
    opts: RunOptions = RunOptions(),
    dry_run: bool = False,
) -> ModelPlan:
    """Resolve the model and list its incomplete shards.

    Checks existing unit manifests against the current settings; creates missing ones unless
    `dry_run`.
    """
    _check_filter("decoder", opts.decoders, config.decoders)
    decoders = [d for d in config.decoders_for(ref) if opts.decoders is None or d in opts.decoders]
    spec = resolve_model(ref, regs.models)
    plan = ModelPlan(spec=spec, resolved_sha=services.resolve_sha(spec.model_id, spec.revision))
    model_tasks = config.tasks_for(ref)
    for fmt in spec.formats:
        for td in tasks.values():
            if td.task not in model_tasks:
                continue
            for name in decoders:
                unit = WorkUnit(td, fmt, regs.decoders.get(name), opts.limit)
                unit_dir = model_dir(root, config, spec, fmt) / td.dir_name / name
                fp = unit_fingerprint(
                    config, spec, plan.resolved_sha, unit, regs.prompts.get(td.task)
                )
                manifest = open_unit(unit_dir, fp, create=not dry_run)
                if not dry_run:
                    remove_stale_tmp(unit_dir)
                    remove_stale_tmp(unit_dir.parent)  # inputs.jsonl
                for index, shard_prompts in unit.shards(config.shard_size):
                    plan.n_shards += 1
                    ids = [p.id for p in shard_prompts]
                    if not shard_is_complete(unit_dir, manifest, index, ids):
                        plan.pending.append(
                            PendingShard(unit, unit_dir, manifest, index, shard_prompts)
                        )
    return plan


@dataclass(frozen=True)
class EncodedInput:
    model_input: ModelInput
    token_ids: tuple[int, ...]
    max_tokens: int

    @property
    def sha256(self) -> str:
        return hashlib.sha256(",".join(map(str, self.token_ids)).encode()).hexdigest()


def encode_inputs(
    spec: ModelSpec,
    fmt: PromptFormat,
    encoder: PromptEncoder,
    regs: Registries,
    td: TaskData,
    config: ExperimentConfig,
    prompts: Sequence[Prompt] | None = None,
) -> dict[str, EncodedInput]:
    """Token ids of every prompt; fails before any GPU time if a prompt does not fit."""
    if fmt in CHAT_TEMPLATE_FORMATS and not encoder.has_chat_template:
        raise ValueError(f"{spec.model_id} has no chat template but prompt_format is chat")
    formats = regs.prompts.get(td.task)
    exemplars = td.exemplars if fmt == "base_fewshot" else ()
    out = {}
    for p in td.prompts if prompts is None else prompts:
        mi = build_input(p, formats, fmt, spec.prefill_for(fmt), encoder.render_chat, exemplars)
        ids = tuple(encoder.encode(mi.text, mi.add_special_tokens))
        budget = max_tokens_for(len(ids), config, task_max_new_tokens(config, td, spec),
                                context_length(config, spec))  # fmt: skip
        out[p.id] = EncodedInput(mi, ids, budget)
    return out


def write_inputs_file(path: Path, prompts: Sequence[Prompt], enc: dict[str, EncodedInput]) -> None:
    if path.exists():
        return
    rows = [
        {
            "prompt_id": p.id,
            "input_text": enc[p.id].model_input.text,
            "input_sha256": enc[p.id].sha256,
            "n_input_tokens": len(enc[p.id].token_ids),
            "n_shots": enc[p.id].model_input.n_shots,
            "add_special_tokens": enc[p.id].model_input.add_special_tokens,
        }
        for p in prompts
    ]
    write_bytes_atomic(path, jsonl_bytes(rows))


@dataclass(frozen=True)
class ModelResult:
    slug: str
    n_shards: int
    n_new_shards: int
    n_samples: int
    n_output_tokens: int
    generate_wall_s: float
    model_load_s: float
    total_wall_s: float
    freed_bytes: int


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _requests(
    shard: PendingShard,
    enc: dict[str, EncodedInput],
    config: ExperimentConfig,
    eos: tuple[int, ...],
) -> list[GenRequest]:
    params = shard.unit.decoder.params
    return [
        GenRequest(
            prompt_token_ids=enc[p.id].token_ids,
            n=config.k,
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            min_p=params.min_p,
            max_tokens=enc[p.id].max_tokens,
            seed=prompt_seed(config.seed, shard.unit.data.task, p.id, shard.unit.decoder),
            stop=enc[p.id].model_input.stop,
            stop_token_ids=eos,
            logprobs_topk=config.entropy_topk,
        )
        for p in shard.prompts
    ]


def reuse_pending(
    config: ExperimentConfig,
    plan: ModelPlan,
    regs: Registries,
    root: Path,
    opts: RunOptions,
    usage: UsageLog,
) -> tuple[list[PendingShard], int, list[str]]:
    """Copy the pending shards that a source run already holds (D-063). Returns the shards
    still to generate, how many were copied, and why the others could not be."""
    sources = dict(opts.reuse_runs)
    spec = plan.spec
    left: list[PendingShard] = []
    copied = 0
    why: list[str] = []
    opened: dict[Path, SourceUnit | str] = {}
    for shard in plan.pending:
        unit = shard.unit
        run = sources.get(unit.decoder.name)
        if run is None:
            left.append(shard)
            continue
        rel = Path(spec.slug_for(unit.prompt_format), unit.data.dir_name)
        src_dir = root / run / rel / unit.decoder.name
        if src_dir not in opened:
            fp = shard.manifest["fingerprint"]
            opened[src_dir] = open_source(src_dir, fp)
        src = opened[src_dir]
        ids = [p.id for p in shard.prompts]
        got = (
            None
            if isinstance(src, str)
            else copy_shard(src, ids, config.k, config.name, shard.manifest["fingerprint_hash"])
        )
        if got is None or isinstance(src, str):
            why.append(src if isinstance(src, str) else f"{src_dir}: shard {shard.index} prompts "
                       "not all in the source's complete shards")  # fmt: skip
            left.append(shard)
            continue
        t0 = time.monotonic()
        copy_inputs(root / run / rel, shard.unit_dir.parent / "inputs.jsonl",
                    [p.id for p in unit.data.prompts])  # fmt: skip
        write_shard(shard.unit_dir, shard.manifest, shard.index, ids, got.records, got.stats,
                    _now(), extra={"reused_from": run})  # fmt: skip
        copied += 1
        usage.log(
            "shard",
            time.monotonic() - t0,
            run=config.name,
            model=spec.slug_for(unit.prompt_format),
            model_id=spec.model_id,
            resolved_sha=plan.resolved_sha,
            prompt_format=unit.prompt_format,
            task=unit.data.task,
            split=unit.data.split,
            decoder=unit.decoder.name,
            shard=shard.index,
            n_prompts=len(ids),
            n_samples=len(got.records),
            output_tokens=got.output_tokens,
            reused_from=run,
        )
        log.info(
            "%s %s/%s shard %d: copied %d samples from run %s",
            spec.slug_for(unit.prompt_format),
            unit.data.dir_name,
            unit.decoder.name,
            shard.index,
            len(got.records),
            run,
        )
    return left, copied, sorted(set(why))


def run_model(
    config: ExperimentConfig,
    ref: ModelRef,
    regs: Registries,
    services: Services,
    root: Path,
    tasks: dict[tuple[str, str], TaskData],
    opts: RunOptions,
    usage: UsageLog,
) -> ModelResult:
    t_start = time.monotonic()
    plan = plan_model(config, ref, regs, services, root, tasks, opts)
    spec, sha = plan.spec, plan.resolved_sha
    if plan.pending and opts.reuse_runs:
        plan.pending, n_copied, why = reuse_pending(config, plan, regs, root, opts, usage)
        for reason in why:
            log.warning("%s: not reused, generating instead: %s", spec.slug, reason)
        if n_copied and not plan.pending:
            log.info("%s: %d shards copied, none to generate", spec.slug, n_copied)
            return ModelResult(spec.slug, plan.n_shards, 0, 0, 0, 0.0, 0.0,
                               time.monotonic() - t_start, 0)  # fmt: skip
    if plan.pending and opts.reuse_only:
        raise RuntimeError(
            f"{spec.slug}: {len(plan.pending)} shards cannot be copied from "
            f"{sorted({r for _, r in opts.reuse_runs})} and this job may not load the model "
            "(--reuse-only). Is the source job done with the same settings?"
        )
    if not plan.pending:
        log.info("%s: all %d shards complete, skipping", spec.slug, plan.n_shards)
        return ModelResult(spec.slug, plan.n_shards, 0, 0, 0, 0.0, 0.0, 0.0, 0)
    log.info(
        "%s (sha %s): %d of %d shards to generate",
        spec.slug,
        sha[:12],
        len(plan.pending),
        plan.n_shards,
    )

    encoder = services.make_encoder(spec.model_id, sha)
    encoded: dict[tuple[PromptFormat, str, str], dict[str, EncodedInput]] = {}
    for s in plan.pending:
        key = (s.unit.prompt_format, s.unit.data.task, s.unit.data.split)
        if key not in encoded:
            td = s.unit.data
            encoded[key] = encode_inputs(spec, s.unit.prompt_format, encoder, regs, td, config)
            path = (
                model_dir(root, config, spec, s.unit.prompt_format) / td.dir_name / "inputs.jsonl"
            )
            write_inputs_file(path, td.prompts, encoded[key])

    t0 = time.monotonic()
    backend = services.make_backend(spec, sha)
    load_s = time.monotonic() - t0
    common = {
        "run": config.name,
        "model": spec.slug,
        "model_id": spec.model_id,
        "resolved_sha": sha,
    }
    usage.log("model_load", load_s, backend=backend.name, **common)
    versions = {**base_versions(), **backend.library_versions()}
    n_samples = n_tokens = n_done = freed = 0
    gen_wall = 0.0
    status = "error"
    try:
        for shard in plan.pending:
            unit = shard.unit
            enc = encoded[(unit.prompt_format, unit.data.task, unit.data.split)]
            requests = _requests(shard, enc, config, encoder.stop_token_ids)
            t1 = time.monotonic()
            results = backend.generate(requests)
            wall = time.monotonic() - t1
            shard_tokens = sum(s.n_tokens for samples in results for s in samples)
            timing = TimingRecord(
                shard_wall_s=wall,
                shard_samples=sum(len(r) for r in results),
                shard_output_tokens=shard_tokens,
                model_load_s=load_s,
            )
            now = _now()
            records: list[dict[str, Any]] = []
            stats: list[TokenStats] = []
            for p, req, samples in zip(shard.prompts, requests, results, strict=True):
                if len(samples) != config.k:
                    raise RuntimeError(f"backend returned {len(samples)} samples, not {config.k}")
                e = enc[p.id]
                decoding = DecodingRecord(
                    name=unit.decoder.name,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    min_p=req.min_p,
                    max_tokens=req.max_tokens,
                    stop=req.stop,
                    stop_token_ids=req.stop_token_ids,
                )
                for j, s in enumerate(samples):
                    row = None
                    if s.token_stats is not None:
                        row = len(stats)
                        stats.append(s.token_stats)
                    rec = GenerationRecord(
                        experiment=config.name,
                        run_fingerprint=shard.manifest["fingerprint_hash"],
                        model_id=spec.model_id,
                        revision=spec.revision,
                        resolved_sha=sha,
                        lineage=spec.lineage,
                        stage=spec.stage,
                        stage_kind=spec.kind,
                        roles=spec.roles,
                        rl_step=spec.rl_step,
                        task=unit.data.task,
                        split=unit.data.split,
                        prompt_id=p.id,
                        prompt_format=unit.prompt_format,
                        n_shots=e.model_input.n_shots,
                        assistant_text=e.model_input.assistant_text,
                        input_sha256=e.sha256,
                        n_input_tokens=len(e.token_ids),
                        sample_idx=j,
                        seed=req.seed,
                        base_seed=config.seed,
                        decoding=decoding,
                        text=s.text,
                        n_tokens=s.n_tokens,
                        finish_reason=s.finish_reason,
                        stop_reason=s.stop_reason,
                        entropy=(
                            summarize(s.token_stats, config.entropy_topk, config.entropy_threshold)
                            if s.token_stats is not None
                            else None
                        ),
                        token_stats_row=row,
                        timing=timing,
                        backend=backend.name,
                        library_versions=versions,
                        platform=usage.platform,
                        gpu_name=usage.device.gpu_name,
                        created_at=now,
                        reasoning_close=e.model_input.reasoning_close,
                        reasoning_open=e.model_input.reasoning_open,
                    )
                    records.append(rec.model_dump(mode="json"))
            if stats and len(stats) != len(records):
                raise RuntimeError("some samples lack token stats")
            write_shard(
                shard.unit_dir,
                shard.manifest,
                shard.index,
                [p.id for p in shard.prompts],
                records,
                stats or None,
                now,
            )
            n_done += 1
            n_samples += len(records)
            n_tokens += shard_tokens
            gen_wall += wall
            usage.log(
                "shard",
                wall,
                **{**common, "model": spec.slug_for(unit.prompt_format)},
                prompt_format=unit.prompt_format,
                task=unit.data.task,
                split=unit.data.split,
                decoder=unit.decoder.name,
                shard=shard.index,
                n_prompts=len(shard.prompts),
                n_samples=len(records),
                input_tokens=sum(len(r.prompt_token_ids) for r in requests),
                output_tokens=shard_tokens,
                tokens_per_s=shard_tokens / wall if wall > 0 else None,
            )
            log.info(
                "%s %s/%s shard %d: %d samples, %d tokens, %.1fs (%.0f tok/s)",
                spec.slug_for(unit.prompt_format),
                unit.data.dir_name,
                unit.decoder.name,
                shard.index,
                len(records),
                shard_tokens,
                wall,
                shard_tokens / wall if wall > 0 else float("nan"),
            )
        status = "ok"
    finally:
        backend.close()
        if status == "ok" and not opts.keep_cache:
            try:
                freed = services.purge_cache(spec.model_id, sha)
            except Exception as exc:  # disk hygiene must never fail a finished run
                log.warning("could not purge the HF cache of %s: %s", spec.model_id, exc)
        total = time.monotonic() - t_start
        usage.log(
            "model",
            total,
            **common,
            status=status,
            n_new_shards=n_done,
            n_samples=n_samples,
            output_tokens=n_tokens,
            load_s=round(load_s, 3),
            generate_s=round(gen_wall, 3),
            tokens_per_s=n_tokens / gen_wall if gen_wall > 0 else None,
            freed_bytes=freed,
        )
    return ModelResult(
        spec.slug, plan.n_shards, n_done, n_samples, n_tokens, gen_wall, load_s, total, freed
    )


def run_experiment(
    config: ExperimentConfig,
    regs: Registries,
    services: Services,
    root: Path,
    model_indices: Sequence[int] | None = None,
    opts: RunOptions = RunOptions(),
) -> list[ModelResult]:
    """Run the listed models (all by default) in order, one loaded at a time."""
    tasks = select_tasks(config, regs, services, opts.tasks)
    usage = UsageLog(usage_path(root), services.detect_device(), regs.compute)
    indices = range(len(config.models)) if model_indices is None else model_indices
    return [
        run_model(config, config.models[i], regs, services, root, tasks, opts, usage)
        for i in indices
    ]
