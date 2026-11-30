"""Run an experiment: one model at a time, skip complete shards, write records atomically."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from homog.generate.config import (
    DecoderRegistry,
    ExperimentConfig,
    ModelRef,
    PromptRegistry,
    load_decoder_registry,
    load_prompt_registry,
)
from homog.generate.hub_io import PromptEncoder
from homog.generate.plan import (
    ModelSpec,
    WorkUnit,
    max_tokens_for,
    prompt_seed,
    resolve_model,
    unit_fingerprint,
)
from homog.generate.prompting import ModelInput, build_input
from homog.generate.records import DecodingRecord, GenerationRecord, TimingRecord, base_versions
from homog.generate.shards import (
    ensure_unit_manifest,
    gzip_jsonl,
    shard_is_complete,
    task_dir,
    write_bytes_atomic,
    write_shard,
)
from homog.generate.types import Backend, GenRequest
from homog.models.registry import (
    DatasetEntry,
    DatasetRegistry,
    ModelRegistry,
    load_dataset_registry,
    load_model_registry,
)
from homog.tasks.prompts import TaskPrompt, select_subset

log = logging.getLogger("homog.generate")


@dataclass(frozen=True)
class Registries:
    models: ModelRegistry
    datasets: DatasetRegistry
    decoders: DecoderRegistry
    prompts: PromptRegistry


def load_registries(config_dir: Path) -> Registries:
    return Registries(
        models=load_model_registry(config_dir / "models.yaml"),
        datasets=load_dataset_registry(config_dir / "datasets.yaml"),
        decoders=load_decoder_registry(config_dir / "decoding.yaml"),
        prompts=load_prompt_registry(config_dir / "prompts.yaml"),
    )


@dataclass(frozen=True)
class Services:
    """Everything that touches the network or loads weights, injected for testing."""

    resolve_sha: Callable[[str, str], str]
    load_prompts: Callable[[DatasetEntry, str | None], list[TaskPrompt]]
    make_encoder: Callable[[str, str], PromptEncoder]
    make_backend: Callable[[ModelSpec, str], Backend]


def default_services(config: ExperimentConfig) -> Services:
    from homog.generate.hub_io import HFPromptEncoder, resolve_sha
    from homog.tasks.loading import load_task_prompts

    def make_backend(spec: ModelSpec, sha: str) -> Backend:
        if config.backend == "vllm":
            from homog.generate.backend_vllm import VllmBackend

            return VllmBackend(
                spec.model_id,
                sha,
                config.vllm,
                config.max_model_len,
                config.seed,
                config.entropy_topk,
            )
        from homog.generate.backend_hf import TransformersBackend

        opts = config.transformers
        return TransformersBackend(spec.model_id, sha, opts.device, opts.dtype)

    return Services(
        resolve_sha=resolve_sha,
        load_prompts=lambda entry, split: load_task_prompts(entry, split),
        make_encoder=HFPromptEncoder,
        make_backend=make_backend,
    )


def select_prompts(
    config: ExperimentConfig, regs: Registries, services: Services
) -> dict[tuple[str, str], tuple[TaskPrompt, ...]]:
    """(task, split) -> the experiment's prompt subset, loaded once for all models."""
    out: dict[tuple[str, str], tuple[TaskPrompt, ...]] = {}
    for ref in config.tasks:
        entry = regs.datasets.get(ref.task)
        split, _ = entry.split_file(ref.split)
        if (ref.task, split) in out:
            raise ValueError(f"task {ref.task}-{split} listed twice")
        prompts = services.load_prompts(entry, split)
        out[(ref.task, split)] = tuple(select_subset(prompts, ref.n_prompts, ref.subset_seed))
    return out


@dataclass(frozen=True)
class PendingShard:
    unit: WorkUnit
    unit_dir: Path
    fp_hash: str
    index: int
    prompts: tuple[TaskPrompt, ...]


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
    prompts: dict[tuple[str, str], tuple[TaskPrompt, ...]],
    dry_run: bool = False,
) -> ModelPlan:
    """Resolve the model and list its incomplete shards.

    Checks existing unit manifests against the current settings; creates missing ones unless
    `dry_run`.
    """
    spec = resolve_model(ref, regs.models)
    plan = ModelPlan(spec=spec, resolved_sha=services.resolve_sha(spec.model_id, spec.revision))
    for (task, split), task_prompts in prompts.items():
        formats = regs.prompts.get(task)
        for name in config.decoders:
            unit = WorkUnit(task, split, regs.decoders.get(name), task_prompts)
            unit_dir = task_dir(root, config.name, spec.slug, task, split) / name
            fp = unit_fingerprint(config, spec, plan.resolved_sha, unit, formats)
            fp_hash = ensure_unit_manifest(unit_dir, fp, create=not dry_run)
            for index, shard_prompts in unit.shards(config.shard_size):
                plan.n_shards += 1
                n_records = len(shard_prompts) * config.k
                if not shard_is_complete(unit_dir, index, fp_hash, n_records):
                    plan.pending.append(PendingShard(unit, unit_dir, fp_hash, index, shard_prompts))
    return plan


@dataclass(frozen=True)
class EncodedInput:
    model_input: ModelInput
    token_ids: tuple[int, ...]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(",".join(map(str, self.token_ids)).encode()).hexdigest()


def encode_inputs(
    spec: ModelSpec,
    encoder: PromptEncoder,
    regs: Registries,
    task: str,
    task_prompts: Sequence[TaskPrompt],
) -> dict[str, EncodedInput]:
    if spec.prompt_format == "chat" and not encoder.has_chat_template:
        raise ValueError(f"{spec.model_id} has no chat template but prompt_format is chat")
    formats = regs.prompts.get(task)
    out = {}
    for p in task_prompts:
        mi = build_input(
            p, formats, spec.prompt_format, spec.assistant_prefill, encoder.render_chat
        )
        out[p.prompt_id] = EncodedInput(mi, tuple(encoder.encode(mi.text, mi.add_special_tokens)))
    return out


def write_inputs_file(
    path: Path, prompts: Sequence[TaskPrompt], enc: dict[str, EncodedInput]
) -> None:
    if path.exists():
        return
    rows = [
        {
            "prompt_id": p.prompt_id,
            "input_text": enc[p.prompt_id].model_input.text,
            "input_sha256": enc[p.prompt_id].sha256,
            "n_input_tokens": len(enc[p.prompt_id].token_ids),
            "add_special_tokens": enc[p.prompt_id].model_input.add_special_tokens,
        }
        for p in prompts
    ]
    write_bytes_atomic(path, gzip_jsonl(rows))


@dataclass(frozen=True)
class ModelResult:
    slug: str
    n_shards: int
    n_new_shards: int
    n_samples: int
    n_output_tokens: int
    generate_wall_s: float
    model_load_s: float


def run_model(
    config: ExperimentConfig,
    ref: ModelRef,
    regs: Registries,
    services: Services,
    root: Path,
    prompts: dict[tuple[str, str], tuple[TaskPrompt, ...]],
) -> ModelResult:
    plan = plan_model(config, ref, regs, services, root, prompts)
    spec = plan.spec
    if not plan.pending:
        log.info("%s: all %d shards complete, skipping", spec.slug, plan.n_shards)
        return ModelResult(spec.slug, plan.n_shards, 0, 0, 0, 0.0, 0.0)
    log.info(
        "%s (sha %s): %d of %d shards to generate",
        spec.slug,
        plan.resolved_sha[:12],
        len(plan.pending),
        plan.n_shards,
    )
    encoder = services.make_encoder(spec.model_id, plan.resolved_sha)
    encoded: dict[tuple[str, str], dict[str, EncodedInput]] = {}
    for task, split in {(s.unit.task, s.unit.split) for s in plan.pending}:
        enc = encode_inputs(spec, encoder, regs, task, prompts[(task, split)])
        encoded[(task, split)] = enc
        inputs_path = task_dir(root, config.name, spec.slug, task, split) / "inputs.jsonl.gz"
        write_inputs_file(inputs_path, prompts[(task, split)], enc)

    t0 = time.monotonic()
    backend = services.make_backend(spec, plan.resolved_sha)
    load_s = time.monotonic() - t0
    versions = {**base_versions(), **backend.library_versions()}
    n_samples = n_tokens = 0
    gen_wall = 0.0
    try:
        for shard in plan.pending:
            unit = shard.unit
            enc = encoded[(unit.task, unit.split)]
            params = unit.decoder.params
            requests = []
            for p in shard.prompts:
                ids = enc[p.prompt_id].token_ids
                requests.append(
                    GenRequest(
                        prompt_token_ids=ids,
                        n=config.k,
                        temperature=params.temperature,
                        top_p=params.top_p,
                        top_k=params.top_k,
                        min_p=params.min_p,
                        max_tokens=max_tokens_for(len(ids), config),
                        seed=prompt_seed(config.seed, unit.task, p.prompt_id, unit.decoder.name),
                        stop=enc[p.prompt_id].model_input.stop,
                        stop_token_ids=encoder.stop_token_ids,
                        logprobs_topk=config.entropy_topk,
                    )
                )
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
            now = datetime.now(UTC).isoformat(timespec="seconds")
            records = []
            for p, req, samples in zip(shard.prompts, requests, results, strict=True):
                if len(samples) != config.k:
                    raise RuntimeError(f"backend returned {len(samples)} samples, not {config.k}")
                e = enc[p.prompt_id]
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
                    rec = GenerationRecord(
                        experiment=config.name,
                        run_fingerprint=shard.fp_hash,
                        model_id=spec.model_id,
                        revision=spec.revision,
                        resolved_sha=plan.resolved_sha,
                        lineage=spec.lineage,
                        stage=spec.stage,
                        roles=spec.roles,
                        rl_step=spec.rl_step,
                        task=unit.task,
                        split=unit.split,
                        prompt_id=p.prompt_id,
                        prompt_format=spec.prompt_format,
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
                        entropy=s.entropy,
                        timing=timing,
                        backend=backend.name,
                        library_versions=versions,
                        created_at=now,
                    )
                    records.append(rec.model_dump(mode="json"))
            write_shard(shard.unit_dir, shard.index, records, shard.fp_hash)
            n_samples += len(records)
            n_tokens += shard_tokens
            gen_wall += wall
            log.info(
                "%s %s-%s/%s shard %d: %d samples, %d tokens, %.1fs (%.0f tok/s)",
                spec.slug,
                unit.task,
                unit.split,
                unit.decoder.name,
                shard.index,
                len(records),
                shard_tokens,
                wall,
                shard_tokens / wall if wall > 0 else float("nan"),
            )
    finally:
        backend.close()
    return ModelResult(
        spec.slug, plan.n_shards, len(plan.pending), n_samples, n_tokens, gen_wall, load_s
    )


def run_experiment(
    config: ExperimentConfig,
    regs: Registries,
    services: Services,
    root: Path,
    model_indices: Sequence[int] | None = None,
) -> list[ModelResult]:
    """Run the listed models (all by default) in order, one loaded at a time."""
    prompts = select_prompts(config, regs, services)
    indices = range(len(config.models)) if model_indices is None else model_indices
    return [run_model(config, config.models[i], regs, services, root, prompts) for i in indices]
