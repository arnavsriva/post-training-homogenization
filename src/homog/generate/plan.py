"""Resolve experiment model references and plan work units, shards, seeds and fingerprints."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from homog.generate.config import DecoderConfig, ExperimentConfig, ModelRef, TaskFormats
from homog.generate.shards import model_slug
from homog.models.hub import step_number
from homog.models.registry import CheckpointSeriesEntry, ModelRegistry, PromptFormat
from homog.tasks.prompts import TaskPrompt


@dataclass(frozen=True)
class ModelSpec:
    lineage: str
    stage: str
    model_id: str
    revision: str  # requested: a commit SHA or a branch name
    rl_step: int | None
    prompt_format: PromptFormat
    assistant_prefill: str
    roles: tuple[str, ...]

    @property
    def slug(self) -> str:
        return model_slug(self.model_id, self.revision)


def _series_for(ref: ModelRef, registry: ModelRegistry) -> CheckpointSeriesEntry:
    series = registry.lineages[ref.lineage].rl_checkpoints
    if ref.series_model_id is not None:
        series = tuple(s for s in series if s.model_id == ref.series_model_id)
    if len(series) != 1:
        raise ValueError(
            f"{ref.lineage}: {len(series)} matching checkpoint series; set series_model_id"
        )
    return series[0]


def resolve_model(ref: ModelRef, registry: ModelRegistry) -> ModelSpec:
    if ref.lineage not in registry.lineages:
        raise KeyError(f"unknown lineage {ref.lineage!r}")
    lineage = registry.lineages[ref.lineage]
    if ref.stage is not None:
        matches = [s for s in lineage.stages if s.stage == ref.stage]
        if len(matches) != 1:
            raise KeyError(f"{ref.lineage}: no unique stage {ref.stage!r}")
        st = matches[0]
        return ModelSpec(
            lineage=ref.lineage,
            stage=st.stage,
            model_id=st.model_id,
            revision=st.revision,
            rl_step=st.rl_step,
            prompt_format=ref.prompt_format or st.prompt_format,
            assistant_prefill=st.assistant_prefill,
            roles=tuple(registry.roles(st.model_id)),
        )
    assert ref.checkpoint is not None
    series = _series_for(ref, registry)
    if not re.match(series.branch_pattern, ref.checkpoint):
        raise ValueError(f"{ref.checkpoint!r} does not match {series.branch_pattern!r}")
    return ModelSpec(
        lineage=ref.lineage,
        stage=series.stage,
        model_id=series.model_id,
        revision=ref.checkpoint,
        rl_step=step_number(ref.checkpoint),
        prompt_format=ref.prompt_format or series.prompt_format,
        assistant_prefill=series.assistant_prefill,
        roles=(f"{ref.lineage}/{series.stage}@{ref.checkpoint}",),
    )


@dataclass(frozen=True)
class WorkUnit:
    """All samples of one model for one task split under one decoder."""

    task: str
    split: str
    decoder: DecoderConfig
    prompts: tuple[TaskPrompt, ...]

    def shards(self, size: int) -> list[tuple[int, tuple[TaskPrompt, ...]]]:
        return [(i // size, self.prompts[i : i + size]) for i in range(0, len(self.prompts), size)]


def prompt_seed(base_seed: int, task: str, prompt_id: str, decoder: str) -> int:
    """Per-prompt seed, independent of model, batching and shard size (D-035)."""
    digest = hashlib.sha256(f"{base_seed}|{task}|{prompt_id}|{decoder}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def max_tokens_for(prompt_len: int, config: ExperimentConfig) -> int:
    room = config.max_model_len - prompt_len
    if room <= 0:
        raise ValueError(f"prompt of {prompt_len} tokens leaves no room in max_model_len")
    return min(room, config.max_new_tokens) if config.max_new_tokens else room


def unit_fingerprint(
    config: ExperimentConfig,
    spec: ModelSpec,
    resolved_sha: str,
    unit: WorkUnit,
    formats: TaskFormats,
) -> dict[str, Any]:
    """Everything that changes the samples of a unit. A mismatch on resume is an error."""
    ids = [p.prompt_id for p in unit.prompts]
    fmt = formats.plain if spec.prompt_format == "plain" else formats.chat
    return {
        "backend": config.backend,
        "model_id": spec.model_id,
        "resolved_sha": resolved_sha,
        "prompt_format": spec.prompt_format,
        "assistant_prefill": spec.assistant_prefill,
        "format_spec": fmt.model_dump(mode="json"),
        "task": unit.task,
        "split": unit.split,
        "prompt_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "n_prompts": len(ids),
        "decoder": unit.decoder.model_dump(mode="json"),
        "k": config.k,
        "max_new_tokens": config.max_new_tokens,
        "max_model_len": config.max_model_len,
        "seed": config.seed,
        "shard_size": config.shard_size,
        "entropy_topk": config.entropy_topk,
        "dtype": config.vllm.dtype if config.backend == "vllm" else config.transformers.dtype,
    }
