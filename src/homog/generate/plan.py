"""Resolve experiment model references and plan work units, shards, seeds and fingerprints."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from homog.generate.config import DecoderConfig, ExperimentConfig, ModelRef, TaskFormats
from homog.generate.prompting import Exemplar, fewshot_prefix
from homog.generate.shards import canonical_json, model_slug
from homog.models.hub import step_number
from homog.models.registry import (
    AnswerRule,
    CheckpointSeriesEntry,
    ModelRegistry,
    PromptFormat,
    StageKind,
)
from homog.tasks.prompts import Prompt


@dataclass(frozen=True)
class ModelSpec:
    lineage: str
    stage: str
    kind: StageKind
    model_id: str
    revision: str  # requested: a commit SHA or a branch name
    rl_step: int | None
    native_format: PromptFormat  # the registry's format for this checkpoint
    formats: tuple[PromptFormat, ...]  # formats this experiment runs it in, in order
    assistant_prefill: str  # chat format only
    roles: tuple[str, ...]
    label: str | None = None  # output directory name in place of the repo id (smoke, D-068)
    display_name: str | None = None  # name in tables and figures (D-071)
    # The experiment entry's own budgets and context length (D-070); empty / None: none.
    max_new_tokens: tuple[tuple[str, int], ...] = ()
    max_model_len: int | None = None
    # Grading rule for the native format (D-077); None: the format's rule. Not a generation
    # setting: it is in no generation fingerprint.
    answer_rule: AnswerRule | None = None

    @property
    def slug(self) -> str:
        """`<model>@<rev>`: what --model matches, and the output directory of the native format."""
        return model_slug(self.label or self.model_id, self.revision)

    def slug_for(self, prompt_format: PromptFormat) -> str:
        """Output directory name; a non-native format gets a `~<format>` suffix."""
        return self.slug if prompt_format == self.native_format else f"{self.slug}~{prompt_format}"

    def prefill_for(self, prompt_format: PromptFormat) -> str:
        return self.assistant_prefill if prompt_format == "chat" else ""

    def budget_for(self, task: str) -> int | None:
        return dict(self.max_new_tokens).get(task)

    @property
    def display(self) -> str:
        return self.display_name or self.stage


def _series_for(ref: ModelRef, registry: ModelRegistry) -> CheckpointSeriesEntry:
    series = registry.lineages[ref.lineage].rl_checkpoints
    if ref.series_model_id is not None:
        series = tuple(s for s in series if s.model_id == ref.series_model_id)
    if len(series) != 1:
        raise ValueError(
            f"{ref.lineage}: {len(series)} matching checkpoint series; set series_model_id"
        )
    return series[0]


def _run_formats(ref: ModelRef, native: PromptFormat) -> tuple[PromptFormat, ...]:
    first = ref.prompt_format or native
    if not ref.base_format_control:
        return (first,)
    if first == "base_fewshot":
        raise ValueError(f"{ref.lineage}: base_format_control needs a chat-format checkpoint")
    return (first, "base_fewshot")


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
            kind=st.kind,
            model_id=st.model_id,
            revision=st.revision,
            rl_step=st.rl_step,
            native_format=st.prompt_format,
            formats=_run_formats(ref, st.prompt_format),
            assistant_prefill=st.assistant_prefill,
            roles=tuple(registry.roles(st.model_id)),
            label=st.label,
            display_name=st.display_name,
            answer_rule=st.answer_rule,
            **_overrides(ref),
        )
    assert ref.checkpoint is not None
    series = _series_for(ref, registry)
    if not re.match(series.branch_pattern, ref.checkpoint):
        raise ValueError(f"{ref.checkpoint!r} does not match {series.branch_pattern!r}")
    return ModelSpec(
        lineage=ref.lineage,
        stage=series.stage,
        kind=series.kind,
        model_id=series.model_id,
        revision=ref.checkpoint,
        rl_step=step_number(ref.checkpoint),
        native_format=series.prompt_format,
        formats=_run_formats(ref, series.prompt_format),
        assistant_prefill=series.assistant_prefill,
        roles=(f"{ref.lineage}/{series.stage}@{ref.checkpoint}",),
        display_name=ref.checkpoint,
        answer_rule=series.answer_rule,
        **_overrides(ref),
    )


def _overrides(ref: ModelRef) -> dict[str, Any]:
    budgets = tuple(sorted((ref.max_new_tokens or {}).items()))
    return {"max_new_tokens": budgets, "max_model_len": ref.max_model_len}


@dataclass(frozen=True)
class TaskData:
    """One task split of an experiment: its evaluation prompts and few-shot exemplars."""

    task: str
    split: str
    dir_name: str  # output directory: the task, plus "-<split>" for a non-default split
    prompts: tuple[Prompt, ...]  # evaluation prompts in run order (exemplars excluded)
    exemplars: tuple[Exemplar, ...]  # for the base_fewshot format
    max_new_tokens: int | None = None  # the task's override of the experiment's (D-056)


@dataclass(frozen=True)
class WorkUnit:
    """All samples of one model in one prompt format for one task split under one decoder."""

    data: TaskData
    prompt_format: PromptFormat
    decoder: DecoderConfig
    limit: int | None = None  # run only the first `limit` prompts (--limit)

    @property
    def prompts(self) -> tuple[Prompt, ...]:
        ps = self.data.prompts
        return ps if self.limit is None else ps[: self.limit]

    def shards(self, size: int) -> list[tuple[int, tuple[Prompt, ...]]]:
        ps = self.prompts
        return [(i // size, ps[i : i + size]) for i in range(0, len(ps), size)]


def prompt_seed(base_seed: int, task: str, prompt_id: str, decoder: DecoderConfig) -> int:
    """Per-prompt seed from the prompt and the decoding config (name and every parameter).

    Independent of model, format, batching, shard size and --limit (D-035).
    """
    params = canonical_json(decoder.params.model_dump(mode="json"))
    key = f"{base_seed}|{task}|{prompt_id}|{decoder.name}|{params}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (2**31 - 1)


def task_max_new_tokens(
    config: ExperimentConfig, data: TaskData, spec: ModelSpec | None = None
) -> int | None:
    """A unit's output budget: the model entry's for this task (D-070), else the task's
    (D-056), else the experiment's (None: up to the context length)."""
    own = spec.budget_for(data.task) if spec is not None else None
    if own is not None:
        return own
    return data.max_new_tokens if data.max_new_tokens is not None else config.max_new_tokens


def context_length(config: ExperimentConfig, spec: ModelSpec | None = None) -> int:
    """The model's max_model_len: its entry's (D-070), else the experiment's."""
    if spec is not None and spec.max_model_len is not None:
        return spec.max_model_len
    return config.max_model_len


def max_tokens_for(
    prompt_len: int,
    config: ExperimentConfig,
    max_new_tokens: int | None = None,
    max_model_len: int | None = None,
) -> int:
    """Output budget of one prompt; `max_new_tokens` (a model's or task's override) beats the
    config's, and `max_model_len` (a model's) the config's context length."""
    room = (max_model_len or config.max_model_len) - prompt_len
    if room <= 0:
        raise ValueError(f"prompt of {prompt_len} tokens leaves no room in max_model_len")
    budget = max_new_tokens if max_new_tokens is not None else config.max_new_tokens
    return min(room, budget) if budget else room


def unit_fingerprint(
    config: ExperimentConfig,
    spec: ModelSpec,
    resolved_sha: str,
    unit: WorkUnit,
    formats: TaskFormats,
) -> dict[str, Any]:
    """Everything that changes the samples of a unit. A mismatch on resume is an error.

    The prompt list is the full one (before --limit), so a limited run and a full run share
    their unit and the full run extends it.
    """
    ids = [p.id for p in unit.data.prompts]
    fmt = formats.spec(unit.prompt_format)
    prefix = fewshot_prefix(formats.base_fewshot, unit.data.exemplars)
    return {
        "backend": config.backend,
        "model_id": spec.model_id,
        "resolved_sha": resolved_sha,
        "prompt_format": unit.prompt_format,
        "assistant_prefill": spec.prefill_for(unit.prompt_format),
        "format_spec": fmt.model_dump(mode="json"),
        "fewshot_prefix_sha256": (
            hashlib.sha256(prefix.encode()).hexdigest()
            if unit.prompt_format == "base_fewshot"
            else None
        ),
        "task": unit.data.task,
        "split": unit.data.split,
        "prompt_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "n_prompts": len(ids),
        "decoder": unit.decoder.model_dump(mode="json"),
        "k": config.k,
        "max_new_tokens": task_max_new_tokens(config, unit.data, spec),
        "max_model_len": context_length(config, spec),
        "seed": config.seed,
        "shard_size": config.shard_size,
        "entropy_topk": config.entropy_topk,
        "entropy_threshold": config.entropy_threshold,
        "dtype": config.vllm.dtype if config.backend == "vllm" else config.transformers.dtype,
    }
