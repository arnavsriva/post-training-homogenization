"""Typed configs for generation: decoders, prompt formats and experiments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from homog.models.registry import PromptFormat

PLACEHOLDER = "{prompt}"
RESERVED_RUN_NAME = "verdicts"  # <output_root>/verdicts/ holds verification output
RERUNS_DIR = "reruns"  # <output_root>/reruns/ holds queued rerun configs (D-045)
METRICS_DIR = "metrics"  # <output_root>/metrics/ holds diversity metrics (D-052)
EMBEDDINGS_DIR = "embeddings"  # <output_root>/embeddings/ caches embeddings (D-047)
QUEUE_DIR = "queue"  # <output_root>/queue/ holds the job queue (D-055)
CHECKS_DIR = "checks"  # <output_root>/checks/ holds the sanity-check reports (D-066)
ANALYSIS_DIR = "analysis"  # <output_root>/analysis/ holds tables and figures (RQ1, D-071)
RESERVED_RUN_NAMES = frozenset(
    {RESERVED_RUN_NAME, RERUNS_DIR, METRICS_DIR, EMBEDDINGS_DIR, QUEUE_DIR, CHECKS_DIR,
     ANALYSIS_DIR}
)  # fmt: skip
OUTPUT_ROOT_ENV = "HOMOG_OUTPUT_ROOT"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    return data


# --- decoders -----------------------------------------------------------------------------


class DecoderParams(_Strict):
    """Sampling parameters; all explicit (D-033). Order: temperature, min_p, top_k/top_p."""

    temperature: float = Field(gt=0.0)
    top_p: float = Field(gt=0.0, le=1.0)
    top_k: int = Field(ge=0)  # 0 disables top-k
    min_p: float = Field(ge=0.0, lt=1.0)


class DecoderConfig(_Strict):
    name: str
    params: DecoderParams


class DecoderRegistry(_Strict):
    decoders: dict[str, DecoderParams]

    def get(self, name: str) -> DecoderConfig:
        if name not in self.decoders:
            raise KeyError(f"unknown decoder {name!r}; known: {sorted(self.decoders)}")
        return DecoderConfig(name=name, params=self.decoders[name])


def load_decoder_registry(path: Path) -> DecoderRegistry:
    return DecoderRegistry.model_validate(_read_yaml(path))


# --- prompt formats -----------------------------------------------------------------------


def _one_placeholder(template: str) -> str:
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"template must contain {PLACEHOLDER} exactly once: {template!r}")
    return template


class ChatFormat(_Strict):
    user: str
    assistant_prefix: str = ""
    strip_prompt: bool = False
    stop: tuple[str, ...] = ()

    _check_user = field_validator("user")(_one_placeholder)


class Shot(_Strict):
    """One inline few-shot exemplar, for tasks whose data has no reference responses."""

    prompt: str
    response: str


class BaseFewshotFormat(_Strict):
    """Fixed few-shot completion format for checkpoints without a chat template (D-036).

    The input is: exemplar_1 + separator + ... + exemplar_n + separator + query, where
    exemplar = fill(template, shot prompt) + response_prefix + shot response (blank lines at
    either end removed) and query = fill(template, task prompt). Exemplars come either from the
    task's own data (`shot_ids`, using the reference solution; those prompts are then excluded
    from evaluation for every model) or inline (`shots`).
    """

    template: str
    response_prefix: str = ""
    separator: str = "\n\n"
    shot_ids: tuple[str, ...] = ()
    shots: tuple[Shot, ...] = ()
    strip_prompt: bool = False
    stop: tuple[str, ...] = ()

    _check_template = field_validator("template")(_one_placeholder)

    @model_validator(mode="after")
    def _one_shot_source(self) -> BaseFewshotFormat:
        if self.shot_ids and self.shots:
            raise ValueError("give `shot_ids` (from the dataset) or inline `shots`, not both")
        if len(set(self.shot_ids)) != len(self.shot_ids):
            raise ValueError("duplicate shot_ids")
        return self

    @property
    def n_shots(self) -> int:
        return len(self.shot_ids) or len(self.shots)


class ReasoningTags(_Strict):
    open: str = "<think>"
    close: str = "</think>"


class RawChatFormat(_Strict):
    """The raw task text as the user message of the checkpoint's own template, with no
    instruction, assistant prefix or stop strings (D-064, for RL-Zero, whose templates carry
    their own instructions). Grading reads the answer after the last `reasoning.close`; an
    input that ends inside an open reasoning block has no answer until it is closed.

    The reasoning_chat format (D-070) is this spec with the chat format's `user` message and
    `strip_prompt`: the same instruction as the chat stages, without the assistant prefix (it
    would land inside the reasoning) or the stop strings (they could fire inside it)."""

    user: str = PLACEHOLDER
    strip_prompt: bool = False
    stop: tuple[str, ...] = ()
    reasoning: ReasoningTags = ReasoningTags()

    _check_user = field_validator("user")(_one_placeholder)


class TaskFormats(_Strict):
    chat: ChatFormat
    base_fewshot: BaseFewshotFormat
    raw_chat: RawChatFormat = RawChatFormat()

    def spec(self, prompt_format: PromptFormat) -> ChatFormat | BaseFewshotFormat | RawChatFormat:
        if prompt_format == "raw_chat":
            return self.raw_chat
        if prompt_format == "reasoning_chat":
            return RawChatFormat(user=self.chat.user, strip_prompt=self.chat.strip_prompt)
        return self.chat if prompt_format == "chat" else self.base_fewshot


class PromptRegistry(_Strict):
    formats: dict[str, TaskFormats]

    def get(self, task: str) -> TaskFormats:
        if task not in self.formats:
            raise KeyError(f"no prompt formats for task {task!r}; known: {sorted(self.formats)}")
        return self.formats[task]


def load_prompt_registry(path: Path) -> PromptRegistry:
    return PromptRegistry.model_validate(_read_yaml(path))


# --- experiments --------------------------------------------------------------------------


class ModelRef(_Strict):
    """One checkpoint to sample: a lineage stage, or a branch of the lineage's RL series."""

    lineage: str
    stage: str | None = None
    checkpoint: str | None = None  # branch name, e.g. "step_050"
    series_model_id: str | None = None  # needed only when a lineage has several series
    # Run in this format instead of the registry's (rarely needed; see base_format_control).
    prompt_format: PromptFormat | None = None
    # Control for the format confound (D-036): also run this chat checkpoint in the
    # base_fewshot format, as a second set of units next to its native-format units.
    base_format_control: bool = False
    # Only these of the experiment's decoders for this model (D-060); None = all of them.
    decoders: tuple[str, ...] | None = None
    # Only these of the experiment's tasks for this model (RL-Zero's own domain, D-064).
    tasks: tuple[str, ...] | None = None
    # This model's output budget per task, over the task's and the experiment's (D-070).
    max_new_tokens: dict[str, int] | None = None
    # This model's context length, over the experiment's. Above D-012's 4096 only by the
    # author's decision (Think-SFT, D-070).
    max_model_len: int | None = Field(default=None, gt=0)
    # The smallest GPU (GB) its generation job may run on: the runner leaves the job for a
    # larger GPU (a long context needs KV cache an L4 lacks for Olmo, Q-007; D-070).
    min_gpu_memory_gb: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _stage_xor_checkpoint(self) -> ModelRef:
        if (self.stage is None) == (self.checkpoint is None):
            raise ValueError("give exactly one of `stage` or `checkpoint`")
        if self.decoders is not None and (
            not self.decoders or len(set(self.decoders)) != len(self.decoders)
        ):
            raise ValueError("a model's `decoders` must be non-empty and unique")
        if self.tasks is not None and (not self.tasks or len(set(self.tasks)) != len(self.tasks)):
            raise ValueError("a model's `tasks` must be non-empty and unique")
        if self.max_new_tokens is not None and any(v <= 0 for v in self.max_new_tokens.values()):
            raise ValueError("a model's `max_new_tokens` must be positive")
        return self

    def budget_for(self, task: str) -> int | None:
        """This model's own output budget for the task, if it sets one (D-070)."""
        return None if self.max_new_tokens is None else self.max_new_tokens.get(task)


class TaskRef(_Strict):
    task: str
    split: str | None = None
    n_prompts: int | None = Field(default=None, gt=0)  # seeded subset; None = all prompts
    subset_seed: int = 0
    # Exactly these prompts, run in dataset order (the truncation reruns of D-045).
    prompt_ids: tuple[str, ...] | None = None
    # This task's output budget, overriding the experiment's `max_new_tokens` (D-056).
    max_new_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_selection(self) -> TaskRef:
        if self.prompt_ids is not None:
            if self.n_prompts is not None:
                raise ValueError("give `n_prompts` or `prompt_ids`, not both")
            if not self.prompt_ids or len(set(self.prompt_ids)) != len(self.prompt_ids):
                raise ValueError("`prompt_ids` must be non-empty and unique")
        return self


class ReuseSource(_Strict):
    """Take these decoders' samples from another experiment's run instead of generating them
    (D-063). A shard is copied only if the source unit has the same model, revision, format,
    decoder, k, seed and budget, and holds every prompt of the shard; otherwise it is generated.
    """

    experiment: str  # the source experiment's YAML, relative to this one's directory
    decoders: tuple[str, ...]

    @model_validator(mode="after")
    def _some_decoders(self) -> ReuseSource:
        if not self.decoders or len(set(self.decoders)) != len(self.decoders):
            raise ValueError("a reuse source's `decoders` must be non-empty and unique")
        return self


class VllmOptions(_Strict):
    # bf16 only, and no quantization field exists at all (D-012): the sampling distribution
    # is the quantity under study.
    dtype: Literal["bfloat16"] = "bfloat16"
    gpu_memory_utilization: float = Field(default=0.90, gt=0.0, le=0.98)
    enforce_eager: bool = False
    max_num_seqs: int | None = None


class TransformersOptions(_Strict):
    device: str = "cpu"
    dtype: Literal["float32", "bfloat16"] = "float32"


class ExperimentConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9_]+$")
    backend: Literal["vllm", "transformers"]
    seed: int
    k: int = Field(gt=0)
    max_new_tokens: int | None = Field(default=None, gt=0)  # None: up to max_model_len
    max_model_len: int = Field(default=4096, gt=0)
    shard_size: int = Field(default=50, gt=0)  # prompts per shard
    entropy_topk: int = Field(default=20, ge=0, le=20)  # 0 disables entropy (Q-003)
    # Share of generated tokens whose renormalized top-k entropy exceeds this (nats, D-038).
    entropy_threshold: float = Field(default=1.0, gt=0.0)
    # Keep each model's HF cache after its jobs finish (Colab disk is small; D-039).
    keep_hf_cache: bool = False
    decoders: tuple[str, ...]
    models: tuple[ModelRef, ...]
    tasks: tuple[TaskRef, ...]
    output_root: str | None = None
    reuse: tuple[ReuseSource, ...] = ()
    vllm: VllmOptions = VllmOptions()
    transformers: TransformersOptions = TransformersOptions()

    @field_validator("name")
    @classmethod
    def _not_reserved(cls, v: str) -> str:
        if v in RESERVED_RUN_NAMES:
            raise ValueError(f"{v!r} is reserved: <output_root>/{v}/ is not a run (D-052)")
        return v

    @model_validator(mode="after")
    def _unique_models(self) -> ExperimentConfig:
        keys = [(m.lineage, m.stage, m.checkpoint, m.series_model_id) for m in self.models]
        if len(set(keys)) != len(keys):
            raise ValueError("a model is listed twice; use base_format_control for a format run")
        if len(set(self.decoders)) != len(self.decoders):
            raise ValueError("a decoder is listed twice")
        for m in self.models:
            extra = sorted(set(m.decoders or ()) - set(self.decoders))
            if extra:
                raise ValueError(
                    f"{m.lineage}/{m.stage or m.checkpoint} names decoders {extra} that the "
                    f"experiment does not list in `decoders` {list(self.decoders)}"
                )
            missing = sorted(set(m.tasks or ()) - {t.task for t in self.tasks})
            if missing:
                raise ValueError(
                    f"{m.lineage}/{m.stage or m.checkpoint} names tasks {missing} that the "
                    "experiment does not list in `tasks`"
                )
            stray = sorted(set(m.max_new_tokens or {}) - set(self.tasks_for(m)))
            if stray:
                raise ValueError(
                    f"{m.lineage}/{m.stage or m.checkpoint} sets `max_new_tokens` for tasks "
                    f"{stray} it does not run"
                )
        reused = [d for r in self.reuse for d in r.decoders]
        if len(set(reused)) != len(reused) or not set(reused) <= set(self.decoders):
            raise ValueError("`reuse` decoders must be the experiment's, each from one source")
        return self

    def decoders_for(self, ref: ModelRef) -> tuple[str, ...]:
        """The decoders this model runs, in the experiment's order (D-060)."""
        if ref.decoders is None:
            return self.decoders
        return tuple(d for d in self.decoders if d in ref.decoders)

    def tasks_for(self, ref: ModelRef) -> tuple[str, ...]:
        """The tasks this model runs, in the experiment's order (D-064)."""
        names = tuple(t.task for t in self.tasks)
        return names if ref.tasks is None else tuple(t for t in names if t in ref.tasks)

    def reuse_for(self, decoder: str) -> ReuseSource | None:
        return next((r for r in self.reuse if decoder in r.decoders), None)


def load_experiment(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_read_yaml(path))


# Settings a reuse source must share with the experiment, or no shard could match (D-063).
REUSE_SHARED = ("backend", "seed", "k", "max_new_tokens", "max_model_len", "entropy_topk",
                "entropy_threshold")  # fmt: skip


def _task_mismatches(config: ExperimentConfig, src: ExperimentConfig) -> list[str]:
    """Why some of this experiment's prompts could not be in the source's run, task by task.
    The source must run the same split with the same output budget, and all of its prompts or
    exactly the same selection; a smaller or other subset would leave prompts to generate on
    a runtime that may not load a model (the copy jobs, D-063)."""
    by_task = {t.task: t for t in src.tasks}
    out = []
    for t in config.tasks:
        s = by_task.get(t.task)
        if s is None:
            out.append(f"no task {t.task}")
            continue
        for key in ("split", "max_new_tokens"):
            if getattr(s, key) != getattr(t, key):
                out.append(f"{t.task}: {key} {getattr(s, key)!r} != {getattr(t, key)!r}")
        full = s.n_prompts is None and s.prompt_ids is None
        same = (s.n_prompts, s.subset_seed, s.prompt_ids) == (t.n_prompts, t.subset_seed,
                                                               t.prompt_ids)  # fmt: skip
        if not (full or same):
            out.append(f"{t.task}: the source runs a subset that may not hold these prompts")
    return out


def reuse_sources(config: ExperimentConfig, path: Path) -> dict[str, tuple[Path, ExperimentConfig]]:
    """decoder -> (source YAML, source config) for the experiment's `reuse` entries."""
    out: dict[str, tuple[Path, ExperimentConfig]] = {}
    for r in config.reuse:
        src_path = (path.parent / r.experiment).resolve()
        src = load_experiment(src_path)
        bad = [k for k in REUSE_SHARED if getattr(src, k) != getattr(config, k)]
        if bad:
            raise ValueError(f"{path}: reuse source {r.experiment} differs in {bad}; "
                             "no shard could be copied (D-063)")  # fmt: skip
        missing = sorted(set(r.decoders) - set(src.decoders))
        if missing:
            raise ValueError(f"{path}: reuse source {r.experiment} has no decoders {missing}")
        for why in _task_mismatches(config, src):
            raise ValueError(f"{path}: reuse source {r.experiment}: {why} (D-063)")
        for d in r.decoders:
            out[d] = (src_path, src)
    return out


def resolve_output_root(cli_value: str | None, config: ExperimentConfig) -> Path:
    """CLI flag, then the HOMOG_OUTPUT_ROOT environment variable, then the experiment YAML."""
    value = cli_value or os.environ.get(OUTPUT_ROOT_ENV) or config.output_root
    if not value:
        raise ValueError(
            f"no output root: pass --output-root, set {OUTPUT_ROOT_ENV}, or set output_root"
        )
    return Path(value).expanduser()
