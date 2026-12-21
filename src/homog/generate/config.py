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
RESERVED_RUN_NAMES = frozenset(
    {RESERVED_RUN_NAME, RERUNS_DIR, METRICS_DIR, EMBEDDINGS_DIR, QUEUE_DIR}
)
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


class TaskFormats(_Strict):
    chat: ChatFormat
    base_fewshot: BaseFewshotFormat

    def spec(self, prompt_format: PromptFormat) -> ChatFormat | BaseFewshotFormat:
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

    @model_validator(mode="after")
    def _stage_xor_checkpoint(self) -> ModelRef:
        if (self.stage is None) == (self.checkpoint is None):
            raise ValueError("give exactly one of `stage` or `checkpoint`")
        if self.decoders is not None and (
            not self.decoders or len(set(self.decoders)) != len(self.decoders)
        ):
            raise ValueError("a model's `decoders` must be non-empty and unique")
        return self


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
        return self

    def decoders_for(self, ref: ModelRef) -> tuple[str, ...]:
        """The decoders this model runs, in the experiment's order (D-060)."""
        if ref.decoders is None:
            return self.decoders
        return tuple(d for d in self.decoders if d in ref.decoders)


def load_experiment(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_read_yaml(path))


def resolve_output_root(cli_value: str | None, config: ExperimentConfig) -> Path:
    """CLI flag, then the HOMOG_OUTPUT_ROOT environment variable, then the experiment YAML."""
    value = cli_value or os.environ.get(OUTPUT_ROOT_ENV) or config.output_root
    if not value:
        raise ValueError(
            f"no output root: pass --output-root, set {OUTPUT_ROOT_ENV}, or set output_root"
        )
    return Path(value).expanduser()
