"""Typed configs for generation: decoders, prompt formats and experiments."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from homog.models.registry import PromptFormat

PLACEHOLDER = "{prompt}"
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


class PlainFormat(_Strict):
    template: str
    strip_prompt: bool = False
    stop: tuple[str, ...] = ()

    _check_template = field_validator("template")(_one_placeholder)


class TaskFormats(_Strict):
    chat: ChatFormat
    plain: PlainFormat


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
    prompt_format: PromptFormat | None = None  # override the registry (format ablation, Q-002)

    @model_validator(mode="after")
    def _stage_xor_checkpoint(self) -> ModelRef:
        if (self.stage is None) == (self.checkpoint is None):
            raise ValueError("give exactly one of `stage` or `checkpoint`")
        return self


class TaskRef(_Strict):
    task: str
    split: str | None = None
    n_prompts: int | None = Field(default=None, gt=0)  # seeded subset; None = all prompts
    subset_seed: int = 0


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
    shard_size: int = Field(gt=0)  # prompts per shard
    entropy_topk: int = Field(default=20, ge=0, le=20)  # 0 disables entropy (Q-003)
    decoders: tuple[str, ...]
    models: tuple[ModelRef, ...]
    tasks: tuple[TaskRef, ...]
    output_root: str | None = None
    vllm: VllmOptions = VllmOptions()
    transformers: TransformersOptions = TransformersOptions()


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
