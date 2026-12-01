"""Load the model and dataset registries (configs/models.yaml, configs/datasets.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

# How a checkpoint is prompted: its own chat template, or the fixed few-shot completion format
# for checkpoints without one (base models, D-036).
PromptFormat = Literal["chat", "base_fewshot"]
# What kind of post-training produced a checkpoint. "test" is the CPU test model only.
StageKind = Literal["base", "sft", "dpo", "rlvr", "rlzero", "test"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RecommendedDecoding(_Strict):
    """Sampling settings the checkpoint's publisher recommends (D-037). Not used to sample
    unless an experiment names them; our decoders live in configs/decoding.yaml."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    source: str  # where the numbers come from (card section and/or generation_config.json)


class StageEntry(_Strict):
    stage: str  # unique label within the lineage, e.g. "sft_think_warmstart"
    kind: StageKind
    model_id: str
    revision: str = "main"
    prompt_format: PromptFormat = "chat"
    # Text appended after the chat template's generation prompt (Q-008), e.g. closing an
    # empty think block. Chat format only.
    assistant_prefill: str = ""
    # RL step this checkpoint corresponds to, when known (D-019: Instruct `main` = 450).
    rl_step: int | None = None
    # None: neither the card nor generation_config.json recommends settings.
    recommended_decoding: RecommendedDecoding | None = None


class CheckpointSeriesEntry(_Strict):
    model_id: str
    branch_pattern: str
    stage: str  # stage label given to every checkpoint in the series, e.g. "rlvr"
    kind: StageKind
    detail: bool = True  # query every matching branch (sha, size), not just list it
    prompt_format: PromptFormat = "chat"
    assistant_prefill: str = ""
    recommended_decoding: RecommendedDecoding | None = None


class LineageEntry(_Strict):
    description: str
    required: bool = True
    stages: tuple[StageEntry, ...]
    rl_checkpoints: tuple[CheckpointSeriesEntry, ...] = ()


class DiscoveryEntry(_Strict):
    search: str
    author: str | None = None
    note: str = ""


class ModelRegistry(_Strict):
    lineages: dict[str, LineageEntry]
    discovery: tuple[DiscoveryEntry, ...] = ()

    def unique_models(self) -> list[tuple[str, str, bool]]:
        """(model_id, revision, required) in first-seen order; required if any use is required."""
        seen: dict[tuple[str, str], bool] = {}
        for lineage in self.lineages.values():
            for st in lineage.stages:
                key = (st.model_id, st.revision)
                seen[key] = seen.get(key, False) or lineage.required
        return [(mid, rev, req) for (mid, rev), req in seen.items()]

    def roles(self, model_id: str) -> list[str]:
        """Every "lineage/stage" label that uses this repo."""
        return [
            f"{name}/{st.stage}"
            for name, lineage in self.lineages.items()
            for st in lineage.stages
            if st.model_id == model_id
        ]


class DatasetEntry(_Strict):
    task: str
    repo_id: str
    domain: str
    revision: str = "main"
    required: bool = True
    # split name -> file path inside the dataset repo (.parquet or .jsonl)
    files: dict[str, str] = Field(default_factory=dict)
    default_split: str | None = None

    def split_file(self, split: str | None) -> tuple[str, str]:
        """(split, file path) for a requested split, falling back to the default split."""
        name = split or self.default_split
        if name is None:
            if len(self.files) != 1:
                raise ValueError(f"{self.task}: name a split, one of {sorted(self.files)}")
            name = next(iter(self.files))
        if name not in self.files:
            raise ValueError(f"{self.task}: unknown split {name!r}, have {sorted(self.files)}")
        return name, self.files[name]

    def is_default_split(self, split: str) -> bool:
        return split == (self.default_split or next(iter(self.files), None))


class DatasetRegistry(_Strict):
    datasets: tuple[DatasetEntry, ...]
    discovery: tuple[DiscoveryEntry, ...] = ()

    def get(self, task: str) -> DatasetEntry:
        for d in self.datasets:
            if d.task == task:
                return d
        raise KeyError(f"unknown task {task!r}; known: {[d.task for d in self.datasets]}")


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at top level")
    return data


def load_model_registry(path: Path) -> ModelRegistry:
    # Top-level keys starting with "x-" only hold YAML anchors shared by several entries.
    data = {k: v for k, v in _read_yaml(path).items() if not k.startswith("x-")}
    return ModelRegistry.model_validate(data)


def load_dataset_registry(path: Path) -> DatasetRegistry:
    return DatasetRegistry.model_validate(_read_yaml(path))
