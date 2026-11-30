"""Load the model and dataset registries (configs/models.yaml, configs/datasets.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


PromptFormat = Literal["chat", "plain"]


class StageEntry(_Strict):
    stage: str
    model_id: str
    revision: str = "main"
    # How this checkpoint is prompted: its own chat template, or the plain-text template
    # for models without one (Q-002).
    prompt_format: PromptFormat = "chat"
    # Text appended after the chat template's generation prompt (Q-008), e.g. closing an
    # empty think block.
    assistant_prefill: str = ""
    # RL step this checkpoint corresponds to, when known (D-019: Instruct `main` = 450).
    rl_step: int | None = None


class CheckpointSeriesEntry(_Strict):
    model_id: str
    branch_pattern: str
    stage: str  # stage label given to every checkpoint in the series, e.g. "rlvr"
    detail: bool = True  # query every matching branch (sha, size), not just list it
    prompt_format: PromptFormat = "chat"
    assistant_prefill: str = ""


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
    return ModelRegistry.model_validate(_read_yaml(path))


def load_dataset_registry(path: Path) -> DatasetRegistry:
    return DatasetRegistry.model_validate(_read_yaml(path))
