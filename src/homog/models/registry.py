"""Load the model and dataset registries (configs/models.yaml, configs/datasets.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StageEntry(_Strict):
    stage: str
    model_id: str
    revision: str = "main"


class CheckpointSeriesEntry(_Strict):
    model_id: str
    branch_pattern: str
    detail: bool = True  # query every matching branch (sha, size), not just list it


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


class DatasetRegistry(_Strict):
    datasets: tuple[DatasetEntry, ...]
    discovery: tuple[DiscoveryEntry, ...] = ()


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
