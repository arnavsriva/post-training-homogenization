"""Diversity-metric settings, read from configs/metrics.yaml (D-046 to D-052)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


Pooling = Literal["cls", "unixcoder_mean"]


class EmbedderSpec(_Strict):
    repo_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    pooling: Pooling
    max_length: int = Field(gt=8)
    max_batch_tokens: int = Field(32768, gt=0)  # padded tokens per forward pass

    @property
    def key(self) -> str:
        """Directory name of this embedder's cache: everything that changes the vectors."""
        slug = self.repo_id.replace("/", "__")
        return f"{slug}@{self.revision[:12]}~{self.pooling}-{self.max_length}"


class PartitionSpec(_Strict):
    repo_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    tokenizer_repo_id: str
    tokenizer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    max_length: int = Field(128, gt=0)
    threshold: float = Field(0.102, gt=0, lt=1)
    batch_size: int = Field(32, gt=0)


class LexicalSettings(_Strict):
    distinct_n: tuple[int, ...] = (1, 2, 3)
    self_bleu_max_n: int = Field(4, gt=0)
    pos_ngram_n: int = Field(6, gt=0)
    spacy_model: str = "en_core_web_sm"


class FullOutputSettings(_Strict):
    """Appendix view (D-070): lexical diversity of the whole output, reasoning block included,
    on every task. Distinct-n and the compression ratio only: self-BLEU and the POS templates
    are slow on long reasoning traces, and the embedders truncate long inputs."""

    enabled: bool = True
    distinct_n: tuple[int, ...] = (1, 2, 3)


class StrategySettings(_Strict):
    code_cluster_threshold: float = Field(0.08, ge=0, le=2)
    math_cluster_threshold: float = Field(0.16, ge=0, le=2)
    include_truncated: bool = True


class TaskMetrics(_Strict):
    view: Literal["program", "response"]
    embedder: Literal["text", "code"]
    strategy: Literal["code", "math"] | None = None
    lexical: bool = False
    partition: bool = False


class AggregateSettings(_Strict):
    n_bootstrap: int = Field(10000, gt=0)
    confidence: float = Field(0.95, gt=0, lt=1)
    seed: int = 20261218
    # length control needs (prompts - 1) * (cells - 1) - 1 residual degrees of freedom at least
    # this large; below it the slope is fit to noise and the adjusted value is not reported
    min_length_df: int = Field(10, ge=1)


class MetricsSettings(_Strict):
    embedders: dict[Literal["text", "code"], EmbedderSpec]
    partition: PartitionSpec
    lexical: LexicalSettings = LexicalSettings()
    full_output: FullOutputSettings = FullOutputSettings()
    strategy: StrategySettings = StrategySettings()
    tasks: dict[str, TaskMetrics]
    aggregate: AggregateSettings = AggregateSettings()


def load_metrics_settings(path: Path) -> MetricsSettings:
    with path.open(encoding="utf-8") as fh:
        return MetricsSettings.model_validate(yaml.safe_load(fh) or {})


def metric_repos(settings: MetricsSettings) -> list[tuple[str, str, str]]:
    """(repo_id, revision, role) of every Hub model the metrics load, for verify_hub.py."""
    out = [(e.repo_id, e.revision, f"metrics/embedder:{kind}") for kind, e in
           sorted(settings.embedders.items())]  # fmt: skip
    p = settings.partition
    out.append((p.repo_id, p.revision, "metrics/partition:classifier"))
    out.append((p.tokenizer_repo_id, p.tokenizer_revision, "metrics/partition:tokenizer"))
    return out
