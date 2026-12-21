"""The generation record written for every sample (D-015, CLAUDE.md schema)."""

from __future__ import annotations

import importlib.metadata
import platform

from pydantic import BaseModel, ConfigDict

from homog.generate.entropy import EntropySummary

SCHEMA_VERSION = 3  # 3: platform and gpu_name (D-073)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DecodingRecord(_Strict):
    name: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    max_tokens: int
    stop: tuple[str, ...]
    stop_token_ids: tuple[int, ...]


class TimingRecord(_Strict):
    shard_wall_s: float  # wall time of the backend call for the whole shard
    shard_samples: int
    shard_output_tokens: int
    model_load_s: float


class ReusedFrom(_Strict):
    """Where a copied sample was generated (D-063): same model, decoder, seed and budget."""

    experiment: str
    run_fingerprint: str
    shard: int
    token_stats_row: int | None


# Fields that legitimately differ between two runs of the same unit (used by the resume tests).
VOLATILE_FIELDS = frozenset({"timing", "created_at"})


class GenerationRecord(_Strict):
    schema_version: int = SCHEMA_VERSION
    experiment: str
    run_fingerprint: str
    # model
    model_id: str
    revision: str  # as requested: a commit SHA or a branch such as step_050
    resolved_sha: str  # commit actually loaded
    lineage: str
    stage: str
    stage_kind: str  # base | sft | dpo | rlvr | rlzero | test
    roles: tuple[str, ...]  # every lineage/stage that uses this checkpoint
    rl_step: int | None
    # prompt
    task: str
    split: str
    prompt_id: str
    prompt_format: str  # chat | base_fewshot | raw_chat
    n_shots: int  # few-shot exemplars in the input (0 for chat)
    assistant_text: str  # appended after the chat generation prompt
    input_sha256: str  # of the prompt token ids
    n_input_tokens: int
    # sampling
    sample_idx: int
    seed: int  # per-prompt seed, derived from base_seed
    base_seed: int
    decoding: DecodingRecord
    # output
    text: str
    n_tokens: int
    finish_reason: str
    stop_reason: str | int | None
    entropy: EntropySummary | None
    # Row of this sample's per-token arrays in the shard's .npz (None: no log-probs requested)
    token_stats_row: int | None
    # provenance
    timing: TimingRecord
    backend: str
    library_versions: dict[str, str]
    # Where the sample was drawn (D-073): colab | modal | local, and the nvidia-smi GPU name
    # (None: no GPU). Copied samples (D-063) keep their source's values.
    platform: str | None = None
    gpu_name: str | None = None
    created_at: str  # UTC, ISO 8601
    # raw_chat only (D-064): grading reads the answer after the last `reasoning_close`; if the
    # input ended inside an open reasoning block, there is no answer until it is closed.
    reasoning_close: str | None = None
    reasoning_open: bool = False
    reused_from: ReusedFrom | None = None  # copied from another run's shard (D-063)


def base_versions() -> dict[str, str]:
    """Versions recorded for every backend, besides the backend's own libraries."""
    out = {"python": platform.python_version()}
    for pkg in ("homog", "huggingface_hub", "numpy"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not-installed"
    return out
