"""Load task prompts from the pinned dataset revisions on the Hub (I/O edge)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from homog.models.registry import DatasetEntry
from homog.tasks.prompts import Prompt, first_n, parse_rows

Downloader = Callable[[str, str, str], str]  # (repo_id, filename, revision) -> local path


def hub_download(repo_id: str, filename: str, revision: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision)


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Rows of a .parquet or .jsonl file."""
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(p).to_pylist()
    if p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    raise ValueError(f"unsupported dataset file type: {p.name}")


def load_task_prompts(
    entry: DatasetEntry,
    split: str | None = None,
    download: Downloader = hub_download,
    limit: int | None = None,
) -> list[Prompt]:
    """Prompts of one task split, read from the revision pinned in datasets.yaml, in dataset
    order; only the first `limit` if given (pilots)."""
    split_name, filename = entry.split_file(split)
    path = download(entry.repo_id, filename, entry.revision)
    return first_n(parse_rows(entry.task, read_rows(path), split_name), limit)
