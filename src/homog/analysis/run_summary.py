"""Throughput, output-length and truncation summary of a generation run (Q-006, Q-009)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from homog.generate.shards import MANIFEST, completed_shard_files, read_jsonl
from homog.verify.truncation import graded_text


def load_records(experiment_dir: Path) -> list[dict[str, Any]]:
    """Records of every shard the unit manifests list as complete (orphan files are ignored).

    Each record gets a `_shard` key naming its shard file.
    """
    return [
        {**r, "_shard": str(f)}
        for m in sorted(experiment_dir.rglob(MANIFEST))
        for f in completed_shard_files(m.parent)
        for r in read_jsonl(f)
    ]


def summarize_records(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per model x format x task x decoder: samples, lengths, truncation, throughput.

    Throughput is output tokens over backend wall time, summed per shard (each record carries
    its shard's timing), so it includes prefill and the tail of each shard.
    """
    rows = [
        {
            "model": f"{r['model_id']}@{r['revision'][:12]}",
            "format": r["prompt_format"],
            "task": f"{r['task']}-{r['split']}",
            "decoder": r["decoding"]["name"],
            "n_tokens": r["n_tokens"],
            "truncated": graded_text(r).truncated,  # D-045
            "shard": r["_shard"],
            "shard_wall_s": r["timing"]["shard_wall_s"],
            "shard_output_tokens": r["timing"]["shard_output_tokens"],
        }
        for r in records
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keys = ["model", "format", "task", "decoder"]
    per_sample = df.groupby(keys).agg(
        samples=("n_tokens", "size"),
        mean_tokens=("n_tokens", "mean"),
        p90_tokens=("n_tokens", lambda s: s.quantile(0.9)),
        max_tokens=("n_tokens", "max"),
        truncated_rate=("truncated", "mean"),
    )
    shards = df.drop_duplicates([*keys, "shard"]).groupby(keys)
    rate = shards["shard_output_tokens"].sum() / shards["shard_wall_s"].sum()
    return per_sample.assign(tokens_per_s=rate).reset_index()
